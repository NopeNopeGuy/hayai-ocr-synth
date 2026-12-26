"""Fast Pillow + OpenCV text renderer for synthetic manga OCR data.

Renders vertical/horizontal dialogue, furigana/ruby, tate-chu-yoko, hand-lettered
irregular layouts, SFX, non-round speech bubbles, hard geometric warps, and scan
artifacts with no browser, no temp files, and no subprocesses.

Public API::

    Renderer().render(lines, override_css_params) -> (img, params)
    Renderer().render_text(lines, override_css_params, return_ink_mask=False)
"""

from __future__ import annotations

import ctypes
import gc
import logging
import math
import os
import re
import threading
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageChops, ImageDraw, ImageFont

from manga_ocr_dev.env import ASSETS_PATH, BACKGROUND_ANIMETEXT_DIR, BACKGROUND_DIR
from manga_ocr_dev.synthetic_data_generator.edgecases import (
    BUBBLE_STYLES,
    CLEAN_BG_MIN_EFFECTIVE_FONT,
    NATIVE_ALT_BUBBLE_STYLE_PROB,
    NATIVE_CLEAN_BG_PROB,
    NATIVE_DENSE_MIN_EFFECTIVE_FONT,
    NATIVE_HARD_MANGA_BG_PROB,
    NATIVE_RAW_SCAN_PROB,
    NATIVE_TRANSLUCENT_BUBBLE_PROB,
    VOICING_MARKS,
    apply_hard_warps_bgr,
    degrade_clean_page_bgr,
    degrade_raw_manga_crop_bgr,
    draw_attached_voicing_char,
    draw_bubble_shape_bgra,
    is_attached_voicing_cluster,
    make_hard_manga_background,
    render_clean_background,
    split_graphemes_with_voicing,
)
from manga_ocr_dev.synthetic_data_generator.utils import (
    MissingGlyphError,
    get_background_df,
    is_ascii,
    is_drawable,
)

try:
    _LIBC = ctypes.CDLL("libc.so.6")
except Exception:
    _LIBC = None


class DegenerateSampleError(ValueError):
    """Raised when a render is unusable for OCR training (blank, tiny or invisible text)."""


def _trim_native_memory():
    gc.collect()
    if _LIBC is not None:
        try:
            _LIBC.malloc_trim(0)
        except Exception:
            pass


def get_default_background_df():
    """AnimeText backgrounds replace Manga109s; fall back dynamically or create dummy."""
    candidates = [
        os.environ.get("BACKGROUND_ANIMETEXT_DIR"),
        os.environ.get("BACKGROUND_DIR"),
        BACKGROUND_ANIMETEXT_DIR,
        BACKGROUND_DIR,
        Path("/kaggle/working/animetext_bg"),
        Path("/content/animetext_bg"),
        Path.home() / "animetext_bg",
    ]
    for cand in candidates:
        if cand:
            p = Path(cand).expanduser()
            if p.is_dir():
                try:
                    df = get_background_df(p)
                    if len(df):
                        return df
                except Exception:
                    pass

    # Safe fallback dummy background so generator and renderer can still be used for testing
    import tempfile

    from PIL import Image

    tmp_bg_dir = Path(tempfile.gettempdir()) / "dummy_background"
    tmp_bg_dir.mkdir(parents=True, exist_ok=True)
    dummy_img = tmp_bg_dir / "clean_white_0_100_0_100.png"
    if not dummy_img.exists():
        Image.new("RGB", (100, 100), (255, 255, 255)).save(dummy_img)
    return pd.DataFrame([{"path": str(dummy_img), "h": 100, "w": 100, "ratio": 1.0}])


BODY_MARGIN = 20  # px, matches the old CSS ``body { margin: 20px; }``
RUBY_SCALE = 0.45  # furigana size relative to the main font size
RUBY_GAP = 6  # px gap between base text and furigana
MIN_PAD = 4  # extra padding so stroke/blur never clips at canvas edges

# Real handwritten-kana bank hook.  It is opt-in (``real_kana=True``), just
# like the SFX split: the default font rendering path is untouched.  When on,
# every eligible kana is replaced wherever a matching glyph exists.
_BANK_ROOT_ENV = "REAL_KANA_ROOT"
_REAL_KANA_BANK_CACHE = {}
_REAL_KANA_BANK_LOCK = threading.Lock()
_REAL_KANA_MISSING_WARNED = False
log = logging.getLogger(__name__)


def _bank_root_candidates(default=None):
    """Yield bank roots in priority order (explicit root wins)."""

    from pathlib import Path

    if default is not None:
        yield Path(default).expanduser()
        return
    env_root = os.environ.get(_BANK_ROOT_ENV)
    if env_root:
        yield Path(env_root).expanduser()
    yield ASSETS_PATH / "handwriting"
    # Conventional dataset mounts used by the bank pipeline.
    yield Path("/mnt/real-kana-final")
    yield Path("/mnt/real-kana-bank")


def _is_bank_root(root) -> bool:
    return (
        (root / "kana_bank.npz").is_file()
        or (root / "glyphs.npz").is_file()
        or (root / "manifest.jsonl").is_file()
        or any((root / "glyphs").glob("*/*.png"))
    )


def _get_real_kana_bank(root=None, cfg=None):
    """Load and cache a bank, or return ``None`` when none is installed."""

    roots = list(_bank_root_candidates(root))
    chosen = None
    for candidate in roots:
        if _is_bank_root(candidate):
            chosen = candidate
            break
    if chosen is None:
        global _REAL_KANA_MISSING_WARNED
        if root is not None and not _REAL_KANA_MISSING_WARNED:
            log.warning("real-kana bank not found at %s; falling back to fonts", root)
            _REAL_KANA_MISSING_WARNED = True
        return None
    key = str(chosen.resolve())
    with _REAL_KANA_BANK_LOCK:
        bank = _REAL_KANA_BANK_CACHE.get(key)
        if bank is not None:
            return bank
        try:
            from manga_ocr_dev.real_kana.bank import KanaBank

            bank = KanaBank.load(chosen, cfg=cfg)
        except Exception as exc:  # noqa: BLE001
            log.warning("cannot load real-kana bank at %s: %s", chosen, exc)
            return None
        _REAL_KANA_BANK_CACHE[key] = bank
        return bank


IRREGULAR_PROB = 0.18
LINE_SCALE_RANGE = (0.6, 1.55)
LINE_SHIFT_EM = 1.5
CHAR_SCALE_RANGE = (0.65, 1.6)
CHAR_JITTER_PROB = 0.55
WOBBLE_EM = 0.09
ROTATE_DEG = 7.0
SMALL_KANA = frozenset("ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ")
SMALL_KANA_SCALE = (0.55, 0.8)
MIN_CHAR_SIZE = 8

SLANT_PROB = 0.12
SLANT_MILD_RANGE = (8.0, 15.0)
SLANT_STRONG_RANGE = (20.0, 38.0)
SLANT_STRONG_PROB = 0.20

DIALOGUE_FONT_SIZE_RANGE = (26, 56)
DIALOGUE_LINE_HEIGHT_RANGE = (0.22, 0.62)

SFX_FONT_SIZE_RANGE = (54, 180)
SFX_CHAR_SCALE_RANGE = (0.85, 1.35)
SFX_LINE_SCALE_RANGE = (0.88, 1.15)
SFX_PERSP_RANGE = (0.04, 0.18)
SFX_ROTATE_DEG = 14.0
SFX_BLOCK_ROTATE_RANGE = (-28.0, 28.0)
SFX_BLOCK_ROTATE_90_PROB = 0.05
SFX_CURVE_MODES = ("straight", "arc", "diagonal", "wave", "hill", "bounce", "steep", "zigzag", "circle")
SFX_CURVE_P = (0.34, 0.24, 0.16, 0.10, 0.05, 0.04, 0.03, 0.02, 0.02)
SFX_ADJACENT_SCALE_MAX = 1.8
SFX_ASPECT_MAX = 0.25
SFX_SPACING_RANGE = (-0.08, 0.14)
SFX_CURVE_AMP_RANGE = (0.08, 0.30)
SFX_SPEEDLINE_PROB = 0.22
SFX_SPEEDLINE_N_RANGE = (24, 80)
SFX_BURST_PROB = 0.18
SFX_DOUBLE_OUTLINE_PROB = 0.3
SFX_CROP_MARGIN_FRAC = (0.02, 0.06)
SFX_CROP_MARGIN_MIN = 2
SFX_INK_ALPHA_THRESHOLD = 8
TRUNC_PROB = 0.06
TRUNC_FRAC_RANGE = (0.10, 0.30)
TRUNC_INK_BITE_EM = 0.10
SHADOW_GLOW_GAIN = 2.0

COLOR_PROB = 0.08
SFX_COLOR_PROB = 0.28
MULTICOLOR_PROB = 0.03
SFX_MULTICOLOR_PROB = 0.4
MUTED_COLOR_PROB = 0.5
MULTICOLOR_MODES = ("per_line", "per_char")
TEXT_COLOR_NAMES = (
    "red",
    "pink",
    "lightpink",
    "orange",
    "yellow",
    "green",
    "lime",
    "cyan",
    "blue",
    "purple",
    "magenta",
    "brown",
)
TEXT_COLOR_P = (0.20, 0.18, 0.08, 0.08, 0.07, 0.07, 0.04, 0.05, 0.09, 0.05, 0.05, 0.04)

STROKE_PROB = 0.18
SHADOW_PROB = 0.08
STROKE_SIZES = (1, 2, 3, 4, 6)
STROKE_SIZE_P = (0.35, 0.30, 0.20, 0.10, 0.05)
SFX_STROKE_FRAC = 0.05
SFX_OUTER_RING = 2

BG_BLUR_PROB = 0.08
BG_TONE_MODES = ("natural", "midtone", "ink_match")
BG_TONE_P = (0.2, 0.35, 0.45)
BG_MIN_STD = (30.0, 75.0)
BG_INK_OFFSET = (35.0, 95.0)
BG_MIN_EDGE_DIFF = 75.0
BG_MAX_LOW_CONTRAST = 0.20
BG_MAX_TRIES = 3
BG_CAMO_PROB = 0.15
BG_SCREENTONE_PROB = 0.32
BG_GRADIENT_PROB = 0.32
BG_NOISE_PROB = 0.35
BG_HATCH_PROB = 0.22
BG_COLOR_ART_PROB = 0.65
BUBBLE_FILL_MODES = ("white", "gray", "tint", "tone", "dark")
BUBBLE_FILL_P = (0.66, 0.12, 0.06, 0.08, 0.08)

HOLLOW_PROB = 0.06
GRADIENT_FILL_PROB = 0.12
STRIPE_FILL_PROB = 0.10
EXTRUDE_PROB = 0.15
DISTRESS_PROB = 0.10
FAINT_PROB = 0.04
FG_OCCLUDE_PROB = 0.18
DEGRADE_JPEG_PROB = 0.5
DEGRADE_SCALE_PROB = 0.3
DEGRADE_BLUR_PROB = 0.25
DEGRADE_SHARPEN_PROB = 0.25
DEGRADE_PHOTO_PROB = 0.2
DEGRADE_COLOR_JITTER_PROB = 0.6

INK_DENSITY_PROB = 0.5
INK_DENSITY_DEPTH = (0.05, 0.25)
INK_EDGE_PROB = 0.5
INK_EDGE_SIGMA = (8.0, 28.0)
SCAN_ILLUM_PROB = 0.4
SCAN_ILLUM_DEPTH = (0.03, 0.18)
SCAN_SPREAD_PROB = 0.2
SCAN_DEFOCUS_PROB = 0.3
SCAN_DEFOCUS_SIGMA = (0.35, 0.9)
SCAN_NOISE_PROB = 0.35
SCAN_NOISE_SIGMA = (2.0, 7.0)

# Quality gate: reject degenerate crops instead of writing them to the dataset.
MIN_OUTPUT_SIDE = 32  # px, tiny slivers are not useful OCR samples
MAX_OUTPUT_ASPECT = 12.0  # hard cap for very long strips
STRIP_ASPECT = 6.0  # strips beyond this must still contain large, visible text
MIN_EFFECTIVE_FONT = 20.0  # px after the final 600px downscale
MIN_VISIBLE_TEXT_FRAC = 0.55  # share of ink pixels that must contrast with the background
MIN_TEXT_CONTRAST = 32.0  # luminance difference (0-255) counted as visible
MIN_TEXT_ALPHA_FOR_QUALITY = 0.20
RENDER_ATTEMPTS = 2  # retries for random background/bubble sampling
SAMPLE_ATTEMPTS = 3  # retries that resample the text layout in the generator

RUBY_RE = re.compile(r"<ruby>(.*?)<rt>(.*?)</rt></ruby>")
TCY_RE = re.compile(r"<span[^>]*?text-combine-upright[^>]*?>(.*?)</span>")
TAG_RE = re.compile(r"<[^>]+>")

_NAMED_COLORS = {
    "black": (0, 0, 0, 255),
    "white": (255, 255, 255, 255),
    "transparent": (0, 0, 0, 0),
    "red": (255, 0, 0, 255),
    "pink": (255, 80, 160, 255),
    "lightpink": (255, 170, 200, 255),
    "orange": (255, 130, 0, 255),
    "yellow": (255, 235, 0, 255),
    "gold": (255, 200, 0, 255),
    "green": (0, 180, 0, 255),
    "lime": (150, 220, 0, 255),
    "cyan": (0, 220, 220, 255),
    "teal": (0, 170, 170, 255),
    "blue": (0, 80, 255, 255),
    "purple": (150, 0, 220, 255),
    "magenta": (255, 0, 150, 255),
    "brown": (150, 75, 0, 255),
}

_FONT_CACHE_MAX = 256
_LARGE_FONT_BYTES = 256 * (1 << 20)  # 25 MB: evict giant fonts as soon as sample switches
_BG_IMAGE_CACHE = OrderedDict()
_BG_IMAGE_CACHE_MAX = 512


def _read_bg_cached(path: str):
    img = _BG_IMAGE_CACHE.get(path)
    if img is not None:
        _BG_IMAGE_CACHE.move_to_end(path)
        return img
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is not None:
        h, w = img.shape[:2]
        if max(h, w) > 800:
            scale = 800.0 / max(h, w)
            img = cv2.resize(img, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA)
        _BG_IMAGE_CACHE[path] = img
        while len(_BG_IMAGE_CACHE) > _BG_IMAGE_CACHE_MAX:
            _BG_IMAGE_CACHE.popitem(last=False)
    return img


_FONT_CACHE = OrderedDict()
_FONT_CACHE_LOCK = threading.Lock()
_GLYPH_MASK_CACHE = OrderedDict()
_GLYPH_MASK_CACHE_MAX = 8192
_RENDER_COUNT = 0
_LAST_HUGE_FONT: str | None = None


def _get_glyph_mask(font, ch, *, stroke_width=0, ttb=False, lang="ja"):
    """Fetch (and LRU-cache) rasterized L-mode glyph mask + anchor offset from Pillow."""
    fp = getattr(font, "path", None)
    sz = getattr(font, "size", None)
    if not fp or not sz or stroke_width < 0:
        return None
    key = (str(fp), int(sz), ch, int(stroke_width), bool(ttb), str(lang) if ttb else "")
    with _FONT_CACHE_LOCK:
        entry = _GLYPH_MASK_CACHE.get(key)
        if entry is not None:
            _GLYPH_MASK_CACHE.move_to_end(key)
            return entry
    kw = {"anchor": "mm"}
    if ttb:
        kw["direction"] = "ttb"
        kw["language"] = str(lang)
    if stroke_width:
        kw["stroke_width"] = int(stroke_width)
    try:
        mask, off = font.getmask2(ch, **kw)
    except (OSError, RuntimeError, ValueError):
        return None
    if mask.size[0] <= 0 or mask.size[1] <= 0:
        entry = (None, (0, 0))
    else:
        entry = (Image.frombytes("L", mask.size, bytes(mask)), (int(off[0]), int(off[1])))
    with _FONT_CACHE_LOCK:
        _GLYPH_MASK_CACHE[key] = entry
        while len(_GLYPH_MASK_CACHE) > _GLYPH_MASK_CACHE_MAX:
            _GLYPH_MASK_CACHE.popitem(last=False)
    return entry


def _normalize_color(value, default="black"):
    """Map a CSS color name, hex code, or color tuple to an RGBA tuple."""
    if value is None:
        value = default
    if isinstance(value, (tuple, list)):
        value = value[0] if len(value) > 0 else default
    if not isinstance(value, str):
        value = default
    key = value.strip().lower()
    if key in _NAMED_COLORS:
        return _NAMED_COLORS[key]
    if key.startswith("#"):
        hexpart = key[1:]
        try:
            if len(hexpart) == 3:
                r, g, b = (int(c * 2, 16) for c in hexpart)
                return (r, g, b, 255)
            if len(hexpart) == 6:
                r = int(hexpart[0:2], 16)
                g = int(hexpart[2:4], 16)
                b = int(hexpart[4:6], 16)
                return (r, g, b, 255)
        except ValueError:
            pass
    return _NAMED_COLORS[default]


def _sample_text_color(sfx=False):
    prob = SFX_COLOR_PROB if sfx else COLOR_PROB
    if np.random.rand() >= prob:
        return "black"
    return str(np.random.choice(TEXT_COLOR_NAMES, p=TEXT_COLOR_P))


def _sample_text_colors(n, sfx=False):
    n = max(2, int(n))
    chosen = []
    for _ in range(20):
        c = str(np.random.choice(TEXT_COLOR_NAMES, p=TEXT_COLOR_P))
        if c not in chosen:
            chosen.append(c)
        if len(chosen) >= min(n, len(TEXT_COLOR_NAMES)):
            break
    while len(chosen) < 2:
        c = str(np.random.choice(TEXT_COLOR_NAMES, p=TEXT_COLOR_P))
        if c not in chosen:
            chosen.append(c)
    return chosen[: max(2, min(n, len(chosen)))]


def _sample_color_mode(sfx=False):
    if sfx:
        return str(np.random.choice(MULTICOLOR_MODES, p=[0.4, 0.6]))
    return str(np.random.choice(MULTICOLOR_MODES, p=[0.7, 0.3]))


def _maybe_multicolor(params, text_color, sfx=False):
    prob = SFX_MULTICOLOR_PROB if sfx else MULTICOLOR_PROB
    if text_color == "black" or np.random.rand() >= prob:
        return params
    params["color_mode"] = _sample_color_mode(sfx=sfx)
    params["text_colors"] = _sample_text_colors(int(np.random.randint(2, 5)), sfx=sfx)
    if text_color not in params["text_colors"]:
        params["text_colors"][0] = text_color
    return params


def _params_are_color(params):
    if params.get("keep_color") or params.get("color_tint"):
        return True
    mode = str(params.get("color_mode", "solid"))
    if mode in ("per_line", "per_char"):
        return True
    colors = params.get("text_colors", None)
    if isinstance(colors, (list, tuple)) and len(colors):
        return any(_is_chromatic_color(c) for c in colors)
    return _is_chromatic_color(params.get("text_color", "black"))


def _assign_op_colors(ops, params):
    shadow_fallback = _normalize_color(params.get("shadow_color", "white"), "white")
    black = (0, 0, 0, 255)
    white = (255, 255, 255, 255)

    def contrasting_edge(fill):
        return black if _needs_dark_outline(fill) else white

    mode = str(params.get("color_mode", "solid"))
    if mode not in ("per_line", "per_char"):
        fill = _maybe_mute_fill(_normalize_color(params.get("text_color", "black"), "black"))
        for op in ops:
            op["fill"] = fill
            op["stroke"] = contrasting_edge(fill)
            op["shadow"] = black if _needs_dark_outline(fill) else shadow_fallback
        return ops
    colors = params.get("text_colors", None)
    if not isinstance(colors, (list, tuple)) or not len(colors):
        colors = _sample_text_colors(3)
    fills = [_maybe_mute_fill(_normalize_color(c, "black")) for c in colors]
    if mode == "per_line":
        line_to_fill = {}
        for op in ops:
            li = int(op.get("line", 0))
            if li not in line_to_fill:
                line_to_fill[li] = fills[int(np.random.randint(len(fills)))]
            op["fill"] = line_to_fill[li]
            op["stroke"] = contrasting_edge(op["fill"])
            op["shadow"] = black if _needs_dark_outline(op["fill"]) else shadow_fallback
    else:  # per_char
        for op in ops:
            op["fill"] = fills[int(np.random.randint(len(fills)))]
            op["stroke"] = contrasting_edge(op["fill"])
            op["shadow"] = black if _needs_dark_outline(op["fill"]) else shadow_fallback
    return ops


def _is_chromatic_color(value):
    try:
        r, g, b, a = _normalize_color(value, "black")
    except (TypeError, ValueError):
        return False
    if a == 0:
        return False
    return not (r == g == b)


def _relative_luminance(rgba):
    r, g, b = (c / 255.0 for c in rgba[:3])

    def lin(c):
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def _contrast_ratio(a, b):
    la = _relative_luminance(_normalize_color(a, "black"))
    lb = _relative_luminance(_normalize_color(b, "black"))
    hi, lo = (la, lb) if la >= lb else (lb, la)
    return (hi + 0.05) / (lo + 0.05)


MIN_FILL_CONTRAST = 3.0


def _needs_dark_outline(fill_rgba):
    white = (255, 255, 255, 255)
    la = _relative_luminance(fill_rgba)
    lw = _relative_luminance(white)
    hi, lo = (lw, la) if lw >= la else (la, lw)
    return (hi + 0.05) / (lo + 0.05) < MIN_FILL_CONTRAST


def _desaturate_rgba(fill_rgba, amount=0.4):
    r, g, b, a = (int(v) for v in fill_rgba[:4])
    lum = int(round(0.299 * r + 0.587 * g + 0.114 * b))
    k = float(np.clip(amount, 0.0, 1.0))
    return (int(round(r + (lum - r) * k)), int(round(g + (lum - g) * k)), int(round(b + (lum - b) * k)), a)


def _maybe_mute_fill(fill_rgba):
    try:
        r, g, b, a = fill_rgba[:4]
    except (TypeError, ValueError):
        return fill_rgba
    if r == g == b or a == 0:
        return fill_rgba
    if np.random.rand() < MUTED_COLOR_PROB:
        return _desaturate_rgba(fill_rgba, float(np.random.uniform(0.25, 0.65)))
    return fill_rgba


def _ensure_legible_outline(params):
    mode = str(params.get("color_mode", "solid"))
    if mode in ("per_line", "per_char"):
        if int(params.get("stroke_size", 0) or 0) <= 0 and int(params.get("shadow_size", 0) or 0) <= 0:
            params["stroke_size"] = 2
            params["stroke_color"] = "white"
        elif int(params.get("stroke_size", 0) or 0) <= 0:
            params["shadow_color"] = "black"
            params["shadow_size"] = max(int(params.get("shadow_size", 0) or 0), 3)
        return params
    fill = _normalize_color(params.get("text_color", "black"), "black")
    if not _needs_dark_outline(fill):
        return params
    if int(params.get("stroke_size", 0) or 0) > 0:
        params["stroke_color"] = "black"
        params["stroke_size"] = max(int(params["stroke_size"]), 2)
    elif int(params.get("shadow_size", 0) or 0) > 0:
        params["shadow_color"] = "black"
        params["shadow_size"] = max(int(params["shadow_size"]), 3)
    else:
        params["stroke_size"] = 2
        params["stroke_color"] = "black"
    if params.get("sfx") and int(params.get("stroke_size", 0) or 0) >= 5:
        params["sfx_double_outline"] = True
    return params


def _get_font(font_path, size):
    """Load (and cache) a TrueType/OpenType font. Thread-safe."""
    global _LAST_HUGE_FONT
    p_str = str(font_path)
    sz = int(size)
    key = (p_str, sz)
    with _FONT_CACHE_LOCK:
        if _LAST_HUGE_FONT is not None and _LAST_HUGE_FONT != p_str:
            _FONT_CACHE.clear()
            _LAST_HUGE_FONT = None
        font = _FONT_CACHE.get(key)
        if font is None:
            font = ImageFont.truetype(p_str, sz)
            try:
                is_huge = os.path.getsize(p_str) > _LARGE_FONT_BYTES
            except OSError:
                is_huge = False
            if is_huge:
                _LAST_HUGE_FONT = p_str
            max_entries = 4 if is_huge else _FONT_CACHE_MAX
            _FONT_CACHE[key] = font
            while len(_FONT_CACHE) > max_entries:
                _FONT_CACHE.popitem(last=False)
        else:
            _FONT_CACHE.move_to_end(key)
        return font


def _default_font_path():
    """Fallback Japanese font for direct Renderer use without font_path."""
    import glob

    candidates = [
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    ]
    for path in candidates:
        try:
            with open(path, "rb"):
                return path
        except OSError:
            continue
    for pattern in (
        "/usr/share/fonts/**/NotoSansJP*.otf",
        "/usr/share/fonts/**/*JP*.ttf",
        "/usr/share/fonts/noto-cjk/*.ttc",
    ):
        found = glob.glob(pattern, recursive=True)
        if found:
            return min(found)
    raise OSError("No Japanese font found; pass font_path explicitly.")


def _assert_no_tofu(parsed, font_path):
    """Hard guarantee: never rasterize a character the font cannot draw."""
    for tokens in parsed:
        for tok in tokens:
            text = "".join(_strip_tags(part) for part in tok[1:] if isinstance(part, str))
            for cluster in _graphemes(text):
                if is_attached_voicing_cluster(cluster):
                    for ch in cluster[:-1]:
                        if not is_drawable(font_path, ch):
                            raise MissingGlyphError(f"{font_path!r} cannot draw {ch!r} (U+{ord(ch):04X})")
                    continue
                for ch in cluster:
                    if not is_drawable(font_path, ch):
                        raise MissingGlyphError(f"{font_path!r} cannot draw {ch!r} (U+{ord(ch):04X})")


def _strip_tags(s):
    return TAG_RE.sub("", s)


def _graphemes(text):
    """Split text into base characters with combining & manga voicing marks attached."""
    return split_graphemes_with_voicing(text)


def _parse_inline(s):
    tokens = []
    pos = 0
    for m in TCY_RE.finditer(s):
        if m.start() > pos:
            tokens.append(("text", s[pos : m.start()]))
        tokens.append(("tcy", m.group(1)))
        pos = m.end()
    if pos < len(s):
        tokens.append(("text", s[pos:]))
    return tokens


def _parse_line(line):
    tokens = []
    pos = 0
    for m in RUBY_RE.finditer(line):
        if m.start() > pos:
            tokens.extend(_parse_inline(line[pos : m.start()]))
        tokens.append(("ruby", m.group(1), m.group(2)))
        pos = m.end()
    if pos < len(line):
        tokens.extend(_parse_inline(line[pos:]))
    return tokens


def _hatch_overlay(h, w, strength=0.35):
    ang = float(np.random.uniform(0, np.pi))
    period = float(np.random.uniform(4.0, 9.0))
    freq = np.float32(2.0 * np.pi / period)
    ca = np.float32(np.cos(ang)) * freq
    sa = np.float32(np.sin(ang)) * freq
    xx = np.arange(w, dtype=np.float32)[None, :]
    yy = np.arange(h, dtype=np.float32)[:, None]
    u = xx * ca + yy * sa
    thresh = np.float32(np.random.uniform(0.2, 0.7))
    keep = np.float32(np.random.uniform(0.3, 0.7))
    lines = (np.sin(u) > thresh).astype(np.float32)
    mask = (np.random.random((h, w)) < keep).astype(np.float32)
    return lines * mask * np.float32(strength)


def _colorize_background(bg_bgr, ref_bgr, strength=0.5):
    try:
        ref = np.asarray(ref_bgr, dtype=np.float32).reshape(1, 1, 3)
        ref_hsv = cv2.cvtColor(ref.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    except Exception:  # noqa: BLE001
        return bg_bgr
    bg_hsv = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    dh = (ref_hsv[0, 0, 0] - bg_hsv[:, :, 0] + 90.0) % 180.0 - 90.0
    bg_hsv[:, :, 0] = (bg_hsv[:, :, 0] + dh * float(strength)) % 180.0
    bg_hsv[:, :, 1] = np.clip(
        bg_hsv[:, :, 1] * float(np.random.uniform(0.6, 1.2)) + ref_hsv[0, 0, 1] * 0.25 * float(strength),
        0,
        255,
    )
    out = cv2.cvtColor(np.clip(bg_hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    h, w = out.shape[:2]
    wash = np.zeros_like(out, dtype=np.float32)
    c = np.asarray(ref_bgr, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = float(np.random.uniform(0, 2 * np.pi))
    g = ((xx - w / 2) * np.cos(ang) + (yy - h / 2) * np.sin(ang)) / max(1.0, float(np.abs((w + h) / 2)))
    wash += (c[None, None, :] * (0.5 + 0.5 * g)[..., None] * 0.25 * float(strength)).astype(np.float32)
    return np.clip(out.astype(np.float32) * 0.8 + wash * 0.2, 0, 255).astype(np.uint8)


def _apply_ink_modulation(main_layer, mode):
    if mode not in ("gradient", "stripe"):
        return main_layer
    arr = np.array(main_layer)
    alpha = arr[:, :, 3]
    m = alpha > 8
    if not m.any():
        return main_layer
    h = arr.shape[0]
    if mode == "gradient":
        t = np.linspace(0.55, 1.15, h, dtype=np.float32)[:, None]
        t = np.broadcast_to(t, (h, arr.shape[1]))
        for c in range(3):
            ch = arr[:, :, c].astype(np.float32)
            ch[m] = np.clip(ch[m] * t[m], 0, 255)
            arr[:, :, c] = ch.astype(np.uint8)
    else:
        yy, xx = np.mgrid[0 : arr.shape[0], 0 : arr.shape[1]].astype(np.float32)
        if np.random.rand() < 0.5:
            pat = (np.sin((xx + yy * 0.4) * 2 * np.pi / float(np.random.uniform(4, 9))) > 0).astype(np.float32)
        else:
            pat = (_screentone(arr.shape[0], arr.shape[1]) > 0.35).astype(np.float32)
        dim = (1.0 - float(np.random.uniform(0.35, 0.6)) * pat).astype(np.float32)
        for c in range(3):
            ch = arr[:, :, c].astype(np.float32)
            ch[m] *= dim[m]
            arr[:, :, c] = np.clip(ch, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _distress_rgba(main_layer, strength=0.5):
    arr = np.array(main_layer)
    h, w = arr.shape[:2]
    a = arr[:, :, 3].astype(np.float32)
    if (a > 8).sum() < 20:
        return main_layer
    n = max(1, int(float(strength) * float(np.random.randint(3, 9))))
    for _ in range(n):
        if np.random.rand() < 0.6:
            x0, y0 = int(np.random.randint(0, w)), int(np.random.randint(0, h))
            ang = float(np.random.uniform(0, 2 * np.pi))
            ln = float(np.random.uniform(min(h, w) * 0.2, min(h, w) * 0.9))
            x1, y1 = int(x0 + ln * np.cos(ang)), int(y0 + ln * np.sin(ang))
            cv2.line(a, (x0, y0), (x1, y1), 0, max(1, int(np.random.randint(1, 3))))
        else:
            cx, cy = int(np.random.randint(0, w)), int(np.random.randint(0, h))
            cv2.circle(a, (cx, cy), max(1, int(np.random.randint(2, 6))), 0, -1)
    arr[:, :, 3] = np.clip(a, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _draw_foreground_occluders_bgr(img_bgr, density=1.0):
    h, w = img_bgr.shape[:2]
    out = img_bgr
    if np.random.rand() < 0.45 * density:
        side = int(np.random.randint(0, 4))
        th = int(np.random.randint(2, 7))
        col = (0, 0, 0) if np.random.rand() < 0.8 else (255, 255, 255)
        if side == 0:
            cv2.line(out, (0, int(np.random.randint(0, h))), (w, int(np.random.randint(0, h))), col, th)
        elif side == 1:
            cv2.line(out, (int(np.random.randint(0, w)), 0), (int(np.random.randint(0, w)), h), col, th)
        elif side == 2:
            cv2.line(out, (0, 0), (w, h), col, th)
        else:
            cv2.rectangle(out, (0, 0), (w - 1, h - 1), col, th)
    n = int(np.random.randint(2, 7) * density)
    for _ in range(n):
        x0, y0 = int(np.random.randint(0, w)), int(np.random.randint(0, h))
        ang = float(np.random.uniform(0, 2 * np.pi))
        ln = float(np.random.uniform(min(h, w) * 0.4, max(h, w) * 1.1))
        x1, y1 = int(x0 + ln * np.cos(ang)), int(y0 + ln * np.sin(ang))
        gray = int(np.random.randint(0, 255))
        col = (gray, gray, gray) if out.ndim == 3 and out.shape[2] == 3 else gray
        cv2.line(out, (x0, y0), (x1, y1), col, int(np.random.choice([1, 1, 2, 3])))
    if np.random.rand() < 0.4 * density:
        dots = _screentone(h, w)
        f = out.astype(np.float32)
        f *= (1.0 - float(np.random.uniform(0.15, 0.4)) * dots)[..., None] if out.ndim == 3 else (1.0 - 0.3 * dots)
        out = np.clip(f, 0, 255).astype(np.uint8)
    return out


def _truncate_bgr(img, ink_box=None, bite_px=0, frac_range=TRUNC_FRAC_RANGE):
    h, w = img.shape[:2]
    f = float(np.random.uniform(*frac_range))
    side = int(np.random.randint(0, 4))
    want = int(h * f) if side in (0, 1) else int(w * f)
    if ink_box is not None:
        x0, y0, x1, y1 = ink_box
        room = {0: y0, 1: h - y1, 2: x0, 3: w - x1}[side]
        want = min(want, max(0, int(room)) + int(bite_px))
    if want < 2:
        return img
    if side == 0:
        out = img[want:, :, ...] if h - want >= 8 else img
    elif side == 1:
        out = img[: h - want, :, ...] if h - want >= 8 else img
    elif side == 2:
        out = img[:, want:, ...] if w - want >= 8 else img
    else:
        out = img[:, : w - want, ...] if w - want >= 8 else img
    return np.ascontiguousarray(out)


def _blur_rgba_premultiplied(layer, sigma, gain=1.0):
    arr = np.asarray(layer, dtype=np.float32)
    a = arr[:, :, 3:4] / 255.0
    pm = np.concatenate([arr[:, :, :3] * a, a], axis=2)
    pm = cv2.GaussianBlur(pm, (0, 0), float(sigma))
    a2 = pm[:, :, 3:4]
    rgb = np.where(a2 > 1e-6, pm[:, :, :3] / np.maximum(a2, 1e-6), 0.0)
    a2 = np.clip(a2 * float(gain), 0.0, 1.0)
    out = np.concatenate([rgb, a2 * 255.0], axis=2)
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))


def _sweep_layer(layer, dx, dy):
    arr = np.asarray(layer)
    h, w = arr.shape[:2]
    n = max(abs(int(dx)), abs(int(dy)), 1)
    out = np.zeros_like(arr)
    for k in range(n + 1):
        sx, sy = int(round(dx * k / n)), int(round(dy * k / n))
        ys0, ys1 = max(0, sy), min(h, h + sy)
        xs0, xs1 = max(0, sx), min(w, w + sx)
        if ys1 <= ys0 or xs1 <= xs0:
            continue
        dst = out[ys0:ys1, xs0:xs1]
        np.maximum(dst, arr[ys0 - sy : ys1 - sy, xs0 - sx : xs1 - sx], out=dst)
    return Image.fromarray(out)


def _scale_layer_alpha(layer, factor):
    arr = np.array(layer)
    arr[:, :, 3] = np.clip(arr[:, :, 3].astype(np.float32) * float(factor), 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _smooth_field(h, w, grid=4):
    coarse = np.random.uniform(-1.0, 1.0, (grid, grid)).astype(np.float32)
    return np.clip(cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC), -1.0, 1.0)


def _ink_realism(layer):
    if np.random.rand() >= INK_DENSITY_PROB and np.random.rand() >= INK_EDGE_PROB:
        return layer
    arr = np.array(layer)
    alpha = arr[:, :, 3]
    ink = alpha > 8
    if not ink.any():
        return layer
    h, w = alpha.shape
    a_f = alpha.astype(np.float32)
    if np.random.rand() < INK_DENSITY_PROB:
        depth = float(np.random.uniform(*INK_DENSITY_DEPTH))
        field = (_smooth_field(h, w, grid=int(np.random.randint(3, 7))) + 1.0) * 0.5
        a_f[ink] *= 1.0 - depth * field[ink]
    if np.random.rand() < INK_EDGE_PROB:
        edge = ink & (alpha < 247)
        n_edge = int(edge.sum())
        if n_edge:
            sigma = float(np.random.uniform(*INK_EDGE_SIGMA))
            a_f[edge] += np.random.normal(0.0, sigma, n_edge).astype(np.float32)
    arr[:, :, 3] = np.clip(a_f, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _scan_model_bgr(img, allow_spread=True):
    do_illum = np.random.rand() < SCAN_ILLUM_PROB
    do_spread = allow_spread and np.random.rand() < SCAN_SPREAD_PROB
    do_defocus = np.random.rand() < SCAN_DEFOCUS_PROB
    do_noise = np.random.rand() < SCAN_NOISE_PROB
    if not (do_illum or do_spread or do_defocus or do_noise):
        return img
    h, w = img.shape[:2]
    out = img
    if do_spread:
        out = cv2.erode(out, np.ones((3, 3), np.uint8))
    if do_defocus:
        out = cv2.GaussianBlur(out, (0, 0), float(np.random.uniform(*SCAN_DEFOCUS_SIGMA)))
    if not (do_illum or do_noise):
        return out
    out_f = out.astype(np.float32)
    if do_illum:
        depth = float(np.random.uniform(*SCAN_ILLUM_DEPTH))
        field = (_smooth_field(h, w, grid=3) + 1.0) * 0.5
        if out_f.ndim == 3:
            out_f *= (1.0 - depth * field)[..., None]
        else:
            out_f *= 1.0 - depth * field
    if do_noise:
        sigma = float(np.random.uniform(*SCAN_NOISE_SIGMA))
        noise = np.empty(out_f.shape, dtype=np.float32)
        cv2.randn(noise, 0.0, sigma)
        out_f += noise
    return np.clip(out_f, 0, 255).astype(np.uint8)


def _degrade_bgr(img, is_color, allow_blur=True, allow_scale=True):
    out = img
    if allow_scale and np.random.rand() < DEGRADE_SCALE_PROB and min(out.shape[:2]) >= 64:
        h, w = out.shape[:2]
        s = float(np.random.uniform(0.72, 0.92) if min(h, w) < 140 else np.random.uniform(0.60, 0.88))
        nh, nw = int(h * s), int(w * s)
        if min(nh, nw) >= 48:
            small = cv2.resize(out, (nw, nh), interpolation=cv2.INTER_AREA)
            out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    r = np.random.rand()
    if allow_blur and r < DEGRADE_BLUR_PROB * 0.6:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    elif r < DEGRADE_BLUR_PROB:
        k = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]], dtype=np.float32)
        amt = float(np.random.uniform(0.2, 0.6))
        sharp = cv2.filter2D(out, -1, k)
        out = np.clip(out.astype(np.float32) * (1 - amt) + sharp.astype(np.float32) * amt, 0, 255).astype(np.uint8)
    elif np.random.rand() < DEGRADE_SHARPEN_PROB:
        pass
    if is_color and np.random.rand() < DEGRADE_COLOR_JITTER_PROB:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] *= float(np.random.uniform(0.4, 1.6))
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * float(np.random.uniform(0.85, 1.15)), 0, 255)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    elif not is_color and np.random.rand() < 0.4:
        gain = float(np.random.uniform(0.85, 1.15))
        bias = float(np.random.uniform(-12, 12))
        out = np.clip(out.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
    if np.random.rand() < DEGRADE_JPEG_PROB:
        q = int(np.random.randint(25, 71))
        ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            out = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)
    if np.random.rand() < DEGRADE_PHOTO_PROB:
        h, w = out.shape[:2]
        ang = float(np.random.uniform(-3.0, 3.0))
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out


class Renderer:
    """Pillow-based renderer. Drop-in replacement for the old browser one."""

    def __init__(self, background_df=None, kana_bank=None, real_kana=False):
        self.background_df = background_df if background_df is not None else get_default_background_df()
        self.kana_bank = kana_bank
        self.real_kana = bool(real_kana)
        self.max_size = 600

    def render(self, lines, override_css_params=None):
        # Background/bubble sampling is random, so give a single layout a few
        # chances before rejecting it.  Layout-level failures (tiny text,
        # extreme aspect) are handled by the caller resampling text/params.
        last_error = None
        for _ in range(RENDER_ATTEMPTS):
            try:
                return self._render_once(lines, override_css_params)
            except DegenerateSampleError as exc:
                last_error = exc
        raise last_error

    def _render_once(self, lines, override_css_params=None):
        global _RENDER_COUNT
        _RENDER_COUNT += 1
        if _RENDER_COUNT % 2000 == 0:
            _trim_native_memory()

        # Decide draw_bubble BEFORE render_text so flat/unbubbled text always gets a
        # contrasting outline and never gets faint/low-contrast ink on busy manga art.
        pre_params = dict(override_css_params or {})
        draw_bubble = pre_params.get("draw_bubble", None)
        if draw_bubble is not None:
            draw_bubble = bool(draw_bubble)
        elif pre_params.get("sfx"):
            draw_bubble = False
        elif pre_params.get("bubble_prob", None) is not None:
            draw_bubble = bool(np.random.rand() < float(pre_params["bubble_prob"]))
        else:
            draw_bubble = bool(np.random.random() < 0.80)

        explicit_clean = pre_params.get("clean_bg", None)
        if explicit_clean is not None:
            clean_bg = bool(explicit_clean)
        elif (
            (override_css_params or {}).get("draw_bubble", None) is None
            and not pre_params.get("sfx")
            and np.random.rand() < NATIVE_CLEAN_BG_PROB
        ):
            clean_bg = True
        else:
            clean_bg = False

        hard_manga_bg = pre_params.get("hard_manga_bg", None)
        if hard_manga_bg is None:
            hard_manga_bg = (not clean_bg) and (not draw_bubble) and bool(np.random.rand() < NATIVE_HARD_MANGA_BG_PROB)
        else:
            hard_manga_bg = bool(hard_manga_bg)

        if clean_bg:
            draw_bubble = False
            pre_params["draw_bubble"] = False
            pre_params["faint"] = False
            pre_params.setdefault("stroke_size", 0)
            pre_params.setdefault("shadow_size", 0)
            pre_params.setdefault("clean_box_border", bool(np.random.rand() < 0.16))
            pre_params.setdefault("clean_bleedthrough", bool(np.random.rand() < 0.18))
        else:
            pre_params["draw_bubble"] = draw_bubble
            if not draw_bubble:
                pre_params["faint"] = False
                if int(pre_params.get("stroke_size") or 0) < 3:
                    pre_params["stroke_size"] = 3
                    if not pre_params.get("stroke_color"):
                        tc = str(pre_params.get("text_color", "black")).strip().lower()
                        pre_params["stroke_color"] = "black" if tc == "white" else "white"

        img, params = self.render_text(lines, pre_params)

        tight = bool(params.get("tight", bool(params.get("sfx"))))
        img, ink_box, quality = self.render_background(
            img,
            draw_bubble=draw_bubble,
            tight=tight,
            return_ink_box=True,
            return_info=True,
            clean_bg=clean_bg,
            clean_bg_color=params.get("clean_bg_color"),
            clean_margin=params.get("clean_margin"),
            clean_box_border=bool(params.get("clean_box_border", False)),
            clean_bleedthrough=bool(params.get("clean_bleedthrough", False)),
            hard_manga_bg=hard_manga_bg,
            no_invert=bool(params.get("no_invert", False)),
            bubble_style=params.get("bubble_style"),
            bubble_alpha=params.get("bubble_alpha"),
        )
        trunc_p = float(params.get("trunc_prob", TRUNC_PROB))
        if not clean_bg and not draw_bubble and np.random.rand() < trunc_p and min(img.shape[:2]) > 24:
            bite = TRUNC_INK_BITE_EM * float(params.get("font_size", 48))
            img = _truncate_bgr(img, ink_box=ink_box, bite_px=bite)
        occlude_p = float(params.get("fg_occlude_prob", 0.0 if clean_bg else FG_OCCLUDE_PROB))
        if np.random.rand() < occlude_p:
            img = _draw_foreground_occluders_bgr(img, density=float(np.random.uniform(0.7, 1.5)))
        pre_scale_h, pre_scale_w = img.shape[:2]
        img, warp_info = apply_hard_warps_bgr(
            img,
            params,
            is_clean=clean_bg,
            draw_bubble=draw_bubble,
            ink_box=ink_box,
        )
        if warp_info:
            params["applied_warps"] = warp_info
            # Track effective scale change if warp expanded canvas before max_size clamp
            pre_scale_h, pre_scale_w = img.shape[:2]
        color_tint = params.get("color_tint")
        if color_tint:
            from manga_ocr_dev.synthetic_data_generator.edgecases_ko import apply_color_tint_bgr

            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            img = apply_color_tint_bgr(img, color_tint, strength=params.get("color_tint_strength"))
        max_sz = int(params.get("max_size") or self.max_size)
        if max(img.shape[:2]) > max_sz:
            scale_dn = float(max_sz) / max(pre_scale_h, pre_scale_w)
            nw = max(1, int(round(pre_scale_w * scale_dn)))
            nh = max(1, int(round(pre_scale_h * scale_dn)))
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        final_scale = min(1.0, float(max_sz) / max(1, pre_scale_h, pre_scale_w))
        h, w = img.shape[:2]
        issues = []
        min_out_side = max(12, int(params.get("min_output_side", MIN_OUTPUT_SIDE)))
        if min(h, w) < min_out_side:
            issues.append(f"too small ({w}x{h})")
        aspect = max(h, w) / max(1, min(h, w))
        if aspect > MAX_OUTPUT_ASPECT:
            issues.append(f"extreme aspect ratio ({aspect:.1f}:1)")
        effective_font = float(params.get("font_size", 48)) * final_scale
        default_min_eff = (
            NATIVE_DENSE_MIN_EFFECTIVE_FONT
            if len(lines) >= 8
            else (CLEAN_BG_MIN_EFFECTIVE_FONT if (clean_bg or len(lines) >= 4) else MIN_EFFECTIVE_FONT)
        )
        min_eff_font = float(params.get("min_effective_font", default_min_eff))
        if effective_font < min_eff_font:
            issues.append(f"text too small after downscale ({effective_font:.1f}px < {min_eff_font:.1f}px)")
        visible_frac = float(quality.get("visible_frac", 1.0))
        if visible_frac < MIN_VISIBLE_TEXT_FRAC:
            issues.append(f"text has too little background contrast ({visible_frac:.2f})")
        if (
            not clean_bg
            and not bool(params.get("allow_thin_strip", False))
            and aspect > STRIP_ASPECT
            and (effective_font < 24.0 or visible_frac < 0.70)
        ):
            issues.append(f"thin strip without clear text ({aspect:.1f}:1, {effective_font:.1f}px, {visible_frac:.2f})")
        if issues:
            raise DegenerateSampleError("degenerate synthetic crop: " + ", ".join(issues))
        is_color = _params_are_color(params)
        if not is_color and img.ndim == 3:
            # Convert to grayscale BEFORE scan/blur/noise/JPEG so non-color crops process 3x fewer channels
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if clean_bg:
            img = degrade_clean_page_bgr(img, effective_font=effective_font, scan_model_fn=_scan_model_bgr)
        else:
            raw_scan = params.get("raw_scan_hard", None)
            has_ruby_markup = any("<ruby>" in ln for ln in lines)
            if raw_scan is not None:
                use_raw_scan = bool(raw_scan)
            else:
                use_raw_scan = (
                    (not has_ruby_markup)
                    and effective_font >= 24.0
                    and np.random.rand() < NATIVE_RAW_SCAN_PROB
                )
            if use_raw_scan:
                img = degrade_raw_manga_crop_bgr(
                    img, is_color=is_color, max_output_aspect=MAX_OUTPUT_ASPECT, scan_model_fn=_scan_model_bgr
                )
            else:
                img = _scan_model_bgr(img, allow_spread=draw_bubble)
                img = _degrade_bgr(
                    img,
                    is_color,
                    allow_blur=(effective_font >= 28.0),
                    allow_scale=(effective_font >= 32.0),
                )
        if is_color:
            return img, params
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img, params

    def render_text(self, lines, override_css_params=None, return_ink_mask=False):
        """Render text on a transparent background and return as BGRA image.

        When ``return_ink_mask=True``, returns ``(img_bgra, ink_mask_u8, params)``
        where ``ink_mask_u8`` captures only glyph, stroke, double-outline, and
        extrude ink alpha (excluding drop shadows and SFX speedline/burst decor).
        """
        sfx_hint = bool((override_css_params or {}).get("sfx", False))
        lang_hint = str((override_css_params or {}).get("lang", "ja"))
        params = self.get_random_css_params(sfx=sfx_hint, lang=lang_hint)
        if override_css_params:
            params.update(override_css_params)
            params["lang"] = str(params.get("lang", lang_hint))
            if (
                "text_color" in override_css_params
                and "color_mode" not in override_css_params
                and "text_colors" not in override_css_params
            ):
                params["color_mode"] = "solid"
            if params.get("color_mode", "solid") == "solid":
                params.pop("text_colors", None)
        skip_dark_outline = False
        if bool(params.get("clean_bg", False)) and params.get("clean_bg_color") is not None:
            _bg_c = params["clean_bg_color"]
            if isinstance(_bg_c, (tuple, list)) and len(_bg_c) >= 3:
                _bg_lum = 0.114 * float(_bg_c[0]) + 0.587 * float(_bg_c[1]) + 0.299 * float(_bg_c[2])
                skip_dark_outline = _bg_lum < 100.0
        if not skip_dark_outline:
            _ensure_legible_outline(params)

        sfx = bool(params.get("sfx", False))
        font_size = int(params.get("font_size", 48))
        font_path = params.get("font_path") or _default_font_path()
        vertical = bool(params.get("vertical", True))
        line_height = float(params.get("line_height", 0.5))
        upright = params.get("text_orientation", None) == "upright"
        stroke_size = int(params.get("stroke_size", 0) or 0)
        shadow_size = int(params.get("shadow_size", 0) or 0)
        letter_spacing = params.get("letter_spacing", None)
        letter_spacing_px = round(float(letter_spacing) * font_size) if letter_spacing else 0

        text_rgba = _normalize_color(params.get("text_color", "black"), "black")
        stroke_rgba = _normalize_color(params.get("stroke_color", "black"), "black")
        shadow_rgba = _normalize_color(params.get("shadow_color", "black"), "black")
        bg_rgba = _normalize_color(params.get("background_color", "transparent"), "transparent")

        irregular = bool(params.get("irregular", False)) and not sfx
        dialogue_wave = float(params.get("dialogue_wave", 0.0) or 0.0)
        glow_blur = float(params.get("glow_blur", 0.0) or 0.0)
        glow_spread = (
            int(params["glow_spread"])
            if params.get("glow_spread") is not None
            else (max(1, round(glow_blur * 0.45)) if glow_blur > 0.0 else 0)
        )
        pad = max(stroke_size, 3 * shadow_size, 2 if params.get("hollow") else 0, 0) + MIN_PAD
        if glow_blur > 0.0:
            pad += math.ceil(glow_blur * 2.2 + glow_spread)
        if dialogue_wave > 1e-4:
            pad += math.ceil(abs(dialogue_wave) * font_size * 1.4)
        if bool(params.get("bouten", False)):
            pad += math.ceil(font_size * 0.35)

        skip_tofu = bool(params.pop("_skip_tofu_check", False))
        parsed = [_parse_line(line) for line in lines]
        if not skip_tofu:
            _assert_no_tofu(parsed, font_path)
        dakuten_placement = str(params.get("dakuten_placement", "auto")).strip().lower()
        if any(ch in VOICING_MARKS for ln in lines for ch in ln) and any(
            is_attached_voicing_cluster(cl)
            for tokens in parsed
            for tok in tokens
            for part in tok[1:]
            if isinstance(part, str)
            for cl in _graphemes(_strip_tags(part))
        ):
            if dakuten_placement in ("loose", "semi_invalid", "misplaced", "invalid", "extreme"):
                pad += max(12, math.ceil(font_size * 0.56))
            else:
                pad += max(10, math.ceil(font_size * 0.48))

        if sfx:
            width, height, ops = self._layout_sfx(
                parsed,
                vertical=vertical,
                font_path=font_path,
                font_size=font_size,
                line_height=line_height,
                letter_spacing=letter_spacing,
                upright=upright,
                margin=BODY_MARGIN,
                pad=pad,
                char_scale_min=float(params.get("sfx_char_scale_min", SFX_CHAR_SCALE_RANGE[0])),
                char_scale_max=float(params.get("sfx_char_scale_max", SFX_CHAR_SCALE_RANGE[1])),
                curve=str(params.get("sfx_curve", "arc")),
                curve_amp=float(params.get("sfx_curve_amp", 0.3)),
                curve_sign=float(params.get("sfx_curve_sign", 1.0)),
                persp=float(params.get("sfx_persp", 0.2)),
                rotate=float(params.get("sfx_rotate", 14.0)),
                wobble=float(params.get("sfx_wobble", 0.05)),
                small_kana=bool(params.get("small_kana", True)),
                aspect=float(params.get("sfx_aspect", 0.0)),
                base_aspect=params.get("sfx_base_aspect"),
            )
        elif irregular:
            width, height, ops = self._layout_irregular(
                parsed,
                vertical=vertical,
                font_path=font_path,
                font_size=font_size,
                line_height=line_height,
                letter_spacing=letter_spacing,
                upright=upright,
                margin=BODY_MARGIN,
                pad=pad,
                line_scale_min=float(params.get("line_scale_min", LINE_SCALE_RANGE[0])),
                line_scale_max=float(params.get("line_scale_max", LINE_SCALE_RANGE[1])),
                line_shift=float(params.get("line_shift", LINE_SHIFT_EM)),
                char_scale_min=float(params.get("char_scale_min", CHAR_SCALE_RANGE[0])),
                char_scale_max=float(params.get("char_scale_max", CHAR_SCALE_RANGE[1])),
                char_jitter_prob=float(params.get("char_jitter_prob", CHAR_JITTER_PROB)),
                wobble=float(params.get("wobble", WOBBLE_EM)),
                rotate=float(params.get("rotate", ROTATE_DEG)),
                small_kana=bool(params.get("small_kana", True)),
                taper_end_prob=float(params.get("taper_end_prob", 0.0)),
                dialogue_wave=dialogue_wave,
                stroke_size=stroke_size,
            )
        else:
            ruby_size = max(8, round(font_size * RUBY_SCALE))
            font = _get_font(font_path, font_size)
            ruby_font = _get_font(font_path, ruby_size)
            width, height, ops = self._layout_uniform(
                parsed,
                vertical=vertical,
                font=font,
                ruby_font=ruby_font,
                font_size=font_size,
                ruby_size=ruby_size,
                line_height=line_height,
                letter_spacing_px=letter_spacing_px,
                upright=upright,
                margin=BODY_MARGIN,
                pad=pad,
                text_align=str(params.get("text_align", "left")),
                dialogue_wave=float(params.get("dialogue_wave", 0.0) or 0.0),
                stroke_size=stroke_size,
            )

        base = Image.new("RGBA", (width, height), bg_rgba)
        if sfx:
            decor = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            if bool(params.get("sfx_speedlines", False)):
                if str(params.get("sfx_speedline_style", "radial")) == "parallel":
                    lines_layer = _draw_parallel_speedlines_layer(
                        width, height, n_lines=int(params.get("sfx_speedline_n", 40)), color=(0, 0, 0, 255)
                    )
                else:
                    lines_layer = _draw_speedlines_layer(
                        width, height, n_lines=int(params.get("sfx_speedline_n", 40)), color=(0, 0, 0, 255)
                    )
                decor = Image.alpha_composite(decor, lines_layer)
            if bool(params.get("sfx_burst", False)):
                decor = Image.alpha_composite(decor, _draw_burst_layer(width, height, ops))
            base = Image.alpha_composite(base, decor)

        main_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        _assign_op_colors(ops, params)
        dakuten_style = str(params.get("dakuten_style", "auto"))
        for op in ops:
            if op.get("kind") == "char" and is_attached_voicing_cluster(op.get("ch", "")):
                op["_voicing_seed"] = int(np.random.randint(0, 2**31 - 1))
                op["_dakuten_style"] = dakuten_style
                op["_dakuten_placement"] = dakuten_placement
        kana_bank = self._attach_real_kana(ops, params, sfx=sfx, irregular=irregular)
        faint_k = float(params.get("faint_alpha", 0.65)) if bool(params.get("faint", False)) else 1.0
        if shadow_size > 0:
            shadow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            self._execute_ops(
                shadow_layer,
                ops,
                vertical=vertical,
                fill=shadow_rgba,
                stroke_width=stroke_size,
                stroke_fill=None,
                font_path=font_path,
                font_size=font_size,
                use_op_fill=False,
                lang=str(params.get("lang", "ja")),
                kana_bank=kana_bank,
            )
            shadow_layer = _blur_rgba_premultiplied(shadow_layer, shadow_size, gain=SHADOW_GLOW_GAIN)
            if faint_k < 1.0:
                shadow_layer = _scale_layer_alpha(shadow_layer, faint_k)
            base = Image.alpha_composite(base, shadow_layer)

        explicit_stroke_color = bool(override_css_params and "stroke_color" in override_css_params)
        hollow = bool(params.get("hollow", False))
        if hollow:
            if stroke_size <= 0:
                stroke_size = 2
            if not explicit_stroke_color and stroke_rgba[:3] == (255, 255, 255) and text_rgba[:3] != (255, 255, 255):
                stroke_rgba = text_rgba
        ink_texture = str(params.get("ink_texture", "solid"))

        extrude_layer = None
        if bool(params.get("extrude", False)):
            ref_fill = ops[0].get("fill", text_rgba) if ops else text_rgba
            ext_rgb = (0, 0, 0) if _relative_luminance(ref_fill) > 0.12 else (110, 110, 110)
            ext_fill = (*ext_rgb, 255)
            extrude_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            extrude_ops = [{**op, "fill": ext_fill, "stroke": ext_fill} for op in ops]
            self._execute_ops(
                extrude_layer,
                extrude_ops,
                vertical=vertical,
                fill=ext_fill,
                stroke_width=stroke_size,
                stroke_fill=ext_fill,
                font_path=font_path,
                font_size=font_size,
                use_op_fill=True,
                lang=str(params.get("lang", "ja")),
                kana_bank=kana_bank,
            )
            mag = int(np.clip(round(font_size * float(np.random.uniform(0.05, 0.11))), 2, 9))
            dx = mag * int(np.random.choice([-1, 1]))
            dy = mag * int(np.random.choice([-1, 1]))
            extrude_layer = _sweep_layer(extrude_layer, dx, dy)
            if faint_k < 1.0:
                extrude_layer = _scale_layer_alpha(extrude_layer, faint_k)
            base = Image.alpha_composite(base, extrude_layer)

        outer_layer = None
        if sfx and bool(params.get("sfx_double_outline", False)) and stroke_size > 0:
            outer_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            self._execute_ops(
                outer_layer,
                ops,
                vertical=vertical,
                fill=text_rgba,
                stroke_width=stroke_size + SFX_OUTER_RING,
                stroke_fill=(0, 0, 0, 255),
                font_path=font_path,
                font_size=font_size,
                use_op_fill=True,
                edge_override=(0, 0, 0, 255),
                lang=str(params.get("lang", "ja")),
                kana_bank=kana_bank,
            )
            if faint_k < 1.0:
                outer_layer = _scale_layer_alpha(outer_layer, faint_k)
            base = Image.alpha_composite(base, outer_layer)

        if hollow:
            hollow_ops = [{**op, "fill": (0, 0, 0, 0)} for op in ops]
            self._execute_ops(
                main_layer,
                hollow_ops,
                vertical=vertical,
                fill=(0, 0, 0, 0),
                stroke_width=max(2, stroke_size),
                stroke_fill=stroke_rgba,
                font_path=font_path,
                font_size=font_size,
                use_op_fill=True,
                edge_override=stroke_rgba,
                lang=str(params.get("lang", "ja")),
                kana_bank=kana_bank,
            )
        else:
            self._execute_ops(
                main_layer,
                ops,
                vertical=vertical,
                fill=text_rgba,
                stroke_width=stroke_size,
                stroke_fill=stroke_rgba if stroke_size > 0 else None,
                font_path=font_path,
                font_size=font_size,
                use_op_fill=True,
                lang=str(params.get("lang", "ja")),
                kana_bank=kana_bank,
            )
        if ink_texture in ("gradient", "stripe"):
            main_layer = _apply_ink_modulation(main_layer, ink_texture)
        if bool(params.get("distress", False)):
            main_layer = _distress_rgba(main_layer, strength=float(params.get("distress_strength", 0.5)))
        main_layer = _ink_realism(main_layer)
        if bool(params.get("faint", False)):
            arr = np.array(main_layer)
            arr[:, :, 3] = (arr[:, :, 3].astype(np.float32) * faint_k).astype(np.uint8)
            main_layer = Image.fromarray(arr)

        # Optional soft outer Gaussian glow/halo (strictly outside ink_mask and GT).
        if glow_blur > 0.0:
            glow_alpha_scale = float(np.clip(params.get("glow_alpha", 0.85), 0.05, 1.0))
            default_glow = "white" if _needs_dark_outline(text_rgba) else "black"
            glow_rgba = _normalize_color(params.get("glow_color", default_glow), default_glow)
            g_src = np.array(main_layer.getchannel("A"), dtype=np.uint8)
            if glow_spread > 0:
                k_sz = glow_spread * 2 + 1
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
                g_src = cv2.dilate(g_src, kernel)
            g_blur = cv2.GaussianBlur(g_src.astype(np.float32), (0, 0), sigmaX=glow_blur, sigmaY=glow_blur)
            g_a = np.clip(g_blur * glow_alpha_scale, 0, 255).astype(np.uint8)
            g_arr = np.empty((height, width, 4), dtype=np.uint8)
            g_arr[:, :, 0] = glow_rgba[0]
            g_arr[:, :, 1] = glow_rgba[1]
            g_arr[:, :, 2] = glow_rgba[2]
            g_arr[:, :, 3] = g_a
            base = Image.alpha_composite(base, Image.fromarray(g_arr, mode="RGBA"))

        base = Image.alpha_composite(base, main_layer)

        # Non-glyph emphasis marks (bouten / 傍点) go strictly onto `base` (never `ink_mask` or GT).
        if bool(params.get("bouten", False)):
            from manga_ocr_dev.synthetic_data_generator.edgecases_extra import draw_bouten_decor_on_layer

            draw_bouten_decor_on_layer(
                base,
                ops,
                vertical=vertical,
                font_size=font_size,
                fill_rgba=text_rgba,
                prob=float(params.get("bouten_prob", 0.55)),
            )

        ink = None
        if sfx or return_ink_mask:
            ink_alpha = main_layer.getchannel("A")
            if outer_layer is not None:
                ink_alpha = ImageChops.lighter(ink_alpha, outer_layer.getchannel("A"))
            if extrude_layer is not None:
                ink_alpha = ImageChops.lighter(ink_alpha, extrude_layer.getchannel("A"))
            ink = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            ink.putalpha(ink_alpha)

        if sfx:
            block_rotate = float(params.get("sfx_block_rotate", 0.0))
            if block_rotate:
                base = base.rotate(block_rotate, resample=Image.BICUBIC, expand=True, fillcolor=(0, 0, 0, 0))
                ink = ink.rotate(block_rotate, resample=Image.BICUBIC, expand=True, fillcolor=(0, 0, 0, 0))

        slant = float(params.get("slant", 0.0))
        if slant:
            base = _shear_layer(base, slant)
            if ink is not None:
                ink = _shear_layer(ink, slant)

        if sfx and ink is not None:
            a = ink.getchannel("A").point(lambda v: 255 if v > SFX_INK_ALPHA_THRESHOLD else 0)
            bbox = a.getbbox()
            if bbox is not None:
                if glow_blur > 0.0:
                    gpad = math.ceil(glow_blur * 1.8 + glow_spread)
                    bx0 = max(0, bbox[0] - gpad)
                    by0 = max(0, bbox[1] - gpad)
                    bx1 = min(base.width, bbox[2] + gpad)
                    by1 = min(base.height, bbox[3] + gpad)
                    bbox = (bx0, by0, bx1, by1)
                base = base.crop(bbox)
                ink = ink.crop(bbox)

        img = cv2.cvtColor(np.asarray(base), cv2.COLOR_RGBA2BGRA)
        if return_ink_mask:
            ink_mask = np.ascontiguousarray(np.array(ink.getchannel("A"), dtype=np.uint8))
            return img, ink_mask, params
        return img, params

    def _attach_real_kana(self, ops, params, *, sfx=False, irregular=False):
        """Attach real-kana glyphs to eligible ops; return the bank or None.

        Opt-in only: enabled with ``real_kana=True`` on the renderer or in the
        per-sample params.  Disabled for non-Japanese text.  SFX keeps the
        decorative fonts unless ``real_kana_sfx`` is set explicitly.
        """

        if sfx and not bool(params.get("real_kana_sfx", False)):
            return None
        if str(params.get("lang", "ja")).lower() not in {"ja", "japanese", "jp"}:
            return None
        enabled = params.get("real_kana", None)
        if enabled is None:
            enabled = getattr(self, "real_kana", False)
        if not enabled:
            return None
        bank = getattr(self, "kana_bank", None)
        if isinstance(bank, (str, os.PathLike)):
            bank = _get_real_kana_bank(bank)
        if bank is None:
            bank = _get_real_kana_bank(params.get("kana_bank_root"))
        if bank is None or len(bank) == 0:
            return None
        cfg = getattr(bank, "cfg", None)
        try:
            from manga_ocr_dev.real_kana.bank import attach_real_kana

            seed = params.get("real_kana_seed", None)
            rng = np.random.default_rng(int(seed)) if seed is not None else np.random
            stats = attach_real_kana(ops, bank, cfg=cfg, rng=rng, lang="ja")
            params["real_kana_stats"] = {
                "attached": stats["attached"],
                "skipped": stats["skipped"],
            }
        except Exception as exc:  # noqa: BLE001
            # A missing/broken bank must never break normal rendering.
            log.warning("real-kana rendering failed, using fonts: %s", exc)
            return None
        return bank

    @staticmethod
    def _resolve_ruby_layout(groups, ruby_size, *, vertical):
        """Resolve per-line ruby positions preventing adjacent collisions and edge clipping.

        ``groups`` is a list of dicts produced for one line, each containing:
        - ``base_ops``: list of base glyph/tcy ops in main-axis order
        - ``ruby_ops``: list of ruby glyph ops (empty for non-ruby tokens)
        - ``r_start`` / ``r_end``: ideal ruby span along the main axis (for ruby tokens)
        - ``b_start`` / ``b_end``: base span along the main axis

        Returns ``(all_ops, span_length)`` shifted so ``min(b_start, r_start) >= 0``.
        """
        if not groups:
            return [], 0.0

        ruby_run_gap = max(3.0, round(ruby_size * 0.30))
        coord_key = "cy" if vertical else "cx"
        accum_shift = 0.0
        prev_r_end: float | None = None

        for grp in groups:
            if accum_shift:
                for op in grp["base_ops"]:
                    op[coord_key] += accum_shift
                for op in grp["ruby_ops"]:
                    op[coord_key] += accum_shift
                grp["b_start"] += accum_shift
                grp["b_end"] += accum_shift
                if grp["ruby_ops"]:
                    grp["r_start"] += accum_shift
                    grp["r_end"] += accum_shift

            if grp["ruby_ops"]:
                if prev_r_end is not None:
                    overlap = (prev_r_end + ruby_run_gap) - grp["r_start"]
                    if overlap > 0.0:
                        accum_shift += overlap
                        for op in grp["base_ops"]:
                            op[coord_key] += overlap
                        for op in grp["ruby_ops"]:
                            op[coord_key] += overlap
                        grp["b_start"] += overlap
                        grp["b_end"] += overlap
                        grp["r_start"] += overlap
                        grp["r_end"] += overlap
                prev_r_end = grp["r_end"]

        min_pos = min(
            min(grp["b_start"], grp["r_start"]) if grp["ruby_ops"] else grp["b_start"]
            for grp in groups
        )
        max_pos = max(
            max(grp["b_end"], grp["r_end"]) if grp["ruby_ops"] else grp["b_end"]
            for grp in groups
        )
        shift_origin = -min_pos if min_pos < 0.0 else 0.0

        all_ops = []
        for grp in groups:
            for op in grp["base_ops"]:
                if shift_origin:
                    op[coord_key] += shift_origin
                all_ops.append(op)
            for op in grp["ruby_ops"]:
                if shift_origin:
                    op[coord_key] += shift_origin
                all_ops.append(op)
        return all_ops, max_pos + shift_origin

    @staticmethod
    def _apply_dialogue_wave(ops, n_lines, vertical, font_size, dialogue_wave):
        """Apply sinusoidal wave across base chars while keeping ruby locked to its base."""
        if dialogue_wave <= 1e-4 or not ops:
            return
        wave_amp = float(dialogue_wave) * font_size
        for li in range(n_lines):
            phase = float(np.random.uniform(0.0, 2.0 * math.pi))
            freq = float(np.random.uniform(0.55, 1.35))
            line_ops = [o for o in ops if o.get("line") == li]
            base_ops = [o for o in line_ops if not o.get("is_ruby")]
            n_base = max(1, len(base_ops))
            group_offsets: dict[int, list[float]] = {}
            for k, op in enumerate(base_ops):
                t = k / float(n_base)
                off = math.sin(2.0 * math.pi * freq * t + phase) * wave_amp
                rg = op.get("_ruby_group")
                jit = 0.0 if rg is not None else float(np.random.uniform(-0.35, 0.35)) * wave_amp
                delta = off + jit
                if vertical:
                    op["cx"] += delta
                else:
                    op["cy"] += delta
                if rg is not None:
                    group_offsets.setdefault(rg, []).append(delta)
            for op in line_ops:
                if op.get("is_ruby"):
                    rg = op.get("_ruby_group")
                    vals = group_offsets.get(rg)
                    delta = sum(vals) / len(vals) if vals else 0.0
                    if vertical:
                        op["cx"] += delta
                    else:
                        op["cy"] += delta

    @staticmethod
    def _layout_uniform(
        parsed,
        vertical,
        font,
        ruby_font,
        font_size,
        ruby_size,
        line_height,
        letter_spacing_px,
        upright,
        margin,
        pad,
        text_align="left",
        dialogue_wave=0.0,
        stroke_size=0,
    ):
        pitch_base = round(font_size * (1.0 + line_height))
        ruby_gap = max(2, min(8, round(font_size * 0.08))) + (max(1, round(stroke_size * 0.45)) if stroke_size else 0)
        inter_gap = max(RUBY_GAP, round(font_size * 0.16)) + (int(stroke_size) if stroke_size else 0)
        ops = []

        if vertical:
            has_ruby = [any(tok[0] == "ruby" for tok in tokens) for tokens in parsed]
            pitches = [
                max(pitch_base, font_size + (ruby_size + ruby_gap if r else 0) + inter_gap)
                for r in has_ruby
            ]
            # First pass: resolve per-line base & ruby positions so overhangs never collide or clip.
            line_data = []
            max_line_h = 0.0
            for li, (tokens, ruby) in enumerate(zip(parsed, has_ruby)):
                groups = []
                y = 0.0
                rg_id = 0
                for tok in tokens:
                    if tok[0] == "text":
                        b_ops = []
                        b_start = y
                        for ch in _graphemes(_strip_tags(tok[1])):
                            cy = y + font_size / 2
                            b_ops.append(_char_op(ch, 0.0, cy, font, vertical, upright, cell=font_size))
                            y += font_size
                        if b_ops:
                            groups.append({"base_ops": b_ops, "ruby_ops": [], "b_start": b_start, "b_end": y})
                    elif tok[0] == "ruby":
                        base = _graphemes(_strip_tags(tok[1]))
                        rt = _graphemes(_strip_tags(tok[2]))
                        b_start = y
                        block_h = len(base) * font_size
                        total_rt_h = len(rt) * ruby_size
                        r_start = y + (block_h - total_rt_h) / 2
                        ry = r_start
                        b_ops = []
                        r_ops = []
                        for ch in base:
                            cy = y + font_size / 2
                            op = _char_op(ch, 0.0, cy, font, vertical, upright, cell=font_size)
                            op["_ruby_group"] = rg_id
                            b_ops.append(op)
                            y += font_size
                        for ch in rt:
                            r_ops.append(
                                {
                                    "kind": "char",
                                    "ch": ch,
                                    "cx": 0.0,
                                    "cy": ry + ruby_size / 2,
                                    "font": ruby_font,
                                    "cell": ruby_size,
                                    "rotate": False,
                                    "ttb": vertical and not is_ascii(ch[0]),
                                    "is_ruby": True,
                                    "_ruby_group": rg_id,
                                }
                            )
                            ry += ruby_size
                        groups.append(
                            {
                                "base_ops": b_ops,
                                "ruby_ops": r_ops,
                                "b_start": b_start,
                                "b_end": y,
                                "r_start": r_start,
                                "r_end": r_start + total_rt_h,
                            }
                        )
                        rg_id += 1
                    elif tok[0] == "tcy":
                        b_start = y
                        cy = y + font_size / 2
                        b_ops = [{"kind": "tcy", "text": _strip_tags(tok[1]), "cx": 0.0, "cy": cy, "cell": font_size}]
                        y += font_size
                        groups.append({"base_ops": b_ops, "ruby_ops": [], "b_start": b_start, "b_end": y})
                line_ops, line_h = Renderer._resolve_ruby_layout(groups, ruby_size, vertical=True)
                line_data.append((line_ops, ruby))
                if line_h > max_line_h:
                    max_line_h = line_h

            height = max(1, math.ceil(max_line_h) + 2 * margin + 2 * pad)
            width = max(1, sum(pitches) + 2 * margin + 2 * pad)

            slot_right = width - margin - pad
            y_top = margin + pad
            for li, ((line_ops, ruby), pitch) in enumerate(zip(line_data, pitches)):
                slot_left = slot_right - pitch
                base_cx = slot_right - (ruby_size + ruby_gap if ruby else 0) - font_size / 2
                ruby_cx = slot_right - ruby_size / 2
                for op in line_ops:
                    op["cx"] = ruby_cx if op.get("is_ruby") else base_cx
                    op["cy"] += y_top
                    op["line"] = li
                ops.extend(line_ops)
                slot_right = slot_left
        else:
            has_ruby = [any(tok[0] == "ruby" for tok in tokens) for tokens in parsed]
            pitches = [
                max(pitch_base, font_size + (ruby_size + ruby_gap if r else 0) + inter_gap)
                for r in has_ruby
            ]
            line_data = []
            max_line_w = 0.0
            for li, (tokens, ruby) in enumerate(zip(parsed, has_ruby)):
                groups = []
                x = 0.0
                rg_id = 0
                for tok in tokens:
                    if tok[0] == "text":
                        b_ops = []
                        b_start = x
                        for ch in _graphemes(_strip_tags(tok[1])):
                            adv = _advance(font, ch, letter_spacing_px)
                            b_ops.append(
                                {
                                    "kind": "char",
                                    "ch": ch,
                                    "cx": x + adv / 2,
                                    "cy": 0.0,
                                    "font": font,
                                    "cell": font_size,
                                    "rotate": False,
                                    "ttb": False,
                                }
                            )
                            x += adv
                        if b_ops:
                            groups.append({"base_ops": b_ops, "ruby_ops": [], "b_start": b_start, "b_end": x})
                    elif tok[0] == "ruby":
                        base = _graphemes(_strip_tags(tok[1]))
                        rt = _graphemes(_strip_tags(tok[2]))
                        b_start = x
                        base_advs = [_advance(font, ch, letter_spacing_px) for ch in base]
                        block_w = sum(base_advs)
                        visual_w = block_w - (letter_spacing_px if base else 0)
                        rt_advs = [_advance(ruby_font, ch, 0) for ch in rt]
                        total_rt_w = sum(rt_advs)
                        r_start = x + (visual_w - total_rt_w) / 2
                        rx = r_start
                        b_ops = []
                        r_ops = []
                        for ch, adv in zip(base, base_advs):
                            b_ops.append(
                                {
                                    "kind": "char",
                                    "ch": ch,
                                    "cx": x + adv / 2,
                                    "cy": 0.0,
                                    "font": font,
                                    "cell": font_size,
                                    "rotate": False,
                                    "ttb": False,
                                    "_ruby_group": rg_id,
                                }
                            )
                            x += adv
                        for ch, adv in zip(rt, rt_advs):
                            r_ops.append(
                                {
                                    "kind": "char",
                                    "ch": ch,
                                    "cx": rx + adv / 2,
                                    "cy": 0.0,
                                    "font": ruby_font,
                                    "cell": ruby_size,
                                    "rotate": False,
                                    "ttb": False,
                                    "is_ruby": True,
                                    "_ruby_group": rg_id,
                                }
                            )
                            rx += adv
                        groups.append(
                            {
                                "base_ops": b_ops,
                                "ruby_ops": r_ops,
                                "b_start": b_start,
                                "b_end": x,
                                "r_start": r_start,
                                "r_end": r_start + total_rt_w,
                            }
                        )
                        rg_id += 1
                    elif tok[0] == "tcy":
                        b_ops = []
                        b_start = x
                        for ch in _graphemes(_strip_tags(tok[1])):
                            adv = _advance(font, ch, letter_spacing_px)
                            b_ops.append(
                                {
                                    "kind": "char",
                                    "ch": ch,
                                    "cx": x + adv / 2,
                                    "cy": 0.0,
                                    "font": font,
                                    "cell": font_size,
                                    "rotate": False,
                                    "ttb": False,
                                }
                            )
                            x += adv
                        if b_ops:
                            groups.append({"base_ops": b_ops, "ruby_ops": [], "b_start": b_start, "b_end": x})
                line_ops, line_w = Renderer._resolve_ruby_layout(groups, ruby_size, vertical=False)
                line_data.append((line_ops, ruby, line_w))
                if line_w > max_line_w:
                    max_line_w = line_w

            width = max(1, math.ceil(max_line_w) + 2 * margin + 2 * pad)
            height = max(1, sum(pitches) + 2 * margin + 2 * pad)

            x_left = margin + pad
            slot_top = margin + pad
            for li, ((line_ops, ruby, line_w), pitch) in enumerate(zip(line_data, pitches)):
                base_cy = slot_top + (ruby_size + ruby_gap if ruby else 0) + font_size / 2
                ruby_cy = slot_top + ruby_size / 2
                if text_align == "center":
                    x_off = x_left + (max_line_w - line_w) / 2.0
                elif text_align == "right":
                    x_off = x_left + (max_line_w - line_w)
                else:
                    x_off = x_left
                for op in line_ops:
                    op["cx"] += x_off
                    op["cy"] = ruby_cy if op.get("is_ruby") else base_cy
                    op["line"] = li
                ops.extend(line_ops)
                slot_top += pitch

        Renderer._apply_dialogue_wave(ops, len(parsed), vertical, font_size, dialogue_wave)
        return width, height, ops

    @staticmethod
    def _layout_irregular(
        parsed,
        vertical,
        font_path,
        font_size,
        line_height,
        letter_spacing,
        upright,
        margin,
        pad,
        line_scale_min=LINE_SCALE_RANGE[0],
        line_scale_max=LINE_SCALE_RANGE[1],
        line_shift=LINE_SHIFT_EM,
        char_scale_min=CHAR_SCALE_RANGE[0],
        char_scale_max=CHAR_SCALE_RANGE[1],
        char_jitter_prob=CHAR_JITTER_PROB,
        wobble=WOBBLE_EM,
        rotate=ROTATE_DEG,
        small_kana=True,
        taper_end_prob=0.0,
        dialogue_wave=0.0,
        stroke_size=0,
    ):
        n_lines = len(parsed)
        line_scales = [float(np.random.uniform(line_scale_min, line_scale_max)) for _ in range(n_lines)]
        line_fs = [max(MIN_CHAR_SIZE, round(font_size * s)) for s in line_scales]
        line_jitter = [bool(np.random.rand() < char_jitter_prob) for _ in range(n_lines)]
        raw_starts = [float(np.random.uniform(-line_shift, line_shift)) * font_size for _ in range(n_lines)]

        spacing_em = float(letter_spacing) if letter_spacing else 0.0

        def scaled_font(size):
            return _get_font(font_path, max(MIN_CHAR_SIZE, int(size)))

        def char_spec(ch, fs, jitter_on):
            scale = 1.0
            if small_kana and ch[0] in SMALL_KANA:
                scale *= float(np.random.uniform(*SMALL_KANA_SCALE))
            if jitter_on:
                scale *= float(np.random.uniform(char_scale_min, char_scale_max))
            size = max(MIN_CHAR_SIZE, round(fs * scale))
            angle = float(np.random.uniform(-rotate, rotate)) if rotate else 0.0
            cross = float(np.random.uniform(-wobble, wobble)) * fs if wobble else 0.0
            return scaled_font(size), size, angle, cross

        pitches = []
        ruby_sizes = []
        segments_per_line = []
        lengths = []
        for li, tokens in enumerate(parsed):
            fs = line_fs[li]
            ruby_size = max(MIN_CHAR_SIZE, round(fs * RUBY_SCALE))
            ruby_sizes.append(ruby_size)
            sp = round(spacing_em * fs)
            has_ruby = any(tok[0] == "ruby" for tok in tokens)
            pitch = round(fs * (1.0 + line_height))
            if has_ruby:
                pitch = max(pitch, fs + ruby_size + 2 * RUBY_GAP)
            else:
                pitch = max(pitch, fs + RUBY_GAP)
            pitches.append(pitch)
            base_font = scaled_font(fs)
            rt_font = scaled_font(ruby_size)

            segments = []
            total = 0
            for tok in tokens:
                if tok[0] == "text":
                    gs = _graphemes(_strip_tags(tok[1]))
                    n_g = len(gs)
                    taper_k = 0
                    if taper_end_prob > 0.0 and n_g >= 5 and np.random.rand() < taper_end_prob:
                        # Shrink last 1-3 trailing kana/vowel/exclamation chars (fading emotional repeats)
                        k_cand = 0
                        for ch_tail in reversed(gs):
                            cp = ord(ch_tail[0])
                            is_kana = (0x3041 <= cp <= 0x3096) or (0x30A1 <= cp <= 0x30FC)
                            if is_kana or ch_tail in ("！", "!", "？", "?"):
                                k_cand += 1
                                if k_cand >= 3:
                                    break
                            else:
                                break
                        if k_cand:
                            taper_k = min(k_cand, n_g - 3, int(np.random.randint(1, k_cand + 1)))
                    specs = []
                    seg_len = 0
                    for gi, ch in enumerate(gs):
                        font, cell, angle, cross = char_spec(ch, fs, line_jitter[li])
                        if taper_k and gi >= n_g - taper_k:
                            step = gi - (n_g - taper_k) + 1
                            shrink = max(0.56, 1.0 - 0.14 * step - float(np.random.uniform(0.0, 0.06)))
                            cell = max(MIN_CHAR_SIZE, round(cell * shrink))
                            font = scaled_font(cell)
                        adv = (cell + sp) if vertical else _advance(font, ch, sp)
                        specs.append((ch, font, cell, adv, angle, cross))
                        seg_len += adv
                    segments.append(("chars", specs, seg_len))
                    total += seg_len
                elif tok[0] == "ruby":
                    base = _graphemes(_strip_tags(tok[1]))
                    rt = _graphemes(_strip_tags(tok[2]))
                    if vertical:
                        base_advs = [fs + sp for _ in base]
                        rt_len = len(rt) * ruby_size
                    else:
                        base_advs = [_advance(base_font, ch, sp) for ch in base]
                        rt_len = sum(_advance(rt_font, ch, 0) for ch in rt)
                    seg_len = sum(base_advs)
                    segments.append(("ruby", base, rt, base_advs, seg_len, rt_len))
                    total += seg_len
                elif tok[0] == "tcy":
                    text = _strip_tags(tok[1])
                    if vertical:
                        adv = fs + sp
                    else:
                        adv = sum(_advance(base_font, ch, 0) for ch in text) + sp
                    angle = float(np.random.uniform(-rotate, rotate)) if rotate else 0.0
                    cross = float(np.random.uniform(-wobble, wobble)) * fs if wobble else 0.0
                    segments.append(("tcy", text, adv, angle, cross))
                    total += adv
            segments_per_line.append(segments)
            lengths.append(total)

        min_start = min(raw_starts, default=0.0)
        starts = [s - min_start for s in raw_starts]
        ends = [s + ln for s, ln in zip(starts, lengths)]
        inner = max(ends, default=0)

        max_fs = max(line_fs, default=font_size)
        wob_px = abs(wobble) * max_fs
        rot_px = math.sin(math.radians(abs(rotate))) * max_fs if rotate else 0.0
        pad_irr = pad + math.ceil(wob_px + rot_px)

        ops = []
        if vertical:
            line_data = []
            resolved_lengths = []
            for li, (fs, ruby_size) in enumerate(zip(line_fs, ruby_sizes)):
                has_ruby = any(tok[0] == "ruby" for tok in parsed[li])
                base_font = scaled_font(fs)
                rt_font = scaled_font(ruby_size)
                groups = []
                y = 0.0
                rg_id = 0
                for seg in segments_per_line[li]:
                    if seg[0] == "chars":
                        b_ops = []
                        b_start = y
                        for ch, font, cell, adv, angle, cross in seg[1]:
                            cy = y + adv / 2
                            b_ops.append(_char_op_ex(ch, cross, cy, font, cell, angle, vertical, upright))
                            y += adv
                        if b_ops:
                            groups.append({"base_ops": b_ops, "ruby_ops": [], "b_start": b_start, "b_end": y})
                    elif seg[0] == "ruby":
                        _, base, rt, base_advs, seg_len, rt_len = seg
                        b_start = y
                        r_start = y + (seg_len - rt_len) / 2
                        ry = r_start
                        b_ops = []
                        r_ops = []
                        for ch, adv in zip(base, base_advs):
                            cy = y + adv / 2
                            op = _char_op_ex(ch, 0.0, cy, base_font, fs, 0.0, vertical, upright)
                            op["_ruby_group"] = rg_id
                            b_ops.append(op)
                            y += adv
                        for ch in rt:
                            r_ops.append(
                                {
                                    "kind": "char",
                                    "ch": ch,
                                    "cx": 0.0,
                                    "cy": ry + ruby_size / 2,
                                    "font": rt_font,
                                    "cell": ruby_size,
                                    "angle": 0.0,
                                    "rotate": False,
                                    "ttb": vertical and not is_ascii(ch[0]),
                                    "is_ruby": True,
                                    "_ruby_group": rg_id,
                                }
                            )
                            ry += ruby_size
                        groups.append(
                            {
                                "base_ops": b_ops,
                                "ruby_ops": r_ops,
                                "b_start": b_start,
                                "b_end": y,
                                "r_start": r_start,
                                "r_end": r_start + rt_len,
                            }
                        )
                        rg_id += 1
                    elif seg[0] == "tcy":
                        _, text, adv, angle, cross = seg
                        b_start = y
                        cy = y + adv / 2
                        b_ops = [{"kind": "tcy", "text": text, "cx": cross, "cy": cy, "cell": fs, "angle": angle}]
                        y += adv
                        groups.append({"base_ops": b_ops, "ruby_ops": [], "b_start": b_start, "b_end": y})
                line_ops, line_len = Renderer._resolve_ruby_layout(groups, ruby_size, vertical=True)
                line_data.append((line_ops, has_ruby))
                resolved_lengths.append(line_len)

            inner = max((s + ln for s, ln in zip(starts, resolved_lengths)), default=0)
            width = max(1, sum(pitches) + 2 * margin + 2 * pad_irr)
            height = max(1, math.ceil(inner) + 2 * margin + 2 * pad_irr)
            slot_right = width - margin - pad_irr
            y_top = margin + pad_irr
            for li, ((line_ops, has_ruby), pitch, fs, ruby_size, start) in enumerate(
                zip(line_data, pitches, line_fs, ruby_sizes, starts)
            ):
                slot_left = slot_right - pitch
                ruby_gap = max(2, min(8, round(fs * 0.08))) + (max(1, round(stroke_size * 0.45)) if stroke_size else 0)
                base_cx = slot_right - (ruby_size + ruby_gap if has_ruby else 0) - fs / 2
                ruby_cx = slot_right - ruby_size / 2
                for op in line_ops:
                    op["cx"] = ruby_cx if op.get("is_ruby") else base_cx + op["cx"]
                    op["cy"] += y_top + start
                    op["line"] = li
                ops.extend(line_ops)
                slot_right = slot_left
        else:
            line_data = []
            resolved_lengths = []
            for li, (fs, ruby_size) in enumerate(zip(line_fs, ruby_sizes)):
                has_ruby = any(tok[0] == "ruby" for tok in parsed[li])
                base_font = scaled_font(fs)
                rt_font = scaled_font(ruby_size)
                sp = round(spacing_em * fs)
                groups = []
                x = 0.0
                rg_id = 0
                for seg in segments_per_line[li]:
                    if seg[0] == "chars":
                        b_ops = []
                        b_start = x
                        for ch, font, cell, adv, angle, cross in seg[1]:
                            b_ops.append(
                                {
                                    "kind": "char",
                                    "ch": ch,
                                    "cx": x + adv / 2,
                                    "cy": cross,
                                    "font": font,
                                    "cell": cell,
                                    "angle": angle,
                                    "rotate": False,
                                    "ttb": False,
                                }
                            )
                            x += adv
                        if b_ops:
                            groups.append({"base_ops": b_ops, "ruby_ops": [], "b_start": b_start, "b_end": x})
                    elif seg[0] == "ruby":
                        _, base, rt, base_advs, seg_len, rt_len = seg
                        b_start = x
                        visual_w = seg_len - (sp if base else 0)
                        r_start = x + (visual_w - rt_len) / 2
                        rx = r_start
                        b_ops = []
                        r_ops = []
                        for ch, adv in zip(base, base_advs):
                            b_ops.append(
                                {
                                    "kind": "char",
                                    "ch": ch,
                                    "cx": x + adv / 2,
                                    "cy": 0.0,
                                    "font": base_font,
                                    "cell": fs,
                                    "angle": 0.0,
                                    "rotate": False,
                                    "ttb": False,
                                    "_ruby_group": rg_id,
                                }
                            )
                            x += adv
                        for ch in rt:
                            adv = _advance(rt_font, ch, 0)
                            r_ops.append(
                                {
                                    "kind": "char",
                                    "ch": ch,
                                    "cx": rx + adv / 2,
                                    "cy": 0.0,
                                    "font": rt_font,
                                    "cell": ruby_size,
                                    "angle": 0.0,
                                    "rotate": False,
                                    "ttb": False,
                                    "is_ruby": True,
                                    "_ruby_group": rg_id,
                                }
                            )
                            rx += adv
                        groups.append(
                            {
                                "base_ops": b_ops,
                                "ruby_ops": r_ops,
                                "b_start": b_start,
                                "b_end": x,
                                "r_start": r_start,
                                "r_end": r_start + rt_len,
                            }
                        )
                        rg_id += 1
                    elif seg[0] == "tcy":
                        _, text, _adv, angle, cross = seg
                        b_ops = []
                        b_start = x
                        for ch in text:
                            adv = _advance(base_font, ch, 0)
                            b_ops.append(
                                {
                                    "kind": "char",
                                    "ch": ch,
                                    "cx": x + adv / 2,
                                    "cy": cross,
                                    "font": base_font,
                                    "cell": fs,
                                    "angle": angle,
                                    "rotate": False,
                                    "ttb": False,
                                }
                            )
                            x += adv
                        x += sp
                        if b_ops:
                            groups.append({"base_ops": b_ops, "ruby_ops": [], "b_start": b_start, "b_end": x})
                line_ops, line_len = Renderer._resolve_ruby_layout(groups, ruby_size, vertical=False)
                line_data.append((line_ops, has_ruby))
                resolved_lengths.append(line_len)

            inner = max((s + ln for s, ln in zip(starts, resolved_lengths)), default=0)
            width = max(1, math.ceil(inner) + 2 * margin + 2 * pad_irr)
            height = max(1, sum(pitches) + 2 * margin + 2 * pad_irr)
            x_left = margin + pad_irr
            slot_top = margin + pad_irr
            for li, ((line_ops, has_ruby), pitch, fs, ruby_size, start) in enumerate(
                zip(line_data, pitches, line_fs, ruby_sizes, starts)
            ):
                ruby_gap = max(2, min(8, round(fs * 0.08))) + (max(1, round(stroke_size * 0.45)) if stroke_size else 0)
                base_cy = slot_top + (ruby_size + ruby_gap if has_ruby else 0) + fs / 2
                ruby_cy = slot_top + ruby_size / 2
                for op in line_ops:
                    op["cx"] += x_left + start
                    op["cy"] = ruby_cy if op.get("is_ruby") else base_cy + op["cy"]
                    op["line"] = li
                ops.extend(line_ops)
                slot_top += pitch

        Renderer._apply_dialogue_wave(ops, len(parsed), vertical, font_size, dialogue_wave)
        return width, height, ops

    @staticmethod
    def _layout_sfx(
        parsed,
        vertical,
        font_path,
        font_size,
        line_height,
        letter_spacing,
        upright,
        margin,
        pad,
        char_scale_min=SFX_CHAR_SCALE_RANGE[0],
        char_scale_max=SFX_CHAR_SCALE_RANGE[1],
        curve="arc",
        curve_amp=0.3,
        curve_sign=1.0,
        persp=0.2,
        rotate=SFX_ROTATE_DEG / 1.5,
        wobble=0.05,
        small_kana=True,
        aspect=0.0,
        base_aspect=None,
    ):
        n_lines = max(1, len(parsed))
        line_scales = [float(np.random.uniform(*SFX_LINE_SCALE_RANGE)) for _ in range(n_lines)]
        line_fs = [max(MIN_CHAR_SIZE, round(font_size * s)) for s in line_scales]
        spacing_em = float(letter_spacing) if letter_spacing else 0.0
        sign = 1.0 if float(curve_sign) >= 0 else -1.0
        amp_em = abs(float(curve_amp))
        persp_max = abs(float(persp))
        aspect_max = abs(float(aspect))
        base_ax, base_ay = (float(base_aspect[0]), float(base_aspect[1])) if base_aspect else (1.0, 1.0)
        rot_max = abs(float(rotate))
        wob_em = abs(float(wobble))
        mode = str(curve) if str(curve) in SFX_CURVE_MODES else "arc"
        freq = float(np.random.uniform(1.0, 1.75)) if mode == "wave" else 1.0
        freq_zz = float(np.random.choice([1.5, 2.0, 2.5, 3.0]))

        def scaled_font(size):
            return _get_font(font_path, max(MIN_CHAR_SIZE, int(size)))

        def char_spec(ch, fs, prev_scale, cap_ref, cap_mult):
            scale = float(np.random.uniform(char_scale_min, char_scale_max))
            if prev_scale is not None:
                scale = float(np.clip(scale, prev_scale / SFX_ADJACENT_SCALE_MAX, prev_scale * SFX_ADJACENT_SCALE_MAX))
            base_scale = scale
            is_small = bool(small_kana and ch[0] in SMALL_KANA)
            if is_small:
                scale *= float(np.random.uniform(*SMALL_KANA_SCALE))
                if cap_ref is not None:
                    scale = min(scale, cap_ref * cap_mult)
            else:
                np.random.uniform(*SMALL_KANA_SCALE)
            size = max(MIN_CHAR_SIZE, round(fs * scale))
            angle = float(np.random.uniform(-1.0, 1.0)) * rot_max
            cross = float(np.random.uniform(-1.0, 1.0)) * wob_em * fs
            p = float(np.random.uniform(0.0, 1.0)) * persp_max
            ax = base_ax * (1.0 + float(np.random.uniform(-1.0, 1.0)) * aspect_max)
            ay = base_ay * (1.0 + float(np.random.uniform(-1.0, 1.0)) * aspect_max)
            return scaled_font(size), size, angle, cross, p, (ax, ay), base_scale, scale, is_small

        def flat_chars(tokens):
            out = []
            for tok in tokens:
                if tok[0] in ("text", "tcy") or tok[0] == "ruby":
                    out.extend(_graphemes(_strip_tags(tok[1])))
            return out

        def curve_offset(t):
            if mode == "arc":
                return sign * amp_em * 4.0 * t * (1.0 - t)
            if mode == "wave":
                return sign * amp_em * math.sin(2.0 * math.pi * freq * t)
            if mode == "diagonal":
                return sign * amp_em * 2.0 * (t - 0.5)
            if mode == "zigzag":
                tri = 2.0 * abs(2.0 * ((t * freq_zz) % 1.0) - 1.0) - 1.0
                return sign * amp_em * tri * 0.6
            if mode == "bounce":
                return sign * amp_em * abs(math.sin(math.pi * freq_zz * t)) * 1.2 - sign * amp_em * 0.6
            if mode == "hill":
                return sign * amp_em * (math.sin(math.pi * min(1.0, t**0.6)) * 1.1 - 0.4)
            if mode == "steep":
                return sign * amp_em * 2.2 * (t - 0.5)
            if mode == "circle":
                return sign * amp_em * (math.cos(math.pi * (t - 0.5) * 1.6) * 1.4 - 0.5)
            return 0.0

        def curve_slope(t):
            e = 1e-3
            return (curve_offset(min(1.0, t + e)) - curve_offset(max(0.0, t - e))) / (2.0 * e)

        specs_per_line = []
        totals = []
        pitches = []
        for li, tokens in enumerate(parsed):
            fs = line_fs[li]
            sp = round(spacing_em * fs)
            chars = flat_chars(tokens)
            specs = []
            total = 0
            prev_scale = None
            cap_ref, cap_mult = None, SMALL_KANA_SCALE[1]
            for ch in chars:
                font, cell, angle, cross, p, asp, prev_scale, final_scale, was_small = char_spec(
                    ch, fs, prev_scale, cap_ref, cap_mult
                )
                cap_ref, cap_mult = (final_scale, 1.0) if was_small else (final_scale, SMALL_KANA_SCALE[1])
                if vertical:
                    ch0 = ch[0]
                    if ch0 in ".,:;'`·":
                        v_frac = 0.34
                        asp = (1.0, 1.0)
                    elif ch0 in "!?~":
                        v_frac = 0.72
                    elif ch0 == "…":
                        v_frac = 0.78
                    else:
                        v_frac = 1.0
                    adv = max(cell * 0.25, cell * v_frac + sp)
                else:
                    adv = _advance(font, ch, sp)
                rad = math.radians(angle)
                adv = adv * (1.0 + 0.8 * (abs(math.cos(rad)) + abs(math.sin(rad)) - 1.0) + 0.6 * p)
                if aspect_max or base_aspect:
                    if not (vertical and ch[0] in ".,:;'`·"):
                        adv = adv * (asp[1] if vertical else asp[0])
                specs.append([ch, font, cell, adv, angle, cross, p, asp])
                total += adv
            specs_per_line.append((fs, sp, specs))
            totals.append(total)
            pitches.append(round(fs * (1.0 + line_height)) + RUBY_GAP)

        ops = []
        line_origins = []
        acc = 0
        for pitch in pitches:
            line_origins.append(acc)
            acc += pitch
        if vertical:
            line_origins = [acc - o - p for o, p in zip(line_origins, pitches)]
        for li, (fs, sp, specs) in enumerate(specs_per_line):
            total = totals[li] or 1
            pos = 0
            for ch, font, cell, adv, angle, cross, p, asp in specs:
                t = (pos + adv / 2) / total
                off_px = curve_offset(t) * fs
                slope = curve_slope(t)
                tangent_deg = math.degrees(math.atan(slope * fs / max(total, 1)))
                if vertical:
                    cx = line_origins[li] + fs / 2 + off_px + cross
                    cy = pos + adv / 2
                    final_angle = angle + tangent_deg
                else:
                    cx = pos + adv / 2
                    cy = line_origins[li] + fs / 2 + off_px + cross
                    final_angle = angle + tangent_deg
                if vertical and is_ascii(ch[0]) and not upright and not ch.isspace():
                    rot_flag = True
                else:
                    rot_flag = False
                ops.append(
                    {
                        "kind": "char",
                        "ch": ch,
                        "cx": cx,
                        "cy": cy,
                        "font": font,
                        "cell": cell,
                        "angle": final_angle,
                        "persp": p,
                        "pcoef": tuple(float(v) for v in np.random.uniform(-1.0, 1.0, 8)),
                        "aspect": asp,
                        "rotate": rot_flag,
                        "ttb": vertical and not is_ascii(ch[0]),
                        "line": li,
                    }
                )
                pos += adv

        if not ops:
            width = max(1, 2 * margin + 2 * pad)
            height = max(1, 2 * margin + 2 * pad)
            return width, height, ops

        max_cell = max(op.get("cell", font_size) for op in ops)
        asp_pad = max(1.0, base_ax, base_ay)
        extra = math.ceil(max_cell * 0.9 * asp_pad + amp_em * max(line_fs))
        xs = [op["cx"] for op in ops]
        ys = [op["cy"] for op in ops]
        xmin, xmax = min(xs) - max_cell, max(xs) + max_cell
        ymin, ymax = min(ys) - max_cell, max(ys) + max_cell
        width = max(1, math.ceil(xmax - xmin) + 2 * margin + 2 * pad + 2 * extra)
        height = max(1, math.ceil(ymax - ymin) + 2 * margin + 2 * pad + 2 * extra)
        dx = margin + pad + extra - xmin
        dy = margin + pad + extra - ymin
        for op in ops:
            op["cx"] += dx
            op["cy"] += dy
        return width, height, ops

    @staticmethod
    def _execute_ops(
        layer,
        ops,
        vertical,
        fill,
        stroke_width,
        stroke_fill,
        font_path,
        font_size,
        use_op_fill=True,
        edge_override=None,
        lang="ja",
        kana_bank=None,
    ):
        from manga_ocr_dev.synthetic_data_generator.lang import TTB_LANGUAGE

        ttb_lang = TTB_LANGUAGE.get(str(lang), "ja")
        draw = ImageDraw.Draw(layer)
        if any("persp" in op for op in ops):
            ops = sorted(ops, key=lambda o: -float(o.get("cell") or 0))
        for op in ops:
            angle = float(op.get("angle", 0) or 0)
            persp = float(op.get("persp", 0) or 0)
            if use_op_fill:
                op_fill = op.get("fill", fill)
                op_edge = edge_override if edge_override is not None else op.get("stroke", stroke_fill)
            else:
                op_fill = op.get("shadow", fill)
                op_edge = op_fill
            if op.get("kind") == "char" and is_attached_voicing_cluster(op.get("ch", "")):
                draw_attached_voicing_char(
                    layer,
                    op["ch"],
                    op["cx"],
                    op["cy"],
                    font=op["font"],
                    cell=op.get("cell") or font_size,
                    fill=op_fill,
                    stroke_width=stroke_width,
                    stroke_fill=op_edge,
                    get_font_fn=_get_font,
                    is_drawable_fn=is_drawable,
                    safe_draw_fn=_safe_draw_text,
                    angle=angle,
                    persp=persp,
                    rotate_mixed=bool(op.get("rotate", False)),
                    ttb=bool(op.get("ttb", False)),
                    lang=ttb_lang,
                    aspect=op.get("aspect"),
                    pcoef=op.get("pcoef"),
                    voicing_seed=op.get("_voicing_seed"),
                    dakuten_style=op.get("_dakuten_style", "auto"),
                    dakuten_placement=op.get("_dakuten_placement", "auto"),
                )
                continue
            if kana_bank is not None and op.get("kana"):
                from manga_ocr_dev.real_kana.bank import draw_bank_op

                if draw_bank_op(
                    layer,
                    op,
                    kana_bank,
                    fill=op_fill,
                    stroke_width=stroke_width,
                    stroke_fill=op_edge,
                    angle=angle,
                ):
                    continue
            if op["kind"] == "tcy":
                _draw_tcy_tile(
                    layer,
                    op["text"],
                    op["cx"],
                    op["cy"],
                    font_path=font_path,
                    font_size=op.get("cell") or font_size,
                    fill=op_fill,
                    stroke_width=stroke_width,
                    stroke_fill=op_edge,
                    angle=angle,
                )
            elif persp or op.get("aspect"):
                _draw_perspective_char(
                    layer,
                    op["ch"],
                    op["cx"],
                    op["cy"],
                    font=op["font"],
                    cell=op.get("cell") or font_size,
                    angle=angle,
                    persp=persp,
                    fill=op_fill,
                    stroke_width=stroke_width,
                    stroke_fill=op_edge,
                    rotate_mixed=bool(op.get("rotate", False)),
                    ttb=bool(op.get("ttb", False)),
                    lang=ttb_lang,
                    aspect=op.get("aspect"),
                    pcoef=op.get("pcoef"),
                )
            elif op.get("rotate"):
                _draw_rotated_char(
                    layer,
                    op["ch"],
                    op["cx"],
                    op["cy"],
                    font=op["font"],
                    cell=op.get("cell") or font_size,
                    fill=op_fill,
                    stroke_width=stroke_width,
                    stroke_fill=op_edge,
                    angle=angle,
                )
            elif angle:
                _draw_tilted_char(
                    layer,
                    op["ch"],
                    op["cx"],
                    op["cy"],
                    font=op["font"],
                    cell=op.get("cell") or font_size,
                    angle=angle,
                    fill=op_fill,
                    stroke_width=stroke_width,
                    stroke_fill=op_edge,
                )
            else:
                ttb_flag = bool(op.get("ttb"))
                ch = op["ch"]
                op_sw = (
                    max(1, min(int(stroke_width), round(float(op.get("cell") or font_size * RUBY_SCALE) * 0.12)))
                    if stroke_width and op.get("is_ruby")
                    else stroke_width
                )
                if op_sw:
                    st_entry = _get_glyph_mask(op["font"], ch, stroke_width=op_sw, ttb=ttb_flag, lang=ttb_lang)
                    fi_entry = _get_glyph_mask(op["font"], ch, stroke_width=0, ttb=ttb_flag, lang=ttb_lang)
                    if st_entry is not None and fi_entry is not None:
                        cx_i, cy_i = round(op["cx"]), round(op["cy"])
                        sm, soff = st_entry
                        fm, foff = fi_entry
                        if sm is not None:
                            draw.bitmap((cx_i + soff[0], cy_i + soff[1]), sm, fill=op_edge)
                        if fm is not None:
                            draw.bitmap((cx_i + foff[0], cy_i + foff[1]), fm, fill=op_fill)
                        continue
                else:
                    fi_entry = _get_glyph_mask(op["font"], ch, stroke_width=0, ttb=ttb_flag, lang=ttb_lang)
                    if fi_entry is not None:
                        fm, foff = fi_entry
                        if fm is not None:
                            draw.bitmap((round(op["cx"]) + foff[0], round(op["cy"]) + foff[1]), fm, fill=op_fill)
                        continue
                kw = {"font": op["font"], "fill": op_fill, "anchor": "mm"}
                if ttb_flag:
                    kw.update(direction="ttb", language=ttb_lang)
                if op_sw:
                    kw.update(stroke_width=op_sw, stroke_fill=op_edge)
                _safe_draw_text(draw, (op["cx"], op["cy"]), ch, **kw)

    @staticmethod
    def get_random_sfx_params(lang="ja"):
        from manga_ocr_dev.synthetic_data_generator.lang import SFX_VERTICAL_PROB, normalize_lang

        lang = normalize_lang(lang)
        font_size = int(np.random.uniform(*SFX_FONT_SIZE_RANGE))
        text_color = _sample_text_color(sfx=True)
        if np.random.rand() < 0.2:
            stroke_choice = int(np.random.choice([0, 1, 2]))
        else:
            stroke_choice = int(np.random.choice([2, 3, 4, 5, 6, 7]))
        stroke_size = min(stroke_choice, max(2 if stroke_choice >= 2 else 0, round(SFX_STROKE_FRAC * font_size) + 2))
        if font_size < 55:
            stroke_size = min(stroke_size, 3)
        params = {
            "sfx": True,
            "lang": lang,
            "font_size": font_size,
            "vertical": bool(np.random.rand() < SFX_VERTICAL_PROB.get(lang, 0.4)),
            "line_height": float(np.random.uniform(0.18, 0.42)),
            "background_color": "transparent",
            "text_color": text_color,
            "color_mode": "solid",
            "irregular": False,
            "stroke_size": stroke_size,
            "stroke_color": "white",
            "sfx_curve": str(np.random.choice(SFX_CURVE_MODES, p=SFX_CURVE_P)),
            "sfx_aspect": float(np.random.uniform(0.0, SFX_ASPECT_MAX)) if np.random.rand() < 0.30 else 0.0,
            "sfx_speedline_style": str(np.random.choice(["radial", "parallel"], p=[0.6, 0.4])),
            "letter_spacing": float(np.random.uniform(*SFX_SPACING_RANGE)),
            "sfx_curve_amp": float(np.random.uniform(*SFX_CURVE_AMP_RANGE)),
            "sfx_curve_sign": float(np.random.choice([-1.0, 1.0])),
            "sfx_persp": float(np.random.uniform(*SFX_PERSP_RANGE)) if np.random.rand() < 0.35 else 0.0,
            "sfx_rotate": float(np.random.uniform(2.0, SFX_ROTATE_DEG)),
            "sfx_char_scale_min": float(SFX_CHAR_SCALE_RANGE[0]),
            "sfx_char_scale_max": float(np.random.uniform(1.05, SFX_CHAR_SCALE_RANGE[1])),
            "sfx_wobble": float(np.random.uniform(0.03, 0.12)),
            "sfx_speedlines": bool(np.random.rand() < SFX_SPEEDLINE_PROB),
            "sfx_speedline_n": int(np.random.randint(*SFX_SPEEDLINE_N_RANGE)),
            "sfx_burst": bool(np.random.rand() < SFX_BURST_PROB),
            "sfx_double_outline": bool(np.random.rand() < SFX_DOUBLE_OUTLINE_PROB),
            "sfx_block_rotate": (float(np.random.uniform(*SFX_BLOCK_ROTATE_RANGE)) if np.random.rand() < 0.55 else 0.0),
        }
        if np.random.rand() < SFX_BLOCK_ROTATE_90_PROB:
            params["sfx_block_rotate"] = float(np.random.uniform(80, 100) * np.random.choice([-1.0, 1.0]))
        if np.random.rand() < HOLLOW_PROB:
            params["hollow"] = True
        r = np.random.rand()
        if r < GRADIENT_FILL_PROB:
            params["ink_texture"] = "gradient"
        elif r < GRADIENT_FILL_PROB + STRIPE_FILL_PROB:
            params["ink_texture"] = "stripe"
        if np.random.rand() < EXTRUDE_PROB:
            params["extrude"] = True
        if np.random.rand() < DISTRESS_PROB:
            params["distress"] = True
            params["distress_strength"] = float(np.random.uniform(0.3, 0.9))
        if np.random.rand() < FAINT_PROB:
            params["faint"] = True
            params["faint_alpha"] = float(np.random.uniform(0.45, 0.75))
        if np.random.rand() < 0.7:
            params["text_orientation"] = "upright"
        if text_color == "black" and np.random.rand() < 0.2:
            params["text_color"] = "white"
            params["stroke_color"] = "black"
        if np.random.rand() < 0.15:
            params["slant"] = float(np.random.uniform(*SLANT_MILD_RANGE) * np.random.choice([-1.0, 1.0]))
        _maybe_multicolor(params, text_color, sfx=True)
        if np.random.rand() < BG_CAMO_PROB * 0.15:
            return params
        return _ensure_legible_outline(params)

    @staticmethod
    def get_random_css_params(sfx=False, lang="ja"):
        from manga_ocr_dev.synthetic_data_generator.lang import (
            DIALOGUE_VERTICAL_PROB,
            normalize_lang,
        )

        lang = normalize_lang(lang)
        if sfx:
            return Renderer.get_random_sfx_params(lang=lang)
        text_color = _sample_text_color(sfx=False)
        params = {
            "lang": lang,
            "font_size": int(np.random.uniform(*DIALOGUE_FONT_SIZE_RANGE)),
            "vertical": bool(np.random.rand() < DIALOGUE_VERTICAL_PROB.get(lang, 0.7)),
            "line_height": float(np.random.uniform(*DIALOGUE_LINE_HEIGHT_RANGE)),
            "background_color": "transparent",
            "text_color": text_color,
            "color_mode": "solid",
        }

        if np.random.rand() < 0.7:
            params["text_orientation"] = "upright"

        stroke_variant = np.random.choice(
            ["stroke", "shadow", "none"], p=[STROKE_PROB, SHADOW_PROB, 1.0 - STROKE_PROB - SHADOW_PROB]
        )
        if stroke_variant == "stroke":
            params["stroke_size"] = int(np.random.choice(STROKE_SIZES, p=STROKE_SIZE_P))
            params["stroke_color"] = "white"
        elif stroke_variant == "shadow":
            params["shadow_size"] = np.random.choice([1, 2, 3])
            params["shadow_color"] = "white" if np.random.rand() < 0.8 else "black"

        if np.random.rand() < IRREGULAR_PROB:
            params["irregular"] = True
            if np.random.rand() < 0.45:
                params.update(
                    line_scale_min=0.90,
                    line_scale_max=1.12,
                    line_shift=0.35,
                    char_jitter_prob=0.0,
                    wobble=0.03,
                    rotate=0.0,
                    small_kana=False,
                )
            else:
                params.update(
                    line_scale_min=0.88,
                    line_scale_max=1.14,
                    line_shift=0.35,
                    char_jitter_prob=0.45,
                    char_scale_min=0.88,
                    char_scale_max=1.14,
                    wobble=0.04,
                    rotate=float(np.random.uniform(1.0, 3.5)),
                    small_kana=(lang == "ja"),
                )

        if np.random.rand() < SLANT_PROB:
            if np.random.rand() < SLANT_STRONG_PROB:
                low, high = SLANT_STRONG_RANGE
            else:
                low, high = SLANT_MILD_RANGE
            params["slant"] = float(np.random.uniform(low, high) * np.random.choice([-1.0, 1.0]))

        if np.random.rand() < HOLLOW_PROB * 0.4:
            params["hollow"] = True
        if np.random.rand() < DISTRESS_PROB * 0.6:
            params["distress"] = True
            params["distress_strength"] = float(np.random.uniform(0.25, 0.6))
        if np.random.rand() < FAINT_PROB * 0.7:
            params["faint"] = True
            params["faint_alpha"] = float(np.random.uniform(0.5, 0.8))
        if np.random.rand() < EXTRUDE_PROB * 0.4:
            params["extrude"] = True

        _maybe_multicolor(params, text_color, sfx=False)

        if np.random.rand() < BG_CAMO_PROB * 0.7:
            return params
        return _ensure_legible_outline(params)

    def _load_background(self, h, w):
        df = self.background_df
        lr = getattr(self, "_bg_logratio", None)
        if lr is None or len(lr) != len(df):
            lr = np.log(df["w"].to_numpy(dtype=np.float64) / df["h"].to_numpy(dtype=np.float64))
            self._bg_logratio = lr
        d = np.abs(lr - np.log(w / h))
        k = min(len(df), 64)
        near = np.argpartition(d, k - 1)[:k]
        bg = None
        for _ in range(8):
            row = df.iloc[int(np.random.choice(near))]
            bg = _read_bg_cached(row.path)
            if bg is not None:
                break
            near = np.arange(len(df))
        if bg is None:
            raise FileNotFoundError("no readable background image")

        bh, bw = bg.shape[:2]
        if bw / bh > w / h:
            wh, ww = bh, bh * w / h
        else:
            ww, wh = bw, bw * h / w
        s_min = min(1.0, max(0.45, 0.6 * max(w / max(ww, 1), h / max(wh, 1))))
        sc = np.random.uniform(s_min, 1.0)
        ww, wh = max(8, int(ww * sc)), max(8, int(wh * sc))
        ww, wh = min(ww, bw), min(wh, bh)
        y0 = int(np.random.randint(0, bh - wh + 1))
        x0 = int(np.random.randint(0, bw - ww + 1))
        patch = bg[y0 : y0 + wh, x0 : x0 + ww]
        if np.random.rand() < 0.5:
            patch = patch[:, ::-1]
        if np.random.rand() < 0.5:
            patch = patch[::-1]
        interp = cv2.INTER_AREA if ww * wh > w * h else cv2.INTER_LINEAR
        patch = cv2.resize(np.ascontiguousarray(patch), (w, h), interpolation=interp)
        if np.random.rand() < 0.5:
            patch = 255 - patch
        if np.random.rand() < BG_BLUR_PROB:
            patch = cv2.GaussianBlur(patch, (3, 3), 0)
        return patch

    @staticmethod
    def _ink_edge(img):
        # Use every visible pixel, not only fully opaque ones.  Faint ink
        # (``faint_alpha``) and anti-aliased outlines can have alpha well below
        # 200; ignoring them made the renderer mistake white ink for black and
        # pick a white bubble, producing invisible white-on-white text.
        solid = (img[:, :, 3] > 8).astype(np.uint8)
        if not solid.any():
            return None, None
        k = np.ones((3, 3), np.uint8)
        edge = (solid - cv2.erode(solid, k)).astype(bool)
        if not edge.any():
            edge = solid.astype(bool)
        bgr = img[:, :, :3][edge].astype(np.float32)
        lum = float((0.114 * bgr[:, 0] + 0.587 * bgr[:, 1] + 0.299 * bgr[:, 2]).mean())
        ring = cv2.dilate(solid, np.ones((7, 7), np.uint8)).astype(bool) & ~solid.astype(bool)
        return lum, ring

    @staticmethod
    def _low_contrast_frac(bg, edge_lum, ring):
        if edge_lum is None or ring is None or not ring.any():
            return 0.0
        g = bg.astype(np.float32).mean(axis=2)[ring]
        return float((np.abs(g - edge_lum) < BG_MIN_EDGE_DIFF).mean())

    @staticmethod
    def _ink_mean_bgr(img):
        try:
            solid = img[:, :, 3] > 200
            if not solid.any():
                return None
            return img[:, :, :3][solid].mean(axis=0)
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _ink_is_chromatic_bgra(img):
        mean = Renderer._ink_mean_bgr(img)
        if mean is None:
            return False
        return float(mean.max() - mean.min()) > 25.0

    def _make_background(self, bg0, img):
        edge_lum, ring = self._ink_edge(img)
        ink_lum = 0.0 if edge_lum is None else edge_lum
        chromatic_ink = self._ink_is_chromatic_bgra(img)
        for _ in range(BG_MAX_TRIES):
            bg = self._decorate_background(self._adjust_background(bg0, ink_lum))
            if chromatic_ink and np.random.rand() < BG_COLOR_ART_PROB:
                ref = self._ink_mean_bgr(img)
                if ref is not None:
                    bg = _colorize_background(bg, ref, strength=float(np.random.uniform(0.35, 0.7)))
            if self._low_contrast_frac(bg, edge_lum, ring) <= BG_MAX_LOW_CONTRAST:
                return bg
        # Never fall back to a camouflage background: an illegible sample is
        # worse than a clean one and is exactly what the quality gate rejects.
        far = 70.0 if ink_lum >= 128 else 195.0
        f = bg0.astype(np.float32)
        f = (f - f.mean()) * 1.0 + far
        bg = np.clip(f, 0, 255).astype(np.uint8)
        if self._low_contrast_frac(bg, edge_lum, ring) > BG_MAX_LOW_CONTRAST:
            bg = np.full_like(bg0, int(far))
        return bg

    @staticmethod
    def _adjust_background(bg, ink_lum):
        h, w = bg.shape[:2]
        sample = bg[::2, ::2] if min(h, w) >= 64 else bg
        gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
        m_arr, sd_arr = cv2.meanStdDev(gray)
        m, sd = float(m_arr[0, 0]), float(sd_arr[0, 0])
        mode = str(np.random.choice(BG_TONE_MODES, p=BG_TONE_P))
        if mode == "midtone":
            target = float(np.random.uniform(85, 175))
        elif mode == "ink_match":
            off = float(np.random.uniform(*BG_INK_OFFSET) * np.random.choice([-1.0, 1.0]))
            target = float(np.clip(ink_lum + off, 35, 220))
        else:
            target = m
        sd_t = max(sd, float(np.random.uniform(*BG_MIN_STD)))
        gain = float(np.clip(sd_t / max(sd, 1.0), 1.0, 3.0))
        return cv2.convertScaleAbs(bg, alpha=gain, beta=target - m * gain)

    @staticmethod
    def _decorate_background(bg):
        do_grad = np.random.rand() < BG_GRADIENT_PROB
        do_tone = np.random.rand() < BG_SCREENTONE_PROB
        do_hatch = np.random.rand() < BG_HATCH_PROB
        do_noise = np.random.rand() < BG_NOISE_PROB
        if not (do_grad or do_tone or do_hatch or do_noise):
            return bg
        h, w = bg.shape[:2]
        f = bg.astype(np.float32)
        if do_grad:
            ang = float(np.random.uniform(0, 2 * np.pi))
            ca = np.float32(np.cos(ang))
            sa = np.float32(np.sin(ang))
            dx = (np.arange(w, dtype=np.float32) - np.float32(w * 0.5)) * ca
            dy = (np.arange(h, dtype=np.float32) - np.float32(h * 0.5)) * sa
            g = dy[:, None] + dx[None, :]
            g_max = max(1.0, float(np.abs(g).max()))
            f += (np.float32(np.random.uniform(25, 70) / g_max) * g)[..., None]
        if do_tone:
            dots = _screentone(h, w)
            f *= (np.float32(1.0) - np.float32(np.random.uniform(0.2, 0.55)) * dots)[..., None]
        if do_hatch:
            f *= (np.float32(1.0) - _hatch_overlay(h, w, strength=float(np.random.uniform(0.2, 0.45))))[..., None]
        if do_noise:
            noise = np.empty((h, w), dtype=np.float32)
            cv2.randn(noise, 0.0, float(np.random.uniform(3, 10)))
            f += noise[..., None]
        return np.clip(f, 0, 255).astype(np.uint8)

    @staticmethod
    def _sample_bubble_fill():
        mode = str(np.random.choice(BUBBLE_FILL_MODES, p=BUBBLE_FILL_P))
        black, white = (0, 0, 0), (255, 255, 255)
        if mode == "gray":
            v = int(np.random.uniform(195, 243))
            return mode, (v, v, v), black
        if mode == "tint":
            c = np.random.uniform(200, 255, 3)
            c[int(np.argmax(c))] = 255
            return mode, tuple(int(x) for x in c), black
        if mode == "dark":
            v = int(np.random.uniform(15, 70))
            w = int(np.random.uniform(190, 255))
            return mode, (v, v, v), (w, w, w)
        return mode, white, black

    @staticmethod
    def _text_visibility(rgba, background):
        """Measure how much of the rendered ink contrasts with its background.

        Uses the exact identity ``|blended_lum - bg_lum| = alpha * |fg_lum - bg_lum|``
        evaluated only on inked pixels (strided when very dense) to stay sub-millisecond.
        """
        alpha_u8 = rgba[:, :, 3]
        h, w = alpha_u8.shape
        if h >= 120 and w >= 120:
            # Uniform 2x2 stride cuts memory/CPU 4x while preserving contrast fraction to <0.5%
            alpha_s = alpha_u8[::2, ::2]
            fg_s = rgba[::2, ::2, :3]
            bg_s = background[::2, ::2]
        else:
            alpha_s = alpha_u8
            fg_s = rgba[:, :, :3]
            bg_s = background
        thresh = int(math.floor(MIN_TEXT_ALPHA_FOR_QUALITY * 255.0))
        ink = alpha_s > thresh
        ink_n = int(cv2.countNonZero(ink.view(np.uint8)))
        ink_frac = float(ink_n) / float(alpha_s.size) if alpha_s.size else 0.0
        if ink_n < (4 if h >= 120 and w >= 120 else 16):
            return {"visible_frac": 0.0, "ink_frac": ink_frac}
        fg_sub = fg_s[ink].astype(np.float32)
        bg_sub = bg_s[ink].astype(np.float32)
        a_sub = alpha_s[ink].astype(np.float32) * np.float32(1.0 / 255.0)
        fg_lum = np.float32(0.114) * fg_sub[:, 0] + np.float32(0.587) * fg_sub[:, 1] + np.float32(0.299) * fg_sub[:, 2]
        bg_lum = np.float32(0.114) * bg_sub[:, 0] + np.float32(0.587) * bg_sub[:, 1] + np.float32(0.299) * bg_sub[:, 2]
        visible = (a_sub * np.abs(fg_lum - bg_lum)) >= MIN_TEXT_CONTRAST
        return {"visible_frac": float(visible.mean()), "ink_frac": ink_frac}

    def render_background(
        self,
        img,
        draw_bubble=None,
        tight=False,
        return_ink_box=False,
        return_info=False,
        clean_bg=False,
        clean_bg_color=None,
        clean_margin=None,
        clean_box_border=False,
        clean_bleedthrough=False,
        hard_manga_bg=False,
        no_invert=False,
        bubble_style=None,
        bubble_alpha=None,
    ):
        if clean_bg:
            out, ink_box, quality = render_clean_background(
                self,
                img,
                crop_by_alpha_fn=crop_by_alpha,
                normalize_color_fn=_normalize_color,
                blend_fn=blend,
                clean_bg_color=clean_bg_color,
                clean_margin=clean_margin,
                clean_box_border=clean_box_border,
                clean_bleedthrough=clean_bleedthrough,
            )
            if return_ink_box and return_info:
                return out, ink_box, quality
            if return_ink_box:
                return out, ink_box
            if return_info:
                return out, quality
            return out
        if draw_bubble is None:
            draw_bubble = np.random.random() < 0.80

        if tight:
            draw_bubble = False
            side = min(img.shape[:2])
            m0 = max(SFX_CROP_MARGIN_MIN, int(side * np.random.uniform(*SFX_CROP_MARGIN_FRAC)))
        else:
            # Cap giant bubble padding on large dense canvases to avoid wasting 3x area that gets cropped away
            m0 = max(28, min(72, int(min(img.shape[:2]) * 0.35)))
        img = crop_by_alpha(img, m0)
        ink_box = (m0, m0, img.shape[1] - m0, img.shape[0] - m0)
        chromatic_ink = self._ink_is_chromatic_bgra(img)

        fill_mode, fill_bgr, contour_bgr = "white", (255, 255, 255), (0, 0, 0)
        chosen_style = "round"
        if draw_bubble:
            edge_lum, _ = self._ink_edge(img)
            edge_lum = 0.0 if edge_lum is None else edge_lum
            opaque = img[:, :, 3] > 180
            if opaque.any():
                obgr = img[:, :, :3][opaque].astype(np.float32)
                body_lum = float((0.114 * obgr[:, 0] + 0.587 * obgr[:, 1] + 0.299 * obgr[:, 2]).mean())
            else:
                body_lum = edge_lum
            has_light_stroke = edge_lum > 170 and body_lum < 100
            invert_for_dark = body_lum < 128.0 and not chromatic_ink and not has_light_stroke
            for _ in range(BG_MAX_TRIES):
                fill_mode, fill_bgr, contour_bgr = self._sample_bubble_fill()
                if fill_mode == "dark" and (chromatic_ink or has_light_stroke):
                    continue
                if chromatic_ink and body_lum > 140 and fill_mode != "white":
                    continue
                inverted = fill_mode == "dark" and invert_for_dark
                ink = 255.0 - edge_lum if inverted else edge_lum
                fl = float(np.mean(fill_bgr))
                lums = [fl, 255.0 * (1.0 - 0.45)] if fill_mode == "tone" else [fl]
                if all(abs(ink - L) >= BG_MIN_EDGE_DIFF for L in lums):
                    break
            else:
                fill_mode, fill_bgr, contour_bgr = ("white", (255, 255, 255), (0, 0, 0))
                if edge_lum > 150 and body_lum > 150:
                    fill_mode, fill_bgr, contour_bgr = ("dark", (30, 30, 30), (235, 235, 235))
                inverted = fill_mode == "dark" and invert_for_dark
            if inverted:
                img[:, :, :3] = 255 - img[:, :, :3]
        elif not no_invert and not chromatic_ink and np.random.rand() < 0.5:
            img[:, :, :3] = 255 - img[:, :, :3]

        background = self._load_background(img.shape[0], img.shape[1])
        if draw_bubble:
            background = self._decorate_background(self._adjust_background(background, 128.0))
        elif hard_manga_bg:
            background = make_hard_manga_background(background, screentone_fn=_screentone, hatch_fn=_hatch_overlay)
        else:
            background = self._make_background(background, img)

        if draw_bubble:
            radius = np.random.uniform(0.25, 0.72)
            thickness = np.random.choice([1, 2, 3])
            alpha = np.random.randint(15, 42)
            sigma = np.random.randint(10, 15)

            pad_y = max(14, int(m0 * np.random.uniform(0.45, 0.65)))
            pad_x = max(18, int(m0 * np.random.uniform(0.55, 0.78)))
            ymin = max(2, m0 - pad_y)
            ymax = min(img.shape[0] - 3, img.shape[0] - m0 + pad_y)
            xmin = max(2, m0 - pad_x)
            xmax = min(img.shape[1] - 3, img.shape[1] - m0 + pad_x)

            bubble_fill_color = (*fill_bgr, 255)
            bubble_contour_color = (*contour_bgr, 255)
            if bubble_style is None:
                if np.random.rand() < NATIVE_ALT_BUBBLE_STYLE_PROB:
                    chosen_style = str(np.random.choice(("shout", "thought", "whisper", "tremble")))
                else:
                    chosen_style = "round"
            else:
                chosen_style = str(bubble_style).lower()
                if chosen_style not in BUBBLE_STYLES:
                    chosen_style = "round"

            if bubble_alpha is None:
                b_alpha = (
                    float(np.random.uniform(0.64, 0.88))
                    if np.random.rand() < NATIVE_TRANSLUCENT_BUBBLE_PROB
                    else 1.0
                )
            else:
                b_alpha = float(np.clip(bubble_alpha, 0.45, 1.0))

            if chosen_style == "round":
                bubble = np.zeros((img.shape[0], img.shape[1], 4), dtype=np.uint8)
                bubble = rounded_rectangle(
                    bubble,
                    (xmin, ymin),
                    (xmax, ymax),
                    radius=radius,
                    color=bubble_fill_color,
                    thickness=-1,
                )
                bubble = rounded_rectangle(
                    bubble,
                    (xmin, ymin),
                    (xmax, ymax),
                    radius=radius,
                    color=bubble_contour_color,
                    thickness=thickness,
                )
                if np.random.rand() < 0.8:
                    bubble = _elastic_warp_bgra(bubble, float(alpha), float(sigma))
            else:
                bubble = draw_bubble_shape_bgra(
                    img.shape[:2],
                    (xmin, ymin, xmax, ymax),
                    chosen_style,
                    bubble_fill_color,
                    bubble_contour_color,
                    int(thickness),
                )

            if fill_mode == "tone":
                dots = _screentone(bubble.shape[0], bubble.shape[1])
                shade = 1.0 - np.random.uniform(0.15, 0.45) * dots
                bubble[:, :, :3] = (bubble[:, :, :3].astype(np.float32) * shade[..., None]).astype(np.uint8)

            if b_alpha < 0.999:
                bubble[:, :, 3] = (bubble[:, :, 3].astype(np.float32) * np.float32(b_alpha)).astype(np.uint8)

            background = blend(bubble, background)

        quality = self._text_visibility(img, background)
        img = blend(img, background)

        def _result(out):
            if return_ink_box and return_info:
                return out, ink_box, quality
            if return_ink_box:
                return out, ink_box
            if return_info:
                return out, quality
            return out

        if tight:
            return _result(img)

        if draw_bubble and chosen_style != "round":
            # Keep non-round bubble contours (shout spikes, thought cloud, dashed whisper, tremble) visible in frame!
            pad_keep_y = max(10, int(m0 * np.random.uniform(0.62, 0.90)))
            pad_keep_x = max(12, int(m0 * np.random.uniform(0.68, 0.94)))
            ymin = m0 - pad_keep_y
            ymax = img.shape[0] - m0 + pad_keep_y
            xmin = m0 - pad_keep_x
            xmax = img.shape[1] - m0 + pad_keep_x
        else:
            ymin = m0 - int(min(img.shape[:2]) * np.random.uniform(0.01, 0.2))
            ymax = img.shape[0] - m0 + int(min(img.shape[:2]) * np.random.uniform(0.01, 0.2))
            xmin = m0 - int(min(img.shape[:2]) * np.random.uniform(0.01, 0.2))
            xmax = img.shape[1] - m0 + int(min(img.shape[:2]) * np.random.uniform(0.01, 0.2))
        ymin = max(0, ymin)
        xmin = max(0, xmin)
        ymax = min(img.shape[0], ymax)
        xmax = min(img.shape[1], xmax)
        if ymax <= ymin:
            ymin, ymax = 0, img.shape[0]
        if xmax <= xmin:
            xmin, xmax = 0, img.shape[1]
        img = img[ymin:ymax, xmin:xmax]
        if return_ink_box:
            bx0, by0, bx1, by1 = ink_box
            ink_box = (
                max(0, bx0 - xmin),
                max(0, by0 - ymin),
                min(img.shape[1], bx1 - xmin),
                min(img.shape[0], by1 - ymin),
            )
        return _result(img)


def _advance(font, ch, letter_spacing_px):
    if is_attached_voicing_cluster(ch):
        base = ch[:-1]
        try:
            w = font.getlength(base)
        except (OSError, ValueError, RuntimeError):
            w = 0
        if not w:
            w = font.size
        return w + round(font.size * 0.28) + letter_spacing_px
    try:
        w = font.getlength(ch)
    except (OSError, ValueError, RuntimeError):
        w = 0
    if not w:
        w = font.size
    return w + letter_spacing_px


def _char_op(ch, cx, cy, font, vertical, upright, cell=None, angle=0.0):
    if vertical and is_ascii(ch[0]) and not upright and not ch.isspace():
        return {
            "kind": "char",
            "ch": ch,
            "cx": cx,
            "cy": cy,
            "font": font,
            "cell": cell,
            "angle": angle,
            "rotate": True,
            "ttb": False,
        }
    return {
        "kind": "char",
        "ch": ch,
        "cx": cx,
        "cy": cy,
        "font": font,
        "cell": cell,
        "angle": angle,
        "rotate": False,
        "ttb": vertical and not is_ascii(ch[0]),
    }


def _char_op_ex(ch, cx, cy, font, cell, angle, vertical, upright):
    return _char_op(ch, cx, cy, font, vertical, upright, cell=cell, angle=angle)


def _safe_draw_text(draw, xy, text, **kwargs):
    """Draw text, catching FreeType/Pillow/libraqm layout and stroke allocation errors."""
    try:
        draw.text(xy, text, **kwargs)
    except (OSError, RuntimeError):
        sw = kwargs.pop("stroke_width", None)
        kwargs.pop("stroke_fill", None)
        if sw and int(sw) > 1:
            try:
                draw.text(xy, text, stroke_width=1, **kwargs)
                return
            except (OSError, RuntimeError):
                pass
        try:
            draw.text(xy, text, **kwargs)
        except (OSError, RuntimeError):
            pass


def _draw_rotated_char(layer, ch, cx, cy, font, cell, fill, stroke_width, stroke_fill, angle=0.0):
    cell = int(cell)
    tile = Image.new("RGBA", (cell, cell), (0, 0, 0, 0))
    draw = ImageDraw.Draw(tile)
    kw = {"font": font, "fill": fill, "anchor": "mm"}
    if stroke_width:
        kw.update(stroke_width=stroke_width, stroke_fill=stroke_fill)
    _safe_draw_text(draw, (cell / 2, cell / 2), ch, **kw)
    if angle:
        tile = tile.rotate(270 + angle, resample=Image.BICUBIC)
    else:
        tile = tile.rotate(270, resample=Image.BICUBIC)
    layer.paste(tile, (round(cx - cell / 2), round(cy - cell / 2)), tile)


def _draw_tilted_char(layer, ch, cx, cy, font, cell, angle, fill, stroke_width, stroke_fill):
    sw = int(stroke_width or 0)
    fi_entry = _get_glyph_mask(font, ch, stroke_width=0, ttb=False)
    st_entry = _get_glyph_mask(font, ch, stroke_width=sw, ttb=False) if sw else None
    if fi_entry is not None and (not sw or st_entry is not None):
        draw = ImageDraw.Draw(layer)
        cx_i, cy_i = round(cx), round(cy)
        for entry, col in (((st_entry, stroke_fill), (fi_entry, fill)) if sw else ((fi_entry, fill),)):
            m, off = entry
            if m is None:
                continue
            mw, mh = m.size
            # Center glyph mask on a tiny padded tile matching its anchor offset, then rotate fast in L-mode
            cx_m = -off[0]
            cy_m = -off[1]
            half_w = max(cx_m, mw - cx_m) + 2
            half_h = max(cy_m, mh - cy_m) + 2
            side = max(half_w, half_h) * 2
            tile = Image.new("L", (side, side), 0)
            tile.paste(m, (side // 2 + off[0], side // 2 + off[1]))
            rot = tile.rotate(angle, resample=Image.BILINEAR)
            draw.bitmap((cx_i - side // 2, cy_i - side // 2), rot, fill=col)
        return
    cell = int(cell)
    pad = sw + 2
    size = math.ceil(cell * 1.5) + 2 * pad
    size += size & 1
    tile = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(tile)
    kw = {"font": font, "fill": fill, "anchor": "mm"}
    if sw:
        kw.update(stroke_width=sw, stroke_fill=stroke_fill)
    _safe_draw_text(draw, (size / 2, size / 2), ch, **kw)
    tile = tile.rotate(angle, resample=Image.BILINEAR)
    layer.paste(tile, (round(cx) - size // 2, round(cy) - size // 2), tile)


def _draw_perspective_char(
    layer,
    ch,
    cx,
    cy,
    font,
    cell,
    angle,
    persp,
    fill,
    stroke_width,
    stroke_fill,
    rotate_mixed=False,
    ttb=False,
    lang="ja",
    aspect=None,
    pcoef=None,
):
    cell = int(cell)
    pad = int(stroke_width or 0) + 4
    p = abs(float(persp))
    ax, ay = (float(aspect[0]), float(aspect[1])) if aspect else (1.0, 1.0)
    total_angle = (270.0 if rotate_mixed else 0.0) + float(angle or 0.0)
    rad = math.radians(total_angle)
    rot_f = abs(math.cos(rad)) + abs(math.sin(rad))
    ink = math.ceil(cell * 1.25) + 2 * pad
    size = max(8, math.ceil(ink * max(ax, ay, 1.0) * rot_f * (1.0 + p)) + 6)
    size += size & 1
    tile = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(tile)
    kw = {"font": font, "fill": fill, "anchor": "mm"}
    if ttb:
        kw.update(direction="ttb", language=str(lang or "ja"))
    if stroke_width:
        kw.update(stroke_width=stroke_width, stroke_fill=stroke_fill)
    _safe_draw_text(draw, (size / 2, size / 2), ch, **kw)
    if aspect:
        nw, nh = max(2, round(size * ax)), max(2, round(size * ay))
        nw += (size - nw) & 1
        nh += (size - nh) & 1
        stretched = tile.resize((nw, nh), Image.BILINEAR)
        tile = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        tile.paste(stretched, ((size - nw) // 2, (size - nh) // 2))
    if total_angle:
        tile = tile.rotate(total_angle, resample=Image.BILINEAR)
    if p > 1e-6:
        u = pcoef if pcoef is not None else tuple(float(v) for v in np.random.uniform(-1.0, 1.0, 8))
        ref = cell * 2.2
        a, b, c0 = 1.0 + u[0] * p, u[1] * p, u[2] * p * ref * 0.1
        d, e, f0 = u[3] * p, 1.0 + u[4] * p, u[5] * p * ref * 0.1
        g, h = u[6] * p / ref, u[7] * p / ref
        tx = ty = size / 2.0
        d0 = 1.0 - g * tx - h * ty
        coeffs = (
            (a + tx * g) / d0,
            (b + tx * h) / d0,
            (-a * tx - b * ty + c0 + tx * d0) / d0,
            (d + ty * g) / d0,
            (e + ty * h) / d0,
            (-d * tx - e * ty + f0 + ty * d0) / d0,
            g / d0,
            h / d0,
        )
        tile = tile.transform((size, size), Image.PERSPECTIVE, coeffs, resample=Image.BILINEAR)
    layer.paste(tile, (round(cx) - size // 2, round(cy) - size // 2), tile)


def _draw_speedlines_layer(width, height, n_lines=40, color=(0, 0, 0, 255)):
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    cx, cy = width / 2, height / 2
    max_r = math.hypot(width, height) / 2
    inner = min(width, height) * 0.28
    for _ in range(max(1, int(n_lines))):
        ang = float(np.random.uniform(0.0, 2.0 * math.pi))
        if np.random.rand() < 0.18:
            continue
        r0 = inner * float(np.random.uniform(0.6, 1.3))
        r1 = max_r * float(np.random.uniform(0.75, 1.0))
        x0, y0 = cx + r0 * math.cos(ang), cy + r0 * math.sin(ang)
        x1, y1 = cx + r1 * math.cos(ang), cy + r1 * math.sin(ang)
        w = int(np.random.choice([1, 2, 2, 3]))
        draw.line([(x0, y0), (x1, y1)], fill=color, width=w)
    return layer


def _draw_parallel_speedlines_layer(width, height, n_lines=40, color=(0, 0, 0, 255)):
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    ang = float(np.random.choice([0.0, 90.0, np.random.uniform(0, 180)])) * math.pi / 180.0
    dx, dy = math.cos(ang), math.sin(ang)
    nx, ny = -dy, dx
    diag = math.hypot(width, height)
    cx, cy = width / 2, height / 2
    for _ in range(max(1, int(n_lines))):
        if np.random.rand() < 0.18:
            continue
        off = float(np.random.uniform(-0.5, 0.5)) * diag
        length = diag * float(np.random.uniform(0.25, 0.7))
        mid = float(np.random.uniform(-0.35, 0.35)) * diag
        x0, y0 = cx + nx * off + dx * (mid - length / 2), cy + ny * off + dy * (mid - length / 2)
        x1, y1 = cx + nx * off + dx * (mid + length / 2), cy + ny * off + dy * (mid + length / 2)
        draw.line([(x0, y0), (x1, y1)], fill=color, width=int(np.random.choice([1, 2, 2, 3])))
    return layer


def _draw_burst_layer(width, height, ops):
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    if not ops:
        return layer
    xs = [float(op["cx"]) for op in ops]
    ys = [float(op["cy"]) for op in ops]
    cx = sum(xs) / len(xs)
    cy = sum(ys) / len(ys)
    base_r = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 + 20
    base_r = max(30.0, float(base_r))
    n_spikes = int(np.random.randint(10, 17))
    points = []
    for i in range(n_spikes * 2):
        ang = 2.0 * math.pi * i / (n_spikes * 2) + float(np.random.uniform(-0.12, 0.12))
        r = base_r * (float(np.random.uniform(1.05, 1.35)) if i % 2 == 0 else float(np.random.uniform(0.68, 0.85)))
        points.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    draw = ImageDraw.Draw(layer)
    draw.polygon(points, fill=(255, 255, 255, 255), outline=(0, 0, 0, 255))
    return layer


def _shear_layer(img, slant_deg):
    k = math.tan(math.radians(slant_deg))
    w, h = img.size
    shift = k * h
    new_w = max(1, math.ceil(w + abs(shift)))
    tx = -min(0.0, shift)
    arr = np.asarray(img)
    M = np.array([[1.0, k, tx], [0.0, 1.0, 0.0]], dtype=np.float32)
    warped = cv2.warpAffine(
        arr, M, (new_w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)
    )
    return Image.fromarray(warped)


def _draw_tcy_tile(layer, text, cx, cy, font_path, font_size, fill, stroke_width, stroke_fill, angle=0.0):
    cell = int(font_size)
    if not text:
        return
    font = _get_font(font_path, cell)
    try:
        width = font.getlength(text)
    except (OSError, ValueError, RuntimeError):
        width = 0
    if width and width > cell:
        shrunk = max(6, int(cell * cell / width))
        font = _get_font(font_path, shrunk)
    tile = Image.new("RGBA", (cell, cell), (0, 0, 0, 0))
    draw = ImageDraw.Draw(tile)
    kw = {"font": font, "fill": fill, "anchor": "mm"}
    if stroke_width:
        kw.update(stroke_width=stroke_width, stroke_fill=stroke_fill)
    _safe_draw_text(draw, (cell / 2, cell / 2), text, **kw)
    if angle:
        tile = tile.rotate(angle, resample=Image.BICUBIC)
    layer.paste(tile, (round(cx - cell / 2), round(cy - cell / 2)), tile)


def _screentone(h, w):
    period = float(np.random.uniform(3.0, 8.0))
    ang = float(np.random.uniform(0, np.pi))
    freq = 2.0 * np.pi / period
    ca = np.float32(np.cos(ang) * freq)
    sa = np.float32(np.sin(ang) * freq)
    xx = np.arange(w, dtype=np.float32)
    yy = np.arange(h, dtype=np.float32)
    u = (xx * ca)[None, :] + (yy * sa)[:, None]
    v = (-xx * sa)[None, :] + (yy * ca)[:, None]
    pat = np.float32(0.5) * (np.cos(u) + np.cos(v))
    pat -= np.float32(np.random.uniform(0.0, 0.6))
    pat *= np.float32(4.0)
    return np.clip(pat, np.float32(0.0), np.float32(1.0), out=pat)


def crop_by_alpha(img, margin):
    x, y, bw, bh = cv2.boundingRect(img[:, :, 3])
    if bw == 0 or bh == 0:
        raise ValueError("rendered text layer is empty (nothing to crop)")
    img = img[y : y + bh, x : x + bw]
    if margin:
        img = np.pad(img, ((margin, margin), (margin, margin), (0, 0)))
    return img


def _elastic_warp_bgra(img, alpha, sigma):
    """Fast pure-OpenCV elastic warp for bubble contours (replaces Albumentations overhead)."""
    h, w = img.shape[:2]
    # Generate smooth displacement on a coarse grid and upsample once with linear interpolation
    step = max(8, int(round(max(2.0, sigma) * 1.25)))
    gh = max(3, (h + step - 1) // step + 1)
    gw = max(3, (w + step - 1) // step + 1)
    dx_c = np.random.uniform(-1.0, 1.0, (gh, gw)).astype(np.float32)
    dy_c = np.random.uniform(-1.0, 1.0, (gh, gw)).astype(np.float32)
    dx_c = cv2.GaussianBlur(dx_c, (3, 3), 0) * np.float32(alpha * 0.45)
    dy_c = cv2.GaussianBlur(dy_c, (3, 3), 0) * np.float32(alpha * 0.45)
    dx = cv2.resize(dx_c, (w, h), interpolation=cv2.INTER_LINEAR)
    dy = cv2.resize(dy_c, (w, h), interpolation=cv2.INTER_LINEAR)
    map_x = dx + np.arange(w, dtype=np.float32)[None, :]
    map_y = dy + np.arange(h, dtype=np.float32)[:, None]
    return cv2.remap(
        img,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def blend(img, background):
    a3 = cv2.cvtColor(img[:, :, 3], cv2.COLOR_GRAY2BGR)
    inv_a3 = cv2.bitwise_not(a3)
    p1 = cv2.multiply(img[:, :, :3], a3, scale=1.0 / 255.0)
    p2 = cv2.multiply(background, inv_a3, scale=1.0 / 255.0)
    return cv2.add(p1, p2)


def rounded_rectangle(src, top_left, bottom_right, radius=1, color=255, thickness=1, line_type=cv2.LINE_AA):
    p1 = top_left
    p2 = (bottom_right[0], top_left[1])
    p3 = bottom_right
    p4 = (top_left[0], bottom_right[1])

    height = abs(bottom_right[1] - top_left[1])
    width = abs(bottom_right[0] - top_left[0])

    radius = min(radius, 1)
    corner_radius = int(radius * (min(height, width) / 2))

    if thickness < 0:
        top_left_main_rect = (int(p1[0] + corner_radius), int(p1[1]))
        bottom_right_main_rect = (int(p3[0] - corner_radius), int(p3[1]))

        top_left_rect_left = (p1[0], p1[1] + corner_radius)
        bottom_right_rect_left = (p4[0] + corner_radius, p4[1] - corner_radius)

        top_left_rect_right = (p2[0] - corner_radius, p2[1] + corner_radius)
        bottom_right_rect_right = (p3[0], p3[1] - corner_radius)

        all_rects = [
            [top_left_main_rect, bottom_right_main_rect],
            [top_left_rect_left, bottom_right_rect_left],
            [top_left_rect_right, bottom_right_rect_right],
        ]

        [cv2.rectangle(src, rect[0], rect[1], color, thickness) for rect in all_rects]

    cv2.line(
        src,
        (p1[0] + corner_radius, p1[1]),
        (p2[0] - corner_radius, p2[1]),
        color,
        abs(thickness),
        line_type,
    )
    cv2.line(
        src,
        (p2[0], p2[1] + corner_radius),
        (p3[0], p3[1] - corner_radius),
        color,
        abs(thickness),
        line_type,
    )
    cv2.line(
        src,
        (p3[0] - corner_radius, p4[1]),
        (p4[0] + corner_radius, p3[1]),
        color,
        abs(thickness),
        line_type,
    )
    cv2.line(
        src,
        (p4[0], p4[1] - corner_radius),
        (p1[0], p1[1] + corner_radius),
        color,
        abs(thickness),
        line_type,
    )

    cv2.ellipse(
        src,
        (p1[0] + corner_radius, p1[1] + corner_radius),
        (corner_radius, corner_radius),
        180.0,
        0,
        90,
        color,
        thickness,
        line_type,
    )
    cv2.ellipse(
        src,
        (p2[0] - corner_radius, p2[1] + corner_radius),
        (corner_radius, corner_radius),
        270.0,
        0,
        90,
        color,
        thickness,
        line_type,
    )
    cv2.ellipse(
        src,
        (p3[0] - corner_radius, p3[1] - corner_radius),
        (corner_radius, corner_radius),
        0.0,
        0,
        90,
        color,
        thickness,
        line_type,
    )
    cv2.ellipse(
        src,
        (p4[0] + corner_radius, p4[1] - corner_radius),
        (corner_radius, corner_radius),
        90.0,
        0,
        90,
        color,
        thickness,
        line_type,
    )

    return src
