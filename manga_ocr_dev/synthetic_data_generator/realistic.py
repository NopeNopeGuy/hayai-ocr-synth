"""Realistic multilingual manga, manhua, manhwa, and comic OCR crop generator.

Combines all four languages (``ja``, ``zh``, ``ko``, ``en``), Japanese furigana
(``<ruby>base<rt>reading</rt></ruby>``), stylized typography, tight detector-style
crops, and authentic low-resolution / compression degradations into a single
sharded Hugging Face Parquet split (``realistic``).

Key realism features:
- Tight asymmetric detector-style framing (pure white, off-white, gray, black
  narration boxes, pastel webtoon panels, and subtle edge-grazing panel lines).
- Printed dialogue, sparse airy handwritten asides, single-character/short crops,
  stylized soft outer glow halos, hollow outlines, gray-fill + thick-outline,
  gradient double-outline SFX, curved/tilted/diagonal lettering, and vertical CJK.
- Expressive real-world punctuation & symbol enrichment (``…``, ``！？``, ``!?``,
  ``〜``, ``～``, ``・``, ``♡``, ``♥``, ``☆``, ``★``, ``♪``, ``○``, ``×``, ``※``,
  arrows, brackets, standalone voicing marks, and mixed ASCII/digits), always
  checked against font drawability so no tofu renders.
- Authentic low-resolution crops: native small crops (``min(w, h)`` down to 22px)
  and downscale-then-upscale blurry crops, WebP/JPEG recompression, and subtle
  subpixel chroma fringing.
- Real morphological Japanese furigana (via ``furigana.py``) with exact
  ``<ruby>base<rt>reading</rt></ruby>`` ground truth matching every drawn glyph.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from manga_ocr_dev.synthetic_data_generator.edgecases import (
    VOICING_MARKS,
    _clean_jp_line,
    _make_preview_png,
    _write_hf_parquet_shard,
    categorize_ja_fonts,
    inject_nonstd_dakuten,
    load_ja_corpora,
    split_graphemes_with_voicing,
)
from manga_ocr_dev.synthetic_data_generator.edgecases_ko import (
    _COLOR_WASH_NAMES,
    _COLOR_WASH_P,
    _PASTEL_WEBTOON_BG_BGR,
    _clean_ko_line,
    _sample_ko_sfx_text,
    build_ko_color_wash_sample,
    build_ko_floating_sfx_sample,
    build_ko_shout_burst_sample,
    build_ko_tilted_sfx_sample,
    build_ko_vertical_dialogue_sample,
    build_ko_vertical_sfx_sample,
    build_ko_webtoon_color_sample,
    categorize_ko_fonts,
    load_ko_corpora,
)
from manga_ocr_dev.synthetic_data_generator.furigana import (
    build_furigana_sample,
    has_ruby_tags,
)
from manga_ocr_dev.synthetic_data_generator.lang import (
    EN_WORDS,
    SFX_BASES,
)
from manga_ocr_dev.synthetic_data_generator.sfx_text import (
    ChineseSFXComposer,
    EnglishSFXComposer,
    SFXComposer,
)

REALISTIC_MODES: tuple[str, ...] = (
    "ja_printed_tight",
    "ja_handwritten_tight",
    "ja_sfx_realistic",
    "ja_stylized_title",
    "ja_furigana",
    "zh_realistic",
    "ko_realistic",
    "en_realistic",
)

REALISTIC_MODE_ALIASES: dict[str, str | None] = {
    "all": None,
    "realistic": None,
    "realistic_all": None,
    "mixed": None,
    "ja_printed_tight": "ja_printed_tight",
    "ja_printed": "ja_printed_tight",
    "ja_handwritten_tight": "ja_handwritten_tight",
    "ja_handwritten": "ja_handwritten_tight",
    "ja_sfx_realistic": "ja_sfx_realistic",
    "ja_sfx": "ja_sfx_realistic",
    "ja_stylized_title": "ja_stylized_title",
    "ja_stylized": "ja_stylized_title",
    "ja_furigana": "ja_furigana",
    "furigana": "ja_furigana",
    "zh_realistic": "zh_realistic",
    "zh": "zh_realistic",
    "ko_realistic": "ko_realistic",
    "ko": "ko_realistic",
    "en_realistic": "en_realistic",
    "en": "en_realistic",
    "realistic_lowres": "realistic_lowres",
    "lowres": "realistic_lowres",
}

DEFAULT_REALISTIC_MIX: tuple[tuple[str, float], ...] = (
    ("ja_printed_tight", 0.14),
    ("ja_handwritten_tight", 0.08),
    ("ja_sfx_realistic", 0.10),
    ("ja_stylized_title", 0.05),
    ("ja_furigana", 0.08),
    ("zh_realistic", 0.19),
    ("ko_realistic", 0.18),
    ("en_realistic", 0.18),
)

# Expressive tails reflecting modern manga/webtoon punctuation & symbols
_JA_TAIL_SYMBOLS: tuple[str, ...] = (
    "…", "……", "！", "？", "！？", "？！", "!", "?", "!?", "?!",
    "〜", "～", "ー", "♡", "♥", "♡♡", "…♡", "〜♡", "！♡", "？♡",
    "☆", "★", "♪", "○", "○○", "×", "※", "・", "゛",
)
_JA_SFX_TAILS: tuple[str, ...] = (
    "…", "♡", "♡♡", "♥", "〜", "～", "！", "？", "!", "?", "゛", "っ", "ッ", "☆", "♪", "…♡", "っ…", "ッ！",
)
_ZH_TAIL_SYMBOLS: tuple[str, ...] = (
    "…", "……", "！", "？", "！？", "！", "?", "~", "～", "—", "♥", "♡", "☆", "★", "♪", "○",
)
_EN_TAIL_SYMBOLS: tuple[str, ...] = (
    "...", "!", "!!", "?", "?!", "!?", "—", "~", "♥", "♡", "☆", "♪",
)
_ASCII_MIX_TOKENS: tuple[str, ...] = (
    "OK", "NG", "Vol.{}", "P.{}", "No.{}", "Lv.{}", "{}%", "{}万", "{}分", "{}円",
)

_RE_HAS_HAN = re.compile(r"[\u4e00-\u9fff]")
_RE_HAS_LATIN = re.compile(r"[A-Za-z]")
_RE_HAS_JP = re.compile(r"[\u3041-\u3096\u30a1-\u30fa\u4e00-\u9fff]")

_COLOR_SFX_FILLS: tuple[str, ...] = (
    "#111111", "#222222", "#d92638", "#e8590c", "#1971c2", "#9c36b5", "#c2255c", "#0c8599", "#b0b0b0", "#c8c8c8",
)
_STYLIZED_GRAYS: tuple[str, ...] = ("#9e9e9e", "#b0b0b0", "#c4c4c4", "#d6d6d6")
_PAPER_OFFWHITES_BGR: tuple[tuple[int, int, int], ...] = (
    (255, 255, 255),
    (252, 252, 252),
    (246, 244, 240),
    (238, 236, 232),
    (226, 226, 226),
    (204, 204, 204),
)

_JA_SFX_COMP = SFXComposer(SFX_BASES["ja"], ["ー", "ーー", "ッ", "〜", "～", "…"], ["!", "!!", "！", "？", "♡", "♥", "っ", "…", "゛"])
_ZH_SFX_COMP = ChineseSFXComposer(SFX_BASES["zh"], ["—", "——", "～～", "……", "..."], ["!", "！", "？", "！？", "…", "♥", "☆"])
_EN_SFX_COMP = EnglishSFXComposer(SFX_BASES["en"], ["O", "OO", "M", "H", "!!!", "..."], ["!", "!!", "?", "?!", "!?", "...", "♥", "☆"])


def _rng_bool(rng, p: float) -> bool:
    return bool((rng.random() if hasattr(rng, "random") else rng.rand()) < p)


def _rng_float(rng, lo: float, hi: float) -> float:
    return float(rng.uniform(lo, hi))


def _rng_int(rng, lo: int, hi: int) -> int:
    return int(rng.integers(lo, hi) if hasattr(rng, "integers") else rng.randint(lo, hi))


def _rng_choice(rng, seq, p=None):
    if p is not None:
        return seq[int(rng.choice(len(seq), p=p))]
    return seq[_rng_int(rng, 0, len(seq))]


def _normalize_delete_patterns(raw_patterns: list[str] | tuple[str, ...] | str | None) -> list[str]:
    """Normalize delete patterns to paths relative to HF ``data/`` folder."""
    if not raw_patterns:
        return []
    if isinstance(raw_patterns, str):
        items = [p.strip() for p in raw_patterns.split(",") if p.strip()]
    else:
        items = [str(p).strip() for p in raw_patterns if str(p).strip()]
    out: list[str] = []
    for item in items:
        clean = item.replace("\\", "/").lstrip("/").removeprefix("data/")
        if clean and clean not in out:
            out.append(clean)
    return out


def _tight_margins(rng, *, min_px: int = 2, max_px: int = 12) -> tuple[int, int, int, int]:
    """Asymmetric tight detector-style crop margins ``(top, bottom, left, right)``."""
    return (
        _rng_int(rng, min_px, max_px + 1),
        _rng_int(rng, min_px, max_px + 1),
        _rng_int(rng, min_px, max_px + 1),
        _rng_int(rng, min_px, max_px + 1),
    )


def _assert_all_drawable(lines: list[str], font_path: str, is_drawable_fn) -> None:
    if not lines:
        raise ValueError("empty lines")
    for ch in set("".join(lines)):
        if ch.isspace() or ch in VOICING_MARKS:
            continue
        if not is_drawable_fn(font_path, ch):
            raise ValueError(f"font cannot draw {ch!r}")


def _maybe_append_symbol(rng, text: str, pool: tuple[str, ...], font_path: str, is_drawable_fn, prob: float) -> str:
    if not text or not _rng_bool(rng, prob):
        return text
    valid = [sym for sym in pool if all(is_drawable_fn(font_path, c) for c in sym)]
    if not valid:
        return text
    sym = _rng_choice(rng, valid)
    return text + sym


def _maybe_mix_ascii_token(rng, text: str, font_path: str, is_drawable_fn, prob: float) -> str:
    if not text or len(text) > 14 or not _rng_bool(rng, prob):
        return text
    tmpl = _rng_choice(rng, _ASCII_MIX_TOKENS)
    tok = tmpl.format(_rng_int(rng, 2, 99)) if "{}" in tmpl else tmpl
    if not all(is_drawable_fn(font_path, c) for c in tok):
        return text
    return f"{tok}{text}" if _rng_bool(rng, 0.35) else f"{text}{tok}"


def _wrap_text(text: str, *, max_chars: int, max_lines: int, space_words: bool = False) -> list[str]:
    clean = re.sub(r"\s+", " ", text.strip())
    if not clean:
        return []
    if space_words:
        words = clean.split(" ")
        lines: list[str] = []
        cur = ""
        for w in words:
            if not cur:
                cur = w
            elif len(cur) + 1 + len(w) <= max_chars:
                cur = f"{cur} {w}"
            else:
                lines.append(cur)
                cur = w
                if len(lines) >= max_lines:
                    break
        if cur and len(lines) < max_lines:
            lines.append(cur)
        return [ln[: max_chars + 4].strip() for ln in lines if ln.strip()]

    out: list[str] = []
    pos = 0
    while pos < len(clean) and len(out) < max_lines:
        seg = clean[pos : pos + max_chars].strip()
        if seg:
            out.append(seg)
        pos += max_chars
    return out


# -----------------------------------------------------------------------------
# Realistic post-processing (low-res, WebP/JPEG, chroma fringe, border slivers)
# -----------------------------------------------------------------------------
def apply_chroma_fringe_bgr(img: np.ndarray, *, rng=None) -> np.ndarray:
    """Apply subtle 1px RGB subpixel/chroma anti-aliasing fringe seen in web crops."""
    rng = rng if rng is not None else np.random
    if img.ndim == 2:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        bgr = img.copy()
    h, w = bgr.shape[:2]
    if min(h, w) < 16:
        return bgr
    direction = 1 if _rng_bool(rng, 0.5) else -1
    strength = _rng_float(rng, 0.25, 0.65)
    shifted_r = np.roll(bgr[:, :, 2], direction, axis=1)
    shifted_b = np.roll(bgr[:, :, 0], -direction, axis=1)
    if direction > 0:
        shifted_r[:, 0] = bgr[:, 0, 2]
        shifted_b[:, -1] = bgr[:, -1, 0]
    else:
        shifted_r[:, -1] = bgr[:, -1, 2]
        shifted_b[:, 0] = bgr[:, 0, 0]
    bgr[:, :, 2] = np.clip(bgr[:, :, 2].astype(np.float32) * (1.0 - strength) + shifted_r.astype(np.float32) * strength, 0, 255).astype(np.uint8)
    bgr[:, :, 0] = np.clip(bgr[:, :, 0].astype(np.float32) * (1.0 - strength) + shifted_b.astype(np.float32) * strength, 0, 255).astype(np.uint8)
    return bgr


def apply_border_sliver_bgr(img: np.ndarray, *, rng=None) -> np.ndarray:
    """Draw a thin outer panel-border or bubble-edge sliver hugging 1-2 crop sides."""
    rng = rng if rng is not None else np.random
    out = img.copy()
    h, w = out.shape[:2]
    if min(h, w) < 24:
        return out
    is_gray = out.ndim == 2
    med = float(np.median(out))
    col = (235 if med < 100.0 else _rng_int(rng, 5, 55))
    if not is_gray:
        col = (col, col, col)
    th = 1 if min(h, w) < 96 else _rng_choice(rng, (1, 2, 2))
    sides = _rng_choice(rng, ((0,), (1,), (2,), (3,), (2, 3), (0, 1)))
    for s in sides:
        off = _rng_int(rng, 0, 2)
        if s == 0:
            cv2.line(out, (0, off), (w - 1, off), col, th)
        elif s == 1:
            cv2.line(out, (0, h - 1 - off), (w - 1, h - 1 - off), col, th)
        elif s == 2:
            cv2.line(out, (off, 0), (off, h - 1), col, th)
        else:
            cv2.line(out, (w - 1 - off, 0), (w - 1 - off, h - 1), col, th)
    return out


def apply_realistic_postprocess_bgr(
    img: np.ndarray,
    rng,
    *,
    force_lowres: bool = False,
    lowres_prob: float = 0.38,
    allow_border_sliver: bool = True,
    allow_chroma_fringe: bool = True,
    webp_prob: float = 0.22,
    jpeg_prob: float = 0.36,
) -> np.ndarray:
    """Apply realistic crop degradations: border slivers, chroma fringe, low-res, WebP/JPEG."""
    out = img

    if allow_border_sliver and _rng_bool(rng, 0.24):
        out = apply_border_sliver_bgr(out, rng=rng)

    if allow_chroma_fringe and _rng_bool(rng, 0.16):
        out = apply_chroma_fringe_bgr(out, rng=rng)

    # Authentic low-resolution crop distribution:
    # - native small crops (min(w, h) in [22, 84]) matching real tight comic crops
    # - downscale-then-upscale blurry web/reader screenshots
    do_lowres = force_lowres or _rng_bool(rng, lowres_prob)
    if do_lowres:
        h, w = out.shape[:2]
        min_side = min(h, w)
        mode_roll = _rng_float(rng, 0.0, 1.0)
        if mode_roll < 0.62 and min_side > 30:
            # Native low-res crop (actually saved small!)
            target_min = _rng_int(rng, 24, min(86, max(25, min_side - 4)))
            scale = max(0.18, min(0.85, target_min / float(min_side)))
            nw = max(20, round(w * scale))
            nh = max(20, round(h * scale))
            if nw < w or nh < h:
                interp = cv2.INTER_AREA if _rng_bool(rng, 0.85) else cv2.INTER_LINEAR
                out = cv2.resize(out, (nw, nh), interpolation=interp)
        else:
            # Downscale then upscale back (blurry/pixelated screenshot crop)
            scale = _rng_float(rng, 0.30, 0.62)
            nw = max(18, round(w * scale))
            nh = max(18, round(h * scale))
            if nw < w and nh < h:
                small = cv2.resize(out, (nw, nh), interpolation=cv2.INTER_AREA)
                up_interp = _rng_choice(rng, (cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_NEAREST), p=[0.60, 0.30, 0.10])
                out = cv2.resize(small, (w, h), interpolation=up_interp)

    # Occasional mild Gaussian soften on very crisp digital renders
    if _rng_bool(rng, 0.14) and min(out.shape[:2]) >= 28:
        out = cv2.GaussianBlur(out, (3, 3), _rng_float(rng, 0.35, 0.75))

    # Realistic WebP lossy compression (common on modern digital/web comics)
    if _rng_bool(rng, webp_prob):
        wq = _rng_int(rng, 28, 78)
        ok, buf = cv2.imencode(".webp", out, [int(cv2.IMWRITE_WEBP_QUALITY), wq])
        if ok:
            flags = cv2.IMREAD_COLOR if out.ndim == 3 else cv2.IMREAD_GRAYSCALE
            dec = cv2.imdecode(buf, flags)
            if dec is not None:
                out = dec
    elif _rng_bool(rng, jpeg_prob):
        jq = _rng_int(rng, 24, 82)
        ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), jq])
        if ok:
            flags = cv2.IMREAD_COLOR if out.ndim == 3 else cv2.IMREAD_GRAYSCALE
            dec = cv2.imdecode(buf, flags)
            if dec is not None:
                out = dec

    return out


# -----------------------------------------------------------------------------
# Realistic builders (JA, JA furigana, ZH, KO, EN)
# -----------------------------------------------------------------------------
def build_ja_printed_tight_sample(
    rng,
    blocks: list[list[str]],
    font_path: str,
    is_drawable_fn,
    *,
    force_lowres: bool = False,
) -> tuple[list[str], dict]:
    """Tight printed Japanese dialogue/narration crop (stark white, off-white, or dark box)."""
    blk = list(blocks[_rng_int(rng, 0, len(blocks))])
    # Mix single-column narrow strips, short 1-4 char utterances, and 2-4 column blocks
    shape_roll = _rng_float(rng, 0.0, 1.0)
    if shape_roll < 0.16:
        # Short punchy utterance (1-4 chars)
        raw = _clean_jp_line(str(_rng_choice(rng, blk)))
        cls = split_graphemes_with_voicing(raw)
        take = _rng_int(rng, 1, min(5, max(2, len(cls) + 1)))
        start = _rng_int(rng, 0, max(1, len(cls) - take + 1))
        ln = "".join(cls[start : start + take]).strip()
        ln = _maybe_append_symbol(rng, ln, _JA_TAIL_SYMBOLS, font_path, is_drawable_fn, prob=0.45)
        lines = [ln]
        vertical = _rng_bool(rng, 0.80)
    elif shape_roll < 0.56:
        # Single narrow vertical column (huge share of real dialogue crops!)
        raw = _clean_jp_line(str(_rng_choice(rng, blk)))
        raw = _maybe_mix_ascii_token(rng, raw, font_path, is_drawable_fn, prob=0.08)
        raw = _maybe_append_symbol(rng, raw, _JA_TAIL_SYMBOLS, font_path, is_drawable_fn, prob=0.28)
        lines = _wrap_text(raw, max_chars=_rng_int(rng, 6, 16), max_lines=1)
        vertical = _rng_bool(rng, 0.90)
    else:
        n_lines = _rng_int(rng, 2, min(5, max(3, len(blk) + 1)))
        start = _rng_int(rng, 0, max(1, len(blk) - n_lines + 1))
        joined = "".join(_clean_jp_line(x) for x in blk[start : start + n_lines])
        joined = _maybe_append_symbol(rng, joined, _JA_TAIL_SYMBOLS, font_path, is_drawable_fn, prob=0.22)
        lines = _wrap_text(joined, max_chars=_rng_int(rng, 7, 15), max_lines=n_lines)
        vertical = _rng_bool(rng, 0.86)

    lines = [ln for ln in lines if ln]
    if lines and _rng_bool(rng, 0.24):
        idx_ln = _rng_int(rng, 0, len(lines))
        lines[idx_ln] = inject_nonstd_dakuten(
            lines[idx_ln], rng, prob=1.0, max_marks=2, allow_consonant=True, allow_handakuten_prob=0.06
        )
    _assert_all_drawable(lines, font_path, is_drawable_fn)

    dark_box = _rng_bool(rng, 0.14)
    in_bubble = (not dark_box) and _rng_bool(rng, 0.18)
    bg_col = (_rng_int(rng, 0, 22),) * 3 if dark_box else _rng_choice(rng, _PAPER_OFFWHITES_BGR)
    fg_col = "white" if dark_box else "black"

    font_size = _rng_int(rng, 24, 46) if force_lowres else _rng_int(rng, 30, 56)
    use_glow = (not in_bubble) and _rng_bool(rng, 0.08)
    params = {
        "lang": "ja",
        "font_path": font_path,
        "font_size": font_size,
        "vertical": vertical,
        "line_height": _rng_float(rng, 0.08, 0.34),
        "letter_spacing": _rng_float(rng, -0.04, 0.10),
        "text_color": fg_col,
        "color_mode": "solid",
        "stroke_size": 0,
        "draw_bubble": in_bubble,
        "bubble_style": _rng_choice(rng, ("round", "thought", "whisper")) if in_bubble else None,
        "clean_bg": not in_bubble,
        "clean_bg_color": bg_col if not in_bubble else None,
        "clean_margin": _tight_margins(rng, min_px=2, max_px=11),
        "clean_bleedthrough": (not dark_box) and _rng_bool(rng, 0.14),
        "glow_blur": _rng_float(rng, 3.0, 6.5) if use_glow else 0.0,
        "glow_color": "black" if dark_box else "#303030",
        "glow_alpha": _rng_float(rng, 0.55, 0.85) if use_glow else 0.0,
        "perspective": _rng_float(rng, 0.03, 0.09) if _rng_bool(rng, 0.12) else False,
        "warp_curve": _rng_float(rng, 0.02, 0.05) if _rng_bool(rng, 0.06) else False,
        "gutter_shadow": _rng_bool(rng, 0.12),
        "hollow": False,
        "faint": False,
        "distress": False,
        "extrude": False,
        "irregular": False,
        "raw_scan_hard": False,
        "trunc_prob": 0.0,
        "fg_occlude_prob": 0.04,
        "no_invert": True,
        "dakuten_placement": _rng_choice(rng, ("tight", "auto", "loose"), p=[0.28, 0.46, 0.26]),
        "min_output_side": 20,
        "min_effective_font": 10.0,
        "allow_thin_strip": True,
    }
    return lines, params


def build_ja_handwritten_tight_sample(
    rng,
    blocks: list[list[str]],
    font_path: str,
    is_drawable_fn,
    *,
    force_lowres: bool = False,
) -> tuple[list[str], dict]:
    """Sparse, airy, thin-pen handwritten dialogue & aside column crops."""
    blk = list(blocks[_rng_int(rng, 0, len(blocks))])
    raw = _clean_jp_line(str(_rng_choice(rng, blk)))
    if _rng_bool(rng, 0.30):
        cls = split_graphemes_with_voicing(raw)
        take = _rng_int(rng, 2, min(8, max(3, len(cls) + 1)))
        raw = "".join(cls[:take])
    raw = _maybe_append_symbol(rng, raw, _JA_TAIL_SYMBOLS, font_path, is_drawable_fn, prob=0.40)
    vertical = _rng_bool(rng, 0.84)
    n_lines = 1 if _rng_bool(rng, 0.58) else _rng_int(rng, 2, 4)
    lines = _wrap_text(raw, max_chars=_rng_int(rng, 4, 12), max_lines=n_lines)
    if not lines:
        raise ValueError("empty handwritten lines")
    if _rng_bool(rng, 0.42):
        idx_ln = _rng_int(rng, 0, len(lines))
        lines[idx_ln] = inject_nonstd_dakuten(
            lines[idx_ln], rng, prob=1.0, max_marks=2, allow_consonant=True, allow_handakuten_prob=0.08
        )
    _assert_all_drawable(lines, font_path, is_drawable_fn)

    on_art = _rng_bool(rng, 0.25)
    bg_col = _rng_choice(rng, _PAPER_OFFWHITES_BGR[:4])
    ink_v = _rng_int(rng, 0, 58)
    fg_col = f"#{ink_v:02x}{ink_v:02x}{ink_v:02x}"
    font_size = _rng_int(rng, 26, 48) if force_lowres else _rng_int(rng, 32, 68)
    params = {
        "lang": "ja",
        "font_path": font_path,
        "font_size": font_size,
        "vertical": vertical,
        "line_height": _rng_float(rng, 0.16, 0.48),
        "letter_spacing": _rng_float(rng, 0.04, 0.42),  # airy sparse hand-lettered spacing
        "text_color": fg_col,
        "stroke_color": "white",
        "stroke_size": _rng_choice(rng, (3, 4, 5)) if on_art else 0,
        "color_mode": "solid",
        "draw_bubble": False,
        "tight": on_art,
        "clean_bg": not on_art,
        "clean_bg_color": bg_col if not on_art else None,
        "clean_margin": _tight_margins(rng, min_px=3, max_px=14),
        "hard_manga_bg": on_art and _rng_bool(rng, 0.50),
        "irregular": True,
        "line_scale_min": 0.62 if n_lines > 1 else 0.90,  # mixed-size aside columns!
        "line_scale_max": 1.18,
        "line_shift": _rng_float(rng, 0.20, 0.65),
        "char_jitter_prob": 0.72,
        "char_scale_min": 0.76,
        "char_scale_max": 1.24,
        "wobble": _rng_float(rng, 0.04, 0.11),
        "rotate": _rng_float(rng, 2.0, 9.5),
        "small_kana": True,
        "taper_end_prob": 0.30,
        "slant": _rng_float(rng, -12.0, 12.0) if _rng_bool(rng, 0.32) else 0.0,
        "ink_weight": "thin" if _rng_bool(rng, 0.22) else None,
        "warp_curve": False,
        "perspective": _rng_float(rng, 0.03, 0.08) if _rng_bool(rng, 0.10) else False,
        "hollow": False,
        "faint": False,
        "distress": False,
        "extrude": False,
        "raw_scan_hard": False,
        "trunc_prob": 0.0,
        "fg_occlude_prob": 0.05 if on_art else 0.0,
        "no_invert": True,
        "dakuten_placement": _rng_choice(rng, ("tight", "auto", "loose"), p=[0.24, 0.44, 0.32]),
        "min_output_side": 20,
        "min_effective_font": 10.0,
        "allow_thin_strip": True,
    }
    return lines, params


def build_ja_sfx_realistic_sample(
    rng,
    font_path: str,
    is_drawable_fn,
    *,
    force_lowres: bool = False,
) -> tuple[list[str], dict]:
    """Realistic Japanese SFX: 1-4 chars, hollow, gray-fill+outline, gradient+double-outline, tilted, hearts."""
    from manga_ocr_dev.synthetic_data_generator.utils import get_font_cmap_chars

    try:
        cmap = get_font_cmap_chars(font_path)
        vocab = {chr(cp) for cp in cmap if cp < 0x10000}
    except Exception:  # noqa: BLE001
        vocab = set("".join(SFX_BASES["ja"]))

    sfx_txt = None
    for _ in range(12):
        cand = _JA_SFX_COMP.sample(vocab, max_len=6)
        if cand and all(is_drawable_fn(font_path, c) for c in cand):
            sfx_txt = cand
            break
    if not sfx_txt:
        cands = [b for b in SFX_BASES["ja"] if all(is_drawable_fn(font_path, c) for c in b)]
        if not cands:
            raise ValueError(f"font {font_path} cannot draw JA SFX")
        sfx_txt = _rng_choice(rng, cands)

    # Bias toward short 1-4 char SFX (matches real distribution)
    cls = split_graphemes_with_voicing(sfx_txt)
    if len(cls) > 4 and _rng_bool(rng, 0.65):
        sfx_txt = "".join(cls[: _rng_int(rng, 1, 5)])
    if _rng_bool(rng, 0.48):
        sfx_txt = inject_nonstd_dakuten(
            sfx_txt, rng, prob=1.0, max_marks=2, allow_consonant=True, allow_handakuten_prob=0.06
        )
    sfx_txt = _maybe_append_symbol(rng, sfx_txt, _JA_SFX_TAILS, font_path, is_drawable_fn, prob=0.36)
    _assert_all_drawable([sfx_txt], font_path, is_drawable_fn)

    style_roll = _rng_float(rng, 0.0, 1.0)
    hollow = style_roll < 0.14
    gray_outline = 0.14 <= style_roll < 0.28
    grad_double = 0.28 <= style_roll < 0.42
    glow_halo = 0.42 <= style_roll < 0.54
    invert_white = 0.54 <= style_roll < 0.66

    if hollow:
        text_color, stroke_color, stroke_size = "black", "black", _rng_int(rng, 2, 5)
    elif gray_outline:
        text_color, stroke_color, stroke_size = _rng_choice(rng, _STYLIZED_GRAYS), "black", _rng_int(rng, 3, 7)
    elif invert_white:
        text_color, stroke_color, stroke_size = "white", "black", _rng_int(rng, 3, 8)
    else:
        text_color = _rng_choice(rng, _COLOR_SFX_FILLS) if _rng_bool(rng, 0.22) else "black"
        stroke_color = "black" if text_color in ("#b0b0b0", "#c8c8c8") else "white"
        stroke_size = _rng_int(rng, 4, 8) if not _rng_bool(rng, 0.25) else _rng_int(rng, 2, 5)

    on_clean = _rng_bool(rng, 0.42)
    if not on_clean and stroke_size < 4:
        stroke_size = 4
    vertical = _rng_bool(rng, 0.64)
    rot_roll = _rng_float(rng, 0.0, 1.0)
    block_rot = _rng_float(rng, -32.0, 32.0) if rot_roll < 0.26 else 0.0
    font_size = _rng_int(rng, 44, 92) if force_lowres else _rng_int(rng, 58, 136)

    params = {
        "sfx": True,
        "lang": "ja",
        "font_path": font_path,
        "font_size": font_size,
        "vertical": vertical,
        "letter_spacing": _rng_float(rng, -0.10, 0.16),
        "text_color": text_color,
        "stroke_color": stroke_color,
        "stroke_size": stroke_size,
        "color_mode": "solid",
        "hollow": hollow,
        "ink_texture": "gradient" if grad_double else "solid",
        "sfx_double_outline": grad_double or _rng_bool(rng, 0.24),
        "sfx_curve": _rng_choice(rng, ("straight", "arc", "diagonal", "wave"), p=[0.48, 0.22, 0.18, 0.12]),
        "sfx_curve_amp": _rng_float(rng, 0.04, 0.20),
        "sfx_rotate": _rng_float(rng, 2.0, 13.0),
        "sfx_block_rotate": block_rot,
        "sfx_persp": _rng_float(rng, 0.04, 0.14) if _rng_bool(rng, 0.30) else 0.0,
        "sfx_wobble": _rng_float(rng, 0.03, 0.12),
        "sfx_speedlines": (not on_clean) and _rng_bool(rng, 0.16),
        "sfx_burst": (not on_clean) and _rng_bool(rng, 0.08),
        "glow_blur": _rng_float(rng, 3.5, 7.5) if glow_halo else 0.0,
        "glow_color": "white" if invert_white else "#222222",
        "glow_alpha": _rng_float(rng, 0.60, 0.92) if glow_halo else 0.0,
        "draw_bubble": False,
        "tight": not on_clean,
        "clean_bg": on_clean,
        "clean_bg_color": _rng_choice(rng, _PAPER_OFFWHITES_BGR) if on_clean else None,
        "clean_margin": _tight_margins(rng, min_px=2, max_px=10),
        "hard_manga_bg": (not on_clean) and _rng_bool(rng, 0.55),
        "warp_curve": False,
        "raw_scan_hard": False,
        "trunc_prob": 0.0,
        "fg_occlude_prob": 0.0,
        "no_invert": True,
        "dakuten_placement": _rng_choice(rng, ("tight", "auto", "loose"), p=[0.22, 0.44, 0.34]),
        "min_output_side": 20,
        "min_effective_font": 10.0,
        "allow_thin_strip": True,
    }
    return [sfx_txt], params


def build_ja_stylized_title_sample(
    rng,
    blocks: list[list[str]],
    font_path: str,
    is_drawable_fn,
) -> tuple[list[str], dict]:
    """Stylized soft-glow, gray-fill+outline, or bold tight horizontal/vertical titles & signs."""
    blk = list(blocks[_rng_int(rng, 0, len(blocks))])
    raw = _clean_jp_line(str(_rng_choice(rng, blk)))
    raw = _maybe_mix_ascii_token(rng, raw, font_path, is_drawable_fn, prob=0.14)
    vertical = _rng_bool(rng, 0.58)
    lines = _wrap_text(raw, max_chars=_rng_int(rng, 4, 10), max_lines=_rng_int(rng, 1, 3))
    lines = [ln for ln in lines if ln]
    if lines and _rng_bool(rng, 0.22):
        idx_ln = _rng_int(rng, 0, len(lines))
        lines[idx_ln] = inject_nonstd_dakuten(lines[idx_ln], rng, prob=1.0, max_marks=1, allow_consonant=True)
    _assert_all_drawable(lines, font_path, is_drawable_fn)

    style = _rng_choice(rng, ("soft_glow_dark", "soft_glow_light", "gray_outline", "bold_clean", "dark_bar"))
    if style == "soft_glow_dark":
        bg_col = _rng_choice(rng, _PAPER_OFFWHITES_BGR[:3])
        params_style = {
            "text_color": "#111111",
            "stroke_size": 0,
            "glow_blur": _rng_float(rng, 5.0, 10.5),
            "glow_color": "#181818",
            "glow_alpha": _rng_float(rng, 0.72, 0.95),
            "glow_spread": _rng_int(rng, 2, 5),
        }
    elif style == "soft_glow_light":
        bg_col = (_rng_int(rng, 18, 65),) * 3
        params_style = {
            "text_color": "white",
            "stroke_size": 0,
            "glow_blur": _rng_float(rng, 4.5, 9.0),
            "glow_color": "white",
            "glow_alpha": _rng_float(rng, 0.65, 0.92),
            "glow_spread": _rng_int(rng, 1, 4),
        }
    elif style == "gray_outline":
        bg_col = _rng_choice(rng, _PAPER_OFFWHITES_BGR[2:])
        params_style = {
            "text_color": _rng_choice(rng, _STYLIZED_GRAYS),
            "stroke_color": "black",
            "stroke_size": _rng_int(rng, 3, 6),
        }
    elif style == "dark_bar":
        bg_col = (_rng_int(rng, 0, 20),) * 3
        params_style = {"text_color": "white", "stroke_size": 0}
    else:
        bg_col = _rng_choice(rng, _PAPER_OFFWHITES_BGR[:2])
        params_style = {"text_color": "black", "stroke_size": 0}

    params = {
        "lang": "ja",
        "font_path": font_path,
        "font_size": _rng_int(rng, 38, 68),
        "vertical": vertical,
        "line_height": _rng_float(rng, 0.14, 0.34),
        "letter_spacing": _rng_float(rng, -0.02, 0.12),
        "color_mode": "solid",
        "draw_bubble": False,
        "clean_bg": True,
        "clean_bg_color": bg_col,
        "clean_margin": _tight_margins(rng, min_px=5, max_px=16),
        "warp_curve": False,
        "perspective": False,
        "hollow": False,
        "faint": False,
        "distress": False,
        "extrude": False,
        "irregular": False,
        "raw_scan_hard": False,
        "trunc_prob": 0.0,
        "no_invert": True,
        "dakuten_placement": _rng_choice(rng, ("tight", "auto", "loose"), p=[0.30, 0.44, 0.26]),
        "min_output_side": 22,
        "min_effective_font": 11.0,
        "allow_thin_strip": True,
        **params_style,
    }
    return lines, params


def build_ja_furigana_realistic_sample(
    rng,
    blocks: list[list[str]],
    font_path: str,
    is_drawable_fn,
    *,
    force_lowres: bool = False,
) -> tuple[list[str], dict]:
    """Japanese furigana crop with exact ``<ruby>base<rt>reading</rt></ruby>`` ground truth."""
    fg_mode = _rng_choice(
        rng,
        ("furigana_bubble_v", "furigana_bubble_h", "furigana_clean", "furigana_flat"),
        p=[0.42, 0.18, 0.28, 0.12],
    )
    lines, params = build_furigana_sample(rng, blocks, font_path, is_drawable_fn, mode=fg_mode)
    if params.get("clean_bg"):
        params["clean_margin"] = _tight_margins(rng, min_px=3, max_px=12)
        if _rng_bool(rng, 0.14):
            v = _rng_int(rng, 4, 24)
            params["clean_bg_color"] = (v, v, v)
            params["text_color"] = "white"
    if force_lowres:
        params["font_size"] = _rng_int(rng, 24, 38)
    params["min_output_side"] = 20
    params["min_effective_font"] = 10.0
    params["allow_thin_strip"] = True
    params["real_kana"] = False
    return lines, params


def build_zh_realistic_sample(
    rng,
    zh_lines: list[str],
    font_path: str,
    is_drawable_fn,
    *,
    force_lowres: bool = False,
) -> tuple[list[str], dict]:
    """Realistic Chinese (Simplified/Traditional) manhua/webtoon dialogue, narration, and SFX."""
    from manga_ocr_dev.synthetic_data_generator.utils import get_font_cmap_chars

    sub_roll = _rng_float(rng, 0.0, 1.0)
    if sub_roll < 0.20:
        # Chinese SFX
        try:
            cmap = get_font_cmap_chars(font_path)
            vocab = {chr(cp) for cp in cmap if cp < 0x10000}
        except Exception:  # noqa: BLE001
            vocab = set("".join(SFX_BASES["zh"]))
        sfx_txt = None
        for _ in range(10):
            cand = _ZH_SFX_COMP.sample(vocab, max_len=6)
            if cand and all(is_drawable_fn(font_path, c) for c in cand):
                sfx_txt = cand
                break
        if not sfx_txt:
            cands = [b for b in SFX_BASES["zh"] if all(is_drawable_fn(font_path, c) for c in b)]
            sfx_txt = _rng_choice(rng, cands) if cands else "轰"
        sfx_txt = _maybe_append_symbol(rng, sfx_txt, _ZH_TAIL_SYMBOLS, font_path, is_drawable_fn, prob=0.35)
        _assert_all_drawable([sfx_txt], font_path, is_drawable_fn)
        is_color = _rng_bool(rng, 0.45)
        params = {
            "sfx": True,
            "lang": "zh",
            "font_path": font_path,
            "font_size": _rng_int(rng, 44, 92) if force_lowres else _rng_int(rng, 58, 128),
            "vertical": _rng_bool(rng, 0.36),
            "text_color": _rng_choice(rng, _COLOR_SFX_FILLS) if is_color else "black",
            "stroke_color": "white",
            "stroke_size": _rng_int(rng, 2, 7),
            "color_mode": "solid",
            "sfx_curve": _rng_choice(rng, ("straight", "arc", "diagonal", "wave")),
            "sfx_block_rotate": _rng_float(rng, -24.0, 24.0) if _rng_bool(rng, 0.35) else 0.0,
            "sfx_double_outline": _rng_bool(rng, 0.25),
            "draw_bubble": False,
            "tight": True,
            "hard_manga_bg": _rng_bool(rng, 0.55),
            "trunc_prob": 0.0,
            "no_invert": True,
            "min_output_side": 20,
            "min_effective_font": 10.0,
            "allow_thin_strip": True,
        }
        return [sfx_txt], params

    if not zh_lines:
        raise ValueError("empty Chinese corpus")
    raw = str(_rng_choice(rng, zh_lines)).strip()
    raw = _maybe_append_symbol(rng, raw, _ZH_TAIL_SYMBOLS, font_path, is_drawable_fn, prob=0.25)
    vertical = _rng_bool(rng, 0.34)
    lines = _wrap_text(raw, max_chars=_rng_int(rng, 5, 13), max_lines=_rng_int(rng, 1, 4))
    _assert_all_drawable(lines, font_path, is_drawable_fn)

    webtoon = _rng_bool(rng, 0.24)
    dark_box = (not webtoon) and _rng_bool(rng, 0.12)
    in_bubble = (not webtoon) and (not dark_box) and _rng_bool(rng, 0.32)
    if webtoon:
        bg_col = _rng_choice(rng, _PASTEL_WEBTOON_BG_BGR)
        txt_col = _rng_choice(rng, ("#181818", "#c92a2a", "#1864ab", "#862e9c", "#a61e4d"))
    elif dark_box:
        bg_col = (_rng_int(rng, 0, 24),) * 3
        txt_col = "white"
    else:
        bg_col = _rng_choice(rng, _PAPER_OFFWHITES_BGR)
        txt_col = "black"

    params = {
        "lang": "zh",
        "font_path": font_path,
        "font_size": _rng_int(rng, 24, 42) if force_lowres else _rng_int(rng, 28, 52),
        "vertical": vertical,
        "line_height": _rng_float(rng, 0.14, 0.38),
        "text_color": txt_col,
        "color_mode": "solid",
        "stroke_size": 0,
        "draw_bubble": in_bubble,
        "bubble_style": _rng_choice(rng, ("round", "thought", "shout", "whisper")) if in_bubble else None,
        "clean_bg": not in_bubble,
        "clean_bg_color": bg_col if not in_bubble else None,
        "clean_margin": _tight_margins(rng, min_px=2, max_px=12),
        "chroma_bleed": webtoon and _rng_bool(rng, 0.65),
        "irregular": (not in_bubble) and (not force_lowres) and _rng_bool(rng, 0.14),
        "glow_blur": _rng_float(rng, 3.0, 6.5) if _rng_bool(rng, 0.08) else 0.0,
        "perspective": _rng_float(rng, 0.03, 0.09) if _rng_bool(rng, 0.12) else False,
        "warp_curve": False,
        "hollow": False,
        "faint": False,
        "distress": False,
        "extrude": False,
        "trunc_prob": 0.0,
        "no_invert": True,
        "min_output_side": 20,
        "min_effective_font": 10.0,
        "allow_thin_strip": True,
    }
    return lines, params


def build_ko_realistic_sample(
    rng,
    ko_lines: list[str],
    font_path: str,
    is_drawable_fn,
    *,
    force_lowres: bool = False,
) -> tuple[list[str], dict]:
    """Realistic Korean manhwa/webtoon dialogue, color-wash, and vertical/tilted SFX."""
    roll = _rng_float(rng, 0.0, 1.0)
    if roll < 0.14:
        lines, params = build_ko_vertical_sfx_sample(rng, font_path, is_drawable_fn)
    elif roll < 0.28:
        lines, params = build_ko_color_wash_sample(rng, font_path, is_drawable_fn, ko_lines)
    elif roll < 0.36:
        lines, params = build_ko_tilted_sfx_sample(rng, font_path, is_drawable_fn)
    elif roll < 0.42:
        lines, params = build_ko_floating_sfx_sample(rng, font_path, is_drawable_fn)
    elif roll < 0.48:
        lines, params = build_ko_shout_burst_sample(rng, font_path, is_drawable_fn, ko_lines)
    elif roll < 0.54 and ko_lines:
        lines, params = build_ko_vertical_dialogue_sample(rng, ko_lines, font_path, is_drawable_fn)
    elif roll < 0.62 and ko_lines:
        lines, params = build_ko_webtoon_color_sample(rng, ko_lines, font_path, is_drawable_fn)
    else:
        if not ko_lines:
            sfx_txt = _sample_ko_sfx_text(rng, font_path, is_drawable_fn, style="floating")
            lines, params = [sfx_txt], {"lang": "ko", "font_path": font_path, "font_size": 42, "vertical": False, "clean_bg": True}
        else:
            raw = _clean_ko_line(str(_rng_choice(rng, ko_lines)))
            raw = _maybe_append_symbol(rng, raw, ("…", "!", "!!", "?", "?!", "~", "♥", "♡"), font_path, is_drawable_fn, prob=0.28)
            lines = _wrap_text(raw, max_chars=_rng_int(rng, 8, 18), max_lines=_rng_int(rng, 1, 3), space_words=True)
            _assert_all_drawable(lines, font_path, is_drawable_fn)
            dark_box = _rng_bool(rng, 0.12)
            in_bubble = (not dark_box) and _rng_bool(rng, 0.35)
            tint = _rng_choice(rng, _COLOR_WASH_NAMES, p=_COLOR_WASH_P) if _rng_bool(rng, 0.14) else None
            params = {
                "lang": "ko",
                "font_path": font_path,
                "font_size": _rng_int(rng, 24, 42) if force_lowres else _rng_int(rng, 28, 50),
                "vertical": False,
                "line_height": _rng_float(rng, 0.18, 0.42),
                "text_color": "white" if dark_box else "black",
                "color_mode": "solid",
                "stroke_size": 0,
                "draw_bubble": in_bubble,
                "bubble_style": _rng_choice(rng, ("round", "thought", "whisper")) if in_bubble else None,
                "clean_bg": not in_bubble,
                "clean_bg_color": ((_rng_int(rng, 0, 22),) * 3 if dark_box else _rng_choice(rng, _PAPER_OFFWHITES_BGR)) if not in_bubble else None,
                "clean_margin": _tight_margins(rng, min_px=2, max_px=12),
                "color_tint": tint,
                "trunc_prob": 0.0,
                "no_invert": True,
            }
    if force_lowres:
        params["font_size"] = max(22, min(44, int(params.get("font_size", 36) * 0.72)))
    params["min_output_side"] = 20
    params["min_effective_font"] = 10.0
    params["allow_thin_strip"] = True
    params["real_kana"] = False
    return lines, params


def build_en_realistic_sample(
    rng,
    en_lines: list[str],
    font_path: str,
    is_drawable_fn,
    *,
    force_lowres: bool = False,
) -> tuple[list[str], dict]:
    """Realistic English comic/webtoon bubbles, tight captions, ALL-CAPS/mixed-case, and SFX."""
    from manga_ocr_dev.synthetic_data_generator.utils import get_font_cmap_chars

    if _rng_bool(rng, 0.22):
        # English SFX
        try:
            cmap = get_font_cmap_chars(font_path)
            vocab = {chr(cp) for cp in cmap if cp < 0x10000}
        except Exception:  # noqa: BLE001
            vocab = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ!? ")
        sfx_txt = None
        for _ in range(10):
            cand = _EN_SFX_COMP.sample(vocab, max_len=14)
            if cand and all(c.isspace() or is_drawable_fn(font_path, c) for c in cand):
                sfx_txt = cand
                break
        if not sfx_txt:
            cands = [b for b in SFX_BASES["en"] if all(is_drawable_fn(font_path, c) for c in b)]
            sfx_txt = _rng_choice(rng, cands) if cands else "BOOM"
        sfx_txt = _maybe_append_symbol(rng, sfx_txt, _EN_TAIL_SYMBOLS, font_path, is_drawable_fn, prob=0.35)
        lines = sfx_txt.split(" ") if (" " in sfx_txt and _rng_bool(rng, 0.45)) else [sfx_txt]
        _assert_all_drawable(lines, font_path, is_drawable_fn)
        is_color = _rng_bool(rng, 0.55)
        params = {
            "sfx": True,
            "lang": "en",
            "font_path": font_path,
            "font_size": _rng_int(rng, 38, 80) if force_lowres else _rng_int(rng, 48, 108),
            "vertical": False,
            "text_color": _rng_choice(rng, _COLOR_SFX_FILLS) if is_color else "black",
            "stroke_color": "white",
            "stroke_size": _rng_int(rng, 2, 6),
            "color_mode": "solid",
            "sfx_curve": _rng_choice(rng, ("straight", "arc", "diagonal", "wave")),
            "sfx_block_rotate": _rng_float(rng, -24.0, 24.0) if _rng_bool(rng, 0.40) else 0.0,
            "sfx_double_outline": _rng_bool(rng, 0.28),
            "draw_bubble": False,
            "tight": True,
            "hard_manga_bg": _rng_bool(rng, 0.48),
            "trunc_prob": 0.0,
            "no_invert": True,
            "min_output_side": 20,
            "min_effective_font": 10.0,
            "allow_thin_strip": True,
        }
        return lines, params

    if not en_lines:
        raise ValueError("empty English corpus")
    raw = str(_rng_choice(rng, en_lines)).strip()
    if _rng_bool(rng, 0.38):
        raw = raw.upper()
    raw = _maybe_append_symbol(rng, raw, _EN_TAIL_SYMBOLS, font_path, is_drawable_fn, prob=0.22)
    lines = _wrap_text(raw, max_chars=_rng_int(rng, 12, 26), max_lines=_rng_int(rng, 1, 4), space_words=True)
    _assert_all_drawable(lines, font_path, is_drawable_fn)

    dark_box = _rng_bool(rng, 0.14)
    in_bubble = (not dark_box) and _rng_bool(rng, 0.40)
    bg_col = (_rng_int(rng, 0, 24),) * 3 if dark_box else _rng_choice(rng, _PAPER_OFFWHITES_BGR)
    params = {
        "lang": "en",
        "font_path": font_path,
        "font_size": _rng_int(rng, 22, 38) if force_lowres else _rng_int(rng, 26, 48),
        "vertical": False,
        "line_height": _rng_float(rng, 0.18, 0.42),
        "text_align": _rng_choice(rng, ("center", "left"), p=[0.65, 0.35]),
        "text_color": "white" if dark_box else "black",
        "color_mode": "solid",
        "stroke_size": 0,
        "draw_bubble": in_bubble,
        "bubble_style": _rng_choice(rng, ("round", "thought", "shout", "whisper")) if in_bubble else None,
        "clean_bg": not in_bubble,
        "clean_bg_color": bg_col if not in_bubble else None,
        "clean_margin": _tight_margins(rng, min_px=3, max_px=12),
        "irregular": (not in_bubble) and (not force_lowres) and _rng_bool(rng, 0.12),
        "glow_blur": _rng_float(rng, 2.5, 6.0) if _rng_bool(rng, 0.08) else 0.0,
        "perspective": _rng_float(rng, 0.03, 0.09) if _rng_bool(rng, 0.12) else False,
        "warp_curve": False,
        "hollow": False,
        "faint": False,
        "distress": False,
        "extrude": False,
        "trunc_prob": 0.0,
        "no_invert": True,
        "min_output_side": 20,
        "min_effective_font": 10.0,
        "allow_thin_strip": True,
    }
    return lines, params


# -----------------------------------------------------------------------------
# Multilingual font & corpus loaders
# -----------------------------------------------------------------------------
def categorize_lang_fonts(fonts_root: Path, language: str) -> tuple[list[str], list[str], list[str]]:
    """Return ``(all_fonts, clean_fonts, expressive_fonts)`` verified for ``language``."""
    from manga_ocr_dev.synthetic_data_generator.utils import is_drawable

    if language == "ja":
        return categorize_ja_fonts(fonts_root)
    if language == "ko":
        return categorize_ko_fonts(fonts_root)

    exts = {".ttf", ".otf", ".ttc"}
    raw_fonts = sorted(str(p) for p in fonts_root.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    if not raw_fonts:
        raise RuntimeError(f"No font files found under {fonts_root}")

    if language == "zh":
        probe = "的一是不了我有个人好这中大来上說這們"
        simp_probe = "的一是不了我有个人好这中大来上"
        kept = []
        for f in raw_fonts:
            try:
                if all(is_drawable(f, c) for c in simp_probe) or sum(is_drawable(f, c) for c in probe) >= 10:
                    kept.append(f)
            except Exception:  # noqa: BLE001, S112
                continue
    else:  # en
        probe = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!?."
        kept = []
        for f in raw_fonts:
            fl = f.lower()
            if "chinese_additions" in fl or "korean" in fl:
                continue
            try:
                if all(is_drawable(f, c) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ!?") and sum(is_drawable(f, c) for c in probe) >= 48:
                    kept.append(f)
            except Exception:  # noqa: BLE001, S112
                continue

    if not kept:
        kept = raw_fonts
    expr_kw = ("brush", "hand", "comic", "pop", "bold", "heavy", "black", "display", "marker", "pen", "script", "kai", "xing")
    clean_kw = ("sans", "serif", "noto", "gothic", "song", "hei", "ming", "regular", "medium", "book", "source", "rounded")
    expr = [f for f in kept if any(k in Path(f).name.lower() for k in expr_kw)]
    clean = [f for f in kept if any(k in Path(f).name.lower() for k in clean_kw)]
    return kept, (clean if len(clean) >= 2 else kept), (expr if len(expr) >= 2 else kept)


def _load_simple_lang_corpus(
    cache_dir: Path,
    language: str,
    *,
    limit_lines: int = 80_000,
    seed: int = 42,
    commit_fn=None,
) -> list[str]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    if language == "ko":
        return load_ko_corpora(cache_dir, limit_lines=limit_lines, seed=seed, commit_fn=commit_fn)

    cache_dir.mkdir(parents=True, exist_ok=True)
    candidates = {
        "zh": ("zh_opensub_wiki_v3.parquet", "zh_realistic_lines_v1.parquet"),
        "en": ("en_opensub_wiki_v2.parquet", "en_realistic_lines_v1.parquet"),
    }[language]
    rx = _RE_HAS_HAN if language == "zh" else _RE_HAS_LATIN
    min_l, max_l = (4, 36) if language == "zh" else (6, 80)

    for fname in candidates:
        cand = cache_dir / fname
        if cand.is_file():
            try:
                tbl = pq.read_table(cand)
                col = "line" if "line" in tbl.column_names else tbl.column_names[0]
                rows = [str(x).strip() for x in tbl[col].to_pylist() if x]
                rows = [r for r in rows if min_l <= len(r) <= max_l and rx.search(r)]
                if len(rows) >= 500:
                    print(f"Reusing cached {language.upper()} corpus {cand.name}: {len(rows):,} lines")
                    return rows
            except Exception as exc:  # noqa: BLE001
                print(f"{language.upper()} cache read notice ({cand.name}): {exc}")

    rows: list[str] = []
    try:
        from tools.fetch_multilingual_lines import stream_chinese_lines, stream_english_lines

        streamer = stream_chinese_lines if language == "zh" else stream_english_lines
        print(f"Streaming up to {limit_lines:,} {language.upper()} lines...")
        for line in streamer(limit=limit_lines, seed=seed):
            cl = str(line).strip()
            if min_l <= len(cl) <= max_l and rx.search(cl):
                rows.append(cl)
    except Exception as exc:  # noqa: BLE001
        print(f"{language.upper()} streaming notice: {exc}")

    if rows:
        out_f = cache_dir / candidates[1]
        tmp_f = out_f.with_suffix(".parquet.tmp")
        pq.write_table(pa.table({"line": rows}), tmp_f)
        os.replace(tmp_f, out_f)
        if commit_fn is not None:
            commit_fn()
        print(f"Cached {len(rows):,} {language.upper()} lines -> {out_f}")
    elif language == "en":
        rows = [" ".join(EN_WORDS[i : i + 5]) for i in range(0, len(EN_WORDS) - 4, 3)]
    return rows


# -----------------------------------------------------------------------------
# Sharded HF Parquet pipeline
# -----------------------------------------------------------------------------
_REAL_WORKER_STATE: dict = {}


def _real_worker_init(cfg: dict) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    try:
        cv2.setNumThreads(1)
    except Exception:  # noqa: BLE001, S110
        pass
    if str(cfg["repo_dir"]) not in sys.path:
        sys.path.insert(0, str(cfg["repo_dir"]))
    from manga_ocr_dev.synthetic_data_generator.renderer import Renderer
    from manga_ocr_dev.synthetic_data_generator.utils import get_background_df

    bg_df = get_background_df(Path(cfg["bg_dir"]))
    _REAL_WORKER_STATE["cfg"] = cfg
    _REAL_WORKER_STATE["renderer"] = Renderer(
        background_df=bg_df,
        kana_bank=cfg.get("kana_bank"),
        real_kana=bool(cfg.get("real_kana", False)),
    )
    _REAL_WORKER_STATE["rng"] = np.random.default_rng(int(cfg["seed"]) + (os.getpid() % 100_000) * 1009)


def _real_generate_one(task: tuple[int, str]) -> dict | None:
    from manga_ocr_dev.synthetic_data_generator.utils import is_drawable

    idx, kind = task
    cfg = _REAL_WORKER_STATE["cfg"]
    renderer = _REAL_WORKER_STATE["renderer"]
    rng = _REAL_WORKER_STATE["rng"]
    fonts = cfg["fonts"]
    force_lowres = kind == "realistic_lowres"
    if force_lowres:
        kind = _rng_choice(rng, REALISTIC_MODES)

    for _ in range(28):
        try:
            if kind == "ja_printed_tight":
                pool = fonts["ja"]["clean"] if _rng_bool(rng, 0.80) else fonts["ja"]["all"]
                font_path = _rng_choice(rng, pool)
                lines, params = build_ja_printed_tight_sample(
                    rng, cfg["ja_blocks"], font_path, is_drawable, force_lowres=force_lowres
                )
                lang, join_str, source = "ja", "", "realistic_ja_printed"
            elif kind == "ja_handwritten_tight":
                pool = fonts["ja"]["expr"] if _rng_bool(rng, 0.72) else fonts["ja"]["all"]
                font_path = _rng_choice(rng, pool)
                lines, params = build_ja_handwritten_tight_sample(
                    rng, cfg["ja_blocks"], font_path, is_drawable, force_lowres=force_lowres
                )
                lang, join_str, source = "ja", "", "realistic_ja_handwritten"
            elif kind == "ja_sfx_realistic":
                pool = fonts["ja"]["expr"] if _rng_bool(rng, 0.78) else fonts["ja"]["all"]
                font_path = _rng_choice(rng, pool)
                lines, params = build_ja_sfx_realistic_sample(
                    rng, font_path, is_drawable, force_lowres=force_lowres
                )
                lang, join_str, source = "ja", "", "realistic_ja_sfx"
            elif kind == "ja_stylized_title":
                pool = fonts["ja"]["expr"] if _rng_bool(rng, 0.50) else fonts["ja"]["all"]
                font_path = _rng_choice(rng, pool)
                lines, params = build_ja_stylized_title_sample(rng, cfg["ja_blocks"], font_path, is_drawable)
                lang, join_str, source = "ja", "", "realistic_ja_stylized"
            elif kind == "ja_furigana":
                pool = fonts["ja"]["clean"] if _rng_bool(rng, 0.85) else fonts["ja"]["all"]
                font_path = _rng_choice(rng, pool)
                lines, params = build_ja_furigana_realistic_sample(
                    rng, cfg["ja_blocks"], font_path, is_drawable, force_lowres=force_lowres
                )
                lang, join_str, source = "ja", "", "realistic_ja_furigana"
            elif kind == "zh_realistic":
                pool = fonts["zh"]["clean"] if _rng_bool(rng, 0.65) else fonts["zh"]["all"]
                font_path = _rng_choice(rng, pool)
                lines, params = build_zh_realistic_sample(
                    rng, cfg["zh_lines"], font_path, is_drawable, force_lowres=force_lowres
                )
                lang, join_str, source = "zh", "", "realistic_zh"
            elif kind == "ko_realistic":
                pool = fonts["ko"]["expr"] if _rng_bool(rng, 0.50) else fonts["ko"]["all"]
                font_path = _rng_choice(rng, pool)
                lines, params = build_ko_realistic_sample(
                    rng, cfg["ko_lines"], font_path, is_drawable, force_lowres=force_lowres
                )
                lang, join_str, source = "ko", " ", "realistic_ko"
            else:  # en_realistic
                pool = fonts["en"]["expr"] if _rng_bool(rng, 0.45) else fonts["en"]["all"]
                font_path = _rng_choice(rng, pool)
                lines, params = build_en_realistic_sample(
                    rng, cfg["en_lines"], font_path, is_drawable, force_lowres=force_lowres
                )
                lang, join_str, source = "en", " ", "realistic_en"

            use_rk = False
            if cfg.get("real_kana", False) and lang == "ja":
                rk_base = float(cfg.get("real_kana_prob", 0.45))
                if kind == "ja_handwritten_tight":
                    use_rk = _rng_bool(rng, min(1.0, rk_base * 1.65))
                elif kind == "ja_sfx_realistic":
                    use_rk = _rng_bool(rng, min(1.0, rk_base * 1.2))
                    if use_rk:
                        params["real_kana_sfx"] = True
                elif kind == "ja_stylized_title":
                    use_rk = _rng_bool(rng, rk_base * 0.45)
                elif kind == "ja_printed_tight":
                    use_rk = _rng_bool(rng, rk_base * 0.25)
                # Keep tiny ruby bases/readings font-rendered in ja_furigana for legibility.
                params["real_kana"] = use_rk
                if use_rk:
                    params["real_kana_seed"] = _rng_int(rng, 0, 2**31 - 1)
            else:
                params["real_kana"] = False

            img, out_params = renderer.render(lines, override_css_params=params)
            rk_attached = int((out_params.get("real_kana_stats") or {}).get("attached", 0))
            if rk_attached > 0:
                source = f"{source}_realkana"
            img = apply_realistic_postprocess_bgr(
                img,
                rng,
                force_lowres=force_lowres,
                lowres_prob=float(cfg.get("lowres_prob", 0.38)),
                allow_border_sliver=True,
                allow_chroma_fringe=True,
            )
            if min(img.shape[:2]) < 20:
                continue
            ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg["jpeg_quality"])])
            if not ok:
                continue
            image_id = f"{cfg['split']}_{cfg['run_id']}_{idx:07d}"
            transcription = join_str.join(lines).strip()
            if not transcription:
                continue
            if kind == "ja_furigana" and not has_ruby_tags(transcription):
                continue
            if force_lowres or min(img.shape[:2]) < 64:
                source = f"{source}_lowres"
            return {
                "image": {"bytes": enc.tobytes(), "path": f"{image_id}.jpg"},
                "image_id": image_id,
                "transcription": transcription,
                "language": lang,
                "vertical": bool(out_params.get("vertical", False)),
                "source": source,
            }
        except Exception:  # noqa: BLE001, S112
            continue
    return None


def run_realistic_pipeline(
    *,
    edgecase_mode: str = "realistic_all",
    repo_dir: Path,
    resolved_fonts_root: Path,
    resolved_bg_dir: Path,
    cache_lines_dir: Path,
    out_path: Path,
    hf_dataset: str,
    hf_token: str | None,
    split: str = "realistic",
    run_id: str,
    n_images: int = 100_000,
    rows_per_shard: int = 20_000,
    workers: int = 8,
    seed: int = 0,
    jpeg_quality: int = 92,
    lowres_prob: float = 0.38,
    kana_bank: str | Path | None = None,
    real_kana: bool = False,
    real_kana_prob: float = 0.45,
    lines_path: str = "",
    resume: bool = False,
    override_previous: bool = True,
    override_scope: str = "split",
    delete_patterns: list[str] | tuple[str, ...] | str | None = None,
    preview_n: int = 12,
    skip_preview: bool = False,
    preview_only: bool = False,
    push_to_hub: bool = True,
    update_card: bool = True,
    dry_run_card: bool = False,
    commit_fn=None,
    run_script_fn=None,
) -> dict:
    """Generate and optionally upload the multilingual ``realistic`` HF parquet split."""
    import multiprocessing as mp

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi
    from tqdm import tqdm

    mode = (edgecase_mode or "realistic_all").strip().lower()
    if mode not in REALISTIC_MODE_ALIASES:
        valid = ", ".join(("realistic_all", *REALISTIC_MODES, "realistic_lowres"))
        raise ValueError(f"Unknown realistic mode={edgecase_mode!r}. Use {valid}.")
    fixed_mode = REALISTIC_MODE_ALIASES[mode]

    ja_blocks, _, _, _ = load_ja_corpora(cache_lines_dir, lines_path=lines_path, commit_fn=commit_fn)
    if not ja_blocks:
        raise RuntimeError("No Japanese corpus blocks loaded for realistic split.")
    zh_lines = _load_simple_lang_corpus(cache_lines_dir, "zh", seed=seed, commit_fn=commit_fn)
    ko_lines = _load_simple_lang_corpus(cache_lines_dir, "ko", seed=seed, commit_fn=commit_fn)
    en_lines = _load_simple_lang_corpus(cache_lines_dir, "en", seed=seed, commit_fn=commit_fn)

    fonts: dict[str, dict[str, list[str]]] = {}
    for lg in ("ja", "zh", "ko", "en"):
        all_f, clean_f, expr_f = categorize_lang_fonts(resolved_fonts_root, lg)
        fonts[lg] = {"all": all_f, "clean": clean_f, "expr": expr_f}

    print(
        f"Realistic pipeline: mode={mode}, split={split}, n_images={n_images:,}, "
        f"workers={workers}, lowres_prob={lowres_prob:.2f}, real_kana={bool(real_kana)} "
        f"(bank={kana_bank or 'auto/none'}, p={real_kana_prob:.2f}), "
        f"corpora(ja_blk={len(ja_blocks):,}, zh={len(zh_lines):,}, ko={len(ko_lines):,}, en={len(en_lines):,}), "
        f"fonts(ja={len(fonts['ja']['all'])}, zh={len(fonts['zh']['all'])}, ko={len(fonts['ko']['all'])}, en={len(fonts['en']['all'])})"
    )

    worker_cfg = {
        "repo_dir": str(repo_dir),
        "bg_dir": str(resolved_bg_dir),
        "ja_blocks": ja_blocks,
        "zh_lines": zh_lines,
        "ko_lines": ko_lines,
        "en_lines": en_lines,
        "fonts": fonts,
        "seed": seed,
        "jpeg_quality": jpeg_quality,
        "lowres_prob": float(lowres_prob),
        "kana_bank": str(kana_bank) if kana_bank else None,
        "real_kana": bool(real_kana),
        "real_kana_prob": float(real_kana_prob),
        "run_id": run_id,
        "split": split,
    }

    # Build a deterministically interleaved 1000-slot schedule so any shard or prefix
    # (even small runs) contains all languages and furigana in exact target proportions.
    slot_pool: list[str] = []
    for k_name, w in DEFAULT_REALISTIC_MIX:
        slot_pool.extend([k_name] * round(w * 1000))
    while len(slot_pool) < 1000:
        slot_pool.append("ja_printed_tight")
    slot_pool = slot_pool[:1000]
    np.random.default_rng(seed).shuffle(slot_pool)

    def _kind_for(i: int) -> str:
        if fixed_mode is not None:
            return fixed_mode
        return slot_pool[i % len(slot_pool)]

    preview_bytes = None
    preview_filename = None
    if preview_only or not skip_preview:
        _real_worker_init(worker_cfg)
        prev_recs = []
        for i in range(max(2, preview_n)):
            kind = fixed_mode if fixed_mode is not None else REALISTIC_MODES[i % len(REALISTIC_MODES)]
            rec = _real_generate_one((i, kind))
            if rec is not None:
                prev_recs.append(rec)
                print(f"  [preview {i}] ({rec['language']}) {rec['source']}: {rec['transcription'][:50]!r}")
        preview_png = out_path / f"preview-{run_id}.png"
        preview_bytes = _make_preview_png(prev_recs, preview_png)
        if preview_bytes is not None:
            preview_filename = preview_png.name
    if preview_only:
        return {
            "run_id": run_id,
            "split": split,
            "language": "multi",
            "edgecase_mode": mode,
            "preview_only": True,
            "preview_filename": preview_filename,
            "preview_bytes": preview_bytes,
        }

    data_dir = out_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    n_shards = (n_images + rows_per_shard - 1) // rows_per_shard

    def _run_shard_loop(map_fn, imap_fn) -> None:
        for shard_idx in range(n_shards):
            shard_path = data_dir / f"{split}-append-{run_id}-{shard_idx:05d}.parquet"
            start_i = shard_idx * rows_per_shard
            target_n = min(rows_per_shard, n_images - start_i)
            if resume and shard_path.is_file():
                try:
                    existing = pq.ParquetFile(shard_path).metadata.num_rows
                    if existing >= target_n:
                        print(f"Resuming: skipping existing shard {shard_path.name} ({existing:,} rows)")
                        continue
                except Exception:  # noqa: BLE001, S110
                    pass

            tasks = [(start_i + k, _kind_for(start_i + k)) for k in range(target_n)]
            rows = []
            for rec in tqdm(
                imap_fn(tasks),
                total=len(tasks),
                desc=f"Realistic Shard {shard_idx + 1}/{n_shards}",
                unit="img",
            ):
                if rec is not None:
                    rows.append(rec)

            extra_i = n_images + shard_idx * 10_000
            max_retries = max(64, target_n * 4)
            attempts = 0
            while len(rows) < target_n and attempts < max_retries:
                need = target_n - len(rows)
                retry_tasks = [(extra_i + k, _kind_for(extra_i + k)) for k in range(need)]
                extra_i += need
                attempts += need
                for rec in map_fn(retry_tasks):
                    if rec is not None:
                        rows.append(rec)
                        if len(rows) >= target_n:
                            break

            if not rows:
                raise RuntimeError(
                    f"Realistic shard {shard_idx + 1}/{n_shards} generated 0 samples after {attempts} retries."
                )
            rows.sort(key=lambda r: r["image_id"])
            _write_hf_parquet_shard(rows, shard_path)
            print(f"Wrote {shard_path.name}: {len(rows):,} rows ({shard_path.stat().st_size / 1e6:.1f} MB)")
            if commit_fn is not None:
                commit_fn()

    if max(1, workers) <= 1:
        _real_worker_init(worker_cfg)
        _run_shard_loop(
            lambda ts: [_real_generate_one(t) for t in ts],
            lambda ts: (_real_generate_one(t) for t in ts),
        )
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=max(1, workers), initializer=_real_worker_init, initargs=(worker_cfg,)) as pool:
            _run_shard_loop(
                lambda ts: pool.map(_real_generate_one, ts),
                lambda ts: pool.imap_unordered(_real_generate_one, ts, chunksize=32),
            )

    shards = sorted(data_dir.glob(f"{split}-append-{run_id}-*.parquet"))
    total_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in shards)
    total_size_mb = sum(p.stat().st_size for p in shards) / 1e6
    print(f"Validated {len(shards)} realistic shard(s): {total_rows:,} rows, {total_size_mb:.1f} MB total.")

    explicit_deletes = _normalize_delete_patterns(delete_patterns)
    resolved_deletes: list[str] | None = None
    if explicit_deletes:
        resolved_deletes = explicit_deletes
    elif override_previous:
        resolved_deletes = (
            [f"{split}-append-*.parquet"]
            if override_scope == "split"
            else [f"{split}-append-{run_id}-*.parquet"]
        )

    rows_to_add = 0
    if not push_to_hub:
        print(f"push_to_hub is False. Local shards kept at {data_dir}")
    else:
        if not hf_token:
            raise RuntimeError("push_to_hub is True but HF_TOKEN is missing.")
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=hf_dataset, repo_type="dataset", private=True, exist_ok=True)
        remote_files = set(api.list_repo_files(hf_dataset, repo_type="dataset"))
        if override_previous or resolved_deletes:
            new_shards = shards
        else:
            new_shards = [p for p in shards if f"data/{p.name}" not in remote_files]
        rows_to_add = sum(pq.ParquetFile(p).metadata.num_rows for p in new_shards)
        if new_shards:
            print(
                f"Uploading {len(new_shards)} realistic shard(s) ({rows_to_add:,} rows) to {hf_dataset} "
                f"(delete_patterns={resolved_deletes})..."
            )
            upload_kwargs = {
                "repo_id": hf_dataset,
                "repo_type": "dataset",
                "folder_path": str(data_dir),
                "path_in_repo": "data",
                "allow_patterns": [p.name for p in new_shards],
                "commit_message": f"Add {rows_to_add:,} realistic multilingual synthetic crops ({split}, {mode})",
            }
            if resolved_deletes:
                upload_kwargs["delete_patterns"] = resolved_deletes
            api.upload_folder(**upload_kwargs)

    if (
        push_to_hub
        and update_card
        and run_script_fn is not None
        and (rows_to_add or (override_previous and override_scope == "split"))
    ):
        card_script = repo_dir / "tools" / "append_hayai_synth.py"
        is_full_replace = bool(override_previous and override_scope == "split" and not explicit_deletes)
        card_flag = "--set" if is_full_replace else "--add"
        card_val = total_rows if is_full_replace else rows_to_add
        card_cmd = ["update-card", "--repo-id", hf_dataset, card_flag, f"{split}={card_val}", "--token", hf_token]
        if dry_run_card:
            card_cmd.append("--dry-run")
        try:
            run_script_fn(card_script, card_cmd)
        except Exception as e:  # noqa: BLE001
            print(f"Dataset card update notice: {e}")

    return {
        "run_id": run_id,
        "split": split,
        "language": "multi",
        "edgecase_mode": mode,
        "shards_generated": len(shards),
        "total_rows": total_rows,
        "rows_uploaded": rows_to_add,
        "total_size_mb": round(total_size_mb, 2),
        "delete_patterns": resolved_deletes,
        "preview_filename": preview_filename,
        "preview_bytes": preview_bytes,
    }
