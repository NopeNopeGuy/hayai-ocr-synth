"""Korean manhwa/webtoon edge-case synthesis and sharded HF Parquet runner.

Targets the hardest real-world Korean OCR failure modes:
1. Vertical stacked Hangul SFX / expressive lettering (tall condensed brush
   style, tight/overlapping pitch, slight wobble/rotation/slant) inside spiky
   shout bubbles OR with thick white halo/outline over busy/colored art.
2. Strong monochrome/duotone color-wash tinted webtoon panels (crimson, pink,
   magenta, orange, blue, purple).
3. Horizontal & vertical jagged starburst shout bubbles with irregular scale,
   repeated/stretched syllables, and trailing punctuation/hearts (``..!!``,
   ``...``, ``!!``, ``♥``, ``♡``).
4. Steeply tilted/diagonal floating SFX (``±18–48°``) with white outlines.
5. Small handwritten colored + white-outlined floating webtoon SFX.
6. Vertical Korean dialogue & narration (rare in standard ``korean`` split).
7. Low-contrast pastel webtoon text + 4:2:0 chroma bleed.
8. Hard scan/compression/warp artifacts on Korean crops.

All ground truth strictly matches rendered glyphs (never includes decor such as
spiky borders, speedlines, bursts, panel art, or color washes). Text comes from
procedural Hangul syllable phonotactics, ``SFX_BASES["ko"]`` mutations, and
streamed/local Korean corpora.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from manga_ocr_dev.synthetic_data_generator.lang import SFX_BASES, SFX_MARK_TAILS

KO_EDGECASE_MODES: tuple[str, ...] = (
    "ko_vertical_sfx",
    "ko_color_wash",
    "ko_shout_burst",
    "ko_tilted_sfx",
    "ko_floating_sfx",
    "ko_vertical_dialogue",
    "ko_webtoon_color",
    "ko_hard_scan",
)

KO_MODE_ALIASES: dict[str, str | None] = {
    "ko_all": None,
    "korean_edgecases": None,
    "ko_edgecases": None,
    "ko_vertical_sfx": "ko_vertical_sfx",
    "ko_vertical": "ko_vertical_sfx",
    "ko_sfx": "ko_vertical_sfx",
    "ko_color_wash": "ko_color_wash",
    "ko_tinted": "ko_color_wash",
    "ko_shout_burst": "ko_shout_burst",
    "ko_shout": "ko_shout_burst",
    "ko_tilted_sfx": "ko_tilted_sfx",
    "ko_tilted": "ko_tilted_sfx",
    "ko_floating_sfx": "ko_floating_sfx",
    "ko_floating": "ko_floating_sfx",
    "ko_vertical_dialogue": "ko_vertical_dialogue",
    "ko_webtoon_color": "ko_webtoon_color",
    "ko_webtoon": "ko_webtoon_color",
    "ko_hard_scan": "ko_hard_scan",
}

# Hangul composition tables (Unicode Hangul Syllables block U+AC00..U+D7A3)
_CHOSEONG = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_JUNGSEONG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
_JONGSEONG = ["", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]

# Expressive Korean SFX phonotactics (heavy on plosive, bilabial, tense, aspirated, rounded vowels)
_SFX_ONSETS = list("ㅎㅇㅂㅃㅍㅈㅉㅊㅋㄷㄸㄱㄲㅅㅆㄴㄹㅁㅌ")
_SFX_ONSET_W = np.array(
    [1.6, 1.5, 1.4, 0.8, 1.0, 1.1, 1.5, 1.4, 1.0, 0.9, 0.7, 1.0, 0.8, 0.9, 0.8, 0.9, 0.8, 0.9, 0.6],
    dtype=np.float64,
)
_SFX_ONSET_W /= _SFX_ONSET_W.sum()

_SFX_VOWELS = list("ㅗㅜㅠㅡㅏㅓㅛㅣㅔㅐㅘㅝ")
_SFX_VOWEL_W = np.array(
    [2.0, 2.0, 1.5, 1.2, 1.1, 1.0, 0.7, 0.8, 0.5, 0.5, 0.5, 0.5],
    dtype=np.float64,
)
_SFX_VOWEL_W /= _SFX_VOWEL_W.sum()

_SFX_CODAS = ["ㅂ", "ㄱ", "ㅅ", "ㄴ", "ㅇ", "ㄹ", "ㅁ", "ㅍ", "ㅆ"]
_SFX_CODA_W = np.array([2.4, 1.3, 1.1, 0.9, 1.1, 0.9, 0.9, 0.5, 0.5], dtype=np.float64)
_SFX_CODA_W /= _SFX_CODA_W.sum()

# Expressive vertical/shout SFX tails (only drawn if the chosen font supports every char)
_KO_SFX_TAILS = (
    "!", "!!", "!!!", "...", "..!!", "…", "…!!", "!?", "?!", "~", "~~",
    "♥", "♡", "!♥", "!!♥", "!♡", "♥!", "…♥", "…!",
)

# Color-wash tint palette in BGR (vivid red/pink/magenta dominate dramatic webtoon panels)
_COLOR_WASH_TINTS_BGR: dict[str, tuple[int, int, int]] = {
    "crimson": (48, 36, 228),
    "red": (62, 52, 245),
    "rose": (132, 118, 250),
    "pink": (175, 145, 252),
    "magenta": (185, 78, 235),
    "coral": (95, 115, 248),
    "orange": (55, 142, 245),
    "violet": (215, 108, 178),
    "blue": (235, 148, 86),
    "teal": (195, 188, 68),
}
_COLOR_WASH_NAMES = tuple(_COLOR_WASH_TINTS_BGR.keys())
_COLOR_WASH_P = np.array([0.22, 0.18, 0.15, 0.12, 0.08, 0.07, 0.05, 0.05, 0.04, 0.04], dtype=np.float64)
_COLOR_WASH_P /= _COLOR_WASH_P.sum()

_FLOATING_INK_COLORS = (
    "#b81428",
    "#c91e3a",
    "#8e1230",
    "#d42856",
    "#a61868",
    "#181214",
    "#2e1116",
    "#1e1828",
    "#c43b1d",
)

_PASTEL_WEBTOON_BG_BGR = (
    (242, 246, 255),
    (255, 244, 236),
    (240, 252, 244),
    (252, 240, 250),
    (238, 248, 252),
    (248, 244, 255),
)

_RE_HAS_HANGUL = re.compile(r"[\uac00-\ud7a3]")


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


def compose_hangul(onset: str, vowel: str, coda: str = "") -> str:
    """Compose a precomposed Hangul syllable (U+AC00..U+D7A3)."""
    ci = _CHOSEONG.index(onset)
    vi = _JUNGSEONG.index(vowel)
    ji = _JONGSEONG.index(coda) if coda else 0
    return chr(0xAC00 + (ci * 21 + vi) * 28 + ji)


def _decompose_hangul(ch: str) -> tuple[str, str, str] | None:
    cp = ord(ch)
    if not (0xAC00 <= cp <= 0xD7A3):
        return None
    idx = cp - 0xAC00
    ci = idx // (21 * 28)
    vi = (idx % (21 * 28)) // 28
    ji = idx % 28
    return _CHOSEONG[ci], _JUNGSEONG[vi], _JONGSEONG[ji]


def _resolve_tint_bgr(tint) -> tuple[int, int, int]:
    if isinstance(tint, (tuple, list)) and len(tint) >= 3:
        return tuple(int(np.clip(c, 0, 255)) for c in tint[:3])
    key = str(tint).strip().lower()
    if key in _COLOR_WASH_TINTS_BGR:
        return _COLOR_WASH_TINTS_BGR[key]
    if key.startswith("#") and len(key) == 7:
        r = int(key[1:3], 16)
        g = int(key[3:5], 16)
        b = int(key[5:7], 16)
        return (b, g, r)
    return _COLOR_WASH_TINTS_BGR["crimson"]


def apply_color_tint_bgr(
    img: np.ndarray,
    tint="crimson",
    *,
    strength: float | None = None,
    rng=None,
) -> np.ndarray:
    """Apply a webtoon-style monochrome/duotone color wash preserving dark ink contrast."""
    if img.ndim == 2:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        bgr = img
    rng = rng if rng is not None else np.random
    s = float(np.clip(strength if strength is not None else _rng_float(rng, 0.45, 0.85), 0.0, 1.0))
    if s < 1e-3:
        return bgr
    tint_bgr = np.array(_resolve_tint_bgr(tint), dtype=np.float32)
    f = bgr.astype(np.float32)
    gray = (0.114 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.299 * f[:, :, 2]) / 255.0
    # Duotone mapping: shadows stay dark/deeply tinted, highlights glow with tint color
    dark = tint_bgr * 0.14
    light = tint_bgr * 0.82 + 255.0 * 0.18
    washed = dark[None, None, :] + gray[:, :, None] * (light - dark)[None, None, :]
    out = f * (1.0 - s) + washed * s
    return np.clip(out, 0, 255).astype(np.uint8)


def _sample_ko_sfx_text(rng, font_path: str, is_drawable_fn, *, style: str = "vertical") -> str:
    """Procedurally generate expressive Korean webtoon SFX text verified drawable in ``font_path``."""
    def _ok(s: str) -> bool:
        return bool(s) and all(is_drawable_fn(font_path, c) for c in s)

    candidates: list[str] = []
    for _ in range(18):
        pat = _rng_float(rng, 0.0, 1.0)
        if style == "floating":
            # Compact 2-3 syllable floating SFX (tremble/twitch/lick/pant style)
            base_pool = [b for b in SFX_BASES["ko"] if 2 <= len(b) <= 3 and _ok(b)]
            if base_pool and pat < 0.55:
                s = _rng_choice(rng, base_pool)
            else:
                o1 = _rng_choice(rng, _SFX_ONSETS, p=_SFX_ONSET_W)
                v1 = _rng_choice(rng, _SFX_VOWELS, p=_SFX_VOWEL_W)
                c1 = _rng_choice(rng, _SFX_CODAS, p=_SFX_CODA_W) if _rng_bool(rng, 0.65) else ""
                o2 = _rng_choice(rng, _SFX_ONSETS, p=_SFX_ONSET_W)
                v2 = _rng_choice(rng, _SFX_VOWELS, p=_SFX_VOWEL_W)
                c2 = _rng_choice(rng, _SFX_CODAS, p=_SFX_CODA_W) if _rng_bool(rng, 0.72) else ""
                s = compose_hangul(o1, v1, c1) + compose_hangul(o2, v2, c2)
                if _rng_bool(rng, 0.18):
                    s += compose_hangul(o2, v2, _rng_choice(rng, _SFX_CODAS, p=_SFX_CODA_W))
            tail_p = 0.28
        elif style == "shout":
            # Expressive repeated vowel + closing batchim syllable (3-6 chars)
            if pat < 0.45:
                o1 = _rng_choice(rng, _SFX_ONSETS, p=_SFX_ONSET_W)
                v1 = _rng_choice(rng, _SFX_VOWELS, p=_SFX_VOWEL_W)
                o2 = _rng_choice(rng, _SFX_ONSETS, p=_SFX_ONSET_W)
                v2 = _rng_choice(rng, _SFX_VOWELS, p=_SFX_VOWEL_W)
                rep = _rng_int(rng, 1, 4)
                c_end = _rng_choice(rng, _SFX_CODAS, p=_SFX_CODA_W)
                s = compose_hangul(o1, v1) + compose_hangul(o2, v2) * rep + compose_hangul(o2, v2, c_end)
            elif pat < 0.75:
                # Stretch first syllable + close with batchim
                o1 = _rng_choice(rng, _SFX_ONSETS, p=_SFX_ONSET_W)
                v1 = _rng_choice(rng, _SFX_VOWELS, p=_SFX_VOWEL_W)
                c_end = _rng_choice(rng, _SFX_CODAS, p=_SFX_CODA_W)
                rep = _rng_int(rng, 2, 4)
                s = compose_hangul(o1, v1) * rep + compose_hangul(o1, v1, c_end)
            else:
                base_pool = [b for b in SFX_BASES["ko"] if 2 <= len(b) <= 5 and _ok(b)]
                s = _rng_choice(rng, base_pool) if base_pool else compose_hangul("ㅎ", "ㅗ") * 3 + compose_hangul("ㅎ", "ㅜ", "ㅅ")
            tail_p = 0.85
        else:
            # Vertical / tilted bold SFX: 2-5 syllables ending strongly with a batchim
            if pat < 0.42:
                o1 = _rng_choice(rng, _SFX_ONSETS, p=_SFX_ONSET_W)
                v1 = _rng_choice(rng, _SFX_VOWELS, p=_SFX_VOWEL_W)
                o2 = _rng_choice(rng, _SFX_ONSETS, p=_SFX_ONSET_W)
                v2 = _rng_choice(rng, _SFX_VOWELS, p=_SFX_VOWEL_W)
                c_end = _rng_choice(rng, _SFX_CODAS, p=_SFX_CODA_W)
                mid_rep = _rng_int(rng, 0, 3)
                s = compose_hangul(o1, v1) + compose_hangul(o2, v2) * (1 + mid_rep) + compose_hangul(o2, v2, c_end)
            elif pat < 0.68:
                # Tight 2-3 syllable impact/gulp/kiss sound
                o1 = _rng_choice(rng, _SFX_ONSETS, p=_SFX_ONSET_W)
                v1 = _rng_choice(rng, _SFX_VOWELS, p=_SFX_VOWEL_W)
                c1 = _rng_choice(rng, _SFX_CODAS, p=_SFX_CODA_W) if _rng_bool(rng, 0.25) else ""
                o2 = _rng_choice(rng, _SFX_ONSETS, p=_SFX_ONSET_W)
                v2 = _rng_choice(rng, _SFX_VOWELS, p=_SFX_VOWEL_W)
                c2 = _rng_choice(rng, _SFX_CODAS, p=_SFX_CODA_W)
                s = compose_hangul(o1, v1, c1) + compose_hangul(o2, v2, c2)
                if _rng_bool(rng, 0.35):
                    s = compose_hangul(o1, v1) + s
            else:
                # Mutated lexicon entry
                base_pool = [b for b in SFX_BASES["ko"] if 1 <= len(b) <= 5 and _ok(b)]
                if base_pool:
                    s = _rng_choice(rng, base_pool)
                    # Optionally elongate or add closing batchim to last syllable
                    parts = _decompose_hangul(s[-1])
                    if parts and not parts[2] and _rng_bool(rng, 0.55):
                        s = s + compose_hangul(parts[0], parts[1], _rng_choice(rng, _SFX_CODAS, p=_SFX_CODA_W))
                    elif _rng_bool(rng, 0.40) and len(s) <= 4:
                        s = s[0] + s
                else:
                    s = compose_hangul("ㅎ", "ㅜ") + compose_hangul("ㅂ", "ㅗ") + compose_hangul("ㅂ", "ㅗ", "ㅂ")
            tail_p = 0.72

        if not _ok(s):
            continue

        # Append expressive punctuation / hearts only if every glyph is drawable
        if _rng_bool(rng, tail_p):
            pool = _KO_SFX_TAILS if style != "floating" else ("!", "!!", "♥", "♡", "…", "~")
            valid_tails = [t for t in pool if _ok(t)]
            if valid_tails:
                s = s + _rng_choice(rng, valid_tails)
        elif style == "shout":
            valid_marks = [t for t in SFX_MARK_TAILS["ko"] if _ok(t)]
            if valid_marks:
                s = s + _rng_choice(rng, valid_marks)

        if _ok(s) and 2 <= len(s) <= 10:
            return s
        candidates.append(s)

    for c in SFX_BASES["ko"]:
        if _ok(c):
            return c
    raise ValueError(f"font {font_path} cannot draw sampled Korean SFX")


def _clean_ko_line(raw: str) -> str:
    s = re.sub(r"\s+", " ", str(raw or "")).strip()
    return s


def _slice_ko_lines(rng, lines_pool: list[str], *, max_chars: int = 16, max_lines: int = 3) -> list[str]:
    if not lines_pool:
        raise ValueError("empty Korean corpus pool")
    raw = _clean_ko_line(lines_pool[_rng_int(rng, 0, len(lines_pool))])
    if not raw or not _RE_HAS_HANGUL.search(raw):
        raise ValueError("invalid Korean line")
    words = raw.split(" ")
    out: list[str] = []
    cur = ""
    for w in words:
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= max_chars:
            cur = f"{cur} {w}"
        else:
            out.append(cur)
            cur = w
            if len(out) >= max_lines:
                break
    if cur and len(out) < max_lines:
        out.append(cur)
    # Trim any ultra-long single token while keeping clean slices
    out = [ln[:max_chars].strip() for ln in out if ln.strip()]
    if not out:
        raise ValueError("empty wrapped Korean lines")
    return out


def _assert_ko_drawable(lines: list[str], font_path: str, is_drawable_fn) -> None:
    if not lines:
        raise ValueError("empty lines")
    for ch in set("".join(lines)):
        if ch.isspace():
            continue
        if not is_drawable_fn(font_path, ch):
            raise ValueError(f"font cannot draw {ch!r}")


# -----------------------------------------------------------------------------
# Targeted Korean edge-case builders
# -----------------------------------------------------------------------------
def build_ko_vertical_sfx_sample(rng, font_path: str, is_drawable_fn) -> tuple[list[str], dict]:
    """Tall condensed vertical Hangul SFX inside a spiky burst bubble OR thick white halo on art."""
    text = _sample_ko_sfx_text(rng, font_path, is_drawable_fn, style="vertical")
    in_bubble = _rng_bool(rng, 0.45)
    condensed = _rng_bool(rng, 0.85)
    base_aspect = (_rng_float(rng, 0.58, 0.84), _rng_float(rng, 1.08, 1.38)) if condensed else None
    curve = _rng_choice(rng, ("straight", "diagonal", "arc", "wave", "zigzag"), p=[0.30, 0.25, 0.20, 0.15, 0.10])
    font_size = _rng_int(rng, 68, 124) if in_bubble else _rng_int(rng, 76, 148)
    stroke_sz = _rng_choice(rng, (0, 2, 3, 4)) if in_bubble else _rng_int(rng, 5, 11)
    invert = (not in_bubble) and _rng_bool(rng, 0.14)
    params = {
        "sfx": True,
        "lang": "ko",
        "font_path": font_path,
        "font_size": font_size,
        "vertical": True,
        "text_orientation": "upright",
        "letter_spacing": _rng_float(rng, -0.22, -0.02),
        "line_height": _rng_float(rng, 0.10, 0.28),
        "text_color": "white" if invert else "black",
        "stroke_color": "black" if invert else "white",
        "stroke_size": stroke_sz,
        "color_mode": "solid",
        "ink_texture": "solid",
        "hollow": False,
        "faint": False,
        "distress": False,
        "extrude": False,
        "sfx_curve": curve,
        "sfx_curve_amp": _rng_float(rng, 0.04, 0.20),
        "sfx_curve_sign": -1.0 if _rng_bool(rng, 0.5) else 1.0,
        "sfx_wobble": _rng_float(rng, 0.05, 0.16),
        "sfx_rotate": _rng_float(rng, 3.0, 12.0),
        "sfx_persp": _rng_float(rng, 0.04, 0.15) if _rng_bool(rng, 0.45) else 0.0,
        "sfx_aspect": _rng_float(rng, 0.04, 0.12),
        "sfx_base_aspect": base_aspect,
        "sfx_char_scale_min": 0.88,
        "sfx_char_scale_max": 1.22,
        "sfx_block_rotate": _rng_float(rng, -15.0, 15.0) if _rng_bool(rng, 0.65) else 0.0,
        "sfx_double_outline": (not in_bubble) and _rng_bool(rng, 0.28),
        "sfx_speedlines": (not in_bubble) and _rng_bool(rng, 0.12),
        "sfx_burst": (not in_bubble) and _rng_bool(rng, 0.10),
        "slant": _rng_float(rng, -15.0, 15.0) if _rng_bool(rng, 0.35) else 0.0,
        "draw_bubble": in_bubble,
        "bubble_style": "shout" if in_bubble else None,
        "tight": not in_bubble,
        "clean_bg": False,
        "hard_manga_bg": (not in_bubble) and _rng_bool(rng, 0.72),
        "hard_warp": _rng_bool(rng, 0.30),
        "fg_occlude_prob": 0.12 if not in_bubble else 0.04,
        "trunc_prob": 0.0,
        "no_invert": True,
        "max_size": 720,
    }
    return [text], params


def build_ko_color_wash_sample(
    rng,
    font_path: str,
    is_drawable_fn,
    lines_pool: list[str] | None = None,
) -> tuple[list[str], dict]:
    """Korean vertical/tilted/dialogue text on a strong red/pink/colored monochrome webtoon wash."""
    tint_name = _rng_choice(rng, _COLOR_WASH_NAMES, p=_COLOR_WASH_P)
    strength = _rng_float(rng, 0.48, 0.86)
    use_dialogue = bool(lines_pool) and _rng_bool(rng, 0.22)
    if use_dialogue:
        lines = _slice_ko_lines(rng, lines_pool or [], max_chars=_rng_int(rng, 6, 12), max_lines=_rng_int(rng, 1, 2))
        _assert_ko_drawable(lines, font_path, is_drawable_fn)
        in_bubble = _rng_bool(rng, 0.78)
        params = {
            "sfx": False,
            "lang": "ko",
            "font_path": font_path,
            "font_size": _rng_int(rng, 38, 60),
            "vertical": _rng_bool(rng, 0.25),
            "text_color": "black",
            "stroke_color": "white",
            "stroke_size": 0 if in_bubble else _rng_int(rng, 3, 6),
            "color_mode": "solid",
            "ink_texture": "solid",
            "hollow": False,
            "faint": False,
            "distress": False,
            "extrude": False,
            "draw_bubble": in_bubble,
            "bubble_style": _rng_choice(rng, ("round", "shout", "thought")),
            "clean_bg": False,
            "hard_manga_bg": not in_bubble,
            "color_tint": tint_name,
            "color_tint_strength": strength,
            "keep_color": True,
            "chroma_bleed": _rng_bool(rng, 0.55),
            "hard_warp": _rng_bool(rng, 0.25),
            "trunc_prob": 0.0,
            "no_invert": True,
        }
        return lines, params

    lines, params = build_ko_vertical_sfx_sample(rng, font_path, is_drawable_fn)
    params.update({
        "color_tint": tint_name,
        "color_tint_strength": strength,
        "keep_color": True,
        "chroma_bleed": _rng_bool(rng, 0.55),
        "draw_bubble": _rng_bool(rng, 0.20),
    })
    if params["draw_bubble"]:
        params["bubble_style"] = "shout"
        params["tight"] = False
    else:
        params["tight"] = True
        params["stroke_size"] = max(5, int(params.get("stroke_size") or 6))
        params["stroke_color"] = "white"
        params["text_color"] = "black"
        params["hard_manga_bg"] = True
    return lines, params


def build_ko_shout_burst_sample(
    rng,
    font_path: str,
    is_drawable_fn,
    lines_pool: list[str] | None = None,
) -> tuple[list[str], dict]:
    """Jagged starburst shout bubble with bold irregular Korean exclamation/onomatopoeia."""
    if lines_pool and _rng_bool(rng, 0.25):
        lines = _slice_ko_lines(rng, lines_pool, max_chars=_rng_int(rng, 6, 12), max_lines=_rng_int(rng, 1, 2))
        _assert_ko_drawable(lines, font_path, is_drawable_fn)
    else:
        lines = [_sample_ko_sfx_text(rng, font_path, is_drawable_fn, style="shout")]
    vertical = _rng_bool(rng, 0.45)
    params = {
        "sfx": False,
        "lang": "ko",
        "font_path": font_path,
        "font_size": _rng_int(rng, 44, 72),
        "vertical": vertical,
        "text_orientation": "upright",
        "letter_spacing": _rng_float(rng, -0.10, 0.04),
        "line_height": _rng_float(rng, 0.14, 0.34),
        "text_color": "black",
        "stroke_color": "white",
        "stroke_size": _rng_choice(rng, (0, 0, 2, 3)),
        "color_mode": "solid",
        "ink_texture": "solid",
        "hollow": False,
        "faint": False,
        "distress": False,
        "extrude": False,
        "draw_bubble": True,
        "bubble_style": "shout",
        "irregular": True,
        "line_scale_min": 0.90,
        "line_scale_max": 1.16,
        "line_shift": _rng_float(rng, 0.10, 0.35),
        "char_jitter_prob": 0.85,
        "char_scale_min": 0.84,
        "char_scale_max": 1.24,
        "wobble": _rng_float(rng, 0.04, 0.11),
        "rotate": _rng_float(rng, 2.5, 9.0),
        "slant": _rng_float(rng, -12.0, 12.0) if _rng_bool(rng, 0.45) else 0.0,
        "hard_warp": _rng_bool(rng, 0.45),
        "color_tint": _rng_choice(rng, _COLOR_WASH_NAMES, p=_COLOR_WASH_P) if _rng_bool(rng, 0.25) else None,
        "color_tint_strength": _rng_float(rng, 0.35, 0.72),
        "trunc_prob": 0.0,
        "no_invert": True,
    }
    return lines, params


def build_ko_tilted_sfx_sample(rng, font_path: str, is_drawable_fn) -> tuple[list[str], dict]:
    """Steeply tilted/diagonal white-outlined Korean SFX over busy/tinted art."""
    text = _sample_ko_sfx_text(rng, font_path, is_drawable_fn, style="vertical")
    ang = _rng_float(rng, 18.0, 48.0) * (-1.0 if _rng_bool(rng, 0.5) else 1.0)
    use_tint = _rng_bool(rng, 0.52)
    params = {
        "sfx": True,
        "lang": "ko",
        "font_path": font_path,
        "font_size": _rng_int(rng, 72, 138),
        "vertical": _rng_bool(rng, 0.65),
        "text_orientation": "upright",
        "letter_spacing": _rng_float(rng, -0.20, -0.02),
        "text_color": "black",
        "stroke_color": "white",
        "stroke_size": _rng_int(rng, 6, 12),
        "color_mode": "solid",
        "ink_texture": "solid",
        "hollow": False,
        "faint": False,
        "distress": False,
        "extrude": False,
        "sfx_curve": _rng_choice(rng, ("straight", "arc", "diagonal", "wave"), p=[0.40, 0.25, 0.20, 0.15]),
        "sfx_curve_amp": _rng_float(rng, 0.05, 0.18),
        "sfx_wobble": _rng_float(rng, 0.04, 0.14),
        "sfx_rotate": _rng_float(rng, 3.0, 11.0),
        "sfx_aspect": _rng_float(rng, 0.04, 0.14),
        "sfx_base_aspect": (_rng_float(rng, 0.64, 0.88), _rng_float(rng, 1.06, 1.32)),
        "sfx_block_rotate": ang,
        "sfx_double_outline": _rng_bool(rng, 0.30),
        "sfx_speedlines": False,
        "sfx_burst": False,
        "draw_bubble": False,
        "tight": True,
        "clean_bg": False,
        "hard_manga_bg": True,
        "color_tint": _rng_choice(rng, _COLOR_WASH_NAMES, p=_COLOR_WASH_P) if use_tint else None,
        "color_tint_strength": _rng_float(rng, 0.45, 0.82),
        "keep_color": use_tint,
        "chroma_bleed": use_tint and _rng_bool(rng, 0.55),
        "hard_warp": _rng_bool(rng, 0.30),
        "fg_occlude_prob": 0.15,
        "trunc_prob": 0.0,
        "no_invert": True,
        "max_size": 720,
    }
    return [text], params


def build_ko_floating_sfx_sample(rng, font_path: str, is_drawable_fn) -> tuple[list[str], dict]:
    """Smaller handwritten colored + white-outlined floating webtoon SFX over art."""
    text = _sample_ko_sfx_text(rng, font_path, is_drawable_fn, style="floating")
    ink_col = _rng_choice(rng, _FLOATING_INK_COLORS)
    use_tint = _rng_bool(rng, 0.35)
    params = {
        "sfx": True,
        "lang": "ko",
        "font_path": font_path,
        "font_size": _rng_int(rng, 44, 78),
        "vertical": _rng_bool(rng, 0.35),
        "text_orientation": "upright",
        "letter_spacing": _rng_float(rng, -0.14, 0.02),
        "text_color": ink_col,
        "stroke_color": "white",
        "stroke_size": _rng_int(rng, 3, 6),
        "color_mode": "solid",
        "ink_texture": "solid",
        "hollow": False,
        "faint": False,
        "distress": False,
        "extrude": False,
        "sfx_curve": _rng_choice(rng, ("straight", "arc", "diagonal", "wave"), p=[0.35, 0.25, 0.25, 0.15]),
        "sfx_curve_amp": _rng_float(rng, 0.05, 0.20),
        "sfx_wobble": _rng_float(rng, 0.05, 0.15),
        "sfx_rotate": _rng_float(rng, 4.0, 14.0),
        "sfx_block_rotate": _rng_float(rng, -28.0, 28.0),
        "sfx_speedlines": False,
        "sfx_burst": False,
        "draw_bubble": False,
        "tight": True,
        "clean_bg": False,
        "hard_manga_bg": _rng_bool(rng, 0.55),
        "color_tint": _rng_choice(rng, _COLOR_WASH_NAMES, p=_COLOR_WASH_P) if use_tint else None,
        "color_tint_strength": _rng_float(rng, 0.35, 0.72),
        "keep_color": True,
        "chroma_bleed": _rng_bool(rng, 0.45),
        "trunc_prob": 0.0,
        "no_invert": True,
    }
    return [text], params


def build_ko_vertical_dialogue_sample(
    rng,
    lines_pool: list[str],
    font_path: str,
    is_drawable_fn,
) -> tuple[list[str], dict]:
    """Vertical Korean speech bubbles / narration boxes (breaks horizontal-only Korean bias)."""
    lines = _slice_ko_lines(rng, lines_pool, max_chars=_rng_int(rng, 6, 12), max_lines=_rng_int(rng, 2, 4))
    _assert_ko_drawable(lines, font_path, is_drawable_fn)
    in_bubble = _rng_bool(rng, 0.78)
    params = {
        "sfx": False,
        "lang": "ko",
        "font_path": font_path,
        "font_size": _rng_int(rng, 32, 48),
        "vertical": True,
        "text_orientation": "upright",
        "line_height": _rng_float(rng, 0.18, 0.42),
        "text_color": "black",
        "stroke_color": "white",
        "stroke_size": 0 if in_bubble else 3,
        "color_mode": "solid",
        "ink_texture": "solid",
        "hollow": False,
        "faint": False,
        "distress": False,
        "extrude": False,
        "draw_bubble": in_bubble,
        "bubble_style": _rng_choice(rng, ("round", "thought", "whisper", "shout", "tremble")),
        "bubble_alpha": _rng_float(rng, 0.72, 1.0) if (in_bubble and _rng_bool(rng, 0.22)) else 1.0,
        "clean_bg": not in_bubble and _rng_bool(rng, 0.5),
        "hard_warp": _rng_bool(rng, 0.35),
        "trunc_prob": 0.0,
        "no_invert": True,
        "min_effective_font": 13.0,
    }
    return lines, params


def build_ko_webtoon_color_sample(
    rng,
    lines_pool: list[str],
    font_path: str,
    is_drawable_fn,
) -> tuple[list[str], dict]:
    """Chromatic/pastel Korean webtoon text on tinted backgrounds with 4:2:0 chroma bleed."""
    lines = _slice_ko_lines(rng, lines_pool, max_chars=_rng_int(rng, 8, 16), max_lines=_rng_int(rng, 2, 4))
    _assert_ko_drawable(lines, font_path, is_drawable_fn)
    txt_col = _rng_choice(
        rng,
        ("#c91f4d", "#1b6ca8", "#7b2cbf", "#d9480f", "#0b7285", "#b5179e", "#1864ab", "#e03131"),
    )
    bg_bgr = _rng_choice(rng, _PASTEL_WEBTOON_BG_BGR)
    params = {
        "sfx": False,
        "lang": "ko",
        "font_path": font_path,
        "font_size": _rng_int(rng, 32, 52),
        "vertical": _rng_bool(rng, 0.35),
        "text_color": txt_col,
        "stroke_color": "white",
        "stroke_size": 0,
        "color_mode": "solid",
        "ink_texture": "solid",
        "hollow": False,
        "faint": False,
        "distress": False,
        "extrude": False,
        "draw_bubble": False,
        "clean_bg": True,
        "clean_bg_color": bg_bgr,
        "keep_color": True,
        "chroma_bleed": True,
        "hard_warp": _rng_bool(rng, 0.25),
        "no_invert": True,
        "min_effective_font": 13.0,
    }
    return lines, params


def build_ko_hard_scan_sample(
    rng,
    lines_pool: list[str],
    font_path: str,
    is_drawable_fn,
) -> tuple[list[str], dict]:
    """Korean vertical SFX or dialogue hit with harsh scan/compression/warp artifacts."""
    if lines_pool and _rng_bool(rng, 0.45):
        lines, params = build_ko_vertical_dialogue_sample(rng, lines_pool, font_path, is_drawable_fn)
    else:
        lines, params = build_ko_vertical_sfx_sample(rng, font_path, is_drawable_fn)
    params.update({
        "hard_scan": True,
        "hard_warp": True,
        "moire": _rng_float(rng, 0.08, 0.18) if _rng_bool(rng, 0.60) else False,
        "fold_crease": _rng_float(rng, 18.0, 44.0) if _rng_bool(rng, 0.50) else False,
        "scanner_dust": _rng_float(rng, 0.35, 0.95) if _rng_bool(rng, 0.60) else False,
        "photocopy": False,
        "bubble_alpha": 1.0 if params.get("draw_bubble") else params.get("bubble_alpha", 1.0),
        "gutter_shadow": _rng_bool(rng, 0.45),
    })
    return lines, params


# -----------------------------------------------------------------------------
# Font & corpus helpers
# -----------------------------------------------------------------------------
def categorize_ko_fonts(fonts_root: Path) -> tuple[list[str], list[str], list[str]]:
    """Filter & categorize Korean fonts strictly by Hangul coverage."""
    from manga_ocr_dev.synthetic_data_generator.utils import is_drawable

    exts = {".ttf", ".otf", ".ttc"}
    raw_fonts = sorted(str(p) for p in fonts_root.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    if not raw_fonts:
        raise RuntimeError(f"No font files found under {fonts_root}")

    ko_probe = "가나다라마바사아자차카타파하후보봅쮸우웁오훗으윽움찔낼름부들"
    ko_fonts: list[str] = []
    for f in raw_fonts:
        try:
            if all(is_drawable(f, ch) for ch in ko_probe):
                ko_fonts.append(f)
        except Exception:  # noqa: BLE001, S112
            continue
    if not ko_fonts:
        ko_fonts = raw_fonts

    expressive_kw = (
        "brush", "pen", "script", "hand", "dokdo", "kirang", "black", "heavy",
        "bold", "extra", "ultra", "thick", "dohyeon", "do-hyeon", "jua",
        "gungsuh", "comic", "manga", "pop", "marker", "single", "poor", "gamja",
        "melody", "stylish", "yeonsung", "gaegu", "east", "cute", "callig",
    )
    clean_kw = (
        "gothic", "sans", "serif", "noto", "source", "nanum", "batang", "dotum",
        "malgun", "ibm", "gowun", "regular", "medium", "myeongjo", "gulim",
    )
    expressive = [f for f in ko_fonts if any(k in Path(f).name.lower() for k in expressive_kw)]
    clean = [f for f in ko_fonts if any(k in Path(f).name.lower() for k in clean_kw)]
    return (
        ko_fonts,
        (clean if len(clean) >= 2 else ko_fonts),
        (expressive if len(expressive) >= 2 else ko_fonts),
    )


def load_ko_corpora(
    cache_dir: Path,
    *,
    limit_lines: int = 80_000,
    lines_path: str = "",
    seed: int = 42,
    commit_fn=None,
) -> list[str]:
    """Load Korean dialogue/wiki lines from local file, cache, or HF streaming."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if lines_path and Path(lines_path).is_file():
        p = Path(lines_path)
        if p.suffix == ".parquet":
            tbl = pq.read_table(p)
            col = "line" if "line" in tbl.column_names else tbl.column_names[0]
            rows = [_clean_ko_line(str(x)) for x in tbl[col].to_pylist() if x]
        else:
            rows = [_clean_ko_line(ln) for ln in p.read_text(encoding="utf-8").splitlines()]
        rows = [r for r in rows if 4 <= len(r) <= 48 and _RE_HAS_HANGUL.search(r)]
        if rows:
            print(f"Loaded {len(rows):,} Korean lines from local lines_path={p}")
            return rows

    cache_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("ko_opensub_wiki_v2.parquet", "ko_edgecase_lines_v1.parquet"):
        cand = cache_dir / fname
        if cand.is_file():
            try:
                tbl = pq.read_table(cand)
                col = "line" if "line" in tbl.column_names else tbl.column_names[0]
                rows = [_clean_ko_line(str(x)) for x in tbl[col].to_pylist() if x]
                rows = [r for r in rows if 4 <= len(r) <= 48 and _RE_HAS_HANGUL.search(r)]
                if len(rows) >= 500:
                    print(f"Reusing cached Korean corpus {cand.name}: {len(rows):,} lines")
                    return rows
            except Exception as exc:  # noqa: BLE001
                print(f"Korean cache read notice ({cand.name}): {exc}")

    rows: list[str] = []
    try:
        from tools.fetch_multilingual_lines import stream_korean_lines

        print(f"Streaming up to {limit_lines:,} Korean lines...")
        for line in stream_korean_lines(limit=limit_lines, seed=seed):
            cl = _clean_ko_line(line)
            if 4 <= len(cl) <= 48 and _RE_HAS_HANGUL.search(cl):
                rows.append(cl)
    except Exception as exc:  # noqa: BLE001
        print(f"Korean streaming notice: {exc}")

    if rows:
        out_f = cache_dir / "ko_edgecase_lines_v1.parquet"
        tmp_f = out_f.with_suffix(".parquet.tmp")
        pq.write_table(pa.table({"line": rows}), tmp_f)
        os.replace(tmp_f, out_f)
        if commit_fn is not None:
            commit_fn()
        print(f"Cached {len(rows):,} Korean lines -> {out_f}")
    return rows


# -----------------------------------------------------------------------------
# Sharded HF Parquet pipeline (called by modal/modal_app.py)
# -----------------------------------------------------------------------------
_KO_WORKER_STATE: dict = {}


def _ko_worker_init(cfg: dict) -> None:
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
    _KO_WORKER_STATE["cfg"] = cfg
    _KO_WORKER_STATE["renderer"] = Renderer(background_df=bg_df)
    _KO_WORKER_STATE["rng"] = np.random.default_rng(int(cfg["seed"]) + (os.getpid() % 100_000) * 1009)


def _ko_generate_one(task: tuple[int, str]) -> dict | None:
    from manga_ocr_dev.synthetic_data_generator.utils import is_drawable

    idx, kind = task
    cfg = _KO_WORKER_STATE["cfg"]
    renderer = _KO_WORKER_STATE["renderer"]
    rng = _KO_WORKER_STATE["rng"]
    ko_lines = cfg["ko_lines"]

    for _ in range(24):
        try:
            if kind == "ko_vertical_sfx":
                f_pool = cfg["expressive_fonts"] if _rng_bool(rng, 0.78) else cfg["all_fonts"]
                font_path = _rng_choice(rng, f_pool)
                lines, params = build_ko_vertical_sfx_sample(rng, font_path, is_drawable)
                source = "edgecase_ko_vertical_sfx"
            elif kind == "ko_color_wash":
                f_pool = cfg["expressive_fonts"] if _rng_bool(rng, 0.72) else cfg["all_fonts"]
                font_path = _rng_choice(rng, f_pool)
                lines, params = build_ko_color_wash_sample(rng, font_path, is_drawable, ko_lines)
                source = "edgecase_ko_color_wash"
            elif kind == "ko_shout_burst":
                f_pool = cfg["expressive_fonts"] if _rng_bool(rng, 0.75) else cfg["all_fonts"]
                font_path = _rng_choice(rng, f_pool)
                lines, params = build_ko_shout_burst_sample(rng, font_path, is_drawable, ko_lines)
                source = "edgecase_ko_shout_burst"
            elif kind == "ko_tilted_sfx":
                f_pool = cfg["expressive_fonts"] if _rng_bool(rng, 0.80) else cfg["all_fonts"]
                font_path = _rng_choice(rng, f_pool)
                lines, params = build_ko_tilted_sfx_sample(rng, font_path, is_drawable)
                source = "edgecase_ko_tilted_sfx"
            elif kind == "ko_floating_sfx":
                f_pool = cfg["expressive_fonts"] if _rng_bool(rng, 0.82) else cfg["all_fonts"]
                font_path = _rng_choice(rng, f_pool)
                lines, params = build_ko_floating_sfx_sample(rng, font_path, is_drawable)
                source = "edgecase_ko_floating_sfx"
            elif kind == "ko_vertical_dialogue" and ko_lines:
                f_pool = cfg["clean_fonts"] if _rng_bool(rng, 0.75) else cfg["all_fonts"]
                font_path = _rng_choice(rng, f_pool)
                lines, params = build_ko_vertical_dialogue_sample(rng, ko_lines, font_path, is_drawable)
                source = "edgecase_ko_vertical_dialogue"
            elif kind == "ko_webtoon_color" and ko_lines:
                f_pool = cfg["clean_fonts"] if _rng_bool(rng, 0.75) else cfg["all_fonts"]
                font_path = _rng_choice(rng, f_pool)
                lines, params = build_ko_webtoon_color_sample(rng, ko_lines, font_path, is_drawable)
                source = "edgecase_ko_webtoon_color"
            elif kind == "ko_hard_scan":
                f_pool = cfg["expressive_fonts"] if _rng_bool(rng, 0.55) else cfg["all_fonts"]
                font_path = _rng_choice(rng, f_pool)
                lines, params = build_ko_hard_scan_sample(rng, ko_lines, font_path, is_drawable)
                source = "edgecase_ko_hard_scan"
            else:
                f_pool = cfg["expressive_fonts"] if _rng_bool(rng, 0.78) else cfg["all_fonts"]
                font_path = _rng_choice(rng, f_pool)
                lines, params = build_ko_vertical_sfx_sample(rng, font_path, is_drawable)
                source = "edgecase_ko_vertical_sfx"

            img, out_params = renderer.render(lines, override_css_params=params)
            ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg["jpeg_quality"])])
            if not ok:
                continue
            image_id = f"{cfg['split']}_{cfg['run_id']}_{idx:07d}"
            transcription = cfg["join_str"].join(lines).strip()
            if not transcription:
                continue
            return {
                "image": {"bytes": enc.tobytes(), "path": f"{image_id}.jpg"},
                "image_id": image_id,
                "transcription": transcription,
                "language": "ko",
                "vertical": bool(out_params.get("vertical", False)),
                "source": source,
            }
        except Exception:  # noqa: BLE001, S112
            continue
    return None


def run_ko_edgecase_pipeline(
    *,
    edgecase_mode: str = "all",
    repo_dir: Path,
    resolved_fonts_root: Path,
    resolved_bg_dir: Path,
    cache_lines_dir: Path,
    out_path: Path,
    hf_dataset: str,
    hf_token: str | None,
    split: str = "korean_edgecases",
    run_id: str,
    n_images: int = 50_000,
    rows_per_shard: int = 20_000,
    workers: int = 8,
    seed: int = 0,
    jpeg_quality: int = 95,
    lines_path: str = "",
    resume: bool = True,
    override_previous: bool = False,
    override_scope: str = "split",
    delete_patterns: list[str] | tuple[str, ...] | str | None = None,
    preview_n: int = 8,
    skip_preview: bool = False,
    preview_only: bool = False,
    push_to_hub: bool = True,
    update_card: bool = True,
    dry_run_card: bool = False,
    commit_fn=None,
    run_script_fn=None,
) -> dict:
    """Generate and optionally upload the ``korean_edgecases`` HF parquet split."""
    import multiprocessing as mp

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi
    from tqdm import tqdm

    from manga_ocr_dev.synthetic_data_generator.edgecases import (
        _make_preview_png,
        _write_hf_parquet_shard,
    )

    mode = (edgecase_mode or "all").strip().lower()
    if mode in ("all", "both", "edgecases", ""):
        fixed_mode = None
    elif mode in KO_MODE_ALIASES:
        fixed_mode = KO_MODE_ALIASES[mode]
    else:
        valid = ", ".join(("all", *KO_EDGECASE_MODES))
        raise ValueError(f"Unknown Korean edgecase_mode={edgecase_mode!r}. Use {valid}.")

    ko_lines = load_ko_corpora(cache_lines_dir, lines_path=lines_path, seed=seed, commit_fn=commit_fn)
    all_fonts, clean_fonts, expr_fonts = categorize_ko_fonts(resolved_fonts_root)
    print(
        f"Korean edge-case pipeline: mode={mode}, split={split}, n_images={n_images:,}, "
        f"workers={workers}, fonts(all={len(all_fonts)}, clean={len(clean_fonts)}, expr={len(expr_fonts)}), "
        f"corpus_lines={len(ko_lines):,}"
    )

    worker_cfg = {
        "repo_dir": str(repo_dir),
        "bg_dir": str(resolved_bg_dir),
        "ko_lines": ko_lines,
        "all_fonts": all_fonts,
        "clean_fonts": clean_fonts,
        "expressive_fonts": expr_fonts,
        "seed": seed,
        "jpeg_quality": jpeg_quality,
        "join_str": " ",
        "run_id": run_id,
        "split": split,
    }

    # Weighted toward the vertical/spiky/white-outlined/color-wash Korean SFX modes
    mix_weights = (
        ("ko_vertical_sfx", 0.30),
        ("ko_color_wash", 0.22),
        ("ko_tilted_sfx", 0.14),
        ("ko_shout_burst", 0.12),
        ("ko_floating_sfx", 0.08),
        ("ko_vertical_dialogue", 0.05),
        ("ko_webtoon_color", 0.04),
        ("ko_hard_scan", 0.05),
    )
    cum_slots: list[tuple[int, str]] = []
    acc = 0.0
    for k_name, w in mix_weights:
        acc += w
        cum_slots.append((round(acc * 1000), k_name))

    def _kind_for(i: int) -> str:
        if fixed_mode is not None:
            return fixed_mode
        slot = i % 1000
        for cut, k_name in cum_slots:
            if slot < cut:
                return k_name
        return "ko_vertical_sfx"

    preview_bytes = None
    preview_filename = None
    if preview_only or not skip_preview:
        _ko_worker_init(worker_cfg)
        prev_recs = []
        for i in range(max(2, preview_n)):
            kind = fixed_mode if fixed_mode is not None else KO_EDGECASE_MODES[i % len(KO_EDGECASE_MODES)]
            rec = _ko_generate_one((i, kind))
            if rec is not None:
                prev_recs.append(rec)
                print(f"  [preview {i}] {rec['source']}: {rec['transcription']!r}")
        preview_png = out_path / f"preview-{run_id}.png"
        preview_bytes = _make_preview_png(prev_recs, preview_png)
        if preview_bytes is not None:
            preview_filename = preview_png.name
    if preview_only:
        return {
            "run_id": run_id,
            "split": split,
            "language": "ko",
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
                desc=f"KO Shard {shard_idx + 1}/{n_shards}",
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

            rows.sort(key=lambda r: r["image_id"])
            _write_hf_parquet_shard(rows, shard_path)
            print(f"Wrote {shard_path.name}: {len(rows):,} rows ({shard_path.stat().st_size / 1e6:.1f} MB)")
            if commit_fn is not None:
                commit_fn()

    if max(1, workers) <= 1:
        _ko_worker_init(worker_cfg)
        _run_shard_loop(
            lambda ts: [_ko_generate_one(t) for t in ts],
            lambda ts: (_ko_generate_one(t) for t in ts),
        )
    else:
        # Use 'spawn' to avoid fork deadlocks when OpenCV/OpenMP/PIL threads exist in parent.
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=max(1, workers), initializer=_ko_worker_init, initargs=(worker_cfg,)) as pool:
            _run_shard_loop(
                lambda ts: pool.map(_ko_generate_one, ts),
                lambda ts: pool.imap_unordered(_ko_generate_one, ts, chunksize=32),
            )

    shards = sorted(data_dir.glob(f"{split}-append-{run_id}-*.parquet"))
    total_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in shards)
    total_size_mb = sum(p.stat().st_size for p in shards) / 1e6
    print(f"Validated {len(shards)} Korean edge-case shard(s): {total_rows:,} rows, {total_size_mb:.1f} MB total.")

    rows_to_add = 0
    if not push_to_hub:
        print(f"push_to_hub is False. Local shards kept at {data_dir}")
    else:
        if not hf_token:
            raise RuntimeError("push_to_hub is True but HF_TOKEN is missing.")
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=hf_dataset, repo_type="dataset", private=True, exist_ok=True)
        remote_files = set(api.list_repo_files(hf_dataset, repo_type="dataset"))
        resolved_deletes = None
        if delete_patterns:
            raw_dp = [delete_patterns] if isinstance(delete_patterns, str) else list(delete_patterns)
            resolved_deletes = []
            for entry in raw_dp:
                for part in str(entry).split(","):
                    clean = part.strip().replace("\\", "/").lstrip("/")
                    if clean.startswith("data/"):
                        clean = clean[5:]
                    if clean and clean not in resolved_deletes:
                        resolved_deletes.append(clean)
            resolved_deletes = resolved_deletes or None
        if resolved_deletes:
            delete_patterns_arg = resolved_deletes
            new_shards = shards
        elif override_previous:
            # delete_patterns in upload_folder is relative to path_in_repo ("data")
            delete_patterns_arg = (
                f"{split}-append-*.parquet"
                if override_scope == "split"
                else f"{split}-append-{run_id}-*.parquet"
            )
            new_shards = shards
        else:
            delete_patterns_arg = None
            new_shards = [p for p in shards if f"data/{p.name}" not in remote_files]
        rows_to_add = sum(pq.ParquetFile(p).metadata.num_rows for p in new_shards)
        if new_shards:
            print(f"Uploading {len(new_shards)} Korean edge-case shard(s) ({rows_to_add:,} rows) to {hf_dataset}...")
            api.upload_folder(
                repo_id=hf_dataset,
                repo_type="dataset",
                folder_path=str(data_dir),
                path_in_repo="data",
                allow_patterns=[p.name for p in new_shards],
                delete_patterns=delete_patterns_arg,
                commit_message=f"Add {rows_to_add:,} Korean edge-case synthetic crops ({split}, {mode})",
            )

    if push_to_hub and update_card and run_script_fn is not None and (rows_to_add or (override_previous and override_scope == "split")):
        card_script = repo_dir / "tools" / "append_hayai_synth.py"
        card_is_full = bool(override_previous and override_scope == "split" and not delete_patterns)
        card_flag = "--set" if card_is_full else "--add"
        card_val = total_rows if card_is_full else rows_to_add
        card_cmd = ["update-card", "--repo-id", hf_dataset, card_flag, f"{split}={card_val}", "--token", hf_token]
        if dry_run_card:
            card_cmd.append("--dry-run")
        try:
            run_script_fn(card_script, card_cmd)
        except Exception as e:  # noqa: BLE001
            print(f"Dataset card update notice: {e}")

    if shards:
        sample_row = pq.read_table(shards[0]).to_pylist()[0]
        print("Sample Korean Edge-Case Shard Record:")
        print(f"  image_id:      {sample_row['image_id']}")
        print(f"  transcription: {sample_row['transcription']!r}")
        print(f"  language:      {sample_row['language']}")
        print(f"  vertical:      {sample_row['vertical']}")
        print(f"  source:        {sample_row['source']}")
        print(f"  image bytes:   {len(sample_row['image']['bytes'])} bytes")

    return {
        "run_id": run_id,
        "split": split,
        "language": "ko",
        "edgecase_mode": mode,
        "shards_generated": len(shards),
        "total_rows": total_rows,
        "rows_uploaded": rows_to_add,
        "total_size_mb": round(total_size_mb, 2),
        "preview_filename": preview_filename,
        "preview_bytes": preview_bytes,
    }
