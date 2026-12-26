"""Historical Japanese manuscript & premodern book manga-style OCR split generator.

Combines real vertical Japanese line images and human transcriptions from:

1. ``Kotomiya07/premodern-japanese-books-line-ocr`` (woodblock-printed and
   handwritten premodern Japanese books; rotated 90° CCW in source parquet,
   restored to upright vertical top-to-bottom order here).
2. ``ybeach/hi-ocr-dataset`` (``line`` configuration — vertical medieval
   handwritten kuzushiji line crops, CC BY 4.0 equivalent).

Rather than pasting raw brown washi-paper scans onto a canvas, each line is
illumination-flattened and separated into a soft, anti-aliased **BGRA brush-ink
layer** that preserves delicate calligraphic strokes and dry-brush (*kasure*)
texture while stripping paper aging, stains, and fibers.  That BGRA layer is
then composited using the repository's own manga rendering primitives:

- ``hist_bubble_v``: vertical speech bubbles (``round``, ``thought``,
  ``whisper``, ``tremble``, ``shout``) over real manga art / screentone.
- ``hist_narration``: clean white, off-white, gray, or inverted dark narration
  boxes with optional rectangular border and emphasis rules (``underline`` /
  ``double_rule``).
- ``hist_flat_halo``: floating brush ink with thick contrasting halo outline
  over manga backgrounds, halftone screentones, or speedlines.
- ``hist_sfx_style``: dramatic SFX / brush lettering with thick halo, soft
  outer glow, optional duotone color-wash tint, chromatic sumi/crimson/indigo
  ink, speedlines, and subtle tilt/perspective.
- ``hist_dark_dramatic``: bright/white/tinted brush ink with glow over dark,
  charcoal, or dark-screentone manga panels.
- ``hist_paper_manga``: monochrome or lightly toned archival print blended with
  subtle halftone screentone / ordered dithering, gutter shadows, and borders.
- ``hist_scan_warped``: manga crops passed through ``apply_hard_warps_bgr``
  (perspective, page curl, spiky corner borders kept outside ``ink_box``,
  moiré, fold crease, scanner dust, photocopy crush, motion blur).

Ground-truth invariants:
- ``transcription`` is strictly the source dataset's verbatim line text
  (leading/trailing whitespace and control chars stripped; never truncated).
- ``vertical`` is always ``True`` matching the upright top-to-bottom images.
- Non-glyph decor (bubbles, halos, glows, speedlines, screentones, borders,
  gutters, rules, stains) is never included in ``transcription``.
"""

from __future__ import annotations

import json
import math
import random
import re
import tarfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from manga_ocr_dev.synthetic_data_generator.edgecases import (
    _make_preview_png,
    _write_hf_parquet_shard,
    apply_dust_and_scratches_bgr,
    apply_fold_crease_bgr,
    apply_gutter_shadow_bgr,
    apply_hard_warps_bgr,
    apply_ordered_dither_bgr,
    draw_frame_border_bgr,
    draw_panel_gutter_bgr,
)
from manga_ocr_dev.synthetic_data_generator.edgecases_extra import (
    apply_backpage_bleed_bgr,
    draw_narration_bar_bgr,
)
from manga_ocr_dev.synthetic_data_generator.edgecases_ko import (
    _COLOR_WASH_NAMES,
    _COLOR_WASH_P,
    apply_color_tint_bgr,
)
from manga_ocr_dev.synthetic_data_generator.realistic import (
    _PAPER_OFFWHITES_BGR,
    _normalize_delete_patterns,
    _tight_margins,
    apply_realistic_postprocess_bgr,
)
from manga_ocr_dev.synthetic_data_generator.renderer import (
    _draw_parallel_speedlines_layer,
    _draw_speedlines_layer,
    _screentone,
    blend,
)

DEFAULT_KOTOMIYA_DATASET = "Kotomiya07/premodern-japanese-books-line-ocr"
DEFAULT_YBEACH_DATASET = "ybeach/hi-ocr-dataset"
DEFAULT_KOTOMIYA_LICENSES: tuple[str, ...] = ("PDM-1.0", "CC-BY-4.0")

HISTORICAL_MODES: tuple[str, ...] = (
    "hist_bubble_v",
    "hist_narration",
    "hist_flat_halo",
    "hist_sfx_style",
    "hist_dark_dramatic",
    "hist_paper_manga",
    "hist_scan_warped",
)

HISTORICAL_MODE_ALIASES: dict[str, str | None] = {
    "all": None,
    "historical": None,
    "historical_all": None,
    "japanese_historical": None,
    "hist_all": None,
    "bubble": "hist_bubble_v",
    "bubble_v": "hist_bubble_v",
    "hist_bubble_v": "hist_bubble_v",
    "narration": "hist_narration",
    "hist_narration": "hist_narration",
    "flat": "hist_flat_halo",
    "flat_halo": "hist_flat_halo",
    "hist_flat_halo": "hist_flat_halo",
    "sfx": "hist_sfx_style",
    "sfx_style": "hist_sfx_style",
    "hist_sfx_style": "hist_sfx_style",
    "dark": "hist_dark_dramatic",
    "dark_dramatic": "hist_dark_dramatic",
    "hist_dark_dramatic": "hist_dark_dramatic",
    "paper": "hist_paper_manga",
    "paper_manga": "hist_paper_manga",
    "hist_paper_manga": "hist_paper_manga",
    "warped": "hist_scan_warped",
    "scan_warped": "hist_scan_warped",
    "hist_scan_warped": "hist_scan_warped",
}

DEFAULT_HISTORICAL_MIX: tuple[tuple[str, float], ...] = (
    ("hist_bubble_v", 0.24),
    ("hist_narration", 0.22),
    ("hist_flat_halo", 0.16),
    ("hist_sfx_style", 0.12),
    ("hist_dark_dramatic", 0.10),
    ("hist_paper_manga", 0.08),
    ("hist_scan_warped", 0.08),
)

_CONTROL_EDGE_RE = re.compile(r"^[\s\x00-\x1f\x7f]+|[\s\x00-\x1f\x7f]+$")

# Rich brush ink palettes (BGR)
_DARK_INK_BGR: tuple[tuple[int, int, int], ...] = (
    (8, 8, 8),
    (16, 16, 16),
    (24, 22, 20),
    (34, 30, 28),
    (42, 38, 36),
)
_LIGHT_INK_BGR: tuple[tuple[int, int, int], ...] = (
    (255, 255, 255),
    (248, 248, 248),
    (240, 244, 248),
    (226, 228, 232),
    (214, 224, 255),
    (255, 236, 218),
)
_SFX_INK_BGR: tuple[tuple[int, int, int], ...] = (
    (10, 10, 10),
    (24, 20, 18),
    (32, 26, 178),   # deep crimson
    (42, 32, 212),   # vivid vermilion-red
    (128, 42, 24),   # indigo blue
    (108, 28, 96),   # plum/violet
    (48, 68, 128),   # warm burnt sepia
    (18, 96, 86),    # dark pine teal
)
_DARK_BG_BGR: tuple[tuple[int, int, int], ...] = (
    (8, 8, 10),
    (16, 16, 18),
    (24, 22, 22),
    (32, 28, 28),
    (28, 20, 16),
    (18, 16, 28),
)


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


def clean_historical_text(text: Any) -> str:
    """Strip leading/trailing whitespace and control chars without truncating content."""
    if text is None:
        return ""
    cleaned = _CONTROL_EDGE_RE.sub("", str(text))
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)
    return cleaned.strip()


def _to_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def orient_historical_line(
    img: np.ndarray,
    *,
    source_kind: str,
    bbox_width: int | None = None,
    bbox_height: int | None = None,
) -> np.ndarray | None:
    """Return an upright vertical top-to-bottom BGR image, or ``None`` if degenerate.

    ``Kotomiya07/premodern-japanese-books-line-ocr`` v2+ stores vertical columns
    rotated 90° counterclockwise (top of the column on the left), so rotating
    90° clockwise restores vertical top-to-bottom order. ``ybeach/hi-ocr-dataset``
    ``line`` crops are already upright vertical columns.
    """
    if img is None or img.size == 0:
        return None
    out = _to_bgr(img)
    kind = (source_kind or "").strip().lower()
    if kind == "kotomiya":
        if (
            bbox_width is not None
            and bbox_height is not None
            and bbox_width > 0
            and bbox_height > 0
            and bbox_height < bbox_width
        ):
            return None
        if out.shape[1] > out.shape[0]:
            out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    h, w = out.shape[:2]
    if min(h, w) < 12:
        return None
    # Reject lines that are still strongly horizontal or impossibly thin slivers.
    if h < w * 1.10 or (h / float(max(w, 1))) > 30.0:
        return None
    return out


def resize_historical_line(
    img: np.ndarray,
    *,
    target_width: int | None = None,
    max_height: int = 1600,
    min_width: int = 26,
) -> np.ndarray:
    """Resize a vertical line proportionally to manga column resolution."""
    h, w = img.shape[:2]
    scale = 1.0
    if target_width is not None and target_width > 0 and w > 0:
        scale = min(scale, float(target_width) / float(w))
    if max_height > 0 and h * scale > max_height:
        scale = float(max_height) / float(h)
    nw = max(min_width, round(w * scale))
    nh = max(min_width, round(h * scale))
    if nw == w and nh == h:
        return img
    if scale > 1.0:
        return img
    interp = cv2.INTER_AREA if (nw < w or nh < h) else cv2.INTER_LINEAR
    return cv2.resize(img, (nw, nh), interpolation=interp)


def _flatten_paper_illumination(gray: np.ndarray) -> np.ndarray:
    """Divide out uneven aged-paper lighting, stains, and warm gradients.

    Estimates the local paper background via downscaled morphological closing
    so wide brush strokes and stains are cleanly bridged without blurring ink.
    """
    h, w = gray.shape[:2]
    ds = 4 if min(h, w) >= 64 else (2 if min(h, w) >= 32 else 1)
    if ds > 1:
        sw = max(8, w // ds)
        sh = max(8, h // ds)
        small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        small = gray

    k = max(9, round(min(small.shape[1], max(18, small.shape[1] * 0.65))))
    if k % 2 == 0:
        k += 1
    k = min(k, 51)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=max(1.5, k * 0.25))
    if ds > 1:
        bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        bg = bg_small

    bg_f = np.maximum(bg.astype(np.float32), 24.0)
    norm = np.clip(gray.astype(np.float32) / bg_f, 0.0, 1.0)
    return norm


def _estimate_ink_alpha(
    norm: np.ndarray,
    *,
    rng=None,
    gamma: float | None = None,
    paper_margin: float | None = None,
    ink_weight: str | None = None,
    remove_specks: bool = True,
) -> tuple[np.ndarray, float]:
    """Compute a soft anti-aliased ink alpha matte ``[0, 1]`` from flattened paper."""
    rng = rng if rng is not None else np.random
    bg_level = float(np.percentile(norm, 90))
    ink_level = float(np.percentile(norm, 3))
    spread = bg_level - ink_level
    if spread < 0.07:
        return np.zeros_like(norm, dtype=np.float32), 0.0

    # Adaptive threshold that respects both crisp woodblock prints (high spread)
    # and softer light-gray medieval kuzushiji scans (lower spread) while keeping
    # faint washi paper fibers cleanly transparent.
    margin = float(paper_margin) if paper_margin is not None else max(
        0.065, min(0.22, spread * _rng_float(rng, 0.28, 0.40))
    )
    paper_cut = bg_level - margin
    ink_cut = ink_level + spread * _rng_float(rng, 0.08, 0.22)
    if paper_cut <= ink_cut + 0.05:
        ink_cut = max(0.0, paper_cut - 0.09)

    alpha = np.clip((paper_cut - norm) / max(paper_cut - ink_cut, 1e-4), 0.0, 1.0).astype(np.float32)

    g = float(gamma) if gamma is not None else _rng_float(rng, 0.62, 0.96)
    alpha = np.power(alpha, g, out=alpha)
    # Suppress ultra-faint residual fiber haze below 12% opacity without clipping strokes.
    alpha = np.where(alpha < 0.12, 0.0, alpha).astype(np.float32)

    # Gentle isolation of 1-pixel faint paper fibers without harming real ink dots.
    if remove_specks and min(alpha.shape[:2]) >= 28:
        strong = (alpha > 0.38).astype(np.uint8)
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(strong, connectivity=8)
        if n_labels > 1:
            tiny_mask = np.zeros_like(strong)
            for lbl in range(1, n_labels):
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                # Only drop ultra-faint isolated 1-2px flecks, never dakuten/dots/punctuation
                if area <= 2:
                    pix_max = float(alpha[labels == lbl].max())
                    if pix_max < 0.72:
                        tiny_mask[labels == lbl] = 1
            if tiny_mask.any():
                alpha[tiny_mask > 0] = 0.0

    if ink_weight == "bleed":
        k = np.ones((2, 2), np.uint8)
        alpha = cv2.dilate(alpha, k, iterations=1)
    elif ink_weight == "thin":
        k = np.ones((2, 2), np.uint8)
        eroded = cv2.erode(alpha, k, iterations=1)
        alpha = alpha * 0.35 + eroded * 0.65

    cov = float((alpha > 0.35).mean())
    return alpha, cov


def _alpha_over_bgra(dst: np.ndarray, src: np.ndarray) -> np.ndarray:
    """Porter-Duff ``src`` over ``dst`` for straight-alpha uint8 BGRA arrays."""
    sa = src[:, :, 3:4].astype(np.float32) / 255.0
    da = dst[:, :, 3:4].astype(np.float32) / 255.0
    out_a = sa + da * (1.0 - sa)
    denom = np.maximum(out_a, 1e-6)
    out_rgb = (
        src[:, :, :3].astype(np.float32) * sa + dst[:, :, :3].astype(np.float32) * da * (1.0 - sa)
    ) / denom
    out = np.empty_like(dst)
    out[:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    out[:, :, 3:4] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)
    return out


def _render_alpha_to_bgra(
    alpha: np.ndarray,
    *,
    ink_color: tuple[int, int, int] = (12, 12, 12),
    halo_px: int = 0,
    halo_color: tuple[int, int, int] = (255, 255, 255),
    glow_blur: float = 0.0,
    glow_color: tuple[int, int, int] = (255, 255, 255),
    glow_alpha: float = 0.0,
    pad: int = 0,
    preserve_tone: bool = False,
) -> np.ndarray:
    """Render a unified ``[0, 1]`` alpha matte into a BGRA brush-ink layer."""
    extra_pad = max(int(pad), int(halo_px) + (math.ceil(glow_blur * 2.5) if glow_blur > 0 else 0))
    if extra_pad > 0:
        alpha = np.pad(alpha, ((extra_pad, extra_pad), (extra_pad, extra_pad)), mode="constant", constant_values=0.0)

    h, w = alpha.shape[:2]
    layer = np.zeros((h, w, 4), dtype=np.uint8)

    # 1. Optional soft outer glow underneath everything.
    if glow_blur > 0.1 and glow_alpha > 0.02:
        g_src = (alpha > 0.25).astype(np.float32)
        g_soft = cv2.GaussianBlur(g_src, (0, 0), sigmaX=float(glow_blur))
        g_a = np.clip(g_soft * 1.45 * float(glow_alpha), 0.0, 1.0)
        glow_layer = np.zeros((h, w, 4), dtype=np.uint8)
        glow_layer[:, :, 0] = int(glow_color[0])
        glow_layer[:, :, 1] = int(glow_color[1])
        glow_layer[:, :, 2] = int(glow_color[2])
        glow_layer[:, :, 3] = np.clip(g_a * 255.0, 0, 255).astype(np.uint8)
        layer = _alpha_over_bgra(layer, glow_layer)

    # 2. Optional crisp thick manga halo / outline underneath the main ink.
    if halo_px > 0:
        k_sz = max(3, int(halo_px) * 2 + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        h_mask = cv2.dilate((alpha * 255.0).astype(np.uint8), kernel, iterations=1)
        h_soft = cv2.GaussianBlur(h_mask.astype(np.float32) / 255.0, (3, 3), 0.7)
        h_a = np.clip(h_soft * 1.25, 0.0, 1.0)
        halo_layer = np.zeros((h, w, 4), dtype=np.uint8)
        halo_layer[:, :, 0] = int(halo_color[0])
        halo_layer[:, :, 1] = int(halo_color[1])
        halo_layer[:, :, 2] = int(halo_color[2])
        halo_layer[:, :, 3] = np.clip(h_a * 255.0, 0, 255).astype(np.uint8)
        layer = _alpha_over_bgra(layer, halo_layer)

    # 3. Main brush-ink layer.
    ink_layer = np.zeros((h, w, 4), dtype=np.uint8)
    if preserve_tone:
        # Keep subtle sumi brush wash variation while anchoring core ink at ink_color.
        ink_bgr = np.array(ink_color, dtype=np.float32)
        wash = np.clip(1.0 - alpha, 0.0, 1.0) * 0.22
        is_dark_ink = float(0.114 * ink_color[0] + 0.587 * ink_color[1] + 0.299 * ink_color[2]) < 128.0
        target = np.full(3, 180.0 if is_dark_ink else 120.0, dtype=np.float32)
        col = ink_bgr[None, None, :] * (1.0 - wash[:, :, None]) + target[None, None, :] * wash[:, :, None]
        ink_layer[:, :, :3] = np.clip(col, 0, 255).astype(np.uint8)
    else:
        ink_layer[:, :, 0] = int(ink_color[0])
        ink_layer[:, :, 1] = int(ink_color[1])
        ink_layer[:, :, 2] = int(ink_color[2])
    ink_layer[:, :, 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)

    return _alpha_over_bgra(layer, ink_layer)


def stack_historical_alpha_columns(
    alphas: Sequence[np.ndarray],
    rng=None,
    *,
    gap_ratio: float | None = None,
    align_mode: str = "auto",
    scale_jitter: bool = True,
) -> np.ndarray:
    """Stack vertical ink alpha columns side-by-side **right-to-left** (Japanese order).

    ``alphas[0]`` is placed in the rightmost column and ``alphas[-1]`` in the
    leftmost column so standard top-to-bottom, right-to-left reading order
    matches ``"".join(texts)``.
    """
    if not alphas:
        return np.zeros((0, 0), dtype=np.float32)
    if len(alphas) == 1:
        return alphas[0]

    rng = rng if rng is not None else np.random
    prepared: list[np.ndarray] = []
    for a in alphas:
        cur = a.astype(np.float32, copy=False)
        if scale_jitter and min(cur.shape[:2]) >= 24:
            sc = _rng_float(rng, 0.90, 1.08)
            nw = max(16, round(cur.shape[1] * sc))
            nh = max(16, round(cur.shape[0] * sc))
            if nw != cur.shape[1] or nh != cur.shape[0]:
                interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR
                cur = cv2.resize(cur, (nw, nh), interpolation=interp)
        prepared.append(cur)

    med_w = float(np.median([p.shape[1] for p in prepared]))
    g_ratio = float(gap_ratio) if gap_ratio is not None else _rng_float(rng, 0.06, 0.34)
    gap_px = max(2, round(med_w * g_ratio))

    mode = align_mode
    if mode == "auto":
        mode = _rng_choice(rng, ("top", "center", "stagger"), p=[0.48, 0.34, 0.18])

    max_h = max(p.shape[0] for p in prepared)
    y_offsets: list[int] = []
    for idx, p in enumerate(prepared):
        slack = max(0, max_h - p.shape[0])
        if mode == "center":
            y_off = slack // 2 + (_rng_int(rng, -min(10, slack // 4 + 1), min(10, slack // 4 + 1) + 1) if slack > 8 else 0)
            y_off = int(np.clip(y_off, 0, slack))
        elif mode == "stagger":
            jitter = round(med_w * _rng_float(rng, 0.0, 0.55)) * idx
            y_off = jitter if slack == 0 else min(slack + round(med_w * 0.25), _rng_int(rng, 0, max(1, slack + 1)))
        else:  # top (natural manga dialogue/book alignment with optional subtle step)
            y_off = _rng_int(rng, 0, max(1, round(med_w * 0.22))) if _rng_bool(rng, 0.45) else 0
        y_offsets.append(max(0, y_off))

    canvas_h = max(y + p.shape[0] for y, p in zip(y_offsets, prepared))
    canvas_w = sum(p.shape[1] for p in prepared) + gap_px * (len(prepared) - 1)
    canvas = np.zeros((canvas_h, canvas_w), dtype=np.float32)

    # Place reading-order columns from RIGHT to LEFT.
    x_right = canvas_w
    for p, y0 in zip(prepared, y_offsets):
        pw = p.shape[1]
        ph = p.shape[0]
        x0 = x_right - pw
        canvas[y0 : y0 + ph, x0:x_right] = np.maximum(canvas[y0 : y0 + ph, x0:x_right], p)
        x_right = x0 - gap_px

    return canvas


def extract_ink_layer_bgra(
    img: np.ndarray,
    *,
    rng=None,
    ink_color: tuple[int, int, int] = (12, 12, 12),
    gamma: float | None = None,
    ink_weight: str | None = None,
    halo_px: int = 0,
    halo_color: tuple[int, int, int] = (255, 255, 255),
    glow_blur: float = 0.0,
    glow_color: tuple[int, int, int] = (255, 255, 255),
    glow_alpha: float = 0.0,
    pad: int = 0,
    preserve_tone: bool = False,
) -> tuple[np.ndarray, float]:
    """Extract a clean BGRA brush-ink layer (with optional halo & glow) from a scan.

    Returns ``(bgra, ink_coverage_ratio)``.  If the scan is blank or lacks
    usable contrast, ``ink_coverage_ratio`` is ``0.0``.
    """
    rng = rng if rng is not None else np.random
    gray = _to_gray(img)
    norm = _flatten_paper_illumination(gray)
    alpha, cov = _estimate_ink_alpha(norm, rng=rng, gamma=gamma, ink_weight=ink_weight)
    if cov <= 0.002 or cov >= 0.85:
        h, w = gray.shape[:2]
        return np.zeros((h, w, 4), dtype=np.uint8), 0.0

    layer = _render_alpha_to_bgra(
        alpha,
        ink_color=ink_color,
        halo_px=halo_px,
        halo_color=halo_color,
        glow_blur=glow_blur,
        glow_color=glow_color,
        glow_alpha=glow_alpha,
        pad=pad,
        preserve_tone=preserve_tone,
    )
    return layer, cov


def _has_renderer_backgrounds(renderer) -> bool:
    if renderer is None:
        return False
    df = getattr(renderer, "background_df", None)
    return df is not None and len(df) > 0


def _make_synthetic_manga_bg(h: int, w: int, rng, *, dark: bool = False, style: str | None = None) -> np.ndarray:
    """Create a pure-Pillow/OpenCV manga background (screentone, speedlines, paper, or dark)."""
    chosen = style or _rng_choice(
        rng,
        ("screentone", "speedlines_parallel", "speedlines_radial", "paper", "crosshatch"),
        p=[0.34, 0.22, 0.14, 0.20, 0.10],
    )
    if dark:
        base_v = _rng_int(rng, 8, 34)
        bg = np.full((h, w, 3), base_v, dtype=np.uint8)
        if chosen in ("screentone", "crosshatch"):
            dots = _screentone(h, w)
            amt = _rng_float(rng, 0.08, 0.26)
            bg = np.clip(bg.astype(np.float32) + dots[:, :, None] * (255.0 * amt), 0, 255).astype(np.uint8)
        elif chosen == "speedlines_parallel":
            lines = np.array(
                _draw_parallel_speedlines_layer(w, h, n_lines=_rng_int(rng, 22, 50), color=(215, 215, 215, 255)),
                copy=True,
            )
            lines[:, :, 3] = (lines[:, :, 3].astype(np.float32) * _rng_float(rng, 0.08, 0.22)).astype(np.uint8)
            bg = blend(lines[:, :, [2, 1, 0, 3]], bg)
        elif chosen == "speedlines_radial":
            lines = np.array(
                _draw_speedlines_layer(w, h, n_lines=_rng_int(rng, 24, 55), color=(220, 220, 220, 255)),
                copy=True,
            )
            lines[:, :, 3] = (lines[:, :, 3].astype(np.float32) * _rng_float(rng, 0.08, 0.20)).astype(np.uint8)
            bg = blend(lines[:, :, [2, 1, 0, 3]], bg)
        return bg

    base_v = _rng_int(rng, 212, 252)
    bg = np.full((h, w, 3), base_v, dtype=np.uint8)
    if chosen == "screentone":
        dots = _screentone(h, w)
        shade = 1.0 - _rng_float(rng, 0.18, 0.55) * dots
        bg = np.clip(bg.astype(np.float32) * shade[:, :, None], 0, 255).astype(np.uint8)
    elif chosen == "speedlines_parallel":
        line_v = _rng_int(rng, 10, 65)
        lines = np.array(
            _draw_parallel_speedlines_layer(w, h, n_lines=_rng_int(rng, 25, 65), color=(line_v, line_v, line_v, 255)),
            copy=True,
        )
        lines[:, :, 3] = (lines[:, :, 3].astype(np.float32) * _rng_float(rng, 0.35, 0.80)).astype(np.uint8)
        bg = blend(lines[:, :, [2, 1, 0, 3]], bg)
    elif chosen == "speedlines_radial":
        line_v = _rng_int(rng, 10, 65)
        lines = np.array(
            _draw_speedlines_layer(w, h, n_lines=_rng_int(rng, 28, 70), color=(line_v, line_v, line_v, 255)),
            copy=True,
        )
        lines[:, :, 3] = (lines[:, :, 3].astype(np.float32) * _rng_float(rng, 0.30, 0.72)).astype(np.uint8)
        bg = blend(lines[:, :, [2, 1, 0, 3]], bg)
    elif chosen == "crosshatch":
        step = _rng_int(rng, 6, 12)
        col_v = _rng_int(rng, 110, 185)
        col = (col_v, col_v, col_v)
        for off in range(-h, w + h, step):
            cv2.line(bg, (off, 0), (off - h, h), col, 1)
        if _rng_bool(rng, 0.45):
            for off in range(-h, w + h, step):
                cv2.line(bg, (off, 0), (off + h, h), col, 1)
    # Light paper grain
    if _rng_bool(rng, 0.55):
        noise = rng.normal(0.0, _rng_float(rng, 3.0, 9.0), (h, w, 1)).astype(np.float32)
        bg = np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return bg


def _sample_manga_bg(renderer, h: int, w: int, rng, *, dark: bool = False) -> np.ndarray:
    """Use real AnimeText crops when available, otherwise synthetic manga backgrounds."""
    use_real = _has_renderer_backgrounds(renderer) and _rng_bool(rng, 0.65 if not dark else 0.40)
    if use_real:
        try:
            bg = renderer._load_background(h, w)
            if bg.ndim == 2:
                bg = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
            if dark:
                bg = np.clip(bg.astype(np.float32) * _rng_float(rng, 0.14, 0.38), 0, 255).astype(np.uint8)
            else:
                bg = np.clip(bg.astype(np.float32) * _rng_float(rng, 0.72, 1.0) + 18.0, 0, 255).astype(np.uint8)
            if _rng_bool(rng, 0.30):
                dots = _screentone(h, w)
                shade = 1.0 - _rng_float(rng, 0.10, 0.28) * dots
                bg = np.clip(bg.astype(np.float32) * shade[:, :, None], 0, 255).astype(np.uint8)
            return bg
        except Exception:  # noqa: BLE001, S110
            pass
    return _make_synthetic_manga_bg(h, w, rng, dark=dark)


def _render_bubble_composite(
    renderer,
    bgra: np.ndarray,
    rng,
    *,
    bubble_style: str | None = None,
) -> tuple[np.ndarray, tuple[int, int, int, int], str]:
    """Composite a BGRA ink layer inside a speech bubble (with or without AnimeText bg)."""
    chosen_style = bubble_style or _rng_choice(
        rng,
        ("round", "round", "round", "thought", "whisper", "tremble", "shout"),
    )
    # Give non-round bubbles (especially jagged shout spikes) extra breathing room around
    # top/bottom glyphs so inner contour vertices never graze the ink.
    if chosen_style in ("shout", "thought", "tremble"):
        px_extra = max(12, round(bgra.shape[1] * 0.22))
        py_extra = max(24, round(bgra.shape[0] * (0.14 if chosen_style == "shout" else 0.08)))
        bgra = np.pad(bgra, ((py_extra, py_extra), (px_extra, px_extra), (0, 0)), mode="constant", constant_values=0)
    if _has_renderer_backgrounds(renderer):
        try:
            out, ink_box = renderer.render_background(
                bgra.copy(),
                draw_bubble=True,
                bubble_style=chosen_style,
                bubble_alpha=_rng_float(rng, 0.70, 1.0) if _rng_bool(rng, 0.28) else 1.0,
                return_ink_box=True,
                no_invert=True,
            )
            return _to_bgr(out), ink_box, chosen_style
        except Exception:  # noqa: BLE001, S110
            pass

    # Self-contained fallback when no AnimeText backgrounds are mounted.
    from manga_ocr_dev.synthetic_data_generator.edgecases import draw_bubble_shape_bgra
    from manga_ocr_dev.synthetic_data_generator.renderer import _elastic_warp_bgra, rounded_rectangle

    ih, iw = bgra.shape[:2]
    m0 = max(28, min(72, int(min(ih, iw) * 0.44)))
    my = m0 if chosen_style == "round" else max(m0, round(iw * 0.30))
    mx = m0
    padded = np.pad(bgra, ((my, my), (mx, mx), (0, 0)), mode="constant", constant_values=0)
    h, w = padded.shape[:2]
    ink_box = (mx, my, w - mx, h - my)
    bg = _make_synthetic_manga_bg(h, w, rng, dark=False)

    pad_x = max(16, int(mx * _rng_float(rng, 0.56, 0.80)))
    pad_y = max(18, int(my * _rng_float(rng, 0.56, 0.82)))
    xmin = max(2, mx - pad_x)
    xmax = min(w - 3, w - mx + pad_x)
    ymin = max(2, my - pad_y)
    ymax = min(h - 3, h - my + pad_y)
    th = _rng_choice(rng, (1, 2, 2, 3))
    fill_v = _rng_choice(rng, (255, 255, 252, 245))
    fill_rgba = (fill_v, fill_v, fill_v, 255)
    contour_rgba = (12, 12, 12, 255)

    if chosen_style == "round":
        bubble = np.zeros((h, w, 4), dtype=np.uint8)
        rad = _rng_float(rng, 0.30, 0.75)
        bubble = rounded_rectangle(bubble, (xmin, ymin), (xmax, ymax), radius=rad, color=fill_rgba, thickness=-1)
        bubble = rounded_rectangle(bubble, (xmin, ymin), (xmax, ymax), radius=rad, color=contour_rgba, thickness=th)
        if _rng_bool(rng, 0.72):
            bubble = _elastic_warp_bgra(bubble, float(_rng_int(rng, 14, 34)), float(_rng_int(rng, 10, 14)))
    else:
        bubble = draw_bubble_shape_bgra(
            (h, w), (xmin, ymin, xmax, ymax), chosen_style, fill_rgba, contour_rgba, int(th), rng=rng
        )

    if _rng_bool(rng, 0.18):
        dots = _screentone(h, w)
        shade = 1.0 - _rng_float(rng, 0.12, 0.32) * dots
        bubble[:, :, :3] = (bubble[:, :, :3].astype(np.float32) * shade[:, :, None]).astype(np.uint8)

    if _rng_bool(rng, 0.25):
        ba = _rng_float(rng, 0.72, 0.90)
        bubble[:, :, 3] = (bubble[:, :, 3].astype(np.float32) * ba).astype(np.uint8)

    out = blend(bubble, bg)
    out = blend(padded, out)
    return _to_bgr(out), ink_box, chosen_style


def _prepare_paper_mono_column(line_img: np.ndarray, rng) -> np.ndarray:
    """Flatten one historical line scan into clean monochrome/fiber-blended manga print."""
    gray = _to_gray(line_img)
    norm = _flatten_paper_illumination(gray)
    bg_l = float(np.percentile(norm, 90))
    ink_l = float(np.percentile(norm, 3))
    spread = max(0.08, bg_l - ink_l)
    stretched = np.clip((norm - (ink_l + spread * 0.05)) / (spread * 0.92), 0.0, 1.0)
    gamma = _rng_float(rng, 0.65, 1.35)
    mono = np.clip(np.power(stretched, gamma) * 255.0, 0, 255).astype(np.uint8)

    blend_orig = _rng_float(rng, 0.10, 0.30)
    out_g = np.clip(mono.astype(np.float32) * (1.0 - blend_orig) + gray.astype(np.float32) * blend_orig, 0, 255)
    return out_g.astype(np.uint8)


def _render_paper_manga_style(
    line_imgs: Sequence[np.ndarray] | np.ndarray,
    rng,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Convert one or more historical scans into right-to-left monochrome manga print."""
    imgs = [line_imgs] if isinstance(line_imgs, np.ndarray) else list(line_imgs)
    cols_u8 = [_prepare_paper_mono_column(im, rng) for im in imgs]
    if len(cols_u8) == 1:
        out_g_u8 = cols_u8[0]
    else:
        med_w = float(np.median([c.shape[1] for c in cols_u8]))
        gap_px = max(2, round(med_w * _rng_float(rng, 0.04, 0.22)))
        align = _rng_choice(rng, ("top", "center"), p=[0.65, 0.35])
        bg_v = int(np.median([float(np.percentile(c, 88)) for c in cols_u8]))
        max_h = max(c.shape[0] for c in cols_u8)
        total_w = sum(c.shape[1] for c in cols_u8) + gap_px * (len(cols_u8) - 1)
        canvas = np.full((max_h, total_w), bg_v, dtype=np.uint8)
        draw_rules = _rng_bool(rng, 0.28)
        x_right = total_w
        for idx, col in enumerate(cols_u8):
            ch, cw = col.shape[:2]
            x0 = x_right - cw
            y0 = (max_h - ch) // 2 if align == "center" else 0
            canvas[y0 : y0 + ch, x0:x_right] = col
            if draw_rules and idx + 1 < len(cols_u8):
                rx = max(0, x0 - max(1, gap_px // 2))
                cv2.line(canvas, (rx, 4), (rx, max(4, max_h - 5)), _rng_int(rng, 35, 95), 1)
            x_right = x0 - gap_px
        out_g_u8 = canvas

    # Optional subtle halftone screentone / ordered dithering.
    if _rng_bool(rng, 0.40):
        out_g_u8 = apply_ordered_dither_bgr(out_g_u8, strength=_rng_float(rng, 0.18, 0.38))

    out = cv2.cvtColor(out_g_u8, cv2.COLOR_GRAY2BGR)
    if _rng_bool(rng, 0.30):
        # Light monochrome/warm-sepia manga print tint
        tint = _rng_choice(rng, ((225, 232, 240), (242, 238, 230), (218, 224, 228)))
        out = np.clip(out.astype(np.float32) * (np.array(tint, dtype=np.float32) / 242.0), 0, 255).astype(np.uint8)

    mt, mb, ml, mr = _tight_margins(rng, min_px=4, max_px=14)
    med = tuple(int(np.percentile(out[:, :, c], 88)) for c in range(3))
    out = cv2.copyMakeBorder(out, mt, mb, ml, mr, cv2.BORDER_CONSTANT, value=med)
    h, w = out.shape[:2]
    ink_box = (ml, mt, w - mr, h - mb)

    if _rng_bool(rng, 0.45):
        out = draw_frame_border_bgr(out, rng=rng)
    if _rng_bool(rng, 0.35):
        out = apply_gutter_shadow_bgr(out, rng=rng)
    if _rng_bool(rng, 0.30):
        out = apply_fold_crease_bgr(out, rng=rng)
    if _rng_bool(rng, 0.35):
        out = apply_dust_and_scratches_bgr(out, density=_rng_float(rng, 0.25, 0.65), rng=rng)
    if _rng_bool(rng, 0.25):
        out = draw_panel_gutter_bgr(out, rng=rng)
    return out, ink_box


def _extract_stacked_ink_bgra(
    line_imgs: Sequence[np.ndarray],
    *,
    rng,
    ink_color: tuple[int, int, int] = (12, 12, 12),
    gamma: float | None = None,
    ink_weight: str | None = None,
    halo_px: int = 0,
    halo_color: tuple[int, int, int] = (255, 255, 255),
    glow_blur: float = 0.0,
    glow_color: tuple[int, int, int] = (255, 255, 255),
    glow_alpha: float = 0.0,
    pad: int = 0,
    preserve_tone: bool = False,
    gap_ratio: float | None = None,
    align_mode: str = "auto",
) -> tuple[np.ndarray, float]:
    """Extract & stack 1+ vertical line scans RTL, then apply shared halo/glow/ink."""
    alphas: list[np.ndarray] = []
    covs: list[float] = []
    for im in line_imgs:
        gray = _to_gray(im)
        norm = _flatten_paper_illumination(gray)
        alpha, cov = _estimate_ink_alpha(norm, rng=rng, gamma=gamma, ink_weight=ink_weight)
        if cov <= 0.002 or cov >= 0.85:
            return np.zeros((1, 1, 4), dtype=np.uint8), 0.0
        alphas.append(alpha)
        covs.append(cov)

    unified = stack_historical_alpha_columns(alphas, rng=rng, gap_ratio=gap_ratio, align_mode=align_mode)
    layer = _render_alpha_to_bgra(
        unified,
        ink_color=ink_color,
        halo_px=halo_px,
        halo_color=halo_color,
        glow_blur=glow_blur,
        glow_color=glow_color,
        glow_alpha=glow_alpha,
        pad=pad,
        preserve_tone=preserve_tone,
    )
    return layer, float(np.mean(covs))


def stylize_historical_lines_bgr(
    raw_imgs: Sequence[np.ndarray],
    *,
    source_kinds: Sequence[str],
    texts: Sequence[str],
    renderer=None,
    rng=None,
    mode: str | None = None,
    bbox_widths: Sequence[int | None] | None = None,
    bbox_heights: Sequence[int | None] | None = None,
    gap_ratio: float | None = None,
    align_mode: str = "auto",
    lowres_prob: float = 0.26,
    allow_postprocess: bool = True,
) -> tuple[np.ndarray, dict] | None:
    """Transform 1 or more historical vertical line scans into a manga OCR crop.

    When multiple lines are passed, they are stacked side-by-side **right-to-left**
    so ``transcription == "".join(clean_historical_text(t) for t in texts)``
    matches standard Japanese vertical reading order.  Shared manga effects
    (bubble, narration box, halo, glow, speedlines, color wash, dark panel,
    monochrome paper, warps) wrap the entire multi-column block together.
    """
    rng = rng if rng is not None else np.random.default_rng()
    if not raw_imgs or not (len(raw_imgs) == len(source_kinds) == len(texts)):
        return None

    cleaned_texts: list[str] = []
    oriented_imgs: list[np.ndarray] = []
    for i, (raw_img, kind, txt) in enumerate(zip(raw_imgs, source_kinds, texts)):
        ct = clean_historical_text(txt)
        if not ct:
            return None
        bw = bbox_widths[i] if bbox_widths is not None else None
        bh = bbox_heights[i] if bbox_heights is not None else None
        oriented = orient_historical_line(raw_img, source_kind=kind, bbox_width=bw, bbox_height=bh)
        if oriented is None:
            return None
        cleaned_texts.append(ct)
        oriented_imgs.append(oriented)

    n_lines = len(oriented_imgs)
    if mode is None:
        names = [m for m, _ in DEFAULT_HISTORICAL_MIX]
        weights = [w for _, w in DEFAULT_HISTORICAL_MIX]
        chosen_mode = _rng_choice(rng, names, p=weights)
    else:
        chosen_mode = mode

    # Keep stacked multi-column blocks harmoniously sized like real manga bubbles/boxes.
    if n_lines > 1:
        if chosen_mode == "hist_sfx_style":
            target_w = _rng_int(rng, 44, 86)
        elif chosen_mode == "hist_bubble_v":
            target_w = _rng_int(rng, 34, 68)
        else:
            target_w = _rng_int(rng, 36, 74)
    elif chosen_mode == "hist_sfx_style":
        target_w = _rng_int(rng, 52, 118)
    elif chosen_mode == "hist_bubble_v":
        target_w = _rng_int(rng, 38, 86)
    elif chosen_mode == "hist_dark_dramatic":
        target_w = _rng_int(rng, 42, 98)
    elif chosen_mode == "hist_paper_manga":
        target_w = _rng_int(rng, 44, 108)
    else:
        target_w = _rng_int(rng, 38, 96)

    max_h = 1150 if n_lines > 1 else 1400
    line_imgs = [
        resize_historical_line(im, target_width=target_w, max_height=max_h, min_width=24)
        for im in oriented_imgs
    ]
    ref_w = round(float(np.median([im.shape[1] for im in line_imgs])))
    ink_weight = _rng_choice(rng, (None, None, None, "bleed", "thin"))
    applied: dict[str, Any] = {"mode": chosen_mode, "n_lines": n_lines}

    if chosen_mode == "hist_bubble_v":
        ink_col = _rng_choice(rng, _DARK_INK_BGR)
        bgra, cov = _extract_stacked_ink_bgra(
            line_imgs,
            rng=rng,
            ink_color=ink_col,
            ink_weight=ink_weight,
            pad=4,
            preserve_tone=_rng_bool(rng, 0.35),
            gap_ratio=gap_ratio,
            align_mode=align_mode,
        )
        if cov <= 0.0:
            return None
        out, ink_box, b_style = _render_bubble_composite(renderer, bgra, rng)
        applied["bubble_style"] = b_style
        if _rng_bool(rng, 0.16):
            out = apply_gutter_shadow_bgr(out, strength=_rng_float(rng, 0.08, 0.22), rng=rng)
            applied["gutter_shadow"] = True

    elif chosen_mode == "hist_narration":
        dark_box = _rng_bool(rng, 0.22)
        ink_col = _rng_choice(rng, _LIGHT_INK_BGR[:3]) if dark_box else _rng_choice(rng, _DARK_INK_BGR)
        bg_col = _rng_choice(rng, _DARK_BG_BGR[:3]) if dark_box else _rng_choice(rng, _PAPER_OFFWHITES_BGR)
        bgra, cov = _extract_stacked_ink_bgra(
            line_imgs,
            rng=rng,
            ink_color=ink_col,
            ink_weight=ink_weight,
            pad=0,
            preserve_tone=_rng_bool(rng, 0.25),
            gap_ratio=gap_ratio,
            align_mode=align_mode,
        )
        if cov <= 0.0:
            return None
        mt, mb, ml, mr = _tight_margins(rng, min_px=5, max_px=16)
        h, w = bgra.shape[:2]
        padded = np.pad(bgra, ((mt, mb), (ml, mr), (0, 0)), mode="constant", constant_values=0)
        bg = np.full((h + mt + mb, w + ml + mr, 3), bg_col, dtype=np.uint8)
        ink_box = (ml, mt, ml + w, mt + h)
        if not dark_box and _rng_bool(rng, 0.22):
            bg = apply_backpage_bleed_bgr(bg, strength=_rng_float(rng, 0.05, 0.14), rng=rng)
            applied["backpage_bleed"] = True
        if _rng_bool(rng, 0.42):
            bcol = (232, 232, 232) if dark_box else (_rng_int(rng, 5, 42),) * 3
            bth = _rng_choice(rng, (1, 2, 2, 3))
            bx0 = max(1, int(ml * _rng_float(rng, 0.2, 0.55)))
            by0 = max(1, int(mt * _rng_float(rng, 0.2, 0.55)))
            bx1 = min(bg.shape[1] - 2, bg.shape[1] - max(1, int(mr * _rng_float(rng, 0.2, 0.55))))
            by1 = min(bg.shape[0] - 2, bg.shape[0] - max(1, int(mb * _rng_float(rng, 0.2, 0.55))))
            if bx1 > bx0 + 8 and by1 > by0 + 8:
                cv2.rectangle(bg, (bx0, by0), (bx1, by1), bcol, bth)
                applied["box_border"] = True
        out = blend(padded, bg)
        if _rng_bool(rng, 0.22):
            nb_style = _rng_choice(rng, ("underline", "double_rule"))
            out = draw_narration_bar_bgr(out, vertical=True, ink_box=ink_box, style=nb_style, rng=rng)
            applied["narration_bar"] = nb_style
        applied["dark_box"] = dark_box

    elif chosen_mode == "hist_flat_halo":
        light_ink = _rng_bool(rng, 0.22)
        ink_col = _rng_choice(rng, _LIGHT_INK_BGR[:3]) if light_ink else _rng_choice(rng, _DARK_INK_BGR)
        halo_col = (12, 12, 12) if light_ink else (255, 255, 255)
        halo_px = max(2, round(ref_w * _rng_float(rng, 0.055, 0.11)))
        use_glow = _rng_bool(rng, 0.35)
        bgra, cov = _extract_stacked_ink_bgra(
            line_imgs,
            rng=rng,
            ink_color=ink_col,
            ink_weight=ink_weight,
            halo_px=halo_px,
            halo_color=halo_col,
            glow_blur=_rng_float(rng, 2.5, 5.5) if use_glow else 0.0,
            glow_color=halo_col,
            glow_alpha=_rng_float(rng, 0.50, 0.85) if use_glow else 0.0,
            pad=10,
            preserve_tone=_rng_bool(rng, 0.30),
            gap_ratio=gap_ratio,
            align_mode=align_mode,
        )
        if cov <= 0.0:
            return None
        bg = _sample_manga_bg(renderer, bgra.shape[0], bgra.shape[1], rng, dark=light_ink)
        out = blend(bgra, bg)
        applied["halo_px"] = halo_px

    elif chosen_mode == "hist_sfx_style":
        ink_col = _rng_choice(rng, _SFX_INK_BGR)
        ink_lum = 0.114 * ink_col[0] + 0.587 * ink_col[1] + 0.299 * ink_col[2]
        halo_col = (255, 255, 255) if ink_lum < 140.0 else (15, 15, 15)
        halo_px = max(2, round(ref_w * _rng_float(rng, 0.06, 0.13)))
        bgra, cov = _extract_stacked_ink_bgra(
            line_imgs,
            rng=rng,
            ink_color=ink_col,
            gamma=_rng_float(rng, 0.52, 0.82),
            ink_weight="bleed" if _rng_bool(rng, 0.35) else ink_weight,
            halo_px=halo_px,
            halo_color=halo_col,
            glow_blur=_rng_float(rng, 3.0, 7.0) if _rng_bool(rng, 0.55) else 0.0,
            glow_color=halo_col,
            glow_alpha=_rng_float(rng, 0.55, 0.90),
            pad=12,
            preserve_tone=False,
            gap_ratio=gap_ratio,
            align_mode=align_mode,
        )
        if cov <= 0.0:
            return None
        bg = _sample_manga_bg(renderer, bgra.shape[0], bgra.shape[1], rng, dark=False)
        if _rng_bool(rng, 0.45):
            tint_name = _rng_choice(rng, _COLOR_WASH_NAMES, p=_COLOR_WASH_P)
            bg = apply_color_tint_bgr(bg, tint_name, strength=_rng_float(rng, 0.38, 0.78), rng=rng)
            applied["color_tint"] = tint_name
        out = blend(bgra, bg)
        if _rng_bool(rng, 0.50):
            tilt = _rng_float(rng, 2.0, 11.0) * (1.0 if _rng_bool(rng, 0.5) else -1.0)
            out, warp_applied = apply_hard_warps_bgr(
                out,
                {
                    "block_rotate": tilt,
                    "perspective": _rng_float(rng, 0.04, 0.12) if _rng_bool(rng, 0.55) else False,
                    "warp_curve": _rng_float(rng, 0.03, 0.07) if _rng_bool(rng, 0.30) else False,
                    "gutter_shadow": False,
                    "motion_blur": False,
                    "moire": False,
                    "fold_crease": False,
                    "scanner_dust": False,
                    "photocopy": False,
                },
                is_clean=True,
                rng=rng,
            )
            applied.update(warp_applied)

    elif chosen_mode == "hist_dark_dramatic":
        ink_col = _rng_choice(rng, _LIGHT_INK_BGR)
        use_glow = _rng_bool(rng, 0.60)
        bgra, cov = _extract_stacked_ink_bgra(
            line_imgs,
            rng=rng,
            ink_color=ink_col,
            gamma=_rng_float(rng, 0.55, 0.88),
            ink_weight=ink_weight,
            halo_px=0 if _rng_bool(rng, 0.70) else max(1, ref_w // 28),
            halo_color=(18, 18, 22),
            glow_blur=_rng_float(rng, 2.5, 6.5) if use_glow else 0.0,
            glow_color=ink_col if _rng_bool(rng, 0.65) else (180, 180, 220),
            glow_alpha=_rng_float(rng, 0.25, 0.62) if use_glow else 0.0,
            pad=8,
            preserve_tone=_rng_bool(rng, 0.30),
            gap_ratio=gap_ratio,
            align_mode=align_mode,
        )
        if cov <= 0.0:
            return None
        bg = _sample_manga_bg(renderer, bgra.shape[0], bgra.shape[1], rng, dark=True)
        out = blend(bgra, bg)
        if _rng_bool(rng, 0.30):
            out = apply_gutter_shadow_bgr(out, strength=_rng_float(rng, 0.12, 0.30), rng=rng)

    elif chosen_mode == "hist_paper_manga":
        out, _ = _render_paper_manga_style(line_imgs, rng)

    else:  # hist_scan_warped
        sub = _rng_choice(rng, ("bubble", "narration", "flat"))
        ink_col = _rng_choice(rng, _DARK_INK_BGR)
        if sub == "bubble":
            bgra, cov = _extract_stacked_ink_bgra(
                line_imgs, rng=rng, ink_color=ink_col, ink_weight=ink_weight, pad=4, gap_ratio=gap_ratio, align_mode=align_mode
            )
            if cov <= 0.0:
                return None
            out, ink_box, b_style = _render_bubble_composite(renderer, bgra, rng)
            draw_bub = True
            applied["bubble_style"] = b_style
        elif sub == "narration":
            bgra, cov = _extract_stacked_ink_bgra(
                line_imgs, rng=rng, ink_color=ink_col, ink_weight=ink_weight, pad=0, gap_ratio=gap_ratio, align_mode=align_mode
            )
            if cov <= 0.0:
                return None
            mt, mb, ml, mr = _tight_margins(rng, min_px=6, max_px=16)
            h, w = bgra.shape[:2]
            padded = np.pad(bgra, ((mt, mb), (ml, mr), (0, 0)), mode="constant", constant_values=0)
            bg = np.full((h + mt + mb, w + ml + mr, 3), _rng_choice(rng, _PAPER_OFFWHITES_BGR), dtype=np.uint8)
            out = blend(padded, bg)
            ink_box = (ml, mt, ml + w, mt + h)
            draw_bub = False
        else:
            halo_px = max(2, round(ref_w * _rng_float(rng, 0.05, 0.10)))
            bgra, cov = _extract_stacked_ink_bgra(
                line_imgs,
                rng=rng,
                ink_color=ink_col,
                ink_weight=ink_weight,
                halo_px=halo_px,
                pad=6,
                gap_ratio=gap_ratio,
                align_mode=align_mode,
            )
            if cov <= 0.0:
                return None
            bg = _sample_manga_bg(renderer, bgra.shape[0], bgra.shape[1], rng, dark=False)
            out = blend(bgra, bg)
            ink_box = (halo_px + 6, halo_px + 6, bgra.shape[1] - halo_px - 6, bgra.shape[0] - halo_px - 6)
            draw_bub = False

        out, warp_applied = apply_hard_warps_bgr(
            out,
            {
                "hard_warp": True,
                "hard_scan": True,
                "perspective": _rng_float(rng, 0.06, 0.16),
                "warp_curve": _rng_float(rng, 0.03, 0.09) if _rng_bool(rng, 0.45) else False,
                "spiky_border": draw_bub and _rng_bool(rng, 0.30),
                "panel_gutter": _rng_bool(rng, 0.28),
                "photocopy": _rng_bool(rng, 0.28),
                "motion_blur": 3 if _rng_bool(rng, 0.15) else False,
            },
            is_clean=False,
            draw_bubble=draw_bub,
            ink_box=ink_box,
            rng=rng,
        )
        applied.update(warp_applied)

    if allow_postprocess:
        out = apply_realistic_postprocess_bgr(
            out,
            rng,
            force_lowres=False,
            lowres_prob=float(lowres_prob),
            allow_border_sliver=_rng_bool(rng, 0.50),
            allow_chroma_fringe=_rng_bool(rng, 0.35),
            webp_prob=0.18,
            jpeg_prob=0.35,
        )

    out = _to_bgr(out)
    if min(out.shape[:2]) < 20:
        return None
    return out, {
        "mode": chosen_mode,
        "vertical": True,
        "n_lines": n_lines,
        "transcription": "".join(cleaned_texts),
        "applied_effects": applied,
        "source_kinds": list(source_kinds),
        "source_kind": source_kinds[0] if len(set(source_kinds)) == 1 else "mixed",
    }


def stylize_historical_line_bgr(
    raw_img: np.ndarray,
    *,
    source_kind: str,
    text: str,
    renderer=None,
    rng=None,
    mode: str | None = None,
    bbox_width: int | None = None,
    bbox_height: int | None = None,
    lowres_prob: float = 0.26,
    allow_postprocess: bool = True,
) -> tuple[np.ndarray, dict] | None:
    """Single-line wrapper around :func:`stylize_historical_lines_bgr`."""
    return stylize_historical_lines_bgr(
        [raw_img],
        source_kinds=[source_kind],
        texts=[text],
        renderer=renderer,
        rng=rng,
        mode=mode,
        bbox_widths=[bbox_width] if bbox_width is not None else None,
        bbox_heights=[bbox_height] if bbox_height is not None else None,
        lowres_prob=lowres_prob,
        allow_postprocess=allow_postprocess,
    )


# -----------------------------------------------------------------------------
# Dataset loaders (Kotomiya07 parquet shards + ybeach WebDataset line tars)
# -----------------------------------------------------------------------------
def _decode_image_bytes(raw: bytes | None) -> np.ndarray | None:
    if not raw:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def load_ybeach_line_records(
    cache_dir: Path,
    *,
    hf_dataset: str = DEFAULT_YBEACH_DATASET,
    hf_token: str | None = None,
    min_correlation: float = 0.80,
    min_text_len: int = 1,
    max_text_len: int = 120,
    seed: int = 0,
    tar_paths: Sequence[Path] | None = None,
) -> list[dict]:
    """Load vertical line records from ``ybeach/hi-ocr-dataset`` (``line`` config)."""
    if tar_paths is None:
        from huggingface_hub import HfApi, hf_hub_download

        yb_dir = cache_dir / "ybeach_line"
        yb_dir.mkdir(parents=True, exist_ok=True)
        api = HfApi(token=hf_token)
        files = sorted(f for f in api.list_repo_files(hf_dataset, repo_type="dataset") if f.startswith("line/") and f.endswith(".tar"))
        if not files:
            raise RuntimeError(f"No line/*.tar files found in {hf_dataset}")
        resolved: list[Path] = []
        for rel in files:
            print(f"Fetching {hf_dataset}:{rel}...", flush=True)
            local = hf_hub_download(
                repo_id=hf_dataset,
                repo_type="dataset",
                filename=rel,
                token=hf_token,
                local_dir=str(yb_dir),
            )
            resolved.append(Path(local))
        tar_paths = resolved

    records: list[dict] = []
    for tar_path in tar_paths:
        paired: dict[str, dict[str, bytes]] = {}
        with tarfile.open(tar_path, mode="r:*") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                if "." not in member.name:
                    continue
                stem, ext = member.name.rsplit(".", 1)
                ext = ext.lower()
                if ext not in ("png", "jpg", "jpeg", "json"):
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                paired.setdefault(stem, {})[ext] = fobj.read()

        for stem, parts in paired.items():
            img_bytes = parts.get("png") or parts.get("jpg") or parts.get("jpeg")
            meta_bytes = parts.get("json")
            if not img_bytes or not meta_bytes:
                continue
            try:
                meta = json.loads(meta_bytes.decode("utf-8"))
            except Exception:  # noqa: BLE001, S112
                continue
            text = clean_historical_text(meta.get("text"))
            if not text or not (min_text_len <= len(text) <= max_text_len):
                continue
            mc = meta.get("min_correlation")
            if mc is not None:
                try:
                    if float(mc) < float(min_correlation):
                        continue
                except (TypeError, ValueError):
                    pass
            records.append(
                {
                    "image_bytes": img_bytes,
                    "text": text,
                    "source_kind": "ybeach",
                    "source_tag": "historical_ybeach_line",
                    "source_id": str(meta.get("source_id") or stem),
                    "page_id": str(meta.get("source_id") or ""),
                    "license": str(meta.get("image_terms") or "CC BY 4.0 equivalent"),
                    "attribution": str(meta.get("attribution") or ""),
                    "bbox_width": None,
                    "bbox_height": None,
                }
            )

    py_rng = random.Random(int(seed) + 17)
    py_rng.shuffle(records)
    print(f"Loaded {len(records):,} valid ybeach vertical line records (min_corr>={min_correlation}).", flush=True)
    return records


def _iter_kotomiya_parquet_rows(
    parquet_path: Path,
    *,
    allowed_licenses: set[str] | None,
    min_text_len: int,
    max_text_len: int,
    shuffle_rng: random.Random,
) -> Iterator[dict]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet_path)
    available = set(pf.schema_arrow.names)
    wanted = [
        c
        for c in (
            "image",
            "text",
            "line_id",
            "license",
            "bbox_in_page_width",
            "bbox_in_page_height",
            "page_id",
            "title",
        )
        if c in available
    ]
    if "image" not in wanted or "text" not in wanted:
        raise KeyError(f"{parquet_path} missing image/text columns; found {sorted(available)}")

    row_group_indices = list(range(pf.num_row_groups))
    shuffle_rng.shuffle(row_group_indices)
    for rg_idx in row_group_indices:
        table = pf.read_row_group(rg_idx, columns=wanted)
        cols = {name: table[name].to_pylist() for name in wanted}
        n = len(cols["text"])
        order = list(range(n))
        shuffle_rng.shuffle(order)
        for i in order:
            lic = str(cols["license"][i] or "").strip() if "license" in cols else ""
            if allowed_licenses is not None and lic not in allowed_licenses:
                continue
            text = clean_historical_text(cols["text"][i])
            if not text or not (min_text_len <= len(text) <= max_text_len):
                continue
            bw = int(cols["bbox_in_page_width"][i]) if "bbox_in_page_width" in cols and cols["bbox_in_page_width"][i] is not None else None
            bh = int(cols["bbox_in_page_height"][i]) if "bbox_in_page_height" in cols and cols["bbox_in_page_height"][i] is not None else None
            if bw is not None and bh is not None and bw > 0 and bh > 0 and bh < bw:
                continue
            img_cell = cols["image"][i]
            if isinstance(img_cell, dict):
                img_bytes = img_cell.get("bytes")
                if not img_bytes and img_cell.get("path") and Path(img_cell["path"]).is_file():
                    img_bytes = Path(img_cell["path"]).read_bytes()
            elif isinstance(img_cell, (bytes, bytearray)):
                img_bytes = bytes(img_cell)
            else:
                continue
            if not img_bytes:
                continue
            lic_slug = re.sub(r"[^a-z0-9]+", "", lic.lower()) or "unknown"
            yield {
                "image_bytes": img_bytes,
                "text": text,
                "source_kind": "kotomiya",
                "source_tag": f"historical_kotomiya_{lic_slug}",
                "source_id": str(cols["line_id"][i]) if "line_id" in cols else f"{parquet_path.stem}_{rg_idx}_{i}",
                "page_id": str(cols["page_id"][i] or "") if "page_id" in cols else "",
                "license": lic,
                "attribution": str(cols["title"][i] or "") if "title" in cols else "",
                "bbox_width": bw,
                "bbox_height": bh,
            }


def iter_kotomiya_lines(
    cache_dir: Path,
    *,
    hf_dataset: str = DEFAULT_KOTOMIYA_DATASET,
    hf_split: str = "train",
    hf_token: str | None = None,
    allowed_licenses: Sequence[str] | None = DEFAULT_KOTOMIYA_LICENSES,
    max_shards: int | None = None,
    delete_after_read: bool = False,
    min_text_len: int = 1,
    max_text_len: int = 120,
    seed: int = 0,
    local_parquet_files: Sequence[Path] | None = None,
) -> Iterator[dict]:
    """Stream vertical line records shard-by-shard from ``Kotomiya07/premodern-japanese-books-line-ocr``."""
    allowed_set = set(allowed_licenses) if allowed_licenses else None
    py_rng = random.Random(int(seed))

    if local_parquet_files is not None:
        files = [Path(p) for p in local_parquet_files]
        py_rng.shuffle(files)
        if max_shards is not None and max_shards > 0:
            files = files[:max_shards]
        for pq_path in files:
            yield from _iter_kotomiya_parquet_rows(
                pq_path,
                allowed_licenses=allowed_set,
                min_text_len=min_text_len,
                max_text_len=max_text_len,
                shuffle_rng=py_rng,
            )
        return

    from huggingface_hub import HfApi, hf_hub_download

    kt_dir = cache_dir / "kotomiya"
    kt_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi(token=hf_token)
    prefix = f"data/{hf_split}-"
    shards = sorted(f for f in api.list_repo_files(hf_dataset, repo_type="dataset") if f.startswith(prefix) and f.endswith(".parquet"))
    if not shards:
        raise RuntimeError(f"No parquet shards matching {prefix}*.parquet in {hf_dataset}")
    py_rng.shuffle(shards)
    if max_shards is not None and max_shards > 0:
        shards = shards[:max_shards]

    print(
        f"Streaming Kotomiya07 split={hf_split!r}: {len(shards)} parquet shard(s) "
        f"(licenses={sorted(allowed_set) if allowed_set else 'ALL'})...",
        flush=True,
    )
    for rel in shards:
        print(f"Fetching {hf_dataset}:{rel}...", flush=True)
        local = Path(
            hf_hub_download(
                repo_id=hf_dataset,
                repo_type="dataset",
                filename=rel,
                token=hf_token,
                local_dir=str(kt_dir),
            )
        )
        try:
            yield from _iter_kotomiya_parquet_rows(
                local,
                allowed_licenses=allowed_set,
                min_text_len=min_text_len,
                max_text_len=max_text_len,
                shuffle_rng=py_rng,
            )
        finally:
            if delete_after_read and local.is_file():
                try:
                    local.unlink()
                except OSError:
                    pass


def _render_group_records(
    recs: Sequence[dict],
    *,
    idx: int,
    split: str,
    run_id: str,
    renderer,
    rng,
    mode: str | None,
    lowres_prob: float,
    jpeg_quality: int,
) -> dict | None:
    if not recs:
        return None
    raw_imgs: list[np.ndarray] = []
    source_kinds: list[str] = []
    texts: list[str] = []
    bws: list[int | None] = []
    bhs: list[int | None] = []
    for rec in recs:
        raw = _decode_image_bytes(rec.get("image_bytes"))
        if raw is None:
            return None
        raw_imgs.append(raw)
        source_kinds.append(rec["source_kind"])
        texts.append(rec["text"])
        bws.append(rec.get("bbox_width"))
        bhs.append(rec.get("bbox_height"))

    res = stylize_historical_lines_bgr(
        raw_imgs,
        source_kinds=source_kinds,
        texts=texts,
        renderer=renderer,
        rng=rng,
        mode=mode,
        bbox_widths=bws,
        bbox_heights=bhs,
        lowres_prob=lowres_prob,
    )
    if res is None:
        return None
    out_bgr, meta = res
    ok, enc = cv2.imencode(".jpg", out_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        return None
    image_id = f"{split}_{run_id}_{idx:07d}"
    tags = {r["source_tag"] for r in recs}
    base_tag = recs[0]["source_tag"] if len(tags) == 1 else "historical_mixed"
    stack_tag = f"_stack{len(recs)}" if len(recs) > 1 else ""
    attr: dict[str, Any] = {
        "image_id": image_id,
        "source_kind": meta["source_kind"],
        "source_id": recs[0].get("source_id", ""),
        "license": recs[0].get("license", ""),
        "attribution": recs[0].get("attribution", ""),
    }
    if len(recs) > 1:
        attr["sources"] = [
            {
                "source_kind": r["source_kind"],
                "source_id": r.get("source_id", ""),
                "license": r.get("license", ""),
                "attribution": r.get("attribution", ""),
            }
            for r in recs
        ]
    return {
        "image": {"bytes": enc.tobytes(), "path": f"{image_id}.jpg"},
        "image_id": image_id,
        "transcription": meta["transcription"],
        "language": "ja",
        "vertical": True,
        "source": f"{base_tag}{stack_tag}_{meta['mode']}",
        "_attribution": attr,
    }


def _render_single_record(
    rec: dict,
    *,
    idx: int,
    split: str,
    run_id: str,
    renderer,
    rng,
    mode: str | None,
    lowres_prob: float,
    jpeg_quality: int,
) -> dict | None:
    return _render_group_records(
        [rec],
        idx=idx,
        split=split,
        run_id=run_id,
        renderer=renderer,
        rng=rng,
        mode=mode,
        lowres_prob=lowres_prob,
        jpeg_quality=jpeg_quality,
    )


def run_historical_pipeline(
    *,
    edgecase_mode: str = "historical_all",
    repo_dir: Path | None = None,
    resolved_bg_dir: Path | None = None,
    cache_dir: Path,
    out_path: Path,
    hf_dataset: str,
    hf_token: str | None,
    split: str = "japanese_historical",
    run_id: str,
    n_images: int = 50_000,
    rows_per_shard: int = 20_000,
    seed: int = 0,
    jpeg_quality: int = 92,
    lowres_prob: float = 0.26,
    stack_prob: float = 0.42,
    max_stack_lines: int = 4,
    same_page_prob: float = 0.65,
    kotomiya_dataset: str = DEFAULT_KOTOMIYA_DATASET,
    kotomiya_split: str = "train",
    kotomiya_licenses: Sequence[str] | None = DEFAULT_KOTOMIYA_LICENSES,
    max_kotomiya_shards: int | None = None,
    delete_kotomiya_shards: bool = False,
    ybeach_dataset: str = DEFAULT_YBEACH_DATASET,
    ybeach_ratio: float = 0.15,
    ybeach_min_correlation: float = 0.80,
    local_kotomiya_parquets: Sequence[Path] | None = None,
    local_ybeach_tars: Sequence[Path] | None = None,
    override_previous: bool = True,
    override_scope: str = "split",
    delete_patterns: list[str] | tuple[str, ...] | str | None = None,
    preview_n: int = 12,
    skip_preview: bool = False,
    preview_only: bool = False,
    push_to_hub: bool = True,
    update_card: bool = True,
    run_script_fn=None,
) -> dict:
    """Generate and optionally upload the ``japanese_historical`` HF parquet split."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi
    from tqdm import tqdm

    mode_key = (edgecase_mode or "historical_all").strip().lower()
    if mode_key not in HISTORICAL_MODE_ALIASES:
        valid = ", ".join(("historical_all", *HISTORICAL_MODES))
        raise ValueError(f"Unknown historical mode={edgecase_mode!r}. Use {valid}.")
    fixed_mode = HISTORICAL_MODE_ALIASES[mode_key]

    renderer = None
    if resolved_bg_dir is not None and Path(resolved_bg_dir).is_dir():
        from manga_ocr_dev.synthetic_data_generator.renderer import Renderer
        from manga_ocr_dev.synthetic_data_generator.utils import get_background_df

        bg_df = get_background_df(Path(resolved_bg_dir))
        if len(bg_df) > 0:
            renderer = Renderer(background_df=bg_df, real_kana=False)
            print(f"Loaded {len(bg_df):,} manga background crops for historical compositing.", flush=True)

    ratio = float(np.clip(ybeach_ratio, 0.0, 1.0))
    ybeach_records: list[dict] = []
    if ratio > 0.0 or (local_kotomiya_parquets is not None and len(local_kotomiya_parquets) == 0):
        try:
            ybeach_records = load_ybeach_line_records(
                cache_dir,
                hf_dataset=ybeach_dataset,
                hf_token=hf_token,
                min_correlation=ybeach_min_correlation,
                seed=seed,
                tar_paths=local_ybeach_tars,
            )
        except Exception as exc:
            if ratio >= 1.0:
                raise
            print(f"WARNING: ybeach load failed ({exc}); continuing with Kotomiya07 only.", flush=True)

    kotomiya_iter: Iterator[dict] | None = None
    if ratio < 1.0 or not ybeach_records:
        kotomiya_iter = iter_kotomiya_lines(
            cache_dir,
            hf_dataset=kotomiya_dataset,
            hf_split=kotomiya_split,
            hf_token=hf_token,
            allowed_licenses=kotomiya_licenses,
            max_shards=max_kotomiya_shards,
            delete_after_read=delete_kotomiya_shards,
            seed=seed,
            local_parquet_files=local_kotomiya_parquets,
        )

    rng = np.random.default_rng(int(seed))
    yb_idx = 0
    s_prob = float(np.clip(stack_prob, 0.0, 1.0))
    max_k = max(1, int(max_stack_lines))
    same_p = float(np.clip(same_page_prob, 0.0, 1.0))
    pending_pool: list[dict] = []

    def _next_record() -> dict | None:
        nonlocal yb_idx, kotomiya_iter
        pick_yb = bool(ybeach_records) and (kotomiya_iter is None or _rng_bool(rng, ratio))
        if pick_yb:
            rec = ybeach_records[yb_idx % len(ybeach_records)]
            yb_idx += 1
            return rec
        if kotomiya_iter is not None:
            try:
                return next(kotomiya_iter)
            except StopIteration:
                kotomiya_iter = None
        if ybeach_records:
            rec = ybeach_records[yb_idx % len(ybeach_records)]
            yb_idx += 1
            return rec
        return None

    def _sample_stack_size() -> int:
        if max_k <= 1 or not _rng_bool(rng, s_prob):
            return 1
        choices = list(range(2, max_k + 1))
        raw_w = [0.55 if k == 2 else (0.30 if k == 3 else 0.15) for k in choices]
        probs = np.array(raw_w, dtype=np.float64)
        probs /= probs.sum()
        return int(_rng_choice(rng, choices, p=probs))

    def _next_group() -> list[dict] | None:
        if pending_pool:
            first = pending_pool.pop(0)
        else:
            first = _next_record()
        if first is None:
            return None
        target_k = _sample_stack_size()
        if target_k <= 1:
            return [first]
        group = [first]
        prefer_same_page = bool(first.get("page_id")) and _rng_bool(rng, same_p)
        # Fill a tiny lookahead pool so matching page_id/source_kind lines pair organically.
        while len(pending_pool) < 16:
            cand = _next_record()
            if cand is None:
                break
            pending_pool.append(cand)
        while len(group) < target_k:
            match_idx = -1
            if prefer_same_page:
                pid = first.get("page_id")
                for i, c in enumerate(pending_pool):
                    if c.get("page_id") == pid and c.get("source_kind") == first.get("source_kind"):
                        match_idx = i
                        break
            if match_idx < 0:
                for i, c in enumerate(pending_pool):
                    if c.get("source_kind") == first.get("source_kind"):
                        match_idx = i
                        break
            if match_idx < 0 and pending_pool:
                match_idx = 0
            if match_idx < 0:
                break
            group.append(pending_pool.pop(match_idx))
        return group

    out_path.mkdir(parents=True, exist_ok=True)
    preview_bytes = None
    preview_filename = None
    if preview_only or not skip_preview:
        prev_recs = []
        target_prev = max(2, preview_n)
        for i in range(target_prev * 4):
            group = _next_group()
            if not group:
                break
            m = fixed_mode if fixed_mode is not None else HISTORICAL_MODES[len(prev_recs) % len(HISTORICAL_MODES)]
            rendered = _render_group_records(
                group,
                idx=i,
                split=split,
                run_id=run_id,
                renderer=renderer,
                rng=rng,
                mode=m,
                lowres_prob=lowres_prob,
                jpeg_quality=jpeg_quality,
            )
            if rendered is not None:
                prev_recs.append(rendered)
                print(f"  [preview {len(prev_recs)-1}] {rendered['source']}: {rendered['transcription'][:40]!r}")
            if len(prev_recs) >= target_prev:
                break
        preview_png = out_path / f"preview-{run_id}.png"
        preview_bytes = _make_preview_png(prev_recs, preview_png)
        if preview_bytes is not None:
            preview_filename = preview_png.name
    if preview_only:
        return {
            "run_id": run_id,
            "split": split,
            "language": "ja",
            "edgecase_mode": mode_key,
            "preview_only": True,
            "preview_filename": preview_filename,
            "preview_bytes": preview_bytes,
        }

    data_dir = out_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    attr_path = out_path / f"attribution-{run_id}.jsonl"
    n_shards = (n_images + rows_per_shard - 1) // rows_per_shard
    global_idx = 0
    total_written = 0
    pbar = tqdm(total=n_images, desc="Historical Manga Split", unit="img")

    with attr_path.open("w", encoding="utf-8") as attr_f:
        for shard_idx in range(n_shards):
            shard_path = data_dir / f"{split}-append-{run_id}-{shard_idx:05d}.parquet"
            target_n = min(rows_per_shard, n_images - total_written)
            rows: list[dict] = []
            max_attempts = max(64, target_n * 5)
            attempts = 0
            while len(rows) < target_n and attempts < max_attempts:
                group = _next_group()
                if not group:
                    break
                attempts += 1
                rendered = _render_group_records(
                    group,
                    idx=global_idx,
                    split=split,
                    run_id=run_id,
                    renderer=renderer,
                    rng=rng,
                    mode=fixed_mode,
                    lowres_prob=lowres_prob,
                    jpeg_quality=jpeg_quality,
                )
                if rendered is None:
                    continue
                attr_f.write(json.dumps(rendered.pop("_attribution"), ensure_ascii=False) + "\n")
                rows.append(rendered)
                global_idx += 1
                pbar.update(1)
            if not rows:
                break
            _write_hf_parquet_shard(rows, shard_path)
            total_written += len(rows)
            print(f"Wrote {shard_path.name}: {len(rows):,} rows ({shard_path.stat().st_size / 1e6:.1f} MB)", flush=True)
            if total_written >= n_images:
                break
    pbar.close()

    if total_written == 0:
        raise RuntimeError("Historical pipeline generated 0 valid samples.")

    shards = sorted(data_dir.glob(f"{split}-append-{run_id}-*.parquet"))
    total_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in shards)
    total_size_mb = sum(p.stat().st_size for p in shards) / 1e6
    print(f"Validated {len(shards)} historical shard(s): {total_rows:,} rows, {total_size_mb:.1f} MB total.")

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
                f"Uploading {len(new_shards)} historical shard(s) ({rows_to_add:,} rows) to {hf_dataset} "
                f"(delete_patterns={resolved_deletes})..."
            )
            upload_kwargs = {
                "repo_id": hf_dataset,
                "repo_type": "dataset",
                "folder_path": str(data_dir),
                "path_in_repo": "data",
                "allow_patterns": [p.name for p in new_shards],
                "commit_message": f"Add {rows_to_add:,} historical Japanese manga-styled crops ({split}, {mode_key})",
            }
            if resolved_deletes:
                upload_kwargs["delete_patterns"] = resolved_deletes
            api.upload_folder(**upload_kwargs)

    if (
        push_to_hub
        and update_card
        and run_script_fn is not None
        and repo_dir is not None
        and (rows_to_add or (override_previous and override_scope == "split"))
    ):
        card_script = repo_dir / "tools" / "append_hayai_synth.py"
        is_full_replace = bool(override_previous and override_scope == "split" and not explicit_deletes)
        card_flag = "--set" if is_full_replace else "--add"
        card_val = total_rows if is_full_replace else rows_to_add
        card_cmd = ["update-card", "--repo-id", hf_dataset, card_flag, f"{split}={card_val}", "--token", hf_token]
        try:
            run_script_fn(card_script, card_cmd)
        except Exception as e:  # noqa: BLE001
            print(f"Dataset card update notice: {e}")

    return {
        "run_id": run_id,
        "split": split,
        "language": "ja",
        "edgecase_mode": mode_key,
        "shards_generated": len(shards),
        "total_rows": total_rows,
        "rows_uploaded": rows_to_add,
        "total_size_mb": round(total_size_mb, 2),
        "delete_patterns": resolved_deletes,
        "preview_filename": preview_filename,
        "preview_bytes": preview_bytes,
        "attribution_manifest": str(attr_path),
    }
