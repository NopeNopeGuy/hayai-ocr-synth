"""Extended manga OCR edge cases, hard negatives, and anthology crop layouts.

Inspired by real-world manga/doujin/webtoon OCR failure modes and the anthology
page synthesizer in ``manga-text-seg-synth``:

1. Emphasis-mark decor (bouten / 傍点) aligned to rendered glyph ops (non-GT).
2. Overlapping split bubbles & narration boxes.
3. Edge-bleed detector bbox slivers (screentone/hair/border, zero fake glyphs).
4. Heavy wet-ink bleed (filled counters) vs thin hairline dropout.
5. Underlined / highlighted / inverted-bar narration & anthology banners.
6. Low-contrast pastel color-on-color webtoon text + 4:2:0 chroma bleed.
7. Steeply rotated (±20–45° / ±90° / 180°) captions & margin notes.
8. Mixed vertical scripts (tate-chu-yoko numbers, dates, prices, Vol./No./P.).
9. Stronger abstract back-page ink bleed-through (non-glyph).
10. Hard negatives (``transcription == ""``): barcodes, QR codes, empty bubbles,
    heavy screentone/hair/speedlines, dotted leader grids, blank starbursts,
    panel gutters + scan noise.
11. Anthology OCR crops (``cover``, ``toc``, ``ad``, ``chapter_title``,
    ``character_guide``, ``afterword``, ``colophon``, ``preview``) built from
    corpus text + procedural numbers/dates (never hardcoded Japanese prose).
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import ImageDraw

ANTHOLOGY_TYPES: tuple[str, ...] = (
    "cover",
    "toc",
    "ad",
    "chapter_title",
    "character_guide",
    "afterword",
    "colophon",
    "preview",
)

HARD_NEGATIVE_TYPES: tuple[str, ...] = (
    "barcode",
    "qr_code",
    "empty_bubble",
    "screentone_hair",
    "dotted_leader_grid",
    "panel_gutter_noise",
    "burst_blank",
)

# High-contrast vibrant anthology palettes (BGR)
_ACCENT_BGR: tuple[tuple[int, int, int], ...] = (
    (45, 45, 225),   # crimson
    (20, 125, 245),  # orange
    (195, 70, 30),   # royal blue
    (165, 45, 175),  # magenta/violet
    (60, 165, 50),   # emerald
    (180, 140, 20),  # teal
    (35, 35, 45),    # charcoal
)
_PASTEL_BGR: tuple[tuple[int, int, int], ...] = (
    (242, 246, 255),
    (255, 244, 236),
    (240, 252, 244),
    (252, 240, 250),
    (238, 248, 252),
    (248, 248, 248),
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


def _bgr_luma(bgr: tuple[int, int, int]) -> float:
    return 0.114 * bgr[0] + 0.587 * bgr[1] + 0.299 * bgr[2]


# -----------------------------------------------------------------------------
# 1. Non-glyph bouten (傍点) emphasis-mark decor aligned to rendered glyph ops
# -----------------------------------------------------------------------------
def draw_bouten_decor_on_layer(
    layer,
    ops: list[dict],
    *,
    vertical: bool,
    font_size: int,
    fill_rgba: tuple[int, int, int, int] = (0, 0, 0, 255),
    prob: float = 0.55,
    rng=None,
) -> int:
    """Draw tiny sesame/circle/dot emphasis marks beside selected chars (never in GT!).

    Returns the number of marks drawn. Keeping these off ``ink_mask`` and out of GT
    teaches OCR models not to hallucinate extra ``・``, ``、``, or ``゛`` characters.
    """
    rng = rng if rng is not None else np.random
    draw = ImageDraw.Draw(layer)
    w, h = layer.size
    style = _rng_choice(rng, ("sesame", "dot", "circle"))
    r = max(2, round(font_size * _rng_float(rng, 0.065, 0.105)))
    offset = font_size * _rng_float(rng, 0.54, 0.66)
    drawn = 0

    for op in ops:
        if op.get("kind") != "char":
            continue
        ch = str(op.get("ch", ""))
        if not ch or ch.isspace() or ch in "、。！？!?…・「」『』（）()ー":
            continue
        if not _rng_bool(rng, prob):
            continue
        op_fill = op.get("fill", fill_rgba)
        if not isinstance(op_fill, tuple) or len(op_fill) != 4 or op_fill[3] == 0:
            op_fill = fill_rgba
        cx = float(op["cx"]) + (offset if vertical else 0.0)
        cy = float(op["cy"]) + (0.0 if vertical else -offset)
        if cx < r + 1 or cx >= w - r - 1 or cy < r + 1 or cy >= h - r - 1:
            continue
        if style == "dot":
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=op_fill)
        elif style == "circle":
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=op_fill, width=max(1, r // 2))
        else:
            # Tilted sesame teardrop polygon
            pts = [
                (cx + r * 0.4, cy - r * 1.35),
                (cx + r * 0.85, cy),
                (cx - r * 0.25, cy + r * 1.35),
                (cx - r * 0.85, cy + r * 0.2),
            ]
            draw.polygon(pts, fill=op_fill)
        drawn += 1
    return drawn


# -----------------------------------------------------------------------------
# 2. Extra image-level stress artifacts (zero fake text/glyphs)
# -----------------------------------------------------------------------------
def apply_edge_bleed_bgr(img: np.ndarray, *, rng=None) -> np.ndarray:
    """Add a thin blurred panel-border / dark-silhouette sliver along 1-2 outer edges."""
    rng = rng if rng is not None else np.random
    out = img.copy()
    h, w = out.shape[:2]
    is_gray = out.ndim == 2
    n_sides = _rng_int(rng, 1, 3)
    for _ in range(n_sides):
        side = _rng_int(rng, 0, 4)
        strip = max(3, min(10, round(min(h, w) * _rng_float(rng, 0.015, 0.045))))
        kind = _rng_choice(rng, ("dark", "stripes", "blur_edge"))
        if kind == "dark":
            v = _rng_int(rng, 10, 68)
            col = v if is_gray else (v, v, v)
            if side == 0:
                out[:strip, :] = col
            elif side == 1:
                out[h - strip :, :] = col
            elif side == 2:
                out[:, :strip] = col
            else:
                out[:, w - strip :] = col
        elif kind == "stripes":
            step = max(2, _rng_int(rng, 3, 6))
            v = _rng_int(rng, 15, 80)
            col = v if is_gray else (v, v, v)
            if side in (0, 1):
                y0 = 0 if side == 0 else h - strip
                for x in range(0, w, step * 2):
                    out[y0 : y0 + strip, x : min(w, x + step)] = col
            else:
                x0 = 0 if side == 2 else w - strip
                for y in range(0, h, step * 2):
                    out[y : min(h, y + step), x0 : x0 + strip] = col
        else:
            if side == 0:
                out[:strip, :] = cv2.GaussianBlur(out[:strip, :], (3, 3), 0)
            elif side == 1:
                out[h - strip :, :] = cv2.GaussianBlur(out[h - strip :, :], (3, 3), 0)
            elif side == 2:
                out[:, :strip] = cv2.GaussianBlur(out[:, :strip], (3, 3), 0)
            else:
                out[:, w - strip :] = cv2.GaussianBlur(out[:, w - strip :], (3, 3), 0)
    return out


def apply_ink_weight_stress_bgr(img: np.ndarray, mode: str = "auto", *, rng=None) -> np.ndarray:
    """Simulate wet-ink spread (filled kanji counters) or dried-out thin hairline strokes."""
    rng = rng if rng is not None else np.random
    chosen = mode if mode in ("bleed", "thin") else _rng_choice(rng, ("bleed", "thin"))
    # Detect whether background is bright (dark ink) or dark (light ink)
    is_dark_bg = float(np.median(img)) < 120.0
    k_sz = _rng_choice(rng, (2, 3)) if min(img.shape[:2]) >= 96 else 2
    kernel = np.ones((k_sz, k_sz), np.uint8)
    if chosen == "bleed":
        # Swell ink: erode dark-on-light, dilate light-on-dark
        return cv2.dilate(img, kernel, iterations=1) if is_dark_bg else cv2.erode(img, kernel, iterations=1)
    # Thin hairline dropout: shrink ink slightly + light blur/contrast bump
    thinned = cv2.erode(img, kernel, iterations=1) if is_dark_bg else cv2.dilate(img, kernel, iterations=1)
    return cv2.addWeighted(img, 0.35, thinned, 0.65, 0)


def apply_backpage_bleed_bgr(img: np.ndarray, strength: float | None = None, *, rng=None) -> np.ndarray:
    """Blend faint blurred non-glyph abstract stroke bands simulating thin-paper bleed-through."""
    rng = rng if rng is not None else np.random
    h, w = img.shape[:2]
    is_gray = img.ndim == 2
    s = float(np.clip(strength if strength is not None else _rng_float(rng, 0.06, 0.16), 0.02, 0.28))
    if float(np.median(img)) < 100.0:
        return img
    ghost = np.full((h, w), 255, dtype=np.uint8)
    n_cols = _rng_int(rng, 2, 7)
    for _ in range(n_cols):
        cx = _rng_int(rng, max(1, w // 12), max(2, w - w // 12))
        col_w = max(4, round(min(h, w) * _rng_float(rng, 0.03, 0.09)))
        y0 = _rng_int(rng, 0, max(1, h // 4))
        y1 = _rng_int(rng, min(h - 1, h // 2), h)
        # Abstract broken dashes/blocks (never real glyphs)
        y = y0
        while y < y1:
            seg = _rng_int(rng, 6, max(7, col_w * 2))
            gap = _rng_int(rng, 3, max(4, col_w))
            x0 = max(0, cx - col_w // 2 + _rng_int(rng, -2, 3))
            x1 = min(w, x0 + col_w)
            cv2.rectangle(ghost, (x0, y), (x1, min(y1, y + seg)), _rng_int(rng, 20, 95), -1)
            y += seg + gap
    k = max(5, (min(h, w) // 40) | 1)
    ghost = cv2.GaussianBlur(ghost, (k, k), 0).astype(np.float32)
    if not is_gray:
        ghost = ghost[..., None]
    out = img.astype(np.float32) * (1.0 - s) + ghost * s
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_chroma_bleed_bgr(img: np.ndarray, *, rng=None) -> np.ndarray:
    """Simulate aggressive 4:2:0 chroma subsampling + WebP-like ringing on color webtoon crops."""
    if img.ndim != 3 or img.shape[2] != 3:
        return img
    rng = rng if rng is not None else np.random
    h, w = img.shape[:2]
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    scale = _rng_choice(rng, (2, 3, 4))
    sw, sh = max(2, w // scale), max(2, h // scale)
    for ch in (1, 2):
        sub = cv2.resize(ycrcb[:, :, ch], (sw, sh), interpolation=cv2.INTER_AREA)
        ycrcb[:, :, ch] = cv2.resize(sub, (w, h), interpolation=cv2.INTER_LINEAR)
    out = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), _rng_int(rng, 32, 62)])
    if ok:
        decoded = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        if decoded is not None:
            return decoded
    return out


def draw_narration_bar_bgr(
    img: np.ndarray,
    *,
    vertical: bool,
    ink_box=None,
    style: str = "underline",
    rng=None,
) -> np.ndarray:
    """Draw non-glyph emphasis rules (underline, double-rule, or framed highlight bar) beside text."""
    rng = rng if rng is not None else np.random
    out = img.copy()
    h, w = out.shape[:2]
    is_gray = out.ndim == 2
    x0, y0, x1, y1 = (int(v) for v in ink_box) if ink_box is not None else (6, 6, w - 6, h - 6)
    is_dark_bg = float(np.median(out)) < 120.0
    col = (235 if is_dark_bg else 20) if is_gray else ((235, 235, 235) if is_dark_bg else (20, 20, 20))
    if not is_gray and _rng_bool(rng, 0.35):
        col = _rng_choice(rng, _ACCENT_BGR)
    th = max(2, round(min(h, w) * _rng_float(rng, 0.010, 0.024)))
    if style == "double_rule":
        if vertical:
            lx = min(w - 2, x1 + max(2, th))
            cv2.line(out, (lx, max(2, y0)), (lx, min(h - 3, y1)), col, th)
            lx2 = min(w - 2, lx + th * 2 + 1)
            cv2.line(out, (lx2, max(2, y0)), (lx2, min(h - 3, y1)), col, max(1, th - 1))
        else:
            ly = min(h - 2, y1 + max(2, th))
            cv2.line(out, (max(2, x0), ly), (min(w - 3, x1), ly), col, th)
            ly2 = min(h - 2, ly + th * 2 + 1)
            cv2.line(out, (max(2, x0), ly2), (min(w - 3, x1), ly2), col, max(1, th - 1))
    else:
        if vertical:
            lx = min(w - 2, x1 + max(2, th))
            cv2.line(out, (lx, max(2, y0)), (lx, min(h - 3, y1)), col, th)
        else:
            ly = min(h - 2, y1 + max(2, th))
            cv2.line(out, (max(2, x0), ly), (min(w - 3, x1), ly), col, th)
    return out


def draw_split_subbubble_bgr(img: np.ndarray, *, ink_box=None, rng=None) -> np.ndarray:
    """Draw a blank overlapping secondary speech-bubble / caption corner outside ``ink_box``."""
    rng = rng if rng is not None else np.random
    out = img.copy()
    h, w = out.shape[:2]
    is_gray = out.ndim == 2
    pad_add = max(18, round(min(h, w) * _rng_float(rng, 0.08, 0.14)))
    side = _rng_int(rng, 0, 4)
    bg_val = 250 if is_gray else (250, 250, 250)
    line_col = 20 if is_gray else (20, 20, 20)
    pt = pb = pl = pr = 0
    if side == 0:
        pt = pad_add
    elif side == 1:
        pb = pad_add
    elif side == 2:
        pl = pad_add
    else:
        pr = pad_add
    out = cv2.copyMakeBorder(out, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=bg_val)
    nh, nw = out.shape[:2]
    th = max(2, round(min(nh, nw) * 0.012))
    bx0, by0, bx1, by1 = (
        (ink_box[0] + pl, ink_box[1] + pt, ink_box[2] + pl, ink_box[3] + pt)
        if ink_box is not None
        else (pl + 4, pt + 4, nw - pr - 4, nh - pb - 4)
    )
    # Draw secondary overlapping bubble arc tucked strictly into the newly padded margin
    if _rng_bool(rng, 0.55):
        if side == 0:
            cv2.ellipse(out, (nw // 2, 0), (nw // 3, max(8, pt - 3)), 0, 0, 180, bg_val, -1)
            cv2.ellipse(out, (nw // 2, 0), (nw // 3, max(8, pt - 3)), 0, 0, 180, line_col, th, cv2.LINE_AA)
        elif side == 1:
            cv2.ellipse(out, (nw // 2, nh - 1), (nw // 3, max(8, pb - 3)), 0, 180, 360, bg_val, -1)
            cv2.ellipse(out, (nw // 2, nh - 1), (nw // 3, max(8, pb - 3)), 0, 180, 360, line_col, th, cv2.LINE_AA)
        elif side == 2:
            cv2.ellipse(out, (0, nh // 2), (max(8, pl - 3), nh // 3), 0, -90, 90, bg_val, -1)
            cv2.ellipse(out, (0, nh // 2), (max(8, pl - 3), nh // 3), 0, -90, 90, line_col, th, cv2.LINE_AA)
        else:
            cv2.ellipse(out, (nw - 1, nh // 2), (max(8, pr - 3), nh // 3), 0, 90, 270, bg_val, -1)
            cv2.ellipse(out, (nw - 1, nh // 2), (max(8, pr - 3), nh // 3), 0, 90, 270, line_col, th, cv2.LINE_AA)
    else:
        # Overlapping rectangular narration corner frame touching margin
        rx0 = 2 if side == 2 else (nw - pr + 2 if side == 3 else 4)
        rx1 = max(rx0 + 6, pl - 2) if side == 2 else (nw - 2 if side == 3 else nw - 4)
        ry0 = 2 if side == 0 else (nh - pb + 2 if side == 1 else 4)
        ry1 = max(ry0 + 6, pt - 2) if side == 0 else (nh - 2 if side == 1 else nh - 4)
        cv2.rectangle(out, (rx0, ry0), (rx1, ry1), bg_val, -1)
        cv2.rectangle(out, (rx0, ry0), (rx1, ry1), line_col, th)
    # Restore ink_box interior untouched just in case
    if ink_box is not None:
        out[by0:by1, bx0:bx1] = img[ink_box[1] : ink_box[3], ink_box[0] : ink_box[2]]
    return out


# -----------------------------------------------------------------------------
# 3. Hard Negatives (zero glyphs -> transcription == "")
# -----------------------------------------------------------------------------
def _draw_barcode(canvas: np.ndarray, x0: int, y0: int, bw: int, bh: int, rng) -> None:
    """Draw a realistic unlabeled ISBN/JAN barcode graphic (no digits)."""
    h, w = canvas.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x0 + bw), min(h, y0 + bh)
    if x1 - x0 < 28 or y1 - y0 < 16:
        return
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (252, 252, 252), -1)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (40, 40, 40), 1)
    px, py = max(4, (x1 - x0) // 14), max(3, (y1 - y0) // 7)
    bx0, bx1, by0, by1 = x0 + px, x1 - px, y0 + py, y1 - py
    cur_x = bx0
    toggle = True
    while cur_x < bx1:
        nx = min(bx1, cur_x + _rng_int(rng, 1, 5))
        if toggle:
            canvas[by0:by1, cur_x:nx] = (18, 18, 18)
        toggle = not toggle
        cur_x = nx


def _draw_qr_code(canvas: np.ndarray, x0: int, y0: int, sz: int, rng) -> None:
    """Draw a realistic unlabeled QR code graphic with 3 finder patterns."""
    h, w = canvas.shape[:2]
    sz = max(28, min(sz, w - x0, h - y0))
    if sz < 28 or x0 < 0 or y0 < 0:
        return
    cv2.rectangle(canvas, (x0, y0), (x0 + sz, y0 + sz), (255, 255, 255), -1)
    grid_n = _rng_choice(rng, (15, 17, 21))
    grid = (rng.random((grid_n, grid_n)) > 0.48).astype(np.uint8)
    for fy, fx in ((0, 0), (0, grid_n - 5), (grid_n - 5, 0)):
        grid[fy : fy + 5, fx : fx + 5] = 1
        grid[fy + 1 : fy + 4, fx + 1 : fx + 4] = 0
        grid[fy + 2, fx + 2] = 1
    pad = max(3, sz // 10)
    inner = sz - 2 * pad
    if inner < 15:
        return
    qr_u8 = np.where(grid > 0, 18, 252).astype(np.uint8)
    qr_img = cv2.resize(qr_u8, (inner, inner), interpolation=cv2.INTER_NEAREST)
    canvas[y0 + pad : y0 + pad + inner, x0 + pad : x0 + pad + inner] = qr_img[:, :, None]
    cv2.rectangle(canvas, (x0, y0), (x0 + sz, y0 + sz), (35, 35, 35), 1)


def _draw_sunburst_bg(h: int, w: int, c1: tuple[int, int, int], c2: tuple[int, int, int], rng) -> np.ndarray:
    cx = _rng_float(rng, 0.25, 0.75) * w
    cy = _rng_float(rng, 0.25, 0.75) * h
    ys = (np.arange(h, dtype=np.float32) - cy)[:, None]
    xs = (np.arange(w, dtype=np.float32) - cx)[None, :]
    ang = np.arctan2(ys, xs)
    n_rays = _rng_choice(rng, (12, 16, 20, 24))
    stripes = (np.floor((ang + np.pi) / (2.0 * np.pi / n_rays)).astype(np.int32) & 1) == 0
    bg = np.empty((h, w, 3), dtype=np.uint8)
    bg[stripes] = c1
    bg[~stripes] = c2
    return bg


def _draw_dashed_rect(canvas, x0, y0, x1, y1, color=(30, 30, 30), dash=10, gap=6, thickness=2) -> None:
    for sx in range(x0, x1, dash + gap):
        ex = min(x1, sx + dash)
        cv2.line(canvas, (sx, y0), (ex, y0), color, thickness)
        cv2.line(canvas, (sx, y1), (ex, y1), color, thickness)
    for sy in range(y0, y1, dash + gap):
        ey = min(y1, sy + dash)
        cv2.line(canvas, (x0, sy), (x0, ey), color, thickness)
        cv2.line(canvas, (x1, sy), (x1, ey), color, thickness)


def build_hard_negative_sample(
    rng,
    *,
    kind: str | None = None,
    screentone_fn=None,
    hatch_fn=None,
    hard_manga_bg_fn=None,
    bubble_fn=None,
    warp_fn=None,
) -> tuple[np.ndarray, dict]:
    """Generate a non-text hard-negative crop (``transcription == ""``) to curb false-positive OCR."""
    chosen = kind if (kind in HARD_NEGATIVE_TYPES) else _rng_choice(rng, HARD_NEGATIVE_TYPES)
    w = _rng_int(rng, 128, 384)
    h = _rng_int(rng, 96, 360)
    is_color = _rng_bool(rng, 0.25)

    if chosen == "barcode":
        w = _rng_int(rng, 180, 360)
        h = _rng_int(rng, 72, 160)
        canvas = np.full((h, w, 3), _rng_int(rng, 236, 255), dtype=np.uint8)
        m = _rng_int(rng, 6, 18)
        _draw_barcode(canvas, m, m, w - 2 * m, h - 2 * m, rng)
    elif chosen == "qr_code":
        sz = _rng_int(rng, 112, 240)
        h = w = sz + _rng_int(rng, 16, 48)
        canvas = np.full((h, w, 3), _rng_int(rng, 236, 255), dtype=np.uint8)
        off = (w - sz) // 2
        _draw_qr_code(canvas, off, off, sz, rng)
    elif chosen == "empty_bubble":
        base = np.full((h, w, 3), _rng_int(rng, 165, 225), dtype=np.uint8)
        if hard_manga_bg_fn is not None:
            canvas = hard_manga_bg_fn(base)
        else:
            canvas = base
            for _ in range(_rng_int(rng, 5, 12)):
                p0 = (_rng_int(rng, 0, w), _rng_int(rng, 0, h))
                p1 = (_rng_int(rng, 0, w), _rng_int(rng, 0, h))
                cv2.line(canvas, p0, p1, (_rng_int(rng, 0, 50),) * 3, _rng_int(rng, 1, 5), cv2.LINE_AA)
        b_style = _rng_choice(rng, ("shout", "thought", "whisper", "tremble"))
        if bubble_fn is not None:
            box = (w // 10, h // 10, w - w // 10, h - h // 10)
            bub = bubble_fn((h, w), box, b_style, (252, 252, 252, 255), (15, 15, 15, 255), _rng_int(rng, 2, 4), rng=rng)
            a = bub[:, :, 3:4].astype(np.float32) / 255.0
            canvas = np.clip(canvas.astype(np.float32) * (1.0 - a) + bub[:, :, :3].astype(np.float32) * a, 0, 255)
            canvas = canvas.astype(np.uint8)
        else:
            cv2.ellipse(canvas, (w // 2, h // 2), (w // 3, h // 3), 0, 0, 360, (252, 252, 252), -1, cv2.LINE_AA)
            cv2.ellipse(canvas, (w // 2, h // 2), (w // 3, h // 3), 0, 0, 360, (15, 15, 15), 2, cv2.LINE_AA)
    elif chosen == "screentone_hair":
        base = np.full((h, w, 3), _rng_int(rng, 160, 235), dtype=np.uint8)
        if hard_manga_bg_fn is not None:
            canvas = hard_manga_bg_fn(base)
        else:
            canvas = base
            if screentone_fn is not None:
                dots = screentone_fn(h, w)
                canvas = np.clip(canvas.astype(np.float32) * (1.0 - 0.45 * dots)[..., None], 0, 255).astype(np.uint8)
            if hatch_fn is not None:
                ht = hatch_fn(h, w, strength=0.35)
                canvas = np.clip(canvas.astype(np.float32) * (1.0 - ht)[..., None], 0, 255).astype(np.uint8)
            for _ in range(_rng_int(rng, 6, 16)):
                p0 = (_rng_int(rng, 0, w), _rng_int(rng, 0, h))
                p1 = (_rng_int(rng, 0, w), _rng_int(rng, 0, h))
                cv2.line(canvas, p0, p1, (_rng_int(rng, 0, 40),) * 3, _rng_int(rng, 2, 7), cv2.LINE_AA)
    elif chosen == "dotted_leader_grid":
        paper = _rng_choice(rng, _PASTEL_BGR) if is_color else (_rng_int(rng, 240, 255),) * 3
        canvas = np.full((h, w, 3), paper, dtype=np.uint8)
        step = _rng_int(rng, 18, 34)
        col = tuple(max(0, c - _rng_int(rng, 30, 80)) for c in paper)
        if _rng_bool(rng, 0.5):
            for gx in range(step, w, step):
                cv2.line(canvas, (gx, 0), (gx, h), col, 1)
            for gy in range(step, h, step):
                cv2.line(canvas, (0, gy), (w, gy), col, 1)
        else:
            for gy in range(step, h, step):
                for gx in range(10, w - 10, _rng_int(rng, 7, 12)):
                    cv2.circle(canvas, (gx, gy), _rng_choice(rng, (1, 2)), (80, 80, 80), -1)
        _draw_dashed_rect(canvas, 8, 8, w - 9, h - 9, color=(35, 35, 35), dash=10, gap=6, thickness=2)
    elif chosen == "panel_gutter_noise":
        v = _rng_int(rng, 230, 255)
        canvas = np.full((h, w, 3), (v, v, v), dtype=np.uint8)
        # Bold panel divider cross + noise
        gx = _rng_int(rng, w // 4, 3 * w // 4)
        gy = _rng_int(rng, h // 4, 3 * h // 4)
        th = _rng_int(rng, 4, 14)
        cv2.line(canvas, (gx, 0), (gx, h), (18, 18, 18), th)
        cv2.line(canvas, (0, gy), (w, gy), (18, 18, 18), th)
        noise = np.empty((h, w), dtype=np.float32)
        cv2.randn(noise, 0.0, _rng_float(rng, 4.0, 12.0))
        canvas = np.clip(canvas.astype(np.float32) + noise[..., None], 0, 255).astype(np.uint8)
    else:  # burst_blank
        accent = _rng_choice(rng, _ACCENT_BGR) if is_color else (40, 40, 40)
        light = _rng_choice(rng, _PASTEL_BGR) if is_color else (242, 242, 242)
        canvas = _draw_sunburst_bg(h, w, light, tuple(max(0, c - 28) for c in light), rng)
        cx, cy = w // 2, h // 2
        rx, ry = w // 3, h // 3
        n_pts = 16
        pts = []
        for i in range(n_pts * 2):
            ang = math.pi * i / n_pts
            k = 1.0 if i % 2 == 0 else 0.72
            pts.append([int(cx + math.cos(ang) * rx * k), int(cy + math.sin(ang) * ry * k)])
        poly = np.array(pts, dtype=np.int32)
        cv2.fillPoly(canvas, [poly], accent)
        cv2.polylines(canvas, [poly], True, (255, 255, 255), 2, cv2.LINE_AA)

    if warp_fn is not None and _rng_bool(rng, 0.45):
        canvas = warp_fn(canvas, rng=rng)
    if not is_color:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    return canvas, {"source": f"hard_negative_{chosen}", "negative_kind": chosen, "vertical": False}


# -----------------------------------------------------------------------------
# 4. Anthology OCR crops & 9 suggested edge-case builders
# -----------------------------------------------------------------------------
def _clean_line_slice(rng, blocks: list[list[str]], *, max_chars: int = 18, max_lines: int = 4) -> list[str]:
    blk = list(blocks[_rng_int(rng, 0, len(blocks))])
    out: list[str] = []
    for ln in blk:
        s = str(ln).strip()
        if not s:
            continue
        while len(s) > max_chars and len(out) < max_lines:
            out.append(s[:max_chars])
            s = s[max_chars:]
        if s and len(out) < max_lines:
            out.append(s)
        if len(out) >= max_lines:
            break
    return out


def _assert_drawable(lines: list[str], font_path: str, is_drawable_fn, voicing_marks) -> None:
    if not lines:
        raise ValueError("empty lines")
    for ch in set("".join(lines)):
        if ch not in voicing_marks and not is_drawable_fn(font_path, ch):
            raise ValueError(f"font cannot draw {ch!r}")


def _procedural_meta_line(rng) -> str:
    """Generate procedural anthology metadata (dates, page numbers, volume/issue, prices)."""
    kind = _rng_choice(rng, ("page", "vol", "date", "price", "issue", "pct"))
    if kind == "page":
        return f"P.{_rng_int(rng, 1, 320):03d}"
    if kind == "vol":
        return f"Vol.{_rng_int(rng, 1, 24)}"
    if kind == "date":
        return f"{_rng_int(rng, 2018, 2028)}年{_rng_int(rng, 1, 13)}月{_rng_int(rng, 1, 29)}日"
    if kind == "price":
        return f"{_rng_choice(rng, (480, 520, 620, 680, 720, 880, 1200))}円"
    if kind == "issue":
        return f"No.{_rng_int(rng, 1, 99)}"
    return f"{_rng_int(rng, 10, 100)}%"


def build_anthology_crop_sample(
    rng,
    blocks: list[list[str]],
    font_path: str,
    is_drawable_fn,
    voicing_marks,
    *,
    anthology_type: str | None = None,
) -> tuple[list[str], dict]:
    """Build an anthology-style OCR crop (cover, toc, ad, chapter_title, character_guide, afterword, colophon, preview)."""
    a_type = anthology_type if anthology_type in ANTHOLOGY_TYPES else _rng_choice(rng, ANTHOLOGY_TYPES)
    accent = _rng_choice(rng, _ACCENT_BGR)
    pastel = _rng_choice(rng, _PASTEL_BGR)
    is_color = a_type not in ("colophon",) and _rng_bool(rng, 0.72)

    if a_type in ("toc", "colophon"):
        if a_type == "colophon":
            lines = [_procedural_meta_line(rng)]
            extra = _clean_line_slice(rng, blocks, max_chars=18, max_lines=_rng_int(rng, 1, 3))
            lines.extend(extra)
        else:
            n_rows = _rng_int(rng, 2, 5)
            lines = []
            for _ in range(n_rows):
                meta = _procedural_meta_line(rng)
                core = _clean_line_slice(rng, blocks, max_chars=14, max_lines=1)
                lines.append(f"{meta} {core[0]}" if core else meta)
        _assert_drawable(lines, font_path, is_drawable_fn, voicing_marks)
        bg_col = pastel if (a_type == "toc" and is_color) else (248, 248, 248)
        params = {
            "lang": "ja",
            "font_path": font_path,
            "font_size": _rng_int(rng, 26, 40),
            "vertical": False,
            "line_height": _rng_float(rng, 0.22, 0.45),
            "text_color": "black",
            "color_mode": "solid",
            "stroke_size": 0,
            "draw_bubble": False,
            "clean_bg": True,
            "clean_bg_color": bg_col,
            "clean_box_border": True,
            "narration_bar": "double_rule" if a_type == "colophon" else "underline",
            "hard_warp": _rng_bool(rng, 0.30),
            "scanner_dust": _rng_bool(rng, 0.35),
            "moire": _rng_bool(rng, 0.16),
            "anthology_type": a_type,
            "no_invert": True,
            "min_effective_font": 13.0,
        }
        return lines, params

    if a_type in ("cover", "ad"):
        lines = _clean_line_slice(rng, blocks, max_chars=_rng_int(rng, 8, 14), max_lines=_rng_int(rng, 1, 3))
        if _rng_bool(rng, 0.45):
            meta = _procedural_meta_line(rng)
            if all(is_drawable_fn(font_path, c) for c in meta):
                lines[0] = f"{meta} {lines[0]}" if len(lines[0]) < 12 else lines[0]
        _assert_drawable(lines, font_path, is_drawable_fn, voicing_marks)
        use_accent_bg = is_color and _rng_bool(rng, 0.65)
        if use_accent_bg:
            txt_col = "white"
            bg_col = accent
            st_col = "black"
            st_sz = _rng_choice(rng, (0, 2, 3))
        else:
            txt_col = f"#{accent[2]:02x}{accent[1]:02x}{accent[0]:02x}" if is_color else "black"
            bg_col = pastel if is_color else None
            st_col = "white"
            st_sz = _rng_choice(rng, (2, 3, 4))
        params = {
            "lang": "ja",
            "font_path": font_path,
            "font_size": _rng_int(rng, 40, 68),
            "vertical": _rng_bool(rng, 0.38 if a_type == "cover" else 0.25),
            "line_height": _rng_float(rng, 0.16, 0.36),
            "text_color": txt_col,
            "color_mode": "solid",
            "stroke_size": st_sz,
            "stroke_color": st_col,
            "draw_bubble": False,
            "clean_bg": use_accent_bg or _rng_bool(rng, 0.45),
            "clean_bg_color": bg_col,
            "clean_box_border": _rng_bool(rng, 0.55),
            "narration_bar": "underline" if _rng_bool(rng, 0.35) else None,
            "chroma_bleed": is_color and _rng_bool(rng, 0.40),
            "hard_warp": _rng_bool(rng, 0.42),
            "anthology_type": a_type,
            "no_invert": True,
        }
        return lines, params

    if a_type == "chapter_title":
        lines = _clean_line_slice(rng, blocks, max_chars=_rng_int(rng, 8, 16), max_lines=_rng_int(rng, 1, 3))
        _assert_drawable(lines, font_path, is_drawable_fn, voicing_marks)
        white_on_art = _rng_bool(rng, 0.55)
        params = {
            "lang": "ja",
            "font_path": font_path,
            "font_size": _rng_int(rng, 42, 72),
            "vertical": _rng_bool(rng, 0.72),
            "line_height": _rng_float(rng, 0.20, 0.42),
            "text_color": "white" if white_on_art else "black",
            "stroke_color": "black" if white_on_art else "white",
            "stroke_size": _rng_choice(rng, (3, 4, 5)),
            "color_mode": "solid",
            "draw_bubble": False,
            "clean_bg": False,
            "hard_manga_bg": True,
            "hard_warp": _rng_bool(rng, 0.40),
            "gutter_shadow": _rng_bool(rng, 0.38),
            "anthology_type": a_type,
            "no_invert": True,
        }
        return lines, params

    # character_guide / afterword / preview
    max_l = 6 if a_type == "afterword" else 4
    lines = _clean_line_slice(rng, blocks, max_chars=_rng_int(rng, 12, 22), max_lines=_rng_int(rng, 2, max_l))
    _assert_drawable(lines, font_path, is_drawable_fn, voicing_marks)
    params = {
        "lang": "ja",
        "font_path": font_path,
        "font_size": _rng_int(rng, 26, 40),
        "vertical": _rng_bool(rng, 0.28 if a_type != "afterword" else 0.18),
        "line_height": _rng_float(rng, 0.18, 0.40),
        "text_color": "black",
        "color_mode": "solid",
        "stroke_size": 0,
        "draw_bubble": False,
        "clean_bg": True,
        "clean_bg_color": pastel if is_color else None,
        "clean_box_border": True,
        "clean_bleedthrough": _rng_bool(rng, 0.28),
        "backpage_bleed": _rng_bool(rng, 0.28 if a_type == "afterword" else 0.12),
        "narration_bar": "underline" if (a_type == "preview" and _rng_bool(rng, 0.45)) else None,
        "hard_warp": _rng_bool(rng, 0.32),
        "fold_crease": _rng_bool(rng, 0.22),
        "anthology_type": a_type,
        "no_invert": True,
        "min_effective_font": 13.0,
    }
    return lines, params


def build_bouten_sample(rng, blocks, font_path, is_drawable_fn, voicing_marks) -> tuple[list[str], dict]:
    """Dialogue with non-glyph emphasis marks (傍点) tucked beside vertical/horizontal chars."""
    lines = _clean_line_slice(rng, blocks, max_chars=_rng_int(rng, 8, 14), max_lines=_rng_int(rng, 2, 5))
    _assert_drawable(lines, font_path, is_drawable_fn, voicing_marks)
    params = {
        "lang": "ja",
        "font_path": font_path,
        "font_size": _rng_int(rng, 32, 48),
        "vertical": _rng_bool(rng, 0.85),
        "line_height": _rng_float(rng, 0.24, 0.44),
        "text_color": "black",
        "color_mode": "solid",
        "draw_bubble": _rng_bool(rng, 0.75),
        "bouten": True,
        "hard_warp": _rng_bool(rng, 0.35),
        "no_invert": True,
        "min_effective_font": 13.0,
    }
    return lines, params


def build_split_bubble_sample(rng, blocks, font_path, is_drawable_fn, voicing_marks) -> tuple[list[str], dict]:
    """Speech bubble with an overlapping secondary empty bubble/narration corner."""
    lines = _clean_line_slice(rng, blocks, max_chars=_rng_int(rng, 7, 13), max_lines=_rng_int(rng, 2, 4))
    _assert_drawable(lines, font_path, is_drawable_fn, voicing_marks)
    params = {
        "lang": "ja",
        "font_path": font_path,
        "font_size": _rng_int(rng, 32, 48),
        "vertical": _rng_bool(rng, 0.80),
        "draw_bubble": True,
        "bubble_style": _rng_choice(rng, ("round", "thought", "whisper")),
        "split_bubble": True,
        "edge_bleed": _rng_bool(rng, 0.55),
        "hard_warp": _rng_bool(rng, 0.38),
        "no_invert": True,
    }
    return lines, params


def build_ink_weight_sample(rng, blocks, font_path, is_drawable_fn, voicing_marks) -> tuple[list[str], dict]:
    """Heavy wet-ink bleed (filled kanji counters) or dried-out hairline stroke dropout."""
    lines = _clean_line_slice(rng, blocks, max_chars=_rng_int(rng, 8, 14), max_lines=_rng_int(rng, 2, 5))
    _assert_drawable(lines, font_path, is_drawable_fn, voicing_marks)
    mode = _rng_choice(rng, ("bleed", "thin"))
    params = {
        "lang": "ja",
        "font_path": font_path,
        "font_size": _rng_int(rng, 28, 44),
        "vertical": _rng_bool(rng, 0.78),
        "draw_bubble": False,
        "clean_bg": True,
        "ink_weight": mode,
        "backpage_bleed": _rng_bool(rng, 0.35),
        "scanner_dust": _rng_bool(rng, 0.45),
        "hard_warp": _rng_bool(rng, 0.30),
        "no_invert": True,
        "min_effective_font": 13.0,
    }
    return lines, params


def build_narration_bar_sample(rng, blocks, font_path, is_drawable_fn, voicing_marks) -> tuple[list[str], dict]:
    """Narration box with inverted black highlight bar OR bold underline/double-rule emphasis."""
    lines = _clean_line_slice(rng, blocks, max_chars=_rng_int(rng, 8, 16), max_lines=_rng_int(rng, 1, 3))
    _assert_drawable(lines, font_path, is_drawable_fn, voicing_marks)
    inverted = _rng_bool(rng, 0.48)
    params = {
        "lang": "ja",
        "font_path": font_path,
        "font_size": _rng_int(rng, 32, 48),
        "vertical": _rng_bool(rng, 0.60),
        "text_color": "white" if inverted else "black",
        "color_mode": "solid",
        "stroke_size": 0,
        "draw_bubble": False,
        "clean_bg": True,
        "clean_bg_color": (16, 16, 16) if inverted else None,
        "clean_box_border": True,
        "narration_bar": _rng_choice(rng, ("underline", "double_rule")),
        "hard_warp": _rng_bool(rng, 0.30),
        "no_invert": True,
        "min_effective_font": 13.0,
    }
    return lines, params


def build_webtoon_color_sample(rng, blocks, font_path, is_drawable_fn, voicing_marks) -> tuple[list[str], dict]:
    """Low-contrast pastel/chromatic webtoon text on tinted background with 4:2:0 chroma bleed."""
    lines = _clean_line_slice(rng, blocks, max_chars=_rng_int(rng, 8, 14), max_lines=_rng_int(rng, 2, 4))
    _assert_drawable(lines, font_path, is_drawable_fn, voicing_marks)
    txt_col = _rng_choice(rng, ("pink", "cyan", "blue", "purple", "orange", "magenta"))
    bg_bgr = _rng_choice(rng, _PASTEL_BGR)
    params = {
        "lang": "ja",
        "font_path": font_path,
        "font_size": _rng_int(rng, 32, 50),
        "vertical": _rng_bool(rng, 0.32),
        "text_color": txt_col,
        "stroke_color": "white",
        "stroke_size": _rng_choice(rng, (1, 2, 3)),
        "color_mode": "solid",
        "draw_bubble": False,
        "clean_bg": True,
        "clean_bg_color": bg_bgr,
        "chroma_bleed": True,
        "hard_warp": _rng_bool(rng, 0.25),
        "no_invert": True,
        "min_effective_font": 13.0,
    }
    return lines, params


def build_steep_rotated_sample(rng, blocks, font_path, is_drawable_fn, voicing_marks) -> tuple[list[str], dict]:
    """Steeply rotated (±20–45° / ±90° / 180°) captions and margin notes."""
    lines = _clean_line_slice(rng, blocks, max_chars=_rng_int(rng, 6, 12), max_lines=_rng_int(rng, 1, 2))
    _assert_drawable(lines, font_path, is_drawable_fn, voicing_marks)
    rot_kind = _rng_choice(rng, ("diag", "90", "180"), p=[0.65, 0.25, 0.10])
    if rot_kind == "diag":
        ang = _rng_float(rng, 20.0, 44.0) * (1.0 if _rng_bool(rng, 0.5) else -1.0)
    elif rot_kind == "90":
        ang = 90.0 if _rng_bool(rng, 0.5) else -90.0
    else:
        ang = 180.0
    params = {
        "lang": "ja",
        "font_path": font_path,
        "font_size": _rng_int(rng, 38, 60),
        "vertical": _rng_bool(rng, 0.55),
        "text_color": "black",
        "stroke_color": "white",
        "stroke_size": _rng_choice(rng, (2, 3, 4)),
        "color_mode": "solid",
        "draw_bubble": False,
        "clean_bg": _rng_bool(rng, 0.45),
        "block_rotate": ang,
        "trunc_prob": 0.0,
        "hard_warp": _rng_bool(rng, 0.35),
        "no_invert": True,
    }
    return lines, params


def build_mixed_script_sample(rng, blocks, font_path, is_drawable_fn, voicing_marks) -> tuple[list[str], list[str], dict]:
    """Vertical Japanese mixed with tate-chu-yoko numbers, dates, prices & Latin tokens.

    Returns ``(render_lines, gt_lines, params)`` so GT contains exact plain text (no ``<span>``).
    """
    core = _clean_line_slice(rng, blocks, max_chars=12, max_lines=2)
    meta = _procedural_meta_line(rng)
    num_tcy = f"{_rng_int(rng, 10, 99)}"
    if all(is_drawable_fn(font_path, c) for c in meta + num_tcy):
        gt_lines = [f"{meta} {core[0]}"] if core else [meta]
        render_lines = [
            f'{meta} <span style="text-combine-upright: all">{num_tcy}</span>'
            if (not core or _rng_bool(rng, 0.5))
            else gt_lines[0]
        ]
        if render_lines[0].endswith(f">{num_tcy}</span>"):
            gt_lines[0] = f"{meta} {num_tcy}"
    else:
        gt_lines = core or [meta]
        render_lines = list(gt_lines)
    _assert_drawable(gt_lines, font_path, is_drawable_fn, voicing_marks)
    params = {
        "lang": "ja",
        "font_path": font_path,
        "font_size": _rng_int(rng, 32, 46),
        "vertical": True,
        "line_height": _rng_float(rng, 0.22, 0.40),
        "text_color": "black",
        "color_mode": "solid",
        "draw_bubble": _rng_bool(rng, 0.65),
        "clean_bg": False,
        "hard_warp": _rng_bool(rng, 0.35),
        "no_invert": True,
        "min_effective_font": 13.0,
    }
    return render_lines, gt_lines, params


def build_backpage_bleed_sample(rng, blocks, font_path, is_drawable_fn, voicing_marks) -> tuple[list[str], dict]:
    """Thin newsprint/tankōbon page with stronger abstract back-page ink bleed-through."""
    lines = _clean_line_slice(rng, blocks, max_chars=_rng_int(rng, 10, 18), max_lines=_rng_int(rng, 3, 6))
    _assert_drawable(lines, font_path, is_drawable_fn, voicing_marks)
    v = _rng_int(rng, 224, 248)
    params = {
        "lang": "ja",
        "font_path": font_path,
        "font_size": _rng_int(rng, 28, 42),
        "vertical": _rng_bool(rng, 0.72),
        "text_color": "black",
        "color_mode": "solid",
        "stroke_size": 0,
        "draw_bubble": False,
        "clean_bg": True,
        "clean_bg_color": (v, min(255, v + 2), min(255, v + 4)),
        "backpage_bleed": _rng_float(rng, 0.10, 0.20),
        "edge_bleed": _rng_bool(rng, 0.45),
        "fold_crease": _rng_bool(rng, 0.35),
        "hard_warp": _rng_bool(rng, 0.35),
        "no_invert": True,
        "min_effective_font": 13.0,
    }
    return lines, params
