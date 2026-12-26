"""Edge-case rendering helpers, warps, scan artifacts, and targeted dataset generator.

Covers:
  1. Attached dakuten / handakuten on arbitrary kana (ん゛, あ゛, ン゛, etc.)
     positioned at the upper-right shoulder with unified stroke + fill.
  2. Clean/hard flat-page multi-line paragraphs and dense 8-16 column vertical
     blocks with vowel/exclamation elongation and shrinking trailing kana.
  3. Hard geometric warps (perspective, page curl, barrel/pincushion, wave, tilt)
     and non-glyph border artifacts (hatched spiky corners, frame lines, gutters).
  4. Non-round speech bubble contours (shout, thought, whisper, tremble) and
     translucent bubbles over busy manga line-art / halftone screentone.
  5. Real-world print/scan/camera artifacts (moiré, fold crease, scanner dust,
     ordered Bayer dithering, photocopy crush, chromatic aberration).
  6. Targeted builders (clean_paragraph, dakuten, dense_block, warped, short,
     whisper, shout, ruby, hard_scan) plus integration with edgecases_extra.py
     (bouten, split bubbles, ink weight, narration bars, webtoon, steep rotate,
     mixed script, back-page bleed, hard negatives, and anthology crops).
  7. Sharded HF Parquet pipeline (run_edgecase_pipeline, used by modal/modal_app.py).
"""

from __future__ import annotations

import math
import os
import re
import sys
import unicodedata
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

CLEAN_BG_MIN_EFFECTIVE_FONT = 13.0
VOICING_MARKS = frozenset("\u3099\u309a\u309b\u309c\uff9e\uff9f")
DAKUTEN_MARKS = frozenset("\u3099\u309b\uff9e")
HANDAKUTEN_MARKS = frozenset("\u309a\u309c\uff9f")

# Native hardness defaults used by renderer.py even outside --edgecase-mode
NATIVE_CLEAN_BG_PROB = 0.08
NATIVE_HARD_MANGA_BG_PROB = 0.35
NATIVE_RAW_SCAN_PROB = 0.25
NATIVE_DENSE_MIN_EFFECTIVE_FONT = 10.5
NATIVE_PERSPECTIVE_PROB = 0.22
NATIVE_CURVE_PROB = 0.14
NATIVE_GUTTER_SHADOW_PROB = 0.14
NATIVE_MOTION_BLUR_PROB = 0.06
NATIVE_SPIKY_BORDER_PROB = 0.06
NATIVE_MOIRE_PROB = 0.07
NATIVE_CREASE_PROB = 0.06
NATIVE_DUST_PROB = 0.14
NATIVE_PHOTOCOPY_PROB = 0.06
NATIVE_TRANSLUCENT_BUBBLE_PROB = 0.14
NATIVE_ALT_BUBBLE_STYLE_PROB = 0.28


# -----------------------------------------------------------------------------
# Grapheme & voicing helpers
# -----------------------------------------------------------------------------
def is_voicable_kana(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch[0])
    return (0x3041 <= cp <= 0x3096) or (0x30A1 <= cp <= 0x30FA) or cp == 0x30FC


def is_attached_voicing_cluster(cluster: str) -> bool:
    return (
        isinstance(cluster, str)
        and len(cluster) >= 2
        and cluster[-1] in VOICING_MARKS
        and is_voicable_kana(cluster[0])
    )


def split_graphemes_with_voicing(text: str) -> list[str]:
    """Attach combining marks AND standalone manga voicing marks (゛/゜/ﾞ/ﾟ) onto kana."""
    clusters: list[str] = []
    for ch in text:
        if clusters and unicodedata.category(ch).startswith("M") or clusters and ch in VOICING_MARKS and len(clusters[-1]) == 1 and is_voicable_kana(clusters[-1]):
            clusters[-1] += ch
        else:
            clusters.append(ch)
    return clusters


# -----------------------------------------------------------------------------
# Unified upper-right dakuten / handakuten glyph compositing
# -----------------------------------------------------------------------------
def _render_voicing_mark_mask(
    font,
    cell: int,
    is_handakuten: bool,
    rng,
    *,
    get_font_fn,
    is_drawable_fn,
    safe_draw_fn,
    style: str = "auto",
    sloppy: bool = False,
):
    """Build a tightly cropped grayscale ('L') mask for a dakuten/handakuten mark.

    When ``sloppy=True``, allows wider rotation, size variation, uneven/askew
    ticks, and slightly deformed rings to emulate messy manga lettering.
    """
    if style == "auto" and not is_handakuten:
        chosen = str(rng.choice(["font", "brush", "pen"], p=[0.42, 0.38, 0.20]))
    elif is_handakuten:
        chosen = "font" if rng.random() < 0.70 else "brush"
    else:
        chosen = style

    font_path = getattr(font, "path", None)
    rot_lim = 18.0 if sloppy else 10.0
    th_lo, th_hi = (0.22, 0.42) if sloppy else (0.24, 0.39)

    if chosen == "font" and font_path:
        candidates = ("゜", "ﾟ") if is_handakuten else ("゛", "ﾞ")
        for mark_ch in candidates:
            if not is_drawable_fn(font_path, mark_ch):
                continue
            try:
                m_sz = max(8, int(round(cell * float(rng.uniform(0.85, 1.28 if sloppy else 1.22)))))
                m_font = get_font_fn(font_path, m_sz)
                canvas = max(32, m_sz * 2)
                tmp = Image.new("L", (canvas, canvas), 0)
                d = ImageDraw.Draw(tmp)
                safe_draw_fn(d, (canvas / 2.0, canvas / 2.0), mark_ch, font=m_font, fill=255, anchor="mm")
                bbox = tmp.getbbox()
                if bbox is None:
                    continue
                crop = tmp.crop(bbox)
                cw, ch = crop.size
                target_h = int(round(cell * float(rng.uniform(th_lo, th_hi))))
                if ch > 0 and (sloppy or ch < cell * 0.20 or ch > cell * 0.46):
                    scale = max(0.35, min(2.4, target_h / float(ch)))
                    sx = scale * (float(rng.uniform(0.88, 1.14)) if sloppy else 1.0)
                    crop = crop.resize(
                        (max(3, int(round(cw * sx))), max(3, int(round(ch * scale)))),
                        Image.BICUBIC,
                    )
                rot = float(rng.uniform(-rot_lim, rot_lim))
                if abs(rot) > 1.0:
                    crop = crop.rotate(rot, resample=Image.BICUBIC, expand=True, fillcolor=0)
                    bb2 = crop.getbbox()
                    if bb2 is not None:
                        crop = crop.crop(bb2)
                if not is_handakuten and rng.random() < 0.35 and cell >= 36:
                    k_sz = 2
                    arr = cv2.dilate(np.asarray(crop), np.ones((k_sz, k_sz), np.uint8), iterations=1)
                    crop = Image.fromarray(arr, mode="L")
                return crop
            except Exception:
                continue

    ss = 2
    if is_handakuten:
        diam = max(6, int(round(cell * float(rng.uniform(0.21 if sloppy else 0.22, 0.36 if sloppy else 0.34)))))
        aspect_r = float(rng.uniform(0.86, 1.16)) if sloppy else 1.0
        diam_w = max(5, int(round(diam * aspect_r)))
        thick = max(2, int(round(diam * float(rng.uniform(0.17 if sloppy else 0.18, 0.28)))))
        cw_s = (diam_w + thick * 2 + 8) * ss
        ch_s = (diam + thick * 2 + 8) * ss
        tmp = Image.new("L", (cw_s, ch_s), 0)
        d = ImageDraw.Draw(tmp)
        pad = (thick + 4) * ss
        d.ellipse([pad, pad, cw_s - pad, ch_s - pad], outline=255, width=max(2, thick * ss))
        tmp = tmp.resize((max(4, cw_s // ss), max(4, ch_s // ss)), Image.LANCZOS)
        if sloppy:
            rot = float(rng.uniform(-rot_lim * 0.7, rot_lim * 0.7))
            if abs(rot) > 1.0:
                tmp = tmp.rotate(rot, resample=Image.BICUBIC, expand=True, fillcolor=0)
        bb = tmp.getbbox()
        return tmp.crop(bb) if bb else tmp

    mh = max(8, int(round(cell * float(rng.uniform(0.24 if sloppy else 0.26, 0.42 if sloppy else 0.40)))))
    tick_w = max(
        2,
        int(
            round(
                cell
                * float(
                    rng.uniform(0.062 if sloppy else 0.068, 0.118 if sloppy else 0.115)
                    if chosen == "brush"
                    else rng.uniform(0.042 if sloppy else 0.045, 0.084 if sloppy else 0.082)
                )
            )
        ),
    )
    # Keep minimum horizontal spacing so the two ticks never collapse together
    min_gap = int(math.ceil(tick_w * 2.0))
    gap = max(
        min_gap,
        int(round(cell * float(rng.uniform(0.11, 0.21 if sloppy else 0.19)))),
    )
    slant_dx = int(round(mh * float(rng.uniform(-0.16 if sloppy else -0.08, 0.42 if sloppy else 0.32))))
    extra_y = int(round(mh * 0.16)) if sloppy else 0
    cw = (abs(slant_dx) + gap + tick_w * 4 + 16) * ss
    ch = (mh + extra_y + tick_w * 4 + 16) * ss
    tmp = Image.new("L", (cw, ch), 0)
    d = ImageDraw.Draw(tmp)
    x_start = (tick_w + 8 + max(0, -slant_dx)) * ss
    y_start = (tick_w + 8 + extra_y // 2) * ss

    for i in range(2):
        jx0 = int(round(float(rng.uniform(-0.04, 0.04)) * mh * ss))
        jy0 = int(round(float(rng.uniform(-0.10 if sloppy else -0.07, 0.10 if sloppy else 0.07)) * mh * ss))
        jy1 = int(round(float(rng.uniform(-0.10 if sloppy else -0.07, 0.10 if sloppy else 0.07)) * mh * ss))
        dx_i = slant_dx + (int(round(mh * float(rng.uniform(-0.05, 0.05)))) if sloppy else 0)
        x0 = x_start + i * gap * ss + jx0
        y0 = y_start + jy0
        x1 = x0 + dx_i * ss
        y1 = y_start + mh * ss + jy1
        w_ss = max(2, int(round(tick_w * ss * float(rng.uniform(0.84, 1.18)))))
        if chosen == "pen":
            xm = int((x0 + x1) / 2 + float(rng.uniform(-0.11, 0.11)) * mh * ss)
            ym = int((y0 + y1) / 2)
            d.line([(x0, y0), (xm, ym), (x1, y1)], fill=255, width=w_ss, joint="curve")
        else:
            hw0 = max(1, int(round(w_ss * float(rng.uniform(0.40, 0.56)))))
            hw1 = max(1, int(round(w_ss * float(rng.uniform(0.32, 0.50)))))
            poly = [(x0 - hw0, y0), (x0 + hw0, y0), (x1 + hw1, y1), (x1 - hw1, y1)]
            d.polygon(poly, fill=255)
        r = max(1, w_ss // 3)
        d.ellipse([x0 - r, y0 - r, x0 + r, y0 + r], fill=255)
        d.ellipse([x1 - r, y1 - r, x1 + r, y1 + r], fill=255)

    tmp = tmp.resize((max(4, cw // ss), max(4, ch // ss)), Image.LANCZOS)
    if sloppy:
        rot = float(rng.uniform(-rot_lim * 0.65, rot_lim * 0.65))
        if abs(rot) > 1.0:
            tmp = tmp.rotate(rot, resample=Image.BICUBIC, expand=True, fillcolor=0)
    bb = tmp.getbbox()
    return tmp.crop(bb) if bb else tmp


def draw_attached_voicing_char(
    layer,
    cluster: str,
    cx: float,
    cy: float,
    *,
    font,
    cell: int,
    fill,
    stroke_width: int,
    stroke_fill,
    get_font_fn,
    is_drawable_fn,
    safe_draw_fn,
    angle: float = 0.0,
    persp: float = 0.0,
    rotate_mixed: bool = False,
    ttb: bool = False,
    lang: str = "ja",
    aspect=None,
    pcoef=None,
    voicing_seed=None,
    dakuten_style: str = "auto",
    dakuten_placement: str = "auto",
) -> None:
    """Render kana + attached dakuten/handakuten (e.g. ん゛, ん\u3099, あ゛) with unified stroke & fill.

    ``dakuten_placement`` keeps marks anchored cleanly to the upper-right
    shoulder: ``"tight"`` (classic snug placement), ``"auto"`` (mostly valid
    with occasional mild/semi-invalid shift), or ``"loose"`` / ``"semi_invalid"``
    (more frequent mild shoulder offsets, tilt, or slight gap/crowding).
    """
    base = cluster[:-1]
    mark = cluster[-1]
    is_handakuten = mark in HANDAKUTEN_MARKS
    rng = np.random.default_rng(int(voicing_seed)) if voicing_seed is not None else np.random.default_rng()
    placement_mode = str(dakuten_placement or "auto").strip().lower()
    is_loose = placement_mode in ("loose", "semi_invalid", "misplaced", "invalid", "extreme")

    cell = int(cell or getattr(font, "size", 48))
    sw = max(0, int(stroke_width or 0))
    p = abs(float(persp or 0.0))
    ax, ay = (float(aspect[0]), float(aspect[1])) if aspect else (1.0, 1.0)
    total_angle = (270.0 if rotate_mixed else 0.0) + float(angle or 0.0)
    rad = math.radians(total_angle)
    rot_f = abs(math.cos(rad)) + abs(math.sin(rad))
    pad = sw + max(12 if is_loose else 10, int(round(cell * (0.60 if is_loose else 0.54))))
    ink = math.ceil(cell * 1.48) + 2 * pad
    size = max(24, math.ceil(ink * max(ax, ay, 1.0) * rot_f * (1.0 + p)) + 8)
    size += size & 1

    tcx = size / 2.0 - cell * 0.06
    tcy = size / 2.0 + cell * 0.04

    base_kw = {"font": font, "anchor": "mm"}
    if ttb:
        base_kw.update(direction="ttb", language=str(lang or "ja"))

    probe = Image.new("L", (size, size), 0)
    safe_draw_fn(ImageDraw.Draw(probe), (tcx, tcy), base, fill=255, **base_kw)
    bb = probe.getbbox()
    if bb is None:
        bx0, by0, bx1, by1 = (
            int(tcx - cell * 0.35),
            int(tcy - cell * 0.35),
            int(tcx + cell * 0.35),
            int(tcy + cell * 0.35),
        )
    else:
        bx0, by0, bx1, by1 = bb
    bh = max(4, by1 - by0)

    if placement_mode == "tight":
        sloppy = False
    elif is_loose:
        sloppy = bool(rng.random() < 0.45)
    else:
        sloppy = bool(rng.random() < 0.25)

    mark_mask = _render_voicing_mark_mask(
        font,
        cell,
        is_handakuten,
        rng,
        get_font_fn=get_font_fn,
        is_drawable_fn=is_drawable_fn,
        safe_draw_fn=safe_draw_fn,
        style=dakuten_style,
        sloppy=sloppy,
    )
    mw, mh = mark_mask.size

    if placement_mode == "tight":
        variant = "snug"
    elif is_loose:
        variant = str(
            rng.choice(
                ["snug", "slight_right", "slight_low", "slight_high", "crowded"],
                p=[0.45, 0.20, 0.14, 0.11, 0.10],
            )
        )
    else:
        variant = str(
            rng.choice(
                ["snug", "slight_right", "slight_low", "slight_high", "crowded"],
                p=[0.70, 0.11, 0.08, 0.06, 0.05],
            )
        )

    if variant == "slight_right":
        mx = int(round(bx1 + cell * float(rng.uniform(0.06, 0.17 if is_loose else 0.12))))
        my = int(round(by0 + bh * float(rng.uniform(-0.10, 0.10))))
    elif variant == "slight_low":
        mx = int(round(bx1 - mw * float(rng.uniform(0.0, 0.22)) + cell * float(rng.uniform(0.02, 0.10))))
        my = int(round(by0 + bh * float(rng.uniform(0.10, 0.30 if is_loose else 0.22))))
    elif variant == "slight_high":
        mx = int(round(bx1 - mw * float(rng.uniform(0.08, 0.45)) + cell * float(rng.uniform(0.0, 0.08))))
        my = int(round(by0 - mh * float(rng.uniform(0.16, 0.40 if is_loose else 0.30))))
    elif variant == "crowded":
        mx = int(round(bx1 - mw * float(rng.uniform(0.28, 0.58 if is_loose else 0.48))))
        my = int(round(by0 + bh * float(rng.uniform(-0.04, 0.14))))
    elif base in ("ん", "ン", "い", "イ", "し", "レ") and rng.random() < 0.70:
        # Tucked right into the upper-right pocket (for ん゛)
        mx = int(round(bx1 - mw * float(rng.uniform(0.32, 0.62)) + cell * float(rng.uniform(0.0, 0.06))))
        my = int(round(by0 - mh * float(rng.uniform(-0.10, 0.14)) + bh * float(rng.uniform(0.0, 0.08))))
    elif rng.random() < 0.75:
        mx = int(round(bx1 - mw * float(rng.uniform(0.06, 0.30)) + cell * float(rng.uniform(0.01, 0.08))))
        my = int(round(by0 - mh * float(rng.uniform(0.02, 0.20)) + bh * float(rng.uniform(0.0, 0.08))))
    else:
        mx = int(round(bx1 + cell * float(rng.uniform(0.02, 0.09))))
        my = int(round(by0 + bh * float(rng.uniform(-0.04, 0.10))))

    margin_clamp = sw + 2
    mx = max(margin_clamp, min(size - mw - margin_clamp, mx))
    my = max(margin_clamp, min(size - mh - margin_clamp, my))

    mark_full = Image.new("L", (size, size), 0)
    mark_full.paste(mark_mask, (mx, my))

    tile = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(tile)
    fill_rgba = fill if isinstance(fill, tuple) and len(fill) == 4 else (0, 0, 0, 255)
    edge_rgba = stroke_fill if isinstance(stroke_fill, tuple) and len(stroke_fill) == 4 else fill_rgba
    is_hollow = fill_rgba[3] == 0

    if sw > 0 and stroke_fill is not None:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * sw + 1, 2 * sw + 1))
        dil = cv2.dilate(np.asarray(mark_full), kernel, iterations=1)
        if is_hollow:
            safe_draw_fn(draw, (tcx, tcy), base, fill=(0, 0, 0, 0), stroke_width=sw, stroke_fill=edge_rgba, **base_kw)
            ring = np.clip(dil.astype(np.int16) - np.asarray(mark_full).astype(np.int16), 0, 255).astype(np.uint8)
            mark_layer = Image.new("RGBA", (size, size), edge_rgba)
            ring_alpha = (ring.astype(np.float32) * (edge_rgba[3] / 255.0)).astype(np.uint8)
            mark_layer.putalpha(Image.fromarray(ring_alpha, mode="L"))
            tile = Image.alpha_composite(tile, mark_layer)
        else:
            safe_draw_fn(draw, (tcx, tcy), base, fill=edge_rgba, stroke_width=sw, stroke_fill=edge_rgba, **base_kw)
            mark_stroke = Image.new("RGBA", (size, size), edge_rgba)
            dil_alpha = (dil.astype(np.float32) * (edge_rgba[3] / 255.0)).astype(np.uint8)
            mark_stroke.putalpha(Image.fromarray(dil_alpha, mode="L"))
            tile = Image.alpha_composite(tile, mark_stroke)

    if not is_hollow:
        draw = ImageDraw.Draw(tile)
        safe_draw_fn(draw, (tcx, tcy), base, fill=fill_rgba, **base_kw)
        mark_fill = Image.new("RGBA", (size, size), fill_rgba)
        mf_alpha = (np.asarray(mark_full).astype(np.float32) * (fill_rgba[3] / 255.0)).astype(np.uint8)
        mark_fill.putalpha(Image.fromarray(mf_alpha, mode="L"))
        tile = Image.alpha_composite(tile, mark_fill)

    if aspect:
        nw, nh = max(2, round(size * ax)), max(2, round(size * ay))
        nw += (size - nw) & 1
        nh += (size - nh) & 1
        stretched = tile.resize((nw, nh), Image.BILINEAR)
        canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        canvas.paste(stretched, ((size - nw) // 2, (size - nh) // 2))
        tile = canvas
    if total_angle:
        tile = tile.rotate(total_angle, resample=Image.BICUBIC)
    if p > 1e-6:
        u = pcoef if pcoef is not None else tuple(float(v) for v in rng.uniform(-1.0, 1.0, 8))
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


# -----------------------------------------------------------------------------
# Hard backgrounds & scan degradations
# -----------------------------------------------------------------------------
def render_clean_background(
    renderer,
    img,
    *,
    crop_by_alpha_fn,
    normalize_color_fn,
    blend_fn,
    clean_bg_color=None,
    clean_margin=None,
    clean_box_border: bool = False,
    clean_bleedthrough: bool = False,
):
    """Render text onto a clean/paper/narration-box/dark flat page background."""
    img = crop_by_alpha_fn(img, 0)
    ih, iw = img.shape[:2]
    if isinstance(clean_margin, (tuple, list)) and len(clean_margin) == 4:
        mt, mb, ml, mr = (max(2, int(v)) for v in clean_margin)
    elif clean_margin is not None:
        m = max(2, int(clean_margin))
        mt = mb = ml = mr = m
    else:
        base_m = max(8, min(30, int(min(ih, iw) * np.random.uniform(0.04, 0.14))))
        mt = max(6, int(base_m * np.random.uniform(0.70, 1.35)))
        mb = max(6, int(base_m * np.random.uniform(0.70, 1.35)))
        ml = max(8, int(base_m * np.random.uniform(0.80, 1.45)))
        mr = max(8, int(base_m * np.random.uniform(0.80, 1.45)))
    img = np.pad(img, ((mt, mb), (ml, mr), (0, 0)))
    ink_box = (ml, mt, img.shape[1] - mr, img.shape[0] - mb)

    opaque = img[:, :, 3] > 120
    if opaque.any():
        obgr = img[:, :, :3][opaque].astype(np.float32)
        body_lum = float((0.114 * obgr[:, 0] + 0.587 * obgr[:, 1] + 0.299 * obgr[:, 2]).mean())
    else:
        body_lum = 0.0

    if clean_bg_color is not None:
        if isinstance(clean_bg_color, (tuple, list)) and len(clean_bg_color) >= 3:
            bg_bgr = tuple(int(np.clip(c, 0, 255)) for c in clean_bg_color[:3])
        else:
            rgba = normalize_color_fn(clean_bg_color, "white")
            bg_bgr = (rgba[2], rgba[1], rgba[0])
    elif body_lum > 150.0:
        v = int(np.random.randint(8, 36))
        bg_bgr = (v, v, v)
    else:
        r = np.random.rand()
        if r < 0.62:
            bg_bgr = (255, 255, 255)
        elif r < 0.88:
            v = int(np.random.randint(242, 254))
            bg_bgr = (
                v,
                min(255, v + int(np.random.randint(-2, 3))),
                min(255, v + int(np.random.randint(-2, 3))),
            )
        else:
            v = int(np.random.randint(220, 242))
            bg_bgr = (v, v, v)

    background = np.full((img.shape[0], img.shape[1], 3), bg_bgr, dtype=np.uint8)
    if clean_bleedthrough and body_lum < 140.0:
        try:
            ghost = renderer._load_background(img.shape[0], img.shape[1])
            ghost = cv2.GaussianBlur(ghost, (5, 5), 0).astype(np.float32)
            alpha_g = float(np.random.uniform(0.03, 0.10))
            background = np.clip(
                background.astype(np.float32) * (1.0 - alpha_g) + ghost * alpha_g, 0, 255
            ).astype(np.uint8)
        except Exception:
            pass

    if clean_box_border:
        bh, bw = background.shape[:2]
        bcol = (235, 235, 235) if body_lum > 150.0 else (int(np.random.randint(0, 45)),) * 3
        bth = int(np.random.choice([1, 2, 2, 3]))
        bx0 = max(1, int(ml * np.random.uniform(0.15, 0.55)))
        by0 = max(1, int(mt * np.random.uniform(0.15, 0.55)))
        bx1 = min(bw - 2, bw - max(1, int(mr * np.random.uniform(0.15, 0.55))))
        by1 = min(bh - 2, bh - max(1, int(mb * np.random.uniform(0.15, 0.55))))
        if bx1 > bx0 + 8 and by1 > by0 + 8:
            cv2.rectangle(background, (bx0, by0), (bx1, by1), bcol, bth)

    quality = renderer._text_visibility(img, background)
    out = blend_fn(img, background)
    return out, ink_box, quality


def make_hard_manga_background(bg0, *, screentone_fn, hatch_fn):
    """Compose harsh manga halftone screentone + bold colliding hair/cloth ink lines."""
    h, w = bg0.shape[:2]
    if np.random.rand() < 0.45:
        base_gray = int(np.random.randint(135, 228))
        bg = np.full((h, w, 3), base_gray, dtype=np.float32)
        dots = screentone_fn(h, w)
        bg *= (1.0 - float(np.random.uniform(0.28, 0.62)) * dots)[..., None]
        bg = np.clip(bg, 0, 255).astype(np.uint8)
    else:
        f = bg0.astype(np.float32)
        g = f.mean(axis=2, keepdims=True)
        bg = np.repeat(
            np.clip((g - g.mean()) * float(np.random.uniform(1.1, 2.0)) + float(np.random.uniform(115, 195)), 0, 255),
            3,
            axis=2,
        ).astype(np.uint8)
        if np.random.rand() < 0.70:
            dots = screentone_fn(h, w)
            bg = np.clip(
                bg.astype(np.float32) * (1.0 - float(np.random.uniform(0.22, 0.55)) * dots)[..., None], 0, 255
            ).astype(np.uint8)

    n_strokes = int(np.random.randint(3, 11))
    diag = math.hypot(h, w)
    base_ang = float(np.random.uniform(0, math.pi))
    for _ in range(n_strokes):
        ang = base_ang + float(np.random.uniform(-0.45, 0.45))
        cx = float(np.random.uniform(0, w))
        cy = float(np.random.uniform(0, h))
        dx, dy = math.cos(ang) * diag * 0.8, math.sin(ang) * diag * 0.8
        p0 = (int(cx - dx), int(cy - dy))
        p2 = (int(cx + dx), int(cy + dy))
        bend = float(np.random.uniform(-0.22, 0.22)) * diag
        p1 = (int(cx - math.sin(ang) * bend), int(cy + math.cos(ang) * bend))
        pts = []
        for t in np.linspace(0.0, 1.0, 12):
            u = 1.0 - t
            px = int(u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0])
            py = int(u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1])
            pts.append([px, py])
        th = max(2, int(round(min(h, w) * float(np.random.uniform(0.025, 0.085)))))
        col_v = int(np.random.choice([0, 0, 0, 22, 48, 255]))
        cv2.polylines(bg, [np.array(pts, dtype=np.int32)], False, (col_v, col_v, col_v), th, lineType=cv2.LINE_AA)

    if np.random.rand() < 0.35:
        bg = np.clip(
            bg.astype(np.float32) * (1.0 - hatch_fn(h, w, strength=float(np.random.uniform(0.25, 0.55))))[..., None],
            0,
            255,
        ).astype(np.uint8)
    return bg


def degrade_clean_page_bgr(img, *, effective_font: float, scan_model_fn):
    """Realistic digital/scanned page artifacts without destroying small multi-line text."""
    out = img
    if np.random.rand() < 0.25:
        h, w = out.shape[:2]
        ang = float(np.random.uniform(-1.8, 1.8))
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if np.random.rand() < 0.35:
        out = scan_model_fn(out, allow_spread=False)
    if effective_font >= 16.0 and np.random.rand() < 0.22 and min(out.shape[:2]) >= 64:
        h, w = out.shape[:2]
        s = float(np.random.uniform(0.78, 0.94))
        small = cv2.resize(out, (max(32, int(w * s)), max(32, int(h * s))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if np.random.rand() < 0.65:
        q = int(np.random.randint(45, 95))
        ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            out = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)
    return out


def degrade_raw_manga_crop_bgr(img, *, is_color: bool, max_output_aspect: float, scan_model_fn):
    """Simulate raw manga/doujin scan crops (narrow pixel res, crisp 3-level halftone, heavy JPEG)."""
    out = img
    h, w = out.shape[:2]
    if min(h, w) > 90 and np.random.rand() < 0.55:
        target_short = int(np.random.randint(68, min(144, min(h, w))))
        scale = target_short / float(min(h, w))
        nw, nh = max(34, int(round(w * scale))), max(34, int(round(h * scale)))
        if max(nw, nh) / max(1, min(nw, nh)) <= max_output_aspect:
            interp = cv2.INTER_NEAREST if (target_short >= 76 and np.random.rand() < 0.08) else cv2.INTER_AREA
            out = cv2.resize(out, (nw, nh), interpolation=interp)

    if not is_color and np.random.rand() < 0.45:
        f = out.astype(np.float32)
        gain = float(np.random.uniform(1.15, 1.58))
        out = np.clip((f - 128.0) * gain + 128.0, 0, 255).astype(np.uint8)
        if np.random.rand() < 0.45:
            levels = int(np.random.choice([4, 6, 8, 12]))
            step = 255.0 / max(2, levels - 1)
            out = np.clip(np.round(out.astype(np.float32) / step) * step, 0, 255).astype(np.uint8)
    else:
        out = scan_model_fn(out, allow_spread=False)

    if np.random.rand() < 0.28:
        out = out.astype(np.float32) + np.random.normal(0.0, float(np.random.uniform(3.0, 10.0)), out.shape).astype(np.float32)
        out = np.clip(out, 0, 255).astype(np.uint8)

    if np.random.rand() < 0.68:
        q = int(np.random.randint(22, 62))
        ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            out = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)
    return out


# -----------------------------------------------------------------------------
# Hard geometric warps (perspective, page curl, wave, tilt) & border artifacts
# -----------------------------------------------------------------------------
_PERSP_MODES = ("keystone", "tilt", "trapezoid", "extreme")
_CURVE_MODES = ("curl_x", "curl_y", "barrel", "pincushion", "wave")
_VOWEL_ELONG_MAP = {
    "あ": "あ", "か": "あ", "が": "あ", "さ": "あ", "ざ": "あ", "た": "あ", "だ": "あ",
    "な": "あ", "は": "あ", "ば": "あ", "ぱ": "あ", "ま": "あ", "や": "あ", "ら": "あ", "わ": "あ",
    "い": "い", "き": "い", "ぎ": "い", "し": "い", "じ": "い", "ち": "い", "ぢ": "い",
    "に": "い", "ひ": "い", "び": "い", "ぴ": "い", "み": "い", "り": "い",
    "う": "う", "く": "う", "ぐ": "う", "す": "う", "ず": "う", "つ": "う", "づ": "う",
    "ぬ": "う", "ふ": "う", "ぶ": "う", "ぷ": "う", "む": "う", "ゆ": "う", "る": "う",
    "え": "え", "け": "え", "げ": "え", "せ": "え", "ぜ": "え", "て": "え", "で": "え",
    "ね": "え", "へ": "え", "べ": "え", "ぺ": "え", "め": "え", "れ": "え",
    "お": "お", "こ": "お", "ご": "お", "そ": "お", "ぞ": "お", "と": "お", "ど": "お",
    "の": "お", "ほ": "お", "ぼ": "お", "ぽ": "お", "も": "お", "よ": "お", "ろ": "お", "を": "お",
    "ぁ": "あ", "ぃ": "い", "ぅ": "う", "ぇ": "え", "ぉ": "お",
    "ア": "ア", "イ": "イ", "ウ": "ウ", "エ": "エ", "オ": "オ", "ー": "ー", "！": "！", "!": "!",
}


def _border_fill_value(img):
    """Estimate natural border fill color from the outer perimeter pixels."""
    if img.ndim == 2:
        edges = np.concatenate([img[0, :], img[-1, :], img[:, 0], img[:, -1]])
        return int(np.median(edges))
    edges = np.concatenate([img[0, :, :], img[-1, :, :], img[:, 0, :], img[:, -1, :]], axis=0)
    med = np.median(edges, axis=0)
    return tuple(int(v) for v in med)


def _as_rng(rng):
    return rng if rng is not None else np.random


def _rand_float(rng, lo: float, hi: float) -> float:
    return float(rng.uniform(lo, hi))


def _rand_bool(rng, p: float) -> bool:
    if hasattr(rng, "random"):
        return bool(rng.random() < p)
    return bool(rng.rand() < p)


def _rand_int(rng, lo: int, hi: int) -> int:
    if hasattr(rng, "integers"):
        return int(rng.integers(lo, hi))
    return int(rng.randint(lo, hi))


def _rand_choice(rng, seq, p=None):
    if p is not None:
        return seq[int(rng.choice(len(seq), p=p))]
    return seq[int(rng.integers(0, len(seq)) if hasattr(rng, "integers") else rng.randint(0, len(seq)))]


def rotate_crop_bgr(img, angle_deg: float, *, border_mode: int = cv2.BORDER_REPLICATE, border_value=None):
    """Rotate image while expanding canvas so no text corner is clipped."""
    ang = float(angle_deg)
    if abs(ang) < 0.05:
        return img
    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    cos_a = abs(M[0, 0])
    sin_a = abs(M[0, 1])
    nw = max(w, int(math.ceil(h * sin_a + w * cos_a)))
    nh = max(h, int(math.ceil(h * cos_a + w * sin_a)))
    # Cap extreme expansion on long strips while keeping rotation centered at (cx, cy)!
    cap_scale = 1.65
    if max(nw / max(1, w), nh / max(1, h)) > cap_scale:
        s = cap_scale / max(nw / max(1, w), nh / max(1, h))
        M = cv2.getRotationMatrix2D((cx, cy), ang, s)
        nw = int(math.ceil(nw * s))
        nh = int(math.ceil(nh * s))
    M[0, 2] += nw / 2.0 - cx
    M[1, 2] += nh / 2.0 - cy
    kw = {"flags": cv2.INTER_LINEAR, "borderMode": border_mode}
    if border_mode == cv2.BORDER_CONSTANT:
        kw["borderValue"] = _border_fill_value(img) if border_value is None else border_value
    return cv2.warpAffine(img, M, (nw, nh), **kw)


def warp_perspective_bgr(
    img,
    strength: float | None = None,
    *,
    mode: str = "auto",
    border_mode: int | None = None,
    border_value=None,
    rng=None,
):
    """Apply realistic 4-corner homography / perspective distortion without clipping text.

    Modes: ``keystone`` (foreshortened top/bottom or left/right), ``tilt`` (3D plane tilt),
    ``trapezoid`` (angled trapezoid), ``extreme`` (strong combined quad warp).
    """
    rng = _as_rng(rng)
    h, w = img.shape[:2]
    if min(h, w) < 16:
        return img

    chosen = str(mode).lower()
    if chosen == "auto" or chosen not in _PERSP_MODES:
        chosen = _rand_choice(rng, _PERSP_MODES, p=[0.35, 0.30, 0.25, 0.10])

    if strength is None:
        if chosen == "extreme":
            s = _rand_float(rng, 0.22, 0.36)
        else:
            s = _rand_float(rng, 0.08, 0.22)
    else:
        s = float(np.clip(strength, 0.0, 0.42))
    if s < 1e-3:
        return img

    # Base corners: TL, TR, BR, BL
    src = np.array([[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]], dtype=np.float32)
    dst = src.copy()

    # Use short-side-aware displacement so thin strips don't collapse to slivers
    dx_scale = w * s
    dy_scale = h * s

    if chosen == "keystone":
        if _rand_bool(rng, 0.5):
            # Narrow top or bottom edge (looking down/up at manga page)
            inset = dx_scale * _rand_float(rng, 0.45, 1.0)
            if _rand_bool(rng, 0.5):
                dst[0, 0] += inset
                dst[1, 0] -= inset
                # slight vertical squash
                dst[0, 1] += dy_scale * 0.25
                dst[1, 1] += dy_scale * 0.25
            else:
                dst[3, 0] += inset
                dst[2, 0] -= inset
                dst[3, 1] -= dy_scale * 0.25
                dst[2, 1] -= dy_scale * 0.25
        else:
            # Narrow left or right edge (reading page at side angle)
            inset = dy_scale * _rand_float(rng, 0.45, 1.0)
            if _rand_bool(rng, 0.5):
                dst[0, 1] += inset
                dst[3, 1] -= inset
                dst[0, 0] += dx_scale * 0.25
                dst[3, 0] += dx_scale * 0.25
            else:
                dst[1, 1] += inset
                dst[2, 1] -= inset
                dst[1, 0] -= dx_scale * 0.25
                dst[2, 0] -= dx_scale * 0.25
    elif chosen == "tilt":
        # Skew + mild foreshortening simulating handheld photo plane tilt
        sx = dx_scale * _rand_float(rng, 0.3, 0.85) * (1.0 if _rand_bool(rng, 0.5) else -1.0)
        sy = dy_scale * _rand_float(rng, 0.2, 0.7) * (1.0 if _rand_bool(rng, 0.5) else -1.0)
        dst[0] += (sx * 0.7, sy * 0.5)
        dst[1] += (sx * 0.2, -sy * 0.5)
        dst[2] += (-sx * 0.7, -sy * 0.2)
        dst[3] += (-sx * 0.2, sy * 0.6)
    elif chosen == "trapezoid":
        # One side stretched vertically/horizontally
        jitter = np.array(
            [
                [_rand_float(rng, -0.35, 0.65) * dx_scale, _rand_float(rng, -0.35, 0.65) * dy_scale],
                [_rand_float(rng, -0.65, 0.35) * dx_scale, _rand_float(rng, -0.35, 0.65) * dy_scale],
                [_rand_float(rng, -0.65, 0.35) * dx_scale, _rand_float(rng, -0.65, 0.35) * dy_scale],
                [_rand_float(rng, -0.35, 0.65) * dx_scale, _rand_float(rng, -0.65, 0.35) * dy_scale],
            ],
            dtype=np.float32,
        )
        dst += jitter
    else:  # extreme
        jitter = np.array(
            [
                [_rand_float(rng, -0.25, 0.90) * dx_scale, _rand_float(rng, -0.25, 0.85) * dy_scale],
                [_rand_float(rng, -0.90, 0.25) * dx_scale, _rand_float(rng, -0.25, 0.85) * dy_scale],
                [_rand_float(rng, -0.90, 0.25) * dx_scale, _rand_float(rng, -0.85, 0.25) * dy_scale],
                [_rand_float(rng, -0.25, 0.90) * dx_scale, _rand_float(rng, -0.85, 0.25) * dy_scale],
            ],
            dtype=np.float32,
        )
        dst += jitter

    # Shift dst to positive coordinates and fit the entire warped quad without clipping
    min_xy = dst.min(axis=0)
    dst -= min_xy
    max_xy = dst.max(axis=0)
    nw = max(16, int(math.ceil(max_xy[0])) + 1)
    nh = max(16, int(math.ceil(max_xy[1])) + 1)

    # Cap expansion so extreme warps don't explode memory
    max_scale = 1.55
    if nw > w * max_scale or nh > h * max_scale:
        sc = min(w * max_scale / nw, h * max_scale / nh)
        dst *= sc
        nw = max(16, int(math.ceil(dst[:, 0].max())) + 1)
        nh = max(16, int(math.ceil(dst[:, 1].max())) + 1)

    # Guard against degenerate/self-intersecting quads (minimum edge lengths)
    top_w = float(np.linalg.norm(dst[1] - dst[0]))
    bot_w = float(np.linalg.norm(dst[2] - dst[3]))
    left_h = float(np.linalg.norm(dst[3] - dst[0]))
    right_h = float(np.linalg.norm(dst[2] - dst[1]))
    if min(top_w, bot_w) < w * 0.28 or min(left_h, right_h) < h * 0.28:
        return img

    M = cv2.getPerspectiveTransform(src, dst)
    if border_mode is None:
        border_mode = cv2.BORDER_CONSTANT if _rand_bool(rng, 0.78) else cv2.BORDER_REPLICATE
    kw = {"flags": cv2.INTER_LINEAR, "borderMode": border_mode}
    if border_mode == cv2.BORDER_CONSTANT:
        kw["borderValue"] = _border_fill_value(img) if border_value is None else border_value
    return cv2.warpPerspective(img, M, (nw, nh), **kw)


def warp_curved_bgr(
    img,
    strength: float | None = None,
    *,
    mode: str = "auto",
    border_mode: int = cv2.BORDER_REPLICATE,
    border_value=None,
    rng=None,
):
    """Apply smooth curved page-curl, barrel/pincushion, or wave remap using cv2.remap."""
    rng = _as_rng(rng)
    h, w = img.shape[:2]
    if min(h, w) < 24:
        return img

    chosen = str(mode).lower()
    if chosen == "auto" or chosen not in _CURVE_MODES:
        chosen = _rand_choice(rng, _CURVE_MODES, p=[0.30, 0.20, 0.20, 0.12, 0.18])

    s = float(np.clip(strength if strength is not None else _rand_float(rng, 0.04, 0.14), 0.0, 0.28))
    if s < 1e-3:
        return img

    sign = 1.0 if _rand_bool(rng, 0.5) else -1.0
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)

    if chosen == "curl_x":
        # Vertical columns bow smoothly left/right like a bound manga page near the gutter
        dx = sign * s * (1.0 - ys * ys) * (w * 0.5)
        map_x = (np.arange(w, dtype=np.float32)[None, :] + dx[:, None]).astype(np.float32)
        map_y = np.broadcast_to(np.arange(h, dtype=np.float32)[:, None], (h, w)).copy()
    elif chosen == "curl_y":
        dy = sign * s * (1.0 - xs * xs) * (h * 0.5)
        map_x = np.broadcast_to(np.arange(w, dtype=np.float32)[None, :], (h, w)).copy()
        map_y = (np.arange(h, dtype=np.float32)[:, None] + dy[None, :]).astype(np.float32)
    elif chosen in ("barrel", "pincushion"):
        k = (s * 1.6) if chosen == "barrel" else (-s * 1.3)
        xx = xs[None, :]
        yy = ys[:, None]
        r2 = xx * xx + yy * yy
        factor = 1.0 + k * r2
        map_x = ((xx * factor + 1.0) * 0.5 * (w - 1)).astype(np.float32)
        map_y = ((yy * factor + 1.0) * 0.5 * (h - 1)).astype(np.float32)
    else:  # wave
        freq = _rand_float(rng, 0.75, 1.85)
        phase = _rand_float(rng, 0.0, 2.0 * math.pi)
        if _rand_bool(rng, 0.65):
            dx = np.sin(ys * math.pi * freq + phase) * (s * w * 0.28)
            map_x = (np.arange(w, dtype=np.float32)[None, :] + dx[:, None]).astype(np.float32)
            map_y = np.broadcast_to(np.arange(h, dtype=np.float32)[:, None], (h, w)).copy()
        else:
            dy = np.sin(xs * math.pi * freq + phase) * (s * h * 0.28)
            map_x = np.broadcast_to(np.arange(w, dtype=np.float32)[None, :], (h, w)).copy()
            map_y = (np.arange(h, dtype=np.float32)[:, None] + dy[None, :]).astype(np.float32)

    kw = {"interpolation": cv2.INTER_LINEAR, "borderMode": border_mode}
    if border_mode == cv2.BORDER_CONSTANT:
        kw["borderValue"] = _border_fill_value(img) if border_value is None else border_value
    return cv2.remap(img, map_x, map_y, **kw)


def draw_spiky_bubble_edge_bgr(img, *, rng=None, ink_color=None, bg_color=None, ink_box=None):
    """Draw organic spiky/lobed manga bubble edges encroaching on corners & margins.

    Strictly non-glyph geometric shapes (never draws letters or numbers).
    When ``ink_box=(x0, y0, x1, y1)`` is supplied, spikes stay outside the text box
    so they frame the crop tightly without ever obliterating corner glyphs.
    """
    rng = _as_rng(rng)
    out = img.copy()
    h, w = out.shape[:2]
    if min(h, w) < 40:
        return out

    is_gray = out.ndim == 2
    border_val = _border_fill_value(out)
    border_lum = (
        float(border_val)
        if is_gray
        else float(0.114 * border_val[0] + 0.587 * border_val[1] + 0.299 * border_val[2])
    )
    is_dark_bg = border_lum < 120.0

    if ink_color is None:
        v = _rand_int(rng, 225, 255) if is_dark_bg else _rand_int(rng, 0, 28)
        ink_col = v if is_gray else (v, v, v)
    else:
        ink_col = ink_color
    if bg_color is None:
        bv = _rand_int(rng, 10, 32) if is_dark_bg else 255
        fill_col = bv if is_gray else (bv, bv, bv)
    else:
        fill_col = bg_color

    # Determine safe corner padding outside ink_box (or pad canvas slightly if text hugs the edge)
    safe_margin = max(14, int(round(min(h, w) * _rand_float(rng, 0.045, 0.075))))
    if ink_box is not None:
        bx0, by0, bx1, by1 = (int(v) for v in ink_box)
        pad_l = max(0, safe_margin - bx0)
        pad_t = max(0, safe_margin - by0)
        pad_r = max(0, safe_margin - (w - bx1))
        pad_b = max(0, safe_margin - (h - by1))
        if pad_l or pad_t or pad_r or pad_b:
            out = cv2.copyMakeBorder(
                out, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=fill_col
            )
            h, w = out.shape[:2]
            bx0 += pad_l
            bx1 += pad_l
            by0 += pad_t
            by1 += pad_t
        max_x_l, max_x_r = max(6, bx0 - 2), max(6, w - bx1 - 2)
        max_y_t, max_y_b = max(6, by0 - 2), max(6, h - by1 - 2)
    else:
        max_x_l = max_x_r = max_y_t = max_y_b = max(8, int(min(h, w) * 0.06))

    th = max(2, int(round(min(h, w) * _rand_float(rng, 0.005, 0.011))))
    margin_pad = th + 2
    max_x_l = max_x_l - margin_pad if ink_box is not None else max_x_l
    max_x_r = max_x_r - margin_pad if ink_box is not None else max_x_r
    max_y_t = max_y_t - margin_pad if ink_box is not None else max_y_t
    max_y_b = max_y_b - margin_pad if ink_box is not None else max_y_b
    corners = _rand_int(rng, 2, 5)
    chosen_corners = [0, 1, 2, 3]
    if hasattr(rng, "permutation"):
        chosen_corners = list(rng.permutation(chosen_corners)[:corners])
    else:
        rng.shuffle(chosen_corners)
        chosen_corners = chosen_corners[:corners]

    do_hatch = _rand_bool(rng, 0.65)
    for c_idx in chosen_corners:
        cx0 = 0.0 if c_idx in (0, 3) else float(w - 1)
        cy0 = 0.0 if c_idx in (0, 1) else float(h - 1)
        sx = 1.0 if c_idx in (0, 3) else -1.0
        sy = 1.0 if c_idx in (0, 1) else -1.0
        corner_max_x = max_x_l if c_idx in (0, 3) else max_x_r
        corner_max_y = max_y_t if c_idx in (0, 1) else max_y_b
        # Spikes can stretch dramatically along the outer edge while keeping inward depth outside the text box!
        span_x = min(w * _rand_float(rng, 0.14, 0.28), max(corner_max_x * 2.2, 24.0))
        span_y = min(h * _rand_float(rng, 0.14, 0.28), max(corner_max_y * 2.2, 24.0))
        n_lobes = _rand_int(rng, 3, 7)
        pts = [(int(cx0), int(cy0))]
        for k in range(n_lobes * 2 + 1):
            t = k / float(n_lobes * 2)
            ang = t * (math.pi * 0.5)
            rad = _rand_float(rng, 0.72, 1.15) if (k % 2 == 0) else _rand_float(rng, 0.30, 0.56)
            dx = math.cos(ang) * span_x * rad
            dy = math.sin(ang) * span_y * rad
            # Keep the entire lobe (including AA stroke width) outside the ink_box!
            if ink_box is not None and dx > corner_max_x and dy > corner_max_y:
                if dx / max(1.0, corner_max_x) < dy / max(1.0, corner_max_y):
                    dx = max(0.0, corner_max_x * _rand_float(rng, 0.60, 0.96))
                else:
                    dy = max(0.0, corner_max_y * _rand_float(rng, 0.60, 0.96))
            px = cx0 + sx * dx
            py = cy0 + sy * dy
            pts.append((int(np.clip(px, 0, w - 1)), int(np.clip(py, 0, h - 1))))
        poly = np.array(pts, dtype=np.int32)
        if ink_box is not None:
            # Draw onto a corner mask and punch out ink_box so connecting segments can never clip glyphs
            lobe_layer = out.copy()
            cv2.fillPoly(lobe_layer, [poly], fill_col)
            if do_hatch:
                mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(mask, [poly], 255)
                x0, y0, bw, bh = cv2.boundingRect(mask)
                step = max(4, th * 2 + 2)
                hatch = np.zeros_like(mask)
                for off in range(-bh, bw + bh, step):
                    cv2.line(hatch, (x0 + off, y0), (x0 + off - bh, y0 + bh), 255, max(1, th // 2))
                lobe_layer[(mask > 0) & (hatch > 0)] = ink_col
            cv2.polylines(lobe_layer, [poly], True, ink_col, th, lineType=cv2.LINE_AA)
            lobe_layer[by0:by1, bx0:bx1] = out[by0:by1, bx0:bx1]
            out = lobe_layer
        else:
            cv2.fillPoly(out, [poly], fill_col)
            if do_hatch:
                mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(mask, [poly], 255)
                x0, y0, bw, bh = cv2.boundingRect(mask)
                step = max(4, th * 2 + 2)
                hatch = np.zeros_like(mask)
                for off in range(-bh, bw + bh, step):
                    cv2.line(hatch, (x0 + off, y0), (x0 + off - bh, y0 + bh), 255, max(1, th // 2))
                out[(mask > 0) & (hatch > 0)] = ink_col
            cv2.polylines(out, [poly], True, ink_col, th, lineType=cv2.LINE_AA)
    return out


def draw_frame_border_bgr(img, *, rng=None):
    """Draw thin detector/margin border lines or panel rules along crop edges."""
    rng = _as_rng(rng)
    out = img.copy()
    h, w = out.shape[:2]
    is_gray = out.ndim == 2
    if not is_gray and _rand_bool(rng, 0.45):
        # Thin colored crop/box margin (e.g. pink/red/blue/gray)
        col = _rand_choice(rng, [(180, 140, 240), (140, 140, 235), (210, 175, 130), (160, 160, 160)])
        th = 1 if min(h, w) < 300 else _rand_int(rng, 1, 3)
        pad = _rand_int(rng, 1, max(3, min(h, w) // 40))
        cv2.rectangle(out, (pad, pad), (w - 1 - pad, h - 1 - pad), col, th)
    else:
        v = _rand_int(rng, 0, 50)
        col = v if is_gray else (v, v, v)
        th = max(1, _rand_int(rng, 1, max(2, min(h, w) // 90)))
        if _rand_bool(rng, 0.55):
            pad = _rand_int(rng, 0, max(2, min(h, w) // 45))
            cv2.rectangle(out, (pad, pad), (w - 1 - pad, h - 1 - pad), col, th)
        else:
            # 1-2 panel rule lines touching edges
            sides = _rand_int(rng, 1, 3)
            for s in range(sides):
                side = _rand_int(rng, 0, 4)
                off = _rand_int(rng, 0, max(2, min(h, w) // 45))
                if side == 0:
                    cv2.line(out, (0, off), (w - 1, off), col, th)
                elif side == 1:
                    cv2.line(out, (0, h - 1 - off), (w - 1, h - 1 - off), col, th)
                elif side == 2:
                    cv2.line(out, (off, 0), (off, h - 1), col, th)
                else:
                    cv2.line(out, (w - 1 - off, 0), (w - 1 - off, h - 1), col, th)
    return out


def apply_gutter_shadow_bgr(img, strength: float | None = None, *, rng=None):
    """Apply directional book-spine / uneven lighting shadow gradient across the crop."""
    rng = _as_rng(rng)
    h, w = img.shape[:2]
    s = float(np.clip(strength if strength is not None else _rand_float(rng, 0.14, 0.42), 0.0, 0.65))
    if s < 1e-3:
        return img
    side = _rand_int(rng, 0, 4)
    if side in (0, 1):
        t = np.linspace(0.0, 1.0, w, dtype=np.float32)
        if side == 1:
            t = 1.0 - t
        falloff = np.power(np.clip(1.0 - t * _rand_float(rng, 1.4, 2.8), 0.0, 1.0), _rand_float(rng, 1.3, 2.6))
        shade = (1.0 - s * falloff)[None, :]
    else:
        t = np.linspace(0.0, 1.0, h, dtype=np.float32)
        if side == 3:
            t = 1.0 - t
        falloff = np.power(np.clip(1.0 - t * _rand_float(rng, 1.4, 2.8), 0.0, 1.0), _rand_float(rng, 1.3, 2.6))
        shade = (1.0 - s * falloff)[:, None]
    if img.ndim == 3:
        out = img.astype(np.float32) * shade[..., None]
    else:
        out = img.astype(np.float32) * shade
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_motion_blur_bgr(img, ksize: int | None = None, angle_deg: float | None = None, *, rng=None):
    """Apply mild-to-moderate directional linear motion blur."""
    rng = _as_rng(rng)
    k = int(ksize) if ksize is not None else _rand_choice(rng, (3, 5, 7))
    if k < 3:
        return img
    if k % 2 == 0:
        k += 1
    ang = float(angle_deg) if angle_deg is not None else _rand_float(rng, 0.0, 180.0)
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), ang, 1.0)
    kernel = cv2.warpAffine(kernel, M, (k, k))
    s = float(kernel.sum())
    if s > 1e-6:
        kernel /= s
    return cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REPLICATE)


def apply_hard_warps_bgr(
    img,
    params: dict,
    *,
    is_clean: bool = False,
    draw_bubble: bool = False,
    ink_box=None,
    rng=None,
):
    """Apply border artifacts (pre-warp) + perspective/curve/rotate/shadow/motion blur."""
    rng = _as_rng(rng)
    out = img
    applied: dict = {}

    hard_warp = bool(params.get("hard_warp", False))

    # Capture clean page/bubble border color BEFORE drawing spiky corner lobes so warps never smear corner ink
    base_border_val = _border_fill_value(out)
    clean_warp_kw = {"border_mode": cv2.BORDER_CONSTANT, "border_value": base_border_val}

    # 1. Pre-warp border artifacts so they distort physically together with the text
    frame_opt = params.get("frame_border", None)
    if bool(frame_opt):
        out = draw_frame_border_bgr(out, rng=rng)
        applied["frame_border"] = True

    spiky_opt = params.get("spiky_border", None)
    use_spiky = bool(spiky_opt) if spiky_opt is not None else (
        (not is_clean) and draw_bubble and _rand_bool(rng, NATIVE_SPIKY_BORDER_PROB)
    )
    if use_spiky:
        out = draw_spiky_bubble_edge_bgr(out, rng=rng, ink_box=ink_box)
        applied["spiky_border"] = True

    warp_border_kw = clean_warp_kw if (use_spiky or is_clean) else {}

    # 2. Optional whole-crop rotation (affine, unclipped)
    rot_opt = params.get("block_rotate", 0.0)
    rot_deg = float(rot_opt) if rot_opt else 0.0
    if rot_deg:
        out = rotate_crop_bgr(out, rot_deg, **warp_border_kw)
        applied["block_rotate"] = round(rot_deg, 2)

    # 3. Curved page-curl / barrel / wave warp
    curve_opt = params.get("warp_curve", None)
    if curve_opt is None:
        curve_prob = 0.45 if hard_warp else (0.04 if is_clean else NATIVE_CURVE_PROB)
        use_curve = _rand_bool(rng, curve_prob)
        curve_strength = None
    elif isinstance(curve_opt, bool):
        use_curve = curve_opt
        curve_strength = None
    else:
        curve_strength = float(curve_opt)
        use_curve = curve_strength > 1e-3
    if use_curve:
        curve_mode = str(params.get("warp_curve_mode", "auto"))
        out = warp_curved_bgr(out, strength=curve_strength, mode=curve_mode, rng=rng, **warp_border_kw)
        applied["warp_curve"] = curve_mode if curve_strength is None else round(curve_strength, 3)

    # 4. Full 4-corner perspective warp
    persp_opt = params.get("perspective", None)
    if persp_opt is None:
        persp_prob = 0.78 if hard_warp else (0.06 if is_clean else NATIVE_PERSPECTIVE_PROB)
        use_persp = _rand_bool(rng, persp_prob)
        persp_strength = _rand_float(rng, 0.14, 0.32) if (use_persp and hard_warp) else None
    elif isinstance(persp_opt, bool):
        use_persp = persp_opt
        persp_strength = _rand_float(rng, 0.14, 0.32) if (use_persp and hard_warp) else None
    else:
        persp_strength = float(persp_opt)
        use_persp = persp_strength > 1e-3
    if use_persp:
        persp_mode = str(params.get("perspective_mode", "auto"))
        out = warp_perspective_bgr(out, strength=persp_strength, mode=persp_mode, rng=rng, **warp_border_kw)
        applied["perspective"] = persp_mode if persp_strength is None else round(persp_strength, 3)

    # 5. Binding-gutter shadow / uneven lighting
    gs_opt = params.get("gutter_shadow", None)
    if gs_opt is None:
        gs_prob = 0.42 if hard_warp else (0.08 if is_clean else NATIVE_GUTTER_SHADOW_PROB)
        use_gs = _rand_bool(rng, gs_prob)
        gs_strength = None
    elif isinstance(gs_opt, bool):
        use_gs = gs_opt
        gs_strength = None
    else:
        gs_strength = float(gs_opt)
        use_gs = gs_strength > 1e-3
    if use_gs:
        # Soften shadow when combined with photocopy crush so outer columns stay readable
        if gs_strength is None and params.get("photocopy"):
            gs_strength = _rand_float(rng, 0.10, 0.24)
        out = apply_gutter_shadow_bgr(out, strength=gs_strength, rng=rng)
        applied["gutter_shadow"] = True

    # 6. Directional motion blur
    mb_opt = params.get("motion_blur", None)
    if mb_opt is None:
        mb_prob = 0.16 if hard_warp else (0.0 if is_clean else NATIVE_MOTION_BLUR_PROB)
        use_mb = _rand_bool(rng, mb_prob)
        mb_k = None
    elif isinstance(mb_opt, bool):
        use_mb = mb_opt
        mb_k = None
    else:
        mb_k = int(mb_opt)
        use_mb = mb_k >= 3
    if use_mb:
        out = apply_motion_blur_bgr(out, ksize=mb_k, rng=rng)
        applied["motion_blur"] = True

    # 7. Real-world scan / print / camera edge-case artifacts
    out, scan_applied = apply_scan_edgecase_artifacts_bgr(out, params, is_clean=is_clean, rng=rng)
    if scan_applied:
        applied.update(scan_applied)

    # 8. Extended stress artifacts (bouten handled in render_text; image-level hooks here)
    from manga_ocr_dev.synthetic_data_generator.edgecases_extra import (
        apply_backpage_bleed_bgr,
        apply_chroma_bleed_bgr,
        apply_edge_bleed_bgr,
        apply_ink_weight_stress_bgr,
        draw_narration_bar_bgr,
        draw_split_subbubble_bgr,
    )

    if params.get("narration_bar"):
        nb_style = str(params["narration_bar"])
        if nb_style not in ("underline", "double_rule"):
            nb_style = "underline"
        out = draw_narration_bar_bgr(
            out,
            vertical=bool(params.get("vertical", True)),
            ink_box=ink_box,
            style=nb_style,
            rng=rng,
        )
        applied["narration_bar"] = nb_style

    if params.get("split_bubble"):
        out = draw_split_subbubble_bgr(out, ink_box=ink_box, rng=rng)
        applied["split_bubble"] = True

    bp_opt = params.get("backpage_bleed")
    if bp_opt:
        bp_s = None if isinstance(bp_opt, bool) else float(bp_opt)
        out = apply_backpage_bleed_bgr(out, strength=bp_s, rng=rng)
        applied["backpage_bleed"] = True

    iw_opt = params.get("ink_weight")
    if iw_opt:
        iw_mode = iw_opt if isinstance(iw_opt, str) else "auto"
        out = apply_ink_weight_stress_bgr(out, mode=iw_mode, rng=rng)
        applied["ink_weight"] = iw_mode

    if params.get("edge_bleed"):
        out = apply_edge_bleed_bgr(out, rng=rng)
        applied["edge_bleed"] = True

    if params.get("chroma_bleed") and out.ndim == 3:
        out = apply_chroma_bleed_bgr(out, rng=rng)
        applied["chroma_bleed"] = True

    return out, applied


# -----------------------------------------------------------------------------
# Non-round manga bubble contours & real-world scan/print/camera artifacts
# -----------------------------------------------------------------------------
BUBBLE_STYLES = ("round", "shout", "thought", "whisper", "tremble")

_BAYER_4X4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    + 0.5
) / 16.0


def draw_bubble_shape_bgra(
    shape: tuple[int, int],
    box: tuple[int, int, int, int],
    style: str,
    fill_rgba: tuple[int, int, int, int],
    contour_rgba: tuple[int, int, int, int],
    thickness: int,
    *,
    rng=None,
) -> np.ndarray:
    """Draw a manga speech bubble contour onto a transparent BGRA canvas.

    Supports ``shout`` (starburst jagged), ``thought`` (scalloped cloud + tail dots),
    ``whisper`` (dashed/dotted ellipse), and ``tremble`` (hand-trembled double wavy outline).
    """
    rng = _as_rng(rng)
    h, w = int(shape[0]), int(shape[1])
    xmin, ymin, xmax, ymax = (int(v) for v in box)
    cx = (xmin + xmax) * 0.5
    cy = (ymin + ymax) * 0.5
    rx = max(8.0, (xmax - xmin) * 0.5)
    ry = max(8.0, (ymax - ymin) * 0.5)
    th = max(1, int(thickness))
    canvas = np.zeros((h, w, 4), dtype=np.uint8)

    if style == "shout":
        # Jagged starburst bubble with alternating inner/outer spikes hugging outside the text box
        n_spikes = _rand_int(rng, 14, 24)
        pts = []
        for i in range(n_spikes * 2):
            ang = 2.0 * math.pi * i / (n_spikes * 2) + _rand_float(rng, -0.06, 0.06)
            if i % 2 == 0:
                k = _rand_float(rng, 1.06, 1.28)
            else:
                k = _rand_float(rng, 0.88, 0.99)
            px = cx + math.cos(ang) * rx * k
            py = cy + math.sin(ang) * ry * k
            pts.append((int(np.clip(px, 1, w - 2)), int(np.clip(py, 1, h - 2))))
        poly = np.array(pts, dtype=np.int32)
        cv2.fillPoly(canvas, [poly], fill_rgba, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [poly], True, contour_rgba, th, lineType=cv2.LINE_AA)
        return canvas

    if style == "thought":
        # Fluffy scalloped cloud built from overlapping circles around the ellipse perimeter
        n_lobes = _rand_int(rng, 10, 16)
        base_r = max(10.0, min(rx, ry) * _rand_float(rng, 0.28, 0.42))
        lobe_centers = []
        lobe_radii = []
        for i in range(n_lobes):
            ang = 2.0 * math.pi * i / n_lobes + _rand_float(rng, -0.08, 0.08)
            lx = int(np.clip(cx + math.cos(ang) * rx * 0.84, base_r * 0.5, w - 1 - base_r * 0.5))
            ly = int(np.clip(cy + math.sin(ang) * ry * 0.84, base_r * 0.5, h - 1 - base_r * 0.5))
            lr = max(6, int(round(base_r * _rand_float(rng, 0.78, 1.18))))
            lobe_centers.append((lx, ly))
            lobe_radii.append(lr)
        # Draw outer contour ring first, then inner fill, producing a crisp merged cloud outline!
        for (lx, ly), lr in zip(lobe_centers, lobe_radii):
            cv2.circle(canvas, (lx, ly), lr + th, contour_rgba, -1, lineType=cv2.LINE_AA)
        cv2.ellipse(
            canvas,
            (int(cx), int(cy)),
            (max(4, int(rx * 0.86) + th), max(4, int(ry * 0.86) + th)),
            0, 0, 360, contour_rgba, -1, lineType=cv2.LINE_AA,
        )
        for (lx, ly), lr in zip(lobe_centers, lobe_radii):
            cv2.circle(canvas, (lx, ly), lr, fill_rgba, -1, lineType=cv2.LINE_AA)
        cv2.ellipse(
            canvas,
            (int(cx), int(cy)),
            (max(4, int(rx * 0.86)), max(4, int(ry * 0.86))),
            0, 0, 360, fill_rgba, -1, lineType=cv2.LINE_AA,
        )
        return canvas

    if style == "whisper":
        # Dashed/dotted oval bubble outline for quiet/whispered speech
        cv2.ellipse(
            canvas,
            (int(cx), int(cy)),
            (max(4, int(rx)), max(4, int(ry))),
            0, 0, 360, fill_rgba, -1, lineType=cv2.LINE_AA,
        )
        n_segs = _rand_int(rng, 22, 38)
        duty = _rand_float(rng, 0.42, 0.62)
        step_deg = 360.0 / n_segs
        for i in range(n_segs):
            a0 = i * step_deg
            a1 = a0 + step_deg * duty
            cv2.ellipse(
                canvas,
                (int(cx), int(cy)),
                (max(4, int(rx)), max(4, int(ry))),
                0, a0, a1, contour_rgba, th, lineType=cv2.LINE_AA,
            )
        return canvas

    # tremble: hand-trembled wavy (optionally double-stroked) panic/fear bubble
    n_pts = 72
    freq1 = _rand_int(rng, 5, 11)
    freq2 = _rand_int(rng, 13, 21)
    ph1 = _rand_float(rng, 0.0, 2.0 * math.pi)
    ph2 = _rand_float(rng, 0.0, 2.0 * math.pi)
    amp = _rand_float(rng, 0.025, 0.065)
    pts = []
    for i in range(n_pts):
        ang = 2.0 * math.pi * i / n_pts
        wob = 1.0 + amp * (0.65 * math.sin(freq1 * ang + ph1) + 0.35 * math.sin(freq2 * ang + ph2))
        px = cx + math.cos(ang) * rx * wob
        py = cy + math.sin(ang) * ry * wob
        pts.append((int(np.clip(px, 1, w - 2)), int(np.clip(py, 1, h - 2))))
    poly = np.array(pts, dtype=np.int32)
    cv2.fillPoly(canvas, [poly], fill_rgba, lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [poly], True, contour_rgba, th, lineType=cv2.LINE_AA)
    if _rand_bool(rng, 0.55):
        # Secondary faint trembled outer echo line
        pts2 = []
        off = _rand_float(rng, 2.5, 5.5)
        for i in range(n_pts):
            ang = 2.0 * math.pi * i / n_pts
            wob = 1.0 + amp * 1.15 * math.sin((freq1 + 2) * ang + ph2)
            px = cx + math.cos(ang) * (rx * wob + off)
            py = cy + math.sin(ang) * (ry * wob + off)
            pts2.append((int(np.clip(px, 1, w - 2)), int(np.clip(py, 1, h - 2))))
        cv2.polylines(
            canvas, [np.array(pts2, dtype=np.int32)], True, contour_rgba, max(1, th - 1), lineType=cv2.LINE_AA
        )
    return canvas


def draw_panel_gutter_bgr(img, *, rng=None):
    """Draw a realistic adjacent-panel gutter strip (solid black/gray or screentone) on 1-2 outer edges."""
    rng = _as_rng(rng)
    out = img.copy()
    h, w = out.shape[:2]
    is_gray = out.ndim == 2
    n_sides = _rand_int(rng, 1, 3)
    for _ in range(n_sides):
        side = _rand_int(rng, 0, 4)
        strip = max(3, int(round(min(h, w) * _rand_float(rng, 0.015, 0.045))))
        if _rand_bool(rng, 0.72):
            v = _rand_int(rng, 0, 26)
        else:
            v = _rand_int(rng, 95, 165)
        col = v if is_gray else (v, v, v)
        if side == 0:
            out[:strip, :] = col
        elif side == 1:
            out[h - strip :, :] = col
        elif side == 2:
            out[:, :strip] = col
        else:
            out[:, w - strip :] = col
    return out


def apply_moire_bgr(img, strength: float | None = None, *, rng=None):
    """Simulate scanner halftone moiré beating interference (dual angled sine waves)."""
    rng = _as_rng(rng)
    h, w = img.shape[:2]
    s = float(np.clip(strength if strength is not None else _rand_float(rng, 0.06, 0.18), 0.0, 0.35))
    if s < 1e-3:
        return img
    p1 = _rand_float(rng, 4.5, 11.5)
    p2 = p1 * _rand_float(rng, 1.04, 1.22)
    ang1 = _rand_float(rng, 0.0, math.pi)
    ang2 = ang1 + _rand_float(rng, 0.08, 0.32)
    xx = np.arange(w, dtype=np.float32)[None, :]
    yy = np.arange(h, dtype=np.float32)[:, None]
    u1 = (xx * math.cos(ang1) + yy * math.sin(ang1)) * np.float32(2.0 * math.pi / p1)
    u2 = (xx * math.cos(ang2) + yy * math.sin(ang2)) * np.float32(2.0 * math.pi / p2)
    pat = np.float32(0.5) * (np.sin(u1) * np.sin(u2) + np.float32(1.0))
    mod = np.float32(1.0) - np.float32(s) * pat
    if img.ndim == 3:
        return np.clip(img.astype(np.float32) * mod[..., None], 0, 255).astype(np.uint8)
    return np.clip(img.astype(np.float32) * mod, 0, 255).astype(np.uint8)


def apply_fold_crease_bgr(img, strength: float | None = None, *, rng=None):
    """Simulate a paper fold / magazine crease ridge (bright highlight + dark shadow band)."""
    rng = _as_rng(rng)
    h, w = img.shape[:2]
    if min(h, w) < 32:
        return img
    s = float(np.clip(strength if strength is not None else _rand_float(rng, 18.0, 52.0), 0.0, 90.0))
    if s < 1.0:
        return img
    if _rand_bool(rng, 0.5):
        # Mostly vertical or slightly angled crease
        ang = _rand_float(rng, -0.28, 0.28)
        cx = _rand_float(rng, w * 0.22, w * 0.78)
        cy = h * 0.5
        nx, ny = math.cos(ang), math.sin(ang)
    else:
        ang = _rand_float(rng, -0.28, 0.28)
        cx = w * 0.5
        cy = _rand_float(rng, h * 0.22, h * 0.78)
        nx, ny = -math.sin(ang), math.cos(ang)
    width = _rand_float(rng, max(2.0, min(h, w) * 0.012), max(5.0, min(h, w) * 0.045))
    xx = (np.arange(w, dtype=np.float32) - np.float32(cx))[None, :]
    yy = (np.arange(h, dtype=np.float32) - np.float32(cy))[:, None]
    d = xx * np.float32(nx) + yy * np.float32(ny)
    # Derivative-of-Gaussian ridge: dark valley beside bright crest!
    ridge = -(d / np.float32(width)) * np.exp(-(d * d) / np.float32(2.0 * width * width)) * np.float32(1.65 * s)
    if img.ndim == 3:
        return np.clip(img.astype(np.float32) + ridge[..., None], 0, 255).astype(np.uint8)
    return np.clip(img.astype(np.float32) + ridge, 0, 255).astype(np.uint8)


def apply_dust_and_scratches_bgr(img, density: float | None = None, *, rng=None):
    """Add sparse scanner dust specks, fibers, and hairline vertical/diagonal scratches."""
    rng = _as_rng(rng)
    out = img.copy()
    h, w = out.shape[:2]
    is_gray = out.ndim == 2
    d = float(np.clip(density if density is not None else _rand_float(rng, 0.35, 1.0), 0.1, 2.0))
    area_scale = max(0.5, min(3.0, (h * w) / (256.0 * 256.0)))
    n_specks = int(round(_rand_int(rng, 5, 18) * d * area_scale))
    for _ in range(n_specks):
        px = _rand_int(rng, 0, w)
        py = _rand_int(rng, 0, h)
        r = _rand_choice(rng, (1, 1, 1, 2))
        v = _rand_int(rng, 0, 55) if _rand_bool(rng, 0.72) else _rand_int(rng, 215, 255)
        col = v if is_gray else (v, v, v)
        cv2.circle(out, (px, py), r, col, -1)
    n_scratches = _rand_int(rng, 1, 3) if _rand_bool(rng, 0.55) else 0
    for _ in range(n_scratches):
        x0 = _rand_int(rng, 0, w)
        y0 = _rand_int(rng, 0, h // 3)
        x1 = int(np.clip(x0 + _rand_int(rng, -18, 19), 0, w - 1))
        y1 = int(np.clip(y0 + _rand_int(rng, h // 4, h), 0, h - 1))
        v = _rand_int(rng, 0, 70) if _rand_bool(rng, 0.5) else _rand_int(rng, 200, 255)
        col = v if is_gray else (v, v, v)
        cv2.line(out, (x0, y0), (x1, y1), col, 1, lineType=cv2.LINE_AA)
    return out


def apply_ordered_dither_bgr(img, strength: float | None = None):
    """Apply subtle 4x4 Bayer ordered halftone dithering (older scan/gif/web comic look)."""
    h, w = img.shape[:2]
    s = float(np.clip(strength if strength is not None else 0.35, 0.0, 0.85))
    if s < 1e-3:
        return img
    tile = np.tile(_BAYER_4X4, ((h + 3) // 4, (w + 3) // 4))[:h, :w]
    spread = np.float32(s * 96.0)
    f = img.astype(np.float32)
    t_off = (tile - np.float32(0.5)) * spread
    if f.ndim == 3:
        f = f + t_off[..., None]
    else:
        f = f + t_off
    # Soft 2-4 level quantization keeps small glyphs legible while giving crisp dither texture
    dithered = np.where(f >= 128.0, 255.0, 0.0).astype(np.float32)
    out = f * (1.0 - s * 0.55) + dithered * (s * 0.55)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_photocopy_threshold_bgr(img, *, rng=None, allow_dither: bool = True):
    """Simulate harsh photocopied / 1-bit-ish doujin scan (bleach/dropout or heavy ink bleed)."""
    rng = _as_rng(rng)
    f = img.astype(np.float32)
    gamma = _rand_float(rng, 0.55, 0.82) if _rand_bool(rng, 0.55) else _rand_float(rng, 1.25, 1.85)
    out_f = np.power(np.clip(f / 255.0, 0.0, 1.0), gamma) * 255.0
    gain = _rand_float(rng, 1.35, 2.25)
    pivot = _rand_float(rng, 108.0, 162.0)
    out = np.clip((out_f - pivot) * gain + 128.0, 0, 255).astype(np.uint8)
    if allow_dither and _rand_bool(rng, 0.35):
        out = apply_ordered_dither_bgr(out, strength=_rand_float(rng, 0.22, 0.45))
    elif _rand_bool(rng, 0.40):
        # Slight wet ink bleed OR dry toner stroke thinning
        k = np.ones((2, 2), np.uint8)
        out = cv2.erode(out, k, iterations=1) if _rand_bool(rng, 0.5) else cv2.dilate(out, k, iterations=1)
    return out


def apply_chromatic_aberration_bgr(img, shift: int | None = None, *, rng=None):
    """Apply subtle RGB channel shift (1-2px) on color crops simulating cheap phone/lens optics."""
    if img.ndim != 3 or img.shape[2] != 3:
        return img
    rng = _as_rng(rng)
    s = int(shift) if shift is not None else _rand_choice(rng, (1, 1, 2))
    if s <= 0:
        return img
    dx = s if _rand_bool(rng, 0.5) else -s
    out = img.copy()
    if dx > 0:
        out[:, dx:, 2] = img[:, :-dx, 2]
        out[:, :-dx, 0] = img[:, dx:, 0]
    else:
        adx = -dx
        out[:, :-adx, 2] = img[:, adx:, 2]
        out[:, adx:, 0] = img[:, :-adx, 0]
    return out


def apply_scan_edgecase_artifacts_bgr(img, params: dict, *, is_clean: bool = False, rng=None):
    """Apply optional moiré, fold crease, scanner dust/scratches, photocopy crush, gutter & lens shift."""
    rng = _as_rng(rng)
    out = img
    applied: dict = {}

    hard_scan = bool(params.get("hard_scan", False))

    gutter_opt = params.get("panel_gutter", None)
    if bool(gutter_opt):
        out = draw_panel_gutter_bgr(out, rng=rng)
        applied["panel_gutter"] = True

    moire_opt = params.get("moire", None)
    if moire_opt is None:
        use_moire = _rand_bool(rng, 0.48 if hard_scan else (0.0 if is_clean else NATIVE_MOIRE_PROB))
        m_str = None
    elif isinstance(moire_opt, bool):
        use_moire = moire_opt
        m_str = None
    else:
        m_str = float(moire_opt)
        use_moire = m_str > 1e-3
    if use_moire:
        out = apply_moire_bgr(out, strength=m_str, rng=rng)
        applied["moire"] = True

    crease_opt = params.get("fold_crease", None)
    if crease_opt is None:
        use_crease = _rand_bool(rng, 0.42 if hard_scan else (0.0 if is_clean else NATIVE_CREASE_PROB))
        c_str = None
    elif isinstance(crease_opt, bool):
        use_crease = crease_opt
        c_str = None
    else:
        c_str = float(crease_opt)
        use_crease = c_str > 1e-3
    if use_crease:
        out = apply_fold_crease_bgr(out, strength=c_str, rng=rng)
        applied["fold_crease"] = True

    dust_opt = params.get("scanner_dust", None)
    if dust_opt is None:
        use_dust = _rand_bool(rng, 0.55 if hard_scan else (0.03 if is_clean else NATIVE_DUST_PROB))
        d_str = None
    elif isinstance(dust_opt, bool):
        use_dust = dust_opt
        d_str = None
    else:
        d_str = float(dust_opt)
        use_dust = d_str > 1e-3
    if use_dust:
        out = apply_dust_and_scratches_bgr(out, density=d_str, rng=rng)
        applied["scanner_dust"] = True

    pc_opt = params.get("photocopy", None)
    if pc_opt is None:
        use_pc = _rand_bool(rng, 0.42 if hard_scan else (0.0 if is_clean else NATIVE_PHOTOCOPY_PROB))
    else:
        use_pc = bool(pc_opt)
    if use_pc:
        out = apply_photocopy_threshold_bgr(out, rng=rng)
        applied["photocopy"] = True

    if params.get("ordered_dither"):
        out = apply_ordered_dither_bgr(out, strength=_rand_float(rng, 0.22, 0.45))
        applied["ordered_dither"] = True

    if out.ndim == 3 and (params.get("chromatic_aberration") or (hard_scan and _rand_bool(rng, 0.30))):
        out = apply_chromatic_aberration_bgr(out, rng=rng)
        applied["chromatic_aberration"] = True

    return out, applied


# =============================================================================
# Targeted ~100k edge-case dataset generator (called by modal/modal_app.py)
# =============================================================================
_RE_VOICABLE_NONSTD_CORE = frozenset("んあいうえおぁぃぅぇぉっゃゅょゎンアイウエオァィゥェォッャュョヮー")
_RE_VOICABLE_NONSTD = frozenset(
    "んあいうえおぁぃぅぇぉゃゅょっゎやゆよわをゐゑなにぬねのまみむめもらりるれろ"
    "ンアイウエオァィゥェォャュョッヮヤユヨワヲヰヱナニヌネノマミムメモラリルレロー"
)


def inject_nonstd_dakuten(
    text: str,
    rng,
    *,
    dakuten_char: str = "゛",
    prob: float = 1.0,
    max_marks: int = 2,
    allow_consonant: bool = True,
    allow_handakuten_prob: float = 0.04,
) -> str:
    """Attach non-standard voicing marks (e.g. ん゛, あ゛, っ゛, ン゛, ー゛) onto eligible kana.

    Never stacks two voicing marks onto the same base character, and preserves
    exact ground-truth alignment because the returned string is drawn verbatim.
    """
    if not text or prob <= 0.0:
        return text
    r_val = float(rng.random()) if hasattr(rng, "random") else float(np.random.random())
    if r_val >= prob:
        return text
    clusters = split_graphemes_with_voicing(text)
    core_elig = [i for i, cl in enumerate(clusters) if len(cl) == 1 and cl in _RE_VOICABLE_NONSTD_CORE]
    all_elig = (
        [i for i, cl in enumerate(clusters) if len(cl) == 1 and cl in _RE_VOICABLE_NONSTD]
        if allow_consonant
        else core_elig
    )
    if not all_elig:
        return text
    use_core = bool(core_elig) and (not allow_consonant or float(rng.random()) < 0.58)
    pool = core_elig if use_core else all_elig
    k = 1 if (len(pool) == 1 or max_marks <= 1 or float(rng.random()) < 0.52) else min(len(pool), int(max_marks))
    chosen = rng.choice(pool, size=k, replace=False)
    for idx in np.atleast_1d(chosen):
        mark = "゜" if (allow_handakuten_prob > 0.0 and float(rng.random()) < allow_handakuten_prob) else dakuten_char
        clusters[int(idx)] = clusters[int(idx)] + mark
    return "".join(clusters)
_RE_STD_VOICED = re.compile(
    r"[がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽゔガギグゲゴザジズゼゾダヂヅデドバビブベボパピプペポヴ]"
)
_RE_WEB_BOILERPLATE = re.compile(r"(?:続きを読む|次の話へ|前の話へ|目次へ|ブックマーク)")

_RE_OPEN_TO_CLOSE = {"「": "」", "『": "』", "（": "）", "(": ")"}
_RE_CLOSE_TO_OPEN = {v: k for k, v in _RE_OPEN_TO_CLOSE.items()}
_RE_HAS_KANA = re.compile(r"[\u3041-\u3096\u30a1-\u30fa]")
_RE_HAS_JP = re.compile(r"[\u3041-\u3096\u30a1-\u30fa\u4e00-\u9fff]")


def _balance_brackets(s: str) -> str:
    if not any(ch in s for ch in "「」『』（）()"):
        return s
    stack: list[int] = []
    drop: set[int] = set()
    for i, ch in enumerate(s):
        if ch in _RE_OPEN_TO_CLOSE:
            stack.append(i)
        elif ch in _RE_CLOSE_TO_OPEN:
            if stack and s[stack[-1]] == _RE_CLOSE_TO_OPEN[ch]:
                stack.pop()
            else:
                drop.add(i)
    drop.update(stack)
    if not drop:
        return s
    return "".join(ch for i, ch in enumerate(s) if i not in drop)


def _clean_jp_line(raw: str) -> str:
    s = raw.strip().strip("\u3000").replace("\t", " ")
    s = re.sub(r"\.{2,}|。{2,}", "…", s)
    s = re.sub(r"[~～]{2,}", "〜", s)
    s = s.replace("~", "〜")
    s = re.sub(
        r"(?<=[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\u3000-\u303f])\s+|\s+(?=[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\u3000-\u303f])",
        "",
        s,
    )  # _RE_CJK_SPACE_EC
    s = _balance_brackets(s).strip()
    # Strip outer quotes if the entire line is wrapped in them
    if len(s) >= 4 and s[0] in ("「", "『") and s[-1] == _RE_OPEN_TO_CLOSE[s[0]]:
        inner = s[1:-1].strip()
        if inner and _balance_brackets(inner) == inner:
            s = inner
    return s


def import_repo_normalizer():
    """Import repo normalize_text if available, else replicate exact NFKC + CJK space stripping."""
    for mod_name in (
        "manga_ocr_dev.data.process_dialogue_and_novels",
        "manga_ocr_dev.data.generate_lines",
        "manga_ocr_dev.data.process_lines",
    ):
        try:
            mod = __import__(mod_name, fromlist=["normalize_text"])
            fn = getattr(mod, "normalize_text", None)
            if callable(fn):
                return fn
        except Exception:
            pass

    cjk_space = re.compile(
        r"(?<=[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\u3000-\u303f])\s+"
        r"|\s+(?=[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\u3000-\u303f])"
    )
    ws_re = re.compile(r"\s+")

    def _fallback_normalize(text: str | None) -> str:
        if not text:
            return ""
        t = unicodedata.normalize("NFKC", str(text))
        t = cjk_space.sub("", t)
        return ws_re.sub(" ", t).strip()

    return _fallback_normalize


def _wrap_passage_to_lines(text: str, min_len: int = 6, max_len: int = 30) -> list[str]:
    """Split a coherent Japanese passage into clean complete sentences/clauses (never mid-word)."""
    aozora_ruby = re.compile(r"｜?([^《\r\n]+)《[^》\r\n]+》")
    aozora_notes = re.compile(r"［＃[^］\r\n]+］")
    sent_split = re.compile(r"(?<=[。！？!?])")
    text = aozora_notes.sub("", aozora_ruby.sub(r"\1", text))

    out: list[str] = []
    for raw_para in text.splitlines():
        para = _clean_jp_line(raw_para)
        if not para or "http" in para or "==" in para or _RE_WEB_BOILERPLATE.search(para) or len(para) < min_len:
            continue
        if not _RE_HAS_KANA.search(para):
            continue
        if len(para) <= max_len:
            out.append(para)
            continue
        for sent in sent_split.split(para):
            sent = _clean_jp_line(sent)
            if not sent or len(sent) < min_len or not _RE_HAS_KANA.search(sent):
                continue
            if len(sent) <= max_len:
                out.append(sent)
            else:
                # Split only on Japanese comma '、' if possible; otherwise skip rather than chop mid-word
                buf = ""
                for part in re.split(r"(?<=、)", sent):
                    if buf and len(buf) + len(part) > max_len:
                        if len(buf) >= min_len:
                            out.append(buf)
                        buf = part
                    else:
                        buf += part
                if min_len <= len(buf) <= max_len:
                    out.append(buf)
    return out


def load_ja_corpora(
    cache_dir: Path,
    *,
    limit_blocks: int = 45_000,
    lines_path: str = "",
    commit_fn=None,
) -> tuple[list[list[str]], list[str], list[str], list[str]]:
    """Return (paragraph_blocks, real_dakuten, real_voiced, real_exclam) harvested from novels & dialogue."""
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    if lines_path and Path(lines_path).is_file():
        p = Path(lines_path)
        if p.suffix == ".parquet":
            tbl = pq.read_table(p)
            col = "line" if "line" in tbl.column_names else tbl.column_names[0]
            rows = [_clean_jp_line(str(x)) for x in tbl[col].to_pylist() if x]
        else:
            rows = [_clean_jp_line(ln) for ln in p.read_text(encoding="utf-8").splitlines()]
        rows = [r for r in rows if 6 <= len(r) <= 30 and _RE_HAS_KANA.search(r)]
        blocks = [rows[i : i + 6] for i in range(0, len(rows) - 5, 6)]
        if blocks:
            print(f"Loaded {len(blocks):,} paragraph blocks from local lines_path={p}")
            return blocks, [], [], []

    cache_dir.mkdir(parents=True, exist_ok=True)
    blk_file = cache_dir / "ja_edgecase_blocks_v5.parquet"
    dak_file = cache_dir / "ja_edgecase_dakuten_v5.parquet"
    voi_file = cache_dir / "ja_edgecase_voiced_v5.parquet"
    exc_file = cache_dir / "ja_edgecase_exclam_v5.parquet"
    if blk_file.is_file() and voi_file.is_file() and exc_file.is_file():
        raw_blks = pq.read_table(blk_file)["lines_json"].to_pylist()
        blocks = [json.loads(x) for x in raw_blks if x]
        d_rows = [str(x) for x in pq.read_table(dak_file)["line"].to_pylist() if x] if dak_file.is_file() else []
        v_rows = [str(x) for x in pq.read_table(voi_file)["line"].to_pylist() if x]
        e_rows = [str(x) for x in pq.read_table(exc_file)["line"].to_pylist() if x]
        if len(blocks) >= 2_000 and len(v_rows) >= 500:
            print(
                f"Reusing cached corpora (v5): {len(blocks):,} blocks, "
                f"{len(d_rows):,} dakuten, {len(v_rows):,} voiced, {len(e_rows):,} exclamations"
            )
            return blocks, d_rows, v_rows, e_rows

    blocks: list[list[str]] = []
    real_dakuten: list[str] = []
    real_voiced: list[str] = []
    real_exclam: list[str] = []
    nonstd_dak_re = re.compile(r"[んあいうえおぁぃぅぇぉンアイウエオ][゛\u3099ﾞ]")

    def _harvest_short(ln: str) -> None:
        if not (2 <= len(ln) <= 9) or re.search(r"[A-Za-z0-9~]", ln):
            return
        if len(real_dakuten) < 35_000 and nonstd_dak_re.search(ln):
            real_dakuten.append(ln)
        elif len(real_voiced) < 40_000 and len(ln) <= 8 and _RE_STD_VOICED.search(ln):
            real_voiced.append(ln)
        elif (
            len(real_exclam) < 60_000
            and len(ln) <= 7
            and any(ch in _RE_VOICABLE_NONSTD for ch in ln)
            and sum(1 for ch in ln if "\u3041" <= ch <= "\u30fa") >= max(2, len(ln) // 2)
        ):
            real_exclam.append(ln)

    def _harvest_block(raw_text: str, cap: int) -> None:
        if not raw_text:
            return
        all_lines = _wrap_passage_to_lines(raw_text, min_len=2, max_len=30)
        for ln in all_lines:
            _harvest_short(ln)
        lines = [ln for ln in all_lines if len(ln) >= 6]
        if len(blocks) >= cap or len(lines) < 3:
            return
        idx = 0
        while idx + 3 <= len(lines) and len(blocks) < cap:
            win = min(len(lines) - idx, 9)
            blocks.append(lines[idx : idx + win])
            idx += max(3, win // 2)

    # Tier 1: OmniAICreator/Japanese-Novels-23M (afterwords + coherent prose + NSFW dakuten)
    try:
        from datasets import load_dataset

        novel_cap = int(limit_blocks * 0.78)
        configs = ("Narou_NSFW", "Kakuyomu", "Narou_SFW", "pixiv", "Hameln")
        per_cfg = max(2_000, novel_cap // len(configs))
        for cfg in configs:
            target = min(novel_cap, len(blocks) + per_cfg)
            try:
                print(f"Streaming Japanese-Novels-23M ({cfg}) [afterwords + prose + dakuten]...")
                ds = load_dataset("OmniAICreator/Japanese-Novels-23M", cfg, split="train", streaming=True)
                for row in ds:
                    for field in ("afterword", "atogaki", "preface", "maegaki", "synopsis"):
                        val = row.get(field)
                        if isinstance(val, str) and val:
                            _harvest_block(val, target)
                    body = row.get("main_text") or row.get("text")
                    if isinstance(body, str) and body:
                        _harvest_block(body[:2500], target)
                    if len(blocks) >= target:
                        break
            except Exception as exc:
                print(f"Japanese-Novels-23M ({cfg}) notice: {exc}")
        print(
            f"Collected {len(blocks):,} blocks, {len(real_dakuten):,} dakuten, "
            f"{len(real_voiced):,} voiced, {len(real_exclam):,} exclamations from novels."
        )
    except Exception as exc:
        print(f"Japanese-Novels-23M streaming notice: {exc}")

    # Tier 2: JustANormalTinkerer/Japanese-Dialogue-Dataset
    try:
        from datasets import load_dataset

        print("Streaming JustANormalTinkerer/Japanese-Dialogue-Dataset...")
        for sp in ("anime_tv", "anime_movie", "drama_tv", "drama_movie", "unsorted"):
            if len(blocks) >= limit_blocks:
                break
            try:
                ds = load_dataset("JustANormalTinkerer/Japanese-Dialogue-Dataset", split=sp, streaming=True)
                cur_file = None
                buf: list[str] = []
                for row in ds:
                    sf = row.get("source_file") or sp
                    val = _clean_jp_line(str(row.get("dialogue") or row.get("text") or ""))
                    if sf != cur_file:
                        if len(buf) >= 4:
                            blocks.append(buf[:9])
                        cur_file = sf
                        buf = []
                    if _RE_HAS_KANA.search(val) and not _RE_WEB_BOILERPLATE.search(val):
                        _harvest_short(val)
                        if 6 <= len(val) <= 30:
                            buf.append(val)
                            if len(buf) >= 8:
                                blocks.append(buf)
                                buf = []
                    if len(blocks) >= limit_blocks:
                        break
            except Exception as exc:
                print(f"Japanese-Dialogue-Dataset ({sp}) notice: {exc}")
        print(
            f"Totals after dialogue: {len(blocks):,} blocks, {len(real_dakuten):,} dakuten, "
            f"{len(real_voiced):,} voiced, {len(real_exclam):,} exclamations."
        )
    except Exception as exc:
        print(f"Japanese-Dialogue-Dataset streaming notice: {exc}")

    if blocks:
        tmp_f = blk_file.with_suffix(".parquet.tmp")
        pq.write_table(pa.table({"lines_json": [json.dumps(b, ensure_ascii=False) for b in blocks]}), tmp_f)
        os.replace(tmp_f, blk_file)
    if real_dakuten:
        tmp_d = dak_file.with_suffix(".parquet.tmp")
        pq.write_table(pa.table({"line": real_dakuten}), tmp_d)
        os.replace(tmp_d, dak_file)
    if real_voiced:
        tmp_v = voi_file.with_suffix(".parquet.tmp")
        pq.write_table(pa.table({"line": real_voiced}), tmp_v)
        os.replace(tmp_v, voi_file)
    if real_exclam:
        tmp_e = exc_file.with_suffix(".parquet.tmp")
        pq.write_table(pa.table({"line": real_exclam}), tmp_e)
        os.replace(tmp_e, exc_file)
    if commit_fn is not None:
        commit_fn()
    return blocks, real_dakuten, real_voiced, real_exclam


def categorize_ja_fonts(fonts_root: Path) -> tuple[list[str], list[str], list[str]]:
    """Filter & categorize Japanese fonts strictly by glyph coverage (no Chinese-only or kana-only bugs!)."""
    from manga_ocr_dev.synthetic_data_generator.utils import is_drawable

    exts = {".ttf", ".otf", ".ttc"}
    raw_fonts = sorted(str(p) for p in fonts_root.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    if not raw_fonts:
        raise RuntimeError(f"No font files found under {fonts_root}")

    kana_probe = "あいうえおんをっゃぁぃぅぇぉアイウエオンッャー、。！？"
    kanji_probe = "私人間本日語愛好き気長文字前後上下大小中見思行来"

    kana_capable: list[str] = []
    full_jp_fonts: list[str] = []
    for f in raw_fonts:
        # Never use Chinese_Additions for Japanese unless it truly supports full JP kana + kanji
        in_cn_folder = "chinese_additions" in f.lower()
        try:
            has_kana = all(is_drawable(f, ch) for ch in kana_probe)
        except Exception:
            has_kana = False
        if not has_kana:
            continue
        kana_capable.append(f)
        if in_cn_folder:
            continue
        try:
            has_kanji = all(is_drawable(f, ch) for ch in kanji_probe)
        except Exception:
            has_kanji = False
        if has_kanji:
            full_jp_fonts.append(f)

    if not kana_capable:
        kana_capable = raw_fonts
    if not full_jp_fonts:
        full_jp_fonts = kana_capable

    expressive_kw = (
        "brush", "fude", "tegaki", "hand", "bold", "heavy", "black", "pop", "comic",
        "manga", "kuro", "kouzan", "aoyagi", "anzu", "851", "shinkai", "kaisen",
        "gyosho", "kaisho", "callig", "marker", "pen", "extra", "ultra", "thick",
    )
    clean_kw = (
        "gothic", "maru", "mincho", "sans", "serif", "noto", "meiryo", "yu",
        "hiragino", "mplus", "rounded", "regular", "medium", "book", "normal",
        "gen", "source", "ipag", "ipam", "sawarabi", "kosugi", "zen", "biz",
    )
    expressive = [f for f in kana_capable if any(k in Path(f).name.lower() for k in expressive_kw)]
    clean = [f for f in full_jp_fonts if any(k in Path(f).name.lower() for k in clean_kw)]
    return (
        full_jp_fonts,
        (clean if len(clean) >= 3 else full_jp_fonts),
        (expressive if len(expressive) >= 3 else kana_capable),
    )


def detect_line_join(repo_dir: Path, language: str, line_join: str, bg_dir: Path | None = None) -> str:
    if line_join == "none":
        return ""
    if line_join == "newline":
        return "\n"
    if line_join == "space":
        return " "
    if line_join != "auto":
        return line_join
    # Probe actual SyntheticDataGenerator output rather than grepping source code
    try:
        from manga_ocr_dev.synthetic_data_generator.generator import SyntheticDataGenerator
        from manga_ocr_dev.synthetic_data_generator.utils import get_background_df

        gen = SyntheticDataGenerator(background_df=get_background_df(bg_dir) if bg_dir else None)
        for _ in range(8):
            _, txt, _ = gen.process(text=None, sfx=False, lang=language)
            if isinstance(txt, str) and "\n" in txt:
                return "\n"
    except Exception:
        pass
    return " " if language in ("en", "ko") else ""


def _elongate_ja_line(rng, line: str, *, max_len: int = 20) -> str:
    """Organically repeat trailing/vowel kana or exclamation marks from a real corpus line."""
    s = line.strip()
    if not s or len(s) >= max_len:
        return s
    # Strip trailing period/comma so screaming/emotional runs feel authentic
    tail_punct = ""
    if s[-1] in ("。", "、"):
        s = s[:-1]
    elif s[-1] in ("！", "!", "？", "?"):
        tail_punct = s[-1]
        s = s[:-1]
    if not s:
        return line.strip()

    last_ch = s[-1]
    elong = _VOWEL_ELONG_MAP.get(last_ch)
    if elong and _rand_bool(rng, 0.72):
        rep = _rand_int(rng, 2, min(6, max(2, max_len - len(s))))
        if elong in ("あ", "い", "う", "え", "お") and _rand_bool(rng, 0.25):
            # Occasional dash mixed into vowel run (e.g. いー!)
            s = s + "ー" * max(1, rep // 2)
        else:
            s = s + elong * rep
    if tail_punct:
        bang_rep = _rand_int(rng, 1, min(3, max(1, max_len - len(s))))
        s = s + tail_punct * bang_rep
    elif _rand_bool(rng, 0.25) and len(s) < max_len:
        s = s + ("！" if _rand_bool(rng, 0.8) else "ー")
    return s[:max_len]


def _wrap_block_into_dense_columns(
    rng,
    blocks: list[list[str]],
    *,
    n_cols: int,
    target_col_len: int,
    real_exclam: list[str] | None = None,
    real_voiced: list[str] | None = None,
    real_dakuten: list[str] | None = None,
    elongate_prob: float = 0.45,
) -> list[str]:
    """Build tightly packed vertical Japanese columns strictly from corpus lines (zero hardcoded text)."""
    src_block = list(blocks[int(rng.integers(0, len(blocks)))])
    # Stitch neighboring corpus lines if we need more characters for a very dense block
    joined = "".join(_clean_jp_line(ln) for ln in src_block)
    tries = 0
    need_chars = max(target_col_len * max(4, n_cols - 3), 80)
    while len(joined) < need_chars and tries < 6:
        extra_blk = blocks[int(rng.integers(0, len(blocks)))]
        joined += "".join(_clean_jp_line(ln) for ln in extra_blk)
        tries += 1

    # Optionally open the rightmost columns with punchy elongated exclamations (like the example bubble)
    cols: list[str] = []
    use_exclam_opener = bool(real_exclam or real_voiced) and _rand_bool(rng, 0.65)
    if use_exclam_opener:
        pool = (real_exclam or []) + (real_voiced or [])
        n_open = min(n_cols // 3, _rand_int(rng, 1, 4))
        for _ in range(n_open):
            utt = _clean_jp_line(str(pool[int(rng.integers(0, len(pool)))]))
            if utt:
                col_s = _elongate_ja_line(rng, utt, max_len=max(6, target_col_len))
                if len(col_s) >= 3:
                    cols.append(col_s)

    # Slice the coherent prose stream into vertical columns of roughly target_col_len (ragged like real manga)
    pos = 0
    while len(cols) < n_cols and pos < len(joined):
        rem = len(joined) - pos
        col_len = max(6, min(rem, target_col_len + _rand_int(rng, -4, 3)))
        seg = joined[pos : pos + col_len].strip()
        pos += col_len
        if len(seg) < 4:
            continue
        if _rand_bool(rng, elongate_prob) and len(seg) <= target_col_len - 1:
            seg = _elongate_ja_line(rng, seg, max_len=target_col_len + 3)
        cols.append(seg)

    # If still short, pad with elongated corpus lines (or a dakuten/voiced exclamation!)
    while len(cols) < max(6, n_cols // 2):
        fallback_pool = (real_exclam or []) + (real_voiced or []) + (real_dakuten or [])
        if fallback_pool:
            utt = _clean_jp_line(str(fallback_pool[int(rng.integers(0, len(fallback_pool)))]))
            cols.append(_elongate_ja_line(rng, utt, max_len=target_col_len))
        else:
            break

    # Trim any ultra-long tail column so columns stay dense without producing a skinny needle
    max_allowed = target_col_len + 5
    return [c[:max_allowed] for c in cols if c.strip()]


def build_dense_block_sample(
    rng,
    blocks: list[list[str]],
    font_path: str,
    is_drawable_fn,
    *,
    real_dakuten: list[str] | None = None,
    real_voiced: list[str] | None = None,
    real_exclam: list[str] | None = None,
    force_warp: bool | None = None,
) -> tuple[list[str], dict]:
    """Build an ultra-dense multi-column vertical Japanese edge case (inspired by chaotic monologue bubbles).

    Supports tight column pitch, repeated/elongated kana runs, shrinking trailing kana,
    spiky/organic hatched bubble corners, thin margin borders, and optional hard perspective/curl warps.
    """
    n_cols = _rand_int(rng, 8, 16)
    target_col_len = _rand_int(rng, 9, 16)
    lines = _wrap_block_into_dense_columns(
        rng,
        blocks,
        n_cols=n_cols,
        target_col_len=target_col_len,
        real_exclam=real_exclam,
        real_voiced=real_voiced,
        real_dakuten=real_dakuten,
        elongate_prob=_rand_float(rng, 0.25, 0.65),
    )
    if len(lines) < 6:
        raise ValueError("insufficient lines for dense block")

    # Strict drawability check across unique characters (fast, zero tofu, never truncates labels!)
    if _rand_bool(rng, 0.32):
        idx_line = _rand_int(rng, 0, len(lines))
        lines[idx_line] = inject_nonstd_dakuten(lines[idx_line], rng, prob=1.0, max_marks=2)
    for ch in set("".join(lines)):
        if ch not in VOICING_MARKS and not is_drawable_fn(font_path, ch):
            raise ValueError(f"font cannot draw {ch!r}")

    dark_page = _rand_bool(rng, 0.12)
    on_busy_art = (not dark_page) and _rand_bool(rng, 0.14)
    if dark_page:
        v_txt = _rand_int(rng, 224, 256)
        text_color = f"#{v_txt:02x}{v_txt:02x}{v_txt:02x}"
        bg_val = _rand_int(rng, 8, 34)
        bg_color = (bg_val, bg_val, bg_val)
        stroke_size = 0
        stroke_color = "black"
    elif on_busy_art:
        text_color = "black"
        bg_color = None
        stroke_size = _rand_choice(rng, (3, 4, 5))
        stroke_color = "white"
    else:
        ink_v = _rand_int(rng, 0, 42) if _rand_bool(rng, 0.45) else 0
        text_color = f"#{ink_v:02x}{ink_v:02x}{ink_v:02x}"
        bg_color = None
        stroke_size = 0
        stroke_color = "white"

    use_warp = bool(force_warp) if force_warp is not None else _rand_bool(rng, 0.62)
    use_spiky = (not on_busy_art) and _rand_bool(rng, 0.58)
    use_frame = (not on_busy_art) and _rand_bool(rng, 0.42)
    # Keep font size high before resize so dense glyphs rasterize cleanly and stay readable after warping
    font_size = _rand_int(rng, 32, 46)

    margin_pad = _rand_int(rng, 6, 18) if not use_spiky else _rand_int(rng, 10, 26)
    params = {
        "lang": "ja",
        "font_path": font_path,
        "font_size": font_size,
        "vertical": True,
        "line_height": _rand_float(rng, 0.02, 0.22),
        "letter_spacing": _rand_float(rng, -0.06, 0.04),
        "dakuten_placement": _rand_choice(rng, ("tight", "auto", "loose"), p=[0.28, 0.46, 0.26]),
        "text_color": text_color,
        "color_mode": "solid",
        "stroke_size": stroke_size,
        "stroke_color": stroke_color,
        "shadow_size": 0,
        "irregular": True,
        "line_scale_min": _rand_float(rng, 0.90, 0.97),
        "line_scale_max": _rand_float(rng, 1.03, 1.14),
        "line_shift": _rand_float(rng, 0.10, 0.55),
        "char_jitter_prob": _rand_float(rng, 0.35, 0.85),
        "char_scale_min": _rand_float(rng, 0.86, 0.94),
        "char_scale_max": _rand_float(rng, 1.06, 1.16),
        "wobble": _rand_float(rng, 0.02, 0.065),
        "rotate": _rand_float(rng, 0.5, 3.8),
        "small_kana": True,
        "taper_end_prob": 0.55,
        "sfx": False,
        "draw_bubble": False,
        "clean_bg": not on_busy_art,
        "clean_bg_color": bg_color,
        "clean_margin": (
            max(4, margin_pad + _rand_int(rng, -2, 8)),
            max(4, margin_pad + _rand_int(rng, -2, 8)),
            max(6, margin_pad + _rand_int(rng, 0, 14)),
            max(6, margin_pad + _rand_int(rng, 0, 14)),
        ),
        "clean_box_border": False,
        "clean_bleedthrough": (not on_busy_art) and (not dark_page) and _rand_bool(rng, 0.15),
        "hard_manga_bg": on_busy_art and _rand_bool(rng, 0.65),
        "spiky_border": use_spiky,
        "frame_border": use_frame,
        "hard_warp": use_warp,
        "perspective": (_rand_float(rng, 0.12, 0.30) if use_warp else False),
        "warp_curve": (_rand_float(rng, 0.04, 0.13) if (use_warp and _rand_bool(rng, 0.55)) else False),
        "gutter_shadow": _rand_bool(rng, 0.45 if use_warp else 0.22),
        "motion_blur": (3 if (use_warp and _rand_bool(rng, 0.15)) else False),
        "block_rotate": (_rand_float(rng, -8.0, 8.0) if (use_warp and _rand_bool(rng, 0.40)) else 0.0),
        "raw_scan_hard": _rand_bool(rng, 0.25 if on_busy_art else 0.10),
        "fg_occlude_prob": 0.12 if on_busy_art else 0.0,
        "trunc_prob": 0.0,
        "no_invert": True,
        "min_effective_font": NATIVE_DENSE_MIN_EFFECTIVE_FONT,
        "max_size": _rand_choice(rng, (600, 640, 720)),
    }
    return lines, params


def _is_cjk_kanji(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch)
    return 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF


_COMMON_RUBY_HIRA = (
    "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん"
    "がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽゃゅょっ"
)


def _inject_random_ruby(
    rng,
    line: str,
    font_path: str,
    is_drawable_fn,
    *,
    word_prob: float = 0.85,
) -> tuple[str, str]:
    """Wrap kanji runs in ``<ruby>base<rt>kana</rt></ruby>`` while returning plain GT separately."""
    kana_pool = [c for c in _COMMON_RUBY_HIRA if is_drawable_fn(font_path, c)]
    if not kana_pool or "<" in line or ">" in line:
        return line, line
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        if _is_cjk_kanji(line[i]):
            j = i
            while j < n and _is_cjk_kanji(line[j]):
                j += 1
            base = line[i:j]
            if _rand_bool(rng, word_prob):
                r_len = min(len(base) * 2 + 1, max(1, len(base) + _rand_int(rng, 0, 2)))
                rt = "".join(kana_pool[_rand_int(rng, 0, len(kana_pool))] for _ in range(r_len))
                out.append(f"<ruby>{base}<rt>{rt}</rt></ruby>")
            else:
                out.append(base)
            i = j
        else:
            out.append(line[i])
            i += 1
    return "".join(out), line


def build_short_utterance_sample(
    rng,
    blocks: list[list[str]],
    font_path: str,
    is_drawable_fn,
    *,
    real_dakuten: list[str] | None = None,
    real_voiced: list[str] | None = None,
    real_exclam: list[str] | None = None,
) -> tuple[list[str], dict]:
    """Build 1-3 char / punctuation-heavy ultra-short crops to curb OCR hallucinations on tiny bubbles."""
    pool = (real_exclam or []) + (real_dakuten or []) + (real_voiced or [])
    roll = _rand_float(rng, 0.0, 1.0)
    # Also guard short-utterance single-char / single-grapheme slices (low < high always)
    if roll < 0.35 and pool:
        # Short slice (1-3 graphemes) from a real corpus utterance (never hardcoded)
        raw = _clean_jp_line(str(pool[_rand_int(rng, 0, len(pool))]))
        gs = split_graphemes_with_voicing(raw)
        k_max = min(3, max(1, len(gs)))
        k = _rand_int(rng, 1, k_max + 1)
        start = _rand_int(rng, 0, max(1, len(gs) - k + 1))
        text = "".join(gs[start : start + k])
    elif roll < 0.65 and blocks:
        blk = blocks[_rand_int(rng, 0, len(blocks))]
        ln = _clean_jp_line(str(blk[_rand_int(rng, 0, len(blk))]))
        gs = split_graphemes_with_voicing(ln)
        k_max = min(3, max(1, len(gs)))
        k = _rand_int(rng, 1, k_max + 1)
        start = _rand_int(rng, 0, max(1, len(gs) - k + 1))
        text = "".join(gs[start : start + k])
    else:
        # Repeated punctuation / elongation / ellipsis stress test (classic decoder-loop trigger)
        syms = [s for s in ("！", "？", "…", "―", "っ", "ー", "!", "?") if is_drawable_fn(font_path, s)]
        if not syms:
            raise ValueError("font missing punctuation glyphs")
        ch1 = _rand_choice(rng, syms)
        if _rand_bool(rng, 0.45) and len(syms) >= 2:
            ch2 = _rand_choice(rng, syms)
            text = (ch1 + ch2) * _rand_int(rng, 1, 3)
        else:
            text = ch1 * _rand_int(rng, 1, 6)

    text = text.strip()
    if not text:
        raise ValueError("empty short utterance")
    if _rand_bool(rng, 0.42):
        text = inject_nonstd_dakuten(text, rng, prob=1.0, max_marks=2)
    for ch in set(text):
        if ch not in VOICING_MARKS and not is_drawable_fn(font_path, ch):
            raise ValueError(f"font cannot draw {ch!r}")

    bubble_style = _rand_choice(
        rng, ("round", "thought", "shout", "whisper", "tremble"), p=[0.30, 0.20, 0.20, 0.15, 0.15]
    )
    draw_bubble = _rand_bool(rng, 0.80)
    params = {
        "lang": "ja",
        "font_path": font_path,
        "font_size": _rand_int(rng, 44, 88),
        "vertical": _rand_bool(rng, 0.72),
        "draw_bubble": draw_bubble,
        "bubble_style": bubble_style,
        "bubble_alpha": _rand_float(rng, 0.65, 1.0) if (draw_bubble and _rand_bool(rng, 0.28)) else 1.0,
        "tight": (not draw_bubble),
        "hard_manga_bg": (not draw_bubble) and _rand_bool(rng, 0.55),
        "stroke_size": 0 if draw_bubble else _rand_choice(rng, (3, 4, 5)),
        "stroke_color": "white",
        "text_color": "black",
        "color_mode": "solid",
        "irregular": _rand_bool(rng, 0.40),
        "dialogue_wave": _rand_float(rng, 0.04, 0.11) if bubble_style == "tremble" else 0.0,
        "hard_warp": _rand_bool(rng, 0.35),
        "panel_gutter": _rand_bool(rng, 0.22),
        "scanner_dust": _rand_bool(rng, 0.25),
        "dakuten_placement": _rand_choice(rng, ("tight", "auto", "loose"), p=[0.24, 0.46, 0.30]),
        "no_invert": True,
    }
    return [text], params


def _wrap_to_bubble_lines(lines: list[str], *, max_chars: int = 16, max_lines: int = 6) -> list[str]:
    """Slice overly long lines into natural manga bubble column lengths (never loses characters)."""
    out: list[str] = []
    for ln in lines:
        s = _clean_jp_line(ln)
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


def build_whisper_thought_sample(
    rng,
    blocks: list[list[str]],
    font_path: str,
    is_drawable_fn,
) -> tuple[list[str], dict]:
    """Build whispered/inner-monologue bubbles (dashed/cloud contours, translucent fill, subtle wave)."""
    src_block = list(blocks[_rand_int(rng, 0, len(blocks))])
    hi = min(5, len(src_block))
    n_lines = _rand_int(rng, 1, hi + 1) if hi >= 2 else len(src_block)
    start = _rand_int(rng, 0, max(1, len(src_block) - n_lines + 1)) if len(src_block) > n_lines else 0
    raw_lines = [_clean_jp_line(ln) for ln in src_block[start : start + n_lines] if _clean_jp_line(ln)]
    lines = _wrap_to_bubble_lines(raw_lines, max_chars=_rand_int(rng, 9, 15), max_lines=_rand_int(rng, 3, 6))
    if not lines:
        raise ValueError("empty whisper block")
    if _rand_bool(rng, 0.22):
        idx_line = _rand_int(rng, 0, len(lines))
        lines[idx_line] = inject_nonstd_dakuten(lines[idx_line], rng, prob=1.0, max_marks=1, allow_consonant=True)
    for ch in set("".join(lines)):
        if ch not in VOICING_MARKS and not is_drawable_fn(font_path, ch):
            raise ValueError(f"font cannot draw {ch!r}")

    style = _rand_choice(rng, ("whisper", "thought", "tremble"), p=[0.42, 0.38, 0.20])
    translucent = _rand_bool(rng, 0.55)
    gray_ink = _rand_int(rng, 18, 92) if _rand_bool(rng, 0.45) else 0
    params = {
        "lang": "ja",
        "font_path": font_path,
        "font_size": _rand_int(rng, 24, 42),
        "vertical": _rand_bool(rng, 0.80),
        "line_height": _rand_float(rng, 0.16, 0.42),
        "text_color": f"#{gray_ink:02x}{gray_ink:02x}{gray_ink:02x}",
        "color_mode": "solid",
        "stroke_size": 0,
        "shadow_size": 0,
        "draw_bubble": True,
        "bubble_style": style,
        "bubble_alpha": _rand_float(rng, 0.62, 0.86) if translucent else 1.0,
        "dialogue_wave": _rand_float(rng, 0.04, 0.10) if (style == "tremble" or _rand_bool(rng, 0.35)) else 0.0,
        "hard_warp": _rand_bool(rng, 0.38),
        "moire": _rand_bool(rng, 0.18),
        "fold_crease": _rand_bool(rng, 0.15),
        "gutter_shadow": _rand_bool(rng, 0.30),
        "panel_gutter": _rand_bool(rng, 0.20),
        "dakuten_placement": _rand_choice(rng, ("auto", "loose"), p=[0.55, 0.45]),
        "no_invert": True,
        "min_effective_font": CLEAN_BG_MIN_EFFECTIVE_FONT,
    }
    return lines, params


def build_shout_burst_sample(
    rng,
    blocks: list[list[str]],
    font_path: str,
    is_drawable_fn,
    *,
    real_exclam: list[str] | None = None,
    real_voiced: list[str] | None = None,
) -> tuple[list[str], dict]:
    """Build jagged starburst shout bubbles with bold irregular elongated text & perspective warp."""
    pool = (real_exclam or []) + (real_voiced or [])
    if pool and _rand_bool(rng, 0.55):
        n_lines = _rand_int(rng, 1, 4)
        lines = []
        for _ in range(n_lines):
            raw = _clean_jp_line(str(pool[_rand_int(rng, 0, len(pool))]))
            lines.append(_elongate_ja_line(rng, raw, max_len=12))
    else:
        blk = blocks[_rand_int(rng, 0, len(blocks))]
        ln = _clean_jp_line(str(blk[_rand_int(rng, 0, len(blk))]))
        ln = _elongate_ja_line(rng, ln, max_len=16)
        if len(ln) > 7:
            mid = len(ln) // 2
            lines = [ln[:mid], ln[mid:]]
        else:
            lines = [ln]
    lines = [ln for ln in lines if ln]
    if not lines:
        raise ValueError("empty shout sample")
    if _rand_bool(rng, 0.44):
        idx_line = _rand_int(rng, 0, len(lines))
        lines[idx_line] = inject_nonstd_dakuten(lines[idx_line], rng, prob=1.0, max_marks=2)
    for ch in set("".join(lines)):
        if ch not in VOICING_MARKS and not is_drawable_fn(font_path, ch):
            raise ValueError(f"font cannot draw {ch!r}")

    params = {
        "lang": "ja",
        "font_path": font_path,
        "font_size": _rand_int(rng, 38, 66),
        "vertical": _rand_bool(rng, 0.82),
        "line_height": _rand_float(rng, 0.08, 0.28),
        "letter_spacing": _rand_float(rng, -0.08, 0.03),
        "text_color": "black",
        "color_mode": "solid",
        "stroke_size": _rand_choice(rng, (0, 0, 2, 3)),
        "stroke_color": "white",
        "draw_bubble": True,
        "bubble_style": "shout",
        "bubble_alpha": 1.0,
        "irregular": True,
        "line_scale_min": 0.86,
        "line_scale_max": 1.18,
        "line_shift": _rand_float(rng, 0.15, 0.55),
        "char_jitter_prob": 0.72,
        "char_scale_min": 0.84,
        "char_scale_max": 1.24,
        "wobble": _rand_float(rng, 0.03, 0.08),
        "rotate": _rand_float(rng, 1.5, 6.0),
        "small_kana": True,
        "taper_end_prob": 0.45,
        "hard_warp": _rand_bool(rng, 0.65),
        "block_rotate": _rand_float(rng, -10.0, 10.0) if _rand_bool(rng, 0.45) else 0.0,
        "photocopy": _rand_bool(rng, 0.22),
        "scanner_dust": _rand_bool(rng, 0.28),
        "dakuten_placement": _rand_choice(rng, ("tight", "auto", "loose"), p=[0.22, 0.46, 0.32]),
        "no_invert": True,
    }
    return lines, params


def build_ruby_dialogue_sample(
    rng,
    blocks: list[list[str]],
    font_path: str,
    is_drawable_fn,
) -> tuple[list[str], list[str], dict]:
    """Build multi-column vertical dialogue with dense furigana; returns ``(render_lines, gt_lines, params)``.

    Ground truth NEVER includes ruby readings (matches repo invariant).
    """
    src_block = list(blocks[_rand_int(rng, 0, len(blocks))])
    hi = min(8, len(src_block))
    n_lines = _rand_int(rng, 1, hi + 1) if hi >= 2 else len(src_block)
    start = _rand_int(rng, 0, max(1, len(src_block) - n_lines + 1)) if len(src_block) > n_lines else 0
    raw_plain = [_clean_jp_line(ln) for ln in src_block[start : start + n_lines] if _clean_jp_line(ln)]
    plain_lines = _wrap_to_bubble_lines(raw_plain, max_chars=_rand_int(rng, 10, 16), max_lines=_rand_int(rng, 4, 8))
    if not plain_lines or not any(_is_cjk_kanji(c) for ln in plain_lines for c in ln):
        raise ValueError("ruby sample needs kanji")
    for ch in set("".join(plain_lines)):
        if ch not in VOICING_MARKS and not is_drawable_fn(font_path, ch):
            raise ValueError(f"font cannot draw {ch!r}")

    render_lines = []
    gt_lines = []
    for ln in plain_lines:
        r_ln, g_ln = _inject_random_ruby(rng, ln, font_path, is_drawable_fn, word_prob=_rand_float(rng, 0.65, 1.0))
        render_lines.append(r_ln)
        gt_lines.append(g_ln)

    use_bubble = _rand_bool(rng, 0.55)
    params = {
        "lang": "ja",
        "font_path": font_path,
        "font_size": _rand_int(rng, 30, 44),
        "vertical": _rand_bool(rng, 0.88),
        "line_height": _rand_float(rng, 0.14, 0.34),
        "text_color": "black",
        "color_mode": "solid",
        "stroke_size": 0,
        "draw_bubble": use_bubble,
        "bubble_style": _rand_choice(rng, ("round", "thought", "whisper"), p=[0.65, 0.20, 0.15]),
        "clean_bg": not use_bubble,
        "hard_warp": _rand_bool(rng, 0.45),
        "moire": _rand_bool(rng, 0.16),
        "fold_crease": _rand_bool(rng, 0.14),
        "gutter_shadow": _rand_bool(rng, 0.28),
        "raw_scan_hard": False,
        "no_invert": True,
        "min_effective_font": CLEAN_BG_MIN_EFFECTIVE_FONT,
        "max_size": 640,
    }
    return render_lines, gt_lines, params


def build_hard_scan_sample(
    rng,
    blocks: list[list[str]],
    font_path: str,
    is_drawable_fn,
    *,
    real_exclam: list[str] | None = None,
    real_voiced: list[str] | None = None,
    real_dakuten: list[str] | None = None,
) -> tuple[list[str], dict]:
    """Build multi-column or dense crops hit with real-world scan horrors (moiré, crease, dust, photocopy, warp)."""
    if _rand_bool(rng, 0.50):
        lines, params = build_dense_block_sample(
            rng,
            blocks,
            font_path,
            is_drawable_fn,
            real_dakuten=real_dakuten,
            real_voiced=real_voiced,
            real_exclam=real_exclam,
            force_warp=_rand_bool(rng, 0.72),
        )
    else:
        lines, params = build_clean_paragraph(rng, blocks, font_path, is_drawable_fn)
    params.update({
        "hard_scan": True,
        "moire": _rand_float(rng, 0.08, 0.20) if _rand_bool(rng, 0.72) else False,
        "fold_crease": _rand_float(rng, 20.0, 56.0) if _rand_bool(rng, 0.65) else False,
        "scanner_dust": _rand_float(rng, 0.45, 1.15) if _rand_bool(rng, 0.75) else False,
        "photocopy": _rand_bool(rng, 0.60),
        "panel_gutter": _rand_bool(rng, 0.35),
        "gutter_shadow": _rand_bool(rng, 0.55),
        "ordered_dither": _rand_bool(rng, 0.25),
        "dakuten_placement": _rand_choice(rng, ("tight", "auto", "loose"), p=[0.28, 0.44, 0.28]),
    })
    return lines, params


def build_clean_paragraph(rng, blocks: list[list[str]], font_path: str, is_drawable_fn) -> tuple[list[str], dict]:
    # 100% real coherent multi-line blocks from corpora (zero hardcoded text)
    src_block = list(blocks[int(rng.integers(0, len(blocks)))])

    want_n = int(rng.choice([3, 4, 5, 6, 7, 8, 9], p=[0.08, 0.16, 0.22, 0.24, 0.14, 0.10, 0.06]))
    if len(src_block) > want_n:
        start = int(rng.integers(0, len(src_block) - want_n + 1))
        lines = src_block[start : start + want_n]
    else:
        lines = src_block
    # Keep lines naturally bounded even if caller passed raw unwrapped corpus lines
    lines = _wrap_to_bubble_lines(lines, max_chars=26, max_lines=want_n)

    vertical = bool(rng.random() < 0.08)

    # Bullet / numbered list prefixes ONLY on horizontal paragraphs (never sideways in vertical!)
    if not vertical:
        list_style = str(rng.choice(["none", "bullet", "numbered", "indented"], p=[0.80, 0.08, 0.06, 0.06]))
        if list_style == "bullet":
            lines = ["・" + ln for ln in lines]
        elif list_style == "numbered":
            lines = [f"{i + 1}. {ln}" for i, ln in enumerate(lines)]
        elif list_style == "indented" and lines and is_drawable_fn(font_path, "\u3000"):
            lines = ["\u3000" + lines[0], *lines[1:]]

    # Strict drawability guarantee: NEVER strip characters! Verify every char is drawable in font_path.
    for ln in lines:
        if len(ln) < 3 or not _RE_HAS_JP.search(ln):
            raise ValueError("short/non-jp line")
        for ch in ln:
            if not is_drawable_fn(font_path, ch):
                raise ValueError(f"font cannot draw {ch!r}")

    max_len = max(len(ln) for ln in lines)
    font_size = int(rng.integers(26, 38)) if max_len >= 22 else int(rng.integers(28, 44))

    bg_roll = float(rng.random())
    on_busy_art = False
    dark_page = bg_roll > 0.84
    if dark_page:
        v_txt = int(rng.integers(220, 256))
        text_color = f"#{v_txt:02x}{v_txt:02x}{v_txt:02x}"
        bg_val = int(rng.integers(8, 36))
        bg_color = (bg_val, bg_val, bg_val)
    else:
        ink_v = int(rng.integers(0, 58)) if rng.random() < 0.42 else 0
        text_color = f"#{ink_v:02x}{ink_v:02x}{ink_v:02x}"
        bg_color = None

    params = {
        "lang": "ja",
        "font_path": font_path,
        "font_size": font_size,
        "vertical": vertical,
        "line_height": float(rng.uniform(0.14, 0.44)),
        "letter_spacing": float(rng.uniform(-0.02, 0.05)),
        "text_align": str(rng.choice(["left", "center", "right"], p=[0.80, 0.15, 0.05])),
        "text_color": text_color,
        "color_mode": "solid",
        "stroke_size": int(rng.choice([3, 4])) if on_busy_art else 0,
        "stroke_color": "white",
        "shadow_size": 0,
        "irregular": False,
        "sfx": False,
        "draw_bubble": False,
        "clean_bg": not on_busy_art,
        "clean_bg_color": bg_color,
        "clean_box_border": (not on_busy_art) and bool(rng.random() < 0.18),
        "clean_bleedthrough": (not on_busy_art) and (not dark_page) and bool(rng.random() < 0.22),
        "hard_manga_bg": on_busy_art and bool(rng.random() < 0.60),
        "perspective": (float(rng.uniform(0.07, 0.20)) if rng.random() < 0.28 else False),
        "warp_curve": (float(rng.uniform(0.03, 0.09)) if rng.random() < 0.18 else False),
        "gutter_shadow": bool(rng.random() < 0.22),
        "no_invert": True,
        "min_effective_font": CLEAN_BG_MIN_EFFECTIVE_FONT,
        "max_size": 600,
    }
    return lines, params


def build_dakuten_sample(
    rng,
    font_path: str,
    dakuten_char: str,
    is_drawable_fn,
    real_dakuten: list[str] | None = None,
    real_voiced: list[str] | None = None,
    real_exclam: list[str] | None = None,
) -> tuple[list[str], dict]:
    d = dakuten_char
    r = float(rng.random())

    def _attach_dakuten_to_real_utterance(utt: str) -> str:
        return inject_nonstd_dakuten(
            utt,
            rng,
            dakuten_char=d,
            prob=1.0,
            max_marks=2 if rng.random() < 0.55 else 3,
            allow_consonant=True,
            allow_handakuten_prob=0.08,
        )

    # Strongly prioritize non-standard voicing marks on unvoicable kana
    real_dak_p = min(0.32, len(real_dakuten or []) / 10_000.0)
    if real_dakuten and r < real_dak_p:
        raw = _clean_jp_line(str(real_dakuten[int(rng.integers(0, len(real_dakuten)))]))
        lines = [re.sub(r"[゛\u3099ﾞ]", d, raw)]
    elif real_exclam and r < 0.86:
        raw = _clean_jp_line(str(real_exclam[int(rng.integers(0, len(real_exclam)))]))
        lines = [_attach_dakuten_to_real_utterance(raw)]
        if rng.random() < 0.24:
            raw2 = _clean_jp_line(str(real_exclam[int(rng.integers(0, len(real_exclam)))]))
            lines.append(_attach_dakuten_to_real_utterance(raw2))
    elif real_voiced:
        raw_v = _clean_jp_line(str(real_voiced[int(rng.integers(0, len(real_voiced)))]))
        lines = [_attach_dakuten_to_real_utterance(raw_v) if rng.random() < 0.75 else raw_v]
        if rng.random() < 0.22:
            raw_v2 = _clean_jp_line(str(real_voiced[int(rng.integers(0, len(real_voiced)))]))
            lines.append(_attach_dakuten_to_real_utterance(raw_v2) if rng.random() < 0.75 else raw_v2)
    elif real_dakuten:
        raw = _clean_jp_line(str(real_dakuten[int(rng.integers(0, len(real_dakuten)))]))
        lines = [re.sub(r"[゛\u3099ﾞ]", d, raw)]
    else:
        raise RuntimeError("No corpus lines available for dakuten synthesis.")

    lines = [ln.rstrip("、,") or ln for ln in lines]

    # Keep vertical columns punchy (never ultra-skinny 15-char needles!)
    max_col_clusters = max(len(split_graphemes_with_voicing(ln)) for ln in lines)
    if max_col_clusters > 7:
        # Split long utterance cleanly into 2 short lines or render horizontally
        if len(lines) == 1 and rng.random() < 0.55:
            cls = split_graphemes_with_voicing(lines[0])
            mid = len(cls) // 2
            lines = ["".join(cls[:mid]), "".join(cls[mid:])]
            vertical = True
        else:
            vertical = False
    else:
        vertical = bool(rng.random() < 0.78)

    # Strict drawability check (never silently drop chars)
    for ln in lines:
        if not ln:
            raise ValueError("empty line")
        for ch in ln:
            if ch not in VOICING_MARKS and not is_drawable_fn(font_path, ch):
                raise ValueError(f"font cannot draw {ch!r}")

    style_roll = float(rng.random())
    draw_bubble = style_roll > 0.86
    use_sfx = (not draw_bubble) and (style_roll < 0.36)
    use_irregular = (not draw_bubble) and (not use_sfx)

    font_size = int(rng.integers(56, 118)) if not draw_bubble else int(rng.integers(34, 62))
    stroke_sz = 0 if draw_bubble else int(rng.choice([4, 5, 6, 7, 8], p=[0.18, 0.26, 0.26, 0.18, 0.12]))
    invert_white_text = (not draw_bubble) and (rng.random() < 0.18)

    multi_col = len(lines) > 1
    params = {
        "lang": "ja",
        "font_path": font_path,
        "font_size": font_size,
        "vertical": vertical,
        "draw_bubble": draw_bubble,
        "tight": not draw_bubble,
        "clean_bg": False,
        "hard_manga_bg": (not draw_bubble) and bool(rng.random() < 0.65),
        "raw_scan_hard": (not draw_bubble) and bool(rng.random() < 0.58),
        "hard_warp": bool(rng.random() < 0.42),
        "fg_occlude_prob": 0.18 if not draw_bubble else 0.08,
        "trunc_prob": 0.0,
        "no_invert": True,
        "text_color": "white" if invert_white_text else "black",
        "stroke_color": "black" if invert_white_text else "white",
        "stroke_size": stroke_sz,
        "color_mode": "solid",
        "sfx": use_sfx,
        "irregular": use_irregular,
        "small_kana": True,
        "dakuten_style": str(rng.choice(["auto", "brush", "pen", "font"], p=[0.35, 0.35, 0.15, 0.15])),
        "dakuten_placement": str(rng.choice(["tight", "auto", "loose"], p=[0.26, 0.44, 0.30])),
    }
    if use_irregular:
        params.update({
            "line_height": float(rng.uniform(0.32, 0.52) if multi_col else rng.uniform(0.18, 0.36)),
            "letter_spacing": float(rng.uniform(-0.14, 0.04)),
            "line_scale_min": 0.88,
            "line_scale_max": 1.18,
            "line_shift": 0.35,
            "char_jitter_prob": 0.80,
            "char_scale_min": 0.72,
            "char_scale_max": 1.32,
            "wobble": float(rng.uniform(0.04, 0.13)),
            "rotate": float(rng.uniform(2.0, 9.0)),
        })
    elif use_sfx:
        params.update({
            "line_height": float(rng.uniform(0.30, 0.48) if multi_col else rng.uniform(0.20, 0.38)),
            "letter_spacing": float(rng.uniform(-0.12, 0.06)),
            "sfx_curve": str(rng.choice(["straight", "arc", "diagonal", "wave"], p=[0.44, 0.26, 0.18, 0.12])),
            "sfx_curve_amp": float(rng.uniform(0.04, 0.18)),
            "sfx_rotate": float(rng.uniform(2.0, 10.0)),
            "sfx_block_rotate": float(rng.uniform(-16.0, 16.0)) if rng.random() < 0.40 else 0.0,
            "sfx_speedlines": bool(rng.random() < 0.18),
            "sfx_burst": bool(rng.random() < 0.06),
            "sfx_double_outline": bool(rng.random() < 0.22),
        })
    return lines, params


_WORKER_STATE: dict = {}


def _worker_init(cfg: dict) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass
    if str(cfg["repo_dir"]) not in sys.path:
        sys.path.insert(0, str(cfg["repo_dir"]))
    from manga_ocr_dev.synthetic_data_generator.renderer import Renderer
    from manga_ocr_dev.synthetic_data_generator.utils import get_background_df

    bg_df = get_background_df(Path(cfg["bg_dir"]))
    _WORKER_STATE["cfg"] = cfg
    _WORKER_STATE["renderer"] = Renderer(
        background_df=bg_df,
        kana_bank=cfg.get("kana_bank"),
        real_kana=bool(cfg.get("real_kana", False)),
    )
    _WORKER_STATE["normalizer"] = import_repo_normalizer()
    _WORKER_STATE["rng"] = np.random.default_rng(int(cfg["seed"]) + (os.getpid() % 100_000) * 1009)


def _generate_one(task: tuple[int, str]) -> dict | None:
    from manga_ocr_dev.synthetic_data_generator.utils import is_drawable

    idx, kind = task
    cfg = _WORKER_STATE["cfg"]
    renderer = _WORKER_STATE["renderer"]
    normalizer = _WORKER_STATE["normalizer"]
    rng = _WORKER_STATE["rng"]

    for _ in range(24):
        try:
            from manga_ocr_dev.synthetic_data_generator.edgecases_extra import (
                build_anthology_crop_sample,
                build_backpage_bleed_sample,
                build_bouten_sample,
                build_hard_negative_sample,
                build_ink_weight_sample,
                build_mixed_script_sample,
                build_narration_bar_sample,
                build_split_bubble_sample,
                build_steep_rotated_sample,
                build_webtoon_color_sample,
            )
            from manga_ocr_dev.synthetic_data_generator.renderer import _hatch_overlay, _screentone

            if kind == "hard_negative" or kind.startswith("hard_negative_"):
                neg_kind = kind.removeprefix("hard_negative_") if kind.startswith("hard_negative_") else None
                img, neg_meta = build_hard_negative_sample(
                    rng,
                    kind=neg_kind,
                    screentone_fn=_screentone,
                    hatch_fn=_hatch_overlay,
                    hard_manga_bg_fn=lambda bg0: make_hard_manga_background(
                        bg0, screentone_fn=_screentone, hatch_fn=_hatch_overlay
                    ),
                    bubble_fn=draw_bubble_shape_bgra,
                    warp_fn=lambda im, rng=None: warp_perspective_bgr(im, rng=rng),
                )
                ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg["jpeg_quality"])])
                if not ok:
                    continue
                image_id = f"{cfg['split']}_{cfg['run_id']}_{idx:07d}"
                return {
                    "image": {"bytes": enc.tobytes(), "path": f"{image_id}.jpg"},
                    "image_id": image_id,
                    "transcription": "",
                    "language": "ja",
                    "vertical": False,
                    "source": neg_meta["source"],
                }

            gt_lines = None
            if kind == "clean_paragraph":
                f_pool = cfg["clean_fonts"] if rng.random() < 0.85 else cfg["all_fonts"]
                font_path = f_pool[int(rng.integers(0, len(f_pool)))]
                lines, params = build_clean_paragraph(rng, cfg["blocks"], font_path, is_drawable)
                source = "edgecase_clean_paragraph"
            elif kind == "anthology" or kind.startswith("anthology_"):
                a_type = kind.removeprefix("anthology_") if kind.startswith("anthology_") else None
                f_pool = cfg["clean_fonts"] if rng.random() < 0.72 else cfg["all_fonts"]
                font_path = f_pool[int(rng.integers(0, len(f_pool)))]
                lines, params = build_anthology_crop_sample(
                    rng, cfg["blocks"], font_path, is_drawable, VOICING_MARKS, anthology_type=a_type
                )
                source = f"anthology_{params.get('anthology_type', 'mixed')}"
            elif kind == "bouten":
                f_pool = cfg["clean_fonts"] if rng.random() < 0.80 else cfg["all_fonts"]
                font_path = f_pool[int(rng.integers(0, len(f_pool)))]
                lines, params = build_bouten_sample(rng, cfg["blocks"], font_path, is_drawable, VOICING_MARKS)
                source = "edgecase_bouten"
            elif kind == "split_bubble":
                f_pool = cfg["clean_fonts"] if rng.random() < 0.75 else cfg["all_fonts"]
                font_path = f_pool[int(rng.integers(0, len(f_pool)))]
                lines, params = build_split_bubble_sample(rng, cfg["blocks"], font_path, is_drawable, VOICING_MARKS)
                source = "edgecase_split_bubble"
            elif kind == "ink_weight":
                f_pool = cfg["clean_fonts"] if rng.random() < 0.70 else cfg["all_fonts"]
                font_path = f_pool[int(rng.integers(0, len(f_pool)))]
                lines, params = build_ink_weight_sample(rng, cfg["blocks"], font_path, is_drawable, VOICING_MARKS)
                source = f"edgecase_ink_{params.get('ink_weight', 'stress')}"
            elif kind == "narration_bar":
                f_pool = cfg["clean_fonts"] if rng.random() < 0.80 else cfg["all_fonts"]
                font_path = f_pool[int(rng.integers(0, len(f_pool)))]
                lines, params = build_narration_bar_sample(rng, cfg["blocks"], font_path, is_drawable, VOICING_MARKS)
                source = "edgecase_narration_bar"
            elif kind == "webtoon":
                f_pool = cfg["clean_fonts"] if rng.random() < 0.80 else cfg["all_fonts"]
                font_path = f_pool[int(rng.integers(0, len(f_pool)))]
                lines, params = build_webtoon_color_sample(rng, cfg["blocks"], font_path, is_drawable, VOICING_MARKS)
                source = "edgecase_webtoon_color"
            elif kind == "steep_rotate":
                f_pool = cfg["expressive_fonts"] if rng.random() < 0.55 else cfg["all_fonts"]
                font_path = f_pool[int(rng.integers(0, len(f_pool)))]
                lines, params = build_steep_rotated_sample(rng, cfg["blocks"], font_path, is_drawable, VOICING_MARKS)
                source = "edgecase_steep_rotate"
            elif kind == "mixed_script":
                f_pool = cfg["clean_fonts"] if rng.random() < 0.80 else cfg["all_fonts"]
                font_path = f_pool[int(rng.integers(0, len(f_pool)))]
                lines, gt_lines, params = build_mixed_script_sample(
                    rng, cfg["blocks"], font_path, is_drawable, VOICING_MARKS
                )
                source = "edgecase_mixed_script"
            elif kind == "backpage_bleed":
                f_pool = cfg["clean_fonts"] if rng.random() < 0.80 else cfg["all_fonts"]
                font_path = f_pool[int(rng.integers(0, len(f_pool)))]
                lines, params = build_backpage_bleed_sample(rng, cfg["blocks"], font_path, is_drawable, VOICING_MARKS)
                source = "edgecase_backpage_bleed"
            elif kind in ("dense_block", "warped_dense"):
                f_pool = cfg["clean_fonts"] if rng.random() < 0.70 else cfg["all_fonts"]
                font_path = f_pool[int(rng.integers(0, len(f_pool)))]
                lines, params = build_dense_block_sample(
                    rng,
                    cfg["blocks"],
                    font_path,
                    is_drawable,
                    real_dakuten=cfg["real_dakuten"],
                    real_voiced=cfg["real_voiced"],
                    real_exclam=cfg["real_exclam"],
                    force_warp=(True if kind == "warped_dense" else None),
                )
                source = "edgecase_dense_warped" if params.get("hard_warp") else "edgecase_dense_block"
            elif kind == "short":
                f_pool = cfg["expressive_fonts"] if rng.random() < 0.55 else cfg["all_fonts"]
                font_path = f_pool[int(rng.integers(0, len(f_pool)))]
                lines, params = build_short_utterance_sample(
                    rng,
                    cfg["blocks"],
                    font_path,
                    is_drawable,
                    real_dakuten=cfg["real_dakuten"],
                    real_voiced=cfg["real_voiced"],
                    real_exclam=cfg["real_exclam"],
                )
                source = "edgecase_short"
            elif kind == "whisper":
                f_pool = cfg["clean_fonts"] if rng.random() < 0.75 else cfg["all_fonts"]
                font_path = f_pool[int(rng.integers(0, len(f_pool)))]
                lines, params = build_whisper_thought_sample(rng, cfg["blocks"], font_path, is_drawable)
                source = "edgecase_whisper_thought"
            elif kind == "shout":
                f_pool = cfg["expressive_fonts"] if rng.random() < 0.70 else cfg["all_fonts"]
                font_path = f_pool[int(rng.integers(0, len(f_pool)))]
                lines, params = build_shout_burst_sample(
                    rng,
                    cfg["blocks"],
                    font_path,
                    is_drawable,
                    real_exclam=cfg["real_exclam"],
                    real_voiced=cfg["real_voiced"],
                )
                source = "edgecase_shout"
            elif kind == "ruby":
                f_pool = cfg["clean_fonts"] if rng.random() < 0.80 else cfg["all_fonts"]
                font_path = f_pool[int(rng.integers(0, len(f_pool)))]
                lines, gt_lines, params = build_ruby_dialogue_sample(rng, cfg["blocks"], font_path, is_drawable)
                source = "edgecase_ruby"
            elif kind == "hard_scan":
                f_pool = cfg["clean_fonts"] if rng.random() < 0.75 else cfg["all_fonts"]
                font_path = f_pool[int(rng.integers(0, len(f_pool)))]
                lines, params = build_hard_scan_sample(
                    rng,
                    cfg["blocks"],
                    font_path,
                    is_drawable,
                    real_exclam=cfg["real_exclam"],
                    real_voiced=cfg["real_voiced"],
                    real_dakuten=cfg["real_dakuten"],
                )
                source = "edgecase_hard_scan"
            else:
                f_pool = cfg["expressive_fonts"] if rng.random() < 0.72 else cfg["all_fonts"]
                font_path = f_pool[int(rng.integers(0, len(f_pool)))]
                lines, params = build_dakuten_sample(
                    rng,
                    font_path,
                    cfg["dakuten_char"],
                    is_drawable,
                    real_dakuten=cfg["real_dakuten"],
                    real_voiced=cfg["real_voiced"],
                    real_exclam=cfg["real_exclam"],
                )
                source = "edgecase_dakuten"

            use_rk = False
            if cfg.get("real_kana", False) and kind in ("dakuten", "short", "whisper", "shout", "steep_rotate"):
                use_rk = bool(rng.random() < float(cfg.get("real_kana_prob", 0.35)))
                params["real_kana"] = use_rk
                if use_rk:
                    params["real_kana_sfx"] = bool(params.get("sfx", False))
                    params["real_kana_seed"] = int(rng.integers(0, 2**31 - 1))
            else:
                params["real_kana"] = False

            img, out_params = renderer.render(lines, override_css_params=params)
            if int((out_params.get("real_kana_stats") or {}).get("attached", 0)) > 0:
                source = f"{source}_realkana"
            ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg["jpeg_quality"])])
            if not ok:
                continue
            image_id = f"{cfg['split']}_{cfg['run_id']}_{idx:07d}"
            label_lines = gt_lines if gt_lines is not None else lines
            if cfg["apply_normalize"]:
                transcription = cfg["join_str"].join(normalizer(ln) for ln in label_lines)
            else:
                transcription = cfg["join_str"].join(label_lines)
            if not transcription:
                continue
            return {
                "image": {"bytes": enc.tobytes(), "path": f"{image_id}.jpg"},
                "image_id": image_id,
                "transcription": transcription,
                "language": "ja",
                "vertical": bool(out_params.get("vertical", False)),
                "source": source,
            }
        except Exception:
            continue
    return None


def _make_preview_png(records: list[dict], out_path: Path) -> bytes | None:
    if not records:
        return None
    tiles = []
    for rec in records:
        arr = np.frombuffer(rec["image"]["bytes"], dtype=np.uint8)
        im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if im is None:
            continue
        pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        pil.thumbnail((420, 320), Image.LANCZOS)
        tiles.append(pil)
    if not tiles:
        return None
    cols = min(4, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    cell_w, cell_h, pad = 440, 340, 12
    grid = Image.new("RGB", (cols * cell_w + pad, rows * cell_h + pad), (210, 210, 210))
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        x = pad + c * cell_w + (cell_w - pad - t.width) // 2
        y = pad + r * cell_h + (cell_h - pad - t.height) // 2
        grid.paste(t, (x, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_path)
    return out_path.read_bytes()


def _write_hf_parquet_shard(rows: list[dict], shard_path: Path) -> None:
    from datasets import Dataset, Features, Value
    from datasets import Image as HFImage

    features = Features({
        "image": HFImage(decode=False),
        "image_id": Value("string"),
        "transcription": Value("string"),
        "language": Value("string"),
        "vertical": Value("bool"),
        "source": Value("string"),
    })
    data = {k: [r[k] for r in rows] for k in ("image", "image_id", "transcription", "language", "vertical", "source")}
    ds = Dataset.from_dict(data, features=features)
    tmp_path = shard_path.with_suffix(".parquet.tmp")
    ds.to_parquet(str(tmp_path))
    os.replace(tmp_path, shard_path)


def run_edgecase_pipeline(
    *,
    edgecase_mode: str,
    edgecase_paragraph_ratio: float,
    dakuten_char: str,
    line_join: str,
    apply_repo_normalize: bool,
    repo_dir: Path,
    resolved_fonts_root: Path,
    resolved_bg_dir: Path,
    cache_lines_dir: Path,
    out_path: Path,
    hf_dataset: str,
    hf_token: str | None,
    split: str,
    run_id: str,
    n_images: int,
    rows_per_shard: int,
    workers: int,
    seed: int,
    jpeg_quality: int,
    kana_bank: str | Path | None = None,
    real_kana: bool = False,
    real_kana_prob: float = 0.35,
    lines_path: str,
    resume: bool,
    override_previous: bool,
    override_scope: str,
    delete_patterns: list[str] | tuple[str, ...] | str | None = None,
    preview_n: int,
    skip_preview: bool,
    preview_only: bool,
    push_to_hub: bool,
    update_card: bool,
    dry_run_card: bool,
    commit_fn=None,
    run_script_fn=None,
) -> dict:
    import multiprocessing as mp

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi
    from tqdm import tqdm

    mode = edgecase_mode.strip().lower()
    single_modes = {
        "clean_paragraph": "clean_paragraph",
        "paragraph": "clean_paragraph",
        "multiline": "clean_paragraph",
        "dakuten": "dakuten",
        "japanese_dakuten": "dakuten",
        "ja_dakuten": "dakuten",
        "handakuten": "dakuten",
        "voicing": "dakuten",
        "dense_block": "dense_block",
        "dense": "dense_block",
        "long_vertical": "dense_block",
        "warped": "warped_dense",
        "hard_warp": "warped_dense",
        "perspective": "warped_dense",
        "short": "short",
        "whisper": "whisper",
        "thought": "whisper",
        "shout": "shout",
        "ruby": "ruby",
        "furigana": "ruby",
        "hard_scan": "hard_scan",
        "scan": "hard_scan",
        "bouten": "bouten",
        "split_bubble": "split_bubble",
        "ink_weight": "ink_weight",
        "narration_bar": "narration_bar",
        "webtoon": "webtoon",
        "steep_rotate": "steep_rotate",
        "mixed_script": "mixed_script",
        "backpage_bleed": "backpage_bleed",
        "hard_negative": "hard_negative",
        "hard_negatives": "hard_negative",
        "negatives": "hard_negative",
        "anthology": "anthology",
        "anthology_cover": "anthology_cover",
        "anthology_toc": "anthology_toc",
        "anthology_ad": "anthology_ad",
        "anthology_chapter_title": "anthology_chapter_title",
        "anthology_character_guide": "anthology_character_guide",
        "anthology_afterword": "anthology_afterword",
        "anthology_colophon": "anthology_colophon",
        "anthology_preview": "anthology_preview",
    }
    all_kinds = (
        "clean_paragraph",
        "dakuten",
        "dense_block",
        "warped_dense",
        "short",
        "whisper",
        "shout",
        "ruby",
        "hard_scan",
        "bouten",
        "split_bubble",
        "ink_weight",
        "narration_bar",
        "webtoon",
        "steep_rotate",
        "mixed_script",
        "backpage_bleed",
        "hard_negative",
        "anthology",
    )
    if mode in ("both", "all", "edgecases"):
        fixed_mode = None
        p_ratio = float(min(1.0, max(0.0, edgecase_paragraph_ratio)))
    elif mode in single_modes:
        fixed_mode = single_modes[mode]
        p_ratio = 1.0 if fixed_mode == "clean_paragraph" else 0.0
    else:
        valid = ", ".join((
            "all",
            "clean_paragraph",
            "dakuten",
            "dense_block",
            "warped",
            "short",
            "whisper",
            "shout",
            "ruby",
            "hard_scan",
        ))
        raise ValueError(f"Unknown edgecase_mode={edgecase_mode!r}. Use {valid}.")

    normalizer = import_repo_normalizer()
    if dakuten_char == "auto":
        probe = normalizer("ん゛") if apply_repo_normalize else "ん゛"
        resolved_dakuten = probe[-1] if len(probe) >= 2 else "゛"
    else:
        resolved_dakuten = dakuten_char
        if dakuten_char == "゛" and apply_repo_normalize:
            apply_repo_normalize = False

    join_str = detect_line_join(repo_dir, "ja", line_join, bg_dir=resolved_bg_dir)
    print(
        f"Edge-case pipeline: mode={mode}, paragraph_ratio={p_ratio:.2f}, "
        f"dakuten_char={resolved_dakuten!r} (U+{ord(resolved_dakuten):04X}), "
        f"apply_repo_normalize={apply_repo_normalize}, join={join_str!r}, "
        f"n_images={n_images:,}, workers={workers}"
    )

    blocks, real_dakuten, real_voiced, real_exclam = load_ja_corpora(
        cache_lines_dir, lines_path=lines_path, commit_fn=commit_fn
    )
    all_fonts, clean_fonts, expr_fonts = categorize_ja_fonts(resolved_fonts_root)
    print(
        f"Fonts ready (full-JP filtered): full_jp={len(all_fonts)}, clean_paragraph={len(clean_fonts)}, "
        f"expressive_dakuten={len(expr_fonts)}"
    )

    worker_cfg = {
        "repo_dir": str(repo_dir),
        "bg_dir": str(resolved_bg_dir),
        "blocks": blocks,
        "real_dakuten": real_dakuten,
        "real_voiced": real_voiced,
        "real_exclam": real_exclam,
        "all_fonts": all_fonts,
        "clean_fonts": clean_fonts,
        "expressive_fonts": expr_fonts,
        "seed": seed,
        "jpeg_quality": jpeg_quality,
        "kana_bank": str(kana_bank) if kana_bank else None,
        "real_kana": bool(real_kana),
        "real_kana_prob": float(real_kana_prob),
        "dakuten_char": resolved_dakuten,
        "join_str": join_str,
        "apply_normalize": apply_repo_normalize,
        "run_id": run_id,
        "split": split,
    }

    # Balanced edge-case mix in 'all' mode; respects edgecase_paragraph_ratio for the clean_paragraph slice
    other_share = max(0.15, 1.0 - p_ratio)
    mix_weights = (
        ("clean_paragraph", 1.0 - other_share),
        ("dakuten", other_share * 0.18),
        ("dense_block", other_share * 0.10),
        ("warped_dense", other_share * 0.06),
        ("hard_scan", other_share * 0.07),
        ("ruby", other_share * 0.07),
        ("whisper", other_share * 0.05),
        ("shout", other_share * 0.04),
        ("short", other_share * 0.04),
        ("bouten", other_share * 0.04),
        ("split_bubble", other_share * 0.04),
        ("ink_weight", other_share * 0.04),
        ("narration_bar", other_share * 0.04),
        ("webtoon", other_share * 0.04),
        ("steep_rotate", other_share * 0.03),
        ("mixed_script", other_share * 0.03),
        ("backpage_bleed", other_share * 0.03),
        ("anthology", other_share * 0.06),
        ("hard_negative", other_share * 0.04),
    )
    cum_slots: list[tuple[int, str]] = []
    acc = 0.0
    for k_name, w in mix_weights:
        acc += w
        cum_slots.append((int(round(acc * 1000)), k_name))

    def _kind_for(i: int) -> str:
        if fixed_mode is not None:
            return fixed_mode
        slot = i % 1000
        for cut, k_name in cum_slots:
            if slot < cut:
                return k_name
        return "dakuten"

    preview_bytes = None
    preview_filename = None
    if preview_only or not skip_preview:
        _worker_init(worker_cfg)
        prev_recs = []
        for i in range(max(2, preview_n)):
            kind = fixed_mode if fixed_mode is not None else all_kinds[i % len(all_kinds)]
            rec = _generate_one((i, kind))
            if rec is not None:
                prev_recs.append(rec)
                print(f"  [preview {i}] {rec['source']}: {rec['transcription'][:60]!r}")
        preview_png = out_path / f"preview-{run_id}.png"
        preview_bytes = _make_preview_png(prev_recs, preview_png)
        if preview_bytes is not None:
            preview_filename = preview_png.name
    if preview_only:
        return {
            "run_id": run_id,
            "split": split,
            "language": "ja",
            "edgecase_mode": mode,
            "preview_only": True,
            "preview_filename": preview_filename,
            "preview_bytes": preview_bytes,
        }

    data_dir = out_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    n_shards = (n_images + rows_per_shard - 1) // rows_per_shard
    ctx = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")

    with ctx.Pool(processes=max(1, workers), initializer=_worker_init, initargs=(worker_cfg,)) as pool:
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
                except Exception:
                    pass

            tasks = [(start_i + k, _kind_for(start_i + k)) for k in range(target_n)]
            rows = []
            for rec in tqdm(
                pool.imap_unordered(_generate_one, tasks, chunksize=32),
                total=len(tasks),
                desc=f"Shard {shard_idx + 1}/{n_shards}",
                unit="img",
            ):
                if rec is not None:
                    rows.append(rec)

            extra_i = n_images + shard_idx * 10_000
            while len(rows) < target_n:
                need = target_n - len(rows)
                retry_tasks = [(extra_i + k, _kind_for(extra_i + k)) for k in range(need)]
                extra_i += need
                for rec in pool.map(_generate_one, retry_tasks):
                    if rec is not None:
                        rows.append(rec)
                        if len(rows) >= target_n:
                            break

            rows.sort(key=lambda r: r["image_id"])
            _write_hf_parquet_shard(rows, shard_path)
            print(f"Wrote {shard_path.name}: {len(rows):,} rows ({shard_path.stat().st_size / 1e6:.1f} MB)")
            if commit_fn is not None:
                commit_fn()

    shards = sorted(data_dir.glob(f"{split}-append-{run_id}-*.parquet"))
    total_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in shards)
    total_size_mb = sum(p.stat().st_size for p in shards) / 1e6
    print(f"Validated {len(shards)} edge-case shard(s): {total_rows:,} rows, {total_size_mb:.1f} MB total.")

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
            print(f"Uploading {len(new_shards)} edge-case shard(s) ({rows_to_add:,} rows) to {hf_dataset}...")
            api.upload_folder(
                repo_id=hf_dataset,
                repo_type="dataset",
                folder_path=str(data_dir),
                path_in_repo="data",
                allow_patterns=[p.name for p in new_shards],
                delete_patterns=delete_patterns_arg,
                commit_message=f"Add {rows_to_add:,} edge-case synthetic crops ({split}, {mode})",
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
        except Exception as e:
            print(f"Dataset card update notice: {e}")

    if shards:
        sample_row = pq.read_table(shards[0]).to_pylist()[0]
        print("Sample Edge-Case Shard Record:")
        print(f"  image_id:      {sample_row['image_id']}")
        print(f"  transcription: {sample_row['transcription']!r}")
        print(f"  language:      {sample_row['language']}")
        print(f"  vertical:      {sample_row['vertical']}")
        print(f"  source:        {sample_row['source']}")
        print(f"  image bytes:   {len(sample_row['image']['bytes'])} bytes")

    return {
        "run_id": run_id,
        "split": split,
        "language": "ja",
        "edgecase_mode": mode,
        "shards_generated": len(shards),
        "total_rows": total_rows,
        "rows_uploaded": rows_to_add,
        "total_size_mb": round(total_size_mb, 2),
        "preview_filename": preview_filename,
        "preview_bytes": preview_bytes,
    }
