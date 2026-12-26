"""Tests for hard geometric warps, dense multi-column edge cases, and fast render helpers."""

import os

import cv2
import numpy as np
import pandas as pd
import pytest

from manga_ocr_dev.synthetic_data_generator.edgecases import (
    _elongate_ja_line,
    apply_chromatic_aberration_bgr,
    apply_dust_and_scratches_bgr,
    apply_fold_crease_bgr,
    apply_gutter_shadow_bgr,
    apply_hard_warps_bgr,
    apply_moire_bgr,
    apply_motion_blur_bgr,
    apply_ordered_dither_bgr,
    apply_photocopy_threshold_bgr,
    build_dense_block_sample,
    build_hard_scan_sample,
    build_ruby_dialogue_sample,
    build_short_utterance_sample,
    build_shout_burst_sample,
    build_whisper_thought_sample,
    draw_bubble_shape_bgra,
    draw_frame_border_bgr,
    draw_panel_gutter_bgr,
    draw_spiky_bubble_edge_bgr,
    rotate_crop_bgr,
    warp_curved_bgr,
    warp_perspective_bgr,
)
from manga_ocr_dev.synthetic_data_generator.renderer import (
    Renderer,
    blend,
    crop_by_alpha,
)
from manga_ocr_dev.synthetic_data_generator.utils import is_drawable

FONT = "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"


def _sample_card(gray=False):
    img = np.full((180, 220) if gray else (180, 220, 3), 245, dtype=np.uint8)
    col = 15 if gray else (15, 15, 15)
    cv2.rectangle(img, (30, 30), (190, 150), col, 3)
    cv2.line(img, (60, 40), (60, 140), col, 4)
    cv2.line(img, (120, 40), (120, 140), col, 4)
    return img


@pytest.mark.parametrize("mode", ["keystone", "tilt", "trapezoid", "extreme"])
@pytest.mark.parametrize("gray", [False, True])
def test_warp_perspective_modes_and_shapes(mode, gray):
    src = _sample_card(gray=gray)
    rng = np.random.default_rng(7)
    out = warp_perspective_bgr(src, strength=0.22, mode=mode, rng=rng)
    assert out.dtype == np.uint8
    assert out.ndim == src.ndim
    assert min(out.shape[:2]) >= 16
    assert out.shape != src.shape or not np.array_equal(out, src)


def test_warp_perspective_zero_is_noop():
    src = _sample_card()
    out = warp_perspective_bgr(src, strength=0.0, mode="keystone")
    assert np.array_equal(out, src)


@pytest.mark.parametrize("mode", ["curl_x", "curl_y", "barrel", "pincushion", "wave"])
@pytest.mark.parametrize("gray", [False, True])
def test_warp_curved_modes(mode, gray):
    src = _sample_card(gray=gray)
    rng = np.random.default_rng(11)
    out = warp_curved_bgr(src, strength=0.10, mode=mode, rng=rng)
    assert out.dtype == np.uint8
    assert out.shape == src.shape
    assert not np.array_equal(out, src)


def test_rotate_crop_expands_canvas():
    src = _sample_card()
    out = rotate_crop_bgr(src, 20.0)
    assert out.shape[0] > src.shape[0]
    assert out.shape[1] > src.shape[1]
    assert np.array_equal(rotate_crop_bgr(src, 0.0), src)

    # Narrow vertical strip rotated 32° must keep its full centered ink (regression for cap_scale center shift)
    strip = np.full((360, 60, 3), 255, dtype=np.uint8)
    cv2.rectangle(strip, (10, 15), (50, 345), (0, 0, 0), -1)
    rot_strip = rotate_crop_bgr(strip, 32.0, border_mode=cv2.BORDER_CONSTANT, border_value=(255, 255, 255))
    dark_px = (rot_strip[:, :, 0] < 30).sum()
    orig_dark = (strip[:, :, 0] < 30).sum()
    # Scaled by s = cap_scale / (nw/w) -> area scales by s^2; check both endpoints survive near opposite corners
    assert dark_px > 0.10 * orig_dark
    ys, xs = np.where(rot_strip[:, :, 0] < 30)
    assert ys.min() < rot_strip.shape[0] * 0.20 and ys.max() > rot_strip.shape[0] * 0.80
    assert xs.min() < rot_strip.shape[1] * 0.25 and xs.max() > rot_strip.shape[1] * 0.75


@pytest.mark.parametrize("bg_val", [255, 18])
def test_spiky_border_preserves_ink_box_interior(bg_val):
    img = np.full((240, 280, 3), bg_val, dtype=np.uint8)
    ink_box = (24, 24, 256, 216)
    rng = np.random.default_rng(3)
    out = draw_spiky_bubble_edge_bgr(img, rng=rng, ink_box=ink_box)
    # Interior of ink_box must remain completely untouched (zero glyph occlusion!)
    x0, y0, x1, y1 = ink_box
    assert np.array_equal(out[y0:y1, x0:x1], img[y0:y1, x0:x1])
    # Corners outside ink_box must have drawn spikes
    assert not np.array_equal(out, img)


def test_frame_gutter_and_motion_blur():
    src = _sample_card()
    rng = np.random.default_rng(5)
    framed = draw_frame_border_bgr(src, rng=rng)
    assert framed.shape == src.shape and not np.array_equal(framed, src)

    shaded = apply_gutter_shadow_bgr(src, strength=0.35, rng=rng)
    assert shaded.shape == src.shape
    assert float(shaded.mean()) < float(src.mean())

    blurred = apply_motion_blur_bgr(src, ksize=5, angle_deg=30.0, rng=rng)
    assert blurred.shape == src.shape and not np.array_equal(blurred, src)


def test_apply_hard_warps_respects_explicit_false():
    src = _sample_card()
    out, info = apply_hard_warps_bgr(
        src,
        {
            "hard_warp": False,
            "spiky_border": False,
            "frame_border": False,
            "perspective": False,
            "warp_curve": False,
            "gutter_shadow": False,
            "motion_blur": False,
        },
        is_clean=True,
    )
    assert info == {}
    assert np.array_equal(out, src)


def test_elongate_ja_line_extends_vowel_and_bang():
    rng = np.random.default_rng(42)
    out = _elongate_ja_line(rng, "あいうえお！", max_len=14)
    assert len(out) >= len("あいうえお！")
    assert out.startswith("あいうえお")
    assert out.endswith("！")


def test_fast_blend_and_crop_by_alpha_match_reference():
    rng = np.random.default_rng(19)
    bg = rng.integers(0, 256, (120, 140, 3), dtype=np.uint8)
    fg = np.zeros((120, 140, 4), dtype=np.uint8)
    fg[20:90, 30:110, :3] = rng.integers(0, 256, (70, 80, 3), dtype=np.uint8)
    fg[20:90, 30:110, 3] = rng.integers(0, 256, (70, 80), dtype=np.uint8)

    # Reference float32 alpha blend
    a = fg[:, :, 3:4].astype(np.float32) / 255.0
    ref = np.clip(bg.astype(np.float32) * (1.0 - a) + fg[:, :, :3].astype(np.float32) * a, 0, 255).astype(np.uint8)
    fast = blend(fg, bg)
    assert np.max(np.abs(fast.astype(int) - ref.astype(int))) <= 1

    cropped = crop_by_alpha(fg, 4)
    assert cropped.shape[0] <= 78 and cropped.shape[1] <= 88


@pytest.mark.skipif(not os.path.exists(FONT), reason="test font not available")
def test_build_dense_block_and_render_with_perspective(tmp_path):
    bg = np.full((300, 300, 3), 240, dtype=np.uint8)
    bg_p = str(tmp_path / "bg_0_0_300_300.jpg")
    cv2.imwrite(bg_p, bg)
    r = Renderer(background_df=pd.DataFrame([{"path": bg_p, "h": 300, "w": 300, "ratio": 1.0}]))

    corpus = [
        [
            "あいうえおかきくけこさしすせそ",
            "たちつてとなにぬねのはひふへほ",
            "まみむめもやゆよらりるれろわをん",
            "かきくけこさしすせそたちつてと",
        ]
    ]
    exclam = ["あああ！", "おおおっ！", "いいいー！"]
    rng = np.random.default_rng(123)
    lines, params = build_dense_block_sample(
        rng, corpus, FONT, is_drawable, real_exclam=exclam, force_warp=True
    )
    assert 6 <= len(lines) <= 16
    assert params["vertical"] is True
    assert params["hard_warp"] is True
    assert params["perspective"] is not False

    np.random.seed(123)
    img, out_params = r.render(lines, override_css_params=params)
    assert img.dtype == np.uint8
    assert min(img.shape[:2]) >= 120
    assert max(img.shape[:2]) <= params["max_size"]
    assert "perspective" in out_params.get("applied_warps", {})


@pytest.mark.parametrize("style", ["shout", "thought", "whisper", "tremble"])
def test_draw_bubble_shape_bgra_styles(style):
    rng = np.random.default_rng(13)
    bubble = draw_bubble_shape_bgra(
        (240, 280),
        (36, 36, 244, 204),
        style,
        (255, 255, 255, 255),
        (0, 0, 0, 255),
        2,
        rng=rng,
    )
    assert bubble.shape == (240, 280, 4) and bubble.dtype == np.uint8
    assert (bubble[:, :, 3] > 200).sum() > 10_000
    # Contour ink must be present (dark pixels)
    assert ((bubble[:, :, 3] > 200) & (bubble[:, :, 0] < 40)).sum() > 100


@pytest.mark.parametrize("gray", [False, True])
def test_scan_artifacts_preserve_shape_and_modify_pixels(gray):
    src = _sample_card(gray=gray)
    rng = np.random.default_rng(21)
    assert not np.array_equal(draw_panel_gutter_bgr(src, rng=rng), src)
    assert not np.array_equal(apply_moire_bgr(src, strength=0.18, rng=rng), src)
    assert not np.array_equal(apply_fold_crease_bgr(src, strength=40.0, rng=rng), src)
    assert not np.array_equal(apply_dust_and_scratches_bgr(src, density=1.0, rng=rng), src)
    assert not np.array_equal(apply_ordered_dither_bgr(src, strength=0.4), src)
    assert not np.array_equal(apply_photocopy_threshold_bgr(src, rng=rng), src)
    if not gray:
        assert not np.array_equal(apply_chromatic_aberration_bgr(src, shift=2, rng=rng), src)
    else:
        assert np.array_equal(apply_chromatic_aberration_bgr(src, shift=2, rng=rng), src)


@pytest.mark.skipif(not os.path.exists(FONT), reason="test font not available")
def test_new_edgecase_builders_and_ruby_gt_invariant(tmp_path):
    bg = np.full((300, 300, 3), 235, dtype=np.uint8)
    bg_p = str(tmp_path / "bg_0_0_300_300.jpg")
    cv2.imwrite(bg_p, bg)
    r = Renderer(background_df=pd.DataFrame([{"path": bg_p, "h": 300, "w": 300, "ratio": 1.0}]))
    corpus = [["発展を遂げた貨幣経済に対して、後戻りする形の改革が民衆に受け入れられるはずもありません。"]]
    exclam = ["あああ！", "おおおっ！"]
    rng = np.random.default_rng(99)

    s_lines, s_params = build_short_utterance_sample(rng, corpus, FONT, is_drawable, real_exclam=exclam)
    assert len(s_lines) == 1 and 1 <= len(s_lines[0]) <= 8
    img, _ = r.render(s_lines, override_css_params=dict(s_params, max_size=600))
    assert min(img.shape[:2]) >= 32

    w_lines, w_params = build_whisper_thought_sample(rng, corpus, FONT, is_drawable)
    assert w_params["bubble_style"] in ("whisper", "thought", "tremble")
    img, _ = r.render(w_lines, override_css_params=dict(w_params, dialogue_wave=0.06, bubble_alpha=0.75))
    assert min(img.shape[:2]) >= 32

    sh_lines, sh_params = build_shout_burst_sample(rng, corpus, FONT, is_drawable, real_exclam=exclam)
    assert sh_params["bubble_style"] == "shout"
    img, _ = r.render(sh_lines, override_css_params=sh_params)
    assert min(img.shape[:2]) >= 32

    r_lines, gt_lines, rb_params = build_ruby_dialogue_sample(rng, corpus, FONT, is_drawable)
    # GT must never contain ruby markup!
    assert any("<ruby>" in ln for ln in r_lines)
    assert all("<ruby>" not in ln and "<rt>" not in ln for ln in gt_lines)
    assert rb_params["raw_scan_hard"] is False
    img, _ = r.render(r_lines, override_css_params=rb_params)
    assert min(img.shape[:2]) >= 120

    hs_lines, hs_params = build_hard_scan_sample(rng, corpus, FONT, is_drawable, real_exclam=exclam)
    assert hs_params["hard_scan"] is True
    img, _ = r.render(hs_lines, override_css_params=hs_params)
    assert min(img.shape[:2]) >= 32


@pytest.mark.skipif(not os.path.exists(FONT), reason="test font not available")
def test_inject_nonstd_dakuten_and_placement_modes(tmp_path):
    from manga_ocr_dev.synthetic_data_generator.edgecases import (
        VOICING_MARKS,
        inject_nonstd_dakuten,
        split_graphemes_with_voicing,
    )

    rng = np.random.default_rng(7)
    out = inject_nonstd_dakuten("あいうえおんっー", rng, prob=1.0, max_marks=2, allow_handakuten_prob=0.0)
    assert any(ch in VOICING_MARKS for ch in out)
    # Never double-stack two voicing marks on the same base character
    out2 = inject_nonstd_dakuten("あ゛", rng, prob=1.0, max_marks=2)
    assert out2 == "あ゛"
    # Expanded consonant pool works too
    out3 = inject_nonstd_dakuten("なにぬ", rng, prob=1.0, max_marks=1, allow_consonant=True, allow_handakuten_prob=0.0)
    assert any(ch in VOICING_MARKS for ch in out3)
    assert all(len(cl) <= 2 for cl in split_graphemes_with_voicing(out3))

    bg = np.full((240, 240, 3), 255, dtype=np.uint8)
    bg_p = str(tmp_path / "bg_dak.jpg")
    cv2.imwrite(bg_p, bg)
    r = Renderer(background_df=pd.DataFrame([{"path": bg_p, "h": 240, "w": 240, "ratio": 1.0}]))

    renders = {}
    for mode in ("tight", "auto", "loose"):
        np.random.seed(123)
        img, _ = r.render_text(
            ["ん゛あ゛っ゛ー゛"],
            {
                "lang": "ja",
                "font_path": FONT,
                "font_size": 54,
                "vertical": True,
                "stroke_size": 0,
                "shadow_size": 0,
                "hollow": False,
                "faint": False,
                "distress": False,
                "extrude": False,
                "dakuten_placement": mode,
            },
        )
        assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 4
        assert (img[:, :, 3] > 20).sum() > 200
        renders[mode] = img
    # Loose placement mode expands pad relative to tight/auto
    assert renders["loose"].shape[0] > renders["tight"].shape[0]
    assert renders["loose"].shape[1] > renders["tight"].shape[1]


