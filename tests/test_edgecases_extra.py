"""Tests for extended edge cases, hard negatives, and anthology OCR crop layouts."""

import os

import cv2
import numpy as np
import pandas as pd
import pytest

from manga_ocr_dev.synthetic_data_generator.edgecases import VOICING_MARKS
from manga_ocr_dev.synthetic_data_generator.edgecases_extra import (
    ANTHOLOGY_TYPES,
    HARD_NEGATIVE_TYPES,
    apply_backpage_bleed_bgr,
    apply_chroma_bleed_bgr,
    apply_edge_bleed_bgr,
    apply_ink_weight_stress_bgr,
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
    draw_narration_bar_bgr,
    draw_split_subbubble_bgr,
)
from manga_ocr_dev.synthetic_data_generator.renderer import Renderer
from manga_ocr_dev.synthetic_data_generator.utils import is_drawable

FONT = "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"
CORPUS = [
    [
        "発展を遂げた貨幣経済に対して、",
        "後戻りする形の改革が民衆に",
        "受け入れられるはずもありません。",
        "同時に発表しあう場を増やしたい。",
    ]
]


def _make_renderer(tmp_path):
    bg = np.full((300, 300, 3), 230, dtype=np.uint8)
    p = str(tmp_path / "bg_0_0_300_300.jpg")
    cv2.imwrite(p, bg)
    return Renderer(background_df=pd.DataFrame([{"path": p, "h": 300, "w": 300, "ratio": 1.0}]))


@pytest.mark.parametrize("kind", HARD_NEGATIVE_TYPES)
def test_hard_negative_types_generate_valid_images(kind):
    rng = np.random.default_rng(101)
    img, meta = build_hard_negative_sample(rng, kind=kind)
    assert img.dtype == np.uint8
    assert min(img.shape[:2]) >= 64
    assert meta["source"] == f"hard_negative_{kind}"
    assert meta["negative_kind"] == kind
    assert meta["vertical"] is False


def test_extra_image_artifacts():
    src = np.full((160, 200, 3), 240, dtype=np.uint8)
    cv2.rectangle(src, (30, 30), (170, 130), (20, 20, 20), 3)
    rng = np.random.default_rng(55)
    assert not np.array_equal(apply_edge_bleed_bgr(src, rng=rng), src)
    assert not np.array_equal(apply_ink_weight_stress_bgr(src, mode="bleed", rng=rng), src)
    assert not np.array_equal(apply_ink_weight_stress_bgr(src, mode="thin", rng=rng), src)
    assert not np.array_equal(apply_backpage_bleed_bgr(src, strength=0.18, rng=rng), src)
    assert not np.array_equal(apply_chroma_bleed_bgr(src, rng=rng), src)
    assert not np.array_equal(draw_narration_bar_bgr(src, vertical=True, style="double_rule", rng=rng), src)
    split = draw_split_subbubble_bgr(src, ink_box=(20, 20, 180, 140), rng=rng)
    assert split.shape[0] > src.shape[0] or split.shape[1] > src.shape[1]


@pytest.mark.skipif(not os.path.exists(FONT), reason="test font not available")
def test_bouten_is_excluded_from_ink_mask(tmp_path):
    r = _make_renderer(tmp_path)
    np.random.seed(0)
    plain, plain_mask, _ = r.render_text(
        ["漢字テスト"],
        {"font_path": FONT, "font_size": 40, "vertical": True, "stroke_size": 0, "bouten": False, "irregular": False},
        return_ink_mask=True,
    )
    np.random.seed(0)
    marked, marked_mask, _ = r.render_text(
        ["漢字テスト"],
        {
            "font_path": FONT,
            "font_size": 40,
            "vertical": True,
            "stroke_size": 0,
            "bouten": True,
            "bouten_prob": 1.0,
            "irregular": False,
        },
        return_ink_mask=True,
    )
    # Bouten decor adds visible pixels to the composite layer but NEVER to ink_mask!
    assert (marked[:, :, 3] > 0).sum() > (plain[:, :, 3] > 0).sum()
    assert (marked_mask > 0).sum() == (plain_mask > 0).sum()


@pytest.mark.skipif(not os.path.exists(FONT), reason="test font not available")
@pytest.mark.parametrize("a_type", ANTHOLOGY_TYPES)
def test_anthology_crop_types_render(tmp_path, a_type):
    r = _make_renderer(tmp_path)
    rng = np.random.default_rng(202)
    lines, params = build_anthology_crop_sample(rng, CORPUS, FONT, is_drawable, VOICING_MARKS, anthology_type=a_type)
    assert params["anthology_type"] == a_type
    img, _ = r.render(lines, override_css_params=dict(params, hard_warp=False))
    assert img.dtype == np.uint8 and min(img.shape[:2]) >= 32


@pytest.mark.skipif(not os.path.exists(FONT), reason="test font not available")
def test_all_extra_stress_builders_render(tmp_path):
    r = _make_renderer(tmp_path)
    rng = np.random.default_rng(303)
    for builder in (
        build_bouten_sample,
        build_split_bubble_sample,
        build_ink_weight_sample,
        build_narration_bar_sample,
        build_webtoon_color_sample,
        build_steep_rotated_sample,
        build_backpage_bleed_sample,
    ):
        lines, params = builder(rng, CORPUS, FONT, is_drawable, VOICING_MARKS)
        img, _ = r.render(lines, override_css_params=dict(params, hard_warp=False))
        assert img.dtype == np.uint8 and min(img.shape[:2]) >= 32

    r_lines, gt_lines, params = build_mixed_script_sample(rng, CORPUS, FONT, is_drawable, VOICING_MARKS)
    assert all("<span" not in ln and "</span>" not in ln for ln in gt_lines)
    img, _ = r.render(r_lines, override_css_params=dict(params, hard_warp=False))
    assert img.dtype == np.uint8 and min(img.shape[:2]) >= 32
