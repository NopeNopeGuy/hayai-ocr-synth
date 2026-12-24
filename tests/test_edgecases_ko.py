"""Tests for Korean webtoon/manhwa edge-case split generation."""

import os

import cv2
import numpy as np
import pandas as pd
import pytest

from manga_ocr_dev.synthetic_data_generator.edgecases_ko import (
    KO_EDGECASE_MODES,
    _decompose_hangul,
    apply_color_tint_bgr,
    build_ko_color_wash_sample,
    build_ko_floating_sfx_sample,
    build_ko_hard_scan_sample,
    build_ko_shout_burst_sample,
    build_ko_tilted_sfx_sample,
    build_ko_vertical_dialogue_sample,
    build_ko_vertical_sfx_sample,
    build_ko_webtoon_color_sample,
    categorize_ko_fonts,
    compose_hangul,
)
from manga_ocr_dev.synthetic_data_generator.renderer import Renderer
from manga_ocr_dev.synthetic_data_generator.utils import is_drawable

FONT = "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"
KO_CORPUS = [
    "으윽... 정말 못 참겠어!",
    "아니, 잠깐만 기다려줘!",
    "어째서 이런 일이 벌어졌지?",
    "그만해! 더 이상은 무리야.",
]


def _make_renderer(tmp_path):
    bg = np.full((320, 320, 3), 205, dtype=np.uint8)
    cv2.line(bg, (0, 60), (320, 260), (60, 60, 60), 6)
    p = str(tmp_path / "bg_0_0_320_320.jpg")
    cv2.imwrite(p, bg)
    return Renderer(background_df=pd.DataFrame([{"path": p, "h": 320, "w": 320, "ratio": 1.0}]))


def test_compose_decompose_hangul_roundtrip():
    for sample in ("후", "보", "봅", "쮸", "츄", "우", "웁", "오", "훗", "으", "윽", "움", "찔", "가", "힣"):
        onset, vowel, coda = _decompose_hangul(sample)
        assert compose_hangul(onset, vowel, coda) == sample


def test_apply_color_tint_bgr_preserves_shape_and_tints_channel():
    gray_src = np.full((80, 80, 3), 200, dtype=np.uint8)
    red_out = apply_color_tint_bgr(gray_src, "crimson", strength=0.8)
    assert red_out.shape == (80, 80, 3) and red_out.dtype == np.uint8
    # Red channel (index 2 in BGR) should strongly exceed blue channel (index 0)
    assert float(red_out[:, :, 2].mean()) > float(red_out[:, :, 0].mean()) + 40.0

    blue_out = apply_color_tint_bgr(gray_src, "blue", strength=0.8)
    assert float(blue_out[:, :, 0].mean()) > float(blue_out[:, :, 2].mean()) + 40.0


@pytest.mark.skipif(not os.path.exists(FONT), reason="test font not available")
def test_color_tint_keeps_bgr_output_for_black_text(tmp_path):
    r = _make_renderer(tmp_path)
    np.random.seed(7)
    img, _ = r.render(
        ["후보봅!"],
        override_css_params={
            "lang": "ko",
            "font_path": FONT,
            "font_size": 72,
            "vertical": True,
            "sfx": True,
            "text_color": "black",
            "stroke_color": "white",
            "stroke_size": 6,
            "color_mode": "solid",
            "color_tint": "crimson",
            "color_tint_strength": 0.75,
            "draw_bubble": False,
            "tight": True,
        },
    )
    assert img.ndim == 3 and img.shape[2] == 3
    assert float(img[:, :, 2].mean()) > float(img[:, :, 0].mean()) + 25.0


@pytest.mark.skipif(not os.path.exists(FONT), reason="test font not available")
def test_sfx_base_aspect_stretches_vertically(tmp_path):
    r = _make_renderer(tmp_path)
    base = {
        "lang": "ko",
        "font_path": FONT,
        "font_size": 64,
        "vertical": True,
        "sfx": True,
        "sfx_curve": "straight",
        "sfx_wobble": 0.0,
        "sfx_rotate": 0.0,
        "sfx_persp": 0.0,
        "sfx_aspect": 0.0,
        "sfx_block_rotate": 0.0,
        "letter_spacing": 0.0,
        "stroke_size": 2,
    }
    np.random.seed(0)
    sq_img, _ = r.render_text(["후보봅"], {**base})
    np.random.seed(0)
    tall_img, _ = r.render_text(["후보봅"], {**base, "sfx_base_aspect": (0.65, 1.30)})
    sq_ratio = sq_img.shape[0] / max(1, sq_img.shape[1])
    tall_ratio = tall_img.shape[0] / max(1, tall_img.shape[1])
    assert tall_ratio > sq_ratio * 1.4


@pytest.mark.skipif(not os.path.exists(FONT), reason="test font not available")
@pytest.mark.parametrize("mode", KO_EDGECASE_MODES)
def test_all_ko_edgecase_builders_render(tmp_path, mode):
    r = _make_renderer(tmp_path)
    rng = np.random.default_rng(123)
    builders = {
        "ko_vertical_sfx": lambda: build_ko_vertical_sfx_sample(rng, FONT, is_drawable),
        "ko_color_wash": lambda: build_ko_color_wash_sample(rng, FONT, is_drawable, KO_CORPUS),
        "ko_shout_burst": lambda: build_ko_shout_burst_sample(rng, FONT, is_drawable, KO_CORPUS),
        "ko_tilted_sfx": lambda: build_ko_tilted_sfx_sample(rng, FONT, is_drawable),
        "ko_floating_sfx": lambda: build_ko_floating_sfx_sample(rng, FONT, is_drawable),
        "ko_vertical_dialogue": lambda: build_ko_vertical_dialogue_sample(rng, KO_CORPUS, FONT, is_drawable),
        "ko_webtoon_color": lambda: build_ko_webtoon_color_sample(rng, KO_CORPUS, FONT, is_drawable),
        "ko_hard_scan": lambda: build_ko_hard_scan_sample(rng, KO_CORPUS, FONT, is_drawable),
    }
    lines, params = builders[mode]()
    assert lines and all(ln.strip() for ln in lines)
    assert params["lang"] == "ko"
    img, out_p = r.render(lines, override_css_params=params)
    assert img.dtype == np.uint8 and min(img.shape[:2]) >= 32
    if mode in ("ko_color_wash", "ko_webtoon_color"):
        assert img.ndim == 3 and img.shape[2] == 3
    if mode == "ko_tilted_sfx":
        assert out_p.get("sfx_burst") is False
        assert out_p.get("sfx_speedlines") is False


@pytest.mark.skipif(not os.path.exists(FONT), reason="test font not available")
def test_categorize_ko_fonts_finds_noto_cjk():
    from pathlib import Path

    all_f, clean_f, expr_f = categorize_ko_fonts(Path(FONT).parent)
    assert FONT in all_f
    assert clean_f and expr_f


@pytest.mark.skipif(not os.path.exists(FONT), reason="test font not available")
def test_run_ko_edgecase_pipeline_local_shard(tmp_path):
    pytest.importorskip("datasets")
    pyarrow_pq = pytest.importorskip("pyarrow.parquet")
    from manga_ocr_dev.synthetic_data_generator.edgecases_ko import run_ko_edgecase_pipeline

    bg_dir = tmp_path / "bg"
    bg_dir.mkdir()
    bg_path = bg_dir / "bg_0_0_320_320.jpg"
    cv2.imwrite(str(bg_path), np.full((320, 320, 3), 210, dtype=np.uint8))
    pd.DataFrame([{"path": str(bg_path), "h": 320, "w": 320, "ratio": 1.0}]).to_csv(
        bg_dir / "manifest.csv", index=False
    )

    lines_file = tmp_path / "ko_lines.txt"
    lines_file.write_text("\n".join(KO_CORPUS) + "\n", encoding="utf-8")

    from pathlib import Path

    out_dir = tmp_path / "out"
    res = run_ko_edgecase_pipeline(
        edgecase_mode="ko_all",
        repo_dir=tmp_path,
        resolved_fonts_root=Path(FONT).parent,
        resolved_bg_dir=bg_dir,
        cache_lines_dir=tmp_path / "cache_lines",
        out_path=out_dir,
        hf_dataset="JustANormalTinkerer/hayai-synth-multilingual",
        hf_token=None,
        split="korean_edgecases",
        run_id="testrun",
        n_images=4,
        rows_per_shard=4,
        workers=1,
        seed=0,
        jpeg_quality=90,
        lines_path=str(lines_file),
        resume=False,
        override_previous=False,
        override_scope="split",
        preview_n=2,
        skip_preview=True,
        preview_only=False,
        push_to_hub=False,
        update_card=False,
    )
    assert res["split"] == "korean_edgecases"
    assert res["language"] == "ko"
    assert res["total_rows"] == 4
    shard = out_dir / "data" / "korean_edgecases-append-testrun-00000.parquet"
    assert shard.is_file()
    tbl = pyarrow_pq.read_table(shard)
    assert set(tbl.column_names) == {"image", "image_id", "transcription", "language", "vertical", "source"}
    rows = tbl.to_pylist()
    assert all(row["language"] == "ko" and row["transcription"] for row in rows)
