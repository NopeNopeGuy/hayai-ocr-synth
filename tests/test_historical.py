"""Unit tests for the Kotomiya07 historical Japanese manga-styled OCR split."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from manga_ocr_dev.synthetic_data_generator.historical import (
    HISTORICAL_MODES,
    clean_historical_text,
    extract_ink_layer_bgra,
    iter_kotomiya_lines,
    orient_historical_line,
    parse_kotomiya_text_tagged,
    resize_historical_line,
    run_historical_pipeline,
    stack_historical_alpha_columns,
    stylize_historical_line_bgr,
    stylize_historical_lines_bgr,
)


def _make_synthetic_vertical_scan(
    *,
    width: int = 96,
    height: int = 640,
    paper_bgr: tuple[int, int, int] = (176, 200, 224),
    ink_bgr: tuple[int, int, int] = (28, 30, 34),
    seed: int = 0,
) -> np.ndarray:
    """Create a synthetic vertical calligraphic line scan with aged paper & gradients."""
    rng = np.random.default_rng(seed)
    yy = np.linspace(0.78, 1.04, height, dtype=np.float32)[:, None, None]
    bg = np.clip(np.array(paper_bgr, dtype=np.float32)[None, None, :] * yy, 0, 255)
    bg = bg + rng.normal(0.0, 5.0, (height, width, 3)).astype(np.float32)
    img = np.clip(bg, 0, 255).astype(np.uint8)

    y = 26
    while y + 54 < height - 20:
        cx = width // 2 + int(rng.integers(-6, 7))
        cv2.line(img, (cx - 22, y + 10), (cx + 22, y + 12), ink_bgr, 6, lineType=cv2.LINE_AA)
        cv2.line(img, (cx, y), (cx + 2, y + 48), ink_bgr, 7, lineType=cv2.LINE_AA)
        cv2.rectangle(img, (cx - 16, y + 22), (cx + 16, y + 40), ink_bgr, 4, lineType=cv2.LINE_AA)
        y += int(rng.integers(68, 92))
    return img


def _encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_clean_historical_text_strips_edges_without_truncating():
    assert clean_historical_text("\t\u3000草木性譜地\x0c ") == "草木性譜地"
    assert clean_historical_text("  a\x00b  ") == "ab"
    assert clean_historical_text("   ") == ""
    assert clean_historical_text(None) == ""


def test_parse_kotomiya_text_tagged_keeps_clean_ruby_only():
    # Valid ruby with whitespace normalization & iteration marks (ゝ, ゞ, ヾ).
    res = parse_kotomiya_text_tagged(
        "又 <ruby>進<rt>すゝむ</rt></ruby>と<ruby>伏勢<rt>ふせゞい</rt></ruby><ruby>広<rt>ハヾ</rt></ruby>",
        plain_text="又進と伏勢広",
    )
    assert res == (
        "又<ruby>進<rt>すゝむ</rt></ruby>と<ruby>伏勢<rt>ふせゞい</rt></ruby><ruby>広<rt>ハヾ</rt></ruby>",
        True,
    )

    # Plain line without ruby tags (editorial spaces collapsed).
    assert parse_kotomiya_text_tagged("草木性譜　　　地", plain_text="草木性譜地") == ("草木性譜地", False)

    # Reject non-ruby / editorial / malformed markup.
    bad_cases = [
        ("山谷頗有<KAERI>レ</KAERI>之", "山谷頗有之"),
        ("甲<WARI>右<WARI_SEP>左</WARI>乙", "甲右左乙"),
        ("<ruby>親<rt>よみ</rt><rt2>ひだり</rt2></ruby>", "親"),
        ("《場所：木　村》本文", "本文"),
        ("本文【ママ】続き", "本文続き"),
        ("欠字□あり", "欠字□あり"),
        ("者章#1蘭也", "者章蘭也"),
        ("＿ニ本文", "本文"),
        ("（げきしやう｜しばゐ）芝居", "芝居"),
        ("（さても）本文", "本文"),  # editorial paren dropped from plain_text
        ("○<ruby>山<rt>三</rt></ruby>ザクラ", "○山ザクラ"),  # kanji numeral in <rt>
        ("アダ<ruby>人<rt>゛</rt></ruby>ニ", "アダ人ニ"),  # voicing-only <rt>
        ("<ruby>壊れた<rt>よみ</rt>", "壊れた"),  # unclosed ruby
        ("<ruby>空<rt></rt></ruby>", "空"),  # empty rt
        ("謎<UNKNOWN>タグ", "謎タグ"),  # unknown XML tag
    ]
    for tagged, plain in bad_cases:
        assert parse_kotomiya_text_tagged(tagged, plain_text=plain) is None, f"Should reject {tagged!r}"


def test_orient_historical_line_rotates_kotomiya_cw90():
    vert = _make_synthetic_vertical_scan(width=80, height=500)
    vert[:40, :, :] = (0, 0, 255)
    ccw = cv2.rotate(vert, cv2.ROTATE_90_COUNTERCLOCKWISE)
    restored = orient_historical_line(ccw, source_kind="kotomiya", bbox_width=80, bbox_height=500)
    assert restored is not None
    assert restored.shape == vert.shape
    assert float(restored[:30, :, 0].mean()) < 10.0
    assert float(restored[-30:, :, 0].mean()) > 120.0
    assert orient_historical_line(ccw, source_kind="kotomiya", bbox_width=500, bbox_height=80) is None


def test_resize_historical_line_preserves_aspect_without_upscaling():
    vert = _make_synthetic_vertical_scan(width=120, height=960)
    small = resize_historical_line(vert, target_width=60, max_height=1400)
    assert small.shape == (480, 60, 3)

    tiny = _make_synthetic_vertical_scan(width=40, height=200)
    same = resize_historical_line(tiny, target_width=80, max_height=1400)
    assert same.shape == tiny.shape


def test_extract_ink_layer_bgra_separates_ink_and_handles_blank():
    scan = _make_synthetic_vertical_scan(width=96, height=520)
    layer, cov = extract_ink_layer_bgra(
        scan,
        rng=np.random.default_rng(7),
        ink_color=(12, 12, 12),
        halo_px=3,
        glow_blur=2.5,
        glow_alpha=0.6,
        pad=4,
    )
    assert layer.ndim == 3 and layer.shape[2] == 4 and layer.dtype == np.uint8
    assert 0.02 < cov < 0.65
    assert int(layer[:2, :2, 3].max()) == 0

    blank = np.full((300, 64, 3), 235, dtype=np.uint8)
    _, blank_cov = extract_ink_layer_bgra(blank, rng=np.random.default_rng(0))
    assert blank_cov == 0.0


@pytest.mark.parametrize("mode", HISTORICAL_MODES)
def test_all_historical_modes_render_bgr(mode: str):
    scan = _make_synthetic_vertical_scan(width=96, height=560)
    ccw = cv2.rotate(scan, cv2.ROTATE_90_COUNTERCLOCKWISE)
    res = stylize_historical_line_bgr(
        ccw,
        source_kind="kotomiya",
        text="<ruby>草木<rt>くさき</rt></ruby>性譜地",
        renderer=None,
        rng=np.random.default_rng(123),
        mode=mode,
        lowres_prob=0.0,
    )
    assert res is not None
    out, meta = res
    assert out.ndim == 3 and out.shape[2] == 3 and out.dtype == np.uint8
    assert min(out.shape[:2]) >= 20
    assert out.shape[0] > out.shape[1]
    assert meta["mode"] == mode
    assert meta["vertical"] is True
    assert meta["has_ruby"] is True


def test_iter_kotomiya_lines_filters_tags_license_and_bbox(tmp_path: Path):
    pq_path = tmp_path / "train-00000.parquet"
    img_ccw = cv2.rotate(_make_synthetic_vertical_scan(width=64, height=320), cv2.ROTATE_90_COUNTERCLOCKWISE)
    png_bytes = _encode_png(img_ccw)
    table = pa.table(
        {
            "line_id": ["k1", "k2", "k3", "k4", "k5", "k6"],
            "page_id": ["p1"] * 6,
            "image": [{"bytes": png_bytes, "path": f"{i}.png"} for i in range(6)],
            "text": ["草木性譜", "許可外", "横長行", "辺に栽て", "漢文返点", "場所注記"],
            "text_tagged": [
                "草木性　譜",
                "許可外",
                "横長行",
                "<ruby>辺<rt>ほとり</rt></ruby>に<ruby>栽<rt>うゑ</rt></ruby>て",
                "漢文<KAERI>レ</KAERI>返点",
                "《場所：木》場所注記",
            ],
            "license": ["PDM-1.0", "CC-BY-NC-4.0", "CC-BY-4.0", "CC-BY-4.0", "PDM-1.0", "PDM-1.0"],
            "bbox_in_page_width": pa.array([64, 64, 320, 64, 64, 64], type=pa.int32()),
            "bbox_in_page_height": pa.array([320, 320, 64, 320, 320, 320], type=pa.int32()),
            "title": ["Book"] * 6,
        }
    )
    pq.write_table(table, pq_path)

    rows = list(iter_kotomiya_lines(tmp_path, local_parquet_files=[pq_path], use_text_tagged=True, seed=0))
    assert {r["text"] for r in rows} == {
        "草木性譜",
        "<ruby>辺<rt>ほとり</rt></ruby>に<ruby>栽<rt>うゑ</rt></ruby>て",
    }

    ruby_only = list(
        iter_kotomiya_lines(tmp_path, local_parquet_files=[pq_path], use_text_tagged=True, require_ruby=True, seed=0)
    )
    assert [r["text"] for r in ruby_only] == ["<ruby>辺<rt>ほとり</rt></ruby>に<ruby>栽<rt>うゑ</rt></ruby>て"]


def test_stack_historical_alpha_columns_is_rtl():
    col_right = np.full((100, 20), 0.30, dtype=np.float32)
    col_mid = np.full((120, 20), 0.60, dtype=np.float32)
    col_left = np.full((80, 20), 0.90, dtype=np.float32)
    stacked = stack_historical_alpha_columns(
        [col_right, col_mid, col_left],
        rng=np.random.default_rng(0),
        gap_ratio=0.25,
        align_mode="top",
        scale_jitter=False,
    )
    assert stacked.shape[1] == 70
    assert 120 <= stacked.shape[0] <= 126
    assert float(stacked[10:70, 0:20].mean()) == pytest.approx(0.90, abs=1e-4)
    assert float(stacked[10:70, 25:45].mean()) == pytest.approx(0.60, abs=1e-4)
    assert float(stacked[10:70, 50:70].mean()) == pytest.approx(0.30, abs=1e-4)
    assert float(stacked[:, 20:25].max()) == 0.0
    assert float(stacked[:, 45:50].max()) == 0.0


@pytest.mark.parametrize("mode", HISTORICAL_MODES)
def test_stacked_historical_modes_render_bgr(mode: str):
    c1 = cv2.rotate(_make_synthetic_vertical_scan(width=80, height=480, seed=1), cv2.ROTATE_90_COUNTERCLOCKWISE)
    c2 = cv2.rotate(_make_synthetic_vertical_scan(width=80, height=360, seed=2), cv2.ROTATE_90_COUNTERCLOCKWISE)
    c3 = cv2.rotate(_make_synthetic_vertical_scan(width=80, height=420, seed=3), cv2.ROTATE_90_COUNTERCLOCKWISE)
    res = stylize_historical_lines_bgr(
        [c1, c2, c3],
        source_kinds=["kotomiya", "kotomiya", "kotomiya"],
        texts=["<ruby>草木<rt>くさき</rt></ruby>性譜", "目録", "地之巻"],
        renderer=None,
        rng=np.random.default_rng(99),
        mode=mode,
        lowres_prob=0.0,
    )
    assert res is not None
    out, meta = res
    assert out.ndim == 3 and out.shape[2] == 3 and out.dtype == np.uint8
    assert meta["n_lines"] == 3
    assert meta["has_ruby"] is True
    assert meta["transcription"] == "<ruby>草木<rt>くさき</rt></ruby>性譜目録地之巻"
    assert meta["vertical"] is True
    assert meta["source_kind"] == "kotomiya"


def test_run_historical_pipeline_writes_tagged_stacked_parquet_and_preview(tmp_path: Path):
    pq_path = tmp_path / "train-00000.parquet"
    img_v = _make_synthetic_vertical_scan(width=80, height=460)
    png_ccw = _encode_png(cv2.rotate(img_v, cv2.ROTATE_90_COUNTERCLOCKWISE))
    n_rows = 40
    table = pa.table(
        {
            "line_id": [f"k{i}" for i in range(n_rows)],
            "page_id": ["p1"] * (n_rows // 2) + ["p2"] * (n_rows // 2),
            "image": [{"bytes": png_ccw, "path": f"{i}.png"} for i in range(n_rows)],
            "text": [f"古典{i}" for i in range(n_rows)],
            "text_tagged": [f"<ruby>古<rt>こ</rt></ruby>典{i}" for i in range(n_rows)],
            "license": ["PDM-1.0", "CC-BY-4.0"] * (n_rows // 2),
            "bbox_in_page_width": pa.array([80] * n_rows, type=pa.int32()),
            "bbox_in_page_height": pa.array([460] * n_rows, type=pa.int32()),
            "title": ["TestBook"] * n_rows,
        }
    )
    pq.write_table(table, pq_path)

    out_dir = tmp_path / "out"
    res = run_historical_pipeline(
        cache_dir=tmp_path / "cache",
        out_path=out_dir,
        hf_dataset="dummy/repo",
        hf_token=None,
        run_id="kotomiya_run",
        n_images=10,
        rows_per_shard=6,
        seed=42,
        stack_prob=0.6,
        max_stack_lines=3,
        local_kotomiya_parquets=[pq_path],
        push_to_hub=False,
        update_card=False,
        skip_preview=False,
        preview_n=6,
    )
    assert res["total_rows"] == 10
    assert res["shards_generated"] == 2
    assert res["preview_bytes"] is not None
    assert (out_dir / "preview-kotomiya_run.png").is_file()
    assert Path(res["attribution_manifest"]).is_file()

    shards = sorted((out_dir / "data").glob("japanese_historical-append-kotomiya_run-*.parquet"))
    assert len(shards) == 2
    tbl = pq.read_table(shards[0])
    assert set(tbl.column_names) == {"image", "image_id", "transcription", "language", "vertical", "source"}
    assert all(x == "ja" for x in tbl["language"].to_pylist())
    assert all(x is True for x in tbl["vertical"].to_pylist())
    assert all("<ruby>古<rt>こ</rt></ruby>" in x for x in tbl["transcription"].to_pylist())
    assert all("_ruby" in s for s in tbl["source"].to_pylist())
    attr_rows = [json.loads(ln) for ln in Path(res["attribution_manifest"]).read_text(encoding="utf-8").splitlines()]
    assert len(attr_rows) == 10
