"""Unit tests for the historical Japanese manga-styled OCR split."""

from __future__ import annotations

import io
import json
import tarfile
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
    load_ybeach_line_records,
    orient_historical_line,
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
    # Paper background with uneven lighting gradient simulating old washi scans.
    yy = np.linspace(0.78, 1.04, height, dtype=np.float32)[:, None, None]
    bg = np.clip(np.array(paper_bgr, dtype=np.float32)[None, None, :] * yy, 0, 255)
    bg = bg + rng.normal(0.0, 5.0, (height, width, 3)).astype(np.float32)
    img = np.clip(bg, 0, 255).astype(np.uint8)

    # Draw stylized stacked brush-like glyph blocks (never real text).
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


def test_orient_historical_line_rotates_kotomiya_cw90():
    vert = _make_synthetic_vertical_scan(width=80, height=500)
    # Mark top of the vertical column with a bright ink block so we verify CW90 orientation.
    vert[:40, :, :] = (0, 0, 255)
    # Kotomiya07 stores columns rotated 90 deg CCW (top of column on the LEFT).
    ccw = cv2.rotate(vert, cv2.ROTATE_90_COUNTERCLOCKWISE)
    restored = orient_historical_line(ccw, source_kind="kotomiya", bbox_width=80, bbox_height=500)
    assert restored is not None
    assert restored.shape == vert.shape
    # Marker (0, 0, 255) must be back at the TOP of the vertical column (blue channel ~0 vs paper ~180).
    assert float(restored[:30, :, 0].mean()) < 10.0
    assert float(restored[-30:, :, 0].mean()) > 120.0

    # Reject bbox wider than tall on Kotomiya07.
    assert orient_historical_line(ccw, source_kind="kotomiya", bbox_width=500, bbox_height=80) is None

    # ybeach is already upright vertical.
    yb = orient_historical_line(vert, source_kind="ybeach")
    assert yb is not None and yb.shape == vert.shape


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
    # Corners/margins padded around text stay transparent.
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
        text="草木性譜地",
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


def test_load_ybeach_line_records_filters_min_correlation(tmp_path: Path):
    tar_path = tmp_path / "train-00000.tar"
    img_bytes = _encode_png(_make_synthetic_vertical_scan(width=64, height=320, paper_bgr=(200, 200, 200)))
    samples = [
        ("line-0001", img_bytes, {"text": "近江国", "min_correlation": 0.95, "attribution": "srcA"}),
        ("line-0002", img_bytes, {"text": "低品質", "min_correlation": 0.50, "attribution": "srcB"}),
        ("line-0003", img_bytes, {"text": "   ", "min_correlation": 0.99, "attribution": "srcC"}),
    ]
    with tarfile.open(tar_path, "w") as tf:
        for stem, p_bytes, meta in samples:
            for ext, payload in (("png", p_bytes), ("json", json.dumps(meta, ensure_ascii=False).encode("utf-8"))):
                info = tarfile.TarInfo(name=f"{stem}.{ext}")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))

    recs = load_ybeach_line_records(tmp_path, min_correlation=0.80, seed=42, tar_paths=[tar_path])
    assert len(recs) == 1
    assert recs[0]["text"] == "近江国"
    assert recs[0]["source_kind"] == "ybeach"
    assert recs[0]["attribution"] == "srcA"


def test_iter_kotomiya_lines_filters_license_and_bbox(tmp_path: Path):
    pq_path = tmp_path / "train-00000.parquet"
    img_ccw = cv2.rotate(_make_synthetic_vertical_scan(width=64, height=320), cv2.ROTATE_90_COUNTERCLOCKWISE)
    png_bytes = _encode_png(img_ccw)
    table = pa.table(
        {
            "line_id": ["k1", "k2", "k3", "k4"],
            "image": [{"bytes": png_bytes, "path": f"{i}.png"} for i in range(4)],
            "text": ["草木性譜", "許可外", "横長行", "　目録"],
            "license": ["PDM-1.0", "CC-BY-NC-4.0", "CC-BY-4.0", "CC-BY-4.0"],
            "bbox_in_page_width": pa.array([64, 64, 320, 64], type=pa.int32()),
            "bbox_in_page_height": pa.array([320, 320, 64, 320], type=pa.int32()),
            "title": ["Book1", "Book2", "Book3", "Book4"],
        }
    )
    pq.write_table(table, pq_path)

    rows = list(iter_kotomiya_lines(tmp_path, local_parquet_files=[pq_path], seed=0))
    texts = {r["text"] for r in rows}
    assert texts == {"草木性譜", "目録"}
    assert all(r["source_kind"] == "kotomiya" for r in rows)


def test_run_historical_pipeline_writes_hf_parquet_and_preview(tmp_path: Path):
    pq_path = tmp_path / "train-00000.parquet"
    img_v = _make_synthetic_vertical_scan(width=80, height=460)
    png_ccw = _encode_png(cv2.rotate(img_v, cv2.ROTATE_90_COUNTERCLOCKWISE))
    png_yb = _encode_png(_make_synthetic_vertical_scan(width=80, height=460, paper_bgr=(210, 210, 210), seed=9))

    table = pa.table(
        {
            "line_id": [f"k{i}" for i in range(6)],
            "image": [{"bytes": png_ccw, "path": f"{i}.png"} for i in range(6)],
            "text": [f"古典籍{i}" for i in range(6)],
            "license": ["PDM-1.0", "CC-BY-4.0"] * 3,
            "bbox_in_page_width": pa.array([80] * 6, type=pa.int32()),
            "bbox_in_page_height": pa.array([460] * 6, type=pa.int32()),
            "title": ["TestBook"] * 6,
        }
    )
    pq.write_table(table, pq_path)

    tar_path = tmp_path / "yb-00000.tar"
    with tarfile.open(tar_path, "w") as tf:
        for i in range(3):
            meta = json.dumps(
                {"text": f"史料{i}", "min_correlation": 0.94, "attribution": "HI"},
                ensure_ascii=False,
            ).encode("utf-8")
            for ext, payload in (("png", png_yb), ("json", meta)):
                info = tarfile.TarInfo(name=f"yb-{i}.{ext}")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))

    out_dir = tmp_path / "out"
    res = run_historical_pipeline(
        cache_dir=tmp_path / "cache",
        out_path=out_dir,
        hf_dataset="dummy/repo",
        hf_token=None,
        run_id="testrun",
        n_images=10,
        rows_per_shard=6,
        seed=42,
        ybeach_ratio=0.35,
        local_kotomiya_parquets=[pq_path],
        local_ybeach_tars=[tar_path],
        push_to_hub=False,
        update_card=False,
        skip_preview=False,
        preview_n=6,
    )
    assert res["total_rows"] == 10
    assert res["shards_generated"] == 2
    assert res["preview_bytes"] is not None
    assert (out_dir / "preview-testrun.png").is_file()
    assert Path(res["attribution_manifest"]).is_file()

    shards = sorted((out_dir / "data").glob("japanese_historical-append-testrun-*.parquet"))
    assert len(shards) == 2
    tbl = pq.read_table(shards[0])
    assert set(tbl.column_names) == {"image", "image_id", "transcription", "language", "vertical", "source"}
    assert all(x == "ja" for x in tbl["language"].to_pylist())
    assert all(x is True for x in tbl["vertical"].to_pylist())
    assert all(isinstance(x, str) and x for x in tbl["transcription"].to_pylist())


def test_stack_historical_alpha_columns_is_rtl():
    # Give each column a distinct constant alpha intensity so we prove exact RTL order.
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
    assert stacked.shape[1] == 70  # 20 + 5 + 20 + 5 + 20
    assert 120 <= stacked.shape[0] <= 126
    assert float(stacked[10:70, 0:20].mean()) == pytest.approx(0.90, abs=1e-4)
    assert float(stacked[10:70, 25:45].mean()) == pytest.approx(0.60, abs=1e-4)
    assert float(stacked[10:70, 50:70].mean()) == pytest.approx(0.30, abs=1e-4)
    # Gap strips stay transparent.
    assert float(stacked[:, 20:25].max()) == 0.0
    assert float(stacked[:, 45:50].max()) == 0.0


@pytest.mark.parametrize("mode", HISTORICAL_MODES)
def test_stacked_historical_modes_render_bgr(mode: str):
    c1 = cv2.rotate(_make_synthetic_vertical_scan(width=80, height=480, seed=1), cv2.ROTATE_90_COUNTERCLOCKWISE)
    c2 = cv2.rotate(_make_synthetic_vertical_scan(width=80, height=360, seed=2), cv2.ROTATE_90_COUNTERCLOCKWISE)
    c3 = _make_synthetic_vertical_scan(width=80, height=420, paper_bgr=(210, 210, 210), seed=3)
    res = stylize_historical_lines_bgr(
        [c1, c2, c3],
        source_kinds=["kotomiya", "kotomiya", "ybeach"],
        texts=["草木性譜地", "目録", "近江国"],
        renderer=None,
        rng=np.random.default_rng(99),
        mode=mode,
        lowres_prob=0.0,
    )
    assert res is not None
    out, meta = res
    assert out.ndim == 3 and out.shape[2] == 3 and out.dtype == np.uint8
    assert meta["n_lines"] == 3
    assert meta["transcription"] == "草木性譜地目録近江国"
    assert meta["vertical"] is True
    assert meta["source_kind"] == "mixed"


def test_run_historical_pipeline_stacks_lines_and_records_sources(tmp_path: Path):
    pq_path = tmp_path / "train-00000.parquet"
    img_v = _make_synthetic_vertical_scan(width=80, height=420)
    png_ccw = _encode_png(cv2.rotate(img_v, cv2.ROTATE_90_COUNTERCLOCKWISE))
    table = pa.table(
        {
            "line_id": [f"k{i}" for i in range(12)],
            "page_id": ["p1"] * 6 + ["p2"] * 6,
            "image": [{"bytes": png_ccw, "path": f"{i}.png"} for i in range(12)],
            "text": [f"行{i}" for i in range(12)],
            "license": ["PDM-1.0"] * 12,
            "bbox_in_page_width": pa.array([80] * 12, type=pa.int32()),
            "bbox_in_page_height": pa.array([420] * 12, type=pa.int32()),
            "title": ["TestBook"] * 12,
        }
    )
    pq.write_table(table, pq_path)

    out_dir = tmp_path / "out_stack"
    res = run_historical_pipeline(
        cache_dir=tmp_path / "cache",
        out_path=out_dir,
        hf_dataset="dummy/repo",
        hf_token=None,
        run_id="stackrun",
        n_images=4,
        rows_per_shard=4,
        seed=7,
        ybeach_ratio=0.0,
        stack_prob=1.0,
        max_stack_lines=3,
        local_kotomiya_parquets=[pq_path],
        push_to_hub=False,
        update_card=False,
        skip_preview=True,
    )
    assert res["total_rows"] == 4
    tbl = pq.read_table(next((out_dir / "data").glob("japanese_historical-append-stackrun-*.parquet")))
    assert all("_stack" in s for s in tbl["source"].to_pylist())
    attr_rows = [json.loads(ln) for ln in Path(res["attribution_manifest"]).read_text(encoding="utf-8").splitlines()]
    assert len(attr_rows) == 4
    assert all(len(r.get("sources", [])) >= 2 for r in attr_rows)
