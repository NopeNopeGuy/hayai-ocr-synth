"""Tests for tools/detect_affected_splits.py."""

import pytest

from tools.detect_affected_splits import (
    ALL_SPLITS,
    STANDARD_SPLITS,
    build_matrix,
    detect_affected_splits,
    parse_override,
)


def test_korean_edgecases_only():
    splits, reasons = detect_affected_splits(["manga_ocr_dev/synthetic_data_generator/edgecases_ko.py"])
    assert splits == ["korean_edgecases", "realistic"]
    assert "korean_edgecases" in reasons


def test_japanese_furigana_only():
    splits, reasons = detect_affected_splits(["manga_ocr_dev/synthetic_data_generator/furigana.py"])
    assert splits == ["japanese_furigana", "realistic"]
    assert "japanese_furigana" in reasons


def test_japanese_historical_only():
    splits, reasons = detect_affected_splits(["manga_ocr_dev/synthetic_data_generator/historical.py"])
    assert splits == ["japanese_historical"]
    assert "japanese_historical" in reasons


def test_realistic_only():
    splits, reasons = detect_affected_splits(["manga_ocr_dev/synthetic_data_generator/realistic.py"])
    assert splits == ["realistic"]
    assert "realistic" in reasons


def test_japanese_edgecases_extra_only():
    splits, _ = detect_affected_splits(["manga_ocr_dev/synthetic_data_generator/edgecases_extra.py"])
    assert splits == ["japanese_edgecases"]


def test_edgecases_py_hunk_scoping():
    dak_diff = "@@ -2600,3 +2600,3 @@ def build_dakuten_sample(\n-a\n+b\n"
    splits, _ = detect_affected_splits(["manga_ocr_dev/synthetic_data_generator/edgecases.py"], edgecases_diff=dak_diff)
    assert splits == ["japanese_edgecases", "japanese_dakuten"]

    ja_diff = "@@ -2400,3 +2400,3 @@ def build_shout_burst_sample(\n-a\n+b\n"
    splits, _ = detect_affected_splits(["manga_ocr_dev/synthetic_data_generator/edgecases.py"], edgecases_diff=ja_diff)
    assert splits == ["japanese_edgecases"]

    shared_diff = "@@ -310,3 +310,3 @@ def warp_perspective_bgr(\n-a\n+b\n"
    splits, _ = detect_affected_splits(
        ["manga_ocr_dev/synthetic_data_generator/edgecases.py"], edgecases_diff=shared_diff
    )
    assert tuple(splits) == ALL_SPLITS


def test_renderer_affects_all_splits():
    splits, _ = detect_affected_splits(["manga_ocr_dev/synthetic_data_generator/renderer.py"])
    assert tuple(splits) == ALL_SPLITS


def test_real_kana_affects_japanese_only():
    splits, _ = detect_affected_splits(["manga_ocr_dev/real_kana/bank.py"])
    assert splits == ["japanese", "japanese_edgecases", "japanese_dakuten", "realistic"]


def test_generator_affects_standard_splits():
    splits, _ = detect_affected_splits(["manga_ocr_dev/synthetic_data_generator/generator.py"])
    assert tuple(splits) == STANDARD_SPLITS


def test_fetch_multilingual_lines_affects_non_ja_and_ko_edgecases():
    splits, _ = detect_affected_splits(["tools/fetch_multilingual_lines.py"])
    assert splits == ["chinese", "korean", "english", "korean_edgecases", "realistic"]


def test_non_affecting_files_return_empty():
    splits, _ = detect_affected_splits([
        "docs/edgecases.md",
        "tests/test_edgecases_ko.py",
        "README.md",
        "AGENTS.md",
        ".github/workflows/ruff.yml",
        "tools/detect_affected_splits.py",
    ])
    assert splits == []


def test_parse_override_and_matrix():
    assert parse_override("auto") == []
    assert tuple(parse_override("all")) == ALL_SPLITS
    assert parse_override("korean_edgecases, japanese_furigana, japanese") == [
        "korean_edgecases",
        "japanese_furigana",
        "japanese",
    ]
    with pytest.raises(ValueError, match="Unknown split"):
        parse_override("nonexistent")

    m = build_matrix(["korean_edgecases", "realistic"], n_images_override=1234, rows_per_shard_override=500)
    assert len(m["include"]) == 2
    assert m["include"][0]["split"] == "korean_edgecases"
    assert m["include"][0]["language"] == "ko"
    assert m["include"][0]["edgecase_mode"] == "ko_all"
    assert m["include"][0]["n_images"] == 1234
    assert m["include"][0]["rows_per_shard"] == 500
    assert m["include"][1]["split"] == "realistic"
    assert m["include"][1]["language"] == "multi"
    assert m["include"][1]["edgecase_mode"] == "realistic_all"
    assert m["include"][1]["n_images"] == 1234
    assert m["include"][1]["rows_per_shard"] == 500
