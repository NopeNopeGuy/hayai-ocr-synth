"""Tests for Japanese furigana annotation, ruby layout geometry, and HF split pipeline."""

from __future__ import annotations

import os
import re

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from manga_ocr_dev.synthetic_data_generator.furigana import (
    FURIGANA_MODES,
    annotate_furigana,
    build_furigana_sample,
    has_ruby_tags,
    parse_aozora_ruby,
    run_furigana_pipeline,
    strip_ruby_tags,
)
from manga_ocr_dev.synthetic_data_generator.renderer import Renderer, _get_font, _parse_line
from manga_ocr_dev.synthetic_data_generator.utils import is_drawable

FONT = "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"
HAS_FONT = os.path.exists(FONT)
RUBY_RE = re.compile(r"<ruby>(.*?)<rt>(.*?)</rt></ruby>")

SAMPLE_BLOCKS = [
    [
        "私は昨日、東京の図書館で古い本を読みました。",
        "お前との婚約は破棄する！",
        "炎の中で光り輝く剣を握りしめた。",
    ],
    [
        "今すぐここへ来い！遅れるなよ。",
        "大丈夫、絶対に助けてあげるから。",
        "彼女は静かに目を閉じた。",
    ],
    [
        "今日から俺たちは仲間だ。",
        "一瞬だけ時間が止まったように感じた。",
        "人々の声が遠くから響いていた。",
    ],
]


def _make_bg_renderer(tmp_path):
    bg = np.full((240, 240, 3), 235, dtype=np.uint8)
    bg_path = str(tmp_path / "bg_0_0_240_240.jpg")
    cv2.imwrite(bg_path, bg)
    df = pd.DataFrame([{"path": bg_path, "h": 240, "w": 240, "ratio": 1.0}])
    return Renderer(background_df=df)


def _ruby_groups(ops):
    groups: dict[tuple[int, int], tuple[list[dict], list[dict]]] = {}
    for op in ops:
        rg = op.get("_ruby_group")
        if rg is None:
            continue
        key = (int(op.get("line", 0)), int(rg))
        base_ops, ruby_ops = groups.setdefault(key, ([], []))
        if op.get("is_ruby"):
            ruby_ops.append(op)
        else:
            base_ops.append(op)
    return groups


# ---------------------------------------------------------------------------
# Annotation tests
# ---------------------------------------------------------------------------


def test_annotate_furigana_real_readings_and_roundtrip():
    sentences = [
        "私は昨日、東京の図書館で古い本を読みました。",
        "お前との婚約は破棄する！",
        "炎の中で光り輝く剣を握りしめた。",
        "今すぐここへ来い！遅れるなよ。",
        "彼女の目は静かに閉じていた。",
        "人々の声が遠くから響いていた。",
    ]
    for s in sentences:
        out = annotate_furigana(s, merge_compounds=True)
        assert has_ruby_tags(out), f"Expected ruby tags in {out!r}"
        assert strip_ruby_tags(out) == s, f"Round-trip mismatch: {out!r} vs {s!r}"
        for base, rt in RUBY_RE.findall(out):
            assert base and rt
            assert "<" not in base and "<" not in rt


def test_annotate_furigana_strips_okurigana():
    out = annotate_furigana("古い本を読み、光り輝く。")
    # Okurigana い / み / り / く must stay outside <ruby> tags.
    assert "<ruby>古<rt>ふる</rt></ruby>い" in out
    assert "<ruby>読<rt>よ</rt></ruby>み" in out
    assert "<ruby>光<rt>ひか</rt></ruby>り" in out
    assert "<ruby>輝<rt>かがや</rt></ruby>く" in out


def test_annotate_furigana_merges_compound_nouns():
    out = annotate_furigana("東京の図書館で", merge_compounds=True)
    assert "<ruby>図書館<rt>としょかん</rt></ruby>" in out


def test_annotate_furigana_respects_missing_glyphs():
    def _deny_hira(font_path, ch):
        return ch not in {"か", "ん", "じ"}

    out = annotate_furigana("漢字を書く", font_path=FONT, is_drawable_fn=_deny_hira)
    # 漢字 reading かんじ is blocked by _deny_hira so it stays plain.
    assert "<ruby>漢字<rt>" not in out
    assert strip_ruby_tags(out) == "漢字を書く"


def test_annotate_furigana_skips_literal_angle_brackets():
    s = "テスト<a>漢字</a>"
    assert annotate_furigana(s) == s


def test_parse_aozora_ruby():
    raw = "｜東京《とうきょう》の図書館《としょかん》で読《よ》む。"
    out = parse_aozora_ruby(raw)
    assert out == "<ruby>東京<rt>とうきょう</rt></ruby>の<ruby>図書館<rt>としょかん</rt></ruby>で<ruby>読<rt>よ</rt></ruby>む。"
    assert strip_ruby_tags(out) == "東京の図書館で読む。"


# ---------------------------------------------------------------------------
# Renderer ruby placement geometry tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_FONT, reason="test font not available")
@pytest.mark.parametrize("vertical", [True, False])
@pytest.mark.parametrize(
    "line",
    [
        "<ruby>私<rt>わたくし</rt></ruby>は<ruby>炎<rt>ほのお</rt></ruby>",
        "<ruby>私<rt>わたくし</rt></ruby><ruby>今<rt>いま</rt></ruby><ruby>光<rt>ひかり</rt></ruby><ruby>影<rt>かげ</rt></ruby>",
        "<ruby>今日<rt>きょう</rt></ruby><ruby>一瞬<rt>いっしゅん</rt></ruby><ruby>王様<rt>おうさま</rt></ruby><ruby>紅茶<rt>こうちゃ</rt></ruby>",
    ],
)
def test_uniform_ruby_geometry_no_overlap_no_clip(vertical, line):
    fs = 44
    rs = round(fs * 0.45)
    font = _get_font(FONT, fs)
    rfont = _get_font(FONT, rs)
    width, height, ops = Renderer._layout_uniform(
        [_parse_line(line)],
        vertical=vertical,
        font=font,
        ruby_font=rfont,
        font_size=fs,
        ruby_size=rs,
        line_height=0.22,
        letter_spacing_px=0,
        upright=True,
        margin=20,
        pad=4,
    )

    groups = _ruby_groups(ops)
    assert len(groups) >= 2

    spans = []
    for _key, (b_ops, r_ops) in sorted(groups.items()):
        assert b_ops and r_ops
        if vertical:
            b_cx = np.mean([o["cx"] for o in b_ops])
            r_cx = np.mean([o["cx"] for o in r_ops])
            assert r_cx > b_cx + fs / 2, "vertical ruby must sit strictly right of base"
            b_cy = np.mean([o["cy"] for o in b_ops])
            r_cy = np.mean([o["cy"] for o in r_ops])
            assert abs(r_cy - b_cy) < 1.5, f"vertical ruby not centered on base: {r_cy} vs {b_cy}"
            r_min = min(o["cy"] - rs / 2 for o in r_ops)
            r_max = max(o["cy"] + rs / 2 for o in r_ops)
            assert r_min >= 0 and r_max <= height, "vertical ruby clipped at canvas edge"
            spans.append((r_min, r_max))
        else:
            b_cy = np.mean([o["cy"] for o in b_ops])
            r_cy = np.mean([o["cy"] for o in r_ops])
            assert r_cy < b_cy - fs / 2, "horizontal ruby must sit strictly above base"
            b_cx = np.mean([o["cx"] for o in b_ops])
            r_cx = np.mean([o["cx"] for o in r_ops])
            assert abs(r_cx - b_cx) < 1.5, f"horizontal ruby not centered on base: {r_cx} vs {b_cx}"
            r_min = min(o["cx"] - rfont.getlength(o["ch"]) / 2 for o in r_ops)
            r_max = max(o["cx"] + rfont.getlength(o["ch"]) / 2 for o in r_ops)
            assert r_min >= 0 and r_max <= width, "horizontal ruby clipped at canvas edge"
            spans.append((r_min, r_max))

    spans.sort()
    for (a0, a1), (b0, b1) in zip(spans, spans[1:]):
        assert a1 < b0, f"adjacent ruby spans overlapped: {(a0, a1)} vs {(b0, b1)}"


@pytest.mark.skipif(not HAS_FONT, reason="test font not available")
def test_irregular_ruby_no_overlap_no_clip():
    np.random.seed(3)
    line = "<ruby>私<rt>わたくし</rt></ruby><ruby>今<rt>いま</rt></ruby><ruby>光<rt>ひかり</rt></ruby>"
    for vertical in (True, False):
        width, height, ops = Renderer._layout_irregular(
            [_parse_line(line)],
            vertical=vertical,
            font_path=FONT,
            font_size=44,
            line_height=0.22,
            letter_spacing=None,
            upright=True,
            margin=20,
            pad=4,
            line_scale_min=1.0,
            line_scale_max=1.0,
            line_shift=0.0,
            char_scale_min=1.0,
            char_scale_max=1.0,
            char_jitter_prob=0.0,
            wobble=0.0,
            rotate=0.0,
            small_kana=False,
        )
        groups = _ruby_groups(ops)
        spans = []
        for _key, (b_ops, r_ops) in sorted(groups.items()):
            rs = r_ops[0]["cell"]
            if vertical:
                r_min = min(o["cy"] - rs / 2 for o in r_ops)
                r_max = max(o["cy"] + rs / 2 for o in r_ops)
                assert r_min >= 0 and r_max <= height
            else:
                r_min = min(o["cx"] - o["font"].getlength(o["ch"]) / 2 for o in r_ops)
                r_max = max(o["cx"] + o["font"].getlength(o["ch"]) / 2 for o in r_ops)
                assert r_min >= 0 and r_max <= width
            assert all(o.get("is_ruby") for o in r_ops)
            spans.append((r_min, r_max))
        spans.sort()
        for (_, a1), (b0, _) in zip(spans, spans[1:]):
            assert a1 < b0


@pytest.mark.skipif(not HAS_FONT, reason="test font not available")
def test_dialogue_wave_keeps_ruby_locked_to_base():
    np.random.seed(11)
    line = "<ruby>漢字<rt>かんじ</rt></ruby>の<ruby>波<rt>なみ</rt></ruby>テスト"
    fs = 44
    rs = round(fs * 0.45)
    font = _get_font(FONT, fs)
    rfont = _get_font(FONT, rs)
    _, _, ops_flat = Renderer._layout_uniform(
        [_parse_line(line)], True, font, rfont, fs, rs, 0.25, 0, True, 20, 4, dialogue_wave=0.0
    )
    np.random.seed(11)
    _, _, ops_wave = Renderer._layout_uniform(
        [_parse_line(line)], True, font, rfont, fs, rs, 0.25, 0, True, 20, 4, dialogue_wave=0.14
    )
    flat_g = _ruby_groups(ops_flat)
    wave_g = _ruby_groups(ops_wave)
    for key in flat_g:
        fb_cx = np.mean([o["cx"] for o in flat_g[key][0]])
        fr_cx = np.mean([o["cx"] for o in flat_g[key][1]])
        wb_cx = np.mean([o["cx"] for o in wave_g[key][0]])
        wr_cx = np.mean([o["cx"] for o in wave_g[key][1]])
        # Base-to-ruby horizontal offset stays identical under wave.
        assert abs((wr_cx - wb_cx) - (fr_cx - fb_cx)) < 1e-6


# ---------------------------------------------------------------------------
# Sample builders & pipeline tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_FONT, reason="test font not available")
@pytest.mark.parametrize("mode", FURIGANA_MODES)
def test_all_furigana_modes_render(tmp_path, mode):
    rng = np.random.default_rng(42)
    renderer = _make_bg_renderer(tmp_path)
    lines, params = build_furigana_sample(rng, SAMPLE_BLOCKS, FONT, is_drawable, mode=mode)
    assert any(has_ruby_tags(ln) for ln in lines)
    img, out_params = renderer.render(lines, override_css_params=params)
    assert img.dtype == np.uint8
    assert min(img.shape[:2]) >= 32
    assert out_params["lang"] == "ja"


@pytest.mark.skipif(not HAS_FONT, reason="test font not available")
def test_run_furigana_pipeline_local_shard(tmp_path):
    bg_dir = tmp_path / "bg"
    bg_dir.mkdir()
    bg_img = bg_dir / "bg_0_0_240_240.jpg"
    cv2.imwrite(str(bg_img), np.full((240, 240, 3), 240, dtype=np.uint8))
    pd.DataFrame([{"path": str(bg_img), "h": 240, "w": 240, "ratio": 1.0}]).to_csv(bg_dir / "manifest.csv", index=False)

    fonts_dir = tmp_path / "fonts"
    fonts_dir.mkdir()
    (fonts_dir / "NotoSansCJK-Regular.ttc").symlink_to(FONT)

    lines_file = tmp_path / "ja_lines.txt"
    flat_lines = [ln for blk in SAMPLE_BLOCKS for ln in blk] * 4
    lines_file.write_text("\n".join(flat_lines), encoding="utf-8")

    out_dir = tmp_path / "out"
    result = run_furigana_pipeline(
        edgecase_mode="all",
        repo_dir=tmp_path,
        resolved_fonts_root=fonts_dir,
        resolved_bg_dir=bg_dir,
        cache_lines_dir=tmp_path / "cache",
        out_path=out_dir,
        hf_dataset="local/test",
        hf_token=None,
        split="japanese_furigana",
        run_id="testrun",
        n_images=6,
        rows_per_shard=6,
        workers=1,
        seed=7,
        lines_path=str(lines_file),
        resume=False,
        skip_preview=True,
        push_to_hub=False,
        update_card=False,
    )
    assert result["total_rows"] == 6
    shards = list((out_dir / "data").glob("japanese_furigana-append-testrun-*.parquet"))
    assert len(shards) == 1
    rows = pq.read_table(shards[0]).to_pylist()
    assert len(rows) == 6
    for row in rows:
        assert set(row.keys()) == {"image", "image_id", "transcription", "language", "vertical", "source"}
        assert row["language"] == "ja"
        assert has_ruby_tags(row["transcription"]), f"Missing <ruby> in GT: {row['transcription']!r}"
        assert len(row["image"]["bytes"]) > 100
