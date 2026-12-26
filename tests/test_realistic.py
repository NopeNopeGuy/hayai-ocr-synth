"""Tests for the realistic multilingual split, soft glow, low-res crops, and CI overrides."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from manga_ocr_dev.synthetic_data_generator.furigana import has_ruby_tags
from manga_ocr_dev.synthetic_data_generator.realistic import (
    DEFAULT_REALISTIC_MIX,
    REALISTIC_MODES,
    _normalize_delete_patterns,
    apply_border_sliver_bgr,
    apply_chroma_fringe_bgr,
    apply_realistic_postprocess_bgr,
    build_en_realistic_sample,
    build_ja_furigana_realistic_sample,
    build_ja_handwritten_tight_sample,
    build_ja_printed_tight_sample,
    build_ja_sfx_realistic_sample,
    build_ja_stylized_title_sample,
    build_ko_realistic_sample,
    build_zh_realistic_sample,
    run_realistic_pipeline,
)
from manga_ocr_dev.synthetic_data_generator.renderer import Renderer
from manga_ocr_dev.synthetic_data_generator.utils import is_drawable
from tools.run_ci_split import _normalize_delete_patterns as ci_norm_dp
from tools.run_ci_split import _resolve_override_settings, _resolve_real_kana_bank

FONT_CJK = "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"
HAS_FONT = os.path.exists(FONT_CJK)

JA_BLOCKS = [
    ["私は昨日、東京の図書館で古い本を読みました。", "大丈夫、絶対に助けてあげるから。"],
    ["えっ、ほんとに！？", "そんなこと言われても困るよ…"],
]
ZH_LINES = ["你今天怎么这么晚才回来？", "没关系，我们一起去吧！", "太厉害了，真的不敢相信。"]
KO_LINES = ["오늘 정말 고마웠어!", "잠깐만, 거기 서봐!", "말도 안 돼, 진짜야?"]
EN_LINES = ["Are you seriously doing this right now?", "Wait up! Don't leave me behind!", "No way... that's impossible."]


def _make_renderer(tmp_path: Path) -> Renderer:
    bg = np.full((240, 240, 3), 232, dtype=np.uint8)
    bg_path = str(tmp_path / "bg_0_0_240_240.jpg")
    cv2.imwrite(bg_path, bg)
    df = pd.DataFrame([{"path": bg_path, "h": 240, "w": 240, "ratio": 1.0}])
    return Renderer(background_df=df)


def test_realistic_mix_covers_all_four_languages_and_furigana():
    keys = {k for k, _ in DEFAULT_REALISTIC_MIX}
    assert set(REALISTIC_MODES) == keys
    assert "ja_furigana" in keys
    assert "zh_realistic" in keys
    assert "ko_realistic" in keys
    assert "en_realistic" in keys
    assert abs(sum(w for _, w in DEFAULT_REALISTIC_MIX) - 1.0) < 1e-6


def test_delete_pattern_normalization_and_override_modes():
    assert _normalize_delete_patterns("data/realistic-append-old-*.parquet, foo-*.parquet") == [
        "realistic-append-old-*.parquet",
        "foo-*.parquet",
    ]
    assert ci_norm_dp(["data/japanese-append-1-*.parquet"]) == ["japanese-append-1-*.parquet"]

    assert _resolve_override_settings("realistic", "r1", "split", []) == (
        True,
        "split",
        ["realistic-append-*.parquet"],
    )
    assert _resolve_override_settings("realistic", "r1", "run", []) == (
        True,
        "run",
        ["realistic-append-r1-*.parquet"],
    )
    assert _resolve_override_settings("realistic", "r1", "append", []) == (False, "split", [])
    assert _resolve_override_settings("realistic", "r1", "append", ["custom-00001.parquet"]) == (
        True,
        "split",
        ["custom-00001.parquet"],
    )


def test_postprocess_lowres_border_and_chroma_fringe():
    rng = np.random.default_rng(7)
    base = np.full((180, 120), 250, dtype=np.uint8)
    cv2.rectangle(base, (30, 30), (90, 150), 20, -1)

    bordered = apply_border_sliver_bgr(base, rng=rng)
    assert bordered.shape == base.shape
    assert not np.array_equal(bordered, base)

    fringed = apply_chroma_fringe_bgr(base, rng=rng)
    assert fringed.ndim == 3 and fringed.shape == (180, 120, 3)

    low = apply_realistic_postprocess_bgr(
        base, rng=np.random.default_rng(11), force_lowres=True, webp_prob=0.5, jpeg_prob=0.5
    )
    assert min(low.shape[:2]) >= 20


@pytest.mark.skipif(not HAS_FONT, reason="NotoSansCJK not installed")
def test_soft_glow_renders_and_stays_out_of_ink_mask(tmp_path: Path):
    renderer = _make_renderer(tmp_path)
    base_params = {
        "font_path": FONT_CJK,
        "font_size": 48,
        "vertical": True,
        "stroke_size": 0,
        "shadow_size": 0,
        "hollow": False,
        "faint": False,
        "distress": False,
        "extrude": False,
        "irregular": False,
        "slant": 0.0,
        "text_color": "black",
        "color_mode": "solid",
    }
    np.random.seed(123)
    img_plain, mask_plain, _ = renderer.render_text(
        ["テスト"], {**base_params, "glow_blur": 0.0}, return_ink_mask=True
    )
    np.random.seed(123)
    img_glow, mask_glow, _ = renderer.render_text(
        ["テスト"],
        {**base_params, "glow_blur": 6.0, "glow_color": "#202020", "glow_alpha": 0.9},
        return_ink_mask=True,
    )
    assert img_glow.shape[0] > img_plain.shape[0]
    assert img_glow.shape[1] > img_plain.shape[1]
    # Ink mask only counts crisp glyph ink, not the outer halo blur pixels.
    assert int((img_glow[:, :, 3] > 5).sum()) > int((mask_glow > 5).sum())
    assert int((mask_glow > 128).sum()) == pytest.approx(int((mask_plain > 128).sum()), rel=0.05)


@pytest.mark.skipif(not HAS_FONT, reason="NotoSansCJK not installed")
def test_dark_narration_box_keeps_clean_white_text(tmp_path: Path):
    renderer = _make_renderer(tmp_path)
    img, _ = renderer.render(
        ["なぜだろう？", "その言葉を聞いたとき"],
        {
            "lang": "ja",
            "font_path": FONT_CJK,
            "font_size": 28,
            "vertical": True,
            "text_color": "white",
            "stroke_size": 0,
            "clean_bg": True,
            "clean_bg_color": (10, 10, 10),
            "clean_margin": (6, 6, 6, 6),
            "draw_bubble": False,
            "hollow": False,
            "faint": False,
            "distress": False,
            "extrude": False,
            "irregular": False,
            "warp_curve": False,
            "perspective": False,
            "no_invert": True,
            "min_effective_font": 10.0,
            "min_output_side": 20,
        },
    )
    assert img is not None and img.shape[0] > 40 and img.shape[1] > 30
    assert float(np.median(img)) < 40.0
    assert int((img > 200).sum()) > 50


@pytest.mark.skipif(not HAS_FONT, reason="NotoSansCJK not installed")
def test_all_realistic_builders_render(tmp_path: Path):
    renderer = _make_renderer(tmp_path)
    rng = np.random.default_rng(42)

    builders = [
        ("ja_printed", lambda: build_ja_printed_tight_sample(rng, JA_BLOCKS, FONT_CJK, is_drawable)),
        ("ja_handwritten", lambda: build_ja_handwritten_tight_sample(rng, JA_BLOCKS, FONT_CJK, is_drawable)),
        ("ja_sfx", lambda: build_ja_sfx_realistic_sample(rng, FONT_CJK, is_drawable)),
        ("ja_stylized", lambda: build_ja_stylized_title_sample(rng, JA_BLOCKS, FONT_CJK, is_drawable)),
        ("ja_furigana", lambda: build_ja_furigana_realistic_sample(rng, JA_BLOCKS, FONT_CJK, is_drawable)),
        ("zh", lambda: build_zh_realistic_sample(rng, ZH_LINES, FONT_CJK, is_drawable)),
        ("ko", lambda: build_ko_realistic_sample(rng, KO_LINES, FONT_CJK, is_drawable)),
        ("en", lambda: build_en_realistic_sample(rng, EN_LINES, FONT_CJK, is_drawable)),
    ]
    for name, fn in builders:
        last_exc = None
        for _ in range(8):
            try:
                lines, params = fn()
                img, _ = renderer.render(lines, override_css_params=params)
                assert img is not None and min(img.shape[:2]) >= 20
                if name == "ja_furigana":
                    assert has_ruby_tags("".join(lines))
                last_exc = None
                break
            except ValueError as exc:
                last_exc = exc
        assert last_exc is None, f"builder {name} failed: {last_exc}"


@pytest.mark.skipif(not HAS_FONT, reason="NotoSansCJK not installed")
def test_run_realistic_pipeline_writes_multilingual_parquet(tmp_path: Path, monkeypatch):
    # Prepare fake font root, background, and cached corpora for offline execution.
    fonts_dir = tmp_path / "fonts"
    fonts_dir.mkdir()
    os.symlink(FONT_CJK, fonts_dir / "NotoSansCJK-Regular.ttc")

    bg_dir = tmp_path / "bg"
    bg_dir.mkdir()
    bg_path = bg_dir / "bg_0_0_240_240.jpg"
    cv2.imwrite(str(bg_path), np.full((240, 240, 3), 235, dtype=np.uint8))
    pd.DataFrame([{"path": str(bg_path), "h": 240, "w": 240, "ratio": 1.0}]).to_csv(bg_dir / "manifest.csv", index=False)

    cache_lines = tmp_path / "lines"
    cache_lines.mkdir()
    monkeypatch.setattr(
        "manga_ocr_dev.synthetic_data_generator.realistic.load_ja_corpora",
        lambda *a, **k: (JA_BLOCKS, [], [], []),
    )
    monkeypatch.setattr(
        "manga_ocr_dev.synthetic_data_generator.realistic._load_simple_lang_corpus",
        lambda _c, lang, **k: {"zh": ZH_LINES, "ko": KO_LINES, "en": EN_LINES}[lang],
    )

    out_dir = tmp_path / "out"
    res = run_realistic_pipeline(
        edgecase_mode="realistic_all",
        repo_dir=Path(__file__).resolve().parents[1],
        resolved_fonts_root=fonts_dir,
        resolved_bg_dir=bg_dir,
        cache_lines_dir=cache_lines,
        out_path=out_dir,
        hf_dataset="local/test",
        hf_token=None,
        split="realistic",
        run_id="testrun",
        n_images=32,
        rows_per_shard=32,
        workers=1,
        seed=123,
        lowres_prob=0.50,
        skip_preview=True,
        push_to_hub=False,
        update_card=False,
    )
    assert res["total_rows"] == 32
    shard = out_dir / "data" / "realistic-append-testrun-00000.parquet"
    assert shard.is_file()
    rows = pq.read_table(shard).to_pylist()
    langs = {r["language"] for r in rows}
    assert langs == {"ja", "zh", "ko", "en"}
    assert any(has_ruby_tags(r["transcription"]) for r in rows if r["language"] == "ja")


def test_resolve_real_kana_bank_respects_mode_and_override(tmp_path: Path):
    assert (
        _resolve_real_kana_bank(
            language="ko",
            real_kana_mode="auto",
            cache_root=tmp_path,
            kana_bank_override="",
            kuzushiji_per_label=10,
            fetch_kuzushiji_kanji=False,
            fetch_charshape=False,
            etl9g_zip_url="",
        )
        is None
    )
    assert (
        _resolve_real_kana_bank(
            language="multi",
            real_kana_mode="false",
            cache_root=tmp_path,
            kana_bank_override="",
            kuzushiji_per_label=10,
            fetch_kuzushiji_kanji=False,
            fetch_charshape=False,
            etl9g_zip_url="",
        )
        is None
    )
    custom_bank = tmp_path / "my_bank"
    custom_bank.mkdir()
    assert (
        _resolve_real_kana_bank(
            language="multi",
            real_kana_mode="auto",
            cache_root=tmp_path,
            kana_bank_override=str(custom_bank),
            kuzushiji_per_label=10,
            fetch_kuzushiji_kanji=False,
            fetch_charshape=False,
            etl9g_zip_url="",
        )
        == custom_bank.resolve()
    )


@pytest.mark.skipif(not HAS_FONT, reason="NotoSansCJK not installed")
def test_realistic_pipeline_attaches_real_kana_bank(tmp_path: Path, monkeypatch):
    from manga_ocr_dev.real_kana.bank import build_manifest
    from manga_ocr_dev.real_kana.config import KanaConfig, ensure_bank_dirs
    from manga_ocr_dev.real_kana.utils import mask_to_rgba

    # Build a tiny offline test bank covering kana used in JA_BLOCKS.
    bank_dir = tmp_path / "mini_bank"
    paths = ensure_bank_dirs(bank_dir)
    for ch in "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをんっ":
        glyph_dir = paths["glyphs"] / ch
        glyph_dir.mkdir(parents=True, exist_ok=True)
        alpha = np.zeros((40, 40), dtype=np.uint8)
        cv2.circle(alpha, (20, 20), 14, 255, 4)
        rgba = mask_to_rgba(alpha, (0, 0, 0))
        rgba.save(glyph_dir / f"test_{ord(ch):04x}.png")
    build_manifest(bank_dir, KanaConfig())

    fonts_dir = tmp_path / "fonts"
    fonts_dir.mkdir()
    os.symlink(FONT_CJK, fonts_dir / "NotoSansCJK-Regular.ttc")

    bg_dir = tmp_path / "bg"
    bg_dir.mkdir()
    bg_path = bg_dir / "bg_0_0_240_240.jpg"
    cv2.imwrite(str(bg_path), np.full((240, 240, 3), 235, dtype=np.uint8))
    pd.DataFrame([{"path": str(bg_path), "h": 240, "w": 240, "ratio": 1.0}]).to_csv(bg_dir / "manifest.csv", index=False)

    monkeypatch.setattr(
        "manga_ocr_dev.synthetic_data_generator.realistic.load_ja_corpora",
        lambda *a, **k: (JA_BLOCKS, [], [], []),
    )
    monkeypatch.setattr(
        "manga_ocr_dev.synthetic_data_generator.realistic._load_simple_lang_corpus",
        lambda _c, lang, **k: {"zh": ZH_LINES, "ko": KO_LINES, "en": EN_LINES}[lang],
    )
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = tmp_path / "out_rk"
    res = run_realistic_pipeline(
        edgecase_mode="ja_handwritten_tight",
        repo_dir=repo_root,
        resolved_fonts_root=fonts_dir,
        resolved_bg_dir=bg_dir,
        cache_lines_dir=tmp_path / "lines",
        out_path=out_dir,
        hf_dataset="local/test",
        hf_token=None,
        split="realistic",
        run_id="rktest",
        n_images=12,
        rows_per_shard=12,
        workers=1,
        seed=5,
        lowres_prob=0.25,
        kana_bank=bank_dir,
        real_kana=True,
        real_kana_prob=1.0,
        skip_preview=True,
        push_to_hub=False,
        update_card=False,
    )
    assert res["total_rows"] == 12
    rows = pq.read_table(out_dir / "data" / "realistic-append-rktest-00000.parquet").to_pylist()
    assert any("_realkana" in r["source"] for r in rows)


@pytest.mark.skipif(not HAS_FONT, reason="NotoSansCJK not installed")
def test_realistic_ja_builders_emit_nonstd_dakuten_and_placement():
    from manga_ocr_dev.synthetic_data_generator.edgecases import VOICING_MARKS

    rng = np.random.default_rng(321)
    seen_dakuten = {"printed": False, "hand": False, "sfx": False}
    seen_placements: set[str] = set()
    for _ in range(40):
        lines_p, params_p = build_ja_printed_tight_sample(rng, JA_BLOCKS, FONT_CJK, is_drawable)
        seen_dakuten["printed"] |= any(ch in VOICING_MARKS for ch in "".join(lines_p))
        seen_placements.add(params_p.get("dakuten_placement"))

        lines_h, params_h = build_ja_handwritten_tight_sample(rng, JA_BLOCKS, FONT_CJK, is_drawable)
        seen_dakuten["hand"] |= any(ch in VOICING_MARKS for ch in "".join(lines_h))
        seen_placements.add(params_h.get("dakuten_placement"))

        lines_s, params_s = build_ja_sfx_realistic_sample(rng, FONT_CJK, is_drawable)
        seen_dakuten["sfx"] |= any(ch in VOICING_MARKS for ch in "".join(lines_s))
        seen_placements.add(params_s.get("dakuten_placement"))

    assert all(seen_dakuten.values()), seen_dakuten
    assert {"tight", "auto", "loose"}.issubset(seen_placements), seen_placements

