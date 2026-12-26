#!/usr/bin/env python3
"""Regenerate a single Hugging Face dataset split directly (no Modal).

Intended for manual GitHub Actions ``workflow_dispatch`` runs of
``.github/workflows/regenerate-hf-splits.yml`` (and local CLI runs).
Downloads language-specific fonts from ``JustANormalTinkerer/manga-ocr-multilingual-fonts``,
streams/reuses AnimeText backgrounds, generates parquet shards, and uploads or
overrides target parquet files/runs in ``JustANormalTinkerer/hayai-synth-multilingual``.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_HF_DATASET = "JustANormalTinkerer/hayai-synth-multilingual"
DEFAULT_FONTS_DATASET = "JustANormalTinkerer/manga-ocr-multilingual-fonts"

LANG_FONT_FOLDERS = {
    "zh": ["Chinese_Additions", "精简包/简体", "精简包/繁体", "精简包/简繁"],
    "ko": ["Korean"],
    "en": ["Latin_Comic"],
    "ja": ["More_JP", "精简包/日文", "Chinese_Additions"],
}


def _normalize_delete_patterns(raw_items: list[str] | None) -> list[str]:
    if not raw_items:
        return []
    out: list[str] = []
    for entry in raw_items:
        for part in str(entry).split(","):
            clean = part.strip().replace("\\", "/").lstrip("/").removeprefix("data/")
            if clean and clean not in out:
                out.append(clean)
    return out


def _resolve_fonts(fonts_dataset: str, language: str, dest: Path, hf_token: str | None) -> Path:
    from huggingface_hub import snapshot_download

    dest.mkdir(parents=True, exist_ok=True)
    if language == "multi":
        folders: list[str] = []
        for lg_folders in LANG_FONT_FOLDERS.values():
            for fld in lg_folders:
                if fld not in folders:
                    folders.append(fld)
        patterns = [f"{folder}/**" for folder in folders]
    else:
        patterns = [f"{folder}/**" for folder in LANG_FONT_FOLDERS.get(language, [])] or None
    print(f"Downloading fonts for lang={language!r} from {fonts_dataset} -> {dest} (patterns={patterns})...")
    snapshot_download(
        repo_id=fonts_dataset,
        repo_type="dataset",
        token=hf_token,
        local_dir=str(dest),
        allow_patterns=patterns,
        max_workers=8,
    )
    return dest.resolve()


def _resolve_backgrounds(dest: Path, stream_bg_images: int, seed: int, workers: int) -> Path:
    import pandas as pd

    dest.mkdir(parents=True, exist_ok=True)
    manifest = dest / "manifest.csv"
    if manifest.is_file():
        df = pd.read_csv(manifest)
        if len(df) >= 200:
            print(f"Reusing cached backgrounds at {dest} ({len(df)} crops).")
            return dest.resolve()

    print(f"Streaming {stream_bg_images} images from deepghs/AnimeText -> {dest}...")
    from manga_ocr_dev.data.generate_backgrounds_animetext import generate_backgrounds_animetext

    generate_backgrounds_animetext(
        n_images=stream_bg_images,
        crops_per_image=35,
        min_size=40,
        out_dir=str(dest),
        split="train",
        seed=seed,
        num_workers=max(1, workers),
    )
    return dest.resolve()


def _stage_lines(language: str, n_images: int, cache_dir: Path, seed: int) -> str:
    import pyarrow as pa
    import pyarrow.parquet as pq

    cache_dir.mkdir(parents=True, exist_ok=True)
    if language == "ja":
        return "hf:dialogue"

    from tools.fetch_multilingual_lines import (
        stream_chinese_lines,
        stream_english_lines,
        stream_korean_lines,
    )

    streamers = {
        "ko": ("ko_opensub_wiki_v2", "ko_opensubtitles_wiki", stream_korean_lines),
        "zh": ("zh_opensub_wiki_v3", "zh_opensubtitles_wiki", stream_chinese_lines),
        "en": ("en_opensub_wiki_v2", "en_opensubtitles_wiki", stream_english_lines),
    }
    cache_name, source_name, stream_fn = streamers[language]
    out_file = cache_dir / f"{cache_name}.parquet"
    target_rows = min(1_000_000, max(int(n_images * 1.5), 10_000))
    if out_file.is_file():
        existing = pq.ParquetFile(out_file).metadata.num_rows
        if existing >= min(target_rows, max(n_images, 1)):
            print(f"Reusing cached lines {out_file} ({existing:,} rows)")
            return str(out_file)

    print(f"Streaming up to {target_rows:,} lines for {language} -> {out_file}...")
    lines, sources, ids = [], [], []
    for idx, line in enumerate(stream_fn(limit=target_rows, seed=seed)):
        lines.append(line)
        sources.append(source_name)
        ids.append(f"{cache_name}_{idx}")
    tmp = out_file.with_suffix(".parquet.tmp")
    pq.write_table(pa.table({"line": lines, "source": sources, "id": ids}), tmp)
    os.replace(tmp, out_file)
    return str(out_file)


def _run_subprocess(script_path: Path, args: list[str]) -> None:
    cmd = [sys.executable, str(script_path), *args]
    print("Running:", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {res.returncode}: {cmd}")


def _resolve_real_kana_bank(
    *,
    language: str,
    real_kana_mode: str,
    cache_root: Path,
    kana_bank_override: str,
    kuzushiji_per_label: int,
    fetch_kuzushiji_kanji: bool,
    fetch_charshape: bool,
    etl9g_zip_url: str,
) -> Path | None:
    """Resolve or build the Kuzushiji / char-shape / ETL9G real-kana bank for CI runs."""
    mode = (real_kana_mode or "auto").strip().lower()
    if mode == "false":
        return None
    if language not in ("ja", "multi"):
        return None

    if kana_bank_override:
        cand = Path(kana_bank_override).expanduser().resolve()
        if cand.is_dir():
            print(f"Using explicit real-kana bank override: {cand}")
            return cand
        print(f"WARNING: --kana-bank={cand} does not exist; falling back to Kuzushiji cache.")

    import shutil

    from manga_ocr_dev.real_kana.kuzushiji import (
        bank_is_current,
        build_kuzushiji_bank,
        ensure_charshape,
        ensure_etl9g_dir,
        ensure_kuzushiji_datasets,
    )

    kuzu_cache = cache_root / "kuzushiji"
    bank_dest = cache_root / "real_kana_kuzushiji"
    kuzu_cache.mkdir(parents=True, exist_ok=True)

    try:
        print(f"Fetching/verifying Kuzushiji-49 (+ kanji={fetch_kuzushiji_kanji}) in {kuzu_cache}...", flush=True)
        ensure_kuzushiji_datasets(kuzu_cache, include_test=True, include_kanji=fetch_kuzushiji_kanji)
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: Kuzushiji dataset fetch failed ({exc}); continuing with fonts only.", flush=True)
        return None

    use_charshape = bool(fetch_charshape)
    if use_charshape:
        cs_zip = kuzu_cache / "charshape-full.zip"
        if not cs_zip.is_file():
            try:
                free_gb = shutil.disk_usage(kuzu_cache).free / (1024**3)
                if free_gb < 9.0:
                    print(
                        f"WARNING: Only {free_gb:.1f} GiB free on {kuzu_cache}; skipping ~7.3 GB char-shape zip "
                        "(katakana source)."
                    )
                    use_charshape = False
            except OSError:
                pass
    if use_charshape:
        try:
            print("Fetching/verifying CODH char-shape full dataset (katakana + hentaigana)...", flush=True)
            ensure_charshape(kuzu_cache)
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING: char-shape download failed ({exc}); building bank without char-shape.", flush=True)
            use_charshape = False

    etl_url = etl9g_zip_url.strip() or os.environ.get("ETL9G_ZIP_URL", "").strip()
    etl9g_dir = None
    try:
        etl9g_dir = ensure_etl9g_dir(kuzu_cache, zip_url=etl_url)
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: ETL9G setup failed ({exc}); continuing without ETL9G.")
    use_etl9g = etl9g_dir is not None
    if use_etl9g:
        print(f"Including ETL9G glyphs from {etl9g_dir}")

    if bank_is_current(
        bank_dest,
        per_label=kuzushiji_per_label,
        include_test=True,
        include_kanji=fetch_kuzushiji_kanji,
        kanji_per_label=0,
        include_charshape=use_charshape,
        include_etl9g=use_etl9g,
        cache_dir=kuzu_cache,
    ):
        print(f"Reusing cached Kuzushiji/ETL9G/char-shape bank at {bank_dest}")
        return bank_dest.resolve()

    print(
        f"Building real-kana bank at {bank_dest} "
        f"(per_label={kuzushiji_per_label}, kanji={fetch_kuzushiji_kanji}, "
        f"charshape={use_charshape}, etl9g={use_etl9g})...",
        flush=True,
    )
    marker = build_kuzushiji_bank(
        kuzu_cache,
        bank_dest,
        per_label=kuzushiji_per_label,
        include_test=True,
        include_kanji=fetch_kuzushiji_kanji,
        kanji_per_label=0,
        include_charshape=use_charshape,
        include_etl9g=use_etl9g,
        etl9g_dir=etl9g_dir,
    )
    print(f"Built real-kana bank: {marker.get('manifest_rows', 0):,} glyphs across {marker.get('labels', 0)} labels.")
    return bank_dest.resolve()


def _resolve_override_settings(
    split: str,
    run_id: str,
    override_mode: str,
    explicit_delete_patterns: list[str],
) -> tuple[bool, str, list[str]]:
    """Return ``(override_previous, override_scope, effective_delete_patterns)``."""
    mode = (override_mode or "split").strip().lower()
    if mode not in ("split", "run", "append"):
        raise ValueError(f"Invalid --override-mode={override_mode!r}; expected split | run | append")
    if explicit_delete_patterns:
        return True, ("run" if mode == "run" else "split"), explicit_delete_patterns
    if mode == "append":
        return False, "split", []
    if mode == "run":
        return True, "run", [f"{split}-append-{run_id}-*.parquet"]
    return True, "split", [f"{split}-append-*.parquet"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True)
    parser.add_argument("--language", required=True, choices=("ja", "ko", "zh", "en", "multi"))
    parser.add_argument("--hf-dataset", default=DEFAULT_HF_DATASET)
    parser.add_argument("--fonts-dataset", default=DEFAULT_FONTS_DATASET)
    parser.add_argument("--edgecase-mode", default="")
    parser.add_argument("--crop-preset", default="mixed")
    parser.add_argument("--n-images", type=int, required=True)
    parser.add_argument("--rows-per-shard", type=int, default=20_000)
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--lowres-prob", type=float, default=0.38)
    parser.add_argument("--real-kana", default="auto", choices=("auto", "true", "false"))
    parser.add_argument("--real-kana-prob", type=float, default=0.45)
    parser.add_argument("--kana-bank", default="", help="Optional existing real-kana bank dir")
    parser.add_argument("--kuzushiji-per-label", type=int, default=200)
    parser.add_argument(
        "--fetch-kuzushiji-kanji",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--fetch-charshape",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--etl9g-zip-url", default="", help="Optional ETL9G archive URL (or ETL9G_ZIP_URL env)")
    parser.add_argument("--stream-bg-images", type=int, default=200)
    parser.add_argument("--kotomiya-dataset", default="Kotomiya07/premodern-japanese-books-line-ocr")
    parser.add_argument("--kotomiya-split", default="train")
    parser.add_argument(
        "--kotomiya-licenses",
        default="PDM-1.0,CC-BY-4.0",
        help="Comma-separated allowed Kotomiya07 image licenses (empty allows all)",
    )
    parser.add_argument("--max-kotomiya-shards", type=int, default=0)
    parser.add_argument(
        "--delete-kotomiya-shards",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Delete each Kotomiya07 parquet shard after reading to keep disk usage low",
    )
    parser.add_argument(
        "--use-text-tagged",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use Kotomiya07 text_tagged column with strict ruby-only filtering",
    )
    parser.add_argument(
        "--require-ruby",
        action="store_true",
        help="Keep only Kotomiya07 lines that contain valid <ruby> furigana",
    )
    parser.add_argument("--stack-prob", type=float, default=0.42)
    parser.add_argument("--max-stack-lines", type=int, default=4)
    parser.add_argument("--cache-dir", default=".ci_synth_cache")
    parser.add_argument("--out-dir", default=".ci_synth_out")
    parser.add_argument("--run-id", default="")
    parser.add_argument(
        "--override-mode",
        default="split",
        choices=("split", "run", "append"),
        help="split: replace all split shards; run: replace only shards matching --run-id; append: keep existing shards",
    )
    parser.add_argument(
        "--delete-patterns",
        action="append",
        default=None,
        help="Explicit glob(s) under data/ to delete atomically on upload (repeatable or comma-separated)",
    )
    parser.add_argument("--skip-card-update", action="store_true", help="Do not modify dataset README.md counts")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-push", action="store_true")
    args = parser.parse_args(argv)

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

    run_id = args.run_id.strip() or f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    explicit_deletes = _normalize_delete_patterns(args.delete_patterns)
    override_previous, override_scope, effective_deletes = _resolve_override_settings(
        args.split, run_id, args.override_mode, explicit_deletes
    )
    update_card = not args.skip_card_update

    cache_root = Path(args.cache_dir).resolve()
    out_path = Path(args.out_dir).resolve() / args.split
    out_path.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or None
    push_to_hub = not args.no_push

    if args.dry_run:
        print(
            f"[dry-run] Would regenerate split={args.split!r} lang={args.language!r} "
            f"edgecase_mode={args.edgecase_mode!r} n_images={args.n_images:,} "
            f"rows_per_shard={args.rows_per_shard:,} run_id={run_id!r} "
            f"override_mode={args.override_mode!r} delete_patterns={effective_deletes} "
            f"real_kana={args.real_kana!r} kuzushiji_per_label={args.kuzushiji_per_label} "
            f"fetch_kuzushiji_kanji={args.fetch_kuzushiji_kanji} fetch_charshape={args.fetch_charshape} "
            f"update_card={update_card} workers={args.workers} -> {args.hf_dataset}"
        )
        return 0

    if push_to_hub and not hf_token:
        raise SystemExit("HF_TOKEN environment variable is required to download fonts and upload shards.")

    ec_mode = (args.edgecase_mode or "").strip().lower()
    is_historical = args.split == "japanese_historical" or ec_mode.startswith(("historical", "hist_"))
    bg_dir = _resolve_backgrounds(cache_root / "animetext_bg", args.stream_bg_images, args.seed, args.workers)
    os.environ["BACKGROUND_ANIMETEXT_DIR"] = str(bg_dir)

    if is_historical:
        from manga_ocr_dev.synthetic_data_generator.historical import run_historical_pipeline

        raw_lics = (args.kotomiya_licenses or "").strip()
        allowed_lics = [x.strip() for x in raw_lics.split(",") if x.strip()] if raw_lics else None
        run_historical_pipeline(
            edgecase_mode=ec_mode or "historical_all",
            repo_dir=REPO_ROOT,
            resolved_bg_dir=bg_dir,
            cache_dir=cache_root / "historical",
            out_path=out_path,
            hf_dataset=args.hf_dataset,
            hf_token=hf_token,
            split=args.split,
            run_id=run_id,
            n_images=args.n_images,
            rows_per_shard=args.rows_per_shard,
            seed=args.seed,
            jpeg_quality=args.jpeg_quality,
            kotomiya_dataset=args.kotomiya_dataset,
            kotomiya_split=args.kotomiya_split,
            kotomiya_licenses=allowed_lics,
            use_text_tagged=bool(args.use_text_tagged),
            require_ruby=bool(args.require_ruby),
            max_kotomiya_shards=(args.max_kotomiya_shards if args.max_kotomiya_shards > 0 else None),
            delete_kotomiya_shards=bool(args.delete_kotomiya_shards),
            stack_prob=float(args.stack_prob),
            max_stack_lines=int(args.max_stack_lines),
            override_previous=override_previous,
            override_scope=override_scope,
            delete_patterns=explicit_deletes or None,
            skip_preview=True,
            preview_only=False,
            push_to_hub=push_to_hub,
            update_card=update_card,
            run_script_fn=_run_subprocess,
        )
        return 0

    fonts_dir = _resolve_fonts(args.fonts_dataset, args.language, cache_root / "fonts" / args.language, hf_token)
    kana_bank_dir = _resolve_real_kana_bank(
        language=args.language,
        real_kana_mode=args.real_kana,
        cache_root=cache_root,
        kana_bank_override=args.kana_bank,
        kuzushiji_per_label=args.kuzushiji_per_label,
        fetch_kuzushiji_kanji=args.fetch_kuzushiji_kanji,
        fetch_charshape=args.fetch_charshape,
        etl9g_zip_url=args.etl9g_zip_url,
    )
    use_real_kana = kana_bank_dir is not None and args.real_kana != "false"
    os.environ["FONTS_ROOT"] = str(fonts_dir)
    if kana_bank_dir is not None:
        os.environ["REAL_KANA_ROOT"] = str(kana_bank_dir)

    lines_cache = cache_root / "lines"

    if args.split == "realistic" or args.language == "multi" or ec_mode.startswith("realistic"):
        from manga_ocr_dev.synthetic_data_generator.realistic import run_realistic_pipeline

        run_realistic_pipeline(
            edgecase_mode=ec_mode or "realistic_all",
            repo_dir=REPO_ROOT,
            resolved_fonts_root=fonts_dir,
            resolved_bg_dir=bg_dir,
            cache_lines_dir=lines_cache,
            out_path=out_path,
            hf_dataset=args.hf_dataset,
            hf_token=hf_token,
            split=args.split,
            run_id=run_id,
            n_images=args.n_images,
            rows_per_shard=args.rows_per_shard,
            workers=args.workers,
            seed=args.seed,
            jpeg_quality=args.jpeg_quality,
            lowres_prob=args.lowres_prob,
            kana_bank=str(kana_bank_dir) if kana_bank_dir is not None else None,
            real_kana=use_real_kana,
            real_kana_prob=args.real_kana_prob,
            resume=False,
            override_previous=override_previous,
            override_scope=override_scope,
            delete_patterns=explicit_deletes or None,
            skip_preview=True,
            preview_only=False,
            push_to_hub=push_to_hub,
            update_card=update_card,
            run_script_fn=_run_subprocess,
        )
        return 0

    if args.split == "japanese_furigana" or ec_mode in ("furigana_all", "ja_furigana", "japanese_furigana"):
        from manga_ocr_dev.synthetic_data_generator.furigana import run_furigana_pipeline

        run_furigana_pipeline(
            edgecase_mode=ec_mode or "all",
            repo_dir=REPO_ROOT,
            resolved_fonts_root=fonts_dir,
            resolved_bg_dir=bg_dir,
            cache_lines_dir=lines_cache,
            out_path=out_path,
            hf_dataset=args.hf_dataset,
            hf_token=hf_token,
            split=args.split,
            run_id=run_id,
            n_images=args.n_images,
            rows_per_shard=args.rows_per_shard,
            workers=args.workers,
            seed=args.seed,
            jpeg_quality=args.jpeg_quality,
            resume=False,
            override_previous=override_previous,
            override_scope=override_scope,
            delete_patterns=explicit_deletes or None,
            skip_preview=True,
            preview_only=False,
            push_to_hub=push_to_hub,
            update_card=update_card,
            run_script_fn=_run_subprocess,
        )
        return 0

    if ec_mode and ec_mode not in ("off", "none", "false"):
        if args.language == "ko" or ec_mode.startswith("ko_") or args.split == "korean_edgecases":
            from manga_ocr_dev.synthetic_data_generator.edgecases_ko import run_ko_edgecase_pipeline

            run_ko_edgecase_pipeline(
                edgecase_mode=ec_mode,
                repo_dir=REPO_ROOT,
                resolved_fonts_root=fonts_dir,
                resolved_bg_dir=bg_dir,
                cache_lines_dir=lines_cache,
                out_path=out_path,
                hf_dataset=args.hf_dataset,
                hf_token=hf_token,
                split=args.split,
                run_id=run_id,
                n_images=args.n_images,
                rows_per_shard=args.rows_per_shard,
                workers=args.workers,
                seed=args.seed,
                jpeg_quality=args.jpeg_quality,
                resume=False,
                override_previous=override_previous,
                override_scope=override_scope,
                delete_patterns=explicit_deletes or None,
                skip_preview=True,
                preview_only=False,
                push_to_hub=push_to_hub,
                update_card=update_card,
                run_script_fn=_run_subprocess,
            )
        else:
            from manga_ocr_dev.synthetic_data_generator.edgecases import run_edgecase_pipeline

            run_edgecase_pipeline(
                edgecase_mode=ec_mode,
                edgecase_paragraph_ratio=0.50,
                dakuten_char="auto",
                line_join="auto",
                apply_repo_normalize=True,
                repo_dir=REPO_ROOT,
                resolved_fonts_root=fonts_dir,
                resolved_bg_dir=bg_dir,
                cache_lines_dir=lines_cache,
                out_path=out_path,
                hf_dataset=args.hf_dataset,
                hf_token=hf_token,
                split=args.split,
                run_id=run_id,
                n_images=args.n_images,
                rows_per_shard=args.rows_per_shard,
                workers=args.workers,
                seed=args.seed,
                jpeg_quality=args.jpeg_quality,
                kana_bank=str(kana_bank_dir) if kana_bank_dir is not None else None,
                real_kana=use_real_kana,
                real_kana_prob=min(1.0, args.real_kana_prob),
                lines_path="",
                resume=False,
                override_previous=override_previous,
                override_scope=override_scope,
                delete_patterns=explicit_deletes or None,
                preview_n=0,
                skip_preview=True,
                preview_only=False,
                push_to_hub=push_to_hub,
                update_card=update_card,
                dry_run_card=False,
                run_script_fn=_run_subprocess,
            )
        return 0

    script = REPO_ROOT / "tools" / "append_hayai_synth.py"
    lines_spec = _stage_lines(args.language, args.n_images, lines_cache, args.seed)
    min_line_len = {"en": 22, "zh": 6, "ko": 10}.get(args.language, 2)
    vertical = "false" if args.language in ("en", "ko") else "auto"
    preset_mix = (
        "dialogue_bubble=0.58,dialogue_flat=0.14,handwritten=0.13,sfx=0.15"
        if args.language == "ja"
        else "dialogue_bubble=0.65,dialogue_flat=0.15,handwritten=0.12,sfx=0.08"
    )
    gen_args = [
        "generate",
        "--split", args.split,
        "--language", args.language,
        "--preset", args.crop_preset,
        "--preset-mix", preset_mix,
        "--lines", lines_spec,
        "--min-line-len", str(min_line_len),
        "--out-dir", str(out_path),
        "--run-id", run_id,
        "--backgrounds", str(bg_dir),
        "--fonts-root", str(fonts_dir),
        "--vertical", vertical,
        "--bubble-prob", "0.80",
        "--real-kana", ("auto" if use_real_kana else "false"),
        "--jpeg-quality", str(args.jpeg_quality),
        "--seed", str(args.seed),
        "--n-images", str(args.n_images),
        "--rows-per-shard", str(args.rows_per_shard),
        "--workers", str(max(1, args.workers)),
        "--start-method", "spawn",
    ]
    if kana_bank_dir is not None:
        gen_args.extend(["--kana-bank", str(kana_bank_dir)])
    _run_subprocess(script, gen_args)
    _run_subprocess(script, ["validate", "--out-dir", str(out_path), "--split", args.split, "--run-id", run_id])

    if push_to_hub:
        upload_args = [
            "upload",
            "--out-dir", str(out_path),
            "--split", args.split,
            "--run-id", run_id,
            "--repo-id", args.hf_dataset,
            "--token", hf_token,
        ]
        for pat in effective_deletes:
            upload_args.extend(["--delete-patterns", pat])
        _run_subprocess(script, upload_args)

        if update_card:
            is_full_replace = override_previous and override_scope == "split" and not explicit_deletes
            card_flag = "--set" if is_full_replace else "--add"
            _run_subprocess(
                script,
                [
                    "update-card",
                    "--repo-id", args.hf_dataset,
                    card_flag, f"{args.split}={args.n_images}",
                    "--token", hf_token,
                ],
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
