#!/usr/bin/env python3
"""Regenerate a single Hugging Face dataset split directly (no Modal).

Intended for manual GitHub Actions ``workflow_dispatch`` runs of
``.github/workflows/regenerate-hf-splits.yml`` (and local CLI runs).
Downloads language-specific fonts from ``JustANormalTinkerer/manga-ocr-multilingual-fonts``,
streams/reuses AnimeText backgrounds, generates parquet shards, and atomically
replaces the target split in ``JustANormalTinkerer/hayai-synth-multilingual``.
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


def _resolve_fonts(fonts_dataset: str, language: str, dest: Path, hf_token: str | None) -> Path:
    from huggingface_hub import snapshot_download

    dest.mkdir(parents=True, exist_ok=True)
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True)
    parser.add_argument("--language", required=True, choices=("ja", "ko", "zh", "en"))
    parser.add_argument("--hf-dataset", default=DEFAULT_HF_DATASET)
    parser.add_argument("--fonts-dataset", default=DEFAULT_FONTS_DATASET)
    parser.add_argument("--edgecase-mode", default="")
    parser.add_argument("--crop-preset", default="mixed")
    parser.add_argument("--n-images", type=int, required=True)
    parser.add_argument("--rows-per-shard", type=int, default=20_000)
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--stream-bg-images", type=int, default=200)
    parser.add_argument("--cache-dir", default=".ci_synth_cache")
    parser.add_argument("--out-dir", default=".ci_synth_out")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-push", action="store_true")
    args = parser.parse_args(argv)

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

    run_id = args.run_id or f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    cache_root = Path(args.cache_dir).resolve()
    out_path = Path(args.out_dir).resolve() / args.split
    out_path.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or None
    push_to_hub = not args.no_push

    if args.dry_run:
        print(
            f"[dry-run] Would regenerate split={args.split!r} lang={args.language!r} "
            f"edgecase_mode={args.edgecase_mode!r} n_images={args.n_images:,} "
            f"workers={args.workers} -> {args.hf_dataset}"
        )
        return 0

    if push_to_hub and not hf_token:
        raise SystemExit("HF_TOKEN environment variable is required to download fonts and upload shards.")

    fonts_dir = _resolve_fonts(args.fonts_dataset, args.language, cache_root / "fonts" / args.language, hf_token)
    bg_dir = _resolve_backgrounds(cache_root / "animetext_bg", args.stream_bg_images, args.seed, args.workers)
    os.environ["FONTS_ROOT"] = str(fonts_dir)
    os.environ["BACKGROUND_ANIMETEXT_DIR"] = str(bg_dir)

    lines_cache = cache_root / "lines"
    ec_mode = (args.edgecase_mode or "").strip().lower()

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
            override_previous=True,
            override_scope="split",
            skip_preview=True,
            preview_only=False,
            push_to_hub=push_to_hub,
            update_card=True,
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
                override_previous=True,
                override_scope="split",
                skip_preview=True,
                preview_only=False,
                push_to_hub=push_to_hub,
                update_card=True,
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
                lines_path="",
                resume=False,
                override_previous=True,
                override_scope="split",
                preview_n=0,
                skip_preview=True,
                preview_only=False,
                push_to_hub=push_to_hub,
                update_card=True,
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
        "--real-kana", "false",
        "--jpeg-quality", str(args.jpeg_quality),
        "--seed", str(args.seed),
        "--n-images", str(args.n_images),
        "--rows-per-shard", str(args.rows_per_shard),
        "--workers", str(max(1, args.workers)),
        "--start-method", "spawn",
    ]
    _run_subprocess(script, gen_args)
    _run_subprocess(script, ["validate", "--out-dir", str(out_path), "--split", args.split, "--run-id", run_id])

    if push_to_hub:
        _run_subprocess(
            script,
            [
                "upload",
                "--out-dir", str(out_path),
                "--split", args.split,
                "--run-id", run_id,
                "--repo-id", args.hf_dataset,
                "--token", hf_token,
                "--delete-patterns", f"{args.split}-append-*.parquet",
            ],
        )
        _run_subprocess(
            script,
            [
                "update-card",
                "--repo-id", args.hf_dataset,
                "--set", f"{args.split}={args.n_images}",
                "--token", hf_token,
            ],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
