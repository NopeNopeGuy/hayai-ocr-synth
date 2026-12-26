#!/usr/bin/env python3
"""Detect which Hugging Face dataset splits need regeneration after a git change.

Maps changed repository paths (and, for ``edgecases.py``, touched function
names when a git diff is available) to affected splits in
``JustANormalTinkerer/hayai-synth-multilingual``.

Usage:
    python tools/detect_affected_splits.py --base <sha> --head <sha>
    python tools/detect_affected_splits.py --files manga_ocr_dev/synthetic_data_generator/edgecases_ko.py
    python tools/detect_affected_splits.py --splits-override korean_edgecases
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path

HF_DATASET = "JustANormalTinkerer/hayai-synth-multilingual"

STANDARD_SPLITS: tuple[str, ...] = ("japanese", "chinese", "korean", "english")
ALL_SPLITS: tuple[str, ...] = (
    "japanese",
    "chinese",
    "korean",
    "english",
    "japanese_edgecases",
    "japanese_dakuten",
    "japanese_furigana",
    "japanese_historical",
    "korean_edgecases",
    "realistic",
)

SPLIT_CONFIGS: dict[str, dict] = {
    "japanese": {
        "split": "japanese",
        "language": "ja",
        "n_images": 500_000,
        "rows_per_shard": 20_000,
        "crop_preset": "mixed",
        "edgecase_mode": "",
        "fonts_fetch_mode": "selected_lang_only",
        "real_kana": "auto",
    },
    "chinese": {
        "split": "chinese",
        "language": "zh",
        "n_images": 350_000,
        "rows_per_shard": 20_000,
        "crop_preset": "mixed",
        "edgecase_mode": "",
        "fonts_fetch_mode": "selected_lang_only",
        "real_kana": "false",
    },
    "korean": {
        "split": "korean",
        "language": "ko",
        "n_images": 350_000,
        "rows_per_shard": 20_000,
        "crop_preset": "mixed",
        "edgecase_mode": "",
        "fonts_fetch_mode": "selected_lang_only",
        "real_kana": "false",
    },
    "english": {
        "split": "english",
        "language": "en",
        "n_images": 350_000,
        "rows_per_shard": 20_000,
        "crop_preset": "mixed",
        "edgecase_mode": "",
        "fonts_fetch_mode": "selected_lang_only",
        "real_kana": "false",
    },
    "japanese_edgecases": {
        "split": "japanese_edgecases",
        "language": "ja",
        "n_images": 100_000,
        "rows_per_shard": 20_000,
        "crop_preset": "mixed",
        "edgecase_mode": "all",
        "fonts_fetch_mode": "selected_lang_only",
        "real_kana": "auto",
    },
    "japanese_dakuten": {
        "split": "japanese_dakuten",
        "language": "ja",
        "n_images": 50_000,
        "rows_per_shard": 20_000,
        "crop_preset": "mixed",
        "edgecase_mode": "dakuten",
        "fonts_fetch_mode": "selected_lang_only",
        "real_kana": "auto",
    },
    "japanese_furigana": {
        "split": "japanese_furigana",
        "language": "ja",
        "n_images": 50_000,
        "rows_per_shard": 20_000,
        "crop_preset": "dialogue",
        "edgecase_mode": "furigana_all",
        "fonts_fetch_mode": "selected_lang_only",
        "real_kana": "false",
    },
    "japanese_historical": {
        "split": "japanese_historical",
        "language": "ja",
        "n_images": 50_000,
        "rows_per_shard": 20_000,
        "crop_preset": "mixed",
        "edgecase_mode": "historical_all",
        "fonts_fetch_mode": "none",
        "real_kana": "false",
    },
    "korean_edgecases": {
        "split": "korean_edgecases",
        "language": "ko",
        "n_images": 50_000,
        "rows_per_shard": 20_000,
        "crop_preset": "mixed",
        "edgecase_mode": "ko_all",
        "fonts_fetch_mode": "selected_lang_only",
        "real_kana": "false",
    },
    "realistic": {
        "split": "realistic",
        "language": "multi",
        "n_images": 100_000,
        "rows_per_shard": 20_000,
        "crop_preset": "mixed",
        "edgecase_mode": "realistic_all",
        "fonts_fetch_mode": "all_languages",
        "real_kana": "auto",
    },
}

# Functions inside edgecases.py that ONLY affect the Japanese edge-case split
# (changes outside these — e.g. warps, bubbles, scan artifacts, shared writers —
# are treated conservatively as affecting all splits).
_JA_ONLY_EDGECASE_FUNCS = frozenset({
    "build_clean_paragraph",
    "build_dakuten_sample",
    "build_dense_block_sample",
    "build_short_utterance_sample",
    "build_whisper_thought_sample",
    "build_shout_burst_sample",
    "build_ruby_dialogue_sample",
    "build_hard_scan_sample",
    "_wrap_block_into_dense_columns",
    "_elongate_ja_line",
    "_inject_random_ruby",
    "load_ja_corpora",
    "categorize_ja_fonts",
    "_generate_one",
    "run_edgecase_pipeline",
})

_NON_AFFECTING_PREFIXES = (
    "docs/",
    "tests/",
    "synth_samples/",
    "kaggle/",
    "previews/",
    "manga-ocr-charspot-small/",
)
_NON_AFFECTING_FILES = frozenset({
    "README.md",
    "AGENTS.md",
    "LICENSE",
    ".gitignore",
    ".gitattributes",
    "pyproject.toml",
    ".github/workflows/main.yml",
    ".github/workflows/ruff.yml",
    ".github/workflows/publish-to-pypi.yml",
    ".github/workflows/regenerate-hf-splits.yml",
    "tools/detect_affected_splits.py",
    "tools/run_ci_split.py",
    "tools/sanity_check_edgecases.py",
    "tools/build_multilingual_notebook.py",
    "tools/recheck_real_kana_jev.py",
})


def _is_ja_only_edgecases_diff(diff_text: str) -> bool:
    """Return True if every changed hunk header in edgecases.py belongs to a JA-only function."""
    hunk_contexts = re.findall(r"^@@ .*? @@(?:\s+def\s+([A-Za-z_][A-Za-z0-9_]*))?", diff_text, flags=re.MULTILINE)
    if not hunk_contexts:
        return False
    return all(ctx in _JA_ONLY_EDGECASE_FUNCS for ctx in hunk_contexts)


def _git_changed_files(base: str, head: str) -> list[str]:
    if not base or set(base) == {"0"}:
        res = subprocess.run(
            ["git", "show", "--pretty=", "--name-only", head],
            capture_output=True,
            text=True,
            check=True,
        )
    else:
        res = subprocess.run(
            ["git", "diff", "--name-only", f"{base}..{head}"],
            capture_output=True,
            text=True,
            check=True,
        )
    return [line.strip() for line in res.stdout.splitlines() if line.strip()]


def _git_file_diff(base: str, head: str, path: str) -> str:
    if not base or set(base) == {"0"}:
        cmd = ["git", "show", "--unified=0", head, "--", path]
    else:
        cmd = ["git", "diff", "--unified=0", f"{base}..{head}", "--", path]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return res.stdout if res.returncode == 0 else ""


def detect_affected_splits(
    changed_files: Sequence[str],
    *,
    edgecases_diff: str = "",
) -> tuple[list[str], dict[str, list[str]]]:
    """Return ``(ordered_splits, reasons_by_split)`` for ``changed_files``."""
    reasons: dict[str, list[str]] = {}

    def _add(splits: Sequence[str], file_path: str) -> None:
        for sp in splits:
            reasons.setdefault(sp, [])
            if file_path not in reasons[sp]:
                reasons[sp].append(file_path)

    for raw in changed_files:
        path = raw.strip().replace("\\", "/")
        if not path or path in _NON_AFFECTING_FILES or path.startswith(_NON_AFFECTING_PREFIXES):
            continue

        if path == "manga_ocr_dev/synthetic_data_generator/edgecases_ko.py":
            _add(("korean_edgecases", "realistic"), path)
        elif path == "manga_ocr_dev/synthetic_data_generator/furigana.py":
            _add(("japanese_furigana", "realistic"), path)
        elif path == "manga_ocr_dev/synthetic_data_generator/historical.py":
            _add(("japanese_historical",), path)
        elif path == "manga_ocr_dev/synthetic_data_generator/realistic.py":
            _add(("realistic",), path)
        elif path == "manga_ocr_dev/synthetic_data_generator/edgecases_extra.py":
            _add(("japanese_edgecases",), path)
        elif path == "manga_ocr_dev/synthetic_data_generator/edgecases.py":
            if edgecases_diff and _is_ja_only_edgecases_diff(edgecases_diff):
                hunk_contexts = re.findall(
                    r"^@@ .*? @@(?:\s+def\s+([A-Za-z_][A-Za-z0-9_]*))?",
                    edgecases_diff,
                    flags=re.MULTILINE,
                )
                if any(ctx in ("build_dakuten_sample", "run_edgecase_pipeline", "_generate_one") for ctx in hunk_contexts):
                    _add(("japanese_edgecases", "japanese_dakuten"), path)
                else:
                    _add(("japanese_edgecases",), path)
            else:
                _add(ALL_SPLITS, path)
        elif path.startswith("manga_ocr_dev/real_kana/"):
            _add(("japanese", "japanese_edgecases", "japanese_dakuten", "realistic"), path)
        elif path in (
            "manga_ocr_dev/synthetic_data_generator/renderer.py",
            "manga_ocr_dev/synthetic_data_generator/utils.py",
            "manga_ocr_dev/env.py",
            "modal/modal_app.py",
            "assets/fonts.csv",
            "assets/font_profiles.json",
            "assets/vocab.csv",
        ):
            _add(ALL_SPLITS, path)
        elif path in (
            "manga_ocr_dev/synthetic_data_generator/lang.py",
            "manga_ocr_dev/synthetic_data_generator/sfx_text.py",
        ):
            _add((*STANDARD_SPLITS, "korean_edgecases", "realistic"), path)
        elif path in (
            "manga_ocr_dev/synthetic_data_generator/generator.py",
            "manga_ocr_dev/synthetic_data_generator/run_generate.py",
            "tools/append_hayai_synth.py",
        ) or path.startswith("manga_ocr_dev/data/"):
            _add(STANDARD_SPLITS, path)
        elif path == "tools/fetch_multilingual_lines.py":
            _add(("chinese", "korean", "english", "korean_edgecases", "realistic"), path)

    ordered = [sp for sp in ALL_SPLITS if sp in reasons]
    return ordered, reasons


def parse_override(spec: str) -> list[str]:
    clean = spec.strip().lower()
    if not clean or clean == "auto":
        return []
    if clean == "all":
        return list(ALL_SPLITS)
    out: list[str] = []
    for part in clean.split(","):
        name = part.strip()
        if not name:
            continue
        if name not in SPLIT_CONFIGS:
            valid = ", ".join(ALL_SPLITS)
            raise ValueError(f"Unknown split {name!r}. Valid splits: {valid}")
        if name not in out:
            out.append(name)
    return out


def build_matrix(
    splits: Sequence[str],
    *,
    n_images_override: int | None = None,
    rows_per_shard_override: int | None = None,
) -> dict:
    include = []
    for sp in splits:
        cfg = dict(SPLIT_CONFIGS[sp])
        if n_images_override and n_images_override > 0:
            cfg["n_images"] = int(n_images_override)
        if rows_per_shard_override and rows_per_shard_override > 0:
            cfg["rows_per_shard"] = int(rows_per_shard_override)
        include.append(cfg)
    return {"include": include}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="", help="base git ref/sha")
    parser.add_argument("--head", default="HEAD", help="head git ref/sha")
    parser.add_argument("--files", nargs="*", default=None, help="explicit changed files (skips git diff)")
    parser.add_argument("--splits-override", default="auto", help="auto | all | comma-separated split names")
    parser.add_argument("--n-images-override", type=int, default=0, help="optional per-split n_images override")
    parser.add_argument("--rows-per-shard-override", type=int, default=0, help="optional rows_per_shard override")
    parser.add_argument("--github-output", default="", help="optional $GITHUB_OUTPUT file path")
    parser.add_argument("--summary-file", default="", help="optional $GITHUB_STEP_SUMMARY markdown file")
    args = parser.parse_args(argv)

    override = parse_override(args.splits_override)
    if override:
        splits = override
        reasons = {sp: ["manual workflow_dispatch override"] for sp in splits}
    else:
        if args.files is not None:
            changed = list(args.files)
            ec_diff = ""
        else:
            changed = _git_changed_files(args.base, args.head)
            ec_diff = (
                _git_file_diff(args.base, args.head, "manga_ocr_dev/synthetic_data_generator/edgecases.py")
                if "manga_ocr_dev/synthetic_data_generator/edgecases.py" in changed
                else ""
            )
        splits, reasons = detect_affected_splits(changed, edgecases_diff=ec_diff)

    n_override = args.n_images_override if args.n_images_override and args.n_images_override > 0 else None
    r_override = (
        args.rows_per_shard_override
        if args.rows_per_shard_override and args.rows_per_shard_override > 0
        else None
    )
    matrix = build_matrix(splits, n_images_override=n_override, rows_per_shard_override=r_override)
    payload = {
        "dataset": HF_DATASET,
        "has_splits": bool(splits),
        "splits": splits,
        "reasons": reasons,
        "matrix": matrix,
    }
    print(json.dumps(payload, indent=2))

    if args.github_output:
        out_path = Path(args.github_output)
        with out_path.open("a", encoding="utf-8") as f:
            f.write(f"has_splits={'true' if splits else 'false'}\n")
            f.write(f"splits={json.dumps(splits)}\n")
            f.write(f"matrix={json.dumps(matrix)}\n")

    if args.summary_file:
        sum_path = Path(args.summary_file)
        lines = [f"### Affected Splits for `{HF_DATASET}`", ""]
        if not splits:
            lines.append("No dataset splits are affected by this change.")
        else:
            lines.append("| Split | Language | Edgecase Mode | `n_images` | Trigger |")
            lines.append("| --- | --- | --- | ---: | --- |")
            for item in matrix["include"]:
                sp = item["split"]
                trig = ", ".join(f"`{r}`" for r in reasons.get(sp, []))
                ec = item["edgecase_mode"] or "—"
                lines.append(f"| `{sp}` | `{item['language']}` | `{ec}` | {item['n_images']:,} | {trig} |")
        lines.append("")
        with sum_path.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
