# Testing & linting

Run the suite with `pytest` (`pyproject.toml` sets `testpaths = ["tests", "manga_ocr_dev"]`).

## Test suites

| File | Scope | Notes |
|---|---|---|
| `tests/test_process_text.py` | Corpus cleaning, ASS/Aozora stripping, dedup, CSV export | Local mocks, no network |
| `tests/test_pil_renderer.py` | Core renderer (46 tests): ruby/TCY, vertical-rl/horizontal order, stroke/shadow/hollow, colors, WCAG contrast, irregular/slant/SFX, quality gate, background manifest | Needs `NotoSansCJK-Regular.ttc` |
| `tests/test_hard_edgecases.py` | Warps, bubble shapes, scan artifacts, `rotate_crop_bgr` centering, spiky `ink_box` protection, fast `blend`/`crop_by_alpha`, dense block, short/whisper/shout/ruby/hard_scan builders (34 tests) | Font tests skip if missing |
| `tests/test_edgecases_extra.py` | Bouten exclusion from `ink_mask`, split bubble, ink weight, narration bar, webtoon chroma bleed, steep rotation, mixed-script plain GT, back-page bleed, all 7 hard negatives, all 8 anthology crop types (18 tests) | Font tests skip if missing |
| `tests/test_edgecases_ko.py` | Korean edge-case modes, color washes, vertical SFX aspect scaling, font filtering, local Parquet shard pipeline (14 tests) | Font tests skip if missing |
| `tests/test_detect_affected_splits.py` | File/hunk-to-split mapping and override parsing for `tools/detect_affected_splits.py` (9 tests) | Self-contained |
| `tests/test_multilingual.py` | `lang.py`, per-language SFX composers, text filters, and rendering for `ja`/`ko`/`zh`/`en` | Needs Noto CJK |
| `tests/test_real_kana.py` | Offline real-kana bank pipeline and renderer hook | Self-contained |
| `manga_ocr_dev/synthetic_data_generator/test_generator_accuracy.py` | End-to-end label==pixels & tofu audit | Requires real `fonts.csv`/`vocab.csv`/backgrounds |

## Manual tools (`tools/`, not collected by pytest)

- `tools/sanity_check_edgecases.py` — live HF Hub check for `japanese_edgecases` shards, tokenizer UNK/round-trip on dakuten probes, token length / NaFlex patch / aspect-ratio stats.
- `tools/append_hayai_synth.py` — standalone generator/validator/uploader for HF Parquet shards.
- `tools/recheck_real_kana_jev.py` — re-scores the real-kana bank with MiniCPM-OCR-Jev (see [`real-kana.md`](real-kana.md)).
- `tools/build_multilingual_notebook.py` — generates the Kaggle notebook.
- `tools/fetch_multilingual_lines.py` — fetches/stages multilingual corpus lines.
- `tools/detect_affected_splits.py` — maps changed paths (and `edgecases.py` hunks) to affected HF dataset splits.
- `tools/run_ci_split.py` — downloads fonts/backgrounds, generates a split, validates shards, and updates the HF dataset.

## Lint

`ruff` (`line-length = 120`, `indent-width = 4`, `pyproject.toml`).

```bash
ruff check .
ruff check --fix <path>
```
