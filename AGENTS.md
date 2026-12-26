# AGENTS.md

Guidance for AI coding agents (and humans) working in this repository.

## What this project is

`manga-ocr-better-synth` (package `manga_ocr_dev`, v0.2.0) is a synthetic data
generator for Japanese and multilingual manga OCR. It renders speech bubbles,
hand lettering and SFX with **pure Pillow** (no browser, no headless Chrome) at
roughly 10-25 ms per image, and ships a corpus/background preprocessing pipeline,
font auditing, and an optional real handwritten-kana bank.

## Repository layout

```
manga_ocr_dev/
  synthetic_data_generator/   # renderer.py (Pillow+OpenCV), edgecases.py, edgecases_extra.py,
                              # edgecases_ko.py, furigana.py, generator.py, run_generate.py,
                              # sfx_text.py, lang.py, utils.py, ...
  data/                       # corpus cleaning/packaging + background crops
  real_kana/                  # optional real handwritten-kana bank pipeline
tests/                        # pytest suite
tools/                        # maintenance & HF split scripts (detect_affected_splits.py,
                              # run_ci_split.py, append_hayai_synth.py, ...; not collected by pytest)
docs/                         # long-form documentation (start at docs/index.md)
.github/workflows/            # regenerate-hf-splits.yml (manual workflow_dispatch only)
modal/, kaggle/               # optional remote-run app + notebooks
synth_samples/                # seeded showcase PNGs + generate.py
assets/                       # fonts.csv, font_profiles.*, vocab.csv, ... (CSVs via Git LFS)
manga-ocr-charspot-small/     # nested model repo, gitignored, SEPARATE git history
previews/                     # generated preview images, gitignored
```

## Setup and commands

```bash
pip install -e ".[dev]"        # dev extras: pytest, ruff
pytest                        # full suite (testpaths = tests/, manga_ocr_dev/)
pytest tests/test_pil_renderer.py -q
ruff check .
ruff check --fix <path>
python -m manga_ocr_dev.synthetic_data_generator.run_generate --help
```

- Generation needs `FONTS_ROOT` and `DATA_SYNTHETIC_ROOT` (see `docs/configuration.md`).
- Renderer tests need `/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc` and skip if it is missing.
- A local `.venv/` may exist but can be empty or stale; verify an interpreter has the
  dependencies before using it.
- The full suite takes several minutes.

## Invariants - do not break these

- **Ground truth == drawn glyphs.** Standard splits capture GT *before* furigana markup is added; the dedicated `japanese_furigana` split preserves `<ruby>base<rt>reading</rt></ruby>` markup matching every rendered furigana annotation.
  Only font-rendered glyphs (including `♡♥★` when they are in the string) are labeled;
  decor (bouten, speedlines, bursts, shadows, spiky borders, gutters, back-page bands)
  never is. Hard negatives emit `""`.
- **Never truncate labels.** Filter samples instead. Raise `MissingGlyphError` rather
  than drawing tofu.
- **Three tofu layers:** `fonts.csv` bitmap (`FontMap`), live `fontTools` cmap, and
  FreeType raster comparison (`find_bad_glyphs` / `is_drawable`). Keep all three consistent.
- **Reproducibility:** batch workers seed `numpy` + `random` from `crc32(id)`; showcase
  layouts are seeded.
- **No hardcoded text** in the renderer or generator - text comes from the corpus or
  the procedural samplers.
- **Pure Pillow + OpenCV rendering.** Do not reintroduce a browser/HTML or Albumentations dependency.
- Images are `uint8` numpy arrays in OpenCV order: **BGR** for `render`, **BGRA** for
  `render_text` / `render_layer`.
- **Language handling** goes through `lang.py` (`ja`, `ko`, `zh`, `en`); keep per-language
  typography in `lang.py` rather than scattering language checks.
- **Multiprocessing safety:** run in-process when `workers <= 1`, and use the `spawn`
  start method when spawning workers alongside OpenCV/PIL/OpenMP to avoid `fork` deadlocks.

## Dataset split regeneration

- The Hugging Face dataset is `JustANormalTinkerer/hayai-synth-multilingual` (splits:
  `japanese`, `chinese`, `korean`, `english`, `japanese_edgecases`, `japanese_dakuten`,
  `japanese_furigana`, `japanese_historical`, `korean_edgecases`, `realistic`).
- `.github/workflows/regenerate-hf-splits.yml` is **manual only** (`workflow_dispatch`,
  no `push` trigger) and runs **directly on GitHub Actions — do not use Modal** for CI
  regeneration. It detects affected splits with `tools/detect_affected_splits.py` and
  regenerates them directly via `tools/run_ci_split.py` using the `HF_TOKEN` secret.
- When adding or modifying a split/edge-case module, update the path mapping in
  `tools/detect_affected_splits.py` and `SPLITS` in `tools/append_hayai_synth.py`.

## Code style

- `ruff`, line length 120, 4-space indent (`pyproject.toml`).
- Match the surrounding style; the codebase favors small helpers and explicit names.
- Target Python >= 3.9.
- When you change a public API or pipeline stage, update `README.md` and the matching
  doc in `docs/*.md` (`renderer.md`, `generator.md`, `pipeline.md`, `api.md`,
  `edgecases.md`, `testing.md`, ...).
- **Keep public docs focused on current behavior.** Do not mention internal decisions,
  historical rationale, or removed approaches in `README.md` or `docs/*.md`.

## Git and data hygiene

- Default branch is `master`. There is no automatic push/PR CI workflow; run `pytest`
  and `ruff check .` locally before committing.
- CSVs and `*.bak` files are tracked with **Git LFS** (`.gitattributes`). Do not rewrite
  or renormalize them casually, and do not commit large binaries outside LFS.
- Do not commit generated output (`previews/`, `__pycache__/`, `.pytest_cache/`,
  `.ruff_cache/`, `.ci_synth_cache/`, `.ci_synth_out/`, model weights, local datasets).
- `manga-ocr-charspot-small/` is a **separate git repository** (own history and remote).
  If you change it, commit inside it - never from the parent repo.
- `.git/lfs/` holds hundreds of MB of LFS objects. Leave it alone.
- Do not run destructive git operations (`reset --hard`, `clean -fdx`, `gc --prune=now`,
  history rewriting) without explicit user confirmation.
- Commit messages use prefixes like `feat:`, `fix:`, `refactor:`, `docs:`, `chore:`.
- **Always commit your changes** once verification passes (unless the user explicitly says not to). Stage only task-related files, keep commits clean and scoped, and do not push to remote unless asked.
