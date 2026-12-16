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
  synthetic_data_generator/   # renderer.py (Pillow), generator.py, run_generate.py,
                              # sfx_text.py, lang.py, utils.py, scan_fonts.py, ...
  data/                       # corpus cleaning/packaging + background crops
  real_kana/                  # optional real handwritten-kana bank pipeline
tests/                        # pytest suite
tools/                        # ad-hoc maintenance scripts (not collected by pytest)
docs/                         # long-form documentation (start at docs/index.md)
modal/, kaggle/               # remote-run app + notebooks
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

- **Ground truth == drawn glyphs.** Capture GT *before* furigana markup is added.
  Only font-rendered glyphs (including `♡♥★` when they are in the string) are labeled;
  decor (speedlines, bursts, shadows, background) never is.
- **Never truncate labels.** Filter samples instead. Raise `MissingGlyphError` rather
  than drawing tofu.
- **Three tofu layers:** `fonts.csv` bitmap (`FontMap`), live `fontTools` cmap, and
  FreeType raster comparison (`find_bad_glyphs` / `is_drawable`). Keep all three consistent.
- **Reproducibility:** batch workers seed `numpy` + `random` from `crc32(id)`; showcase
  layouts are seeded.
- **No hardcoded text** in the renderer or generator - text comes from the corpus or
  the procedural samplers.
- **Pure Pillow rendering.** Do not reintroduce a browser/HTML dependency.
- Images are `uint8` numpy arrays in OpenCV order: **BGR** for `render`, **BGRA** for
  `render_text` / `render_layer`.
- **Language handling** goes through `lang.py` (`ja`, `ko`, `zh`, `en`); keep per-language
  typography in `lang.py` rather than scattering language checks.

## Code style

- `ruff`, line length 120, 4-space indent (`pyproject.toml`).
- Match the surrounding style; the codebase favors small helpers and explicit names.
- Target Python >= 3.9.
- The docs in `docs/*.md` are detailed and line-referenced. When you change a public
  API or a pipeline stage, update the matching doc (`renderer.md`, `generator.md`,
  `pipeline.md`, `api.md`, `testing.md`, ...).

## Git and data hygiene

- Default branch is `master`; CI runs `pytest` and `ruff` on pushes/PRs to it.
- CSVs and `*.bak` files are tracked with **Git LFS** (`.gitattributes`). Do not rewrite
  or renormalize them casually, and do not commit large binaries outside LFS.
- Do not commit generated output (`previews/`, `__pycache__/`, `.pytest_cache/`,
  `.ruff_cache/`, model weights, local datasets).
- `manga-ocr-charspot-small/` is a **separate git repository** (own history and remote).
  If you change it, commit inside it - never from the parent repo.
- `.git/lfs/` holds hundreds of MB of LFS objects. Leave it alone.
- Do not run destructive git operations (`reset --hard`, `clean -fdx`, `gc --prune=now`,
  history rewriting) without explicit user confirmation.
- Commit messages use prefixes like `feat:`, `fix:`, `refactor:`, `docs:`, `chore:`.

## Known environment caveats (as of 2026-12)

On a clean `HEAD` checkout in this environment, five tests in
`tests/test_pil_renderer.py` fail (combining-mark cell width, irregular-layout sampling,
pink color coverage, faint-ink edge detection, faint white hollow on bubble). They fail
identically without any local changes - verify against `HEAD` before blaming your diff
(e.g. `git worktree add /tmp/head-check HEAD`).
