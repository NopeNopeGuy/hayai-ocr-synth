# Manga OCR Better Synth

Fast synthetic training-data generator for Japanese (and multilingual `ja`/`ko`/`zh`/`en`) manga OCR.

Renders speech bubbles, hand lettering, SFX, dense multi-column edge cases, anthology crops, and hard negatives with **pure Pillow + OpenCV + NumPy** — no browser, no temp files, no subprocesses.

## Key features

- **Fast pure-Pillow/OpenCV renderer** (`~25–30 ms` for typical 3-column bubbles, `~67 ms` for 13-column dense blocks, `~26 ms` for clean 13-column paragraphs on CPU). Includes an LRU glyph-mask cache (`getmask2` + `draw.bitmap`), OpenCV blending/warping, and zero Albumentations overhead.
- **Rich layouts & typography:**
  - Vertical (`vertical-rl`) and horizontal layouts, `<ruby>` furigana, and `tate-chu-yoko`.
  - Hand-lettered irregular layouts (per-line scale/shift, per-char jitter, wobble, tilt, shrunken small kana, optional trailing kana taper).
  - Whole-block slant/shear and trembling dialogue baselines (`dialogue_wave`).
  - Dedicated SFX composer with 9 curve modes (`straight`, `arc`, `diagonal`, `wave`, `hill`, `bounce`, `steep`, `zigzag`, `circle`), per-glyph perspective, double outlines, speedlines, and burst balloons.
- **Speech bubbles & visual variety:**
  - `round`, `shout` (starburst), `thought` (scalloped cloud), `whisper` (dashed oval), and `tremble` (double-wavy) bubbles, plus translucent fills (`bubble_alpha`) over manga art.
  - WCAG-checked colors (`solid`, `per_line`, `per_char`) with automatic contrasting outlines.
- **Hard edge cases, warps, scan artifacts, anthology crops, and hard negatives** ([`docs/edgecases.md`](docs/edgecases.md)):
  - Dense 8–16 column vertical blocks with organic vowel/exclamation elongation and hatched spiky corner borders.
  - 4-corner perspective warps (`keystone`, `tilt`, `trapezoid`, `extreme`), curved remaps (`curl_x`, `curl_y`, `barrel`, `pincushion`, `wave`), unclipped centered rotation, gutter shadows, and motion blur.
  - Print/scan artifacts: moiré, fold creases, scanner dust/scratches, Bayer dithering, photocopy crush, chromatic aberration, 4:2:0 chroma bleed, wet-ink bleed / thin dropout, abstract back-page bleed-through, non-glyph bouten (`傍点`), split bubbles, and narration rules.
  - Hard negatives (`transcription == ""`): barcodes, QR codes, empty bubbles, screentone/hair, dotted leader grids, panel gutter noise, and blank starbursts.
  - Anthology OCR crops (`cover`, `toc`, `ad`, `chapter_title`, `character_guide`, `afterword`, `colophon`, `preview`).
- **Quality & tofu guarantees:**
  - Three tofu defense layers (`fonts.csv` `FontMap`, live `fontTools` cmap, FreeType raster `is_drawable`), raising `MissingGlyphError` instead of drawing tofu.
  - Degenerate-crop quality gate rejects blank/invisible ink, low contrast, tiny glyphs, and extreme slivers.
- **Optional real handwritten-kana bank** ([`docs/real-kana.md`](docs/real-kana.md)): swap eligible kana for cleaned real handwriting (`--real_kana`).

## Installation

```bash
pip install -e ".[dev]"        # package + pytest, ruff
pip install -e ".[kana,scoring]"  # optional real-kana pipeline
```

Renderer tests use `/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc` (skip if absent). See [`docs/installation.md`](docs/installation.md).

## Quick start

```bash
export FONTS_ROOT="/path/to/fonts"
export DATA_SYNTHETIC_ROOT="/path/to/output/synthetic_data"

# 1. Text lines
python -m manga_ocr_dev.data.process_text --num_packages=10 --num_lines_in_each_package=100000
# 2. Backgrounds
python -m manga_ocr_dev.data.generate_backgrounds_animetext --n_images 5000
# 3. Font coverage & profiles
python -m manga_ocr_dev.synthetic_data_generator.scan_fonts
# 4. Generate batches
python -m manga_ocr_dev.synthetic_data_generator.run_generate --package 0 --max_workers 16
python -m manga_ocr_dev.synthetic_data_generator.run_generate --package 0 --split sfx --n_random 50000 --max_workers 16
```

### Edge-case generation on Modal

```bash
modal run modal/modal_app.py --edgecase-mode all --n-images 100000
modal run modal/modal_app.py --edgecase-mode dense_block --n-images 20000
modal run modal/modal_app.py --edgecase-mode hard_negative --n-images 5000
modal run modal/modal_app.py --edgecase-mode anthology --n-images 15000
```

See [`docs/edgecases.md`](docs/edgecases.md) for all modes and per-sample parameters.

## Python API

```python
from manga_ocr_dev.synthetic_data_generator import Renderer

renderer = Renderer()
img, params = renderer.render(
    lines=["やはり俺の青春ラブコメは", "まちがっている。"],
    override_css_params={
        "vertical": True,
        "font_size": 48,
        "bubble_style": "shout",
        "perspective": 0.18,
    },
)
```

For transparent BGRA layers + exact ink masks (no background/degradation), use `Renderer.render_text(..., return_ink_mask=True)` or `SyntheticDataGenerator.render_layer(...)`.

## Testing & linting

```bash
pytest tests/ -q
ruff check .
```

## Documentation

Start at [`docs/index.md`](docs/index.md). Showcase samples live in `synth_samples/` (`python synth_samples/generate.py`).

## License

Apache License 2.0 — see [LICENSE](LICENSE).
