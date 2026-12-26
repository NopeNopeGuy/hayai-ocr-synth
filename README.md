# Manga OCR Better Synth

Fast synthetic training-data generator for Japanese and multilingual (`ja`/`ko`/`zh`/`en`) manga and webtoon OCR.

Renders speech bubbles, hand lettering, SFX, dense multi-column edge cases, Korean webtoon edge cases, anthology crops, and hard negatives using **Pillow, OpenCV, and NumPy**.

## Key features

- **Fast CPU rendering:** `~25–30 ms` for typical 3-column bubbles, `~67 ms` for 13-column dense blocks, and `~26 ms` for clean 13-column paragraphs, backed by an LRU glyph-mask cache (`getmask2` + `draw.bitmap`) and OpenCV blending/warping.
- **Rich layouts & typography:**
  - Vertical (`vertical-rl`) and horizontal layouts, `<ruby>` furigana, and `tate-chu-yoko`.
  - Hand-lettered irregular layouts (per-line scale/shift, per-char jitter, wobble, tilt, shrunken small kana, optional trailing kana taper).
  - Whole-block slant/shear and trembling dialogue baselines (`dialogue_wave`).
  - Dedicated SFX composer with 9 curve modes (`straight`, `arc`, `diagonal`, `wave`, `hill`, `bounce`, `steep`, `zigzag`, `circle`), per-glyph perspective, condensed aspect scaling, double outlines, speedlines, and burst balloons.
- **Speech bubbles & visual variety:**
  - `round`, `shout` (starburst), `thought` (scalloped cloud), `whisper` (dashed oval), and `tremble` (double-wavy) bubbles, plus translucent fills (`bubble_alpha`) over manga art.
  - Contrast-checked colors (`solid`, `per_line`, `per_char`), contrasting outlines, and duotone webtoon color washes (`color_tint`).
- **Edge cases, warps, scan artifacts, anthology crops, and hard negatives** ([`docs/edgecases.md`](docs/edgecases.md)):
  - Japanese dense 8–16 column vertical blocks with vowel/exclamation elongation, attached voicing marks, furigana, and hatched spiky corner borders.
  - Japanese furigana split (`japanese_furigana`): real Japanese readings annotated via `fugashi` + `unidic-lite` (or `pykakasi` fallback), collision-free ruby placement in vertical/horizontal bubbles and clean narration, and ground truth wrapped in `<ruby>base<rt>reading</rt></ruby>`.
  - Korean manhwa/webtoon edge cases (`korean_edgecases`): tall condensed vertical Hangul SFX inside spiky bubbles or thick white halos, red/pink/colored duotone washes, tilted floating SFX, and vertical Korean dialogue.
  - Realistic multilingual split (`realistic`): combines `ja` (including `<ruby>` furigana crops), `zh`, `ko`, and `en` with tight asymmetric framing, sparse handwritten asides, soft outer glow halos, hollow/gray-fill+outline lettering, expressive symbols/punctuation, border slivers, subpixel chroma fringing, WebP/JPEG recompression, and authentic low-resolution crops.
  - 4-corner perspective warps (`keystone`, `tilt`, `trapezoid`, `extreme`), curved remaps (`curl_x`, `curl_y`, `barrel`, `pincushion`, `wave`), centered rotation, gutter shadows, and motion blur.
  - Print/scan artifacts: moiré, fold creases, scanner dust/scratches, Bayer dithering, photocopy crush, chromatic aberration, 4:2:0 chroma bleed, wet-ink bleed / thin dropout, abstract back-page bleed-through, non-glyph bouten (`傍点`), split bubbles, and narration rules.
  - Hard negatives (`transcription == ""`): barcodes, QR codes, empty bubbles, screentone/hair, dotted leader grids, panel gutter noise, and blank starbursts.
  - Anthology OCR crops (`cover`, `toc`, `ad`, `chapter_title`, `character_guide`, `afterword`, `colophon`, `preview`).
- **Quality & glyph coverage:**
  - Three glyph-coverage checks (`fonts.csv` `FontMap`, live `fontTools` cmap, and FreeType raster `is_drawable`) ensure unsupported characters raise `MissingGlyphError`.
  - Quality gate rejects blank/invisible ink, low contrast, tiny glyphs, and extreme aspect ratios.
- **Optional real handwritten-kana bank** ([`docs/real-kana.md`](docs/real-kana.md)): substitute eligible kana with cleaned real handwriting (`--real_kana`).

## Installation

```bash
pip install -e ".[dev]"           # package + pytest, ruff
pip install -e ".[furigana]"      # Japanese furigana split (fugashi + unidic-lite)
pip install -e ".[kana,scoring]"  # optional real-kana pipeline
```

Renderer tests use `/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc` (skipped if absent). See [`docs/installation.md`](docs/installation.md).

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

### Dataset split regeneration

Regenerate splits in `JustANormalTinkerer/hayai-synth-multilingual` directly via [`tools/run_ci_split.py`](tools/run_ci_split.py) or by dispatching the **Regenerate HF Dataset Splits** GitHub Actions workflow (requires `HF_TOKEN`):

```bash
python tools/run_ci_split.py --split korean_edgecases --language ko --edgecase-mode ko_all --n-images 50000
python tools/run_ci_split.py --split japanese_edgecases --language ja --edgecase-mode all --n-images 100000
python tools/run_ci_split.py --split japanese_dakuten --language ja --edgecase-mode dakuten --n-images 50000
python tools/run_ci_split.py --split japanese_furigana --language ja --edgecase-mode furigana_all --n-images 50000
python tools/run_ci_split.py --split realistic --language multi --edgecase-mode realistic_all --n-images 100000
```

See [`docs/edgecases.md`](docs/edgecases.md) for all edge-case modes and per-sample parameters.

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

For transparent BGRA layers and ink masks, use `Renderer.render_text(..., return_ink_mask=True)` or `SyntheticDataGenerator.render_layer(...)`.

## Testing & linting

```bash
pytest tests/ -q
ruff check .
```

## Documentation

Start at [`docs/index.md`](docs/index.md). Showcase samples live in `synth_samples/` (`python synth_samples/generate.py`).

## License

Apache License 2.0 — see [LICENSE](LICENSE).
