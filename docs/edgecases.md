# Edge cases, warps, hard negatives, and anthology crops

Three modules extend the base renderer with challenging manga and webtoon OCR layouts while keeping ground truth strictly aligned with drawn glyphs:

- `manga_ocr_dev/synthetic_data_generator/edgecases.py` — attached voicing marks, geometric warps, non-round bubbles, print/scan artifacts, targeted Japanese builders, and the sharded HF Parquet runner (`run_edgecase_pipeline`).
- `manga_ocr_dev/synthetic_data_generator/edgecases_extra.py` — bouten emphasis marks, split bubbles, ink-weight stress, narration bars, webtoon pastel + chroma bleed, steep rotation, mixed vertical scripts, back-page bleed-through, hard negatives (`transcription == ""`), and anthology OCR crops.
- `manga_ocr_dev/synthetic_data_generator/edgecases_ko.py` — Korean manhwa/webtoon edge-case split (`korean_edgecases`): vertical condensed brush Hangul SFX (spiky shout bubbles and white halos), monochrome/duotone color-wash tinted panels, irregular shout bursts, steeply tilted SFX, floating handwritten SFX, vertical Korean dialogue, pastel webtoon chroma bleed, and hard scan warps.
- `manga_ocr_dev/synthetic_data_generator/realistic.py` — realistic multilingual split (`realistic`): combines `ja`, `ja` with `<ruby>` furigana, `zh`, `ko`, and `en` in one split with tight detector-style crops, sparse handwritten asides, soft outer glow halos, hollow and gray-fill+outline lettering, expressive punctuation/symbols, border slivers, subpixel chroma fringing, WebP/JPEG recompression, and authentic low-resolution crops.
- `manga_ocr_dev/synthetic_data_generator/historical.py` — historical Japanese manga-styled split (`japanese_historical`): pulls real vertical line images and `text_tagged` transcriptions (preserving clean `<ruby>base<rt>reading</rt></ruby>` furigana and filtering non-ruby tags) from `Kotomiya07/premodern-japanese-books-line-ocr` (rotated 90° CW to upright vertical), flattens aged paper into an anti-aliased BGRA brush-ink layer, and composites single or RTL-stacked lines into speech bubbles, narration boxes, white-haloed floating lettering, dramatic SFX, dark panels, monochrome archival print, and warped/degraded manga crops.

## Running edge-case splits

### Direct runner (`tools/run_ci_split.py`)

```bash
export HF_TOKEN="..."

# Japanese edge cases
python tools/run_ci_split.py --split japanese_edgecases --language ja --edgecase-mode all --n-images 100000

# Japanese non-standard dakuten/handakuten split
python tools/run_ci_split.py --split japanese_dakuten --language ja --edgecase-mode dakuten --n-images 50000

# Korean manhwa/webtoon edge cases
python tools/run_ci_split.py --split korean_edgecases --language ko --edgecase-mode ko_all --n-images 50000

# Japanese furigana (<ruby>base<rt>reading</rt></ruby> labels)
python tools/run_ci_split.py --split japanese_furigana --language ja --edgecase-mode furigana_all --n-images 50000

# Historical Japanese manga-styled split (Kotomiya07 with <ruby> furigana)
python tools/run_ci_split.py --split japanese_historical --language ja --edgecase-mode historical_all --n-images 50000

# Realistic multilingual split (ja, ja furigana, zh, ko, en + low-res crops)
python tools/run_ci_split.py --split realistic --language multi --edgecase-mode realistic_all --n-images 100000

# Override a specific run or delete specific parquet globs atomically
python tools/run_ci_split.py --split realistic --language multi --n-images 20000 \
  --override-mode run --run-id my-run-id \
  --delete-patterns "realistic-append-oldrun-*.parquet"

# Targeted Korean mode
python tools/run_ci_split.py --split korean_edgecases --language ko --edgecase-mode ko_color_wash --n-images 10000
```

### GitHub Actions (`Regenerate HF Dataset Splits`)

Dispatch `.github/workflows/regenerate-hf-splits.yml` from the Actions tab with the `HF_TOKEN` repository secret configured. Inputs:

- `splits` — `auto` (detect from git diff via `tools/detect_affected_splits.py`), `all`, or a comma-separated list (e.g. `realistic,japanese_furigana`).
- `dry_run` — print planned commands without generating or uploading.
- `override_mode` — `split` (replace all shards for the split), `run` (replace shards matching `run_id_override`), or `append` (keep existing shards).
- `run_id_override` — optional explicit run ID (pair with `override_mode=run` to overwrite a specific previous run).
- `delete_patterns_override` — optional comma-separated parquet glob(s) under `data/` to delete atomically on upload.
- `n_images_override` — override per-split image counts (`0` keeps defaults).
- `rows_per_shard_override` — override shard size (`0` keeps defaults).
- `lowres_prob` — probability of low-resolution crops in the `realistic` split (default `0.38`).
- `real_kana` — real handwritten-kana bank mode (`auto`, `true`, `false`; default `auto`). Uses Kuzushiji-49, Kuzushiji-Kanji, CODH char-shape (katakana + hentaigana, skipped automatically if runner disk `< 9 GiB`), and ETL9G when cached or `etl9g_zip_url` / `ETL9G_ZIP_URL` is configured.
- `kuzushiji_per_label` — glyphs per kana label per source when building the bank (default `200`).
- `fetch_kuzushiji_kanji` / `fetch_charshape` — toggles for the Kuzushiji-Kanji tar and char-shape archive.
- `etl9g_zip_url` — optional ETL9G archive URL (falls back to `ETL9G_ZIP_URL` secret/env when empty).
- `seed` — RNG seed for generation.
- `hf_dataset_override` — optional target HF dataset repo override.
- `update_card` — update dataset `README.md` row counts after upload (default `true`).
- `stream_bg_images` — number of AnimeText images to stream when the background cache is cold.
- `base_ref` — git base ref used when `splits` is `auto` (default `HEAD~1`).

## Japanese edge-case modes (`japanese_edgecases`)

| Mode | Aliases | What it generates |
|---|---|---|
| `all` | `both`, `edgecases` | Balanced mix of every mode below (with `edgecase_paragraph_ratio` controlling clean paragraphs) |
| `clean_paragraph` | `paragraph`, `multiline` | 3–9 line clean/narration/dark-page coherent novel & dialogue blocks |
| `dakuten` | `handakuten`, `voicing` | Attached voicing marks (`ん゛`, `あ゛`, `ン゛`, etc.) with unified stroke + fill |
| `dense_block` | `dense`, `long_vertical` | 8–16 tightly packed vertical columns with vowel/exclamation elongation & trailing kana taper |
| `warped` | `hard_warp`, `perspective` | Dense multi-column blocks with perspective/curl/shadow/motion-blur warps |
| `short` | — | 1–3 grapheme slices and repeated punctuation runs (`！？！？`, `……`) |
| `whisper` | `thought` | Dashed `whisper`, cloud `thought`, and `tremble` bubbles (translucent + wavy baseline) |
| `shout` | — | Jagged starburst `shout` bubbles with bold irregular elongated text |
| `ruby` | `furigana` | Multi-column vertical dialogue with `<ruby>` furigana and plain GT |
| `hard_scan` | `scan` | Multi-column/dense crops with moiré, fold crease, dust, photocopy crush, dithering, gutter |
| `bouten` | — | Non-glyph emphasis marks (`傍点`: sesame/dot/circle) aligned to glyph ops (excluded from `ink_mask` & GT) |
| `split_bubble` | — | Speech bubbles with an overlapping secondary empty bubble/narration corner + edge bleed |
| `ink_weight` | — | Wet-ink `bleed` (filled kanji counters) or `thin` hairline dropout |
| `narration_bar` | — | Inverted black highlight bar, `underline`, or `double_rule` narration boxes |
| `webtoon` | — | Pastel/chromatic text on tinted webtoon backgrounds with 4:2:0 chroma bleed |
| `steep_rotate` | — | Captions rotated `±20–44°`, `±90°`, or `180°` (centered, unclipped, `trunc_prob=0`) |
| `mixed_script` | — | Vertical Japanese with `tate-chu-yoko` numbers and procedural dates/prices/`Vol.`/`No.`/`P.` |
| `backpage_bleed` | — | Thin-paper pages with abstract blurred non-glyph back-page ink bleed-through |
| `hard_negative` | `hard_negatives`, `negatives` | Non-text crops (`transcription == ""`): `barcode`, `qr_code`, `empty_bubble`, `screentone_hair`, `dotted_leader_grid`, `panel_gutter_noise`, `burst_blank` |
| `anthology` | `anthology_<type>` | Crop layouts for `cover`, `toc`, `ad`, `chapter_title`, `character_guide`, `afterword`, `colophon`, `preview` |

## Japanese furigana split (`japanese_furigana`)

Implemented in `manga_ocr_dev/synthetic_data_generator/furigana.py`. Uses `fugashi` + `unidic-lite` (with a `pykakasi` fallback and Aozora Bunko ruby parsing) to annotate full Japanese sentences before wrapping onto bubble lines. Ground truth preserves `<ruby>base<rt>reading</rt></ruby>` tags matching every rendered furigana annotation, while okurigana remains outside the tags and adjacent compound noun kanji spans are merged.

| Mode | Aliases | What it generates |
|---|---|---|
| `all` | `furigana`, `furigana_all`, `ja_furigana`, `japanese_furigana` | Weighted mix of the four modes below (`55/20/15/10`) |
| `furigana_bubble_v` | `bubble_v` | Vertical speech bubbles (`round`, `thought`, `whisper`) with furigana |
| `furigana_bubble_h` | `bubble_h` | Horizontal speech bubbles with furigana |
| `furigana_clean` | `clean` | Clean narration and novel blocks with furigana |
| `furigana_flat` | `flat` | Unbubbled dialogue over manga backgrounds with scaled white ruby outlines |

Requires the optional `furigana` extra: `pip install -e ".[furigana]"`.

## Historical Japanese split (`japanese_historical`)

Implemented in `manga_ocr_dev/synthetic_data_generator/historical.py`. Streams real vertical Japanese line crops from `Kotomiya07/premodern-japanese-books-line-ocr` (default redistributable licenses `PDM-1.0,CC-BY-4.0`, rotated 90° CW to upright vertical order). By default (`--use-text-tagged`), transcriptions come from `text_tagged`, keeping only validated `<ruby>base<rt>reading</rt></ruby>` furigana (pass `--require-ruby` to keep only ruby-bearing lines) while filtering out `<KAERI>`, `<WARI>`, `<rt2>`, `《…》`, `【…】`, `□■〓`, `#N`, `＿`, left-right ruby, malformed tags, non-kana/voicing-only readings, and editorial parentheticals omitted from `text`. Ruby-bearing crops keep wider column sizing and lower downscale probability so thin brush furigana stays legible. With `--stack-prob` (default `0.42`) and `--max-stack-lines` (default `4`), multiple columns are stacked side-by-side **right-to-left** (preferring same-page lines when available) inside a shared manga layout with `transcription` concatenated in reading order. Ground truth is never truncated, `vertical=True`, and an `attribution-<run_id>.jsonl` sidecar preserves per-image `source_id`, `license`, and `attribution` records (including all constituent `sources` for stacked crops).

| Mode | Aliases | What it generates |
|---|---|---|
| `historical_all` | `all`, `historical`, `hist_all`, `japanese_historical` | Weighted mix of all modes below (`24/22/16/12/10/8/8`) |
| `hist_bubble_v` | `bubble`, `bubble_v` | Vertical speech bubbles (`round`, `thought`, `whisper`, `tremble`, `shout`) over manga art/screentone |
| `hist_narration` | `narration` | Clean white, off-white, gray, or dark narration boxes with optional border, bleed-through, and rules |
| `hist_flat_halo` | `flat`, `flat_halo` | Floating brush ink with thick contrasting halo outline over manga backgrounds, screentone, or speedlines |
| `hist_sfx_style` | `sfx`, `sfx_style` | Chromatic/sumi brush lettering with thick halo, glow, optional color wash, speedlines, and tilt/perspective |
| `hist_dark_dramatic` | `dark`, `dark_dramatic` | Inverted bright/white/tinted brush ink with glow over dark or dark-screentone panels |
| `hist_paper_manga` | `paper`, `paper_manga` | Monochrome or lightly toned archival print with optional ordered dithering, gutter shadow, crease, and borders |
| `hist_scan_warped` | `warped`, `scan_warped` | Bubble/narration/flat crops with `apply_hard_warps_bgr` (perspective, curl, spiky borders, moiré, crease, dust, photocopy) |

## Korean edge-case modes (`korean_edgecases`)

| Mode | Aliases | What it generates |
|---|---|---|
| `ko_all` | `ko_edgecases`, `korean_edgecases`, `all` | Weighted mix of all Korean modes below (favoring vertical/color-wash/tilted SFX) |
| `ko_vertical_sfx` | `ko_vertical`, `ko_sfx` | Tall condensed vertical Hangul SFX inside spiky shout bubbles or with thick white halos |
| `ko_color_wash` | `ko_tinted` | Korean SFX/dialogue on crimson/red/pink/magenta/blue monochrome-tinted webtoon panels |
| `ko_shout_burst` | `ko_shout` | Bold irregular Korean exclamations inside jagged starburst shout bubbles |
| `ko_tilted_sfx` | `ko_tilted` | Steeply diagonal (`±18–48°`) white-outlined floating Hangul SFX over busy/tinted art |
| `ko_floating_sfx` | `ko_floating` | Smaller handwritten colored + white-outlined floating SFX |
| `ko_vertical_dialogue` | — | Vertical Korean speech bubbles and narration boxes from corpus lines |
| `ko_webtoon_color` | `ko_webtoon` | Chromatic Korean webtoon text on pastel backgrounds with 4:2:0 chroma bleed |
| `ko_hard_scan` | — | Korean vertical SFX/dialogue with moiré, fold crease, dust, and hard warps |

## Realistic multilingual split (`realistic`)

Implemented in `manga_ocr_dev/synthetic_data_generator/realistic.py`. Mixes `ja`, `ja` with `<ruby>` furigana, `zh`, `ko`, and `en` in one split (`DEFAULT_REALISTIC_MIX`: 45% `ja` including 8% furigana, 19% `zh`, 18% `ko`, 18% `en`). Furigana rows preserve exact `<ruby>base<rt>reading</rt></ruby>` ground truth. Roughly `lowres_prob` (default `0.38`) of crops are rendered as native small crops (`min(w, h)` down to 22px) or downscale-then-upscale blurry crops, with optional WebP/JPEG recompression, subpixel chroma fringing, and thin outer border slivers.

| Mode | Aliases | What it generates |
|---|---|---|
| `realistic_all` | `all`, `realistic`, `mixed` | Full multilingual mix across all modes below |
| `ja_printed_tight` | `ja_printed` | Tight stark-white, off-white, gray, or dark-box printed Japanese dialogue/narration |
| `ja_handwritten_tight` | `ja_handwritten` | Sparse airy thin-pen handwritten dialogue & mixed-size aside columns |
| `ja_sfx_realistic` | `ja_sfx` | Short 1–4 char SFX with hollow, gray-fill+outline, gradient+double-outline, glow, tilt, and hearts/symbols |
| `ja_stylized_title` | `ja_stylized` | Soft outer-glow, gray-fill+outline, bold clean, and inverted-bar titles/signs |
| `ja_furigana` | `furigana` | Tight vertical/horizontal/bubble/dark-box Japanese furigana with `<ruby>` ground truth |
| `zh_realistic` | `zh` | Chinese (horizontal/vertical) dialogue, pastel webtoon crops, and SFX |
| `ko_realistic` | `ko` | Korean dialogue, color-wash panels, vertical/tilted/floating SFX, and shout bursts |
| `en_realistic` | `en` | English comic bubbles, tight captions, ALL-CAPS/mixed-case, and SFX |
| `realistic_lowres` | `lowres` | Cross-lingual mix forced through low-resolution downscaling |

## Per-sample `override_css_params` keys

Pass any of these to `Renderer.render(lines, override_css_params=...)`:

- **Warps:** `hard_warp` (bool), `perspective` (bool or float `0–0.42`), `perspective_mode` (`auto|keystone|tilt|trapezoid|extreme`), `warp_curve` (bool or float `0–0.28`), `warp_curve_mode` (`auto|curl_x|curl_y|barrel|pincushion|wave`), `block_rotate` (deg), `motion_blur` (bool or kernel size), `gutter_shadow` (bool or float).
- **Bubbles & layout:** `bubble_style` (`round|shout|thought|whisper|tremble`), `bubble_alpha` (`0.45–1.0`), `dialogue_wave` (float em amplitude), `taper_end_prob` (float), `bouten` (bool), `bouten_prob` (float), `sfx_base_aspect` (`(ax, ay)` base glyph scaling).
- **Borders & framing:** `spiky_border` (bool — hatched corner lobes kept outside `ink_box`), `frame_border` (bool), `panel_gutter` (bool), `split_bubble` (bool), `narration_bar` (`underline|double_rule`), `edge_bleed` (bool).
- **Print/scan/color artifacts:** `hard_scan` (bool), `moire` (bool or float), `fold_crease` (bool or float), `scanner_dust` (bool or float), `photocopy` (bool), `ordered_dither` (bool), `chromatic_aberration` (bool), `ink_weight` (`bleed|thin|auto`), `backpage_bleed` (bool or float), `chroma_bleed` (bool), `color_tint` (name, `#rrggbb`, or BGR tuple), `color_tint_strength` (`0–1`), `keep_color` (bool), `glow_blur` (float), `glow_color` (name or `#rrggbb`), `glow_alpha` (`0.05–1.0`), `glow_spread` (int), `min_output_side` (int), `allow_thin_strip` (bool).

Applied transforms are recorded in `params["applied_warps"]`.

## Behavior notes

- Text comes from streamed/local corpora plus procedural samplers (numbers, dates, volume codes, and Hangul/kana SFX patterns).
- Non-glyph decor (spiky lobes, bouten dots, panel borders, gutters, back-page bands) is excluded from `ink_mask` and ground truth.
- `draw_spiky_bubble_edge_bgr` and `draw_split_subbubble_bgr` preserve `ink_box` so corner graphics never cover glyphs.
- `apply_hard_warps_bgr` samples the border color before drawing spiky lobes to avoid smearing corner ink.
