# Edge cases, warps, hard negatives, and anthology crops

Three modules extend the base renderer with challenging manga and webtoon OCR layouts while keeping ground truth strictly aligned with drawn glyphs:

- `manga_ocr_dev/synthetic_data_generator/edgecases.py` — attached voicing marks, geometric warps, non-round bubbles, print/scan artifacts, targeted Japanese builders, and the sharded HF Parquet runner (`run_edgecase_pipeline`).
- `manga_ocr_dev/synthetic_data_generator/edgecases_extra.py` — bouten emphasis marks, split bubbles, ink-weight stress, narration bars, webtoon pastel + chroma bleed, steep rotation, mixed vertical scripts, back-page bleed-through, hard negatives (`transcription == ""`), and anthology OCR crops.
- `manga_ocr_dev/synthetic_data_generator/edgecases_ko.py` — Korean manhwa/webtoon edge-case split (`korean_edgecases`): vertical condensed brush Hangul SFX (spiky shout bubbles and white halos), monochrome/duotone color-wash tinted panels, irregular shout bursts, steeply tilted SFX, floating handwritten SFX, vertical Korean dialogue, pastel webtoon chroma bleed, and hard scan warps.

## Running edge-case splits

### Direct runner (`tools/run_ci_split.py`)

```bash
export HF_TOKEN="..."

# Japanese edge cases
python tools/run_ci_split.py --split japanese_edgecases --language ja --edgecase-mode all --n-images 100000

# Korean manhwa/webtoon edge cases
python tools/run_ci_split.py --split korean_edgecases --language ko --edgecase-mode ko_all --n-images 50000

# Japanese furigana (<ruby>base<rt>reading</rt></ruby> labels)
python tools/run_ci_split.py --split japanese_furigana --language ja --edgecase-mode furigana_all --n-images 50000

# Targeted Korean mode
python tools/run_ci_split.py --split korean_edgecases --language ko --edgecase-mode ko_color_wash --n-images 10000
```

### GitHub Actions (`Regenerate HF Dataset Splits`)

Dispatch `.github/workflows/regenerate-hf-splits.yml` from the Actions tab with the `HF_TOKEN` repository secret configured. Inputs:

- `splits` — `auto` (detect from git diff via `tools/detect_affected_splits.py`), `all`, or a comma-separated list (e.g. `korean_edgecases,japanese_edgecases`).
- `dry_run` — print planned commands without generating or uploading.
- `n_images_override` — override per-split image counts (`0` keeps defaults).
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

## Per-sample `override_css_params` keys

Pass any of these to `Renderer.render(lines, override_css_params=...)`:

- **Warps:** `hard_warp` (bool), `perspective` (bool or float `0–0.42`), `perspective_mode` (`auto|keystone|tilt|trapezoid|extreme`), `warp_curve` (bool or float `0–0.28`), `warp_curve_mode` (`auto|curl_x|curl_y|barrel|pincushion|wave`), `block_rotate` (deg), `motion_blur` (bool or kernel size), `gutter_shadow` (bool or float).
- **Bubbles & layout:** `bubble_style` (`round|shout|thought|whisper|tremble`), `bubble_alpha` (`0.45–1.0`), `dialogue_wave` (float em amplitude), `taper_end_prob` (float), `bouten` (bool), `bouten_prob` (float), `sfx_base_aspect` (`(ax, ay)` base glyph scaling).
- **Borders & framing:** `spiky_border` (bool — hatched corner lobes kept outside `ink_box`), `frame_border` (bool), `panel_gutter` (bool), `split_bubble` (bool), `narration_bar` (`underline|double_rule`), `edge_bleed` (bool).
- **Print/scan/color artifacts:** `hard_scan` (bool), `moire` (bool or float), `fold_crease` (bool or float), `scanner_dust` (bool or float), `photocopy` (bool), `ordered_dither` (bool), `chromatic_aberration` (bool), `ink_weight` (`bleed|thin|auto`), `backpage_bleed` (bool or float), `chroma_bleed` (bool), `color_tint` (name, `#rrggbb`, or BGR tuple), `color_tint_strength` (`0–1`), `keep_color` (bool).

Applied transforms are recorded in `params["applied_warps"]`.

## Behavior notes

- Text comes from streamed/local corpora plus procedural samplers (numbers, dates, volume codes, and Hangul/kana SFX patterns).
- Non-glyph decor (spiky lobes, bouten dots, panel borders, gutters, back-page bands) is excluded from `ink_mask` and ground truth.
- `draw_spiky_bubble_edge_bgr` and `draw_split_subbubble_bgr` preserve `ink_box` so corner graphics never cover glyphs.
- `apply_hard_warps_bgr` samples the border color before drawing spiky lobes to avoid smearing corner ink.
