# Edge cases, warps, hard negatives, and anthology crops

Two modules extend the base renderer with hard real-world manga OCR failure modes while preserving the core invariants (`GT == drawn glyphs`, zero hardcoded Japanese sentences, pure Pillow + OpenCV + NumPy):

- `manga_ocr_dev/synthetic_data_generator/edgecases.py` — attached voicing marks, geometric warps, non-round bubbles, print/scan artifacts, targeted builders, and the sharded HF Parquet runner (`run_edgecase_pipeline`).
- `manga_ocr_dev/synthetic_data_generator/edgecases_extra.py` — bouten emphasis marks, split bubbles, ink-weight stress, narration bars, webtoon pastel + chroma bleed, steep rotation, mixed vertical scripts, back-page bleed-through, hard negatives (`transcription == ""`), and anthology OCR crops.

## Running via Modal

```bash
# Balanced mix of all edge-case modes (including anthology crops & hard negatives)
modal run modal/modal_app.py --edgecase-mode all --n-images 100000

# Single targeted mode
modal run modal/modal_app.py --edgecase-mode dense_block --n-images 20000
modal run modal/modal_app.py --edgecase-mode hard_negative --n-images 5000
modal run modal/modal_app.py --edgecase-mode anthology --n-images 15000
modal run modal/modal_app.py --edgecase-mode anthology_colophon --n-images 2000
```

Supported `--edgecase-mode` values:

| Mode | Aliases | What it generates |
|---|---|---|
| `all` | `both`, `edgecases` | Balanced mix of every mode below (respecting `--edgecase-paragraph-ratio` for clean paragraphs) |
| `clean_paragraph` | `paragraph`, `multiline` | 3–9 line clean/narration/dark-page coherent novel & dialogue blocks |
| `dakuten` | `handakuten`, `voicing` | Attached voicing marks (`ん゛`, `あ゛`, `ン゛`, etc.) with unified stroke + fill |
| `dense_block` | `dense`, `long_vertical` | 8–16 tightly packed vertical columns with vowel/exclamation elongation & trailing kana taper |
| `warped` | `hard_warp`, `perspective` | Dense multi-column blocks with forced perspective/curl/shadow/motion-blur warps |
| `short` | — | 1–3 grapheme slices and repeated punctuation runs (`！？！？`, `……`) |
| `whisper` | `thought` | Dashed `whisper`, cloud `thought`, and `tremble` bubbles (often translucent + wavy baseline) |
| `shout` | — | Jagged starburst `shout` bubbles with bold irregular elongated text |
| `ruby` | `furigana` | Multi-column vertical dialogue with dense `<ruby>` furigana (plain GT, raw-scan downscale disabled) |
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

## Per-sample `override_css_params` keys

Pass any of these to `Renderer.render(lines, override_css_params=...)`:

- **Warps:** `hard_warp` (bool), `perspective` (bool or float `0–0.42`), `perspective_mode` (`auto|keystone|tilt|trapezoid|extreme`), `warp_curve` (bool or float `0–0.28`), `warp_curve_mode` (`auto|curl_x|curl_y|barrel|pincushion|wave`), `block_rotate` (deg), `motion_blur` (bool or kernel size), `gutter_shadow` (bool or float).
- **Bubbles & layout:** `bubble_style` (`round|shout|thought|whisper|tremble`), `bubble_alpha` (`0.45–1.0`), `dialogue_wave` (float em amplitude), `taper_end_prob` (float), `bouten` (bool), `bouten_prob` (float).
- **Borders & framing:** `spiky_border` (bool — hatched corner lobes kept strictly outside `ink_box`), `frame_border` (bool), `panel_gutter` (bool), `split_bubble` (bool), `narration_bar` (`underline|double_rule`), `edge_bleed` (bool).
- **Print/scan/color artifacts:** `hard_scan` (bool), `moire` (bool or float), `fold_crease` (bool or float), `scanner_dust` (bool or float), `photocopy` (bool), `ordered_dither` (bool), `chromatic_aberration` (bool), `ink_weight` (`bleed|thin|auto`), `backpage_bleed` (bool or float), `chroma_bleed` (bool).

Applied transforms are recorded in `params["applied_warps"]`.

## Notes

- All text in `edgecases.py` and `edgecases_extra.py` comes from streamed/local corpora plus procedural numbers/dates (`P.042`, `Vol.6`, `2023年10月21日`, `880円`) — never hardcoded Japanese prose.
- Non-glyph decor (spiky lobes, bouten dots, panel borders, gutters, back-page bands) is never included in `ink_mask` or ground truth.
- `draw_spiky_bubble_edge_bgr` and `draw_split_subbubble_bgr` protect `ink_box` so corner graphics never overwrite glyphs.
- `apply_hard_warps_bgr` captures the clean border color before drawing spiky lobes so warps never smear corner ink.
