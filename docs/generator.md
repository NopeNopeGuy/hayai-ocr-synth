# Generator + batch driver (`synthetic_data_generator/`)

## `generator.py` — multilingual generator

Owns font selection, procedural text sampling, line wrapping, furigana injection, and SFX dispatch.

- `FURIGANA_PROB_JA = 0.70` (GT is always joined **before** furigana markup is added).
- `sample_hard_ink()` adds independent dialogue hardness: `distress` (3%, strength `0.20–0.45`), `faint` (3%, alpha `0.60–0.85`), `extrude` (1.5%), and `irregular` (2%). Explicit caller overrides always win.
- `__init__` loads `get_charsets()`, `len_to_p.csv`, BudouX parsers (`ja`, `zh_hans`, `zh_hant`), `get_font_meta()`, `Renderer()`, and per-language `SFXComposer`s.
- Bounded caches: `_pool_cache` (128), `_lang_font_cache`, `_sfx_font_cache`.

Key methods:

- `process(text=None, override_css_params=None, sfx=False, lang=None) -> (img, text_gt, params)` — retries up to `SAMPLE_ATTEMPTS` on `DegenerateSampleError`.
- `render_layer(text=None, override_css_params=None, sfx=False, lang=None) -> (img_bgra, ink_mask_u8, text_gt, params)` — transparent text/SFX layer + exact ink mask, no background or degradation.
- `_build_dialogue_request(...)` / `_build_sfx_request(...)` — shared request builders returning `(lines, text_gt, params)`.
- `_prepare_dialogue_lines(text, override, lang)` — picks font & text, wraps lines (`budoux` for `ja`/`zh`, regex for `ko`/`en`), applies `font_profiles.json` sizing/stroke hints, strips `<>&`, filters by `is_drawable()`.
- `process_sfx(text=None, override=None, lang)` — renders procedural or supplied SFX with `sfx=True, irregular=False`, retrying font/text selection up to 10× with full `is_drawable` verification.
- `get_random_font(...)`, `get_sfx_fonts(lang)`, `get_random_sfx_font(lang)` — three-layer tofu defense (`FontMap` bitmap → `fontTools` cmap → raster `is_drawable()`).
- `get_random_words(...)` / `get_random_sfx_text(...)` — per-language procedural samplers (`ja`, `ko`, `zh`, `en`).
- `add_random_furigana(line, word_prob=1.0, vocab=None, font_path=None)` — injects `<ruby>` and `tate-chu-yoko` `<span>` tags after GT capture.

## `run_generate.py` — parallel batch driver

`fire.Fire(run)` CLI:

| Flag | Default | Meaning |
|---|---|---|
| `--package` | `0` | `0000` dir/file stem |
| `--n_random` | `1000` | random dialogue rows (dialogue split) or SFX rows (sfx split) |
| `--n_limit` | `None` | subsample total rows |
| `--max_workers` | `16` | `process_map` workers |
| `--split` | `dialogue` | `dialogue` (`img/meta`) vs `sfx` (`img_sfx/meta_sfx`) |
| `--lang` | `ja` | `ja` keeps legacy paths; others use `_{lang}` suffixes |

Workers seed `numpy` + `random` from `crc32(id)`, write `<id>.jpg`, relativize `font_path` to `FONTS_ROOT`, and emit `meta{suffix}/{package}.csv` (`source,id,text,vertical,font_path`).

```bash
python -m manga_ocr_dev.synthetic_data_generator.run_generate --package 0 --max_workers 16
python -m manga_ocr_dev.synthetic_data_generator.run_generate --package 0 --split sfx --n_random 50000 --max_workers 16
```
