# Manga OCR Better Synth — Documentation

Synthetic Japanese and multilingual (`ja`/`ko`/`zh`/`en`) manga OCR data generator (`manga_ocr_dev`, v0.2.0) built with Pillow, OpenCV, and NumPy.

## Where to start

- Install & deps: [`installation.md`](installation.md)
- Paths / env vars: [`configuration.md`](configuration.md)
- End-to-end flow: [`pipeline.md`](pipeline.md)
- Rendering engine: [`renderer.md`](renderer.md)
- Edge cases, warps, hard negatives, anthology crops: [`edgecases.md`](edgecases.md)
- Generator + batch driver: [`generator.md`](generator.md)
- SFX composer: [`sfx.md`](sfx.md)
- Multilingual (`ja`/`ko`/`zh`/`en`): [`multilingual.md`](multilingual.md)
- Corpus cleaning/export: [`data-corpus.md`](data-corpus.md)
- Backgrounds: [`backgrounds.md`](backgrounds.md)
- Fonts & tofu checks: [`fonts.md`](fonts.md)
- Real handwritten kana bank (optional): [`real-kana.md`](real-kana.md)
- Shipped assets: [`assets.md`](assets.md)
- Public Python API: [`api.md`](api.md)
- Tests & manual tools: [`testing.md`](testing.md)
- Showcase images: [`showcase.md`](showcase.md)

## Repository layout

```
assets/                        # fonts.csv, font_profiles.{json,csv}, vocab.csv, len_to_p.csv, lines_example.csv (LFS)
manga_ocr_dev/
  env.py                       # path constants overridden by env vars
  data/                        # corpus cleaning/packaging + background crops
  synthetic_data_generator/
    renderer.py                # Pillow + OpenCV renderer (uniform/irregular/SFX + fast glyph cache)
    edgecases.py               # voicing marks, warps, bubbles, scan artifacts, builders, HF pipeline
    edgecases_extra.py         # bouten, split bubbles, ink weight, webtoon, hard negatives, anthology crops
    edgecases_ko.py            # Korean webtoon edge-case split (vertical SFX, color washes, tilted SFX)
    furigana.py                # Japanese furigana annotation and <ruby> split (japanese_furigana)
    realistic.py               # multilingual realistic split (ja, ja furigana, zh, ko, en + low-res)
    generator.py               # multilingual SyntheticDataGenerator
    run_generate.py            # multiprocess batch driver (fire CLI)
    sfx_text.py                # procedural SFX composer (ja/ko/zh/en)
    lang.py                    # per-language typography & script detection
    utils.py                   # FontMap, tofu checks, background/vocab loaders
    scan_fonts.py              # fonts.csv coverage scanner
    scan_font_profiles.py      # archetype profiler -> font_profiles.json
    test_generator_accuracy.py # label==pixels suite (needs real assets)
  real_kana/                   # optional real handwritten-kana bank pipeline
modal/modal_app.py             # remote Modal runner (standard + --edgecase-mode)
kaggle/                        # Kaggle notebook + instructions
tools/                         # ad-hoc maintenance scripts (not collected by pytest)
tests/
  test_process_text.py         # corpus cleaning/packaging
  test_pil_renderer.py         # renderer core (46 tests)
  test_hard_edgecases.py       # warps, bubble shapes, scan artifacts, builders (34 tests)
  test_edgecases_extra.py      # bouten mask, hard negatives, anthology, extra stress (18 tests)
  test_edgecases_ko.py         # Korean edge-case modes, color washes, vertical SFX, parquet output (14 tests)
  test_furigana.py             # furigana readings, ruby geometry, parquet output
  test_realistic.py            # realistic multilingual split, glow, low-res, CI overrides
  test_detect_affected_splits.py # dataset split change detection (9 tests)
  test_multilingual.py         # lang + per-lang generation
  test_real_kana.py            # real-kana pipeline + renderer hook
synth_samples/generate.py      # 32 seeded showcase PNGs
AGENTS.md                      # guidance for coding agents
```

## Key invariants

- **Ground truth matches drawn glyphs.** Standard splits capture ground truth before furigana markup is added; the dedicated `japanese_furigana` split preserves `<ruby>base<rt>reading</rt></ruby>` tags matching every rendered annotation. Only font-rendered glyphs (including `♡♥★` when in the string) are labeled; decor (bouten, speedlines, bursts, shadows, spiky borders, gutters, back-page bands) is unlabeled. Hard negatives emit `""`.
- **Full labels.** Samples that cannot be rendered completely are filtered or retried, raising `MissingGlyphError` for unsupported glyphs.
- **Three glyph-coverage checks.** `fonts.csv` bitmap (`FontMap`), live `fontTools` cmap, and FreeType raster check (`find_bad_glyphs` / `is_drawable`).
- **Corpus and procedural text.** Text is sourced from corpora or procedural samplers (numbers, dates, volume codes, and SFX patterns).
- **Reproducibility.** Batch workers seed `numpy` + `random` from `crc32(id)`; showcase layouts are seeded.
