# Renderer (`manga_ocr_dev/synthetic_data_generator/renderer.py`)

Pure Pillow + OpenCV + NumPy rendering engine — zero browser, zero temp files, zero subprocesses, zero Albumentations dependency. Images are `uint8` numpy arrays in OpenCV order: **BGR** (or 2D grayscale) for `render()`, **BGRA** for `render_text()` / `render_layer()`.

## Public API

- `get_default_background_df()` — prefers `BACKGROUND_ANIMETEXT_DIR`, falls back to `BACKGROUND_DIR`, then creates a safe white dummy background if none exist.
- `class Renderer(background_df=None, kana_bank=None, real_kana=False)` — `max_size=600`. Uses bounded LRU caches for fonts (`_FONT_CACHE_MAX=256`), backgrounds (`_BG_IMAGE_CACHE_MAX=512`), and rasterized glyph masks (`_GLYPH_MASK_CACHE_MAX=8192`).
- `Renderer.render(lines, override_css_params=None) -> (img, params)` — full pipeline:
  1. `render_text` (layout, color/WCAG outline, shadows/extrude/hollow/distress/faint, optional `bouten` decor outside `ink_mask`, slant/block-rotate)
  2. `render_background` (clean flat page, manga art, or `round`/`shout`/`thought`/`whisper`/`tremble` speech bubble with optional `bubble_alpha` translucency)
  3. Optional truncation & foreground occluders
  4. `apply_hard_warps_bgr` (border framing, `spiky_border`, `block_rotate`, `warp_curve`, `perspective`, `gutter_shadow`, `motion_blur`, scan artifacts, `narration_bar`, `split_bubble`, `backpage_bleed`, `ink_weight`, `edge_bleed`, `chroma_bleed`) — records applied ops in `params["applied_warps"]`
  5. Downscale to `max_size` (`cv2.resize(..., INTER_AREA)`) + degenerate-crop quality gate
  6. Grayscale conversion for non-color crops (before scan/degrade for 3× fewer channels)
  7. Scan & JPEG degradation (`degrade_clean_page_bgr`, `degrade_raw_manga_crop_bgr`, or `_scan_model_bgr` + `_degrade_bgr`)
- `Renderer.render_text(lines, override_css_params=None, return_ink_mask=False)` — returns `(img_bgra, params)` or `(img_bgra, ink_mask_u8, params)`. `ink_mask_u8` captures only glyph, stroke, double-outline, and extrude ink (never shadows, speedlines, bursts, or bouten decor).
- `Renderer.get_random_css_params(sfx=False, lang="ja")` — dialogue defaults: `font_size 26–56`, `line_height 0.22–0.62`, `COLOR_PROB=0.08`, `IRREGULAR_PROB=0.18`, `SLANT_PROB=0.12`, `STROKE_PROB=0.18`, `SHADOW_PROB=0.08`, `MULTICOLOR_PROB=0.03`.
- `Renderer.get_random_sfx_params(lang="ja")` — SFX defaults: `font_size 54–180`, 9 curve modes (`straight`, `arc`, `diagonal`, `wave`, `hill`, `bounce`, `steep`, `zigzag`, `circle`), per-glyph perspective (`SFX_PERSP_RANGE=(0.04, 0.18)`), thick strokes capped by `SFX_STROKE_FRAC=0.05`, speedlines/burst/double-outline, `SFX_COLOR_PROB=0.28`, `SFX_MULTICOLOR_PROB=0.4`.
- `Renderer.render_background(img, ...)` — supports `draw_bubble`, `tight`, `clean_bg`, `clean_bg_color`, `clean_margin`, `clean_box_border`, `clean_bleedthrough`, `hard_manga_bg`, `no_invert`, `bubble_style`, `bubble_alpha`, `return_ink_box`, `return_info`.
- Helpers: `crop_by_alpha(img, margin)` (`cv2.boundingRect`), `blend(img, background)` (OpenCV `multiply`/`add`), `_elastic_warp_bgra(img, alpha, sigma)`, `rounded_rectangle(...)`.

## Layout modes

1. **Uniform** (`_layout_uniform`) — regular grid supporting `<ruby>漢字<rt>かんじ</rt></ruby>` (`RUBY_SCALE=0.45`, proportional ruby gap, collision resolution between adjacent overhanging ruby spans via `_resolve_ruby_layout`, canvas expansion to prevent edge clipping, scaled stroke on ruby ops, and wave-locked ruby offsets), `tate-chu-yoko` (`<span style="text-combine-upright: all">12</span>`), `text_align`, and optional `dialogue_wave`.
2. **Irregular** (`_layout_irregular`) — hand-lettered crops with per-line font size (`LINE_SCALE_RANGE=(0.6, 1.55)`), staggered starts (`LINE_SHIFT_EM=1.5`), per-char scale jitter (`CHAR_SCALE_RANGE=(0.65, 1.6)`), baseline wobble (`WOBBLE_EM=0.09`), tilt (`ROTATE_DEG=7.0`), shrunken `SMALL_KANA`, optional `taper_end_prob` (shrinking trailing kana/vowels/exclamations), collision-free ruby via `_resolve_ruby_layout`, and optional `dialogue_wave`.
3. **SFX** (`_layout_sfx`) — 9 curve baselines, per-glyph scale/tilt/aspect/perspective (`_draw_perspective_char`), thick strokes, double outlines, radial/parallel speedlines, and burst balloons.

Reading order: `vertical-rl` places the first line in the rightmost column; horizontal places the first line at the top.

## Color & legibility

- Programmatic WCAG luminance/contrast checks (`_relative_luminance`, `_contrast_ratio`, `_needs_dark_outline`, `_ensure_legible_outline`, `_assign_op_colors`).
- Explicit caller `stroke_color` is always honoured even when `hollow=True`.
- Chromatic outputs return 3-channel BGR; neutral black/white outputs return 2D grayscale.

## Performance notes

Measured steady-state CPU timings (warm cache, single thread):
- 3-column dialogue bubble: ~30 ms/img
- 13-column clean paragraph: ~26 ms/img
- 13-column dense bubble: ~67 ms/img
- 13-column dense bubble + perspective/curl/spiky/frame/shadow/blur: ~75 ms/img

Key optimizations: LRU `getmask2` + `draw.bitmap` glyph cache (pixel-exact with `draw.text`), OpenCV `blend()` / `crop_by_alpha()` / `_adjust_background()` / `_elastic_warp_bgra()` / `_shear_layer()`, 1D-broadcasted `_decorate_background()` / `_screentone()` / `_hatch_overlay()`, algebraic ink-only `_text_visibility()` (2×2 strided on large crops), capped bubble padding `m0`, voicing-mark short-circuit, and pre-degrade grayscale conversion for non-color crops.

See [`edgecases.md`](edgecases.md) for all edge-case modes, warps, bubble styles, scan artifacts, hard negatives, and anthology crops.
