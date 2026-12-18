# Renderer (`manga_ocr_dev/synthetic_data_generator/renderer.py`, 2861 lines)

Pure-Pillow replacement for the legacy headless-Chrome (`html2image`) screenshotting pipeline. Renders BGRA/BGR `uint8` numpy arrays (BGR channel order, like `cv2.imread(..., IMREAD_UNCHANGED)`). Module docstring `renderer.py:1-68` is the design rationale.

## Public API

- `get_default_background_df()` (`renderer.py:89-97`) — AnimeText dir preferred, Manga109-s fallback.
- `class Renderer(background_df=None)` — `max_size=600`; defaults to `get_default_background_df()`. Bounded LRU font cache (48 faces) via `_get_font()`.
- `Renderer.render(lines, override_css_params=None) -> (img, params)` — full pipeline: `render_text` → `render_background` (bubble or art) → truncation → foreground occluders → `apply_hard_warps_bgr` (optional `spiky_border`, `frame_border`, `block_rotate`, `warp_curve`, `perspective`, `gutter_shadow`, `motion_blur`) → `cv2.resize` (`max_size`, default 600) → grayscale conversion (for non-color crops) → scan/degrade. Returns 3-ch BGR if `_params_are_color(params)` else grayscale. Records applied warps in `params["applied_warps"]`.
- `Renderer.render_text(lines, override_css_params=None, return_ink_mask=False) -> (img_bgra, params)` (or `(img_bgra, ink_mask_u8, params)` when `return_ink_mask=True`) — transparent BGRA text layer. Dispatches `sfx → _layout_sfx`, `irregular → _layout_irregular`, else `_layout_uniform`. Applies shadow/glow, hollow, extrude, double-outline, gradient/stripe, distress, faint, slant/block-rotate, SFX tight crop. The optional `ink_mask_u8` is the alpha of glyph, stroke, double-outline and extrude ink only (drop shadows and SFX speedline/burst decor excluded); in SFX mode it is cropped together with the image, so mask and layer stay pixel-aligned.
- `Renderer.get_random_css_params(sfx=False, lang="ja") -> dict` — dialogue sampling: `font_size 26–56`, `vertical` per `DIALOGUE_VERTICAL_PROB`, `line_height 0.22–0.62`, `text_color`/`stroke`/`shadow`/`none`, `irregular` (`IRREGULAR_PROB=0.18`), `slant`, `hollow/distress/faint/extrude`, multicolor.
- `Renderer.get_random_sfx_params(lang="ja") -> dict` — SFX sampling: `font_size 38–190`, `vertical` per `SFX_VERTICAL_PROB`, `stroke_size` capped by `SFX_STROKE_FRAC=0.05`, `sfx_curve/curve_amp/curve_sign/persp/rotate/char_scale/wobble/aspect/speedlines/burst/double_outline/block_rotate`, hard inks.
- `Renderer.render_background(img, draw_bubble=None, tight=False, return_ink_box=False)` — `draw_bubble` defaults `p≈0.7` (forced `False` if `tight`); bubble fill via `_sample_bubble_fill` + `rounded_rectangle` + `ElasticTransform` blend; non-bubble via `_make_background`.
- Helpers: `crop_by_alpha(img, margin)`, `blend(img, background)`, `rounded_rectangle(...)`.

## Layout modes

1. **Uniform** (`_layout_uniform`) — every line same size on a regular grid. Supports ruby `<ruby>漢字<rt>かんじ</rt></ruby>` (`RUBY_SCALE=0.45`, `RUBY_GAP=6`) and tate-chū-yoko `<span style="text-combine-upright: all">12</span>`, parsed by `_parse_line` → `[("text",str)|("ruby",base,rt)|("tcy",str)]`. Markup stripped for GT by `_strip_tags`.
2. **Irregular** (`_layout_irregular`) — hand-lettered crops: per-line font size (`LINE_SCALE_RANGE=(0.6,1.55)`), start offset (`LINE_SHIFT_EM=1.5`), per-char emphasis (`CHAR_SCALE_RANGE`, `CHAR_JITTER_PROB=0.55`), baseline wobble (`WOBBLE_EM=0.09`), tilt (`ROTATE_DEG=7.0`), shrunken small kana (`SMALL_KANA`, scale 0.55–0.8, floor `MIN_CHAR_SIZE=8`).
3. **SFX** (`_layout_sfx`) — huge type on 8+ baselines (`arc/wave/diagonal/straight/zigzag/bounce/hill/steep/circle`), per-glyph size/tilt, true per-glyph perspective (`_draw_perspective_char`), thick strokes + double edges, radiating `speedlines` / `parallel` lines + `burst` balloons. Decor is never in GT — only font glyphs (incl. `♡♥★` when in the string). Vertical SFX: first label line is the rightmost column.

Reading order guarantee (tested in `test_generator_accuracy.py`): vertical-rl first line rightmost, horizontal first line topmost.

## Color & legibility

Palette sampled by `_sample_text_color(sfx)` / `_sample_text_colors(n)` (`COLOR_PROB`, `SFX_COLOR_PROB`): red, hot pink (heavy), orange, yellow, green, lime, cyan, blue, purple, magenta, brown, light pink. Modes (`_sample_color_mode`, `MULTICOLOR_PROB`): `solid`, `per_line`, `per_char`. Chromatic outputs return BGR; black/white stay grayscale.

Legibility is programmatic (WCAG): `_relative_luminance` / `_contrast_ratio` + `_ensure_legible_outline` + per-glyph `_assign_op_colors` give light fills a dark outline and vice versa. Helpers: `_needs_dark_outline`, `_desaturate_rgba`, `_maybe_mute_fill`, `_normalize_color`, `_is_chromatic_color`.

Force: `{"text_color": "pink"}` (hex `"#ff5090"` ok), mixed `{"text_color":"red","color_mode":"per_char","text_colors":[...]}`, grayscale `{"text_color":"black","color_mode":"solid"}`.

## Background / bubble / degradation

- `_load_background(h,w)`, `_make_background`, `_adjust_background` (tone-match ink luminance), `_decorate_background` (screentones), `_sample_bubble_fill`, `_colorize_background`, `_hatch_overlay`.
- Truncation `_truncate_bgr` (`TRUNC_FRAC_RANGE`), occluders `_draw_foreground_occluders_bgr`, ink realism `_ink_realism` / `_apply_ink_modulation` / `_distress_rgba` / `_smooth_field`, scan/capture `_scan_model_bgr` + `_degrade_bgr` (JPEG, blur, tilt, noise), `_blur_rgba_premultiplied`, `_sweep_layer`, `_scale_layer_alpha`, `_shear_layer(slant_deg)`, `_ink_edge/_ink_mean_bgr/_ink_is_chromatic_bgra/_low_contrast_frac`, `_screentone`, `_draw_speedlines_layer/_draw_parallel_speedlines_layer/_draw_burst_layer`, `_draw_rotated/tilted/perspective_char`, `_draw_tcy_tile`, `_char_op/_char_op_ex/_advance`, `_execute_ops`.
- Hard warps & dense multi-column edge cases (`edgecases.py`): `warp_perspective_bgr` (`keystone`/`tilt`/`trapezoid`/`extreme`), `warp_curved_bgr` (`curl_x`/`curl_y`/`barrel`/`pincushion`/`wave`), `rotate_crop_bgr`, `draw_spiky_bubble_edge_bgr` (non-glyph hatched bubble corners outside `ink_box`), `draw_frame_border_bgr`, `draw_panel_gutter_bgr`, `apply_gutter_shadow_bgr`, `apply_motion_blur_bgr`, `apply_hard_warps_bgr`, and `build_dense_block_sample` (8–16 tightly packed vertical columns with organic vowel/exclamation elongation, optional `taper_end_prob` trailing kana shrink, and perspective/curl warps).
- Bubble shapes, trembling dialogue & scan artifacts (`edgecases.py`, `renderer.py`): `bubble_style` (`round`/`shout`/`thought`/`whisper`/`tremble`) via `draw_bubble_shape_bgra` (non-round styles keep contours in frame), translucent `bubble_alpha` (`0.62–1.0`) over artwork, `dialogue_wave` trembling baseline (`_layout_uniform` + `_layout_irregular`), `apply_moire_bgr`, `apply_fold_crease_bgr`, `apply_dust_and_scratches_bgr`, `apply_ordered_dither_bgr`, `apply_photocopy_threshold_bgr`, `apply_chromatic_aberration_bgr`, and `apply_scan_edgecase_artifacts_bgr`. New builders: `build_short_utterance_sample`, `build_whisper_thought_sample`, `build_shout_burst_sample`, `build_ruby_dialogue_sample` (strictly plain GT, raw-scan downscale disabled for ruby), and `build_hard_scan_sample`. `run_edgecase_pipeline` accepts `all`/`clean_paragraph`/`dakuten`/`dense_block`/`warped`/`short`/`whisper`/`shout`/`ruby`/`hard_scan`.
- Hot-path optimizations (pure Pillow + OpenCV + NumPy, no Albumentations): LRU glyph mask cache via `font.getmask2` + `draw.bitmap`, fast OpenCV `blend()` / `crop_by_alpha()` / `_adjust_background()` / `_elastic_warp_bgra()` / `_shear_layer()`, 1D-broadcasted `_decorate_background()` / `_screentone()` / `_hatch_overlay()`, algebraic ink-only `_text_visibility()`, and pre-degrade grayscale conversion for non-color crops.

`BODY_MARGIN=20`, `MIN_PAD=4` prevent stroke/blur clipping.
