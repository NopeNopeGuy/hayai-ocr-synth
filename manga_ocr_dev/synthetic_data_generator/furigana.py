"""Japanese furigana/ruby annotation and sharded HF Parquet split pipeline.

Annotates real Japanese dialogue and novel lines with authentic readings wrapped
in ``<ruby>base<rt>reading</rt></ruby>`` markup (via ``fugashi`` + ``unidic-lite``
with a ``pykakasi`` fallback, plus Aozora Bunko ruby parsing when present).

For the ``japanese_furigana`` split, ``transcription`` preserves the exact
``<ruby>base<rt>reading</rt></ruby>`` markup matching every rendered furigana
annotation. Existing non-furigana splits remain plain text.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from manga_ocr_dev.synthetic_data_generator.edgecases import (
    CLEAN_BG_MIN_EFFECTIVE_FONT,
    VOICING_MARKS,
    _clean_jp_line,
    _make_preview_png,
    _write_hf_parquet_shard,
    categorize_ja_fonts,
    load_ja_corpora,
)

FURIGANA_MODES: tuple[str, ...] = (
    "furigana_bubble_v",
    "furigana_bubble_h",
    "furigana_clean",
    "furigana_flat",
)

FURIGANA_MODE_ALIASES: dict[str, str | None] = {
    "all": None,
    "furigana": None,
    "furigana_all": None,
    "ja_furigana": None,
    "japanese_furigana": None,
    "bubble_v": "furigana_bubble_v",
    "furigana_bubble_v": "furigana_bubble_v",
    "bubble_h": "furigana_bubble_h",
    "furigana_bubble_h": "furigana_bubble_h",
    "clean": "furigana_clean",
    "furigana_clean": "furigana_clean",
    "flat": "furigana_flat",
    "furigana_flat": "furigana_flat",
}

_KANJI_OR_ITER_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff々〆ヵヶ]+")
_HAS_KANJI_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_PURE_KANA_RE = re.compile(r"^[\u3041-\u3096\u30a1-\u30f6ー]+$")
_RUBY_TAG_RE = re.compile(r"<ruby>(.*?)<rt>(.*?)</rt></ruby>")
_AOZORA_RUBY_EXPLICIT_RE = re.compile(r"｜([^｜《》\r\n]+)《([^《》\r\n]+)》")
_AOZORA_RUBY_KANJI_RE = re.compile(r"([\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff々〆ヵヶ]+)《([^《》\r\n]+)》")

_TAGGER = None
_TAGGER_CHECKED = False
_KAKASI = None
_KAKASI_CHECKED = False


def _rng_bool(rng, p: float) -> bool:
    return bool((rng.random() if hasattr(rng, "random") else rng.rand()) < p)


def _rng_float(rng, lo: float, hi: float) -> float:
    return float(rng.uniform(lo, hi))


def _rng_int(rng, lo: int, hi: int) -> int:
    return int(rng.integers(lo, hi) if hasattr(rng, "integers") else rng.randint(lo, hi))


def _rng_choice(rng, seq, p=None):
    if p is not None:
        return seq[int(rng.choice(len(seq), p=p))]
    return seq[_rng_int(rng, 0, len(seq))]


def _kata_to_hira(text: str) -> str:
    """Convert katakana code points (U+30A1..U+30F6) to hiragana (U+3041..U+3096)."""
    out = []
    for ch in text:
        cp = ord(ch)
        if 0x30A1 <= cp <= 0x30F6:
            out.append(chr(cp - 0x60))
        else:
            out.append(ch)
    return "".join(out)


def _get_fugashi_tagger():
    global _TAGGER, _TAGGER_CHECKED
    if not _TAGGER_CHECKED:
        _TAGGER_CHECKED = True
        try:
            import fugashi

            _TAGGER = fugashi.Tagger()
        except Exception:  # noqa: BLE001
            _TAGGER = None
    return _TAGGER


def _get_kakasi():
    global _KAKASI, _KAKASI_CHECKED
    if not _KAKASI_CHECKED:
        _KAKASI_CHECKED = True
        try:
            import pykakasi

            _KAKASI = pykakasi.kakasi()
        except Exception:  # noqa: BLE001
            _KAKASI = None
    return _KAKASI


def _tokenize_readings(text: str) -> list[tuple[str, str, str]]:
    """Return ``(surface, reading_hira, pos1)`` triples using fugashi or pykakasi."""
    tagger = _get_fugashi_tagger()
    if tagger is not None:
        out: list[tuple[str, str, str]] = []
        for tok in tagger(text):
            feat = tok.feature
            kana = getattr(feat, "kana", None) or getattr(feat, "pron", None) or ""
            pos1 = getattr(feat, "pos1", "") or ""
            if kana == "*":
                kana = ""
            out.append((tok.surface, _kata_to_hira(str(kana)), str(pos1)))
        return out

    kks = _get_kakasi()
    if kks is not None:
        return [(item["orig"], _kata_to_hira(str(item.get("hira", ""))), "") for item in kks.convert(text)]

    raise RuntimeError(
        "No Japanese morphological analyzer available. Install furigana extras: pip install -e '.[furigana]'"
    )


def _align_kanji_ruby(
    surface: str,
    reading_hira: str,
    *,
    font_path: str | None = None,
    is_drawable_fn=None,
) -> list[tuple[str, str | None]] | None:
    """Align kanji substrings of ``surface`` against ``reading_hira`` stripping okurigana.

    Returns a list of ``(text, ruby_or_None)`` segments whose concatenation of ``text``
    always equals ``surface``, or ``None`` if alignment fails cleanly.
    """
    if not reading_hira or not _PURE_KANA_RE.fullmatch(reading_hira):
        return None
    if not _HAS_KANJI_RE.search(surface):
        return [(surface, None)]

    # Split surface into alternating (is_kanji, chunk) spans.
    chunks: list[tuple[bool, str]] = []
    pos = 0
    for m in _KANJI_OR_ITER_RE.finditer(surface):
        if m.start() > pos:
            chunks.append((False, surface[pos : m.start()]))
        chunks.append((True, m.group(0)))
        pos = m.end()
    if pos < len(surface):
        chunks.append((False, surface[pos:]))

    # Normalize kana anchor chunks to hiragana for exact matching inside reading_hira.
    r_pos = 0
    r_len = len(reading_hira)
    aligned: list[tuple[str, str | None]] = []

    def _drawable(s: str) -> bool:
        if font_path is None or is_drawable_fn is None:
            return True
        return all(is_drawable_fn(font_path, c) for c in s)

    idx = 0
    n_chunks = len(chunks)
    while idx < n_chunks:
        is_k, chunk = chunks[idx]
        if not is_k:
            anchor = _kata_to_hira(chunk)
            found = reading_hira.find(anchor, r_pos)
            if found < 0 or found != r_pos:
                return None
            aligned.append((chunk, None))
            r_pos += len(anchor)
            idx += 1
        else:
            # Find where the next kana anchor starts (or end of reading if last chunk).
            if idx + 1 >= n_chunks:
                rt = reading_hira[r_pos:]
                r_pos = r_len
            else:
                next_anchor = _kata_to_hira(chunks[idx + 1][1])
                search_from = r_pos + 1
                # If this kanji chunk is followed by another anchor further down, prefer exact match.
                found = reading_hira.find(next_anchor, search_from)
                if found < 0:
                    return None
                # Handle repeated single-kana okurigana (e.g. かがやく -> find rightmost when trailing).
                if idx + 2 >= n_chunks and reading_hira.endswith(next_anchor):
                    found = r_len - len(next_anchor)
                if found <= r_pos:
                    return None
                rt = reading_hira[r_pos:found]
                r_pos = found
            if not rt or rt == _kata_to_hira(chunk):
                aligned.append((chunk, None))
            elif _drawable(chunk) and _drawable(rt):
                aligned.append((chunk, rt))
            else:
                aligned.append((chunk, None))
            idx += 1

    if r_pos != r_len:
        return None
    if "".join(t for t, _ in aligned) != surface:
        return None
    return aligned


def parse_aozora_ruby(
    text: str,
    *,
    font_path: str | None = None,
    is_drawable_fn=None,
) -> str:
    """Convert Aozora Bunko ruby (``｜漢字《かんじ》`` / ``漢字《かんじ》``) to ``<ruby>`` tags."""
    if not text or "《" not in text or "<" in text or ">" in text:
        return text

    def _repl(match: re.Match[str]) -> str:
        base = match.group(1)
        rt = _kata_to_hira(match.group(2).strip())
        if not base or not rt or not _PURE_KANA_RE.fullmatch(rt):
            return base
        if (
            font_path is not None
            and is_drawable_fn is not None
            and not all(is_drawable_fn(font_path, c) for c in base + rt)
        ):
            return base
        return f"<ruby>{base}<rt>{rt}</rt></ruby>"

    text = _AOZORA_RUBY_EXPLICIT_RE.sub(_repl, text)
    return _AOZORA_RUBY_KANJI_RE.sub(_repl, text)


def annotate_furigana(
    text: str,
    *,
    font_path: str | None = None,
    is_drawable_fn=None,
    word_prob: float = 1.0,
    merge_compounds: bool = True,
    rng=None,
) -> str:
    """Wrap kanji words in ``text`` with ``<ruby>base<rt>reading</rt></ruby>`` markup.

    Strips okurigana so only kanji spans carry furigana, merges adjacent compound
    noun ruby spans when ``merge_compounds=True``, and skips any annotation whose
    base or reading contains a character unsupported by ``font_path``.
    """
    if not text or "<" in text or ">" in text or not _HAS_KANJI_RE.search(text):
        return text

    if "《" in text:
        return parse_aozora_ruby(text, font_path=font_path, is_drawable_fn=is_drawable_fn)

    tokens = _tokenize_readings(text)
    segments: list[tuple[str, str | None, str]] = []
    for surface, reading_hira, pos1 in tokens:
        if not surface:
            continue
        if not _HAS_KANJI_RE.search(surface):
            segments.append((surface, None, pos1))
            continue
        if rng is not None and word_prob < 1.0 and not _rng_bool(rng, word_prob):
            segments.append((surface, None, pos1))
            continue
        aligned = _align_kanji_ruby(
            surface,
            reading_hira,
            font_path=font_path,
            is_drawable_fn=is_drawable_fn,
        )
        if aligned is None:
            segments.append((surface, None, pos1))
            continue
        for seg_text, seg_rt in aligned:
            segments.append((seg_text, seg_rt, pos1))

    if merge_compounds and len(segments) >= 2:
        merged: list[tuple[str, str | None, str]] = []
        for seg_text, seg_rt, pos1 in segments:
            if (
                merged
                and seg_rt is not None
                and merged[-1][1] is not None
                and (
                    (merged[-1][2] in ("名詞", "接頭辞") and pos1 in ("名詞", "接尾辞"))
                    or (merged[-1][2] == "" and pos1 == "")
                )
                and _KANJI_OR_ITER_RE.fullmatch(merged[-1][0])
                and _KANJI_OR_ITER_RE.fullmatch(seg_text)
            ):
                prev_t, prev_r, _ = merged[-1]
                merged[-1] = (prev_t + seg_text, prev_r + seg_rt, pos1)
            else:
                merged.append((seg_text, seg_rt, pos1))
        segments = merged

    parts = [f"<ruby>{t}<rt>{r}</rt></ruby>" if r is not None else t for t, r, _ in segments]
    return "".join(parts)


def strip_ruby_tags(text: str) -> str:
    """Return base text with ``<ruby>base<rt>reading</rt></ruby>`` reduced to ``base``."""
    return _RUBY_TAG_RE.sub(r"\1", text)


def has_ruby_tags(text: str) -> bool:
    """Return True if ``text`` contains at least one well-formed ``<ruby>base<rt>rt</rt></ruby>`` tag."""
    return bool(_RUBY_TAG_RE.search(text))


def _tokenize_ruby_atoms(annotated: str) -> list[tuple[str, int]]:
    """Split annotated text into atomic ``(piece, base_char_len)`` units never breaking ``<ruby>`` tags."""
    atoms: list[tuple[str, int]] = []
    pos = 0
    for m in _RUBY_TAG_RE.finditer(annotated):
        if m.start() > pos:
            for ch in annotated[pos : m.start()]:
                atoms.append((ch, 1))
        atoms.append((m.group(0), len(m.group(1))))
        pos = m.end()
    if pos < len(annotated):
        for ch in annotated[pos:]:
            atoms.append((ch, 1))
    return atoms


def _wrap_annotated_lines(
    annotated_sentences: list[str],
    *,
    max_chars: int,
    max_lines: int,
) -> list[str]:
    """Wrap already-annotated ``<ruby>`` lines by base-character width without breaking tags."""
    out: list[str] = []
    break_punct = frozenset("。！？!?、，")
    for sent in annotated_sentences:
        atoms = _tokenize_ruby_atoms(sent)
        if not atoms:
            continue
        cur_parts: list[str] = []
        cur_len = 0
        last_punct_idx: int | None = None
        for piece, base_len in atoms:
            if cur_len > 0 and cur_len + base_len > max_chars:
                # Prefer breaking after a recent punctuation mark when reasonable.
                if last_punct_idx is not None and last_punct_idx >= max(1, len(cur_parts) // 2):
                    line_parts = cur_parts[:last_punct_idx]
                    rem_parts = cur_parts[last_punct_idx:]
                    out.append("".join(line_parts))
                    cur_parts = rem_parts
                    cur_len = sum(len(strip_ruby_tags(p)) for p in cur_parts)
                else:
                    out.append("".join(cur_parts))
                    cur_parts = []
                    cur_len = 0
                last_punct_idx = None
                if len(out) >= max_lines:
                    break
            cur_parts.append(piece)
            cur_len += base_len
            if piece in break_punct:
                last_punct_idx = len(cur_parts)
        if len(out) >= max_lines:
            break
        if cur_parts:
            # Avoid leaving a tiny 1-2 char punctuation tail when it fits on the previous line
            if cur_len <= 2 and out and len(strip_ruby_tags(out[-1])) + cur_len <= max_chars + 2:
                out[-1] = out[-1] + "".join(cur_parts)
            else:
                out.append("".join(cur_parts))
        if len(out) >= max_lines:
            break
    return [ln for ln in out if ln]


def build_furigana_sample(
    rng,
    blocks: list[list[str]],
    font_path: str,
    is_drawable_fn,
    *,
    mode: str = "furigana_bubble_v",
) -> tuple[list[str], dict]:
    """Build a Japanese dialogue/narration sample with real ``<ruby>`` furigana.

    Returns ``(ruby_lines, params)`` where ``ruby_lines`` is used both for
    rendering and as ground-truth ``transcription``.
    """
    if not blocks:
        raise ValueError("furigana sample requires corpus blocks")

    src_block = list(blocks[_rng_int(rng, 0, len(blocks))])
    if mode == "furigana_bubble_h":
        vertical = False
        max_chars = _rng_int(rng, 9, 15)
        max_lines = _rng_int(rng, 2, 4)
        draw_bubble = True
        clean_bg = False
        bubble_style = _rng_choice(rng, ("round", "thought", "whisper"), p=[0.70, 0.18, 0.12])
        font_size = _rng_int(rng, 36, 52)
        line_height = _rng_float(rng, 0.18, 0.36)
        stroke_size = 0
        max_size = 768
        irregular = False
    elif mode == "furigana_clean":
        vertical = _rng_bool(rng, 0.72)
        max_chars = _rng_int(rng, 10, 16)
        max_lines = _rng_int(rng, 3, 6)
        draw_bubble = False
        clean_bg = True
        bubble_style = "round"
        font_size = _rng_int(rng, 34, 48)
        line_height = _rng_float(rng, 0.18, 0.38)
        stroke_size = 0
        max_size = 768
        irregular = False
    elif mode == "furigana_flat":
        vertical = _rng_bool(rng, 0.75)
        max_chars = _rng_int(rng, 8, 13)
        max_lines = _rng_int(rng, 2, 4)
        draw_bubble = False
        clean_bg = False
        bubble_style = "round"
        font_size = _rng_int(rng, 40, 54)
        line_height = _rng_float(rng, 0.22, 0.42)
        stroke_size = _rng_choice(rng, (2, 3, 4))
        max_size = 768
        irregular = False
    else:  # furigana_bubble_v
        vertical = True
        max_chars = _rng_int(rng, 8, 14)
        max_lines = _rng_int(rng, 2, 5)
        draw_bubble = True
        clean_bg = False
        bubble_style = _rng_choice(rng, ("round", "thought", "whisper"), p=[0.68, 0.18, 0.14])
        font_size = _rng_int(rng, 36, 52)
        line_height = _rng_float(rng, 0.18, 0.38)
        stroke_size = 0
        max_size = 768
        irregular = _rng_bool(rng, 0.12)

    hi = min(max_lines, len(src_block))
    n_lines = _rng_int(rng, 1, hi + 1) if hi >= 2 else len(src_block)
    start = _rng_int(rng, 0, max(1, len(src_block) - n_lines + 1)) if len(src_block) > n_lines else 0
    raw_plain = [_clean_jp_line(ln) for ln in src_block[start : start + n_lines] if _clean_jp_line(ln)]
    if not raw_plain:
        raise ValueError("empty furigana block")
    for ch in set("".join(raw_plain)):
        if ch not in VOICING_MARKS and not is_drawable_fn(font_path, ch):
            raise ValueError(f"font cannot draw {ch!r}")

    # Annotate full sentences FIRST so morphological readings have complete word context,
    # then wrap strictly on atomic <ruby> / character boundaries.
    word_prob = 1.0 if _rng_bool(rng, 0.55) else _rng_float(rng, 0.65, 0.95)
    annotated_sentences = [
        annotate_furigana(
            ln,
            font_path=font_path,
            is_drawable_fn=is_drawable_fn,
            word_prob=word_prob,
            merge_compounds=True,
            rng=rng,
        )
        for ln in raw_plain
    ]
    ruby_lines = _wrap_annotated_lines(annotated_sentences, max_chars=max_chars, max_lines=max_lines)
    if not ruby_lines or not any(has_ruby_tags(ln) for ln in ruby_lines):
        raise ValueError("furigana sample produced no <ruby> annotations")

    params = {
        "lang": "ja",
        "font_path": font_path,
        "font_size": font_size,
        "vertical": vertical,
        "line_height": line_height,
        "text_color": "black",
        "color_mode": "solid",
        "stroke_size": stroke_size,
        "stroke_color": "white",
        "shadow_size": 0,
        "draw_bubble": draw_bubble,
        "bubble_style": bubble_style,
        "bubble_alpha": _rng_float(rng, 0.78, 1.0) if (draw_bubble and _rng_bool(rng, 0.22)) else 1.0,
        "clean_bg": clean_bg,
        "irregular": irregular,
        "line_scale_min": 0.92,
        "line_scale_max": 1.08,
        "line_shift": 0.25,
        "char_jitter_prob": 0.0,
        "wobble": 0.02,
        "rotate": 0.0,
        "small_kana": False,
        "dialogue_wave": _rng_float(rng, 0.02, 0.06) if (bubble_style == "whisper" and _rng_bool(rng, 0.25)) else 0.0,
        "hard_warp": _rng_bool(rng, 0.20),
        "perspective": _rng_float(rng, 0.03, 0.12) if _rng_bool(rng, 0.20) else False,
        "moire": _rng_bool(rng, 0.08),
        "fold_crease": _rng_bool(rng, 0.08),
        "gutter_shadow": _rng_bool(rng, 0.18),
        "raw_scan_hard": False,
        "trunc_prob": 0.0,
        "fg_occlude_prob": 0.04,
        "no_invert": True,
        "min_effective_font": CLEAN_BG_MIN_EFFECTIVE_FONT,
        "max_size": max_size,
    }
    return ruby_lines, params


# -----------------------------------------------------------------------------
# Sharded HF Parquet pipeline
# -----------------------------------------------------------------------------
_FG_WORKER_STATE: dict = {}


def _fg_worker_init(cfg: dict) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    try:
        cv2.setNumThreads(1)
    except Exception:  # noqa: BLE001, S110
        pass
    if str(cfg["repo_dir"]) not in sys.path:
        sys.path.insert(0, str(cfg["repo_dir"]))
    from manga_ocr_dev.synthetic_data_generator.renderer import Renderer
    from manga_ocr_dev.synthetic_data_generator.utils import get_background_df

    bg_df = get_background_df(Path(cfg["bg_dir"]))
    _FG_WORKER_STATE["cfg"] = cfg
    _FG_WORKER_STATE["renderer"] = Renderer(background_df=bg_df)
    _FG_WORKER_STATE["rng"] = np.random.default_rng(int(cfg["seed"]) + (os.getpid() % 100_000) * 1009)


def _fg_generate_one(task: tuple[int, str]) -> dict | None:
    from manga_ocr_dev.synthetic_data_generator.utils import is_drawable

    idx, kind = task
    cfg = _FG_WORKER_STATE["cfg"]
    renderer = _FG_WORKER_STATE["renderer"]
    rng = _FG_WORKER_STATE["rng"]
    blocks = cfg["blocks"]
    clean_fonts = cfg["clean_fonts"]
    all_fonts = cfg["all_fonts"]

    for _ in range(28):
        try:
            f_pool = clean_fonts if _rng_bool(rng, 0.85) else all_fonts
            font_path = _rng_choice(rng, f_pool)
            lines, params = build_furigana_sample(rng, blocks, font_path, is_drawable, mode=kind)
            img, out_params = renderer.render(lines, override_css_params=params)
            ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg["jpeg_quality"])])
            if not ok:
                continue
            image_id = f"{cfg['split']}_{cfg['run_id']}_{idx:07d}"
            transcription = cfg["join_str"].join(lines).strip()
            if not transcription or not has_ruby_tags(transcription):
                continue
            return {
                "image": {"bytes": enc.tobytes(), "path": f"{image_id}.jpg"},
                "image_id": image_id,
                "transcription": transcription,
                "language": "ja",
                "vertical": bool(out_params.get("vertical", False)),
                "source": kind,
            }
        except Exception:  # noqa: BLE001, S112
            continue
    return None


def run_furigana_pipeline(
    *,
    edgecase_mode: str = "all",
    repo_dir: Path,
    resolved_fonts_root: Path,
    resolved_bg_dir: Path,
    cache_lines_dir: Path,
    out_path: Path,
    hf_dataset: str,
    hf_token: str | None,
    split: str = "japanese_furigana",
    run_id: str,
    n_images: int = 50_000,
    rows_per_shard: int = 20_000,
    workers: int = 8,
    seed: int = 0,
    jpeg_quality: int = 95,
    lines_path: str = "",
    resume: bool = True,
    override_previous: bool = False,
    override_scope: str = "split",
    delete_patterns: list[str] | tuple[str, ...] | str | None = None,
    preview_n: int = 8,
    skip_preview: bool = False,
    preview_only: bool = False,
    push_to_hub: bool = True,
    update_card: bool = True,
    dry_run_card: bool = False,
    commit_fn=None,
    run_script_fn=None,
) -> dict:
    """Generate and optionally upload the ``japanese_furigana`` HF parquet split."""
    import multiprocessing as mp

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi
    from tqdm import tqdm

    mode = (edgecase_mode or "all").strip().lower()
    if mode in ("", "all"):
        fixed_mode = None
    elif mode in FURIGANA_MODE_ALIASES:
        fixed_mode = FURIGANA_MODE_ALIASES[mode]
    else:
        valid = ", ".join(("all", *FURIGANA_MODES))
        raise ValueError(f"Unknown furigana mode={edgecase_mode!r}. Use {valid}.")

    blocks, _, _, _ = load_ja_corpora(cache_lines_dir, lines_path=lines_path, commit_fn=commit_fn)
    if not blocks:
        raise RuntimeError("No Japanese corpus blocks loaded for furigana split.")
    all_fonts, clean_fonts, _ = categorize_ja_fonts(resolved_fonts_root)
    print(
        f"Furigana pipeline: mode={mode}, split={split}, n_images={n_images:,}, "
        f"workers={workers}, fonts(all={len(all_fonts)}, clean={len(clean_fonts)}), "
        f"corpus_blocks={len(blocks):,}"
    )

    worker_cfg = {
        "repo_dir": str(repo_dir),
        "bg_dir": str(resolved_bg_dir),
        "blocks": blocks,
        "all_fonts": all_fonts,
        "clean_fonts": clean_fonts,
        "seed": seed,
        "jpeg_quality": jpeg_quality,
        "join_str": "",
        "run_id": run_id,
        "split": split,
    }

    mix_weights = (
        ("furigana_bubble_v", 0.55),
        ("furigana_bubble_h", 0.20),
        ("furigana_clean", 0.15),
        ("furigana_flat", 0.10),
    )
    cum_slots: list[tuple[int, str]] = []
    acc = 0.0
    for k_name, w in mix_weights:
        acc += w
        cum_slots.append((round(acc * 1000), k_name))

    def _kind_for(i: int) -> str:
        if fixed_mode is not None:
            return fixed_mode
        slot = i % 1000
        for cut, k_name in cum_slots:
            if slot < cut:
                return k_name
        return "furigana_bubble_v"

    preview_bytes = None
    preview_filename = None
    if preview_only or not skip_preview:
        _fg_worker_init(worker_cfg)
        prev_recs = []
        for i in range(max(2, preview_n)):
            kind = fixed_mode if fixed_mode is not None else FURIGANA_MODES[i % len(FURIGANA_MODES)]
            rec = _fg_generate_one((i, kind))
            if rec is not None:
                prev_recs.append(rec)
                print(f"  [preview {i}] {rec['source']}: {rec['transcription']!r}")
        preview_png = out_path / f"preview-{run_id}.png"
        preview_bytes = _make_preview_png(prev_recs, preview_png)
        if preview_bytes is not None:
            preview_filename = preview_png.name
    if preview_only:
        return {
            "run_id": run_id,
            "split": split,
            "language": "ja",
            "edgecase_mode": mode,
            "preview_only": True,
            "preview_filename": preview_filename,
            "preview_bytes": preview_bytes,
        }

    data_dir = out_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    n_shards = (n_images + rows_per_shard - 1) // rows_per_shard

    def _run_shard_loop(map_fn, imap_fn) -> None:
        for shard_idx in range(n_shards):
            shard_path = data_dir / f"{split}-append-{run_id}-{shard_idx:05d}.parquet"
            start_i = shard_idx * rows_per_shard
            target_n = min(rows_per_shard, n_images - start_i)
            if resume and shard_path.is_file():
                try:
                    existing = pq.ParquetFile(shard_path).metadata.num_rows
                    if existing >= target_n:
                        print(f"Resuming: skipping existing shard {shard_path.name} ({existing:,} rows)")
                        continue
                except Exception:  # noqa: BLE001, S110
                    pass

            tasks = [(start_i + k, _kind_for(start_i + k)) for k in range(target_n)]
            rows = []
            for rec in tqdm(
                imap_fn(tasks),
                total=len(tasks),
                desc=f"Furigana Shard {shard_idx + 1}/{n_shards}",
                unit="img",
            ):
                if rec is not None:
                    rows.append(rec)

            extra_i = n_images + shard_idx * 10_000
            max_retries = max(64, target_n * 4)
            attempts = 0
            while len(rows) < target_n and attempts < max_retries:
                need = target_n - len(rows)
                retry_tasks = [(extra_i + k, _kind_for(extra_i + k)) for k in range(need)]
                extra_i += need
                attempts += need
                for rec in map_fn(retry_tasks):
                    if rec is not None:
                        rows.append(rec)
                        if len(rows) >= target_n:
                            break

            if not rows:
                raise RuntimeError(
                    f"Furigana shard {shard_idx + 1}/{n_shards} generated 0 samples after {attempts} retries."
                )
            rows.sort(key=lambda r: r["image_id"])
            _write_hf_parquet_shard(rows, shard_path)
            print(f"Wrote {shard_path.name}: {len(rows):,} rows ({shard_path.stat().st_size / 1e6:.1f} MB)")
            if commit_fn is not None:
                commit_fn()

    if max(1, workers) <= 1:
        _fg_worker_init(worker_cfg)
        _run_shard_loop(
            lambda ts: [_fg_generate_one(t) for t in ts],
            lambda ts: (_fg_generate_one(t) for t in ts),
        )
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=max(1, workers), initializer=_fg_worker_init, initargs=(worker_cfg,)) as pool:
            _run_shard_loop(
                lambda ts: pool.map(_fg_generate_one, ts),
                lambda ts: pool.imap_unordered(_fg_generate_one, ts, chunksize=32),
            )

    shards = sorted(data_dir.glob(f"{split}-append-{run_id}-*.parquet"))
    total_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in shards)
    total_size_mb = sum(p.stat().st_size for p in shards) / 1e6
    print(f"Validated {len(shards)} furigana shard(s): {total_rows:,} rows, {total_size_mb:.1f} MB total.")

    rows_to_add = 0
    if not push_to_hub:
        print(f"push_to_hub is False. Local shards kept at {data_dir}")
    else:
        if not hf_token:
            raise RuntimeError("push_to_hub is True but HF_TOKEN is missing.")
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=hf_dataset, repo_type="dataset", private=True, exist_ok=True)
        remote_files = set(api.list_repo_files(hf_dataset, repo_type="dataset"))
        resolved_deletes = None
        if delete_patterns:
            raw_dp = [delete_patterns] if isinstance(delete_patterns, str) else list(delete_patterns)
            resolved_deletes = []
            for entry in raw_dp:
                for part in str(entry).split(","):
                    clean = part.strip().replace("\\", "/").lstrip("/")
                    if clean.startswith("data/"):
                        clean = clean[5:]
                    if clean and clean not in resolved_deletes:
                        resolved_deletes.append(clean)
            resolved_deletes = resolved_deletes or None
        if resolved_deletes:
            delete_patterns_arg = resolved_deletes
            new_shards = shards
        elif override_previous:
            # delete_patterns in upload_folder is relative to path_in_repo ("data")
            delete_patterns_arg = (
                f"{split}-append-*.parquet"
                if override_scope == "split"
                else f"{split}-append-{run_id}-*.parquet"
            )
            new_shards = shards
        else:
            delete_patterns_arg = None
            new_shards = [p for p in shards if f"data/{p.name}" not in remote_files]
        rows_to_add = sum(pq.ParquetFile(p).metadata.num_rows for p in new_shards)
        if new_shards:
            print(f"Uploading {len(new_shards)} furigana shard(s) ({rows_to_add:,} rows) to {hf_dataset}...")
            api.upload_folder(
                repo_id=hf_dataset,
                repo_type="dataset",
                folder_path=str(data_dir),
                path_in_repo="data",
                allow_patterns=[p.name for p in new_shards],
                delete_patterns=delete_patterns_arg,
                commit_message=f"Add {rows_to_add:,} Japanese furigana synthetic crops ({split}, {mode})",
            )

    if (
        push_to_hub
        and update_card
        and run_script_fn is not None
        and (rows_to_add or (override_previous and override_scope == "split"))
    ):
        card_script = repo_dir / "tools" / "append_hayai_synth.py"
        card_is_full = bool(override_previous and override_scope == "split" and not delete_patterns)
        card_flag = "--set" if card_is_full else "--add"
        card_val = total_rows if card_is_full else rows_to_add
        card_cmd = ["update-card", "--repo-id", hf_dataset, card_flag, f"{split}={card_val}", "--token", hf_token]
        if dry_run_card:
            card_cmd.append("--dry-run")
        try:
            run_script_fn(card_script, card_cmd)
        except Exception as e:  # noqa: BLE001
            print(f"Dataset card update notice: {e}")

    if shards:
        sample_row = pq.read_table(shards[0]).to_pylist()[0]
        print("Sample Furigana Shard Record:")
        print(f"  image_id:      {sample_row['image_id']}")
        print(f"  transcription: {sample_row['transcription']!r}")
        print(f"  language:      {sample_row['language']}")
        print(f"  vertical:      {sample_row['vertical']}")
        print(f"  source:        {sample_row['source']}")
        print(f"  image bytes:   {len(sample_row['image']['bytes'])} bytes")

    return {
        "run_id": run_id,
        "split": split,
        "language": "ja",
        "edgecase_mode": mode,
        "shards_generated": len(shards),
        "total_rows": total_rows,
        "rows_uploaded": rows_to_add,
        "total_size_mb": round(total_size_mb, 2),
        "preview_filename": preview_filename,
        "preview_bytes": preview_bytes,
    }
