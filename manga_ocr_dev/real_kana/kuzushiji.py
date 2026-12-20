"""Build a real-kana bank directly from the CODH Kuzushiji datasets.

This is the fast path around the harvest -> segment -> clean -> verify
pipeline: both datasets already ship tightly cropped, labelled handwritten
characters, so no detection or recognition stage is needed.

* **Kuzushiji-49** (``kuzushiji``) -- 28x28 grayscale hiragana crops in NumPy
  format (train + test), bright ink on a black background.  The pixel values
  therefore *are* the alpha mask.  Only kana labels enter the bank; the
  iteration mark ``ゝ`` is dropped.  Kuzushiji-49 has no katakana and no small
  kana -- :class:`KanaBank` derives missing small kana from full-size glyphs.
* **Kuzushiji-Kanji** (``kuzushiji-kanji``) -- ``kkanji.tar`` holding 64x64
  grayscale PNGs under ``kkanji2/U+XXXX/<hash>.png`` (the folder name is the
  Unicode codepoint).  The renderer bank replaces kana only, so kanji glyphs
  are written to a parallel ``kanji_glyphs/<kanji>/`` tree (ready for a future
  kanji bank) instead of ``glyphs/``; any kana-coded folders in the tar do go
  into the kana bank.  With ``kanji_per_label=0`` the tar is still downloaded
  and scanned, but no kanji PNGs are written.

Downloads are atomic (``.part`` file, then replace) and skipped when a valid
copy is already cached.  The datasets are CC BY-SA 4.0 ("KMNIST Dataset",
created by CODH, adapted from the Kuzushiji Dataset by NIJL and others):
<https://github.com/rois-codh/kmnist>.
"""

from __future__ import annotations

import csv
import io
import logging
import os
import re
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from manga_ocr_dev.real_kana.bank import build_manifest
from manga_ocr_dev.real_kana.config import KanaConfig, ensure_bank_dirs
from manga_ocr_dev.real_kana.utils import (
    alpha_bbox,
    atomic_write_json,
    mask_to_rgba,
    normalize_kana_label,
    read_json,
    sha256_file,
)

log = logging.getLogger(__name__)

KUZUSHIJI_BASE_URL = os.environ.get(
    "KUZUSHIJI_BASE_URL", "https://codh.rois.ac.jp/kmnist/dataset"
).rstrip("/")
K49_TRAIN_IMGS = "k49-train-imgs.npz"
K49_TRAIN_LABELS = "k49-train-labels.npz"
K49_TEST_IMGS = "k49-test-imgs.npz"
K49_TEST_LABELS = "k49-test-labels.npz"
K49_CLASSMAP = "k49_classmap.csv"
KANJI_TAR = "kkanji.tar"
K49_FILES = (K49_TRAIN_IMGS, K49_TRAIN_LABELS, K49_TEST_IMGS, K49_TEST_LABELS, K49_CLASSMAP)

BANK_MARKER = "kuzushiji_bank.json"
KANJI_GLYPH_DIR = "kanji_glyphs"
# Iteration marks are punctuation-like, not kana glyphs (see utils.is_kana).
_ITERATION_MARKS = frozenset("ゝゞヽヾ")
_CODEPOINT_DIR = re.compile(r"^U\+([0-9A-Fa-f]{4,6})$")

DEFAULT_PER_LABEL = 200


# ---------------------------------------------------------------------------
# Downloading / cache validation
# ---------------------------------------------------------------------------


def _download(url: str, dest: Path, *, retries: int = 3, timeout: float = 300.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            log.info("downloading %s -> %s (attempt %d/%d)", url, dest, attempt, retries)
            request = urllib.request.Request(url, headers={"User-Agent": "manga-ocr-better-synth"})
            with urllib.request.urlopen(request, timeout=timeout) as response, open(part, "wb") as fh:
                shutil.copyfileobj(response, fh, length=1 << 20)
            os.replace(part, dest)
            return dest
        except Exception as exc:  # noqa: BLE001 - retry any transient failure
            last_exc = exc
            log.warning("download of %s failed (attempt %d/%d): %s", url, attempt, retries, exc)
            part.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"failed to download {url} after {retries} attempts") from last_exc


def _npz_ok(path: Path) -> bool:
    try:
        with np.load(path) as data:
            return len(data.files) > 0
    except Exception:  # noqa: BLE001 - any unreadable archive counts as missing
        return False


def _tar_ok(path: Path) -> bool:
    try:
        return tarfile.is_tarfile(path)
    except (OSError, tarfile.TarError):
        return False


def _file_ok(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    if path.suffix == ".npz":
        return _npz_ok(path)
    if path.suffix == ".tar":
        return _tar_ok(path)
    return True


def ensure_kuzushiji_datasets(
    cache_dir: str | Path,
    *,
    include_test: bool = True,
    include_kanji: bool = True,
    base_url: str = KUZUSHIJI_BASE_URL,
) -> dict[str, Path]:
    """Download (once) the Kuzushiji-49 files and, optionally, ``kkanji.tar``.

    Existing valid files are reused.  Returns ``{filename: path}`` for every
    requested file.
    """
    cache_dir = Path(cache_dir).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)
    wanted = [K49_TRAIN_IMGS, K49_TRAIN_LABELS, K49_CLASSMAP]
    if include_test:
        wanted += [K49_TEST_IMGS, K49_TEST_LABELS]
    out: dict[str, Path] = {}
    for name in wanted:
        dest = cache_dir / name
        if not _file_ok(dest):
            _download(f"{base_url}/k49/{name}", dest)
        out[name] = dest
    if include_kanji:
        dest = cache_dir / KANJI_TAR
        if not _file_ok(dest):
            _download(f"{base_url}/kkanji/{KANJI_TAR}", dest)
        out[KANJI_TAR] = dest
    return out


# ---------------------------------------------------------------------------
# Glyph conversion
# ---------------------------------------------------------------------------


def _read_classmap(path: Path) -> dict[int, str]:
    """Map Kuzushiji-49 label indices to characters (``index,codepoint,char``)."""
    mapping: dict[int, str] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                index = int(row["index"])
            except (KeyError, TypeError, ValueError):
                continue
            char = (row.get("char") or "").strip()
            if len(char) != 1:
                codepoint = (row.get("codepoint") or "").strip()
                match = re.fullmatch(r"U\+([0-9A-Fa-f]{4,6})", codepoint)
                if not match:
                    continue
                char = chr(int(match.group(1), 16))
            mapping[index] = char
    if not mapping:
        raise ValueError(f"no label mappings parsed from classmap {path}")
    return mapping


def _load_npz_array(path: Path) -> np.ndarray:
    with np.load(path) as data:
        if not data.files:
            raise ValueError(f"empty npz archive: {path}")
        return np.asarray(data[data.files[0]])


def _border_median(gray: np.ndarray) -> float:
    border = np.concatenate(
        [gray[0, :].ravel(), gray[-1, :].ravel(), gray[:, 0].ravel(), gray[:, -1].ravel()]
    )
    return float(np.median(border))


def _to_alpha(gray: np.ndarray, *, ink_is_bright: bool) -> np.ndarray:
    arr = np.asarray(gray, dtype=np.uint8)
    return arr if ink_is_bright else (255 - arr).astype(np.uint8)


def _batch_ink_is_bright(images: np.ndarray, *, sample: int = 512) -> bool:
    """Kuzushiji-49 is bright-on-black; verify from the borders instead of assuming."""
    if len(images) == 0:
        return True
    sample_arr = images[:sample]
    border = np.concatenate(
        [
            sample_arr[:, 0, :].ravel(),
            sample_arr[:, -1, :].ravel(),
            sample_arr[:, :, 0].ravel(),
            sample_arr[:, :, -1].ravel(),
        ]
    )
    return float(np.median(border)) < 128


def _save_glyph(alpha: np.ndarray, out_path: Path) -> bool:
    """Trim *alpha* to its ink bounding box and save it as a black RGBA PNG."""
    bbox = alpha_bbox(alpha, 4)
    if bbox is None:
        return False
    x0, y0, x1, y1 = bbox
    x0, y0 = max(0, x0 - 1), max(0, y0 - 1)
    x1, y1 = min(alpha.shape[1], x1 + 1), min(alpha.shape[0], y1 + 1)
    ink = alpha[y0:y1, x0:x1]
    if ink.size == 0 or int((ink > 4).sum()) < 4:
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mask_to_rgba(ink, (0, 0, 0)).save(out_path, format="PNG")
    return True


def _pick_evenly(indices: list[int], cap: int) -> list[int]:
    """Deterministically pick up to *cap* indices spread over the whole list."""
    if cap <= 0 or len(indices) <= cap:
        return list(indices)
    positions = np.unique(np.round(np.linspace(0, len(indices) - 1, cap)).astype(int))
    return [indices[int(p)] for p in positions]


def _kana_label(char: str) -> str | None:
    if char in _ITERATION_MARKS:
        return None
    return normalize_kana_label(char)


def _codepoint_char(member_name: str) -> str | None:
    """``kkanji2/U+5B87/<hash>.png`` -> ``字`` (parent folder is the codepoint)."""
    parts = [p for p in member_name.split("/") if p]
    for part in parts[:-1]:
        match = _CODEPOINT_DIR.match(part)
        if match:
            return chr(int(match.group(1), 16))
    # Fall back to a bare codepoint filename stem.
    stem = Path(parts[-1]).stem if parts else ""
    match = _CODEPOINT_DIR.match(stem)
    return chr(int(match.group(1), 16)) if match else None


# ---------------------------------------------------------------------------
# Bank building
# ---------------------------------------------------------------------------


def build_kuzushiji_bank(
    cache_dir: str | Path,
    bank_root: str | Path,
    *,
    per_label: int = DEFAULT_PER_LABEL,
    include_test: bool = True,
    include_kanji: bool = True,
    kanji_per_label: int = 0,
    cfg: KanaConfig | None = None,
) -> dict[str, Any]:
    """Convert the cached Kuzushiji datasets into a ``KanaBank`` directory.

    *per_label* caps glyphs per kana label (``<= 0`` means unlimited); picks
    are spread evenly over each label's examples.  *kanji_per_label* does the
    same for the parallel ``kanji_glyphs/`` tree (0 = fetch/scan the tar but
    write no kanji glyphs).  Returns the marker dict also written to
    ``<bank_root>/kuzushiji_bank.json``.
    """
    cache_dir = Path(cache_dir).expanduser()
    bank_root = Path(bank_root).expanduser()
    cfg = cfg or KanaConfig(root=bank_root)

    needed = [K49_TRAIN_IMGS, K49_TRAIN_LABELS, K49_CLASSMAP]
    if include_test:
        needed += [K49_TEST_IMGS, K49_TEST_LABELS]
    if include_kanji:
        needed.append(KANJI_TAR)
    missing = [name for name in needed if not (cache_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Kuzushiji dataset file(s) missing from {cache_dir}: {', '.join(missing)}; "
            "call ensure_kuzushiji_datasets() first"
        )

    paths = ensure_bank_dirs(bank_root)
    for directory in (paths["glyphs"], bank_root / KANJI_GLYPH_DIR):
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {"k49_written": 0, "k49_skipped_empty": 0, "kanji_written": 0, "tar_kana_written": 0}
    per_label_counts: dict[str, int] = {}

    # ---- Kuzushiji-49 -> glyphs/<kana>/ -----------------------------------
    classmap = _read_classmap(cache_dir / K49_CLASSMAP)
    splits = [("train", K49_TRAIN_IMGS, K49_TRAIN_LABELS)]
    if include_test:
        splits.append(("test", K49_TEST_IMGS, K49_TEST_LABELS))
    # (label, split, index_in_split) for every usable row, in dataset order.
    rows: list[tuple[str, str, int]] = []
    arrays: dict[str, np.ndarray] = {}
    for split, imgs_name, labels_name in splits:
        images = _load_npz_array(cache_dir / imgs_name)
        labels = _load_npz_array(cache_dir / labels_name)
        if images.ndim != 3 or len(images) != len(labels):
            raise ValueError(f"{imgs_name}/{labels_name} shape mismatch: {images.shape} vs {labels.shape}")
        arrays[split] = images
        for pos, raw in enumerate(labels):
            char = classmap.get(int(raw))
            label = _kana_label(char) if char else None
            if label is not None:
                rows.append((label, split, pos))

    by_label: dict[str, list[tuple[str, str, int]]] = {}
    for row in rows:
        by_label.setdefault(row[0], []).append(row)
    bright = {split: _batch_ink_is_bright(arr) for split, arr in arrays.items()}
    for label, label_rows in sorted(by_label.items()):
        picked = _pick_evenly(list(range(len(label_rows))), per_label)
        for pick in picked:
            _, split, pos = label_rows[pick]
            alpha = _to_alpha(arrays[split][pos], ink_is_bright=bright[split])
            out = paths["glyphs"] / label / f"k49-{split}-{pos:06d}.png"
            if _save_glyph(alpha, out):
                counts["k49_written"] += 1
                per_label_counts[label] = per_label_counts.get(label, 0) + 1
            else:
                counts["k49_skipped_empty"] += 1

    # ---- Kuzushiji-Kanji tar -> glyphs/<kana>/ + kanji_glyphs/<kanji>/ -----
    if include_kanji:
        tar_path = cache_dir / KANJI_TAR
        with tarfile.open(tar_path, "r:*") as tar:
            for member in tar.getmembers():
                if not member.isfile() or not member.name.lower().endswith(".png"):
                    continue
                char = _codepoint_char(member.name)
                if char is None:
                    continue
                label = _kana_label(char)
                if label is not None:
                    if per_label > 0 and per_label_counts.get(label, 0) >= per_label:
                        continue
                    dest_dir, bucket = paths["glyphs"] / label, "tar_kana_written"
                elif kanji_per_label > 0:
                    if per_label_counts.get(char, 0) >= kanji_per_label:
                        continue
                    dest_dir, bucket = bank_root / KANJI_GLYPH_DIR / char, "kanji_written"
                else:
                    continue
                extracted = tar.extractfile(member)
                if extracted is None:
                    continue
                with Image.open(io.BytesIO(extracted.read())) as source:
                    gray = np.asarray(source.convert("L"))
                alpha = _to_alpha(gray, ink_is_bright=_border_median(gray) < 128)
                stem = Path(member.name).stem
                if _save_glyph(alpha, dest_dir / f"kkanji-{stem}.png"):
                    counts[bucket] += 1
                    key = label if label is not None else char
                    per_label_counts[key] = per_label_counts.get(key, 0) + 1

    manifest_rows = build_manifest(bank_root, cfg)
    if not manifest_rows:
        raise RuntimeError(f"no kana glyphs built from Kuzushiji datasets in {cache_dir}")

    sources = {
        name: sha256_file(cache_dir / name) for name in ([K49_TRAIN_IMGS, K49_TRAIN_LABELS, K49_CLASSMAP] + ([K49_TEST_IMGS, K49_TEST_LABELS] if include_test else []) + ([KANJI_TAR] if include_kanji else []))
    }
    marker: dict[str, Any] = {
        "per_label": int(per_label),
        "include_test": bool(include_test),
        "include_kanji": bool(include_kanji),
        "kanji_per_label": int(kanji_per_label),
        "sources": sources,
        "counts": counts,
        "manifest_rows": len(manifest_rows),
        "labels": len({str(row["label"]) for row in manifest_rows}),
        "dataset": "KMNIST Dataset (CODH), CC BY-SA 4.0",
        "base_url": KUZUSHIJI_BASE_URL,
    }
    atomic_write_json(bank_root / BANK_MARKER, marker)
    log.info("kuzushiji bank built at %s: %s", bank_root, marker["counts"])
    return marker


def bank_is_current(
    bank_root: str | Path,
    *,
    per_label: int = DEFAULT_PER_LABEL,
    include_test: bool = True,
    include_kanji: bool = True,
    kanji_per_label: int = 0,
    cache_dir: str | Path | None = None,
) -> bool:
    """True when *bank_root* holds a Kuzushiji bank built with these parameters.

    With *cache_dir*, the cached dataset files are also checked against the
    sha256 recorded in the marker, so a replaced/corrupt download rebuilds.
    """
    bank_root = Path(bank_root).expanduser()
    if not (bank_root / "manifest.jsonl").is_file():
        return False
    marker = read_json(bank_root / BANK_MARKER, default=None)
    if not isinstance(marker, dict):
        return False
    expected = {
        "per_label": int(per_label),
        "include_test": bool(include_test),
        "include_kanji": bool(include_kanji),
        "kanji_per_label": int(kanji_per_label),
    }
    if any(marker.get(k) != v for k, v in expected.items()):
        return False
    if cache_dir is not None:
        cache_dir = Path(cache_dir).expanduser()
        for name, digest in (marker.get("sources") or {}).items():
            path = cache_dir / name
            if not path.is_file() or sha256_file(path) != digest:
                return False
    return True


def load_bank_marker(bank_root: str | Path) -> dict[str, Any] | None:
    marker = read_json(Path(bank_root).expanduser() / BANK_MARKER, default=None)
    return marker if isinstance(marker, dict) else None


def marker_fingerprint(bank_root: str | Path) -> str:
    """Stable fingerprint of the marker file, for staged-copy invalidation."""
    path = Path(bank_root).expanduser() / BANK_MARKER
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return ""
    return sha256_file(path) if text else ""
