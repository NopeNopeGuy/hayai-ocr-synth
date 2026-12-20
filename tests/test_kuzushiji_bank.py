"""Tests for the Kuzushiji -> real-kana bank builder (no network)."""

from __future__ import annotations

import io
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from manga_ocr_dev.real_kana.bank import KanaBank
from manga_ocr_dev.real_kana.kuzushiji import (
    BANK_MARKER,
    CHARSHAPE_ZIP,
    ETL9G_DIRNAME,
    ETL9G_HEIGHT,
    ETL9G_IMAGE_BYTES,
    ETL9G_IMAGE_OFFSET,
    ETL9G_RECORD_SIZE,
    ETL9G_WIDTH,
    K49_CLASSMAP,
    K49_TRAIN_IMGS,
    KANJI_TAR,
    bank_is_current,
    build_kuzushiji_bank,
    ensure_charshape,
    ensure_etl9g_dir,
    ensure_kuzushiji_datasets,
)

CLASSMAP = "index,codepoint,char\n0,U+3042,あ\n1,U+3044,い\n2,U+309D,ゝ\n"


def _blob(seed: int, size: int = 28, *, invert: bool = False) -> np.ndarray:
    """A small bright-on-black blob whose shape varies with *seed*."""
    arr = np.zeros((size, size), dtype=np.uint8)
    x0 = 4 + seed % 5
    y0 = 5 + seed % 7
    w = 6 + seed % 8
    h = 8 + seed % 6
    arr[y0 : y0 + h, x0 : x0 + w] = 200
    arr[y0 + 2 : y0 + h - 2, x0 + 2 : x0 + w - 2] = 0
    arr[y0 + 3 : y0 + 5, x0 + 1 : x0 + w - 1] = 255
    return (255 - arr) if invert else arr


def _save_split(cache: Path, split: str, labels: list[int], *, invert: bool = False) -> None:
    images = np.stack([_blob(i + len(labels), invert=invert) for i in range(len(labels))])
    np.savez_compressed(cache / f"k49-{split}-imgs.npz", arr_0=images)
    np.savez_compressed(cache / f"k49-{split}-labels.npz", arr_0=np.array(labels, dtype=np.int64))


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def _make_cache(tmp_path: Path, *, invert: bool = False) -> Path:
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / K49_CLASSMAP).write_text(CLASSMAP, encoding="utf-8")
    _save_split(cache, "train", [0, 0, 0, 1, 1, 2], invert=invert)  # 2 = ゝ, must be dropped
    _save_split(cache, "test", [0, 1], invert=invert)
    with tarfile.open(cache / KANJI_TAR, "w") as tar:
        for name, arr in [
            ("kkanji2/U+5B57/aaaa1111.png", _blob(3, size=64)),  # 字
            ("kkanji2/U+5B57/bbbb2222.png", _blob(4, size=64)),
            # Dark-on-white kana folder (う, absent from the fake K49): polarity inverted.
            ("kkanji2/U+3046/cccc3333.png", _blob(5, size=64, invert=True)),
        ]:
            data = _png_bytes(arr)
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return cache


def test_build_kuzushiji_bank(tmp_path):
    cache = _make_cache(tmp_path)
    bank_root = tmp_path / "bank"

    marker = build_kuzushiji_bank(
        cache,
        bank_root,
        per_label=2,
        include_test=True,
        include_kanji=True,
        kanji_per_label=1,
    )

    bank = KanaBank.load(bank_root)
    stats = bank.stats()
    # あ/い: train+test capped to 2 per label; う comes only from the kanji tar.
    # ゝ is excluded. (Missing small kana are derived in memory, not counted real.)
    assert stats["real"] == 5
    assert marker["labels"] == 3
    assert {"あ", "い", "う"} <= set(bank.labels())
    assert marker["counts"]["k49_skipped_empty"] == 0
    assert marker["counts"]["tar_kana_written"] == 1
    assert marker["counts"]["kanji_written"] == 1

    glyphs = sorted((bank_root / "glyphs" / "あ").glob("*.png"))
    assert glyphs
    with Image.open(glyphs[0]) as glyph:
        assert glyph.mode == "RGBA"
        assert glyph.size[0] < 64 and glyph.size[1] < 64  # tightly trimmed

    kanji = list((bank_root / "kanji_glyphs" / "字").glob("*.png"))
    assert len(kanji) == 1

    assert (bank_root / BANK_MARKER).is_file()
    assert bank_is_current(
        bank_root, cache_dir=cache, per_label=2, include_test=True, include_kanji=True, kanji_per_label=1
    )
    assert not bank_is_current(
        bank_root, cache_dir=cache, per_label=3, include_test=True, include_kanji=True, kanji_per_label=1
    )


def test_build_inverts_dark_on_white(tmp_path):
    cache = _make_cache(tmp_path, invert=True)
    bank_root = tmp_path / "bank"
    build_kuzushiji_bank(cache, bank_root, per_label=1, include_test=False, include_kanji=False)

    glyph = next((bank_root / "glyphs" / "あ").glob("*.png"))
    with Image.open(glyph) as image:
        alpha = np.asarray(image.getchannel("A"))
    assert int(alpha.max()) > 200  # ink became bright alpha, not an inverted block


def test_ensure_reuses_valid_cache_without_network(tmp_path, monkeypatch):
    cache = _make_cache(tmp_path)

    def _boom(*args, **kwargs):  # pragma: no cover - must not be called
        raise AssertionError("network download attempted for a valid cache")

    monkeypatch.setattr("manga_ocr_dev.real_kana.kuzushiji._download", _boom)
    out = ensure_kuzushiji_datasets(cache, include_test=True, include_kanji=True)
    assert out[K49_TRAIN_IMGS].is_file()
    assert out[KANJI_TAR].is_file()


def test_build_missing_cache_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing"):
        build_kuzushiji_bank(tmp_path / "nope", tmp_path / "bank", include_kanji=False)


def test_ensure_redownloads_corrupt_file(tmp_path, monkeypatch):
    cache = _make_cache(tmp_path)
    (cache / K49_TRAIN_IMGS).write_bytes(b"not a zip")
    calls = []

    def _fake_download(url, dest, **kwargs):
        calls.append(url)
        dest.write_bytes((cache / "k49-test-imgs.npz").read_bytes())
        return dest

    monkeypatch.setattr("manga_ocr_dev.real_kana.kuzushiji._download", _fake_download)
    ensure_kuzushiji_datasets(cache, include_test=False, include_kanji=False)
    assert calls and calls[0].endswith("/k49/k49-train-imgs.npz")


def _rgb_jpg_bytes(seed: int, size: int = 60) -> bytes:
    """Dark ink blob on light paper (char-shape crop style), as JPEG bytes."""
    arr = np.full((size, size, 3), 235, dtype=np.uint8)
    arr[15 + seed % 10 : 40, 18 : 42] = 30
    arr[20:26, 10:50] = 60
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _make_charshape_zip(cache: Path) -> Path:
    dest = cache / CHARSHAPE_ZIP
    with zipfile.ZipFile(dest, "w") as archive:
        archive.writestr("100000001/100000001_coordinate.csv", "Unicode,Image,X,Y\n")
        # Drag in a page image that must NOT be treated as a glyph crop.
        archive.writestr("100000001/images/page.jpg", _rgb_jpg_bytes(0))
        for i, cp in enumerate(["U+30A2", "U+30A2", "U+3042", "U+6F22"]):  # ア, ア, あ, 漢
            archive.writestr(
                f"100000001/characters/{cp}/{cp}_100000001_00001_1_X{i}0_Y{i}0.jpg",
                _rgb_jpg_bytes(i),
            )
    return dest


def test_charshape_adds_katakana(tmp_path):
    cache = _make_cache(tmp_path)
    _make_charshape_zip(cache)
    bank_root = tmp_path / "bank"

    marker = build_kuzushiji_bank(
        cache,
        bank_root,
        per_label=2,
        include_test=False,
        include_kanji=False,
        include_charshape=True,
    )

    bank = KanaBank.load(bank_root)
    assert "ア" in bank.labels()  # katakana only exists via char-shape
    assert marker["counts"]["charshape_written"] == 3  # ア x2 + あ x1; kanji/page skipped
    glyph = next((bank_root / "glyphs" / "ア").glob("charshape-*.png"))
    with Image.open(glyph) as image:
        alpha = np.asarray(image.getchannel("A"))
    assert int(alpha.max()) > 200  # ink became bright alpha...
    assert int(alpha[0, 0]) == 0 and int(alpha[-1, -1]) == 0  # ...with no paper wash
    assert bank_is_current(
        bank_root, cache_dir=cache, per_label=2, include_test=False, include_kanji=False, include_charshape=True
    )


def _etl9g_record(jis_bytes: tuple[int, int], seed: int) -> bytes:
    record = bytearray(ETL9G_RECORD_SIZE)
    record[2], record[3] = jis_bytes
    gray = _blob(seed, size=ETL9G_WIDTH, invert=True)[:ETL9G_HEIGHT, :]  # dark on light
    flat = gray.ravel()
    assert flat.size == ETL9G_WIDTH * ETL9G_HEIGHT
    nibbles = (flat // 17).astype(np.uint8)
    packed = (nibbles[0::2] << 4) | nibbles[1::2]
    assert packed.size == ETL9G_IMAGE_BYTES
    record[ETL9G_IMAGE_OFFSET : ETL9G_IMAGE_OFFSET + ETL9G_IMAGE_BYTES] = packed.tobytes()
    return bytes(record)


def _make_etl9g(cache: Path) -> Path:
    etl_dir = cache / ETL9G_DIRNAME
    etl_dir.mkdir()
    records = [
        _etl9g_record((0xA4, 0xA2), 1),  # あ (EUC-style JIS bytes)
        _etl9g_record((0xA5, 0xA2), 2),  # ア
        _etl9g_record((0xB4, 0xC1), 3),  # 漢: kanji must be skipped
    ]
    (etl_dir / "ETL9G_01").write_bytes(b"".join(records))
    return etl_dir


def test_etl9g_adds_kana_and_skips_kanji(tmp_path):
    cache = _make_cache(tmp_path)
    etl_dir = _make_etl9g(cache)
    assert ensure_etl9g_dir(cache) == etl_dir
    bank_root = tmp_path / "bank"

    marker = build_kuzushiji_bank(
        cache,
        bank_root,
        per_label=2,
        include_test=False,
        include_kanji=False,
        include_etl9g=True,
        etl9g_dir=etl_dir,
    )

    bank = KanaBank.load(bank_root)
    assert "ア" in bank.labels()
    assert marker["counts"]["etl9g_written"] == 2
    glyph = next((bank_root / "glyphs" / "ア").glob("etl9g-*.png"))
    with Image.open(glyph) as image:
        alpha = np.asarray(image.getchannel("A"))
    assert int(alpha.max()) > 200


def test_etl9g_unavailable_is_optional(tmp_path):
    cache = _make_cache(tmp_path)
    assert ensure_etl9g_dir(cache) is None  # registration-gated upstream, nothing cached
    with pytest.raises(FileNotFoundError, match="ETL9G"):
        build_kuzushiji_bank(
            cache,
            tmp_path / "bank",
            include_test=False,
            include_kanji=False,
            include_etl9g=True,
            etl9g_dir=cache / ETL9G_DIRNAME,
        )


def test_ensure_charshape_reuses_valid_zip(tmp_path, monkeypatch):
    cache = _make_cache(tmp_path)
    _make_charshape_zip(cache)

    def _boom(*args, **kwargs):  # pragma: no cover - must not be called
        raise AssertionError("network download attempted for a valid cache")

    monkeypatch.setattr("manga_ocr_dev.real_kana.kuzushiji._download", _boom)
    assert ensure_charshape(cache) == cache / CHARSHAPE_ZIP
