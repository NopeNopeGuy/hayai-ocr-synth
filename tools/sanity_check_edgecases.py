"""Manual sanity checks for the hayai-ocr multilingual edge-case dataset.

Validates, against the live Hugging Face Hub:
1. parquet shard discovery for the ``japanese_edgecases`` split,
2. tokenizer round-trip / UNK behaviour for dakuten and edge-case strings,
3. token length, NaFlex patch budget and aspect-ratio stats of the split.

Requires network access and ``huggingface_hub``/``transformers``/``datasets``.
Ad-hoc script (not part of the pytest suite); tune the config constants below.
"""
import io
import math
import re
import unicodedata
from collections import Counter

import numpy as np
from datasets import Image as HFImage
from datasets import load_dataset
from huggingface_hub import HfApi
from PIL import Image
from transformers import PreTrainedTokenizerFast

# --- Config ---
MODEL_ID = "JustANormalTinkerer/hayai-ocr-v2.7-supernova"
DATASET_ID = "JustANormalTinkerer/hayai-synth-multilingual"
EDGE_SPLIT = "japanese_edgecases"   # parquet prefix / split name
MAX_TEXT_LEN = 128
MAX_SCAN = 5000                     # set to None to scan all 100k (takes ~1-2 min)

# --- Exact functions from train_kaggle_2xt4.py ---
_CJK_CHAR = r"[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\u3000-\u303f]"
_RE_CJK_SPACE = re.compile(f"(?<={_CJK_CHAR})\\s+|\\s+(?={_CJK_CHAR})")
_RE_MULTI_SPACE = re.compile(r"\s+")

def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("~", "〜")
    text = _RE_CJK_SPACE.sub("", text)
    return _RE_MULTI_SPACE.sub(" ", text).strip()

def naflex_target_size(height: int, width: int, max_patches: int, patch_size: int = 16,
                       min_patches: int = 64, max_scale: float = 4.0):
    scale_min, scale_max = 1e-5, max_scale
    while (scale_max - scale_min) >= 1e-5:
        scale = 0.5 * (scale_min + scale_max)
        th = max(patch_size, math.ceil(height * scale / patch_size) * patch_size)
        tw = max(patch_size, math.ceil(width * scale / patch_size) * patch_size)
        if (th // patch_size) * (tw // patch_size) <= max_patches:
            scale_min = scale
        else:
            scale_max = scale
    th = max(patch_size, math.ceil(height * scale_min / patch_size) * patch_size)
    tw = max(patch_size, math.ceil(width * scale_min / patch_size) * patch_size)
    return th, tw, th // patch_size, tw // patch_size

def get_wh(img_obj):
    if isinstance(img_obj, Image.Image):
        return img_obj.size
    if isinstance(img_obj, dict) and img_obj.get("bytes"):
        with Image.open(io.BytesIO(img_obj["bytes"])) as im:
            return im.size
    if isinstance(img_obj, (bytes, bytearray)):
        with Image.open(io.BytesIO(img_obj)) as im:
            return im.size
    return None

def main():
    print(f"=== 1. Parquet File Discovery Check ({DATASET_ID}) ===")
    files = sorted(f for f in HfApi().list_repo_files(DATASET_ID, repo_type="dataset") if f.endswith(".parquet"))
    data_files = [f for f in files if f.startswith("data/")] or files

    old_groups, fixed_groups = Counter(), Counter()
    edge_files = []
    for f in data_files:
        base = f.rsplit("/", 1)[-1]
        old_key = base.split("-", 1)[0].split("_", 1)[0].lower()
        new_key = base.split("-", 1)[0].lower()
        old_groups[old_key] += 1
        fixed_groups[new_key] += 1
        if new_key == EDGE_SPLIT:
            edge_files.append(f)

    print("Old parser (split '_' bug):", dict(old_groups))
    print("Fixed parser (split '-' only):", dict(fixed_groups))
    print(f"Found {len(edge_files)} shards for '{EDGE_SPLIT}': {edge_files[:5]}")
    if not edge_files:
        print(f"[!] No parquet shards matched prefix '{EDGE_SPLIT}-'. Check exact filenames above.")
        return

    print(f"\n=== 2. Tokenizer Dakuten & Edge-Case Probe ({MODEL_ID}) ===")
    tok = PreTrainedTokenizerFast.from_pretrained(MODEL_ID)
    unk_id = tok.unk_token_id
    probes = [
        "あ゛っ!!", "い゛っ", "う゛ぁ", "え゛っ", "お゛お゛", "ん゛ん゛", "っ゛",
        "あ\u3099", "あ\u309b", "は\u309a", "は\u309c", "ヴヴヴ", "パピプペポ",
        "バビブベボ", "゛゜", "※注：これは作者のコメントです。", "…！？〜",
    ]
    for s in probes:
        norm = normalize_text(s)
        ids = tok.encode(norm, add_special_tokens=False)
        rt = tok.decode(ids, skip_special_tokens=False)
        has_unk = (unk_id is not None) and (unk_id in ids)
        rt_norm = normalize_text(rt)
        status = "OK" if (not has_unk and rt_norm == norm) else "MISMATCH/UNK!"
        print(f"  [{status:13s}] raw={s!r} -> norm={norm!r} -> ids={len(ids):2d} -> rt={rt!r}")

    print(f"\n=== 3. Scanning '{EDGE_SPLIT}' Split (up to {MAX_SCAN or 'ALL'} rows) ===")
    hf_urls = [f"hf://datasets/{DATASET_ID}/{f}" for f in edge_files]
    ds = load_dataset("parquet", data_files={"train": hf_urls}, streaming=True, split="train")
    if ds.column_names and "image" in ds.column_names:
        ds = ds.cast_column("image", HFImage(decode=False))

    tok_lens, patches_512, patches_256, aspects = [], [], [], []
    empty_text, bad_img, unk_count, mismatch_count = 0, 0, 0, 0
    mismatch_examples = []
    unk_chars = Counter()
    n = 0

    for row in ds:
        if MAX_SCAN is not None and n >= MAX_SCAN:
            break
        n += 1
        raw_txt = row.get("transcription") or row.get("text") or ""
        norm = normalize_text(raw_txt)
        if not norm:
            empty_text += 1
            continue

        ids = tok.encode(norm, add_special_tokens=False)
        tok_lens.append(len(ids) + 2)  # +BOS +EOS

        has_unk = (unk_id is not None) and (unk_id in ids)
        rt = normalize_text(tok.decode(ids, skip_special_tokens=True))
        if has_unk:
            unk_count += 1
            for ch in norm:
                if unk_id in tok.encode(ch, add_special_tokens=False):
                    unk_chars[ch] += 1
        if has_unk or rt != norm:
            mismatch_count += 1
            if len(mismatch_examples) < 10:
                mismatch_examples.append((raw_txt, norm, rt, has_unk))

        wh = get_wh(row.get("image") or row.get("file_name"))
        if wh is None or wh[0] <= 0 or wh[1] <= 0:
            bad_img += 1
            continue
        w, h = wh
        aspects.append(max(w / h, h / w))
        _, _, nh5, nw5 = naflex_target_size(h, w, max_patches=512)
        _, _, nh2, nw2 = naflex_target_size(h, w, max_patches=256)
        patches_512.append(nh5 * nw5)
        patches_256.append(nh2 * nw2)

    tok_arr = np.array(tok_lens)
    p512_arr = np.array(patches_512)
    asp_arr = np.array(aspects)
    trunc_pct = 100.0 * np.mean(tok_arr > MAX_TEXT_LEN) if len(tok_arr) else 0.0

    print(f"Scanned: {n:,} | Empty text: {empty_text} | Bad img: {bad_img}")
    print(f"Token len (+BOS/EOS): p50={np.percentile(tok_arr, 50):.0f} | p95={np.percentile(tok_arr, 95):.0f} | "
          f"p99={np.percentile(tok_arr, 99):.0f} | max={tok_arr.max()} | >{MAX_TEXT_LEN}: {trunc_pct:.2f}%")
    print(f"NaFlex patches (@512): p50={np.percentile(p512_arr, 50):.0f} | p95={np.percentile(p512_arr, 95):.0f} | "
          f"max={p512_arr.max()} | hitting >=384: {100.0 * np.mean(p512_arr >= 384):.1f}%")
    print(f"Aspect ratio (long/short): p50={np.percentile(asp_arr, 50):.2f} | p95={np.percentile(asp_arr, 95):.2f} | "
          f"max={asp_arr.max():.2f}")
    print(f"Tokenizer issues: UNK rows={unk_count} ({100*unk_count/max(1,n):.2f}%) | "
          f"Round-trip mismatches={mismatch_count} ({100*mismatch_count/max(1,n):.2f}%)")

    if unk_chars:
        print("Top UNK characters:", unk_chars.most_common(20))
    if mismatch_examples:
        print("\nSample round-trip mismatches (raw -> norm -> decoded):")
        for raw, norm, rt, hu in mismatch_examples:
            print(f"  unk={hu} | {raw!r} -> {norm!r} -> {rt!r}")

if __name__ == "__main__":
    main()
