# Installation

## Requirements

- Python `>=3.9` (`pyproject.toml`)
- OS: Linux (tested). No browser, no Rust toolchain, no temp-file pipeline.

## Core dependencies (`pyproject.toml`)

| Package | Use |
|---|---|
| `pillow>=9.0.0` | glyph rasterization, text layer compositing |
| `opencv-python>=4.5.0` | BGR I/O, blending, bubble shapes, geometric warps, scan artifacts |
| `numpy>=1.20.0` | image arrays, RNG |
| `fonttools>=4.30.0` | cmap coverage without rasterizing |
| `datasets>=2.0.0` | streaming dialogue/novel corpora |
| `pandas>=1.3.0` | `lines/*.csv`, `meta/*.csv`, manifests |
| `budoux>=0.1.0` | Japanese/Chinese word-break for line wrapping |
| `fire>=0.4.0` | CLIs for `process_*`, `run_generate`, `synth_samples/generate.py` |
| `tqdm>=4.60.0` | progress + `process_map` multiprocessing |

Dev extras (`pip install -e ".[dev]"`): `pytest>=7.0.0`, `ruff>=0.4.0`.

Optional extras for the real handwritten-kana bank ([`real-kana.md`](real-kana.md)):

| Extra | Packages | Use |
|---|---|---|
| `kana` | `google-genai`, `openai`, `requests` | optional verifier / handwriting classifier |
| `scoring` | `torch`, `torchvision`, `transformers`, `scikit-learn` | frozen DINOv2 + head or distilled CNN |

```bash
pip install -e ".[dev]"
pip install -e ".[kana,scoring]"   # optional real-kana pipeline
```

System Japanese font for renderer tests (tests skip without it):

```bash
# Debian/Ubuntu
sudo apt-get install -y fonts-noto-cjk
# On Debian/Ubuntu, NotoSansCJK-Regular.ttc installs under /usr/share/fonts/opentype/noto/
ls /usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc || \
  (sudo mkdir -p /usr/share/fonts/noto-cjk && \
   sudo ln -sf /usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc /usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc)
```

## Verify

```bash
pytest tests/ -q
ruff check .
python synth_samples/generate.py   # regenerates 32 seeded showcase PNGs
```
