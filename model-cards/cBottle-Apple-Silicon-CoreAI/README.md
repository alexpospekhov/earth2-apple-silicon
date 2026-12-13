---
license: apache-2.0
base_model: nvidia/cbottle
base_model_relation: quantized
pipeline_tag: other
library_name: coreai
language:
  - en
tags:
  - coreai
  - aimodel
  - apple-silicon
  - on-device
  - earth-2
  - climate
  - healpix
  - diffusion
thumbnail: https://huggingface.co/alexpospekhov/cBottle-Apple-Silicon-CoreAI/resolve/main/assets/showcase-cbottle-earth-globe.png
---

# cBottle HEALPix 64 on Apple Silicon (Core AI)

<p align="center">
  <a href="https://github.com/alexpospekhov/earth2-apple-silicon">GitHub Code &amp; Scripts</a> |
  <a href="https://huggingface.co/collections/alexpospekhov/nvidia-earth-2-on-apple-silicon-6b1e413ca5fe652cbde2c5aa">HF Collection</a> |
  <a href="https://huggingface.co/nvidia/cbottle">Base Model</a> |
  <a href="https://huggingface.co/papers/2505.06474">Paper (arXiv:2505.06474)</a>
</p>

Native Apple Core AI conversion of [nvidia/cbottle](https://huggingface.co/nvidia/cbottle), a 148.82M parameter HEALPix level-6 SongUNetHPX64 generative climate model predicting 45 global atmospheric and ocean fields across 12x64x64 spherical faces. Compiled ahead-of-time for Apple Silicon Metal GPU with zero PyTorch or CUDA dependencies at inference time.

<img src="./assets/showcase-cbottle-earth-globe.png" alt="Live cBottle 18-step Planet Earth 3D TCWV globe, OLR cloud tops, and global 2 m temperature generated on Apple M3 Max Core AI GPU from real AMIP SST" />

<img class="block dark:hidden" src="./assets/chart-placement-overview-light.svg" alt="12-Model Apple Silicon placement, latency, and FP64 parity overview" />
<img class="hidden dark:block" src="./assets/chart-placement-overview-dark.svg" alt="12-Model Apple Silicon placement, latency, and FP64 parity overview" />

## What changed during porting

1. Replaced the custom CUDA and C++ HEALPix spherical padding extension with an exact two-gather geodesic halo padding graph over all 12 HEALPix faces, matching earth2grid with 0 mismatches across 71,232 halo indices.
2. Replaced per-face GroupNorm (which normalized each face independently along the batch axis) with global 12-face GroupNorm (`[1, C, 12, H*W]`), raising real AMIP ocean SST correlation from 0.887 to 0.9850 with 1.99 C MAE over a full 18-step EDM Earth generation in 25.1 s on M3 Max GPU.
3. Compiled both FP16 and FP32 variants with coreai-build 3610.5.4 targeting macOS 27.3 and M3 Max h15c GPU specialization.

## Measured benchmarks on M3 Max

Recorded synchronously on Apple M3 Max (40-core GPU, 48 GB unified memory, macOS 27.3 RC) for one single-step (`N=1`) 12-face denoising pass from 12x78x64x64 to 12x45x64x64 across 2,211,840 output values after the global 12-face GroupNorm rebuild, verified in float64 against PyTorch FP32.

| Variant | Size (MB) | 1-step N=1 (ms) | FP64 cosine | SNR (dB) |
| --- | ---: | ---: | ---: | ---: |
| Core AI GPU FP16 | 298.5 | 794.4 | 0.999999 | 55.93 |
| Core AI GPU FP32 | 595.8 | 488.9 | 1.000000 | 113.46 |

On a single pass, FP16 carries extra global-norm cast overhead relative to FP32; a complete 18-step 2nd-order Heun EDM Planet Earth generation (35 NFEs plus host scheduling) finishes in 25.06 s in FP16 on M3 Max GPU, recovering 0.9850 ocean Pearson correlation vs AMIP SST, 34.6 C Sahara highs, and -37.6 C Antarctica lows.

## Quickstart

```zsh
hf download alexpospekhov/cBottle-Apple-Silicon-CoreAI --local-dir ./cBottle-Apple-Silicon-CoreAI
cd ./cBottle-Apple-Silicon-CoreAI
shasum -a 256 -c SHA256SUMS
```

```python
import asyncio, numpy as np
from coreai.runtime import AIModel, NDArray, SpecializationOptions, ComputeUnitKind

async def run():
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.gpu())
    model = await AIModel.load("cbottle_hpx64_fp16_gpu.h15c.aimodelc", specialization_options=opts)
    fn = model.load_function("main")
    out = await fn({
        "hpx_state": NDArray(np.zeros((12, 78, 64, 64), dtype=np.float16)),
        "noise_emb": NDArray(np.zeros((1, 192), dtype=np.float16)),
    })
    print(out["hpx_pred"].numpy().shape)

asyncio.run(run())
```

Run with `USE_OS_COREAI=1` on M3 Max (h15c, macOS 27.3+) and `coreai-core` 1.0.0. Standalone runners, benchmarks, and sibling ports live in [earth2-apple-silicon](https://github.com/alexpospekhov/earth2-apple-silicon).

## Limitations and what failed

- Apple Neural Engine compilation produces a 461.6 MB bundle, but loading fails at runtime (`AIModelError 1`) because the 49,152-element HEALPix face gather exceeds Neural Engine gather limits. Use Metal GPU specialization instead.
- This package compiles the level-6 coarse denoising backbone (`hp64`). Multi-step EDM diffusion scheduling and super-resolution stages remain host-side.
- Ships compiled Core AI .h15c.aimodelc packages only; zero pickle files.

## Credits and license

Original model and weights by NVIDIA Corporation ([nvidia/cbottle](https://huggingface.co/nvidia/cbottle)), licensed under Apache 2.0. This Apple Silicon conversion preserves the Apache 2.0 license.

```bibtex
@misc{nvidia2026cbottle,
  title  = {cBottle: Climate in a Bottle generative foundation model on HEALPix grids},
  author = {Brenowitz, Noah and Mardani, Morteza and NVIDIA Earth-2 Team},
  year   = {2026},
  url    = {https://huggingface.co/nvidia/cbottle}
}
```
