---
license: other
license_name: openmdw-1.1
license_link: https://openmdw.ai/license/1-1/
base_model: nvidia/StormScope-NSRDB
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
  - solar-irradiance
  - unet
thumbnail: https://huggingface.co/alexpospekhov/StormScope-NSRDB-Apple-Silicon-CoreAI/resolve/main/assets/showcase-stormscope-nsrdb-milton.png
---

# StormScope-NSRDB on Apple Silicon (Core AI)

<p align="center">
  <a href="https://github.com/alexpospekhov/earth2-apple-silicon">GitHub Code &amp; Scripts</a> |
  <a href="https://huggingface.co/collections/alexpospekhov/nvidia-earth-2-on-apple-silicon-6b1e413ca5fe652cbde2c5aa">HF Collection</a> |
  <a href="https://huggingface.co/nvidia/StormScope-NSRDB">Base Model</a>
</p>

Native Apple Core AI conversion of [nvidia/StormScope-NSRDB](https://huggingface.co/nvidia/StormScope-NSRDB), a 6.65M parameter StormCastUNet deterministic irradiance regressor for 3 km CONUS solar irradiance prediction over a 1024x1792 grid. Compiled ahead-of-time for Apple Silicon Metal GPU in full-CONUS FP16, full-CONUS FP32, and 256x256 tile FP16 variants.

<img src="./assets/showcase-stormscope-nsrdb-milton.png" alt="Live StormScope-NSRDB 3 km CONUS solar irradiance prediction during Category 5 Hurricane Milton on Apple M3 Max Core AI GPU" />

<img class="block dark:hidden" src="./assets/chart-placement-overview-light.svg" alt="12-Model Apple Silicon placement, latency, and FP64 parity overview" />
<img class="hidden dark:block" src="./assets/chart-placement-overview-dark.svg" alt="12-Model Apple Silicon placement, latency, and FP64 parity overview" />

## What changed during porting

1. Preserved the exact residual skip scaling factor `skip_scale = sqrt(0.5)` inside every SongUNet residual block; omitting this scaling drops parity below 15 dB SNR.
2. Exported static full-CONUS 1024x1792 and 256x256 tile graphs with coreai-torch 0.4.4 and compiled ahead-of-time via coreai-build 3610.5.4 for macOS 27.3.
3. Verified numerical parity across all 1,835,008 full-grid output pixels against an independent IEEE-754 double-precision FP64 oracle.

## Measured benchmarks on M3 Max

Recorded synchronously on Apple M3 Max (40-core GPU, 48 GB unified memory, macOS 27.3 RC).

| Variant | Size (MB) | p10 (ms) | Median (ms) | SNR (dB) |
| --- | ---: | ---: | ---: | ---: |
| Full 1024x1792 GPU FP16 | 12.27 | 660.2 | 747.9 | 66.22 |
| Full 1024x1792 GPU FP32 | 24.38 | 968.5 | 1,020.5 | 129.46 |
| Tile 256x256 GPU FP16 | 12.27 | 24.0 | 53.9 | 63.23 |

Cosine similarity vs the FP32 PyTorch reference is 0.9999999 for full FP16 and tile FP16, and 1.0000000 for full FP32. On real NOAA GOES-16 Category 5 Hurricane Milton imagery across 1,045,682 valid 3 km CONUS land pixels, Core AI GPU FP16 finishes a live N=1 pass in 808.9 ms at 0.999998 cosine, 37.89 dB physical-unit W/m2 SNR, and 8.77 W/m2 RMSE vs PyTorch FP32 (the 747.9 ms / 66.22 dB row above is the warmed normalized-tensor median) (809.0 W/m2 clear noon in Austin vs 322.1 W/m2 in Tampa under Milton's cloud shield).

## Quickstart

```zsh
hf download alexpospekhov/StormScope-NSRDB-Apple-Silicon-CoreAI --local-dir ./StormScope-NSRDB-Apple-Silicon-CoreAI
cd ./StormScope-NSRDB-Apple-Silicon-CoreAI
shasum -a 256 -c SHA256SUMS
```

```python
import asyncio, numpy as np
from coreai.runtime import AIModel, NDArray, SpecializationOptions, ComputeUnitKind

async def run():
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.gpu())
    model = await AIModel.load("stormscope_nsrdb_v2_full_fp16_gpu.h15c.aimodelc", specialization_options=opts)
    fn = model.load_function("main")
    out = await fn({"goes_cond": NDArray(np.zeros((1, 15, 1024, 1792), dtype=np.float16))})
    print(out["ghi_pred"].numpy().shape)

asyncio.run(run())
```

Run with `USE_OS_COREAI=1` on M3 Max (h15c, macOS 27.3+) and `coreai-core` 1.0.0. Standalone runners, benchmarks, and sibling ports live in [earth2-apple-silicon](https://github.com/alexpospekhov/earth2-apple-silicon).

## Limitations and what failed

- Full 1024x1792 Apple Neural Engine compilation exceeds the 32 MB ANE SRAM tiling budget and fails compile timeout; the 256x256 ANE bundle fails at runtime load (`AIModelError 1`). Metal GPU specialization compiles in under 2 s and reaches 129.46 dB in FP32.
- Full-frame 1024x1792 Core AI GPU inference peaks at 17 to 22 GB `phys_footprint` (with 13 GB swapped under concurrent load) despite the 12.3 MB bundle size; use the 256x256 tiled build on 16 to 24 GB Macs.
- Ships compiled Core AI .h15c.aimodelc packages only; zero pickle files.

## Credits and license

Original model and trained weights by NVIDIA Corporation ([nvidia/StormScope-NSRDB](https://huggingface.co/nvidia/StormScope-NSRDB)), licensed under [OpenMDW-1.1](https://openmdw.ai/license/1-1/).

```bibtex
@misc{nvidia2026stormscopensrdb,
  title  = {StormScope-NSRDB: High-resolution solar irradiance forecasting on CONUS},
  author = {NVIDIA Earth-2 Team},
  year   = {2026},
  url    = {https://huggingface.co/nvidia/StormScope-NSRDB}
}
```
