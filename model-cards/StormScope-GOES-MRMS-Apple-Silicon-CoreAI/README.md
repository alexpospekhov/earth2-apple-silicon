---
license: other
license_name: nvidia-open-model-license
license_link: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/
base_model: nvidia/stormscope-goes-mrms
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
  - weather-nowcasting
  - dit
thumbnail: https://huggingface.co/alexpospekhov/StormScope-GOES-MRMS-Apple-Silicon-CoreAI/resolve/main/assets/showcase-stormscope-flash-milton.png
---

# StormScope GOES-MRMS Flash on Apple Silicon (Core AI)

<p align="center">
  <a href="https://github.com/alexpospekhov/earth2-apple-silicon">GitHub Code &amp; Scripts</a> |
  <a href="https://huggingface.co/collections/alexpospekhov/nvidia-earth-2-on-apple-silicon-6b1e413ca5fe652cbde2c5aa">HF Collection</a> |
  <a href="https://huggingface.co/nvidia/stormscope-goes-mrms">Base Model</a>
</p>

Native Apple Core AI conversion of the Flash DiT backbone from [nvidia/stormscope-goes-mrms](https://huggingface.co/nvidia/stormscope-goes-mrms), a 180.77M parameter 16-layer Diffusion Transformer with 2D axial RoPE and QK-Norm for GOES satellite and MRMS radar storm nowcasting. Compiled ahead-of-time for Apple Silicon Metal GPU with zero CUDA or NATTEN runtime dependencies.

<img src="./assets/showcase-stormscope-flash-milton.png" alt="Live 3-expert StormScope Flash 60-minute GOES-16 Hurricane Milton eye nowcast on Apple M3 Max Core AI GPU vs real NOAA truth" />

<img class="block dark:hidden" src="./assets/chart-placement-overview-light.svg" alt="12-Model Apple Silicon placement, latency, and FP64 parity overview" />
<img class="hidden dark:block" src="./assets/chart-placement-overview-dark.svg" alt="12-Model Apple Silicon placement, latency, and FP64 parity overview" />

## What changed during porting

1. Evaluated the 3-expert Flash cascade covering high, middle, and low sigma trunks on a 196x196 spatial tile (49x49 patch grid), replacing CUDA-only NATTEN with exact scaled dot-product attention at zero approximation error.
2. Preserved exact adjacent-pair 2D axial RoPE, sine-first timestep embedding order, tanh-approximate GELU, and QK-Norm layers matching PhysicsNeMo FlashDiT.
3. Exported all 3 calibrated FP16 trunks using live calibration tensors to eliminate uncalibrated FP16 overflow, then compiled ahead-of-time with coreai-build 3610.5.4 for macOS 27.3 Metal GPU.

## Measured benchmarks on M3 Max

Recorded synchronously on Apple M3 Max (40-core GPU, 48 GB unified memory, macOS 27.3 RC) over real NOAA GOES-16 3 km Hurricane Milton eye scans (2024-10-09 18:01 to 19:01 UTC).

| Metric | Measured value | Reference |
| --- | ---: | --- |
| 3-expert 5-NFE step (+10 min) | 852.9 ms mean | 6.01x faster vs 5,123.6 ms CPU |
| 6-step autoregressive (+60 min) | 5.12 s total | 18:01 to 19:01 UTC Milton eye |
| Step-1 Core AI vs PyTorch FP32 | 1.000000 cosine | 78.38 dB physical-unit SNR (53.46 dB norm) |
| +10 min vs real NOAA GOES-16 | 0.9900 Pearson r | 3.13 K RMSE vs 5.32 K persistence |
| +60 min vs real NOAA GOES-16 | 0.9236 Pearson r | 8.81 K RMSE vs 11.82 K persistence |

Each compiled expert trunk (high, middle, and low) ships as a 347.1 MB calibrated FP16 Core AI .h15c.aimodelc bundle (1,041.3 MB total) on Metal GPU with zero pickle files. Step 1 finishes in 833.4 ms (6.15x faster than PyTorch CPU).

## Quickstart

```zsh
hf download alexpospekhov/StormScope-GOES-MRMS-Apple-Silicon-CoreAI --local-dir ./StormScope-GOES-MRMS-Apple-Silicon-CoreAI
cd ./StormScope-GOES-MRMS-Apple-Silicon-CoreAI
shasum -a 256 -c SHA256SUMS
```

```python
import asyncio, numpy as np
from coreai.runtime import AIModel, NDArray, SpecializationOptions, ComputeUnitKind

async def run():
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.gpu())
    model = await AIModel.load("stormscope_flash_trunk_v2_high_fp16_gpu.h15c.aimodelc", specialization_options=opts)
    fn = model.load_function("main")
    out = await fn({
        "x": NDArray(np.zeros((1, 61, 196, 196), dtype=np.float16)),
        "t_cond": NDArray(np.zeros((1,), dtype=np.float16)),
    })
    print(next(iter(out.values())).numpy().shape)

asyncio.run(run())
```

Run with `USE_OS_COREAI=1` on M3 Max (h15c, macOS 27.3+) and `coreai-core` 1.0.0. Standalone runners, benchmarks, and sibling ports live in [earth2-apple-silicon](https://github.com/alexpospekhov/earth2-apple-silicon).

## Limitations and what failed

- Apple Neural Engine compilation of the single-expert trunk produces a 351.2 MB single-region bundle, but `AIModel.load` crashes with SIGSEGV exit code -11 on the 2,401x2,401 attention matrix. Use the 3 calibrated Metal GPU FP16 expert bundles instead.
- Static shape is pinned to 196x196 tiles covering 49x49 patches; larger CONUS mosaics require overlapping tile inference on the host.
- Ships the three compiled FlashDiT expert trunks outputting `[1, 2401, 768]` features; the Flash interval linear head (`head_weight`, `head_bias`) and GOES normalization statistics remain upstream in [nvidia/stormscope-goes-mrms](https://huggingface.co/nvidia/stormscope-goes-mrms).
- Ships compiled Core AI .h15c.aimodelc packages only; zero pickle files.

## Credits and license

Original model and trained weights by NVIDIA Corporation ([nvidia/stormscope-goes-mrms](https://huggingface.co/nvidia/stormscope-goes-mrms)), governed by the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).

```bibtex
@misc{nvidia2026stormscope,
  title  = {StormScope: Kilometre-scale generative storm nowcasting with GOES and MRMS},
  author = {NVIDIA Earth-2 Team},
  year   = {2026},
  url    = {https://huggingface.co/nvidia/stormscope-goes-mrms}
}
```
