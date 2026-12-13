---
license: apache-2.0
base_model: nvidia/fourcastnet3
base_model_relation: quantized
pipeline_tag: other
library_name: mlx
language:
  - en
tags:
  - mlx
  - apple-silicon
  - earth-2
  - weather-forecasting
  - spherical-neural-operator
  - bfloat16
  - on-device
thumbnail: https://huggingface.co/alexpospekhov/FourCastNet3-Apple-Silicon-MLX/resolve/main/assets/showcase-fourcastnet3-milton-48h-mlx.png
---

# FourCastNet 3 on Apple Silicon (MLX)

<p align="center">
  <a href="https://github.com/alexpospekhov/earth2-apple-silicon">GitHub Code &amp; Scripts</a> |
  <a href="https://huggingface.co/collections/alexpospekhov/nvidia-earth-2-on-apple-silicon-6b1e413ca5fe652cbde2c5aa">HF Collection</a> |
  <a href="https://huggingface.co/nvidia/fourcastnet3">Base Model</a> |
  <a href="https://huggingface.co/papers/2507.12144">Paper (arXiv:2507.12144)</a>
</p>

Pure Apple MLX conversion of the 10-block latent processor from [nvidia/fourcastnet3](https://huggingface.co/nvidia/fourcastnet3), with 710.87M real parameters on a 360x720 global atmospheric grid. Complex spectral weights are split into pure-real safetensors with zero PyTorch, zero CUDA, and zero pickle files. On an idle M3 Max GPU, MLX BF16 runs a 10-block latent step in 3.26 s median, 60.9x faster than 198.9 s CPU FP32.

<img src="./assets/showcase-fourcastnet3-milton-48h-mlx.png" alt="Live FourCastNet 3 48-hour global 0.25-degree Hurricane Milton forecast on Apple M3 Max MLX BF16 GPU vs real NOAA GFS landfall truth" />

<img class="block dark:hidden" src="./assets/chart-fcn3-mlx-light.svg" alt="FourCastNet 3 idle M3 Max MLX benchmark and block-9 FP16 overflow" />
<img class="hidden dark:block" src="./assets/chart-fcn3-mlx-dark.svg" alt="FourCastNet 3 idle M3 Max MLX benchmark and block-9 FP16 overflow" />

## What changed during porting

1. Exported upstream complex spherical harmonic weights as explicit real and imaginary float tensors so MLX loads them without `torch.load` or pickle deserialization.
2. Contracted each of the 8 local 9-basis Morlet DISCO blocks offline into a single 3x3 Metal convolution, eliminating a 6.32 GB FP32 intermediate activation expansion per block while keeping 116.10 dB single-block SNR.
3. Implemented the 2 global spherical harmonic transform blocks using native MLX `mx.fft.rfft` and Gauss-Legendre quadrature projections in unified memory, avoiding a PyTorch MPS `rfft` hang at length 720.

## Measured benchmarks on M3 Max

Recorded synchronously on an idle Apple M3 Max 40-core GPU with 48 GB unified memory, macOS 27.3 RC, and MLX 0.32.5 across a 10-block latent processor step on a 360x720 grid with 641 latent channels and 36 auxiliary channels. Single-step outputs were compared against PyTorch CPU FP32 on a 129,600-element verification slice with cosine and SNR computed in IEEE-754 float64.

| Variant | Size (GB) | Idle step (s) | FP64 cosine | SNR (dB) |
| --- | ---: | ---: | ---: | ---: |
| MLX BF16 | 1.42 | 3.26 | 0.999788 | 33.49 |
| MLX FP32 | 2.84 | 8.08 (N=1) | 1.000000 | 102.60 |
| MLX FP16 | 1.42 | N/A (NaN out) | NaN | NaN |

MLX BF16 finishes three timed runs in 3.25 s, 3.26 s, and 3.28 s after a 3.59 s warmup, running 60.9x faster than 198.9 s CPU FP32 at 11.24 GB peak Metal memory. On the 3,263.8 ms median run, the 2 global SHT blocks take 518.5 ms and the 8 folded DISCO blocks take 2,745.1 ms.

MLX FP32 completed an N=1 idle-GPU warmup step in 8.08 s, 24.6x faster than CPU, at 15.89 GB peak Metal memory. End-to-end 48-hour global 0.25-degree autoregressive validation (8 x 6h steps from 2024-10-08 00Z to 2024-10-10 00Z using a custom strip-evaluated Apple Metal CSR DISCO kernel plus MLX SHT, 13.50 s Step 1, 24.75 s/step mean, under 6 GB peak memory) reaches 0.999957 Step-1 BF16 vs FP32 cosine across 74.75M values and hits 0.9961 Z500, 0.9892 T2m, and 0.9512 MSLP global Pearson correlation vs real NOAA GFS, tracking Hurricane Milton to Florida landfall within 103 km.

## Quickstart

```zsh
hf download alexpospekhov/FourCastNet3-Apple-Silicon-MLX --local-dir ./FourCastNet3-Apple-Silicon-MLX
cd ./FourCastNet3-Apple-Silicon-MLX
shasum -a 256 -c SHA256SUMS
python3 run_fourcastnet3_mlx.py --weights fcn3_weights_bf16.safetensors --dtype bf16
```

Standalone runners, benchmarks, and sibling ports live in [earth2-apple-silicon](https://github.com/alexpospekhov/earth2-apple-silicon).

## Limitations and what failed

- Standard FP16 overflows to NaN in block 9 because intermediate activations reach 503,255 in FP32 (505,856 in BF16), which is 7.7x above the 65,504 FP16 ceiling. Use BF16 at 1.42 GB for the full FP32 exponent range, or FP32 at 2.84 GB for 102.60 dB parity.
- PyTorch MPS hangs indefinitely on `torch.fft.rfft` of length 720 on macOS 27.3 RC; MLX native FFT resolves the hang completely.
- Ships the 10-block latent processor weights in safetensors plus the standalone runner script; ERA5 normalization and physical encoders/decoders remain upstream in NVIDIA Earth-2.

## Credits and license

Original architecture and weights by NVIDIA Corporation ([nvidia/fourcastnet3](https://huggingface.co/nvidia/fourcastnet3)), licensed under Apache 2.0. This Apple Silicon conversion retains the Apache 2.0 license and ships zero pickle files.

```bibtex
@misc{nvidia2026fourcastnet3,
  title  = {FourCastNet 3: A geometric approach to probabilistic machine-learning weather forecasting},
  author = {Bonev, Boris and Kurth, Thorsten and Mahesh, Ankur and NVIDIA Earth-2 Team},
  year   = {2025},
  url    = {https://huggingface.co/nvidia/fourcastnet3}
}
```
