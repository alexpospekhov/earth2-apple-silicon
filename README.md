<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/hero-light.svg">
    <img src="./assets/hero-light.svg" width="100%" alt="NVIDIA Earth-2 on Apple Silicon: FourCastNet 3, cBottle, StormScope-GOES-MRMS, and StormScope-NSRDB on MLX and Core AI GPU">
  </picture>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Apple_Silicon-M3_Max_48_GB-000000?style=flat&logo=apple&logoColor=white" alt="Apple Silicon M3 Max">
  <img src="https://img.shields.io/badge/runtimes-MLX_%7C_Core_AI_GPU-0969da?style=flat" alt="Runtimes: MLX and Core AI GPU">
  <img src="https://img.shields.io/badge/weights-zero_CUDA_%C2%B7_zero_pickle-1a7f37?style=flat" alt="Zero CUDA and zero pickle">
  <a href="https://huggingface.co/alexpospekhov"><img src="https://img.shields.io/badge/Hugging_Face-4_Earth--2_Ports-ffd21e?style=flat&logo=huggingface&logoColor=000" alt="Hugging Face Earth-2 Ports"></a>
</p>

<p align="center">
  <a href="#models">Models</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#live-model-outputs">Live outputs</a> ·
  <a href="#fourcastnet-3-on-idle-m3-max-mlx">FourCastNet 3</a> ·
  <a href="#what-failed">What failed</a> ·
  <a href="#licenses">Licenses</a>
</p>

# NVIDIA Earth-2 on Apple Silicon

Native Apple Silicon ports of four open NVIDIA Earth-2 v1.0 weather and climate models: FourCastNet 3, cBottle HEALPix 64, StormScope-GOES-MRMS, and StormScope-NSRDB. Every package runs locally on a 48 GB MacBook Pro with zero CUDA extensions and zero pickle weight files. Outputs were verified against upstream PyTorch FP32 references using independent IEEE-754 float64 cosine similarity and SNR checks, then validated end-to-end on real NOAA GFS, GOES-16, and AMIP Hurricane Milton observations.

Upstream Earth-2 checkpoints depend on NATTEN neighborhood attention, custom HEALPix C++ halo kernels, complex spherical harmonic tensors, and PyTorch FFT paths that hang or fail on macOS. Porting all four models required native MLX BF16 with a custom Apple Metal CSR DISCO kernel for FourCastNet 3, Apple Core AI 1.0 GA Metal GPU bundles for cBottle and StormScope-NSRDB, and calibrated FP16 trunks for StormScope-GOES-MRMS.

## Models

All measurements were recorded synchronously on one MacBook Pro (Mac15,9, Apple M3 Max, 40-core GPU, 48 GB unified memory) running macOS 27.3 RC, Core AI 1.0 GA (build 3610.5.4), and MLX 0.32.5.

| Model | Target runtime | Size (MB) | Latency / step | FP64 cosine |
| --- | --- | ---: | ---: | ---: |
| [FourCastNet 3](./model-cards/FourCastNet3-Apple-Silicon-MLX/README.md) | MLX BF16 GPU | 1,422.0 | 3.26 s | 0.999788 |
| [StormScope-GOES-MRMS](./model-cards/StormScope-GOES-MRMS-Apple-Silicon-CoreAI/README.md) | Core AI GPU FP16 | 1,041.3 | 852.9 ms | 1.000000 |
| [cBottle HEALPix 64](./model-cards/cBottle-Apple-Silicon-CoreAI/README.md) | Core AI GPU FP16 | 298.5 | 794.4 ms (N=1) | 0.999999 |
| [StormScope-NSRDB](./model-cards/StormScope-NSRDB-Apple-Silicon-CoreAI/README.md) | Core AI GPU FP16 | 12.3 | 747.9 ms | 0.9999999 |

FourCastNet 3 reports the 10-block latent processor median step on an idle GPU. StormScope-GOES-MRMS reports a 3-expert 5-NFE nowcast step across 1,041.3 MB of high, middle, and low sigma trunks. cBottle reports the 1-step GlobalHPXGroupNorm denoiser across all 12x64x64 faces, and StormScope-NSRDB reports the full 1024x1792 CONUS irradiance synthetic median (747.9 ms; 808.9 ms on live Hurricane Milton input below).

<details>
<summary>Full FP32 reference-parity builds (3 Earth-2 models at 1.0000000 cosine)</summary>

| Model | Target runtime | Size (MB) | Latency | SNR (dB) |
| --- | --- | ---: | ---: | ---: |
| StormScope-NSRDB full | Core AI GPU FP32 | 24.4 | 1,020.5 ms | 129.46 |
| cBottle HEALPix 64 | Core AI GPU FP32 | 595.8 | 488.9 ms (N=1) | 113.46 |
| FourCastNet 3 (10 blocks) | MLX FP32 GPU | 2,843.0 | 8.08 s (N=1) | 102.60 |

*All 3 FP32 builds match PyTorch FP32 at 1.0000000 cosine. FourCastNet 3 MLX FP32 (8.08 s) and post-fix cBottle (794.4 ms FP16 / 488.9 ms FP32) are single-step N=1 measurements.*

</details>

## Quickstart

Clone this repository for the standalone runners in [examples/](./examples/), pull any weight package with the `hf` CLI, and verify offline checksums with SHA256SUMS.

```zsh
git clone https://github.com/alexpospekhov/earth2-apple-silicon.git
cd earth2-apple-silicon
hf download alexpospekhov/FourCastNet3-Apple-Silicon-MLX --local-dir ./FourCastNet3-Apple-Silicon-MLX
(cd ./FourCastNet3-Apple-Silicon-MLX && shasum -a 256 -c SHA256SUMS)
python3 ./examples/run_fourcastnet3_mlx.py \
  --weights ./FourCastNet3-Apple-Silicon-MLX/fcn3_weights_bf16.safetensors \
  --dtype bf16
```

```zsh
hf download alexpospekhov/cBottle-Apple-Silicon-CoreAI --local-dir ./cBottle-Apple-Silicon-CoreAI
(cd ./cBottle-Apple-Silicon-CoreAI && shasum -a 256 -c SHA256SUMS)
USE_OS_COREAI=1 python3 ./examples/run_coreai_model.py \
  ./cBottle-Apple-Silicon-CoreAI/cbottle_hpx64_fp16_gpu.h15c.aimodelc \
  --compute gpu
```

Prerequisites: Apple Silicon Mac tested on M3 Max 48 GB under macOS 27.3 RC, Python 3.12 with `coreai-core` 1.0.0 or MLX 0.32.5. Core AI `.h15c.aimodelc` bundles are precompiled for M3 Max (h15c) on macOS 27.3+, while MLX packages run on macOS 15+.

## Live model outputs

All four Earth-2 models were run end-to-end on public NOAA and AMIP inputs on M3 Max, compared against upstream PyTorch FP32 outputs and measured physical ground truth.

### Global 48-hour forecast: FourCastNet 3 (Apple Metal CSR DISCO + MLX BF16)

End-to-end 72-channel global 0.25-degree forecast on a 721x1440 grid (8 x 6h steps from 2024-10-08 00Z to 2024-10-10 00Z) using a custom Apple Metal CSR DISCO kernel plus FP32 MLX SHT. Full-resolution rollout runs in 13.50 s on Step 1 and 24.75 s/step mean, finishing 8 steps in 198.0 s under 6 GB peak Metal memory; the 3.26 s benchmark below measures the 360x720 10-block latent core.

Op-level parity against official NVIDIA makani PyTorch FP32 hits 1.0000000 cosine across 87.3 to 101.7 dB SNR. Step-1 BF16 vs FP32 reaches 0.999957 cosine across 74.75M values, and the +48h forecast hits 0.9961 Z500 and 0.9512 MSLP global correlation vs real NOAA GFS while tracking Hurricane Milton to Florida landfall within 103 km.

<p align="center">
  <img src="./assets/showcase-fourcastnet3-milton-48h-mlx.png" width="100%" alt="Live FourCastNet 3 48-hour global 0.25-degree Hurricane Milton forecast on Apple M3 Max MLX BF16 vs real NOAA GFS landfall truth">
</p>

### 60-minute hurricane eye nowcast: StormScope Flash (3 experts, Core AI GPU)

Six autoregressive 10-minute steps, each running 5 NFE across high, middle, and low sigma trunks, forecast real NOAA GOES-16 imagery of Hurricane Milton's eye approaching Tampa on 2024-10-09 from 18:01 to 19:01 UTC. The 60-minute rollout finishes in 5.12 s total at 852.9 ms/step, 6.01x faster than PyTorch CPU. Step 1 matches PyTorch FP32 at 1.000000 cosine (78.38 dB un-demeaned brightness-temperature SNR; 53.46 dB normalized single-trunk FP16 SNR), while the +60 min forecast beats persistence at 8.81 K vs 11.82 K RMSE and 0.9236 Pearson r.

<p align="center">
  <img src="./assets/showcase-stormscope-flash-milton.png" width="100%" alt="Live 3-expert StormScope Flash 60-minute Hurricane Milton eye nowcast on Apple M3 Max Core AI GPU vs real NOAA GOES-16 truth">
</p>

### Generative climate globe: cBottle HEALPix 64 (Core AI GPU)

Full 18-step EDM Planet Earth generation from real NVlabs AMIP monthly SST fields in 25.1 s on M3 Max GPU using exact global 12-face GroupNorm and zero-mismatch geodesic halo padding. Recovers 0.9850 ocean Pearson correlation vs AMIP SST (1.99 C MAE), 34.6 C Sahara highs, and -37.6 C Antarctica lows.

<p align="center">
  <img src="./assets/showcase-cbottle-earth-globe.png" width="100%" alt="Live cBottle 18-step Planet Earth 3D TCWV globe, OLR cloud tops, and global 2 m temperature generated on Apple M3 Max Core AI GPU from real AMIP SST">
</p>

### 3 km CONUS solar irradiance: StormScope-NSRDB (Core AI GPU)

Full 1024x1792 CONUS solar GHI field during Category 5 Hurricane Milton (2024-10-08 18:01 UTC) in 808.9 ms on a live N=1 M3 Max GPU pass (747.9 ms warmed normalized-tensor median at 66.22 dB SNR), matching PyTorch FP32 across 1,045,682 valid land pixels at 0.999998 cosine, 37.89 dB physical-unit W/m2 SNR, and 8.77 W/m2 RMSE.

<p align="center">
  <img src="./assets/showcase-stormscope-nsrdb-milton.png" width="100%" alt="Live StormScope-NSRDB 3 km CONUS solar irradiance map during Category 5 Hurricane Milton on Apple M3 Max Core AI GPU">
</p>

## FourCastNet 3 on idle M3 Max MLX

FourCastNet 3 combines 2 global spherical harmonic transform blocks with 8 local 9-basis Morlet DISCO blocks across a 360x720 global atmospheric grid with 641 latent channels and 36 auxiliary channels. Materializing the 9-basis intermediate feature map costs 6.32 GB per block in FP32, so contracting learned weights with fixed 3x3 Morlet filters at load time collapses each latent DISCO block into one 3x3 Metal convolution at 116.10 dB single-block SNR.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/chart-fcn3-mlx-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/chart-fcn3-mlx-light.svg">
    <img src="./assets/chart-fcn3-mlx-light.svg" width="100%" alt="FourCastNet 3 idle M3 Max MLX benchmark showing 60.9x BF16 speedup and block-9 activation overflow past 65,504">
  </picture>
</p>

On an idle M3 Max GPU, MLX BF16 finishes a 10-block latent processor step in 3.26 s median across three timed runs of 3.25 s, 3.26 s, and 3.28 s after a 3.59 s warmup. That is 60.9x faster than the 198.9 s PyTorch CPU FP32 baseline at 11.24 GB peak Metal memory. On the 3,263.8 ms median run, the 2 global SHT blocks take 518.5 ms and the 8 folded DISCO blocks take 2,745.1 ms.

## Porting techniques

1. Pure-real spherical weights: splitting complex FourCastNet 3 checkpoints into explicit real and imaginary safetensors removes `torch.load` and pickle deserialization completely.
2. Tile-exact NATTEN replacement: evaluating StormScope-GOES-MRMS on a 196x196 tile maps to a 49x49 patch grid where the 49x49 neighborhood window equals global scaled dot-product attention with zero approximation error.
3. Static geodesic halos and global GroupNorm: replacing the CUDA HEALPix extension in cBottle with precomputed two-gather face-boundary indices and global 12-face GroupNorm keeps all 12x64x64 faces exact to 113.46 dB in FP32 and lifts AMIP ocean SST correlation from 0.887 to 0.9850.
4. Strip-evaluated Metal CSR DISCO: evaluating the full 72-channel physical encoder and decoder in strips with per-strip `mx.eval` keeps peak unified memory below 6 GB on 721x1440 global grids.

## What failed

- FourCastNet 3 FP16 overflow: intermediate activations reach 503,255 in FP32 (505,856 in BF16) in block 9 (7.7x above the 65,504 FP16 ceiling), causing NaN outputs. BF16 preserves the FP32 exponent range at 1.42 GB and eliminates every NaN.
- PyTorch MPS FFT hang: `torch.fft.rfft` hangs indefinitely on length 720 on macOS 27.3 RC; native MLX `mx.fft.rfft` completes both global SHT blocks in 518.5 ms.
- ANE ceilings on spatial Earth-2 graphs: StormScope-GOES-MRMS crashed at load (`SIGSEGV -11`) on 2,401x2,401 attention, cBottle failed at load (`AIModelError 1`) on the 49,152-element HEALPix gather, and StormScope-NSRDB full CONUS exceeded the 32 MB ANE SRAM tiling timeout. All three run cleanly on Core AI Metal GPU.
- Subtle numerical drift caught by real-data checks: initial cBottle per-face GroupNorm re-centered polar and desert faces (0.887 vs 0.9850 ocean SST r after switching to global 12-face GroupNorm), and initial StormScope Flash split-half RoPE, cosine-first time embedding, exact GELU, and uncalibrated FP16 cast caused NaN until aligned with PhysicsNeMo FlashDiT (1.000000 cosine, 78.38 dB physical-unit brightness-temperature SNR vs FP32).

## Licenses

Each converted weight package retains the exact license of its upstream NVIDIA Earth-2 checkpoint:

- Apache 2.0: `FourCastNet 3`, `cBottle`
- OpenMDW-1.1: `StormScope-NSRDB`
- NVIDIA Open Model License: `StormScope-GOES-MRMS`

All original model architectures, training corpora, and base weights belong to NVIDIA Corporation and their respective authors. Scripts and benchmarks in this repository are licensed under [Apache-2.0](LICENSE).
