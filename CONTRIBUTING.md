# Contributing

Contributions that add new Apple Silicon conversions, improve ANE/Metal 4/MLX throughput, or extend numerical parity tests are welcome.

## Standards for Model Ports

1. **Upstream license compliance:** Every converted package must preserve its upstream NVIDIA license verbatim (`Apache-2.0`, `OpenMDW-1.1`, or `NVIDIA Open Model License`) and link back to the original Hugging Face checkpoint via `base_model` in YAML frontmatter.
2. **Zero pickle files:** Ship only `.safetensors`, `.mlpackage`, `.h15c.aimodelc`, JSON/tokenizer configs, and raw `.bin` lookup tables.
3. **Synchronous hardware verification:** Report only measurements observed directly on Apple Silicon hardware (`p10`, `median`, `p95` latency, `footprint --wired --swapped` with `Swapped == 0 B`, and `MLComputePlan` or `coreai-build inspect` compute-unit placement).
4. **Independent FP64 parity:** Verify every converted output tensor against an FP32 PyTorch reference evaluated in IEEE-754 double precision (`cosine similarity` and `SNR dB`, plus exact `KL divergence` for quantized language models).
5. **Reproducible checksums:** Include verified `SHA256SUMS` for every weight package.
