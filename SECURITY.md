# Security Policy

## Weight Supply Chain

- Every Hugging Face weight repository in this collection ships zero pickle files (`.pt`, `.pth`, `.ckpt`, `.pkl`).
- Weights are distributed strictly as `.safetensors`, compiled Apple Core AI `.h15c.aimodelc` / `.mlpackage` bundles, and raw IEEE-754 FP16 binary token tables (`.bin`).
- Every weight repository includes a deterministic `SHA256SUMS` manifest. Always verify integrity before loading:

```zsh
shasum -a 256 -c SHA256SUMS
```

## Reporting a Vulnerability

If you discover a weight integrity mismatch, parser issue, or security concern in any script or package in this repository, please open a private security advisory via GitHub Security Advisories on `alexpospekhov/earth2-apple-silicon`.
