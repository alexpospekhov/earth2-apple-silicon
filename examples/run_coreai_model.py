#!/usr/bin/env python3
"""Universal Apple Core AI 1.0 GA (.h15c.aimodelc) smoke runner & latency benchmarker.
Requires macOS 27.3+ and coreai-core 1.0.0 with USE_OS_COREAI=1.
"""
import argparse, asyncio, os, time
from pathlib import Path
import numpy as np

os.environ.setdefault("USE_OS_COREAI", "1")


async def run_model(bundle: Path, compute: str, warmup: int, iters: int):
    from coreai.runtime import AIModel, NDArray, SpecializationOptions, ComputeUnitKind

    t_load = time.perf_counter()
    cu = ComputeUnitKind.neural_engine() if compute == "ane" else ComputeUnitKind.gpu()
    opts = SpecializationOptions.from_preferred_compute_unit_kind(cu)
    actual_compute = compute
    try:
        model = await AIModel.load(bundle, specialization_options=opts)
        fn = model.load_function("main")
    except RuntimeError:
        if compute != "ane":
            raise
        # Precompiled .h15c.aimodelc bundles already bake their AOT ANE regions inside MPSGraph.
        actual_compute = "gpu-fallback (baked AOT ANE)"
        opts_fb = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.gpu())
        model = await AIModel.load(bundle, specialization_options=opts_fb)
        fn = model.load_function("main")
    load_s = time.perf_counter() - t_load

    feed = {}
    for name in fn.desc.input_names:
        spec = fn.desc.input_descriptor(name)
        shape = tuple(int(d) for d in spec.shape)
        dt = np.float16 if "16" in str(spec.dtype) else np.float32
        feed[name] = NDArray(np.zeros(shape, dtype=dt))

    for _ in range(warmup):
        out = await fn(feed)
    lats = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = await fn(feed)
        lats.append((time.perf_counter() - t0) * 1000.0)
    lats.sort()
    shapes = {k: list(v.numpy().shape) for k, v in out.items()}
    print(f"Loaded {bundle.name} ({actual_compute}) in {load_s:.2f}s")
    print(f"Latency ({iters} iters): p10={lats[max(0, iters//10)]:.2f} ms  median={lats[iters//2]:.2f} ms")
    print(f"Outputs: {shapes}")


def main():
    p = argparse.ArgumentParser(description="Benchmark a compiled Apple Core AI .aimodelc bundle")
    p.add_argument("bundle", type=Path, help="Path to .h15c.aimodelc directory")
    p.add_argument("--compute", choices=["ane", "gpu"], default="ane")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    args = p.parse_args()
    asyncio.run(run_model(args.bundle, args.compute, args.warmup, args.iters))


if __name__ == "__main__":
    main()
