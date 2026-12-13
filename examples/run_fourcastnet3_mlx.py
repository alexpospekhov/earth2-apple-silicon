#!/usr/bin/env python3
"""Standalone pure Apple MLX runner for FourCastNet 3 (710.87M real params, 10 SNO blocks).
Zero PyTorch, zero CUDA, zero pickle. Uses algebraic 3x3 Morlet basis folding and BF16/FP32 precision.
"""
import argparse, math, time
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn


def build_legendre_tables(nlat: int = 360, lmax: int = 360):
    x, w = np.polynomial.legendre.leggauss(nlat)
    P = np.zeros((lmax, lmax, nlat), dtype=np.float32)
    sin_t = np.sqrt(np.maximum(1.0 - x * x, 0.0))
    pmm = np.full(nlat, 1.0 / np.sqrt(4.0 * np.pi), dtype=np.float64)
    for m in range(lmax):
        if m > 0:
            pmm = -pmm * sin_t * np.sqrt((2.0 * m + 1.0) / (2.0 * m))
        P[m, m, :] = pmm.astype(np.float32)
        if m + 1 < lmax:
            pm1 = x * np.sqrt(2.0 * m + 3.0) * pmm
            P[m, m + 1, :] = pm1.astype(np.float32)
            p2, p1 = pmm, pm1
            for l in range(m + 2, lmax):
                c1 = np.sqrt((4.0 * l * l - 1.0) / (l * l - m * m))
                c2 = np.sqrt(((l - 1) ** 2 - m * m) / (4.0 * (l - 1) ** 2 - 1.0))
                pc = c1 * (x * p1 - c2 * p2)
                P[m, l, :] = pc.astype(np.float32)
                p2, p1 = p1, pc
    w_fwd = (w * (2.0 * np.pi / (2 * nlat))).astype(np.float32)
    return P, P * w_fwd[None, None, :]


def build_morlet_3x3():
    yy, xx = np.meshgrid(np.linspace(-1, 1, 3), np.linspace(-1, 1, 3), indexing="ij")
    env = np.exp(-1.5 * (xx * xx + yy * yy))
    ks = [env]
    for ang in (0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4):
        p = xx * math.cos(ang) + yy * math.sin(ang)
        ks.append(env * np.cos(math.pi * p))
        ks.append(env * np.sin(math.pi * p))
    k = np.stack(ks, axis=0).astype(np.float32)
    return k / (np.abs(k).sum(axis=(1, 2), keepdims=True) + 1e-6)


def main():
    p = argparse.ArgumentParser(description="Run FourCastNet 3 10-block global step in Apple MLX")
    p.add_argument("--weights", type=Path, required=True, help="Path to fcn3_weights_bf16.safetensors or fcn3_weights_f32.safetensors")
    p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    args = p.parse_args()

    dtype = mx.bfloat16 if args.dtype == "bf16" else mx.float32
    w_all = mx.load(str(args.weights))
    P_inv_np, P_fwd_np = build_legendre_tables(360, 360)
    morlet = build_morlet_3x3()
    P_inv = mx.array(P_inv_np, dtype=dtype)
    P_fwd_T = mx.transpose(mx.array(P_fwd_np, dtype=dtype), (0, 2, 1))

    blocks = []
    for i in range(10):
        pre = f"model.blocks.{i}"
        b = {
            "is_global": f"{pre}.global_conv.weight.real" in w_all,
            "mlp0_w": mx.transpose(w_all[f"{pre}.mlp.fwd.0.weight"].squeeze(-1).squeeze(-1).astype(dtype)),
            "mlp0_b": w_all[f"{pre}.mlp.fwd.0.bias"].astype(dtype),
            "mlp3_w": mx.transpose(w_all[f"{pre}.mlp.fwd.3.weight"].squeeze(-1).squeeze(-1).astype(dtype)),
            "mlp3_b": w_all[f"{pre}.mlp.fwd.3.bias"].astype(dtype),
            "ls": w_all[f"{pre}.layer_scale.weight"].reshape(1, 1, 641).astype(dtype),
        }
        if b["is_global"]:
            b["wr"] = w_all[f"{pre}.global_conv.weight.real"].astype(dtype)
            b["wi"] = w_all[f"{pre}.global_conv.weight.imag"].astype(dtype)
        else:
            wl = np.array(w_all[f"{pre}.local_conv.weight"].astype(mx.float32))
            b["w_eff"] = mx.array(np.einsum("oik,krc->orci", wl, morlet).astype(np.float32), dtype=dtype)
        blocks.append(b)
    del w_all
    mx.clear_cache()

    rng = np.random.default_rng(42)
    x = mx.array(rng.standard_normal((360, 720, 641), dtype=np.float32) * 0.1, dtype=dtype)
    aux = mx.array(rng.standard_normal((360, 720, 36), dtype=np.float32) * 0.1, dtype=dtype)
    mx.eval(x, aux, P_inv, P_fwd_T)
    mx.reset_peak_memory()

    t_all = time.perf_counter()
    for idx, b in enumerate(blocks):
        t0 = time.perf_counter()
        xin = mx.concatenate([x, aux], axis=-1)
        if b["is_global"]:
            spec = mx.fft.rfft(xin.astype(mx.float32), axis=1)[:, :360, :]
            xr, xi = mx.transpose(spec.real.astype(dtype), (1, 2, 0)), mx.transpose(spec.imag.astype(dtype), (1, 2, 0))
            cr, ci = mx.matmul(xr, P_fwd_T), mx.matmul(xi, P_fwd_T)
            cr_l, ci_l = mx.transpose(cr, (2, 1, 0)), mx.transpose(ci, (2, 1, 0))
            yr_l = mx.matmul(b["wr"], cr_l) - mx.matmul(b["wi"], ci_l)
            yi_l = mx.matmul(b["wr"], ci_l) + mx.matmul(b["wi"], cr_l)
            yr, yi = mx.matmul(mx.transpose(yr_l, (2, 1, 0)), P_inv), mx.matmul(mx.transpose(yi_l, (2, 1, 0)), P_inv)
            out_r = mx.pad(mx.transpose(yr.astype(mx.float32), (2, 0, 1)), [(0, 0), (0, 1), (0, 0)])
            out_i = mx.pad(mx.transpose(yi.astype(mx.float32), (2, 0, 1)), [(0, 0), (0, 1), (0, 0)])
            h = mx.fft.irfft(out_r + 1j * out_i, n=720, axis=1).astype(dtype)
        else:
            xp = mx.concatenate([xin[:, -1:, :], xin, xin[:, :1, :]], axis=1)
            xp = mx.concatenate([xp[:1, :, :], xp, xp[-1:, :, :]], axis=0)
            h = mx.conv2d(xp[None, ...], b["w_eff"])[0]
        h = nn.gelu(mx.matmul(h, b["mlp0_w"]) + b["mlp0_b"])
        h = mx.matmul(h, b["mlp3_w"]) + b["mlp3_b"]
        x = x + h * b["ls"]
        mx.eval(x)
        print(f"  block {idx}/10 ({'SHT' if b['is_global'] else 'DISCO'}): {(time.perf_counter()-t0)*1000:.1f} ms")

    print(f"Full 10-block step ({args.dtype}): {(time.perf_counter()-t_all)*1000:.1f} ms  peak_metal={mx.get_peak_memory()/1e9:.2f} GB")


if __name__ == "__main__":
    main()
