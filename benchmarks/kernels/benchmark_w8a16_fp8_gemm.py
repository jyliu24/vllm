# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Benchmark and correctness test for W8A16 (weight-only FP8) block-scaled matmul.

Compares four approaches:
  1. bf16 × bf16  — pure bf16 baseline (ground truth for correctness)
  2. W8A8 block fp8 — both activations and weights quantised to fp8
  3. W8A16 fused   — our Triton kernel: fp8 weights dequantised in SRAM,
                     bf16 activations untouched
  4. W8A16 naive   — fp8 weights dequantised to bf16 in HBM, then F.linear
                     (correctness reference, expected to be slow)

Usage:
    python benchmarks/kernels/benchmark_w8a16_fp8_gemm.py
    python benchmarks/kernels/benchmark_w8a16_fp8_gemm.py --correctness-only
    python benchmarks/kernels/benchmark_w8a16_fp8_gemm.py --perf-only
"""

import argparse
import os

# Disable DeepGEMM so W8A8 uses the Triton path (apples-to-apples)
os.environ["VLLM_USE_DEEP_GEMM"] = "0"

import torch
import torch.nn.functional as F

from vllm.benchmarks.lib.utils import default_vllm_config
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    W8A16BlockFp8LinearOp,
    W8A8BlockFp8LinearOp,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
)
from vllm.platforms import current_platform
from vllm.triton_utils import triton as vllm_triton

assert current_platform.is_cuda(), "Requires CUDA."

# Representative weight shapes: (N, K)
# Covers attention projections and MLP layers from DeepSeek-V3 / MiniMax M2.5
WEIGHT_SHAPES = [
    # Attention
    (7168, 7168),     # q/k/v proj (single head group)
    (4096, 7168),     # o_proj
    # MLP / MoE
    (18432, 7168),    # gate/up proj
    (7168, 18432),    # down proj
    # Smaller (for quick iteration)
    (4096, 4096),
]

BATCH_SIZES = [1, 4, 16, 64, 256, 1024, 4096]
BLOCK_SIZE = [128, 128]


# ---------------------------------------------------------------------------
# Helpers to create quantised test data
# ---------------------------------------------------------------------------

def make_test_tensors(M: int, N: int, K: int, block_size: list[int],
                      device: str = "cuda"):
    """Create activation + weight tensors for all four approaches.

    Returns a dict with:
      - A_bf16:  [M, K] bf16 activations
      - W_bf16:  [N, K] bf16 weights  (ground truth)
      - W_fp8:   [N, K] float8_e4m3fn weights (quantised from W_bf16)
      - W_scale: [ceil(N/bn), ceil(K/bk)] float32 block scales
      - W_bf16_from_fp8: [N, K] bf16 weights reconstructed from fp8+scale
    """
    torch.manual_seed(42)
    block_n, block_k = block_size

    # Random bf16 tensors with moderate magnitude
    A_bf16 = torch.randn(M, K, dtype=torch.bfloat16, device=device)
    W_bf16_master = torch.randn(N, K, dtype=torch.bfloat16, device=device)

    # --- Block-quantise W to fp8 ---
    fp8_max = torch.finfo(torch.float8_e4m3fn).max

    n_tiles = (N + block_n - 1) // block_n
    k_tiles = (K + block_k - 1) // block_k

    # Pad W to be divisible by block size
    W_padded = W_bf16_master
    pad_n = (block_n - N % block_n) % block_n
    pad_k = (block_k - K % block_k) % block_k
    if pad_n > 0 or pad_k > 0:
        W_padded = F.pad(W_bf16_master, (0, pad_k, 0, pad_n))

    # Reshape into blocks
    W_blocks = W_padded.reshape(n_tiles, block_n, k_tiles, block_k)
    W_blocks = W_blocks.permute(0, 2, 1, 3).contiguous()  # [n_tiles, k_tiles, bn, bk]

    # Per-block max → scale
    block_amax = W_blocks.to(torch.float32).abs().amax(dim=(-2, -1))  # [n_tiles, k_tiles]
    block_amax = block_amax.clamp(min=1e-12)
    W_scale = block_amax / fp8_max  # descale: multiply fp8 by this to get bf16

    # Quantise: W_fp8 = clamp(W / scale, -fp8_max, fp8_max)
    inv_scale = fp8_max / block_amax  # [n_tiles, k_tiles]
    W_scaled = W_blocks.to(torch.float32) * inv_scale[:, :, None, None]
    W_scaled = W_scaled.clamp(-fp8_max, fp8_max)
    W_fp8_blocks = W_scaled.to(torch.float8_e4m3fn)

    # Reshape back to [N_padded, K_padded], then crop
    W_fp8_full = (W_fp8_blocks
                  .permute(0, 2, 1, 3)
                  .contiguous()
                  .reshape(n_tiles * block_n, k_tiles * block_k))
    W_fp8 = W_fp8_full[:N, :K].contiguous()

    # Reconstruct bf16 from fp8 + scale (the "true" dequantised weight)
    W_deq_blocks = W_fp8_blocks.to(torch.float32) * W_scale[:, :, None, None]
    W_deq_full = (W_deq_blocks
                  .permute(0, 2, 1, 3)
                  .contiguous()
                  .reshape(n_tiles * block_n, k_tiles * block_k))
    W_bf16_from_fp8 = W_deq_full[:N, :K].to(torch.bfloat16).contiguous()

    return {
        "A_bf16": A_bf16,
        "W_bf16": W_bf16_master,
        "W_fp8": W_fp8,
        "W_scale": W_scale,
        "W_bf16_from_fp8": W_bf16_from_fp8,
    }


# ---------------------------------------------------------------------------
# Four matmul implementations
# ---------------------------------------------------------------------------

def matmul_bf16(A_bf16, W_bf16, **_kw):
    """Pure bf16 baseline: F.linear(A, W)."""
    return F.linear(A_bf16, W_bf16)


def matmul_naive_w8a16(A_bf16, W_bf16_from_fp8, **_kw):
    """Naive W8A16: materialise dequantised bf16 weight, then F.linear.

    This is the correctness reference for W8A16 — same numerics as our
    fused kernel, but writes the full bf16 weight to HBM (slow).
    """
    return F.linear(A_bf16, W_bf16_from_fp8)


@default_vllm_config()
def build_w8a8_runner(A_bf16, W_fp8, W_scale, block_size):
    """W8A8: both activations and weights quantised to fp8."""
    block_n, block_k = block_size
    op = W8A8BlockFp8LinearOp(
        weight_group_shape=GroupShape(block_n, block_k),
        act_quant_group_shape=GroupShape(1, block_k),
        cutlass_block_fp8_supported=False,
        use_aiter_and_is_supported=False,
        use_deep_gemm=False,
    )

    def run():
        return op.apply(input=A_bf16, weight=W_fp8, weight_scale=W_scale,
                        input_scale=None, bias=None)
    return run


@default_vllm_config()
def build_w8a16_fused_runner(A_bf16, W_fp8, W_scale, block_size):
    """W8A16 fused: our Triton kernel (fp8 dequant in SRAM, bf16 activations)."""
    op = W8A16BlockFp8LinearOp(weight_block_size=list(block_size))

    def run():
        return op.apply(input=A_bf16, weight=W_fp8, weight_scale=W_scale,
                        bias=None)
    return run


# ---------------------------------------------------------------------------
# Correctness tests
# ---------------------------------------------------------------------------

def run_correctness(shapes=None, batch_sizes=None, block_size=None):
    if shapes is None:
        shapes = WEIGHT_SHAPES
    if batch_sizes is None:
        batch_sizes = [1, 16, 256]
    if block_size is None:
        block_size = BLOCK_SIZE

    print("=" * 72)
    print("CORRECTNESS TEST")
    print("=" * 72)
    print(f"Block size: {block_size}")
    print()

    all_passed = True
    for N, K in shapes:
        for M in batch_sizes:
            t = make_test_tensors(M, N, K, block_size)

            # Ground truth: bf16 × bf16
            ref_bf16 = matmul_bf16(**t)

            # Naive W8A16 (correctness reference for fused kernel)
            out_naive = matmul_naive_w8a16(**t)

            # Fused W8A16 (our kernel)
            run_fused = build_w8a16_fused_runner(
                t["A_bf16"], t["W_fp8"], t["W_scale"], block_size)
            out_fused = run_fused()

            # W8A8
            run_w8a8 = build_w8a8_runner(
                t["A_bf16"], t["W_fp8"], t["W_scale"], block_size)
            out_w8a8 = run_w8a8()

            # --- Metrics ---
            def metrics(name, out, ref):
                diff = (out.float() - ref.float())
                abs_err = diff.abs().mean().item()
                rel_err = (diff.abs() / (ref.float().abs() + 1e-12)).mean().item()
                cos = F.cosine_similarity(
                    out.float().flatten().unsqueeze(0),
                    ref.float().flatten().unsqueeze(0),
                ).item()
                return name, abs_err, rel_err, cos

            m_naive = metrics("naive_w8a16", out_naive, ref_bf16)
            m_fused = metrics("fused_w8a16", out_fused, ref_bf16)
            m_w8a8  = metrics("w8a8       ", out_w8a8, ref_bf16)

            # Fused vs naive should be nearly identical (both dequant same way)
            m_fused_vs_naive = metrics("fused_vs_naive", out_fused, out_naive)

            passed = m_fused_vs_naive[3] > 0.999  # cosine sim > 0.999
            status = "PASS" if passed else "FAIL"
            if not passed:
                all_passed = False

            print(f"M={M:5d}  N={N:5d}  K={K:5d}  [{status}]")
            print(f"  {'method':<16s}  {'abs_err':>10s}  {'rel_err':>10s}  {'cos_sim':>10s}")
            print(f"  {'-'*16}  {'-'*10}  {'-'*10}  {'-'*10}")
            for name, ae, re, cs in [m_naive, m_fused, m_w8a8, m_fused_vs_naive]:
                print(f"  {name:<16s}  {ae:10.6f}  {re:10.6f}  {cs:10.6f}")
            print()

    if all_passed:
        print("ALL CORRECTNESS TESTS PASSED ✓")
    else:
        print("SOME TESTS FAILED ✗")
    return all_passed


# ---------------------------------------------------------------------------
# Performance benchmark
# ---------------------------------------------------------------------------

def run_perf(shapes=None, batch_sizes=None, block_size=None):
    if shapes is None:
        shapes = WEIGHT_SHAPES
    if batch_sizes is None:
        batch_sizes = BATCH_SIZES
    if block_size is None:
        block_size = BLOCK_SIZE

    print("=" * 72)
    print("PERFORMANCE BENCHMARK")
    print("=" * 72)
    print(f"Block size: {block_size}")
    print()

    for N, K in shapes:
        print(f"--- N={N}  K={K} ---")
        header = (f"{'M':>6s}  {'bf16 (ms)':>10s}  {'W8A8 (ms)':>10s}  "
                  f"{'W8A16f (ms)':>12s}  {'naive (ms)':>10s}  "
                  f"{'W8A16f speedup':>14s}")
        print(header)
        print("-" * len(header))

        for M in batch_sizes:
            t = make_test_tensors(M, N, K, block_size)
            quantiles = [0.5, 0.2, 0.8]

            # bf16
            a, w = t["A_bf16"], t["W_bf16"]
            ms_bf16, _, _ = vllm_triton.testing.do_bench_cudagraph(
                lambda: F.linear(a, w), quantiles=quantiles)

            # W8A8
            run_w8a8 = build_w8a8_runner(
                t["A_bf16"], t["W_fp8"], t["W_scale"], block_size)
            ms_w8a8, _, _ = vllm_triton.testing.do_bench_cudagraph(
                run_w8a8, quantiles=quantiles)

            # W8A16 fused (ours)
            run_fused = build_w8a16_fused_runner(
                t["A_bf16"], t["W_fp8"], t["W_scale"], block_size)
            ms_fused, _, _ = vllm_triton.testing.do_bench_cudagraph(
                run_fused, quantiles=quantiles)

            # Naive W8A16 (dequant to HBM, then F.linear)
            w_deq = t["W_bf16_from_fp8"]
            ms_naive, _, _ = vllm_triton.testing.do_bench_cudagraph(
                lambda: F.linear(a, w_deq), quantiles=quantiles)

            speedup_vs_bf16 = ms_bf16 / ms_fused if ms_fused > 0 else float('inf')

            print(f"{M:6d}  {ms_bf16:10.3f}  {ms_w8a8:10.3f}  "
                  f"{ms_fused:12.3f}  {ms_naive:10.3f}  "
                  f"{speedup_vs_bf16:13.2f}x")

        print()


# ---------------------------------------------------------------------------
# TFLOP/s benchmark (triton perf_report style)
# ---------------------------------------------------------------------------

@vllm_triton.testing.perf_report(
    vllm_triton.testing.Benchmark(
        x_names=["batch_size"],
        x_vals=[1, 4, 16, 64, 256, 1024, 4096, 8192],
        x_log=False,
        line_arg="provider",
        line_vals=["bf16", "w8a8-triton", "w8a16-fused", "w8a16-naive"],
        line_names=["BF16", "W8A8 Triton", "W8A16 Fused", "W8A16 Naive"],
        ylabel="TFLOP/s",
        plot_name="W8A16 FP8 Block-Scaled GEMM",
        args={},
    )
)
def benchmark_tflops(batch_size, provider, N, K, block_size=(128, 128)):
    M = batch_size
    device = "cuda"
    quantiles = [0.5, 0.2, 0.8]
    block_size = list(block_size)

    t = make_test_tensors(M, N, K, block_size, device)

    if provider == "bf16":
        a, w = t["A_bf16"], t["W_bf16"]
        ms, min_ms, max_ms = vllm_triton.testing.do_bench_cudagraph(
            lambda: F.linear(a, w), quantiles=quantiles)
    elif provider == "w8a8-triton":
        run = build_w8a8_runner(t["A_bf16"], t["W_fp8"], t["W_scale"],
                                block_size)
        ms, min_ms, max_ms = vllm_triton.testing.do_bench_cudagraph(
            run, quantiles=quantiles)
    elif provider == "w8a16-fused":
        run = build_w8a16_fused_runner(t["A_bf16"], t["W_fp8"], t["W_scale"],
                                       block_size)
        ms, min_ms, max_ms = vllm_triton.testing.do_bench_cudagraph(
            run, quantiles=quantiles)
    elif provider == "w8a16-naive":
        a, w_deq = t["A_bf16"], t["W_bf16_from_fp8"]
        ms, min_ms, max_ms = vllm_triton.testing.do_bench_cudagraph(
            lambda: F.linear(a, w_deq), quantiles=quantiles)
    else:
        raise ValueError(f"Unknown provider: {provider}")

    to_tflops = lambda t_ms: (2 * M * N * K) * 1e-12 / (t_ms * 1e-3)
    return to_tflops(ms), to_tflops(max_ms), to_tflops(min_ms)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark W8A16 (weight-only FP8) block-scaled matmul")
    parser.add_argument("--correctness-only", action="store_true",
                        help="Run only correctness tests")
    parser.add_argument("--perf-only", action="store_true",
                        help="Run only performance benchmarks")
    parser.add_argument("--tflops", action="store_true",
                        help="Run triton perf_report style TFLOP/s benchmark")
    parser.add_argument("--shapes", type=str, default=None,
                        help="Comma-separated N,K pairs, e.g. '4096,4096;7168,7168'")
    args = parser.parse_args()

    if args.shapes:
        shapes = [tuple(int(x) for x in s.split(","))
                  for s in args.shapes.split(";")]
    else:
        shapes = WEIGHT_SHAPES

    if args.tflops:
        for N, K in shapes:
            print(f"\nTFLOP/s — N={N} K={K}")
            benchmark_tflops.run(print_data=True, N=N, K=K)
    elif args.correctness_only:
        run_correctness(shapes=shapes)
    elif args.perf_only:
        run_perf(shapes=shapes)
    else:
        passed = run_correctness(shapes=shapes)
        print()
        run_perf(shapes=shapes)
        if not passed:
            exit(1)
