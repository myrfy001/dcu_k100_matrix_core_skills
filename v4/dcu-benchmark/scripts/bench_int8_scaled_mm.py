#!/usr/bin/env python3
"""Standard alternating benchmark for HIP kernel variants.

Compares a candidate kernel .so against a baseline .so with alternating rounds
to eliminate thermal bias. This is a TEMPLATE — customize the setup and launch
sections marked with <-- CHANGE for your kernel.

Usage:
    python bench_kernel.py --baseline baseline.so --candidate candidate.so
    python bench_kernel.py --baseline baseline.so --candidate candidate.so --rounds 5 --iters 200
"""

import ctypes
import torch
import time
import argparse
import sys
import statistics

# ── Customize these imports for your kernel ──
# from your_packer_module import pack_b

_NULL = ctypes.c_void_p(0)

# ── Customize problem dimensions ──
M, K = None, None  # <-- SET to your dimensions, e.g. (10, 5120)
N_VALUES = []      # <-- SET to your N values, e.g. [6400, 8192, 9216, 13824, 17408]


def load_lib(path):
    """Load a .so file and find the launcher function.

    Customize the launcher name search for your kernel.
    """
    lib = ctypes.CDLL(path)
    # Search for known launcher names — add yours
    for name in ['launch_kernel']:  # <-- CHANGE to your launcher name(s)
        if hasattr(lib, name):
            # All args as c_void_p (x86-64 ABI compatibility)
            num_args = 14  # <-- CHANGE to match your launcher's param count
            getattr(lib, name).argtypes = ([ctypes.c_void_p] * num_args)
            getattr(lib, name).restype = ctypes.c_int
            return lib, name
    raise RuntimeError(f"No known launcher found in {path}")


def compute_bandwidth(M, K, N, t_us):
    """Calculate total HBM bandwidth including ALL traffic components.

    Customize this formula for your kernel's memory access pattern.
    Example shown: W8A8 scaled GEMM.
    """
    # <-- CHANGE to match your kernel's HBM traffic
    # A_fp16 read:  M * K * 2 bytes
    # A_i8 write:   M * K * 1 byte (if quantized in-kernel)
    # B read:       K * N * sizeof(B_element)
    # C write:      M * N * sizeof(C_element)
    # scale reads/writes as applicable
    total_bytes = (M * K * 2 + M * K + K * N + M * N * 2 + M * 4 + N * 4)
    return total_bytes / t_us * 1e6 / 1e9


def bench_one_variant(lib, launch_name, stream, rounds, iters, make_args_fn):
    """Run alternating benchmark for one variant.

    Args:
        lib: ctypes.CDLL handle
        launch_name: name of launcher function in the .so
        stream: CUDA stream for kernel launch
        rounds: number of alternating rounds
        iters: iterations per round
        make_args_fn: callable() → tuple of args for ctypes launcher call
    """
    launcher = getattr(lib, launch_name)

    # Warmup (3 iterations)
    for _ in range(3):
        launcher(*make_args_fn())
    torch.cuda.synchronize()

    # Timed rounds
    times = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(iters):
            launcher(*make_args_fn())
        torch.cuda.synchronize()
        t_us = (time.perf_counter() - t0) / iters * 1e6
        times.append(t_us)
    return times


def main():
    parser = argparse.ArgumentParser(description='Benchmark HIP kernels')
    parser.add_argument('--baseline', required=True, help='Path to baseline .so')
    parser.add_argument('--candidate', required=True, help='Path to candidate .so')
    parser.add_argument('--rounds', type=int, default=5, help='Alternating rounds')
    parser.add_argument('--iters', type=int, default=100, help='Iterations per round')
    args = parser.parse_args()

    lib_base, name_base = load_lib(args.baseline)
    lib_cand, name_cand = load_lib(args.candidate)
    stream = torch.cuda.current_stream()

    print(f"Baseline:  {args.baseline} ({name_base})")
    print(f"Candidate: {args.candidate} ({name_cand})")
    print(f"Rounds: {args.rounds}, Iters/round: {args.iters}")
    print()

    # ── Customize per-dtype, per-N benchmark loop ──
    for dtype, dtype_name in [(torch.float16, 'fp16'), (torch.bfloat16, 'bf16')]:
        print(f"=== {dtype_name} ===")
        for N in N_VALUES:
            torch.manual_seed(42 + N)

            # <-- SETUP: prepare data for this (N, dtype)
            # Example:
            #   B_kn = torch.randint(-128, 127, (K, N), dtype=torch.int8)
            #   B_packed = pack_b(B_kn).cuda()
            #   A_in = torch.randn((M, K), dtype=dtype, device='cuda') * 0.25
            #   ...
            #   def make_args():
            #       return (A_in.data_ptr(), B_packed.data_ptr(), ...)
            #
            #   t_base = bench_one_variant(lib_base, name_base, stream,
            #                               args.rounds, args.iters, make_args)
            #   t_cand = bench_one_variant(lib_cand, name_cand, stream,
            #                               args.rounds, args.iters, make_args)

            # <-- REPORT: compute stats, bandwidth, delta, verdict
            #   m_base = statistics.mean(t_base)
            #   m_cand = statistics.mean(t_cand)
            #   delta = (m_cand - m_base) / m_base * 100
            #   print(f"  N={N}: base={m_base:.1f}us  cand={m_cand:.1f}us  delta={delta:+.1f}%")

            print(f"  N={N}: [customize setup and benchmark loop above]")
        print()


if __name__ == '__main__':
    main()
