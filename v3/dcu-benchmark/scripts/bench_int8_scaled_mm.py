#!/usr/bin/env python3
"""Standard alternating benchmark for INT8 scaled_mm HIP kernels.

Compares a candidate kernel .so against a baseline .so across all N values,
both fp16 and bf16, with alternating rounds to eliminate thermal bias.

Usage:
    python bench_int8_scaled_mm.py --baseline v373_epilogue_opt.so --candidate v374_new.so
    python bench_int8_scaled_mm.py --baseline v373_epilogue_opt.so --candidate v374_new.so --rounds 5 --iters 200
"""

import ctypes
import torch
import time
import argparse
import sys
import os
import statistics

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + '/..')
sys.path.insert(0, '/data/mmh/scaled_mm_kernel_opt')

from pack_b_1ng_interleaved import pack_b_int8_1ng_interleaved
from b_packer_wide_interleaved import pack_b_int8_vmmac_fine_interleaved

_NULL = ctypes.c_void_p(0)
M, K = 10, 5120
N_VALUES = [6400, 8192, 9216, 13824, 17408]


def load_lib(path):
    lib = ctypes.CDLL(path)
    # Try v373-style launcher first, then fall back
    for name in ['launch_scaled_mm_v373', 'launch_scaled_mm_v366',
                  'launch_scaled_mm_v372']:
        if hasattr(lib, name):
            getattr(lib, name).argtypes = (
                [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 +
                [ctypes.c_void_p, ctypes.c_int])
            getattr(lib, name).restype = ctypes.c_int
            return lib, name
    raise RuntimeError(f"No known launcher found in {path}")


def compute_bandwidth(M, K, N, t_us):
    total_bytes = (M * K * 2 + M * K + K * N + M * N * 2 + M * 4 + N * 4)
    return total_bytes / t_us * 1e6 / 1e9


def bench_one_variant(lib, launch_name, N, N_groups, K_blocks, dtype,
                      A_in, B_2ng, B_1ng, scaleB, rounds, iters, stream):
    A_i8 = torch.empty((M, K), dtype=torch.int8, device='cuda')
    scaleA = torch.empty(M, dtype=torch.float32, device='cuda')
    C = torch.empty((M, N), dtype=dtype, device='cuda')
    dtype_flag = 0 if dtype == torch.float16 else 1
    launcher = getattr(lib, launch_name)

    for _ in range(3):
        launcher(A_in.data_ptr(), B_2ng.data_ptr(), B_1ng.data_ptr(),
                 C.data_ptr(), A_i8.data_ptr(), scaleA.data_ptr(),
                 scaleB.data_ptr(), _NULL, M, N, K, N_groups, K_blocks,
                 stream.cuda_stream, dtype_flag)
    torch.cuda.synchronize()

    times = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(iters):
            launcher(A_in.data_ptr(), B_2ng.data_ptr(), B_1ng.data_ptr(),
                     C.data_ptr(), A_i8.data_ptr(), scaleA.data_ptr(),
                     scaleB.data_ptr(), _NULL, M, N, K, N_groups, K_blocks,
                     stream.cuda_stream, dtype_flag)
        torch.cuda.synchronize()
        t_us = (time.perf_counter() - t0) / iters * 1e6
        times.append(t_us)
    return times


def main():
    parser = argparse.ArgumentParser(description='Benchmark INT8 scaled_mm kernels')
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

    for dtype, dtype_name in [(torch.float16, 'fp16'), (torch.bfloat16, 'bf16')]:
        print(f"=== {dtype_name} ===")
        for N in N_VALUES:
            N_groups, K_blocks = N // 16, K // 64
            torch.manual_seed(42 + N)
            B_kn = torch.randint(-128, 127, (K, N), dtype=torch.int8)
            B_1ng = pack_b_int8_1ng_interleaved(B_kn).cuda()
            B_2ng = pack_b_int8_vmmac_fine_interleaved(B_kn).cuda()
            A_in = torch.randn((M, K), dtype=dtype, device='cuda') * 0.25
            scaleB = torch.randn(N, dtype=torch.float32, device='cuda') * 0.1

            t_base = bench_one_variant(lib_base, name_base, N, N_groups,
                                       K_blocks, dtype, A_in, B_2ng, B_1ng,
                                       scaleB, args.rounds, args.iters, stream)
            t_cand = bench_one_variant(lib_cand, name_cand, N, N_groups,
                                       K_blocks, dtype, A_in, B_2ng, B_1ng,
                                       scaleB, args.rounds, args.iters, stream)

            m_base, s_base = statistics.mean(t_base), statistics.stdev(t_base)
            m_cand, s_cand = statistics.mean(t_cand), statistics.stdev(t_cand)
            b_base = compute_bandwidth(M, K, N, m_base)
            b_cand = compute_bandwidth(M, K, N, m_cand)
            delta = (m_cand - m_base) / m_base * 100

            verdict = "REGRESSION" if delta > 1.0 else ("IMPROVEMENT" if delta < -1.0 else "neutral")
            print(f"  N={N:5d}: base={m_base:.1f}±{s_base:.1f}us ({b_base:.0f}GB/s)  "
                  f"cand={m_cand:.1f}±{s_cand:.1f}us ({b_cand:.0f}GB/s)  "
                  f"delta={delta:+.1f}% [{verdict}]")
        print()


if __name__ == '__main__':
    main()
