# DCU K100 (gfx928) Roofline Performance Model

Measured on K500SM_AI hardware with DTK 26.04.

---

## Hardware Specifications

```
GPU:           K500SM_AI (gfx928)
Compute Units: 120
Clock:         1400 MHz (typical)
LDS per CU:    64 KB
VGPR per CU:   256 registers × 64 threads × 4 bytes = 64 KB
HBM:           ~1 TB/s theoretical peak
```

---

## Measured Compute Ceilings

| Precision | Theoretical Peak | Measured Peak | Utilization |
|-----------|-----------------|---------------|-------------|
| FP32      | 49 TFLOPS       | 42.5 TFLOPS   | 86.8%       |
| FP16/BF16 | 196 TFLOPS      | 170 TFLOPS    | 86.8%       |
| INT8      | 392 TOPS        | 335 TOPS      | 85.4%       |

The ~87% utilization for floating point types is typical for CDNA architecture
and represents the practical ceiling for heavily optimized kernels.

---

## Measured Memory Bandwidth

| Level | Read BW     | Write BW    | Notes                    |
|-------|-------------|-------------|--------------------------|
| HBM   | 792 GB/s    | 638 GB/s    | 77% / 62% of theoretical |
| L2    | 1244 GB/s   | —           | Cache bandwidth          |
| LDS   | 62.3 TB/s   | 124 TB/s    | Write BW = 2× Read BW    |

### Streaming Workload Ceilings (Zero Data Reuse)

For workloads where each data element is read exactly once (no caching benefit),
the practical HBM utilization ceiling varies by data type due to different
per-element load granularities:

| Workload | Data Type | Practical Ceiling | Achieved |
|----------|-----------|-------------------|----------|
| INT8 VPW (K=32/MMAC) | int8 | 93-96% (737-761 GB/s) | 742.5 GB/s verified |
| BF16 VPW (K=16/MMAC) | bf16 | ~75% (594 GB/s) | 524 GB/s verified |

The INT8 advantage comes from processing 32 K-elements per MMAC (vs 16 for BF16),
requiring half as many B-load transactions for the same K dimension. Combined with
1-byte elements, this pushes the streaming efficiency much closer to the raw HBM limit.

**Architectural ceiling breakdown** for INT8 VPW at 93.8% HBM:
- GEMM kernel only: ~96.1% of peak (761 GB/s)
- Quantize kernel: ~2.5% of total time (~3 µs out of ~120 µs)
- Epilogue (scale + convert): ~1-2%
- Remaining gap: HBM refresh cycles, bank conflicts, imperfect pipeline overlap

---

## Ridge Points (Arithmetic Intensity at Compute-Memory Boundary)

The ridge point is the arithmetic intensity where a kernel transitions from
memory-bound to compute-bound at each memory level:

```
AI_ridge = Peak_TFLOPS × 1000 / BW_GBps  (FLOPs/byte)
```

| Memory Level | FP32 Ridge | FP16 Ridge | INT8 Ridge |
|-------------|-----------|-----------|------------|
| **HBM**     | 53.7      | 214.6     | 423.0      |
| **L2**      | 34.2      | 136.7     | 269.3      |
| **LDS**     | 0.68      | 2.73      | 5.38       |

---

## Key Insight for GEMM

```
LDS ridge (FP16) = 2.73 FLOPs/byte → Almost ANY tile is compute-bound at LDS level
HBM ridge (FP16) = 214.6 FLOPs/byte → ALL practical GEMM tiles are HBM memory-bound
```

**Bottom line:** For GEMM on K100, the bottleneck is ALWAYS HBM bandwidth, never
LDS bandwidth and never compute throughput. Optimization goal: maximize arithmetic
intensity as seen from HBM.

**Exception — Tiny-M (M ≤ 16):** LDS-based tiling is COUNTERPRODUCTIVE because:
1. Each B tile is read exactly once (zero wavefront reuse) — LDS adds overhead without benefit
2. `__syncthreads()` overhead (80+ per launch) costs more than redundant A global loads
3. A matrix is tiny (<100 KB) and fits in L2 cache
4. Use VPW (no-LDS) approach with pre-packed B instead (see optimization_guide.md Tiers 8-11)

---

## Tile Size Analysis

Arithmetic intensity for a GEMM tile C[M×N] += A[M×K] × B[K×N] at HBM level:

```
AI_HBM = 2 × M × N × K / ((M×K + K×N + 2×M×N) × bytes_per_element)

As K → ∞: AI_inf = 2 × M × N / ((M + N) × bpe)
For square tiles (M=N): AI_inf = M / bpe
```

To become compute-bound at HBM:

| Precision | Ridge (HBM) | M_critical | Feasible? |
|-----------|------------|-----------|-----------|
| FP32      | 53.7       | 215       | 215×215 FP32 = 185 KB > LDS |
| FP16      | 214.6      | 429       | 429×429 FP16 = 368 KB |
| INT8      | 423.0      | 423       | 423×423 INT8 = 179 KB |

Pure compute-bound is NOT achievable with practical LDS sizes on K100.
We optimize for the highest AI within LDS constraints.

---

## Practical Tile Size Recommendations

### FP16/BF16 GEMM (highest throughput)

| TM  | TN  | TK  | AI (K→∞) | LDS Usage | Notes |
|-----|-----|-----|----------|-----------|-------|
| 128 | 128 | 16  | 64.0     | 4+4 KB   | Baseline, easy to implement |
| 128 | 128 | 32  | 64.0     | 8+8 KB   | Better K-reuse |
| 256 | 128 | 16  | 85.3     | 8+4 KB   | Good M-heavy config |
| 256 | 128 | 32  | 85.3     | 16+8 KB  | State-of-the-art |
| 256 | 256 | 16  | 128.0    | 8+8 KB   | Best AI, register pressure high |

For the 256×128×32 (TM×TN×TK) config:
- sA = 256×32 = 8192 elements × 2 bytes = 16 KB
- sB = 128×32 = 4096 elements × 2 bytes = 8 KB
- Total: 24 KB (well within 64 KB, room for double buffer)
- Threads: 1024 (16 wavefronts)

### FP32 GEMM (lower throughput, higher precision)

| TM  | TN  | TK  | LDS Usage |
|-----|-----|-----|-----------|
| 128 | 128 | 8   | 4+4 KB   |
| 128 | 64  | 8   | 4+2 KB   |
| 64  | 64  | 4   | 1+1 KB   | Small, many blocks |

### INT8 GEMM

| TM  | TN  | TK  | LDS Usage |
|-----|-----|-----|-----------|
| 256 | 128 | 32  | 8+4 KB   |
| 128 | 128 | 32  | 4+4 KB   |

**For Tiny-M (M ≤ 16):** LDS-based tiling is counterproductive (see optimization_guide.md
Tier 8). Use VPW (Vector-Packed-Wide) with no LDS — B is pre-packed offline and loaded
directly from global memory via `global_load_dwordx4` (32 bytes/thread). This achieves
93%+ peak HBM vs ~60% with LDS tiling for these dimensions.

---

## Throughput Prediction

For HBM-bound GEMM with tile sizes (TM, TN, TK):

```
Effective_AI = 2 × TM × TN × TK / ((TM×TK + TN×TK + 2×TM×TN) × bpe)
Achievable_TFLOPS = min(Peak_TFLOPS, Effective_AI × HBM_BW / 1000)
```

Example: FP16 GEMM, TM=256, TN=128, TK=16, bpe=2
```
Effective_AI = 2 × 256 × 128 × 16 / ((256×16 + 128×16 + 2×256×128) × 2)
             = 1048576 / ((4096 + 2048 + 65536) × 2)
             = 1048576 / 143360
             = 7.31 FLOPs/byte

Achievable_TFLOPS = min(170, 7.31 × 792 / 1000) = min(170, 5.79) = 5.79 TFLOPS
```

This is far below peak — confirming that GEMM is heavily HBM-bound. The optimizations
that improve Effective AI (larger tiles, data reuse) directly translate to throughput.

---

## Wavefront Occupancy

DCU K100 has 120 CUs. Each CU can run multiple wavefronts concurrently to hide latency.

```
Wavefronts per CU = 40 (typical max for gfx928)
WF per block = threads_per_block / 64
Max blocks per CU = 40 / (threads_per_block / 64)

Examples:
  64 threads/block  → 1 WF/block  → up to 40 blocks/CU
  256 threads/block → 4 WF/block  → up to 10 blocks/CU
  512 threads/block → 8 WF/block  → up to 5 blocks/CU
  1024 threads/block→ 16 WF/block → up to 2 blocks/CU
```

For GEMM, lower blocks/CU with more threads/block is usually better because of
shared memory reuse and reduced global synchronization overhead.

---

## Performance Optimization Formula

```
Speedup from larger tile:
  speedup = AI_new / AI_old = (TM_new / (TM_new + TN_new)) / (TM_old / (TM_old + TN_old))

Speedup from data type change:
  fp32 → fp16: AI doubles (2-byte vs 4-byte elements), 2× speedup
  fp16 → int8: AI doubles again, ~2× speedup
```
