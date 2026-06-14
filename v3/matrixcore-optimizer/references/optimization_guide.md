# GPU Kernel Optimization Playbook for DCU K100 (gfx928)

Adapted from general GPU optimization principles with DCU-specific patterns.
All optimizations assume **warp size 64** and the **gfx928 architecture**.

---

## Optimization Tiers

Work through these roughly in order. Earlier tiers give larger gains with less risk.

### Tier 1: Tile Size Tuning

The single most impactful optimization. Tile dimensions control occupancy,
register pressure, and shared memory usage.

**What to try:**
- Sweep TM (tile M) through powers of 2: 64, 128, 256
- Sweep TN (tile N) through powers of 2: 64, 128, 256
- Sweep TK (tile K) through: 4, 8, 16, 32 (must match v_mmac K dimension)
- Try rectangular tiles for non-square matrices (e.g., 256×64 for tall-skinny)
- Larger tiles = better arithmetic intensity but higher register pressure

**DCU constraints:**
- LDS (shared memory) ≤ 64 KB per CU
- Register pressure: ≤ 256 VGPRs per wavefront (gfx928)
- 1024 threads max per block
- Practical limits: TM×TK×element_size + TN×TK×element_size < 48 KB (with double buffer)

**Typical gains:** 20-50%

### Tier 2: Shared Memory Tiling with DS_READ

Use `__shared__` memory to hold tiles, DS_READ for register reordering.

**Core pattern for a single K-iteration:**

```cpp
// 1. Load from global memory to shared memory (coalesced)
for (int i = 0; i < elems_per_thread; i++) {
    int idx = tid * elems_per_thread + i;
    sA[idx / TK][idx % TK] = A[global_offset + ...];
}
__syncthreads();

// 2. DS_READ: shared → registers in MMAC layout
__f32x4 reg_a = __builtin_amdgcn_ds_read_m32x8f32(LDS_F32(&sA[0]), 0);
// s_waitcnt handled by builtin

// 3. v_mmac: accumulate
acc = __builtin_amdgcn_mmac_f32_16x16x8f32(
    {reg_a[0], reg_a[1]}, {reg_b[0], reg_b[1]}, acc);

__syncthreads();
```

**DS_READ → MMAC mapping:**
- DS_READ M32x8B32 (f32) matches v_mmac K=8 — 4 floats/thread → 2 MMACs per tile
- DS_READ M32x16B16_ALT (f16/bf16) matches v_mmac K=16 — 8 halfs/thread → 4 MMACs per tile
- DS_READ M32x32B8 (int8) requires manual repacking for v_mmac K=32

**Typical gains:** 2-4× over naive global memory access

### Tier 3: Memory Access Optimization

**Coalesced global memory access:**
- Threads in a wavefront (64 threads) should access consecutive memory addresses
- For matmul A[M][K]: threads load along the K dimension (stride-1)
- For matmul B[K][N]: either load along N (stride-1) or transpose to B[N][K] in shared memory

**B transpose in shared memory:**
Store B as `sB[N][K]` (transposed from global B[K][N]). This makes both A and B reads
contiguous in shared memory, enabling `__builtin_memcpy` for single-instruction packing:

```cpp
// B transposed: sB[N_index][K_index]
// Loading from global B[K][N]:
sB[gn_local * TK + gk_local] = B[gk * N + gn];  // B[k][n] → sB[n][k]

// Then packing for MMAC: 4 consecutive bf16 at sB[(ns*16+row)*TK + kb]
__f32x2 b_pack;
__builtin_memcpy(&b_pack, &sB[(ns*16+row)*TK + kb], sizeof(__f32x2));
```

**Alignment:**
- 128-bit (16-byte) aligned loads are most efficient
- `float4` / `__f32x4` gives 128-bit loads naturally

**Shared memory bank conflicts:**
- gfx928 has 32 banks, 4 bytes wide
- For row-major access with stride = 32 (in floats), pad to 33 or 34 to avoid conflicts
- DS_READ handles much of the bank conflict avoidance automatically

**Typical gains:** 10-30%

### Tier 4: Double Buffering

Use two sets of shared memory buffers. While computing on tile K, asynchronously
load tile K+1 into the other buffer.

```cpp
__shared__ float sA[2][TM * TK];  // double buffered
__shared__ float sB[2][TN * TK];

int read_idx = 0, comp_idx = 1;

// Preload first tile into buffer 0
load_tile(A, B, sA[0], sB[0], k=0);
__syncthreads();

for (int kk = TK; kk < K; kk += TK) {
    // Start loading next tile into read buffer
    load_tile(A, B, sA[read_idx], sB[read_idx], kk);
    // Compute on current tile from comp buffer
    DS_READ_and_MMAC(sA[comp_idx], sB[comp_idx]);
    __syncthreads();
    // Swap buffers
    int tmp = read_idx; read_idx = comp_idx; comp_idx = tmp;
}
// Compute last tile
DS_READ_and_MMAC(sA[comp_idx], sB[comp_idx]);
```

**Typical gains:** 10-20% (overlaps compute with memory latency)

### Tier 5: Software Pipelining

Interleave global memory loads with MMAC computations to hide load latency.
This is the manual version of double buffering at the instruction level.

```cpp
// Pseudocode for pipelined inner loop:
for (int kk = 0; kk < K; kk += TK) {
    // Issue loads for tile K+1 (non-blocking in wavefront)
    if (kk + TK < K) {
        issue_global_loads_for_tile(kk + TK);
    }

    // DS_READ for tile K
    __f32x4 reg_a = ds_read(...);
    __f32x4 reg_b = ds_read(...);
    s_waitcnt lgkmcnt(0);  // wait for DS_READ

    // MMAC for tile K (overlaps with global loads still in flight)
    acc = v_mmac(reg_a, reg_b, acc);

    __syncthreads();
}
```

DCU does NOT have `cp.async` (NVIDIA Ampere+), so global → shared loads are still
synchronous within the wavefront. The pipelining benefit comes from overlapping
across different waves on the same CU.

**Typical gains:** 5-15%

### Tier 6: L2 Cache Swizzling / Tile Ordering

Reorganize the order in which thread blocks process tiles to maximize L2 cache reuse.

**Technique:** Group thread blocks along the K dimension:
- Process tile (0,0,k0), (0,0,k1), (0,0,k2), ... before moving to (0,1,k0)
- This keeps A matrix data in L2 cache across K iterations of the same M-tile

**Implementation:** Adjust blockIdx mapping so that K-adjacent blocks are launched
consecutively on the same CU.

**Typical gains:** 5-10% for large matrices where L2 is the bottleneck

---

## DCU-Specific Patterns

### Thread Block Configuration

```
One wavefront = 64 threads on DCU (vs 32 on NVIDIA)
Optimal thread block sizes:
  - 256 threads (4 wavefronts) — good balance for most GEMM
  - 512 threads (8 wavefronts) — higher occupancy, more shared memory pressure
  - 1024 threads (16 wavefronts) — maximum, needs large tile sizes

__launch_bounds__(1024) helps the compiler manage register allocation
```

### Tile-to-Wavefront Mapping

Each wavefront (64 threads) handles a 16×16 MMAC output block. For larger tiles:

```
256×128 tile with 1024 threads (16 wavefronts):
  M direction: 256/16 = 16 sub-blocks → 16 wavefronts handle M partitioning
  N direction: 128/16 = 8 sub-blocks → each wavefront handles 8 MMACs per K step
  Per wavefront: 8 accumulators (c0..c7), each a __f32x4

Wavefront mapping: wid = tid >> 6 (tid/64, 0..15)
  wid decides M-sub-block: ms = wid
  N-sub-blocks are all handled by the 64 threads within the WF
```

### Why 4 MMACs per DS_READ for F16/BF16

DS_READ M32x16 → 32×16 tile in shared memory. v_mmac handles 16×16. So for a
32-wide M dimension, you need 2 MMACs in M (upper 16 rows + lower 16 rows).
For a 32-wide N dimension, you need 2 MMACs in N. Total: 4 MMACs.

This is the pattern used in the high-performance HGEMM demo:
```cpp
#define FP16_MMAC(a, b, c0, c1, c2, c3) \
    c0=v_mmac(a.front, b.front, c0);    \
    c1=v_mmac(a.rear,  b.front, c1);    \
    c2=v_mmac(a.front, b.rear,  c2);    \
    c3=v_mmac(a.rear,  b.rear,  c3)
```

---

## Optimization Decision Flow

```
1. Profile: % peak compute vs % peak bandwidth
   ├── < 30% peak → Major restructuring needed (wrong tile sizes, bad coalescing)
   ├── 30-60% peak → Significant optimization headroom
   └── > 80% peak → Accept or try niche techniques

2. Check bottleneck: compute-bound or memory-bound
   ├── Compute-bound → Tier 3 (compute), Tier 1 (larger tiles for ILP)
   └── Memory-bound → Tier 2 (shared memory), Tier 3 (coalescing), Tier 4/5

3. For GEMM specifically: ALWAYS HBM memory-bound on K100
   → Focus on: shared memory tiling, DS_READ, B transpose, double buffering
   → Tile size optimization for highest arithmetic intensity

4. Stopping criteria:
   - INT8 streaming: 93%+ of peak HBM → Excellent, move on
   - BF16 streaming: 81%+ of peak HBM → Excellent, move on (updated from 75% after
     the 2-waitcnt ASM pipeline discovery, see Tier 12)
   - 85%+ of peak for workloads with data reuse → Excellent, move on
   - 3 consecutive experiments with <1% improvement → Plateau, move on (validated)
   - Per-kernel time budget exhausted → Move on
```

---

### Tier 7: K Sub-Stepping (TK=32 with two MMAC rounds)

For TK=32, process K in two 16-element substeps. Each substep loads 4 elements
per thread via memcpy and issues 8 MMACs (one per N sub-block). This doubles
arithmetic intensity per global load without increasing shared memory reads:

```
Total MMACs per K step = 2 (K substeps) × 8 (N sub-blocks) = 16 MMACs
Shared memory per wavefront = same as TK=16 (reuse same 32×16 blocks)
```

```cpp
for (int kk = 0; kk < K; kk += TK) {  // TK=32
    // Load A[TM][TK=32], B[TN][TK=32] to shared memory
    load_A_and_B(...);
    __syncthreads();

    // K sub-step 0: process k_off=0..15
    __f32x2 a0; __builtin_memcpy(&a0, &sA[a_base + kb], sizeof(__f32x2));
    // 8 MMACs with a0 against different N sub-blocks
    c0 = v_mmac_bf16(a0, b_from_sB[0], c0);
    // ... c1..c7 ...

    // K sub-step 1: process k_off=16..31
    __f32x2 a1; __builtin_memcpy(&a1, &sA[a_base + 16 + kb], sizeof(__f32x2));
    // 8 MMACs with a1
    c0 = v_mmac_bf16(a1, b_from_sB[0], c0);
    // ... c1..c7 ...

    __syncthreads();
}
```

**Typical gains:** 10-20% over TK=16 (fewer global loads per FLOP)

---

### Tier 11: INT8 W8A8 VPW — Fine-Grained Interleaved B Packing (93%+ Peak HBM)

For INT8 Tiny-M GEMM, the higher compute throughput of `v_mmac_i32_16x16x32_i8` (K=32 per
instruction, vs K=16 for BF16) combined with 1-byte elements pushes the achievable HBM
efficiency far beyond what is possible with BF16.

**Key differences from BF16 VPW (Tier 9):**

| Property | BF16 VPW | INT8 VPW |
|----------|----------|----------|
| MMAC instruction | `v_mmac_f32_16x16x16bf16` | `v_mmac_i32_16x16x32_i8` |
| K per MMAC | 16 | **32** |
| Data per MMAC per thread | 4 BF16 + 4 BF16 | 8 int8 + 8 int8 |
| B load per MMAC | `global_load_dwordx2` (8 bytes) | `global_load_dwordx4` (32 bytes) |
| Peak HBM achieved | ~75% (524 GB/s) | **93-96% (737-761 GB/s)** |

**Why INT8 VPW is so much more efficient:**

1. **Higher compute intensity per byte**: Each MMAC processes 32 K-elements (vs 16 for BF16),
   halving the number of B loads per output element for the same K dimension.

2. **Fewer total B-load transactions**: K=5120 ÷ 64 (K tile) = 80 K-blocks. Each K-block
   requires 2 B loads (one for k_off=0, one for k_off=32). INT8 uses `global_load_dwordx4`
   (32 bytes/thread) vs BF16's two `global_load_dwordx2` (16 bytes total/thread) — but
   BF16 needs 2× more K-blocks (32 vs 64 K-step), so total B bytes loaded are equal
   while INT8 throughput is 2× higher.

3. **B packing at v_mmac granularity**: Groups of 4 cg values × 16 rows × 32 bytes = 2048
   bytes per (K_block=64, N_group=16) tile. Within each tile, data is organized as
   `[cg=0..3][row=0..15][32_bytes]` for direct `global_load_dwordx4` per thread.

**Packed B layout for INT8 (one K_block=64 × N_group=16 tile, 1024 int8 = 1024 bytes):**

```
Tile layout: [cg=0..3][row=0..15][8 contiguous int8]
Thread (row=r, cg=c) reads 8 int8 at: tile_base + c*512 + r*32 (byte offset)
```

Each thread's `global_load_dwordx4` (32 bytes) reads 8 contiguous int8 values at
K-adjacent positions that perfectly feed one `v_mmac_i32_16x16x32_i8`.

**Correction fusion in GEMM epilogue (final36 pattern):**

For quantized models that require weight-offset correction:
```
C_final = C - scaleA[row] * sumA[row] * scaleB_corrected[col]
```

Instead of launching a separate correction kernel (extra kernel launch overhead + read+write
pass over C), fuse the correction into the GEMM epilogue:

```cpp
// In GEMM epilogue, when writing output:
float sa = scaleA[global_row];
float corr_term = sa * sumA[global_row];
for (int j = 0; j < 4; j++) {
    float val = (float)av[j] * sa * scaleB[n_col]
              - corr_term * scaleB_corrected[n_col];  // 1 extra FMA
    C[global_row * N + n_col] = __float2half(val);
}
```

This costs 1 additional FMA per output element but eliminates an entire kernel launch
(~2 µs overhead) plus a read+write pass over the full C matrix. **Result: +145 GB/s
(25% improvement) on the correction path** (581 → 726 GB/s).

**What does NOT work for INT8 VPW:**

- **Dual-stream GEMM**: Splitting N-groups across two streams causes HBM bus contention.
  Combined throughput is worse than single-stream.
- **Fusing quantize into GEMM via LDS**: For K=5120, the LDS needed exceeds 64 KB.
- **Register-based quantize fusion**: Would require ~200 VGPRs per thread, killing
  occupancy completely.
- **Packed fp16 stores**: INT8 MMAC produces stride-4 output that doesn't align with
  contiguous fp16 store instructions.

**Benchmark data (M=10, K=5120, N=17408, gfx928):**

| Configuration | Bandwidth (no correction) | Bandwidth (with correction) |
|--------------|--------------------------|----------------------------|
| INT8 VPW (final36) | **742.5 GB/s (93.8%)** | **726 GB/s (91.7%)** |
| BF16 VPW (Tier 9 memcpy) | 524 GB/s (75.1%) | N/A |
| BF16 VPW (Tier 12 asm) | 643 GB/s (81.2%) | N/A |

**Architectural ceiling:** 93-96% peak HBM is the practical limit for zero-reuse streaming
workloads on gfx928. The remaining 4-7% is consumed by:
- Epilogue computation (scale, correction, fp32→fp16 conversion) ~1-2%
- C matrix writes (write bandwidth is lower at 638 GB/s) ~1-2%
- Imperfect load-MMAC pipeline overlap ~1-2%
- HBM refresh cycles and bank conflicts ~1%

**Barrier optimization in quantize kernel:** Reducing barriers (4→3) or reducing threads
(1024→640) in the quantize kernel provides **negligible gain** (<0.1%) because quantize
is only ~2.5% of total end-to-end time. Focus optimization effort on the GEMM kernel.

---

### Tier 12: 2-Waitcnt ASM Pipeline for Tiny-M Streaming GEMM (524 → 643 GB/s Breakthrough)

For Tiny-M streaming GEMM where B data is loaded directly from global memory (no LDS),
the critical bottleneck is the load-to-MMAC scheduling within each K iteration.
The difference between a well-pipelined and poorly-pipelined loop is **134 GB/s (26%)**.

**The key insight:** You cannot use C-level variables across asm block boundaries
(because separate `asm volatile` blocks create compiler barriers and break register
allocation). All loads AND v_mmacs for one K iteration must be in a SINGLE asm block.
Within that block, stagger the loads so that:

1. B loads issue first (they take the longest — 4 B loads cover 4 ss blocks)
2. Some A loads issue (for the first v_mmac)
3. `s_waitcnt vmcnt(0)` — wait for these first 6 loads
4. Execute 1 v_mmac (uses B[0] and A[0])
5. Issue the remaining A loads NOW — they overlap with the v_mmac above
6. `s_waitcnt vmcnt(0)` — wait for the last 2 A loads
7. Execute the remaining 3 v_mmacs

**The correct 2-waitcnt pattern (verified at 643 GB/s):**

```cpp
// One K=64 iteration, all in a single asm volatile block:
asm volatile(
    // 4 B loads (ss=0..3, offset 0, 512, 1024, 1536 bytes from bp)
    "global_load_dwordx2 %[bp0], %[bp], off             slc    \n\t"
    "global_load_dwordx2 %[bp1], %[bp], off offset:512  slc    \n\t"
    "global_load_dwordx2 %[bp2], %[bp], off offset:1024 slc    \n\t"
    "global_load_dwordx2 %[bp3], %[bp], off offset:1536 slc    \n\t"
    // 2 A loads (for first v_mmac)
    "global_load_dwordx2 %[ap0], %[ap], off             slc          \n\t"
    "global_load_dwordx2 %[ap1], %[ap], off offset:32   slc          \n\t"
    "s_waitcnt vmcnt(0)                                 \n\t"
    "v_mmac_f32_16x16x16_bf16 %[acc], %[ap0], %[bp0], %[acc]  \n\t"
    // 2 more A loads (overlap with v_mmac above)
    "global_load_dwordx2 %[ap2], %[ap], off offset:64   slc          \n\t"
    "global_load_dwordx2 %[ap3], %[ap], off offset:96   slc          \n\t"
    "s_waitcnt vmcnt(0)                                 \n\t"
    "v_mmac_f32_16x16x16_bf16 %[acc], %[ap1], %[bp1], %[acc]  \n\t"
    "v_mmac_f32_16x16x16_bf16 %[acc], %[ap2], %[bp2], %[acc]  \n\t"
    "v_mmac_f32_16x16x16_bf16 %[acc], %[ap3], %[bp3], %[acc]  \n\t"
    : [bp0] "=v"(bp0), [bp1] "=v"(bp1), [bp2] "=v"(bp2), [bp3] "=v"(bp3),
      [ap0] "=v"(ap0), [ap1] "=v"(ap1), [ap2] "=v"(ap2), [ap3] "=v"(ap3),
      [acc] "+v"(acc)
    : [bp] "v"(bp), [ap] "v"(ap)
    : "memory");
bp += 0x800ULL; ap += 0x80ULL;
```

**Why the 1-waitcnt pattern is 26% slower:**

The naive approach issues ALL 8 loads, then `s_waitcnt vmcnt(0)`, then all 4 v_mmacs.
This means the v_mmac pipeline stalls completely while waiting for all loads to finish
— zero compute/memory overlap.

**Why 2x unrolling (4 → 8 B registers) is 14% slower:**

Processing 2 K-blocks in one C-loop iteration requires 8 B registers (bp0-3 + bq0-3)
instead of 4. The extra 32 VGPRs reduce the number of concurrent wavefronts per CU
from ~4 to ~3, reducing the GPU's ability to hide memory latency. **The optimal
configuration keeps VGPRs at 32-40 for Tiny-M GEMM.**

**What about s_clause?** Not supported on gfx928. The `s_clause` instruction does not
exist on this architecture. The hardware scheduler handles load bundling automatically.

**What about removing `slc` from A loads?** Tested at 642.81 GB/s (identical to 641.34
GB/s baseline). The `slc` cache hint on A loads has negligible impact because A is only
~100KB total and the strided access pattern doesn't benefit from L1 caching. The B loads
(80MB, streaming) dominate bandwidth utilization.

**Key results (M=10, K=5120, N=8192 BF16, gfx928):**

| Pattern | Bandwidth | vs Best |
|---------|-----------|---------|
| 2-waitcnt asm | **643 GB/s** | baseline |
| 1-waitcnt asm | 508 GB/s | -26% |
| 2x unroll (8 B regs) | 555 GB/s | -14% |
| 2 kb/iter (reuse regs) | 643 GB/s | ~0% (same as 2-waitcnt) |

---

## Anti-Patterns (What Does NOT Work on DCU)

1. **NVIDIA cp.async**: Not available. Use synchronous shared memory loads.
2. **NVIDIA ldmatrix / wmma**: Use DS_READ + v_mmac builtins.
3. **Triton's `tl.dot`**: Not available for DCU. Use raw HIP C++ with builtins.
4. **Warp-level primitives assuming warp=32**: `__shfl_xor` with 32 mask won't work
   correctly. Always use full 64-thread wavefront operations.
5. **Extremely large tile sizes** (512+): Register spill destroys performance.
6. **Too many wavefronts per block** with large shared memory: LDS overflow.
7. **`__syncthreads()` in inner loop when not needed**: Minimize synchronization points.
8. **Loading B in row-major [K][N] order**: Always transpose to [N][K] for contiguous reads.
   **Exception — Tiny-M streaming**: When M is so small (≤16) that B tiles have zero reuse
   across wavefronts, loading B through LDS adds overhead without benefit. See Tier 8 below.
9. **Forgetting `__restrict__`**: Critical for the compiler to optimize loads.
10. **Using `printf` in kernel**: Serializes wavefront execution on DCU.
11. **-O3 instead of -O2 + fast-math**: On gfx928, `-O3` provides zero measurable gain
    over `-O2` with the four fast-math flags. Can hurt by breaking hand-tuned schedules.
12. **Dual-stream for Tiny-M streaming GEMM**: Splitting N-groups across HIP streams
    creates HBM bus contention — both streams compete for the same bandwidth.
13. **Optimizing the quantize kernel for Tiny-M**: Quantize is only ~2.5% of total time.
    Barrier reduction and thread count tuning in quantize yield <0.1% end-to-end gain.
14. **s_clause on gfx928**: The `s_clause` instruction for bundling loads is NOT available
    on gfx928. Using it produces "instruction not supported on this GPU" error.
15. **Over-aggressive unrolling (>4 B registers)**: Adding extra B-load registers for
    multi-K-block unrolling increases VGPR count, which reduces concurrent wavefronts.
    The net effect is 13-14% bandwidth loss despite reduced loop overhead.
16. **A=1, B=1 correctness test**: Testing only with all-ones A and B matrices cannot
    detect B column-addressing bugs because all B values are uniform. Always include
    a test with non-uniform B values — B[n][k] = n (column-identifying pattern) with
    A=1 is the recommended diagnostic. Expected: C[row][col] = K * col.
17. **Wrong thr_off formula in packed B layout**: The v_mmac instruction maps thread
    (row, cg)'s B data to output column `(row&3)*4 + (row>>2)` (4×4 bit-transpose),
    NOT directly to `row`. Using `thr_off = cg*64 + row*4` reads B data for the wrong
    column. Correct: `thr_off = cg*64 + (row&3)*16 + (row>>2)*4`.

---
### Tier 8: Tiny-M GEMM — Direct Global Reads with 2-Sub-Step Fusion (M ≤ 16, streaming B)

When M is smaller than or equal to one MMAC M-dimension (16), every WF in a block
processes the SAME M rows. This means:

- **A is tiny** (M×K×2 ≤ 100KB for M=10, K=5120) — should stay in global memory
  where L1/L2 can cache it, NOT in LDS (see anti-patterns below)
- **B tiles have ZERO reuse** — each B tile is read exactly once, by exactly one WF,
  then never used again (streaming access pattern)

In this regime, the standard LDS-tiling advice for B is **counterproductive**.
Loading B through LDS adds `__syncthreads()` overhead, LDS write traffic, and an
extra LDS read without the reuse benefit that makes tiling pay off.

**What works — VP pattern (verified at 60% peak HBM on M=10, K=5120, N=8192 BF16):**

1. **No LDS, no __syncthreads** — Both A and B are loaded directly from global memory
   into registers. No shared memory at all. This avoids all synchronization overhead
   and keeps the critical path as short as possible.

2. **2-sub-step K fusion (K tile = 64, processed as two 32-K sub-steps)** — Within each
   outer K-block of 64 elements, load 8 B values (2 sub-steps × 4 BF16) and 4 A values
   (2 sub-steps × 4 BF16) before the corresponding MMACs. This provides enough
   memory-level parallelism (MLP) without blowing up VGPRs.

   ```cpp
   for (unsigned int kk = 0; kk < K; kk += 64) {
       #pragma unroll
       for (unsigned int k_off = 0; k_off < 64; k_off += 32) {
           unsigned int k0 = kk + k_off + kb;
           unsigned int k1 = kk + k_off + 16 + kb;

           // B loads: 8 individual ushort loads (sub-optimal but functional)
           __hip_bfloat16 bv0[4], bv1[4];
           bv0[0] = B[(k0+0)*N + b_col];  // 4 scattered ushort
           // ... bv0[1..3], bv1[0..3] ...
           __builtin_memcpy(&bp0, bv0, sizeof(__f32x2));
           __builtin_memcpy(&bp1, bv1, sizeof(__f32x2));

           // A loads: 2 x dwordx2 (A is [M][K], K-contiguous)
           __builtin_memcpy(&ap0, &A[a_base + k0], sizeof(__f32x2));
           __builtin_memcpy(&ap1, &A[a_base + k1], sizeof(__f32x2));

           // MMACs back-to-back
           acc = v_mmac_bf16(ap0, bp0, acc);
           acc = v_mmac_bf16(ap1, bp1, acc);
       }
   }
   ```

3. **[K][N] B layout** — B should be stored as B[K][N] (K-major, N-minor). This layout
   enables cross-lane N-coalescing: 16 consecutive rows within the same cg group read
   from consecutive N positions, creating 32 contiguous bytes (1 coalesced L1 transaction)
   per K offset. **[N][K] layout (N-major) is PROVEN WRONG** — it loses cross-lane
   coalescing and is 59% slower despite enabling contiguous dwordx2 loads per thread.

4. **Maximize grid blocks** — 128 blocks × 256 threads = 512 WFs. With 120 CUs, this
   yields ~4.3 WFs per CU, providing enough occupancy for latency hiding.

**The VGPR tradeoff (critical):**

VGPR count is a BALANCE, not a "lower is better" metric:
- **More VGPRs** = more data buffered in registers → fewer global memory round-trips → better
- **More VGPRs** = fewer concurrent wavefronts per CU → worse latency hiding → worse
- The sweet spot for Tiny-M GEMM is **32-40 VGPRs** (2-sub-step fusion with packed B)

**What does NOT work for Tiny-M:**

- **B in LDS**: Adds 80+ `__syncthreads()` per launch without reuse benefit. 2-4× slower.
- **4-sub-step fusion** (loading all 8 A+B operands before any MMAC): Increases VGPR count,
  reduces concurrent WFs, and eliminates the natural load-MMAC pipeline overlap. 12-19% slower.
- **A in LDS**: The `__syncthreads()` overhead (80 per launch) costs more than the redundant
  A global loads it saves. A is only 100KB total and gets reasonable L1/L2 cache hits.
  **+16% slower** than keeping A in global memory.
- **[N][K] B layout** (with or without K-padding): Loses cross-lane N-coalescing. Even though
  each thread gets contiguous dwordx2 loads, the 16 rows within a cg read from addresses
  K×2 bytes apart → all miss the same cacheline → 59% slower.
- **M=10 row skipping** (guarding B loads for invalid rows): The L1 cacheline is 128 bytes =
  16 rows × 8 bytes. Skipping rows 10-15 doesn't reduce cacheline fetches. Also, v_mmac
  cross-lane dependency means B values from ALL 16 rows are needed for valid output columns.

**Performance:** ~60% peak HBM (420 GB/s) achievable with this pattern alone on [K][N] layout.
The 8 individual ushort B loads and complex address computation (v_mad_u64_u32 chains) are
the bottleneck. See Tier 9 for the breakthrough that eliminates this bottleneck.

---

### Tier 9: Custom B Reordering at v_mmac Tile Granularity (Tiny-M Breakthrough)

This is the SINGLE MOST IMPORTANT optimization for Tiny-M GEMM. It achieved a **25% speedup**
(60% → 75% peak HBM) by eliminating all B address computation overhead and enabling
dwordx2 B loads with perfect cross-lane coalescing simultaneously.

**Core insight**: Reorder B offline (one-time CPU cost, not counted in compute time) so that
data within each v_mmac instruction's tile block is stored contiguously in the exact order
that threads need it during the kernel.

**v_mmac_f32_16x16x16bf16 data requirements:**
- 64 threads produce a 16×16 output tile (16 K values × 16 N values)
- row = lid & 15 (0..15), cg = lid >> 4 (0..3), kb = cg << 2 (K offsets 0,2,4,6)
- Each thread provides 4 BF16 values at K-adjacent positions for a specific output column
- **Critical — v_mmac output column mapping**: Thread (row=r, cg=c)'s B data maps to
  output column `(r&3)*4 + (r>>2)`, a 4×4 bit-transpose within the 16-column block.
  The cg parameter selects K partition, NOT output column group.
- Thread (row=r, cg=c) needs B values for **column `(r&3)*4 + (r>>2)`** at K offsets kb + {0,1,2,3}

**Packed B layout** (for one K_block=64 × N_group=16 tile, 1024 BF16 = 2048 bytes):

```
Tile layout: [sub_step=0..3][cg=0..3][row=0..15][4 contiguous BF16]

Byte layout within a tile (BF16 indices):
  ss=0, cg=0, rows 0..15: offsets 0, 4, 8, ..., 60   (16×4=64 BF16)
  ss=0, cg=1, rows 0..15: offsets 64, 68, ..., 124
  ss=0, cg=2, rows 0..15: offsets 128, 132, ..., 188
  ss=0, cg=3, rows 0..15: offsets 192, 196, ..., 252
  ss=1: offsets 256..507 (same internal ordering)
  ss=2: offsets 512..763
  ss=3: offsets 768..1019

Thread (row=r, cg=c) reads from:
  bp at ss=s: tile_base + s*256 + c*64 + r*4  (BF16 index)
              = tile_base + s*512 + c*128 + r*8  (byte offset)
```

**Key properties of this layout:**
1. **Per-thread K-contiguity**: Each thread's 4 BF16 values are at consecutive addresses
   → 1 `global_load_dwordx2` (8 bytes) instead of 4 × `global_load_ushort`
2. **Cross-lane N-coalescing**: Consecutive rows within same cg read from consecutive
   addresses (8 bytes apart) → all 16 rows occupy 128 bytes = 1 cacheline
3. **Zero runtime address computation**: Offsets are pre-computed simple arithmetic
   (`blk_base + ss*256 + cg*64 + row*4`). No v_mad_u64_u32, no v_lshlrev_b64,
   no v_add_co chains. **~44 instructions per sub-step eliminated.**

**CPU-side pack function** (one-time, time NOT counted in kernel benchmark):

```cpp
std::vector<__hip_bfloat16> pack_B_vmmac(
    const std::vector<__hip_bfloat16>& B_nk,  // [N][K_orig] input
    int N, int K_orig)
{
    int K_blocks = (K_orig + 63) / 64;
    int K_total = K_blocks * 64;
    std::vector<__hip_bfloat16> B_packed(N * K_total);

    for (int n = 0; n < N; n++) {
        int n_group = n / 16, n_local = n % 16;
        for (int kb = 0; kb < K_blocks; kb++) {
            int k_start = kb * 64;
            for (int ss = 0; ss < 4; ss++) {
                for (int cg = 0; cg < 4; cg++) {
                    int k_cg = k_start + ss * 16 + cg * 4;
                    int dst = ((n_group * K_blocks + kb) * 1024)
                            + ss * 256 + cg * 64 + n_local * 4;
                    for (int d = 0; d < 4; d++)
                        B_packed[dst + d] = B_nk[n * K_orig + (k_cg + d)];
                }
            }
        }
    }
    return B_packed;
}
```

**VPW kernel using packed B (correct thr_off):**

```cpp
for (unsigned int kk = 0; kk < K; kk += 64) {
    unsigned int blk_base = ng_base + (kk >> 6) * 1024;

    #pragma unroll
    for (unsigned int k_off = 0; k_off < 64; k_off += 32) {
        unsigned int ss_idx = k_off >> 4;  // 0 or 2
        unsigned int k0 = kk + k_off + kb;
        unsigned int k1 = kk + k_off + 16 + kb;

        // B: 2 x dwordx2 from packed layout (vs 8 x ushort in VP)
        // thr_off = cg*64 + (row&3)*16 + (row>>2)*4  (see K-partition read below)
        __f32x2 bp0, bp1;
        __builtin_memcpy(&bp0, &B[blk_base + ss_idx*256 + thr_off], 8);
        __builtin_memcpy(&bp1, &B[blk_base + (ss_idx+1)*256 + thr_off], 8);

        // A: 2 x dwordx2 (unchanged, A is [M][K])
        __f32x2 ap0, ap1;
        __builtin_memcpy(&ap0, &A[a_base + k0], 8);
        __builtin_memcpy(&ap1, &A[a_base + k1], 8);

        acc = v_mmac_bf16(ap0, bp0, acc);
        acc = v_mmac_bf16(ap1, bp1, acc);
    }
}
```

**Thread's B offset (thr_off) — the K-partition read model:**

The thread reads B data from its K partition (determined by cg) for its assigned
output column (determined by the v_mmac 4×4 bit-transpose). Within the packed B
tile, the K partition `cg` has all 16 columns' data at bf16 offsets `cg*64 + n_local*4`.
Since the assigned column is `n_local = (row&3)*4 + (row>>2)`:

```
thr_off (bf16 units) = cg * 64 + ((row & 3) * 4 + (row >> 2)) * 4
                      = cg * 64 + (row & 3) * 16 + (row >> 2) * 4
byte offset = B_base + thr_off * 2
```

**Results (M=10, K=5120, N=8192 BF16 on K100):**
- VP (no packing, [K][N]): 200.4μs, 420 GB/s, 60% peak
- VPW (packed B, K-split, 2-waitcnt inline asm): **131.0μs, 643 GB/s, 81% peak** — 53% faster than VP

**VPW PMC profile (hipprof --pmc):**
- VGPR: 32, SGPR: 32, LDS: 0
- ALU: 11% (clearly memory-bound, not compute-bound)
- L1 active: 54.6%, L1 stalled: 0.25%
- L2 hit rate: 13.5% (B data 80MB doesn't fit in 4MB L2)

**Why VPW + 2-waitcnt asm is the sweet spot (VGPR = 32):**

| Variant | Approach | Time (μs) | BW (GB/s) | Why better/worse |
|---------|----------|-----------|-----------|-----------------|
| VPW 2-waitcnt asm | Packed B, K-split, staggered loads | 131.0 | **643** | **BEST** — load/MMAC overlap |
| VPW 1-waitcnt asm | Packed B, all loads then all MMACs | 166.0 | 508 | No overlap, all 8 loads must finish first |
| VPW 2x unroll | 16 registers, 2 kb per iter | 152.0 | 555 | Extra VGPRs reduce concurrency |
| VPW memcpy | Packed B, compiler memcpy | 160.8 | 524 | Compiler can't schedule loads as well |
| VP (no packing) | [K][N] layout, ushort loads | 200.4 | 420 | 8× ushort + complex addr computation |

**The 2-waitcnt ASM pipeline** (see Tier 12) is responsible for the jump from 524 to 643 GB/s.

---

### Tier 10: Adversarial Optimization Loop with PMC Profiling

For systematic GPU kernel optimization, use an adversarial two-agent loop combined
with hardware performance counter profiling.

**Loop structure:**

```
1. OPTIMIZER agent: Generates/modifies kernel code
2. Compile & benchmark (WITHOUT hipprof, for accurate timing)
3. AUDITOR agent: Independently analyzes assembly and PMC data, identifies bottlenecks
4. Repeat with targeted optimization based on audit findings
```

**Profiling with hipprof --pmc:**

```bash
# Collect PMC counters (inflates kernel time ~10-15x, but PMC values are valid)
hipprof --pmc ./benchmark

# Read results from generated file
cat pmc_results_<pid>.txt
```

**Key PMC metrics to compare across kernel variants:**

| Metric | What it tells you |
|--------|-------------------|
| `vgpr count` | Register pressure — higher = more buffering but fewer WFs |
| `processed ALU instructions (%)` | Compute utilization — <15% = memory-bound |
| `L1 cache unit is active (%)` | L1 load traffic — lower is better for same work |
| `L1 cache unit is stalled (%)` | L1 backpressure — >1% indicates problem |
| `L2 cache hit rate (%)` | Cache effectiveness — low = streaming workload |
| `shared memory operation` | Whether LDS was used (0 = no LDS) |

**Important:** hipprof inflates kernel execution time ~10-15x. The TIMING values
under hipprof are WRONG — use them only for relative comparison between kernels
profiled in the same run. Always benchmark WITHOUT hipprof for accurate absolute
timing.

**Assembly analysis workflow:**

1. Compile with `-save-temps` to generate `.s` files
2. Find the kernel in `<file>-hip-amdgcn-amd-amdhsa-gfx928.s`
3. Search for `global_load_dwordx2` / `global_load_ushort` — count per iteration
4. Check `s_waitcnt vmcnt(N)` patterns — tight waits = load latency bottleneck
5. Check `v_mad_u64_u32` / `v_add_co_u32` chains — expensive address computation
6. Verify the compiler reused registers across sub-steps (good) vs allocated new ones (bad)

**Agent prompt template for auditor:**

```
Analyze kernel <name> in <file>. Read the assembly, PMC data, and source code.
1. How many global loads per K iteration? dwordx2 vs ushort?
2. Are loads for the next sub-step issued before MMACs for current sub-step?
3. What's the VGPR count? Is register spilling happening?
4. Is L1 stalled > 0.5%? If so, why?
5. What SPECIFIC bottleneck limits us from X% to (X+10)% peak?
```

**Agent prompt template for optimizer:**

```
Based on auditor findings, implement <kernel_name>. 
DO NOT change: grid config (128×256), packed B layout, MMAC instruction.
ONLY change: load ordering, sub-step count, register buffering strategy.
Must pass correctness check (<5% relative error vs CPU reference).
```
