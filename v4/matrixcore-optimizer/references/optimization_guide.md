# GPU Kernel Optimization Playbook for DCU K100 (gfx928)

Adapted from general GPU optimization principles with DCU-specific patterns.
All optimizations assume **warp size 64** and the **gfx928 architecture**.

---

# Part 1: Universal GPU Optimization Tiers

Work through these in order. Earlier tiers give larger gains with less risk.

---

## Tier 1: Tile Size Tuning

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

---

## Tier 2: Shared Memory Tiling with DS_READ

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

---

## Tier 3: Memory Access Optimization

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

**Alignment:** 128-bit (16-byte) aligned loads are most efficient. `__f32x4` gives 128-bit
loads naturally.

**Shared memory bank conflicts:**
- gfx928 has 32 banks, 4 bytes wide
- For row-major access with stride = 32 (in floats), pad to 33 or 34 to avoid conflicts
- DS_READ handles much of the bank conflict avoidance automatically

**Typical gains:** 10-30%

---

## Tier 4: Double Buffering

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

---

## Tier 5: Software Pipelining

Interleave global memory loads with MMAC computations to hide load latency.
DCU does NOT have `cp.async` (NVIDIA Ampere+), so global → shared loads are still
synchronous within the wavefront. The pipelining benefit comes from overlapping
across different waves on the same CU.

```cpp
for (int kk = 0; kk < K; kk += TK) {
    // Issue loads for tile K+1 (non-blocking)
    if (kk + TK < K) {
        issue_global_loads_for_tile(kk + TK);
    }
    // DS_READ for tile K
    __f32x4 reg_a = ds_read(...);
    __f32x4 reg_b = ds_read(...);
    s_waitcnt lgkmcnt(0);
    // MMAC for tile K (overlaps with global loads still in flight)
    acc = v_mmac(reg_a, reg_b, acc);
    __syncthreads();
}
```

**Typical gains:** 5-15%

---

## Tier 6: L2 Cache Swizzling / Tile Ordering

Reorganize the order in which thread blocks process tiles to maximize L2 cache reuse.

**Technique:** Group thread blocks along the K dimension:
- Process tile (0,0,k0), (0,0,k1), (0,0,k2), ... before moving to (0,1,k0)
- This keeps A matrix data in L2 cache across K iterations of the same M-tile

**Implementation:** Adjust blockIdx mapping so that K-adjacent blocks are launched
consecutively on the same CU.

**Typical gains:** 5-10% for large matrices where L2 is the bottleneck

---

## Tier 7: K Sub-Stepping (TK=32 with Two MMAC Rounds)

For TK=32, process K in two 16-element substeps. Each substep loads 4 elements
per thread via memcpy and issues MMACs. This doubles arithmetic intensity per
global load without increasing shared memory reads.

```cpp
for (int kk = 0; kk < K; kk += TK) {  // TK=32
    load_A_and_B(...);
    __syncthreads();

    // K sub-step 0: k_off=0..15
    __f32x2 a0; __builtin_memcpy(&a0, &sA[a_base + kb], sizeof(__f32x2));
    c0 = v_mmac_bf16(a0, b_from_sB[0], c0);
    // ... additional MMACs for other N sub-blocks ...

    // K sub-step 1: k_off=16..31
    __f32x2 a1; __builtin_memcpy(&a1, &sA[a_base + 16 + kb], sizeof(__f32x2));
    c0 = v_mmac_bf16(a1, b_from_sB[0], c0);
    // ...

    __syncthreads();
}
```

**Typical gains:** 10-20% over TK=16 (fewer global loads per FLOP)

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

DS_READ M32x16 → 32×16 tile in shared memory. v_mmac handles 16×16. For a
32-wide M dimension, need 2 MMACs in M (upper 16 + lower 16 rows).
For a 32-wide N dimension, need 2 MMACs in N. Total: 4 MMACs.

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
   - BF16 streaming: 81%+ of peak HBM → Excellent, move on
   - 85%+ of peak for workloads with data reuse → Excellent, move on
   - 3 consecutive experiments with <1% improvement → Plateau, move on
```

---

# Part 2: Situation-Specific Optimization Techniques

These techniques apply to specific workload characteristics, not all kernels.
They are labeled by the conditions under which they are useful.

---

## Technique S1: LDS-Free Streaming GEMM (for M ≤ 16, Zero B Reuse)

**When to apply:** M is smaller than or equal to one MMAC M-dimension (16), so every WF
in a block processes the SAME M rows. B tiles have ZERO reuse across wavefronts.

In this regime, standard LDS tiling for B is **counterproductive** — it adds
`__syncthreads()` overhead, LDS write traffic, and an extra LDS read without the
reuse benefit that makes tiling pay off.

**What works:**
1. No LDS, no `__syncthreads` — A and B loaded directly from global memory into registers
2. 2-sub-step K fusion: load operands for 2 MMACs before issuing, providing MLP without
   excessive VGPR pressure
3. [K][N] B layout (K-major, N-minor) for cross-lane N-coalescing

```cpp
for (unsigned int kk = 0; kk < K; kk += 64) {
    #pragma unroll
    for (unsigned int k_off = 0; k_off < 64; k_off += 32) {
        unsigned int k0 = kk + k_off + kb;
        unsigned int k1 = kk + k_off + 16 + kb;

        // B loads from packed layout
        __f32x2 bp0, bp1;
        __builtin_memcpy(&bp0, &B[blk_base + ss_idx*256 + thr_off], 8);
        __builtin_memcpy(&bp1, &B[blk_base + (ss_idx+1)*256 + thr_off], 8);

        // A loads (A is [M][K], K-contiguous)
        __f32x2 ap0, ap1;
        __builtin_memcpy(&ap0, &A[a_base + k0], 8);
        __builtin_memcpy(&ap1, &A[a_base + k1], 8);

        acc = v_mmac_bf16(ap0, bp0, acc);
        acc = v_mmac_bf16(ap1, bp1, acc);
    }
}
```

**What does NOT work for this regime:**
- B in LDS: adds synchronization overhead without reuse benefit
- 4-sub-step fusion: increases VGPR count, reduces concurrent WFs
- A in LDS: `__syncthreads` overhead exceeds savings from redundant A global loads
- [N][K] B layout: loses cross-lane N-coalescing

**VGPR tradeoff:** The sweet spot for Tiny-M streaming GEMM is typically 32-40 VGPRs.
More VGPRs = more data buffered (fewer memory round-trips) but fewer concurrent WFs
(worse latency hiding).

---

## Technique S2: B Matrix Pre-Packing at v_mmac Tile Granularity

**When to apply:** Using LDS-free streaming (S1) and B data is static/known pre-launch.

This eliminates all B address computation overhead and enables dwordx2 B loads with
perfect cross-lane coalescing simultaneously.

**Core insight:** Reorder B offline so that data within each v_mmac tile is stored
contiguously in the exact order threads need it.

**v_mmac_f32_16x16x16_bf16 data requirements:**
- 64 threads produce a 16×16 output tile
- row = lid & 15 (0..15), cg = lid >> 4 (0..3), kb = cg << 2 (K offsets 0,2,4,6)
- Each thread provides 4 BF16 values at K-adjacent positions for a specific output column
- Thread (row=r, cg=c)'s B data maps to output column `(r&3)*4 + (r>>2)` (4×4 bit-transpose)
- cg selects K partition, NOT output column group

**Packed B layout** (one K_block=64 × N_group=16 tile):
```
Tile layout: [sub_step=0..3][cg=0..3][row=0..15][4 contiguous elements]
Thread (row=r, cg=c) reads from:
  bp at ss=s: tile_base + s*256 + c*64 + r*4  (element index)
```

**Key properties:**
1. Per-thread K-contiguity: 4 values at consecutive addresses → 1 `global_load_dwordx2`
2. Cross-lane N-coalescing: consecutive rows → 128 bytes = 1 cacheline
3. Zero runtime address computation: offsets are simple arithmetic

**CPU-side pack function (one-time, not counted in kernel time):**

```cpp
std::vector<__hip_bfloat16> pack_B_vmmac(
    const std::vector<__hip_bfloat16>& B_nk, int N, int K_orig)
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

**thr_off formula** (accounts for v_mmac 4×4 bit-transpose column mapping):
```
thr_off (element units) = cg * 64 + ((row & 3) * 4 + (row >> 2)) * 4
                        = cg * 64 + (row & 3) * 16 + (row >> 2) * 4
```

---

## Technique S3: INT8 VPW — Fine-Grained Interleaved B Packing

**When to apply:** INT8 Tiny-M streaming GEMM where the higher compute throughput of
`v_mmac_i32_16x16x32_i8` (K=32 per instruction) combined with 1-byte elements pushes
HBM efficiency higher than BF16/fp16.

**Key differences from BF16 streaming:**

| Property | BF16 Streaming | INT8 Streaming |
|----------|---------------|----------------|
| MMAC instruction | `v_mmac_f32_16x16x16bf16` | `v_mmac_i32_16x16x32_i8` |
| K per MMAC | 16 | **32** |
| Data per MMAC per thread | 4 BF16 + 4 BF16 | 8 int8 + 8 int8 |
| B load per MMAC | `global_load_dwordx2` (8 bytes) | `global_load_dwordx4` (32 bytes) |

**Why INT8 VPW is more efficient:**
1. Higher compute intensity per byte: 32 K-elements per MMAC halves B-load transactions
2. Fewer total K-blocks for the same K dimension
3. B packing at v_mmac granularity enables `global_load_dwordx4` per thread

**Packed B layout for INT8** (one K_block=64 × N_group=16 tile):
```
Tile layout: [cg=0..3][row=0..15][8 contiguous int8]
Thread (row=r, cg=c) reads 8 int8 at: tile_base + c*512 + r*32 (byte offset)
```

**Correction fusion in epilogue:**

Instead of a separate correction kernel, fuse the correction into the GEMM epilogue:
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
plus a read+write pass over the full output matrix.

---

## Technique S4: 2-Waitcnt ASM Pipeline for Streaming GEMM

**When to apply:** Using global memory loads directly (no LDS) in a tight K-iteration
loop, and compiler-generated load ordering leaves the MMAC pipeline idle.

**The key insight:** All loads AND v_mmacs for one K iteration must be in a SINGLE
`asm volatile` block. Separate blocks create compiler barriers that break register
allocation. Within the single block, stagger the loads:

```
1. B loads issue first (longest latency)
2. Some A loads issue (for first v_mmac)
3. s_waitcnt vmcnt(0) — wait for these first loads
4. Execute 1 v_mmac
5. Issue remaining A loads — overlap with the v_mmac above
6. s_waitcnt vmcnt(0) — wait for last loads
7. Execute remaining v_mmacs
```

**The correct 2-waitcnt pattern:**
```cpp
asm volatile(
    // 4 B loads
    "global_load_dwordx2 %[bp0], %[bp], off             slc    \n\t"
    "global_load_dwordx2 %[bp1], %[bp], off offset:512  slc    \n\t"
    "global_load_dwordx2 %[bp2], %[bp], off offset:1024 slc    \n\t"
    "global_load_dwordx2 %[bp3], %[bp], off offset:1536 slc    \n\t"
    // 2 A loads (for first v_mmac)
    "global_load_dwordx2 %[ap0], %[ap], off             slc          \n\t"
    "global_load_dwordx2 %[ap1], %[ap], off offset:32   slc          \n\t"
    "s_waitcnt vmcnt(0)                                 \n\t"
    "v_mmac_f32_16x16x16_bf16 %[acc], %[ap0], %[bp0], %[acc]  \n\t"
    // 2 more A loads (overlap with v_mmac)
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
```

**Why the 1-waitcnt pattern is slower:** Issuing ALL loads, then `s_waitcnt vmcnt(0)`,
then all v_mmacs means the MMAC pipeline stalls completely while waiting — zero
compute/memory overlap.

**Why 2× unrolling (4→8 B registers) is slower:** Extra VGPRs reduce concurrent WFs
per CU. Optimal VGPRs for streaming GEMM: 32-40.

**About s_clause:** Not supported on gfx928. The hardware scheduler handles load bundling
automatically.

---

## Technique S5: Adversarial Optimization Loop with PMC Profiling

**When to apply:** Systematic tuning beyond obvious gains, or unclear bottleneck.

**Loop structure:**
```
1. OPTIMIZER agent: Generates/modifies kernel code
2. Compile & benchmark WITHOUT hipprof (accurate timing)
3. AUDITOR agent: Independently analyzes assembly and PMC data
4. Compile with -save-temps to get assembly
5. Profile with hipprof --pmc for PMC counters
6. Repeat with targeted optimization based on audit findings
```

**Profiling commands:**
```bash
# Collect PMC counters (inflates timing ~10-15x, PMC values valid)
hipprof --pmc ./benchmark

# Read results
cat pmc_results_<pid>.txt
```

**Key PMC metrics:**

| Metric | What it tells you |
|--------|-------------------|
| `vgpr count` | Register pressure — higher = more buffering but fewer WFs |
| `processed ALU instructions (%)` | <15% = memory-bound |
| `L1 cache unit is active (%)` | Lower is better for same work |
| `L1 cache unit is stalled (%)` | >1% indicates problem |
| `L2 cache hit rate (%)` | Low = streaming workload |
| `shared memory operation` | Whether LDS was used (0 = no LDS) |

**Important:** hipprof inflates kernel execution time ~10-15×. TIMING values under
hipprof are WRONG for absolute numbers — use standard benchmarks for timing.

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
5. What SPECIFIC bottleneck limits us from current to next performance level?
```

**Agent prompt template for optimizer:**
```
Based on auditor findings, implement <kernel_name>.
DO NOT change: grid config, packed B layout, MMAC instruction.
ONLY change: load ordering, sub-step count, register buffering strategy.
Must pass correctness check against CPU reference.
```

---

## Anti-Patterns (What Does NOT Work on DCU)

### Universal Anti-Patterns

1. **NVIDIA cp.async**: Not available. Use synchronous shared memory loads.
2. **NVIDIA ldmatrix / wmma**: Use DS_READ + v_mmac builtins.
3. **Warp-level primitives assuming warp=32**: `__shfl_xor` with 32 mask won't work
   correctly. Always use full 64-thread wavefront operations.
4. **Extremely large tile sizes** (512+): Register spill destroys performance.
5. **Too many wavefronts per block** with large shared memory: LDS overflow.
6. **`__syncthreads()` in inner loop when not needed**: Minimize synchronization points.
7. **Loading B in row-major [K][N] order** (for LDS-based GEMM): Transpose to [N][K]
   for contiguous reads.
8. **Forgetting `__restrict__`**: Critical for the compiler to optimize loads.
9. **Using `printf` in kernel**: Serializes wavefront execution on DCU.
10. **-O3 instead of -O2 + fast-math**: On gfx928, `-O3` provides zero measurable gain
    over `-O2` with the four fast-math flags. Can hurt by breaking hand-tuned schedules.

### Situation-Specific Anti-Patterns

11. **B in LDS for Tiny-M streaming GEMM**: When M ≤ 16 and B tiles have zero reuse
    across wavefronts, LDS adds overhead without benefit.
12. **Dual-stream for streaming GEMM**: Splitting across HIP streams creates HBM bus
    contention. Combined throughput is worse than single-stream.
13. **Optimizing quantize kernel when it's <3% of total time**: Focus on the GEMM kernel.
14. **s_clause on gfx928**: Instruction not available. Hardware handles load bundling.
15. **Over-aggressive unrolling (>4 B registers)**: Extra VGPRs reduce concurrent WFs.
16. **A=1, B=1 correctness test**: Cannot detect column-addressing bugs. Always include
    non-uniform B test (B[n][k] = n with A=1).
17. **Wrong thr_off formula in packed B**: Must use `(row&3)*16 + (row>>2)*4`,
    NOT `row*4`. The v_mmac 4×4 bit-transpose determines column mapping.
