---
name: matrixcore-optimizer
description: |
  This skill enables writing high-performance GPU kernels on Sugon K100 DCU accelerators using MatrixCore (TensorCore equivalent) instructions. Use this skill whenever the user wants to:
  - Write or optimize GEMM/matrix multiply kernels on DCU/K100 hardware
  - Use v_mmac instructions (MatrixCore/TensorCore) for accelerated matrix operations
  - Optimize GPU kernels with tiling, double buffering, software pipelining, or swizzling
  - Test or verify MatrixCore correctness with fp32, fp16, bf16, or int8 data types
  - Debug DCU gfx928 kernel performance or correctness issues
  - Port CUDA TensorCore code to AMD HIP/DCU MatrixCore
  - Profile or benchmark GEMM performance on Sugon DCU hardware
  This skill should be used for any task involving DCU GPU kernel development, MatrixCore programming, or high-performance AMD HIP kernel optimization.
---

# DCU MatrixCore GPU Kernel Development (Sugon K100 / gfx928)

This skill covers DCU GPU kernel development using the **MatrixCore** instruction set
(equivalent to NVIDIA Tensor Cores). Part 1 covers universal DCU development knowledge.
Part 2 catalogs situation-specific optimization techniques. Part 3 indexes reference files.

---

# Part 1: Universal DCU GPU Development Knowledge

## Environment & Platform

```
GPU:       K500SM_AI (gfx928), Sugon DCU
Compiler:  hipcc (dcc 25.10.0-0, based on clang 17.0.0)
Toolkit:   DTK 26.04
Platform:  AMD CDNA (gfx928)
```

**Compile command:**
```bash
hipcc -std=c++17 --offload-arch=gfx928 -O2 \
  -fno-honor-nans -fno-honor-infinities \
  -fno-signed-zeros -fno-trapping-math \
  -shared -fPIC -o <output>.so <source>.cpp
```

**Critical:** `-O2` with the four fast-math flags above is sufficient for peak performance.
`-O3` provides **no measurable gain** over `-O2` with these flags on gfx928, and can
sometimes hurt by enabling aggressive loop transformations that break hand-tuned schedules.

**Critical differences from NVIDIA CUDA:**

| Feature | NVIDIA (CUDA) | DCU (AMD HIP) |
|---------|--------------|---------------|
| Wavefront/Warp size | 32 | **64** |
| TensorCore API | wmma / mma | **v_mmac builtins** |
| Matrix load | ldmatrix | **DS_READ builtins** |
| Shared memory load | cp.async (Ampere+) | Sync load + ds_read reorder |
| MFMA support | N/A | **Not on gfx928**, use MMAC + sw writeback |
| i4/u4 support | Yes (SM80+) | **Not on gfx928** |
| TMA | Yes (H100+) | Not available |

---

## Register Types

**MUST use clang native vectors, NOT HIP float4/int4.** HIP's `float4`/`make_float4()` are
structs, not vectors. Using them with `"+v"` inline asm constraint produces
`"don't know how to handle tied indirect register inputs"`.

```cpp
typedef float __f32x4 __attribute__((__vector_size__(16)));  // 4×f32, 128-bit
typedef float __f32x2 __attribute__((__vector_size__(8)));   // 2×f32, 64-bit
typedef int   __i32x4 __attribute__((__vector_size__(16)));  // 4×i32
```

---

## Data Packing Patterns

### FP16 (4 half values → __f32x2)

```cpp
__half ha[4];
ha[0] = __float2half(v0); ha[1] = __float2half(v1);
ha[2] = __float2half(v2); ha[3] = __float2half(v3);
__f32x2 packed;
__builtin_memcpy(&packed, ha, sizeof(__f32x2));
```

### BF16 (4 bf16 values → __f32x2)

```cpp
__hip_bfloat16 ba[4];
ba[0] = __hip_bfloat16(v0); ba[1] = __hip_bfloat16(v1);
ba[2] = __hip_bfloat16(v2); ba[3] = __hip_bfloat16(v3);
__f32x2 packed;
__builtin_memcpy(&packed, ba, sizeof(__f32x2));
```

### INT8/UINT8 (8 bytes → long)

```cpp
long pack_8i8(int8_t v[8]) {
    long r = 0;
    uint8_t* p = (uint8_t*)&r;
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)v[i];
    return r;
}
```

---

## Quick Start: Testing MatrixCore Correctness

The first step when working with MatrixCore is always to verify basic MMAC instruction
correctness. The register types and data packing patterns are covered above; the complete
instruction catalog is in `references/mmac_instructions.md`.

**Testing methodology:** Test each instruction type with a single kernel launch (64 threads,
16×16 output). The basic pattern: allocate a 16×16 matrix, run one MMAC instruction per
thread, verify against a CPU-computed reference. Use the verification tolerances in the
table below. A pre-built test harness is available at `scripts/verify_mmac.cpp` — compile
and run it to validate all 7 MMAC instruction types on your hardware:

```bash
cd scripts && hipcc -std=c++17 --offload-arch=gfx928 -O2 -o verify_mmac verify_mmac.cpp
./verify_mmac
```

Expected: All 7 tests PASS.

---

## MMAC Instruction Reference

See `references/mmac_instructions.md` for the complete instruction catalog with per-type
kernel templates. Summary of available instructions on gfx928:

| Instruction | M×N×K | Input | Accumulator | Per-thread Input |
|------------|-------|-------|-------------|-----------------|
| `v_mmac_f32_16x16x4_f32` | 16×16×4 | f32 | f32 | 1 f32 + 1 f32 |
| `v_mmac_f32_16x16x8_f32` | 16×16×8 | f32 | f32 | 2 f32 + 2 f32 |
| `v_mmac_f32_16x16x8_tf32` | 16×16×8 | tf32 | f32 | 2 f32 + 2 f32 |
| `v_mmac_f32_16x16x16_f16` | 16×16×16 | f16 | f32 | 4 f16 + 4 f16 |
| `v_mmac_f32_16x16x16_bf16` | 16×16×16 | bf16 | f32 | 4 bf16 + 4 bf16 |
| `v_mmac_i32_16x16x32_i8` | 16×16×32 | int8 | i32 | 8 i8 + 8 i8 |
| `v_mmac_i32_16x16x32_u8` | 16×16×32 | uint8 | i32 | 8 u8 + 8 u8 |

**Threading model:** All 64 threads in a wavefront cooperate to compute one 16×16 output block.
`tid = threadIdx.x` (0..63), `row = tid % 16`, `cg = tid / 16` (0..3). The `cg` parameter
selects the **K partition** (K positions cg×4+0..3 within each 16-K sub-step),
NOT the output column group.

**Instructions NOT available on gfx928:** `v_mfma_*`, `v_mmac_i32_16x16x64_i4`/`_u4`, fp8 variants.
To get MFMA-style contiguous output: compute with v_mmac, then write back using the MFMA layout.

---

## DS_READ: Shared Memory to Register Data Movement

DS_READ reorders data from shared memory into registers in the layout that v_mmac expects.
This is the DCU equivalent of NVIDIA's ldmatrix instruction.

**Key rules:**
- Always use `s_waitcnt lgkmcnt(0)` after DS_READ before consuming registers
- Use byte offsets (not element offsets) for inline asm
- For f16: always use `ds_read_m32x16_b16_alt` (non-ALT has lane 60-63 hardware bug on gfx928)
- DS_READ groups 64 threads into 4 blocks (block = tid/16)

**Quick usage:**
```cpp
// f32: DS_READ_M32x8_B32 → 4 floats per thread, ready for v_mmac K=8
__builtin_amdgcn_ds_read_m32x8f32(LDS_F32(&sm[0]), 0);

// f16: DS_READ_M32x16_B16_ALT → 8 halfs per thread (as float4)
asm volatile("ds_read_m32x16_b16_alt %0, %1 offset:0\n\ts_waitcnt lgkmcnt(0)"
             : "=v"(reg) : "v"(ptr));
```

See `references/ds_read_instructions.md` for the complete DS_READ catalog and data layout formulas.

---

## v_mmac Output Column Mapping (Critical for Correctness)

The v_mmac instruction maps each thread's B data to a specific output column via a
**4×4 bit-transpose** within each 16-column output block:

```
output_column = (row & 3) * 4 + (row >> 2)
```

Where `row = tid % 16` (0..15). This mapping is **self-inverse**: f(f(row)) = row.

The cg parameter determines which **K partition** the thread handles (K positions cg×4+0..3),
NOT which output column group the results go to.

### MMAC (Stride-4) vs MFMA (Contiguous) Writeback

v_mmac produces **non-contiguous** output (stride-4 pattern). Each thread's `__f32x4` accumulator
writes to 4 columns spaced 4 apart:

```cpp
// MMAC writeback: V0,V1,V2,V3 → columns cg*4+0, cg*4+4, cg*4+8, cg*4+12
C[row * N + bn + cg * 4 + 0]  = acc[0];
C[row * N + bn + cg * 4 + 4]  = acc[1];
C[row * N + bn + cg * 4 + 8]  = acc[2];
C[row * N + bn + cg * 4 + 12] = acc[3];
```

MFMA-style contiguous output through software writeback:
```cpp
// MFMA writeback: V0..V3 → contiguous columns cg*4+0..3
C[row * N + bn + cg * 4 + 0] = acc[0];
C[row * N + bn + cg * 4 + 1] = acc[1];
C[row * N + bn + cg * 4 + 2] = acc[2];
C[row * N + bn + cg * 4 + 3] = acc[3];
```

### Packed B thr_off Formula

When using pre-packed B layout (see Technique B in Part 2), the thread's B offset must
select data for the output column `(row&3)*4 + (row>>2)` within the correct K partition:

```
thr_off = cg * 64 + ((row & 3) * 4 + (row >> 2)) * 4    // in elements
byte_offset = B_base + thr_off * sizeof(element)
```

Using the wrong formula (e.g., `row` directly instead of the bit-transpose) produces
incorrect results for all non-uniform B patterns.

---

## Roofline Model Summary

See `references/roofline_model.md` for the complete analysis. Key numbers:

```
Measured Ceilings (gfx928):
  FP32:      42.5 TFLOPS  (86.8% of peak)
  FP16/BF16: 170 TFLOPS   (86.8% of peak)
  INT8:      335 TOPS     (85.4% of peak)
  HBM BW:    792 GB/s read, 638 GB/s write

For GEMM: always HBM memory-bound at practical tile sizes.
Optimization goal: maximize effective arithmetic intensity at HBM level.
```

**True hardware ceiling:** For any kernel that does actual computation, the practical
ceiling is the copy bandwidth (pure read+write, no compute). On K100 this is ~829 GB/s
for int8. A GEMM kernel doing real computation will never exceed the copy bandwidth.
The gap between GEMM and copy (~6%) cannot be eliminated — it comes from kernel launch
overhead, epilogue compute, and memory controller scheduling.

---

## Verification Tolerances

| Data Type | Tolerance | Rationale |
|-----------|-----------|-----------|
| f32 (K=4,8) | `rel_tol = 1e-5` | Full float precision |
| tf32 (K=8) | `rel_tol = 0.005` (0.5%) | 10-bit mantissa |
| f16 (K=16) | `rel_tol = 1e-3` (0.1%) | 10-bit mantissa |
| bf16 (K=16) | `rel_tol = 0.02` (2%) | 7-bit mantissa |
| int8/uint8 | Exact comparison | Integer arithmetic |

---

## Development Workflow

### Phase 1: Correctness First
Write a minimal kernel that does ONE MMAC instruction (no tiling), verify the 16×16 output
matches a CPU reference. Start with the smallest K (K=4 for f32, K=16 for f16, K=32 for int8).

### Phase 2: Shared Memory Tiling
Use `__shared__` memory to hold tiles, load with DS_READ instructions, then accumulate
across the K dimension with multiple MMAC instructions. See `references/optimization_guide.md`
for tile size recommendations based on the roofline model.

### Phase 3: Advanced Optimizations
- **Double buffering**: Use two shared memory buffers, compute on one while loading the next
- **Software pipelining**: Interleave global loads with MMAC computations
- **Swizzling**: Reorder shared memory layout to avoid bank conflicts
- **B transpose**: Store B as [N][K] in shared memory for coalesced reads
- **Epilogue fusion**: Fuse post-GEMM corrections into the GEMM epilogue to eliminate extra
  kernel launches and memory passes

### Phase 4: Profile-Guided Tuning
Use the roofline model to determine if the kernel is compute-bound or memory-bound,
then apply targeted optimizations. Profile with PMC counters (`hipprof --pmc`) to
identify specific bottlenecks (register spilling, cache stalls, etc.).

---

## Optimization Workflow for a Specific Algorithm

When asked to optimize a numerical algorithm using MatrixCore, follow this 6-step
process:

### Step 1: Characterize
- What are the input/output dimensions? (M, N, K)
- What data types are used? (fp32, fp16, bf16, int8)
- Is it compute-bound or memory-bound? (check arithmetic intensity vs roofline ridge points)

### Step 2: Choose instruction
- Pick the right v_mmac variant based on data type and K dimension
- fp16/bf16 nearly always win on throughput for large matrices

### Step 3: Design tile sizes
- Use the roofline model to pick TM, TN, TK
- Constraints: LDS ≤ 64KB, register pressure ≤ 256 VGPRs
- Start conservative (128×128, TK=16) and tune up

### Step 4: Implement in layers
1. Global → shared memory load (coalesced)
2. DS_READ reorder into MMAC-ready registers
3. MMAC accumulation loop over K dimension
4. Writeback to global memory with correct output layout

### Step 5: Iteratively optimize
- Measure throughput → compute % of roofline
- If memory-bound: improve coalescing, prefetch, swizzle
- If compute-bound: increase tile size, fuse epilogue, reduce instructions

### Step 6: Profile on each change
- Always compare against the baseline
- Record throughput, latency, VRAM usage
- Revert if correctness fails or if throughput regresses by >1%

---

## Code Commenting Discipline for ASM Optimization

When working with inline assembly pipelines, **always record design rationale in the code**.
Without embedded reasoning, future readers will not understand WHY specific instruction
sequences were chosen.

**What to document:**
1. **File header**: Experiment goal, architectural constraints being tested, expected outcomes
2. **Above each kernel function**: ASM pipeline diagram showing issue order, waitcnt placement,
   which loads feed which MMACs. Explain WHY the pipeline is structured this way.
3. **Inline within asm templates**: Brief comments on cache hints, load ordering, offset choices
4. **Failed approaches**: Document WHY an approach failed at the failure site — future readers
   will not have access to conversation history

**Example structure:**
```cpp
// Experiment: <one-line summary>
// ============================================================================
// Optimization context: <current best, remaining bottleneck>
// Critical constraint: <e.g., load queue depth, VGPR limit>
// Design rationale: <why this approach>
// Hypothesis: <predicted result>
//
// Pipeline diagram:
//   Issue:  [B0 B1 B2 B3][A0 A1 A2]           ← fill load queue
//   Wait:   s_waitcnt vmcnt(0)
//   Compute: v_mmac(ap0,bp0) → issue A3 →
//            v_mmac(ap1,bp1) →
//   Wait:   s_waitcnt vmcnt(0)
//   Compute: v_mmac(ap2,bp2) + v_mmac(ap3,bp3)
// ============================================================================
```

---

## Universal Common Pitfalls

These apply to virtually all DCU kernel development:

1. **Using HIP float4 instead of clang vector types**: `float4`/`make_float4()` are structs,
   not vectors. Inline asm "+v" constraint WILL fail. Always use `__f32x4`.

2. **Missing `s_waitcnt lgkmcnt(0)` after DS_READ**: Data not ready → garbage results.

3. **Element offset instead of byte offset in DS_READ asm**: Must use `tid * 8 * sizeof(float)`,
   not `tid * 8`.

4. **Using b16 instead of b16_alt for f16**: `ds_read_m32x16_b16` has a hardware bug on
   lanes 60-63 in gfx928. ALWAYS use `ds_read_m32x16_b16_alt`.

5. **Incorrect B matrix indexing**: ALL v_mmac instructions use `B[K_index][tid%16]`
   (lane swizzle convention). B loading uses the row index, not the column index.

6. **Forgetting __restrict__**: Without it, the compiler assumes pointer aliasing and
   blocks critical optimizations including load reordering.

7. **Wrong block/grid dimensions**: 64 threads = 1 wavefront. Each MMAC uses all 64
   threads cooperatively. Don't launch with fewer threads per block.

8. **v_mfma not available on gfx928**: Use v_mmac with manual MFMA writeback (see
   Output Column Mapping section) if contiguous output is needed.

9. **-O3 over -O2 with fast-math**: On gfx928, `-O3` provides **zero measurable gain**
   over `-O2` when the four fast-math flags are used. `-O3` can sometimes hurt by
   applying aggressive loop transformations that break hand-tuned schedules.

10. **VGPR as "lower is better"**: WRONG. More VGPRs cache more data in registers,
    reducing external loads. But too many VGPRs reduce concurrent WFs and hurt latency
    hiding. VGPR count is a BALANCE — the sweet spot depends on workload characteristics.

11. **ctypes FFI with mixed int/pointer args on x86-64**: When calling HIP kernels
    from Python via ctypes, all arguments are padded to 8-byte slots. Declare all
    parameters as `[ctypes.c_void_p] * N` to avoid ABI misalignment.

12. **Compiler already generates optimal micro-instructions**: At -O2, hipcc/clang 17
    automatically generates `v_max3_f32` (hardware 3-way max), `v_med3_f32` (hardware
    clamp replacing fmin+fmax), `v_fma_mix_f32` (fused fp16 multiply-add), and packed
    store instructions. Always audit generated assembly before writing explicit intrinsics.

13. **Kernel-vs-kernel validation hides bugs**: Validating against another kernel (Triton,
    cuBLAS, etc.) masks errors where both share the same format assumption. Always
    validate against an **independent CPU reference** (numpy, naive loop).

14. **A=1,B=1 is insufficient for correctness testing**: All-ones tests cannot detect
    column-addressing bugs because all B values are uniform. Include a test with
    **non-uniform B values** — `B[n][k] = n` (column-identifying pattern) with `A=1`
    is the recommended diagnostic. Expected: `C[row][col] = K * col`.

15. **"memory" clobber on loads ≠ register constraints on barriers**: B load inline
    asm should keep the `"memory"` clobber to prevent the compiler from reordering
    other loads before B loads. Barrier inline asm should use register constraints
    (`:: "v"(reg)`) instead of `"memory"` to allow interleaving ALU operations
    with the wait. These serve opposite purposes and are both optimal.

---

# Part 2: Situation-Specific Optimization Techniques

These techniques apply to specific workload patterns, not every kernel. Profile first,
then select the relevant techniques based on the workload characteristics.

---

## Technique A: LDS-Free Streaming GEMM (for Very Small M)

**When to apply:** M is small enough that every wavefront processes the same M rows,
so B tiles have zero reuse across wavefronts, and A fits in L2 cache (typically M ≤ 16).

**Core insight:** Loading B through LDS adds `__syncthreads()` overhead and LDS write traffic
without the reuse benefit that makes tiling worthwhile — each B tile is read exactly once.

**What works:**
- No LDS, no `__syncthreads` — A and B loaded directly from global memory into registers
- [K][N] B layout (K-major, N-minor) for cross-lane N-coalescing
- 2-sub-step K fusion: load operands for 2 MMACs before issuing them, providing MLP without
  excessive VGPR pressure
- Maximize grid blocks for occupancy-based latency hiding

**What does NOT work:**
- B in LDS: adds synchronization overhead without reuse benefit
- 4-sub-step fusion (load all operands before any MMAC): increases VGPR count, reduces
  concurrent WFs, eliminates natural load-MMAC pipeline overlap
- A in LDS: `__syncthreads` overhead costs more than redundant A global loads when A is
  small enough for L1/L2 cache hits
- [N][K] B layout: loses cross-lane coalescing despite enabling contiguous per-thread loads

**Reference:** `references/optimization_guide.md` Tier 8 for detailed implementation.

---

## Technique B: B Matrix Pre-Packing at v_mmac Tile Granularity

**When to apply:** Using LDS-free streaming GEMM (Technique A), and B data is static/known
before kernel launch (e.g., model weights loaded once at startup).

**Core insight:** Reorder B offline (one-time cost, amortized over all kernel invocations) so
that data within each v_mmac instruction's tile is stored contiguously in the exact order
threads need it during the kernel. This eliminates:
- All B address computation in the kernel inner loop
- Scattered element loads (replaced by coalesced dwordx2/dwordx4 loads)
- Cross-lane coalescing conflicts

**Packed B layout** (for one K_block × N_group tile):
```
Tile layout: [sub_step][cg][row][contiguous elements]
Thread (row, cg) at sub_step s:
  byte_offset = tile_base + s * (4*64*elem) + cg * (64*elem) + row * (4*elem)
```

**thr_off formula** (accounts for v_mmac 4×4 bit-transpose column mapping):
```
thr_off = cg * 64 + ((row & 3) * 4 + (row >> 2)) * 4   // in element units
```

The `((row&3)*4 + (row>>2))` is the v_mmac output column mapping — NOT simply `row`.
Using `cg*64 + row*4` (original bug pattern) reads B data for the wrong column.

**Reference:** `references/optimization_guide.md` Tier 9 for complete CPU-side pack function
and kernel-side load patterns.

---

## Technique C: L2 Cache Partitioning (slc Streaming Hint)

**When to apply:** Workload has both small reusable data (e.g., A matrix or scales) and
large streaming data (e.g., B matrix exceeding L2 cache size).

**Core insight:** Use `global_load_dwordx4 ... slc` to let streaming B loads bypass L2
cache, preventing thrashing. Keep A loads without `slc` so small reusable data gets
L2 cache hits (~200 cycles vs ~250-300 for HBM).

```cpp
// B loads: streaming, bypass L2
asm volatile("global_load_dwordx4 %0, %1, off slc" : "=v"(b_reg) : "v"(b_ptr));

// A loads: small, benefits from L2 caching (no slc)
__builtin_memcpy(&a_reg, &A[a_offset], sizeof(__f32x2));
```

**Critical:** Never apply `slc` to A loads — it evicts small cached data from L2.
Never omit `slc` from B loads — expect ~5-6% bandwidth regression from cache thrashing.

---

## Technique D: Memory-Level Parallelism (MLP) vs VGPR Tradeoff

**When to apply:** Tuning register allocation for streaming kernels where you control
how many concurrent global loads are in flight.

**Core insight:** Each concurrent outstanding HBM load requires register storage for the
target address and result data. More MLP = higher potential bandwidth but fewer concurrent
wavefronts per CU (occupancy penalty).

On gfx928, each SIMD has 256 VGPRs:
```
WFs_per_SIMD = floor(256 / VGPR)
```

**Tuning methodology:**
1. Start with MLP=2 (2 concurrent K-block loads per iteration), measure VGPR and bandwidth
2. Try MLP=3, measure — usually the sweet spot when grid occupancy is moderate
3. Try MLP=4 — often regresses (occupancy penalty > MLP benefit)
4. When grid has many blocks → prioritize VGPR efficiency (lower MLP)
   When grid has few blocks → prioritize MLP (higher latency hiding per WF)

**Important:** MLP benefits are NOT monotonic. Going from 2→3 may help, but 3→4 often
regresses. Always benchmark empirically for your specific workload dimensions.

---

## Technique E: Register-Cached Two-Pass Quantize

**When to apply:** A quantization step reads fp16/bf16 data, finds absmax, then quantizes
— and the same fp16 data is needed for both passes.

**Core insight:** Load fp16 data once into VGPRs during the max pass, cache it there, and
reuse the cached values during the quantize pass — eliminating a second global memory read.

Pattern:
1. **Max pass**: Load fp16 values into VGPRs, compute absmax, **keep values in VGPRs**
2. **Wavefront reduction**: `__shfl_down` within WF, cross-WF reduction via shared memory
3. **Quantize pass**: Reuse cached VGPR values — multiply by inv_scale, clamp, store as int8

The compiler generates optimal instructions for this pattern: `v_max3_f32` (fused abs+max),
`v_med3_f32` (hardware clamp), `v_fma_mix_f32` (fused fp16 multiply-add).

---

## Technique F: Epilogue Fusion & Barrier Optimization

**When to apply:** Post-GEMM operations (correction, bias, activation) are separate kernel
launches, or barrier instructions use `"memory"` clobber unnecessarily.

**Fusion pattern:** Move post-GEMM operations into the GEMM epilogue writeback loop.
Even a single extra FMA per output element in the epilogue is cheaper than a separate
kernel launch + read+write pass over the output matrix.

**Barrier optimization:** Replace `asm volatile("s_waitcnt vmcnt(0)" ::: "memory")` with
register-constrained barriers that tell the compiler which specific registers are being
waited on:
```cpp
asm volatile("s_waitcnt vmcnt(0)" :: "v"(b0), "v"(b1), "v"(b2));
```
This lets the compiler interleave loop iteration setup (address pre-computation) with
the barrier wait. Zero VGPR cost — the registers are already live.

**Branch elimination in epilogue:** Remove always-true branch guards when the condition
is guaranteed by the problem dimensions (e.g., N is always a multiple of the tile size).

---

## Technique G: Per-Shape Kernel Dispatch

**When to apply:** A single kernel configuration cannot be optimal across the full range
of problem dimensions (typically because different N values favor different MLP/occupancy
tradeoffs).

**Methodology:**
1. Identify the dimension that changes workload characteristics
2. Design specialized kernels for different ranges (e.g., high-MLP for small N where
   blocks are few, low-VGPR for large N where blocks are plentiful)
3. **Benchmark every candidate kernel at every shape value** — thresholds cannot be
   guessed from first principles
4. Set dispatch thresholds based on empirical crossover points
5. Validate that changing any threshold by one step produces a measurable regression

**Important:** Even small threshold shifts can regress performance at boundary values.
Don't extend a kernel's dispatch range without benchmarking the extended range.

---

## Technique H: ASM-Level Load/Compute Pipelining (2-Waitcnt Pattern)

**When to apply:** Using global memory loads directly (no LDS) in a tight K-iteration
loop, and compiler-generated load ordering leaves the MMAC pipeline idle while waiting
for loads to complete.

**Core insight:** All loads AND MMACs for one K iteration must be in a SINGLE `asm volatile`
block — separate blocks create compiler barriers that prevent register allocation across
them. Within the single block, stagger loads so MMACs issue before all loads complete:

```
1. Issue B loads first (longest latency — HBM)
2. Issue first A loads (feed first MMAC)
3. s_waitcnt vmcnt(0) — wait for these first loads
4. Execute 1st MMAC
5. Issue remaining A loads NOW — overlap with the MMAC above
6. s_waitcnt vmcnt(0) — wait for remaining loads
7. Execute remaining MMACs
```

**Pattern (BF16, 4 MMACs per K iteration):**
```cpp
asm volatile(
    // B loads (issue first — longest latency)
    "global_load_dwordx2 %[bp0], %[bp], off             slc    \n\t"
    "global_load_dwordx2 %[bp1], %[bp], off offset:512  slc    \n\t"
    "global_load_dwordx2 %[bp2], %[bp], off offset:1024 slc    \n\t"
    "global_load_dwordx2 %[bp3], %[bp], off offset:1536 slc    \n\t"
    // First A loads
    "global_load_dwordx2 %[ap0], %[ap], off                    \n\t"
    "global_load_dwordx2 %[ap1], %[ap], off offset:32          \n\t"
    "s_waitcnt vmcnt(0)                                 \n\t"
    "v_mmac_f32_16x16x16_bf16 %[acc], %[ap0], %[bp0], %[acc]  \n\t"
    // Remaining A loads (overlap with MMAC)
    "global_load_dwordx2 %[ap2], %[ap], off offset:64          \n\t"
    "global_load_dwordx2 %[ap3], %[ap], off offset:96          \n\t"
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

**Common mistakes:**
- 1-waitcnt (all loads first, then wait, then all MMACs): zero compute/memory overlap
- 2× unrolling (double B registers for 2 K-blocks): extra VGPRs reduce concurrent WFs
- `s_clause`: not supported on gfx928, hardware handles load bundling automatically

**Reference:** `references/optimization_guide.md` Tier 12.

---

## Technique I: Adversarial Optimization Loop with PMC Profiling

**When to apply:** Systematically tuning a kernel beyond obvious gains, or when the
bottleneck is unclear from roofline analysis alone.

**Loop structure:**
```
1. OPTIMIZER: Generates/modifies kernel code based on audit findings
2. Compile & benchmark WITHOUT hipprof (hipprof inflates timing ~10-15×)
3. AUDITOR: Independently reads assembly, PMC data, and source code
4. Compile with -save-temps to get assembly for auditor analysis
5. Profile with hipprof --pmc to get PMC counters
6. Repeat until plateau (no improvement for 3+ variants)
```

**Profiling commands:**
```bash
# Benchmark without profiling (accurate timing)
./bench_kernel

# Collect PMC counters (inflated timing but valid PMC values)
hipprof --pmc ./bench_kernel

# Generate assembly for analysis
hipcc -std=c++17 --offload-arch=gfx928 -O2 -save-temps \
  -fno-honor-nans -fno-honor-infinities \
  -fno-signed-zeros -fno-trapping-math \
  -o bench bench.cpp
# Assembly in: bench-hip-amdgcn-amd-amdhsa-gfx928.s
```

**Key PMC metrics to track:**
| Metric | What it tells you |
|--------|-------------------|
| VGPR count | Register pressure — higher = more buffering but fewer concurrent WFs |
| Processed ALU instructions (%) | <15% = memory-bound |
| L1 cache unit active (%) | Lower is better for same work |
| L1 cache unit stalled (%) | >1% indicates L1 bottleneck |
| L2 cache hit rate (%) | Low = streaming workload (data doesn't fit in cache) |

**Stopping criteria (gfx928):**
- INT8 streaming: 93%+ of peak HBM → near architectural limit
- BF16 streaming: 81%+ of peak HBM → near architectural limit
- Data-reuse workloads: 85%+ of peak HBM → near architectural limit
- 3+ consecutive variants with <1% improvement → plateau reached, move on

---

## Situation-Specific Pitfalls

These apply to specific optimization scenarios, not all kernels:

16. **B in LDS when B tiles have zero reuse**: Loading streaming B data through
    LDS adds `__syncthreads` overhead without reuse benefit. When M is small enough
    that every WF processes the same rows, each B tile is read exactly once.

17. **4-sub-step fusion for small M**: Loading all sub-step operands before any MMAC
    increases VGPR count, reduces concurrent WFs, and eliminates load-MMAC overlap.

18. **[N][K] B layout for tiny-M GEMM**: B should be [K][N] (K-major, N-minor) for
    cross-lane N-coalescing. [N][K] loses cross-lane coalescing.

19. **A-in-LDS when A fits in L2**: `__syncthreads` overhead exceeds savings from
    avoiding redundant A global loads when A is small.

20. **Dual-stream GEMM for bandwidth-bound workloads**: Splitting work across HIP streams
    creates HBM bus contention. Combined throughput is worse than single-stream.

21. **Fusing quantize into GEMM for small M**: When each block redundantly quantizes
    the entire A matrix, O(blocks × M×K) work dwarfs savings from eliminating a
    separate kernel launch. Keep quantize as a separate lightweight kernel.

22. **Insufficient K-block stride in B layout**: When consecutive K-block loads land
    within the same DRAM row-buffer, the memory controller serializes requests.
    Use K-major with large stride (≥ N_groups × tile_bytes) to exploit HBM
    pseudo-channel parallelism.

23. **Over-aggressive unrolling**: Doubling B load registers for multi-K-block unrolling
    increases VGPR count, reducing concurrent WFs and potentially causing net regression.

24. **Missing `slc` on streaming B loads**: When B exceeds L2 cache, omitting `slc`
    causes cache thrashing. Apply via inline asm: `"global_load_dwordx4 %0, %1, off slc"`.

25. **s_clause on gfx928**: Not supported. Hardware handles load bundling automatically.

26. **Packer format mismatch**: When using pre-packed B, feeding the kernel data packed
    with a different format produces numerically wrong output with no error or crash.
    Validate packer-kernel consistency with a smoke test.

27. **Template-based dual-dtype and I-cache**: Templating on output dtype can cause
    slight regression vs manual duplication (different instruction schedules, larger
    I-cache footprint). For 2 types, manual duplication is preferred.

28. **K-splitting (grid-z) with small accumulation precision**: Splitting K across
    grid-z planes requires partial sums from multiple launches, losing precision vs
    single int32 accumulation. Extra launch + reduction overhead adds cost.

29. **Branch elimination in inner loops**: Perfectly predictable branches (constant
    across all iterations) are already handled well by the hardware branch predictor.
    Don't spend optimization effort on removing them.

---

# Part 3: Reference File Index

| File | Contents | When to Read |
|------|----------|-------------|
| `references/mmac_instructions.md` | Complete MMAC instruction catalog with per-type kernel examples | When writing MatrixCore code with any data type |
| `references/ds_read_instructions.md` | DS_READ instruction catalog with data layout formulas | When implementing shared memory tiling |
| `references/optimization_guide.md` | Full optimization playbook with universal and situation-specific tiers | When optimizing kernel performance |
| `references/roofline_model.md` | DCU K100 roofline model with measured peak data | When making tile size / precision decisions |
| `scripts/bench_template.cpp` | Generic GEMM benchmark harness template | When benchmarking kernel variants |
| `scripts/verify_mmac.cpp` | MMAC correctness test harness (all 7 types) | When validating instruction correctness |
| `references/vllm_integration.md` | Patterns for integrating HIP kernels into inference frameworks | When deploying kernels in vLLM or similar |
