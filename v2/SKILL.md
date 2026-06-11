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

# DCU MatrixCore High-Performance GPU Optimization (Sugon K100 / gfx928)

This skill provides a systematic approach for writing, optimizing, and debugging high-performance
GPU kernels on Sugon DCU K100 accelerators using the **MatrixCore** instruction set (equivalent
to NVIDIA Tensor Cores). It covers all data types, tiling strategies, and advanced optimization
techniques specific to the AMD CDNA architecture.

---

## Environment & Platform

```
GPU:       K500SM_AI (gfx928), Sugon DCU
Compiler:  hipcc (dcc 25.10.0-0, based on clang 17.0.0)
Toolkit:   DTK 26.04
Platform:  AMD CDNA (gfx928) — uses mmop-insts/mmop2-insts/hcu-mmop4-insts feature flags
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
| i4/u4 support | Yes (SM80+) | **Not on gfx928** (needs mmop3-insts) |
| TMA | Yes (H100+) | Not available |

---

## Quick Start: Testing MatrixCore Correctness

The first step when working with MatrixCore is always to verify basic MMAC instruction
correctness. Read `references/mmac_instructions.md` for the complete instruction catalog.
Here's the minimal test pattern:

### 1. Register Types (MUST use clang native vectors, NOT HIP float4/int4)

```cpp
typedef float __f32x4 __attribute__((__vector_size__(16)));  // 4×f32, 128-bit
typedef float __f32x2 __attribute__((__vector_size__(8)));   // 2×f32, 64-bit
typedef int   __i32x4 __attribute__((__vector_size__(16)));  // 4×i32, 128-bit
```

### 2. Test each instruction type with a single kernel launch (64 threads, 16×16 output)

The basic pattern: allocate a 16×16 matrix, run one MMAC instruction per thread, verify
against a CPU-computed reference. See `references/mmac_instructions.md` for per-type
kernel templates and tolerance values.

### 3. Verified Instruction Catalog (all tested 8/8 PASS on gfx928)

| Instruction | M×N×K | Input | Accumulator | Per-thread Input |
|------------|-------|-------|-------------|-----------------|
| `v_mmac_f32_16x16x4_f32` | 16×16×4 | f32 | f32 | 1 f32 + 1 f32 |
| `v_mmac_f32_16x16x8_f32` | 16×16×8 | f32 | f32 | 2 f32 + 2 f32 |
| `v_mmac_f32_16x16x8_tf32` | 16×16×8 | tf32 | f32 | 2 f32 + 2 f32 |
| `v_mmac_f32_16x16x16_f16` | 16×16×16 | f16 | f32 | 4 f16 + 4 f16 |
| `v_mmac_f32_16x16x16_bf16` | 16×16×16 | bf16 | f32 | 4 bf16 + 4 bf16 |
| `v_mmac_i32_16x16x32_i8` | 16×16×32 | int8 | i32 | 8 i8 + 8 i8 |
| `v_mmac_i32_16x16x32_u8` | 16×16×32 | uint8 | i32 | 8 u8 + 8 u8 |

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
- **Correction fusion**: Fuse post-GEMM corrections (weight-offset, bias, activation scaling)
  into the GEMM epilogue. Eliminating a separate correction kernel launch can yield 25%+
  throughput improvement on the correction path by avoiding an extra read+write pass over C.

### Phase 4: Iterative Tuning
Use the roofline model to determine if the kernel is compute-bound or memory-bound,
then apply targeted optimizations (see `references/roofline_model.md` for K100 peak data).

### Phase 5: Adversarial Optimization Loop (for systematic tuning)

For systematic GPU kernel optimization, use a two-agent adversarial loop:

```
1. OPTIMIZER agent: Generates/modifies kernel code based on audit findings
2. Compile & benchmark WITHOUT hipprof (hipprof inflates timing ~10-15x)
3. AUDITOR agent: Independently reads assembly, PMC data, and source code
   to identify specific bottlenecks
4. Compile with -save-temps to get assembly for auditor analysis
5. Profile with hipprof --pmc to get PMC counters for auditor analysis
6. Repeat until plateau (no improvement for 3+ variants)
```

**Profiling commands:**
```bash
# Benchmark without profiling (accurate timing)
./bench_small_m

# Collect PMC counters (inflated timing but valid PMC values)
hipprof --pmc ./bench_small_m

# Generate assembly for analysis
hipcc -std=c++17 --offload-arch=gfx928 -O3 -save-temps -o bench bench.cpp
# Assembly in: bench-hip-amdgcn-amd-amdhsa-gfx928.s
```

**Key PMC metrics to track:**
- `vgpr count`: Register pressure — more = better buffering but fewer concurrent WFs
- `processed ALU instructions (%)`: <15% = memory-bound
- `L1 cache unit is active (%)`: Lower is better for same work
- `L1 cache unit is stalled (%)`: >1% indicates problem
- `L2 cache hit rate (%)`: Low = streaming workload (B data doesn't fit in cache)

**VGPR tradeoff (critical):** VGPR is NOT "lower is better." More VGPRs = more data buffered
in registers → fewer memory round-trips. But more VGPRs = fewer concurrent wavefronts →
worse latency hiding. The sweet spot for Tiny-M GEMM is 32-40 VGPRs (2-sub-step fusion).

**Stopping criteria:**
- 93%+ peak HBM for INT8 streaming (zero-reuse) workloads → near architectural limit
- 81%+ peak HBM for BF16 streaming (zero-reuse) workloads → near architectural limit
  (requires 2-waitcnt ASM pipeline and correct thr_off, see Tier 12)
- 85%+ peak HBM for workloads with data reuse
- 3+ consecutive variants with <1% improvement → plateau reached (validated on gfx928)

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

## DS_READ: Shared Memory to Register Data Movement

DS_READ reorders data from shared memory into registers in the layout that v_mmac expects.
This is the DCU equivalent of NVIDIA's ldmatrix instruction.

**Key rules:**
- Always use `s_waitcnt lgkmcnt(0)` after DS_READ before consuming registers
- Use byte offsets (not element offsets) for inline asm
- For f16: always use `ds_read_m32x16_b16_alt` (non-ALT has lane 60-63 hardware bug)
- DS_READ groups 64 threads into 4 blocks (block = tid/16)

See `references/ds_read_instructions.md` for the complete DS_READ catalog and data layout formulas.

### Quick DS_READ Usage

```cpp
// f32: DS_READ_M32x8_B32 → 4 floats per thread, ready for v_mmac K=8
__builtin_amdgcn_ds_read_m32x8f32(LDS_F32(&sm[0]), 0);

// f16: DS_READ_M32x16_B16_ALT → 8 halfs per thread (as float4)
asm volatile("ds_read_m32x16_b16_alt %0, %1 offset:0\n\ts_waitcnt lgkmcnt(0)"
             : "=v"(reg) : "v"(ptr));
```

---

## v_mmac Output Column Mapping (Critical for Correctness)

The v_mmac_f32_16x16x16_bf16 instruction maps each thread's B data to a specific output
column via a **4×4 bit-transpose** within each 16-column block. Understanding this mapping
is essential for correct B data addressing.

### Thread-to-Output Mapping

Each thread is identified by (row = lid & 15, cg = lid >> 4) within a 64-thread wavefront.
The v_mmac instruction maps the thread's B data to output column:

```
output_column_within_16block = (row & 3) * 4 + (row >> 2)
```

This is a **4×4 bit-transpose**: bits 0-1 and bits 2-3 of `row` are swapped.
The mapping is **self-inverse**: f(f(row)) = row. 

The cg parameter (thread group 0..3) determines which **K partition** the thread handles
(K positions cg*4+0..3 within each 16-K sub-step), NOT which output column group.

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

For a thread (row, cg) to read the correct B data for its assigned output column
in the packed B layout (see optimization_guide.md Tier 9), the bf16 offset is:

```
thr_off = cg * 64 + ((row & 3) * 4 + (row >> 2)) * 4
        = cg * 64 + (row & 3) * 16 + (row >> 2) * 4
```

This formula selects: within K partition `cg`, column `(row&3)*4 + (row>>2)`.
The B kernel offset in bytes: `B_base + thr_off * 2`.

---

## Performance Model: K100 Roofline

See `references/roofline_model.md` for the complete roofline analysis. Key numbers:

```
Measured Ceilings:
  FP32:      42.5 TFLOPS  (86.8% of 49 TFLOPS peak)
  FP16/BF16: 170 TFLOPS   (86.8% of 196 TFLOPS peak)
  INT8:      335 TOPS     (85.4% of 392 TOPS peak)
  HBM BW:    792 GB/s read, 638 GB/s write

For GEMM: always HBM memory-bound at practical tile sizes.
Optimization goal: maximize effective arithmetic intensity at HBM level.

Streaming workload ceilings (zero data reuse):
  INT8 VPW:  93-96% peak HBM (737-761 GB/s) — near architectural limit
  BF16 VPW:  81% peak HBM (643 GB/s) — 2-waitcnt pipeline, limited by
             load/compute overlap efficiency and small-M stride penalty
```

---

## Verification Tolerances

When validating MatrixCore kernel correctness:

| Data Type | Tolerance | Rationale |
|-----------|-----------|-----------|
| f32 (K=4,8) | `rel_tol = 1e-5` | Full float precision |
| tf32 (K=8) | `rel_tol = 0.005` (0.5%) | 10-bit mantissa |
| f16 (K=16) | `rel_tol = 1e-3` (0.1%) | 10-bit mantissa |
| bf16 (K=16) | `rel_tol = 0.02` (2%) | 7-bit mantissa |
| int8/uint8 | Exact comparison | Integer arithmetic |

---

## Common Pitfalls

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
   blocks critical optimizations.

7. **Wrong block/grid dimensions**: 64 threads = 1 wavefront. Each MMAC uses all 64
   threads cooperatively. Don't launch with fewer threads.

8. **v_mfma not available on gfx928**: The `v_mfma_f32_16x16x4f32` instruction does NOT
   exist on gfx928. Use v_mmac with manual MFMA writeback if contiguous output is needed.

9. **[N][K] B layout for Tiny-M GEMM**: B should be [K][N] (K-major, N-minor) for
   cross-lane N-coalescing. [N][K] layout (N-major, K-minor) loses cross-lane coalescing
   and is 59% slower. See optimization_guide.md Tier 8.

10. **4-sub-step fusion for Tiny-M**: Loading all 4 sub-steps' operands before any MMAC
    increases VGPR count, reduces concurrent wavefronts, and eliminates load-MMAC pipeline
    overlap. 12-19% slower than 2-sub-step. See optimization_guide.md Tier 9.

11. **A-in-LDS for Tiny-M when A is tiny**: The `__syncthreads` overhead (80+ per launch)
    costs more than the redundant A global loads it saves. A gets reasonable L1/L2 cache
    hits due to its small size (<100KB).

12. **VGPR as "lower is better"**: WRONG. More VGPRs cache more data in registers,
    reducing external loads. But too many VGPRs reduce concurrent WFs and hurt latency
    hiding. VGPR is a BALANCE — the sweet spot depends on the workload's memory intensity.

13. **-O3 over -O2 with fast-math**: On gfx928, `-O3` provides **zero measurable gain**
    over `-O2` when the four fast-math flags (`-fno-honor-nans -fno-honor-infinities
    -fno-signed-zeros -fno-trapping-math`) are used. `-O3` can sometimes hurt by
    applying aggressive loop transformations that break hand-tuned load-MMAC schedules.

14. **ctypes FFI with mixed int/pointer args on x86-64**: When calling HIP kernels
    from Python via ctypes, all arguments are padded to 8-byte slots by the x86-64 ABI.
    Declaring all parameters as `[ctypes.c_void_p] * N` works correctly even when the
    C function takes `int` parameters — the ints get sign-extended to 64 bits and the
    callee only reads the low 32 bits. Mixed `c_int`/`c_void_p` argtypes arrays can
    cause ABI misalignment.

15. **Dual-stream GEMM for Tiny-M**: Splitting work across two HIP streams (e.g.,
    even/odd N groups) creates HBM bus contention. Both streams compete for the same
    HBM bandwidth and the combined throughput is **worse** than single-stream.

16. **Fusing quantize into GEMM for Tiny-M via LDS**: The LDS requirement is
    `K * sizeof(half) + K * sizeof(int8) + 16 * sizeof(float)` = 3K + 64 bytes.
    For K=5120, this is 15.4 KB per row — but with wavefront-level parallelism,
    the total exceeds the 64 KB LDS limit. Keep quantize as a separate kernel launch.

17. **Wrong B column in packed layout (thr_off formula)**: The v_mmac instruction maps
    thread (row, cg)'s B data to output column `(row&3)*4 + (row>>2)`, NOT directly
    to `row` and NOT to `cg*4 + (row&3)`. Using `thr_off = cg*64 + row*4` (original
    bug) reads B data for the wrong column. The correct formula is:
    `thr_off = cg*64 + (row&3)*16 + (row>>2)*4`. This was verified experimentally
    with a B[n][k]=n diagnostic (see pitfall #18).

18. **A=1,B=1 is insufficient for correctness testing**: The all-ones B test cannot
    detect B column-addressing bugs because all B values are uniform. Always
    include a test with **non-uniform B values** — B[n][k] = n (column-identifying
    pattern) with A=1 is the recommended diagnostic. Expected output:
    C[row][col] = K * col. This pattern immediately reveals any column mapping errors.

19. **s_clause not supported on gfx928**: The `s_clause` instruction for bundling
    scalar/vector loads does not exist on gfx928. Attempting to use it results in
    "instruction not supported on this GPU" error. The hardware scheduler handles
    load bundling automatically — the `slc` cache hint is sufficient.

20. **Over-aggressive unrolling increases register pressure**: Doubling the number of
    B load registers (e.g., for 2-kb-block unrolling with 8 B registers instead of 4)
    can reduce performance by 13% (643 → 554 GB/s in one verified case) because
    increased VGPR pressure reduces the number of concurrent wavefronts, harming
    latency hiding. The optimal VGPR count for Tiny-M GEMM is 32-40 (standard
    2-sub-step with 4 B registers).

---

## Reference File Index

| File | Contents | When to Read |
|------|----------|-------------|
| `references/mmac_instructions.md` | Complete MMAC instruction catalog with per-type kernel examples | When writing MatrixCore code with any data type |
| `references/ds_read_instructions.md` | DS_READ instruction catalog with data layout formulas | When implementing shared memory tiling |
| `references/optimization_guide.md` | Full optimization playbook (tiling, double buffer, pipeline, swizzle) | When optimizing kernel performance |
| `references/roofline_model.md` | DCU K100 roofline model with measured peak data | When making tile size / precision decisions |
| `scripts/bench_template.cpp` | Generic GEMM benchmark harness template | When benchmarking kernel variants |
| `scripts/verify_mmac.cpp` | MMAC correctness test harness (all 7 types) | When validating instruction correctness |
| `references/vllm_integration.md` | How to integrate HIP kernels into vLLM with dynamic dispatch | When deploying kernels in vLLM inference |

---

## Optimization Workflow for a Specific Algorithm

When asked to optimize a numerical algorithm using MatrixCore:

### Step 1: Characterize
- What are the input/output dimensions? (M, N, K)
- What data types are used? (fp32, fp16, bf16, int8)
- Is it compute-bound or memory-bound? (check AI vs roofline ridge points)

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
