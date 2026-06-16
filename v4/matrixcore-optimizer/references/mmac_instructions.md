# MatrixCore MMAC Instruction Reference (gfx928 / K500SM_AI)

Complete catalog of all MatrixCore (v_mmac) instructions available on Sugon K100 DCU.
All 7 instructions verified 8/8 PASS correct on gfx928 hardware.

---

## Register Types

```cpp
typedef float __f32x4 __attribute__((__vector_size__(16)));  // 4×f32, 128-bit VGPR pair
typedef float __f32x2 __attribute__((__vector_size__(8)));   // 2×f32, 64-bit VGPR
typedef int   __i32x4 __attribute__((__vector_size__(16)));  // 4×i32
```

**Do NOT** use HIP's `float4`, `int4`, `make_float4()` — these are structs, not vector types.
Using them with `"+v"` inline asm constraint produces `"don't know how to handle tied indirect
register inputs"`.

---

## Threading Model

- **Wavefront size: 64 threads** (not 32 like NVIDIA)
- All 64 threads in a wavefront cooperate to compute one 16×16 output block
- `tid = threadIdx.x` (0..63), `row = tid % 16`, `cg = tid / 16` (0..3)
- cg selects **K partition** (K positions cg×4+0..3 within each 16-K sub-step),
  NOT output column group
- B output column is determined by `(row&3)*4 + (row>>2)` (4×4 bit-transpose)

---

## 1. v_mmac_f32_16x16x4_f32 — f32, K=4

**Builtin:**
```cpp
__f32x4 __builtin_amdgcn_mmac_f32_16x16x4f32(float a, float b, __f32x4 c);
```

**Data layout:** 1 float per thread for A, 1 float for B.
```
A: thread T loads A[tid % 16][tid / 16]  — row=M, col=K
B: thread T loads B[tid / 16][tid % 16]  — row=K, col=N_index
```

**Kernel template:**
```cpp
__global__ void k_mmac_f32_k4(const float* A, const float* B, float* C) {
    int tid = threadIdx.x, row = tid % 16, col_grp = tid / 16;
    float a_val = A[row * 4 + col_grp];
    float b_val = B[col_grp * 16 + row];  // lane swizzle
    __f32x4 c_val = {0, 0, 0, 0};
    c_val = __builtin_amdgcn_mmac_f32_16x16x4f32(a_val, b_val, c_val);
    // MMAC non-contiguous writeback
    C[row * 16 + col_grp + 0]  = c_val[0];
    C[row * 16 + col_grp + 4]  = c_val[1];
    C[row * 16 + col_grp + 8]  = c_val[2];
    C[row * 16 + col_grp + 12] = c_val[3];
}
```

**Tolerance:** `rel_tol = 1e-5`

---

## 2. v_mmac_f32_16x16x8_f32 — f32, K=8

**Builtin:**
```cpp
__f32x4 __builtin_amdgcn_mmac_f32_16x16x8f32(__f32x2 a, __f32x2 b, __f32x4 c);
```

**Data layout:** 2 consecutive floats per thread in K direction, packed in `__f32x2`.
```
A: thread T loads A[tid%16][(tid/16)*2 + 0] and A[tid%16][(tid/16)*2 + 1]
   → __f32x2 a = {A[row][k_base], A[row][k_base+1]}
B: thread T loads B[k_base][row], B[k_base+1][row]
   → __f32x2 b = {B[k_base][row], B[k_base+1][row]}
```

**Kernel template:**
```cpp
__global__ void k_mmac_f32_k8(const float* A, const float* B, float* C) {
    int tid = threadIdx.x, row = tid % 16, k_base = (tid / 16) * 2;
    __f32x2 a = {A[row * 8 + k_base], A[row * 8 + k_base + 1]};
    __f32x2 b = {B[k_base * 16 + row], B[(k_base + 1) * 16 + row]};
    __f32x4 c = {0, 0, 0, 0};
    c = __builtin_amdgcn_mmac_f32_16x16x8f32(a, b, c);
    int col_grp = tid / 16;
    C[row * 16 + col_grp + 0]  = c[0];
    C[row * 16 + col_grp + 4]  = c[1];
    C[row * 16 + col_grp + 8]  = c[2];
    C[row * 16 + col_grp + 12] = c[3];
}
```

**Tolerance:** `rel_tol = 1e-5`

---

## 3. v_mmac_f32_16x16x8_tf32 — TF32, K=8

**Builtin:**
```cpp
__f32x4 __builtin_amdgcn_mmac_f32_16x16x8tf32(__f32x2 a, __f32x2 b, __f32x4 c);
```

Same data layout as K=8 f32. Multiplication uses TF32 precision (10-bit mantissa,
~0.1% relative error). Accumulation is f32. Good for AI inference where throughput
matters more than precision.

**Tolerance:** `rel_tol = 0.005` (0.5%)

---

## 4. v_mmac_f32_16x16x16_f16 — FP16 input, F32 accumulate, K=16

**Builtin:**
```cpp
__f32x4 __builtin_amdgcn_mmac_f32_16x16x16f16(__f32x2 a, __f32x2 b, __f32x4 c);
```

**Data layout:** 4 consecutive f16 values per thread, packed into `__f32x2` (64 bits).
```
A: thread T loads A[tid%16][(tid/16)*4 + k]  for k=0..3
   4 half values → __f32x2 via memcpy
B: thread T loads B[(tid/16)*4 + k][tid%16]  for k=0..3
```

**Packing (preferred — single 8-byte load):**
```cpp
__half ha[4];
ha[0] = __float2half(v0); ha[1] = __float2half(v1);
ha[2] = __float2half(v2); ha[3] = __float2half(v3);
__f32x2 packed;
__builtin_memcpy(&packed, ha, sizeof(__f32x2));
```

**Kernel template:**
```cpp
__global__ void k_mmac_f16(const __half* A, const __half* B, float* C) {
    int tid = threadIdx.x, row = tid % 16, k_base = (tid / 16) * 4;

    __f32x2 a, b;
    { __half ha[4];
      for (int i = 0; i < 4; i++) ha[i] = A[row * 16 + k_base + i];
      __builtin_memcpy(&a, ha, sizeof(__f32x2)); }
    { __half hb[4];
      for (int i = 0; i < 4; i++) hb[i] = B[(k_base + i) * 16 + row];
      __builtin_memcpy(&b, hb, sizeof(__f32x2)); }

    __f32x4 c = {0, 0, 0, 0};
    c = __builtin_amdgcn_mmac_f32_16x16x16f16(a, b, c);

    int col_grp = tid / 16;
    C[row * 16 + col_grp + 0]  = c[0];
    C[row * 16 + col_grp + 4]  = c[1];
    C[row * 16 + col_grp + 8]  = c[2];
    C[row * 16 + col_grp + 12] = c[3];
}
```

**Tolerance:** `rel_tol = 1e-3` (0.1%, f16 has 10-bit mantissa)

---

## 5. v_mmac_f32_16x16x16_bf16 — BF16 input, F32 accumulate, K=16

**Builtin:**
```cpp
__f32x4 __builtin_amdgcn_mmac_f32_16x16x16bf16(__f32x2 a, __f32x2 b, __f32x4 c);
```

Same data layout as f16. Replace `__half` with `__hip_bfloat16`.

**Packing:**
```cpp
__hip_bfloat16 ba[4];
ba[0] = __hip_bfloat16(v0); ba[1] = __hip_bfloat16(v1);
ba[2] = __hip_bfloat16(v2); ba[3] = __hip_bfloat16(v3);
__f32x2 packed;
__builtin_memcpy(&packed, ba, sizeof(__f32x2));
```

**Tolerance:** `rel_tol = 0.02` (2%, bf16 has only 7-bit mantissa)

---

## 6. v_mmac_i32_16x16x32_i8 — INT8 input, I32 accumulate, K=32

**Builtin:**
```cpp
__i32x4 __builtin_amdgcn_mmac_i32_16x16x32i8(long a, long b, __i32x4 c);
```

**Data layout:** 8 consecutive int8 values per thread, packed into `long` (64 bits).
```
A: thread T loads A[tid%16][(tid/16)*8 + k]  for k=0..7
B: thread T loads B[(tid/16)*8 + k][tid%16]  for k=0..7
```

**Packing:**
```cpp
long pack_8i8(int8_t v[8]) {
    long r = 0;
    uint8_t* p = (uint8_t*)&r;
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)v[i];
    return r;
}
```

**Overflow safety:** K=32, max per-pair product = 127×127 = 16129, 32 accumulations = 516128,
well within INT32_MAX (2.1×10⁹). Safe for all valid int8 inputs.

**Tolerance:** Exact comparison (integer arithmetic, no rounding error)

---

## 7. v_mmac_i32_16x16x32_u8 — UINT8 input, I32 accumulate, K=32

**Builtin:**
```cpp
__i32x4 __builtin_amdgcn_mmac_i32_16x16x32u8(unsigned long a, unsigned long b, __i32x4 c);
```

Same as int8 but with unsigned 8-bit inputs. Accumulator is still int32.

**Tolerance:** Exact comparison

---

## B Matrix Load Convention and Output Column Mapping

### Basic Load Convention

**All** v_mmac instructions use `B[K_index][tid % 16]` for B matrix loading. The `tid % 16`
is the **row index** within the 64-thread wavefront (0..15). The hardware performs
lane-level data exchange (lane swizzle) internally.

### Precise Output Column Mapping (Verified on gfx928)

The v_mmac_f32_16x16x16_bf16 instruction maps each thread's B data to a specific output
column via a **4×4 bit-transpose** within each 16-column output block:

```
output_column = (row & 3) * 4 + (row >> 2)
```

Where `row = tid % 16` (0..15). This mapping swaps bits 0-1 with bits 2-3 of `row`:

| row | output_col | row | output_col |
|-----|-----------|-----|-----------|
| 0   | 0  | 8   | 2  |
| 1   | 4  | 9   | 6  |
| 2   | 8  | 10  | 10 |
| 3   | 12 | 11  | 14 |
| 4   | 1  | 12  | 3  |
| 5   | 5  | 13  | 7  |
| 6   | 9  | 14  | 11 |
| 7   | 13 | 15  | 15 |

Properties:
- **Self-inverse**: f(f(row)) = row (applying the transpose twice returns original)
- **Independent of cg**: The thread's cg parameter (tid/16, 0..3) does NOT affect the
  output column mapping. cg selects the K partition (which K positions the thread handles),
  not the output column group.

### Implications for Packed B Addressing

When using packed B layout (see optimization_guide.md Tier 9), the thread's B offset must
select data for the output column `(row&3)*4 + (row>>2)` within the correct K partition:

```
thr_off (bf16 units) = cg * 64 + ((row & 3) * 4 + (row >> 2)) * 4
                      = cg * 64 + (row & 3) * 16 + (row >> 2) * 4
```

This was verified experimentally using a diagnostic test with B[n][k] = n, A = 1,
where C[row][col] = K * col. Using the wrong n_local = row (original bug) produces
incorrect results for all non-uniform B patterns.

---

## Output Layout Reference

v_mmac produces **non-contiguous** output in the N dimension (stride-4 pattern):

```
C[M][N+0]  ← V0 of thread (M, group 0)
C[M][N+4]  ← V1 of thread (M, group 0)
C[M][N+8]  ← V2 of thread (M, group 0)
C[M][N+12] ← V3 of thread (M, group 0)
```

Where group = tid/16 ∈ {0,1,2,3}. The 16 output columns are split into 4 groups of 4
columns, and each thread writes one value per group.

For the complete output mapping tables (which thread+Vn writes to which C[row][col]),
see the MatrixCore_Guide.md in the source documentation.

---

## Instructions NOT Available on gfx928

| Instruction | Reason |
|------------|--------|
| `v_mfma_*` | Requires `mai-insts` — not available on gfx928 |
| `v_mmac_i32_16x16x64_i4` / `_u4` | Requires `mmop3-insts` |
| `v_mmac_f64_16x16x4f64_vstep` | Requires `mmop64-insts` |
| `__builtin_hcu_mmac_*_lit_lts` | Requires gfx938+ |
| `__builtin_hcu_mmac_f32_16x16x32_fp8_*` | Requires gfx938+ |
| WMMA / SMFMAC | Requires gfx9x0+ (consumer GPU) |
| HCU matrix_load / ds_write_matrix | Compiler crash / format validation fail |

To get MFMA-style contiguous output on gfx928: compute with v_mmac, then write back using
the MFMA layout pattern:
```cpp
C[row * 16 + col_grp * 4 + 0] = c_val[0];
C[row * 16 + col_grp * 4 + 1] = c_val[1];
C[row * 16 + col_grp * 4 + 2] = c_val[2];
C[row * 16 + col_grp * 4 + 3] = c_val[3];
```
