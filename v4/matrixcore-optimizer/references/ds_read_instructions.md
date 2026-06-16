# DS_READ Instruction Reference (gfx928 / K500SM_AI)

DS_READ instructions move data from shared memory (LDS) to registers while reordering it
into the layout expected by v_mmac instructions. This is the DCU equivalent of NVIDIA's
`ldmatrix` instruction.

---

## Instruction Catalog (all verified STRONG PASS on gfx928)

### amdgcn Prefix (recommended — 2-parameter, fully verified)

| Instruction | Block Size | Data Type | Elements/Thread | Return Type | Ptr Type |
|------------|-----------|-----------|----------------|-------------|----------|
| `ds_read_m32x8_b32` | 32×8 | f32/i32 | 4×32bit | `__f32x4`/`__i32x4` | `float*`/`int*` |
| `ds_read_m32x16_b16` | 32×16 | f16/i16 | 8×16bit | `__fp16x8`/`__i16x8` | `__fp16*`/`int16_t*` |
| `ds_read_m32x16_b16_alt` | 32×16 | f16/i16 | 8×16bit | `__fp16x8`/`__i16x8` | `__fp16*`/`int16_t*` |
| `ds_read_m32x32_b8` | 32×32 | i8/u8 | 16×8bit | `__i32x4`/`__u32x4` | `int*` |
| `ds_read_m32x64_b4` | 32×64 | i4/u4 | 32×4bit | `__i32x4`/`__u32x4` | `int*` |

**Key:** 2 parameters — `(T addrspace(3)* ptr, int imm_offset)`. imm_offset must be a
compile-time constant. Returns 128-bit vector.

---

## DS_READ Usage Methods

### Method A: Builtin (Recommended — simplest, verified 64/64 PASS)

```cpp
#define LDS_F32(ptr) ((__attribute__((address_space(3))) float*)(ptr))

__shared__ float sm[32 * 8];  // 32×8 = 256 floats
// ... fill shared memory ...

__f32x4 reg = __builtin_amdgcn_ds_read_m32x8f32(LDS_F32(&sm[0]), 0);
// reg now contains 4 floats in MMAC-ready layout
```

### Method B: Inline ASM with "=&v" (early-clobber)

```cpp
__f32x4 reg;
int addr = tid * 8 * sizeof(float);  // BYTE offset, not element offset!
asm volatile("ds_read_m32x8_b32 %0, %1 offset:0\n\ts_waitcnt lgkmcnt(0)"
             : "=&v"(reg) : "v"(addr));
```

### Method C: Inline ASM with "+v" (tied constraint)

```cpp
__f32x4 reg = {};
int addr = tid * 8 * sizeof(float);
asm volatile("ds_read_m32x8_b32 %0, %1 offset:0\n\ts_waitcnt lgkmcnt(0)"
             : "+v"(reg) : "v"(addr));
```

---

## DS_READ_M32x8_B32 Data Layout (Fully Verified)

DS_READ groups 64 threads into 4 blocks (block = tid/16). Each block uses the
**first thread's VADDR** as its base address:

```
block     = tid / 16                   (0, 1, 2, 3)
local_id  = tid % 16                   (0..15)
tile_base = VADDR[block * 16]          // first thread's VADDR in the block

V0 = sm[tile_base + local_id + 0]      // M offset 0
V1 = sm[tile_base + local_id + 64]     // M offset +8  (8 rows × 8 cols)
V2 = sm[tile_base + local_id + 32]     // M offset +4
V3 = sm[tile_base + local_id + 96]     // M offset +12
```

**This is CRITICAL:** Only the first thread in each block of 16 determines the base
address. Thread T16's VADDR is used for T16-T31, T32's VADDR for T32-T47, etc.
If VADDR varies within the 16-thread group, only the first one matters.

### VADDR Stride Selection

- **Stride-4** (`tid * 4 * sizeof(float)`): Block base offsets = {0, 256, 512, 768}
  bytes. Covers 4×256=1024 byte range. Good for 256-element tiles.
- **Stride-8** (`tid * 8 * sizeof(float)`): Block 1 base = 512, block 2 = 1024, etc.
  Likely OUT OF BOUNDS for small shared memory allocations.
- **Uniform VADDR=0**: All 4 blocks share base address 0. Simplest and most reliable.

---

## DS_READ_M32x16_B16 (F16/BF16)

Reads 32×16 matrix (512 half-precision elements) from shared memory. Each thread
gets 8 half-precision values packed into a `float4` (128 bits).

### CRITICAL: Use B16_ALT Only

`ds_read_m32x16_b16` (non-ALT) has a **HARDWARE BUG** on gfx928 lanes 60-63:
elements h[4] and h[5] read from wrong addresses. ALWAYS use `ds_read_m32x16_b16_alt`.

```cpp
#include <hip/hip_fp16.h>
typedef __attribute__((address_space(3))) __half* LDS_HALF;

__shared__ __half sm[32 * 16];  // 32 rows × 16 cols
int tid = threadIdx.x;

// Fill shared memory
for (int i = 0; i < 8; i++)
    sm[tid * 8 + i] = __float2half((float)(tid * 8 + i + 1));
__syncthreads();

// DS_READ with per-thread LDS pointer
float4 reg;
LDS_HALF ptr = (LDS_HALF)&sm[tid * 8];
asm volatile("ds_read_m32x16_b16_alt %0, %1 offset:0\n\ts_waitcnt lgkmcnt(0)"
             : "=v"(reg) : "v"(ptr));

// Unpack: each float holds 2 packed half values (low 16 bits first)
uint16_t* p = (uint16_t*)&reg;
for (int i = 0; i < 8; i++) {
    __half h;
    __builtin_memcpy(&h, &p[i], sizeof(__half));
    float val = __half2float(h);
}
```

---

## DS_READ_M32x32_B8 (INT8/UINT8)

Reads 32×32 matrix (1024 bytes) from shared memory. Each thread gets 16 int8 values
packed into `__i32x4` (128 bits). Pointer type must be `int*` (sub-byte data packed
in int32's).

```cpp
__shared__ int8_t sm[32 * 32];  // 32×32 int8
int tid = threadIdx.x;

// Fill shared memory
for (int i = 0; i < 16; i++)
    sm[tid * 16 + i] = (int8_t)((tid * 16 + i) % 127);
__syncthreads();

// DS_READ
__i32x4 reg;
int* ptr = (int*)&sm[tid * 16];
asm volatile("ds_read_m32x32_b8 %0, %1 offset:0\n\ts_waitcnt lgkmcnt(0)"
             : "=v"(reg) : "v"(ptr));

// Unpack: each i32 holds 4 int8 values
int8_t* unpacked = (int8_t*)&reg;  // 16 int8 values
```

---

## End-to-End DS_READ + MMAC Pipeline

```
Global Memory ──coalesced load──▶ Shared Memory (row-major tile)
                                         │
                                   __syncthreads()
                                         │
                              DS_READ (reorder + s_waitcnt lgkmcnt(0))
                                         │
                                         ▼
                              Registers (M-strided format)
                                         │
                              v_mmac (Matrix Multiply-Accumulate)
                                         │
                                         ▼
                              Registers (result)
                                         │
                              Writeback to global memory
```

For tiled GEMM with K-dimension loop:
```
for (k = 0; k < K_total; k += K_tile) {
    // 1. Global → Shared (next tile)
    // 2. __syncthreads()
    // 3. DS_READ → Registers (with s_waitcnt lgkmcnt(0))
    // 4. v_mmac (accumulate)
    // 5. __syncthreads()
}
```

---

## Common DS_READ Mistakes

1. **Missing `s_waitcnt lgkmcnt(0)`**: DS_READ is asynchronous. Without the wait,
   registers will be read before data arrives → garbage results.

2. **Element offset instead of byte offset**: In inline asm, the address register
   must contain a BYTE offset. `tid * 8` is wrong for f32 (should be `tid * 8 * 4`).
   The builtin handles this automatically — prefer it.

3. **Varying VADDR within DS_READ blocks**: Since only the first thread's VADDR
   matters per 16-thread block, using per-thread VADDR that varies within the block
   leads to unexpected behavior. Use a uniform VADDR or ensure threads 0, 16, 32, 48
   have the correct addresses.

4. **Using non-ALT b16 variant**: `ds_read_m32x16_b16` has a hardware bug on gfx928.
   Always use `b16_alt` for f16/bf16 data.

5. **Wrong pointer type for B8/B4**: These expect `int*` (not `int8_t*` or `char*`)
   since sub-byte data is packed into 32-bit integers.

6. **`__fp16` vs `__half` vs `_Float16`**: DS_READ with `__fp16*` pointer type works.
   `__half` (HIP's type) needs `LDS_HALF` typedef with address_space(3). `_Float16`
   is not supported for DS_READ.
