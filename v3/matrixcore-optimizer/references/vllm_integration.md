# Integrating HIP MatrixCore Kernels into vLLM

This reference covers the patterns for dropping a custom HIP GEMM kernel into vLLM
as an alternative to the Triton path, with dynamic dispatch based on input shape.

---

## Architecture Overview

```
                  ┌─────────────────────────┐
                  │  vLLM Linear Kernel      │
                  │  (hip_triton_hybrid.py)  │
                  └─────────┬───────────────┘
                            │
                   ┌────────▼────────┐
                   │  M <= threshold? │
                   └────────┬────────┘
                            │
              ┌─────────────┴─────────────┐
              │                           │
     ┌────────▼────────┐        ┌────────▼────────┐
     │  HIP Fast Path   │        │  Triton Fallback │
     │  (fused quantize │        │  (standard path) │
     │   + GEMM)        │        │                  │
     └─────────────────┘        └─────────────────┘
```

---

## Key Patterns

### 1. ctypes FFI for HIP Kernel Launch from Python

The x86-64 ABI pads all function arguments to 8-byte slots. For mixed int/pointer
parameter lists, declare all parameters as `c_void_p`:

```python
_lib = ctypes.CDLL("kernel.so")
_lib.launch_kernel.argtypes = [ctypes.c_void_p] * 14  # NOT mixed c_int/c_void_p
_lib.launch_kernel.restype = ctypes.c_int
```

The ints get sign-extended to 64 bits by the caller, and the callee only reads the
low 32 bits. Mixed `c_int`/`c_void_p` argtypes arrays can cause ABI misalignment.

### 2. B Weight Pre-Packing at Model Load Time

Pack the weight matrix once in `process_weights_after_loading()`, store as a
non-persistent buffer on the layer:

```python
def process_weights_after_loading(self, layer):
    # Standard weight processing first...
    w_q_t = w_q.t().data  # [K, N] int8

    # HIP-specific: pre-pack B
    layer.register_buffer(
        "_hip_b_packed",
        pack_b_for_hip(w_q_t.to(torch.int8)),
        persistent=False,  # won't be saved in state_dict
    )
```

The packed buffer follows the model to the correct device and is freed when the
layer is destroyed.

### 3. Dynamic Dispatch in apply_weights

```python
HIP_M_THRESHOLD = 10  # Tune based on benchmark

def apply_weights(self, layer, x, bias=None):
    if x.shape[0] <= HIP_M_THRESHOLD and bias is None:
        return self._apply_hip(layer, x)    # Fused quantize + GEMM
    else:
        return self._apply_triton(layer, x, bias)  # Standard path
```

The HIP fast path takes raw fp16 activations (NOT pre-quantized) because the HIP
kernel fuses quantization internally. The Triton fallback takes pre-quantized int8
activations via `ops.scaled_int8_quant()`.

### 4. Scratch Buffer Management

The HIP kernel needs temporary buffers for intermediate results. Allocate these
per-invocation:

```python
def _hip_scaled_mm(a_fp16, b_packed, scale_b):
    A_i8   = torch.empty(M, K, dtype=torch.int8,   device="cuda")
    scaleA = torch.empty(M,    dtype=torch.float32, device="cuda")
    sumA   = torch.empty(M,    dtype=torch.float32, device="cuda")
    C      = torch.empty(M, N, dtype=torch.float16, device="cuda")
    # ... launch kernel ...
    return C
```

---

## Choosing the M Threshold

| M range | Recommended | Rationale |
|---------|------------|-----------|
| 1-10 | HIP VPW | A matrix tiny (10-102 KB), VPW streaming wins |
| 11-16 | Benchmark both | Crossover region |
| 17+ | Triton | LDS tiling amortizes better for larger M |

The HIP VPW kernel (Tier 8-11) is designed for the regime where A fits in L2 cache
and B tiles have zero reuse across wavefronts. For larger M, shared-memory tiling
becomes more efficient.

---

## Weight-Offset Correction

Some quantized models apply a post-GEMM correction:
```
C_final = C - scaleA * sumA * scaleB_corrected
```

**Fuse into GEMM epilogue** — don't launch a separate correction kernel. The fusion
adds 1 FMA per output element and eliminates an entire kernel launch plus a read+write
pass over C. This is worth ~25% throughput improvement on the correction path.

Pass `scaleB_corrected` as an optional parameter; when NULL, the kernel skips correction.

---

## Verification

Cross-validate HIP output against Triton using identical inputs:

```python
# Feed HIP's own quantized A and scaleA to Triton for fair comparison
C_hip, scaleA_hip, A_i8_hip, sumA_hip = hip_scaled_mm(A_fp16, B_packed, scaleB)
C_triton = triton_scaled_mm(A_i8_hip, B_kn, scaleA_hip, scaleB)

# Without correction: bit-identical expected (int8 arithmetic is exact)
# With correction: max 1 ULP fp16 (0.25 for values near 256)
```

---

## Compiler Flags

```bash
hipcc -std=c++17 --offload-arch=gfx928 -O2 \
  -fno-honor-nans -fno-honor-infinities \
  -fno-signed-zeros -fno-trapping-math \
  -shared -fPIC -o kernel.so kernel.cpp
```

These flags are sufficient for peak performance. `-O3` provides no measurable gain.
