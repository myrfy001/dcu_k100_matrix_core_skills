---
name: kernel-audit
description: |
  Systematic audit workflow for DCU/HIP GPU kernels — verify correctness, performance, and deployment readiness. Use this skill whenever the user wants to:
  - Audit a GPU kernel for correctness (assembly review, dispatch logic, packing format consistency)
  - Verify kernel deployment artifacts (install.sh, README, stale .so cleanup, Python wrappers)
  - Check that a HIP kernel is production-ready before deployment
  - Review compiler-generated assembly for optimal instruction generation
  - Validate B matrix packing format matches kernel expectations
  - Scan for stale compiled .so files and deployment inconsistencies
  - Verify ctypes FFI argument alignment in Python wrappers
  - Perform a comprehensive kernel quality gate review
  This skill is for kernel auditing, not for writing or optimizing kernels (use matrixcore-optimizer for that).
---

# DCU Kernel Audit — Production Quality Gate

Systematic audit workflow for verifying DCU/HIP GPU kernels are correct, performant,
and deployment-ready.

---

## Audit Checklist

Run through every item. Each "FAIL" is a blocker for production deployment.

### 1. Assembly Audit

Generate assembly and verify the compiler produces optimal instructions:

```bash
hipcc -std=c++17 --offload-arch=gfx928 -O2 -save-temps \
  -fno-honor-nans -fno-honor-infinities \
  -fno-signed-zeros -fno-trapping-math \
  -shared -fPIC -o kernel.so kernel.cpp
# Assembly in: kernel-hip-amdgcn-amd-amdhsa-gfx928.s
```

**Check for:**
- ☐ `v_max3_f32` — quantize max pass uses hardware 3-way max (not separate fabs+fmax)
- ☐ `v_med3_f32` — quantize clamp uses hardware median (not fmin+fmax pair)
- ☐ `v_fma_mix_f32` — fp16 multiply-add uses fused instruction
- ☐ `global_load_dwordx4 ... slc` — streaming B loads use L2 bypass (if applicable)
- ☐ `v_mmac_*` (appropriate variant) — MatrixCore instructions present
- ☐ `s_waitcnt vmcnt(N)` — properly placed VMEM barriers
- ☐ No unexpected spills to scratch (search for `buffer_store` / `buffer_load` in non-epilogue code)
- ☐ VGPR count per kernel matches expectations (check `.vgpr_count` or `.vgpr_spill_count` in asm header)

**Red flags:**
- `v_fma_f32` + `v_mul_f32` sequences instead of `v_fma_mix_f32` → compiler missed fusion
- `v_min_f32` / `v_max_f32` pairs instead of `v_med3_f32` → clamp not recognized
- `v_cmp_*` + conditional branch in inner loop → branch not eliminated
- Scratch usage in GEMM inner loop → VGPR pressure too high for chosen MLP

### 2. Launch Bounds Verification

Check `__launch_bounds__` attributes on each kernel:

- ☐ Quantize kernel: appropriate thread count for the workload
- ☐ GEMM kernels: `__launch_bounds__(64)` for single-wavefront blocks (streaming GEMM)
- ☐ LDS-based kernels: appropriate thread count for tile size
- ☐ VGPR count allows sufficient concurrent wavefronts per SIMD
- ☐ No kernel uses `__launch_bounds__` with min_warps that can't be satisfied by VGPR count

**VGPR occupancy formula (gfx928, 64-thread WF):**
```
WFs/SIMD = floor(256 / VGPR)
Concurrent WFs/CU = WFs/SIMD × 4 SIMDs
```

### 3. Dispatch Logic Audit

Verify the kernel dispatch logic in the launcher function:

- ☐ Per-shape dispatch thresholds are empirically validated (not guessed)
- ☐ Each threshold is benchmarked at ALL shape values, not just the boundary
- ☐ Grid dimensions are correct for each kernel variant
- ☐ M-padding handles non-multiples of tile size correctly
- ☐ Workgroup count calculations match kernel expectations
- ☐ `hipGetLastError()` is checked after all kernel launches

### 4. B Packing Format Consistency

This is the #1 source of silently wrong results.

- ☐ Each kernel variant uses the correct B packing function
- ☐ Single-NG kernel → appropriate single-group packer
- ☐ Multi-NG kernel → appropriate multi-group packer
- ☐ Streaming kernel → appropriate interleaved packer
- ☐ Fallback kernel → verify its packer matches (may use different axis order!)
- ☐ Smoke test: A=1, B[n,k]=n, verify C[row,col] = K × col

**The diagnostic test that catches every format bug:**
```python
B_kn = torch.arange(N, dtype=torch.int8).unsqueeze(0).expand(K, -1)  # B[n,k]=n
A_in = torch.ones(M, K, dtype=torch.float16, device='cuda')
# ... run kernel ...
expected = torch.full((M, N), K * torch.arange(N, dtype=torch.float32))
assert torch.allclose(C.float(), expected.float(), rtol=0.01)
```

### 5. Deployment Artifact Audit

Check all files in the deployment directory:

- ☐ `install.sh` copies the correct .so files (not stale versions)
- ☐ `install.sh` copies all required Python modules (packers, wrappers)
- ☐ `install.sh` applies all needed patches
- ☐ README references the correct kernel version and performance numbers
- ☐ README lists the correct .so file names
- ☐ No stale .so files from previous kernel versions in the deployment directory
- ☐ Only active .so files present: primary champion + fallback (if any)
- ☐ Patch files are documented: which ones are auto-applied vs baked into source
- ☐ All Python imports use the correct relative/absolute paths for the target install location

**Stale file detection:**
```bash
# List .so files in deployment dir
ls -la deploy_dir/*.so
# Cross-reference with install.sh copy commands
grep 'cp.*\.so' deploy_dir/install.sh
# Any .so not copied by install.sh is stale
```

### 6. Python Wrapper Audit

- ☐ ctypes argtypes match the C launcher function signature (count and types)
- ☐ `ctypes.c_void_p(0)` / `NULL` is used for optional pointer arguments
- ☐ All GPU buffers are pre-allocated in `__init__` (CUDA graph safety)
- ☐ `forward()` has zero GPU allocations (cudaMalloc during forward breaks graphs)
- ☐ dtype flag is passed correctly
- ☐ `torch.cuda.current_stream()` is used (not hardcoded stream 0)
- ☐ Optional pointer arguments are conditionally passed (NULL when not provided)
- ☐ Fallback kernel paths handle unsupported dtype combinations with clear errors
- ☐ `hipGetLastError()` return value is checked (non-zero → RuntimeError)

### 7. Correctness Verification

- ☐ Bit-exact match against CPU reference for at least one shape value
- ☐ All shape values tested for correctness (not just performance benchmarks)
- ☐ All dtype paths tested (if applicable)
- ☐ Optional computation paths tested (bias, correction, etc.)
- ☐ Intermediate outputs verified (not just final output matrix)
- ☐ Non-uniform B values used in at least one test (B[n,k]=n diagnostic)
- ☐ Exact comparison for integer paths
- ☐ Quantization scales match across variants (within fp32 epsilon)

### 8. Performance Verification

- ☐ All shape values benchmarked (not just the extremes)
- ☐ All dtype paths benchmarked
- ☐ Alternating benchmark pattern used (A, B, A, B, ...)
- ☐ 5+ warmup iterations before timing
- ☐ 100+ timed iterations for statistical significance
- ☐ Bandwidth calculated correctly (all HBM traffic components included)
- ☐ <1% variance across repeated benchmark rounds
- ☐ Performance within ±2% of champion kernel at each shape
- ☐ No regression at any shape value (even if average is better)

---

## Audit for LDS-Based vs Streaming GEMM

Different kernel architectures need different audit focus:

| Audit Area | LDS-Based GEMM | Streaming GEMM (no LDS) |
|-----------|---------------|------------------------|
| Shared memory | Verify LDS ≤ 64KB, no bank conflicts | Verify LDS = 0 |
| B layout | Check sB[N][K] transpose | Check packed B format, thr_off formula |
| Synchronization | Verify `__syncthreads()` placement | Verify NO `__syncthreads()` |
| Cache hints | slc may be harmful | slc on B loads, no slc on A |
| VGPR target | Keep low for occupancy | 32-40 sweet spot for MLP |
| Grid config | Blocks based on M/N tile count | Maximize for streaming occupancy |

---

## Audit Report Template

After completing the audit, produce a report with this structure:

```
# Kernel Audit Report: <kernel-name>

## Summary
| Category | Status | Issues |
|----------|--------|--------|
| Assembly | PASS/FAIL | # issues |
| Launch Bounds | PASS/FAIL | # issues |
| Dispatch Logic | PASS/FAIL | # issues |
| B Packing | PASS/FAIL | # issues |
| Deployment Artifacts | PASS/FAIL | # issues |
| Python Wrapper | PASS/FAIL | # issues |
| Correctness | PASS/FAIL | # issues |
| Performance | PASS/FAIL | # issues |

## Issues Found
| # | Severity | Category | Issue | Location |
|---|----------|----------|-------|----------|

## Recommendations
- Blocking issues (must fix before deployment):
- Non-blocking issues (fix at convenience):

## Performance Summary
| Shape | dtype | Time (us) | Bandwidth (GB/s) |
|-------|-------|-----------|-----------------|
```

---

## Common Audit Findings (Patterns, Not Version-Specific)

These are categories of issues found repeatedly across kernel audits:

1. **install.sh copies wrong .so**: The most common deployment bug. Version number in .so
   name doesn't match version in Python wrapper. Check all copy commands against actual
   file names.

2. **README references abandoned kernel**: Documentation drifts as kernels evolve.
   Verify every .so name and performance number in the README matches the deployed files.

3. **Stale .so from intermediate dev kernels**: Development .so files accumulate in the
   deployment directory. Cross-reference with install.sh — any .so not explicitly
   copied is safe to remove.

4. **Patch file not applied by install.sh**: Check each .patch file against install.sh to
   confirm it's applied. Some patches may be "baked into source" (already applied to the
   local copy being installed). Document which is which.

5. **VGPR regression from template instantiation**: Template-based dual-dtype can increase
   VGPR by 1-2 vs manual duplication. Check assembly for each dtype instantiation separately.

6. **Missing NULL check for optional pointer arguments**: `ptr.data_ptr()` crashes when the
   tensor is None. Must use conditional `ptr.data_ptr() if ptr is not None else NULL`.

7. **Bandwidth formula includes wrong terms**: Ensure bandwidth calculation includes ALL
   HBM traffic components (A reads, A writes if quantized, B reads, C writes, scale
   reads/writes). Omitting terms inflates the reported bandwidth.

8. **Kernel-vs-kernel validation**: Always include at least one independent CPU reference
   test. Two kernels can produce identical (wrong) output if they share the same format
   assumption.

---

## When to Audit

Run a full audit:
- Before deploying any kernel to production
- After any change to the launcher dispatch logic
- After any change to B packing format
- After upgrading the compiler or DTK version
- When a performance regression is suspected
- As a periodic health check (weekly for actively developed kernels)
