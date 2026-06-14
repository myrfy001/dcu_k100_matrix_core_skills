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
and deployment-ready. Based on lessons from auditing 20+ kernel variants through
the v355–v373 optimization journey on gfx928.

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
- ☐ `global_load_dwordx4 ... slc` — B loads use streaming L2 bypass
- ☐ `v_mmac_i32_16x16x32_i8` (or appropriate variant) — MatrixCore instructions present
- ☐ `s_waitcnt vmcnt(N)` — properly placed VMEM barriers
- ☐ No unexpected spills to scratch (search for `buffer_store` / `buffer_load` in non-epilogue code)
- ☐ VGPR count per kernel matches expectations (check `.vgpr_count` or `.vgpr_spill_count` in asm header)

**Red flags:**
- `v_fma_f32` + `v_mul_f32` sequences instead of `v_fma_mix_f32` → compiler missed fusion opportunity
- `v_min_f32` / `v_max_f32` pairs instead of `v_med3_f32` → clamp not recognized
- `v_cmp_*` + conditional branch in inner loop → branch not eliminated
- Scratch usage in GEMM inner loop → VGPR pressure too high for chosen MLP

### 2. Launch Bounds Verification

Check `__launch_bounds__` attributes on each kernel:

- ☐ Quantize kernel: appropriate thread count (128 or 256 depending on N range)
- ☐ GEMM kernels: `__launch_bounds__(64)` for single-wavefront blocks
- ☐ VGPR count allows ≥7 concurrent wavefronts per SIMD (VGPR ≤ 35 for 64-thread blocks)
- ☐ No kernel uses `__launch_bounds__` with min_warps that can't be satisfied by VGPR count

**VGPR occupancy formula (gfx928, 64-thread WF):**
```
WFs/SIMD = floor(256 / VGPR)
Concurrent WFs/CU = WFs/SIMD × 4 SIMDs
```

### 3. Dispatch Logic Audit

Verify the kernel dispatch logic in the launcher function:

- ☐ Per-N dispatch thresholds are empirically validated (not guessed)
- ☐ Each threshold is benchmarked at ALL N values, not just the boundary
- ☐ Grid dimensions are correct for each kernel variant
- ☐ `blocks_m = (M + 15) / 16` — M-padding handles non-multiples of 16
- ☐ `N_groups`, `K_blocks`, `ng_pairs` calculations match kernel expectations
- ☐ `hipGetLastError()` is checked after all kernel launches

### 4. B Packing Format Consistency

This is the #1 source of silently wrong results.

- ☐ Each kernel variant uses the correct B packing function
- ☐ 1-NG kernel → `pack_b_int8_1ng_interleaved` (K-major, [K_blocks, N_groups, 1024])
- ☐ 2-NG kernel → `pack_b_int8_vmmac_fine_interleaved` (K-major, [K_blocks, ng_pairs, 2048])
- ☐ Interleaved kernel → same as 2-NG packer
- ☐ V199 fallback → `pack_b_int8_vmmac_offset_opt` (different axis order!)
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
- ☐ README.md references the correct kernel version and performance numbers
- ☐ README.md lists the correct .so file names
- ☐ No stale .so files from previous kernel versions in the deployment directory
- ☐ Only active .so files present: primary champion + fallback (if any)
- ☐ Patch files are documented: which ones are auto-applied vs baked into source
- ☐ All Python imports use the correct relative/absolute paths for the target install location

**Stale file detection:**
```bash
# List .so files in deployment dir
ls -la vllm_patch/*.so
# Cross-reference with install.sh copy commands
grep 'cp.*\.so' vllm_patch/install.sh
# Any .so not copied by install.sh is stale
```

### 6. Python Wrapper Audit

- ☐ ctypes argtypes match the C launcher function signature (count and types)
- ☐ `ctypes.c_void_p(0)` / `NULL` is used for optional pointer arguments
- ☐ All GPU buffers are pre-allocated in `__init__` (CUDA graph safety)
- ☐ `forward()` has zero GPU allocations (cudaMalloc during forward breaks graphs)
- ☐ dtype flag (0=fp16, 1=bf16) is passed correctly
- ☐ `torch.cuda.current_stream()` is used (not hardcoded stream 0)
- ☐ Bias pointer is conditionally passed (NULL when bias is None)
- ☐ Fallback kernel paths handle unsupported dtype combinations with clear errors
- ☐ `hipGetLastError()` return value is checked (non-zero → RuntimeError)

### 7. Correctness Verification

- ☐ Bit-exact match against CPU numpy int32 reference for at least one N value
- ☐ All N values tested for correctness (not just performance benchmarks)
- ☐ Both fp16 and bf16 paths tested (if applicable)
- ☐ Bias path tested (if applicable)
- ☐ A_i8 and scaleA outputs verified (not just C matrix)
- ☐ Non-uniform B values used in at least one test (B[n,k]=n diagnostic)
- ☐ max_diff = 0 for int8 path (exact comparison required)
- ☐ Scales match across variants (not bit-equivalent but within fp32 epsilon)

### 8. Performance Verification

- ☐ All N values benchmarked (not just the extremes)
- ☐ Both fp16 and bf16 benchmarked
- ☐ Alternating benchmark pattern used (A, B, A, B, ...)
- ☐ 5+ warmup iterations before timing
- ☐ 100+ timed iterations for statistical significance
- ☐ Bandwidth calculated correctly (total HBM traffic ÷ time)
- ☐ <1% variance across repeated benchmark rounds
- ☐ Performance within ±2% of champion kernel at each N
- ☐ No regression at any N value (even if average is better)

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
| N | fp16 (us) | fp16 (GB/s) | bf16 (us) | bf16 (GB/s) |
|---|-----------|-------------|-----------|-------------|
```

---

## Common Audit Findings

These are issues found repeatedly across kernel audits:

1. **install.sh copies wrong .so**: The most common deployment bug. Version number in .so name doesn't match version in Python wrapper.

2. **README references abandoned kernel**: Documentation drifts as kernels evolve. README might reference "final36" when the deployed kernel is v373.

3. **Stale .so from intermediate dev kernels**: v313, v316, v319 .so files accumulate in the deployment directory. Safe to remove — install.sh only copies the champion and fallback.

4. **Patch file not applied by install.sh**: check each .patch file against install.sh to confirm it's applied. Some patches may be "baked into source" (already applied to the local copy being installed).

5. **VGPR regression from template instantiation**: Template-based dual-dtype can increase VGPR by 1-2 vs manual duplication. Check assembly for both fp16 and bf16 instantiations separately.

6. **Missing bias NULL check in Python wrapper**: bias.data_ptr() crashes when bias is None. Must use conditional `bias.data_ptr() if bias is not None else NULL`.

7. **Bandwidth formula includes wrong terms**: ensure bandwidth calculation includes A_fp16 read, A_i8 write, B read, C write, scaleA write, scaleB read. Omitting terms inflates the reported bandwidth number.

---

## When to Audit

Run a full audit:
- Before deploying any kernel to production
- After any change to the launcher dispatch logic
- After any change to B packing format
- After upgrading the compiler or DTK version
- When a performance regression is suspected
- As a periodic health check (weekly for actively developed kernels)
