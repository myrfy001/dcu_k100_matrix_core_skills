# DCU Kernel Skills — Changelog

## v3.0.0 (2026-06-14) — Multi-Skill Expansion

**Major update.** Repository renamed from `matrix_core_skills` to `dcu_kernel_skills`.
Expanded from a single MatrixCore optimizer skill to a family of three DCU kernel skills.

### Repository Changes

- **Renamed**: `matrix_core_skills` → `dcu_kernel_skills` (reflects multi-skill scope)
- **v3/ directory**: Contains all three skills as independent subdirectories

### Skill: matrixcore-optimizer (updated)

- **SKILL.md** — New major section: "Tiny-M W8A8 GEMM: Complete Optimization Playbook (v373 Case Study)" with 6 design decisions:
  1. B Matrix Layout — K-Major, Large Stride (≥1 MB between K-blocks)
  2. Memory-Level Parallelism vs VGPR Tradeoff (MLP=3, VGPR=35 sweet spot)
  3. L2 Cache Partitioning — B bypasses (slc), A caches (no slc)
  4. Register-Cached Quantize (v366 technique, eliminates second A read)
  5. Epilogue Optimization (v373: remove always-true branches, register-constrained barriers)
  6. Per-N Kernel Dispatch (empirically validated thresholds)
- **New pitfalls #25-#33**: B layout stride requirements, non-monotonic MLP, dispatch threshold sensitivity, compiler micro-optimizations already optimal, "memory" clobber vs register constraints, fused quantize+GEMM counterproductive, K-splitting precision loss, predictable branch elimination neutral, alternating benchmark necessity
- **New checklist**: "Full Optimization Checklist for Tiny-M W8A8" (12 items)
- **New section**: "Benchmarking Discipline" (alternating benchmarks, warmup, sync granularity, stability verification)
- ~200 lines of new content distilled from v355–v373 optimization journey (20 kernel variants)

### New Skill: kernel-audit

Systematic audit workflow for DCU/HIP GPU kernels:
- **8 audit categories**: Assembly, Launch Bounds, Dispatch Logic, B Packing Format, Deployment Artifacts, Python Wrapper, Correctness, Performance
- **Assembly audit**: verify compiler generates v_max3_f32, v_med3_f32, v_fma_mix_f32, global_load_dwordx4 slc
- **Deployment audit**: install.sh correctness, README freshness, stale .so detection
- **B packing diagnostic**: A=1, B[n,k]=n test that catches every format mismatch
- **Audit report template**: standardized PASS/FAIL report with severity classification
- **Common audit findings**: 7 documented patterns from production deployment audits

### New Skill: dcu-benchmark

Standardized benchmarking methodology with thermal-aware protocols:
- **Alternating benchmark protocol**: A-B-A-B pattern with rationale (GPU thermal state drift, false positive case study)
- **Bandwidth calculation**: full HBM traffic formula with all components
- **Thermal stability verification**: detection of drift, warmup guidelines, mitigation
- **Regression detection**: statistical significance framework with noise floor analysis
- **PMC profiling guide**: key metrics table, hipprof usage (timing inflated 10-15× warning)
- **Benchmark report template**: standardized output format
- **8 common benchmarking mistakes**: sequential benchmarks, insufficient warmup, sync-in-loop, wrong timer, pre-loading B, background load, different seeds, simplified bandwidth
- **Bundled script**: `scripts/bench_int8_scaled_mm.py` — ready-to-use alternating benchmark harness

### Diff from v2.0.0

| File | Status |
|------|--------|
| SKILL.md (matrixcore-optimizer) | ~200 lines added |
| kernel-audit/SKILL.md | New (273 lines) |
| dcu-benchmark/SKILL.md | New (206 lines) |
| dcu-benchmark/scripts/bench_int8_scaled_mm.py | New (157 lines) |
| CHANGELOG.md | Updated |
| VERSION | 2.0.0 → 3.0.0 |

---

## v2.0.0 (2026-06-11)

**Major update.** Significant new content and corrections across 3 files.

### Changes

- **SKILL.md** — BF16 streaming ceiling raised 75%→81.2% (from Tier 12 discovery). New section "v_mmac Output Column Mapping" with precise 4×4 bit-transpose mapping, cg role clarification, and packed B thr_off formula. Added pitfalls #14-#17 (s_clause, over-unrolling, A=1/B=1 test trap, wrong thr_off).
- **references/mmac_instructions.md** — New section "Precise Output Column Mapping (Verified on gfx928)" with verified thread-to-column table, 4×4 bit-transpose formula, self-inverse proof, and packed B addressing implications.
- **references/optimization_guide.md** — New **Tier 12**: 2-waitcnt ASM pipeline for Tiny-M GEMM (524→643 GB/s, +26%). Documents single-asm-block pattern, why 1-waitcnt is slower, why s_clause doesn't work on gfx928. Updated pitfalls #14-#17. Corrected output column mapping and packed B lane swizzle throughout.

### Diff from v1.0.0

| File | Lines changed |
|------|-------------|
| SKILL.md | ~60 lines |
| references/mmac_instructions.md | ~50 lines |
| references/optimization_guide.md | ~95 lines |

### v2 Directory

Full snapshot at `v2/` — 11 files matching source exactly.

## v1.0.0 (2026-06-11)

**First backup version.** Snapshot of the MatrixCore optimizer skill from Claude Code skills directory.

### Contents

- `v1/SKILL.md` — Main skill definition and workflow guide
- `v1/references/ds_read_instructions.md` — DS_READ instruction catalog
- `v1/references/mmac_instructions.md` — MMAC instruction catalog with per-type kernel examples
- `v1/references/optimization_guide.md` — Full optimization playbook
- `v1/references/roofline_model.md` — DCU K100 roofline model
- `v1/references/vllm_integration.md` — vLLM integration guide
- `v1/scripts/bench_gemm` — Precompiled GEMM benchmark binary
- `v1/scripts/bench_template.cpp` — Benchmark harness template
- `v1/scripts/run_bench.sh` — Benchmark runner script
- `v1/scripts/verify_mmac` — Precompiled MMAC verification binary
- `v1/scripts/verify_mmac.cpp` — MMAC correctness test harness

### Source

Backed up from `/root/.claude/skills/matrixcore-optimizer/`
