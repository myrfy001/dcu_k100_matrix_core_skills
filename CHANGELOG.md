# MatrixCore Optimizer Skill — Changelog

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
