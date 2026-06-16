---
name: dcu-benchmark
description: |
  Standardized benchmarking methodology for DCU/HIP GPU kernels with thermal-aware alternating benchmarks. Use this skill whenever the user wants to:
  - Benchmark GPU kernel performance accurately (avoiding thermal/state bias)
  - Run alternating performance comparisons between kernel variants
  - Calculate HBM bandwidth from measured latency
  - Detect performance regressions with statistical confidence
  - Verify benchmark stability and identify thermal noise
  - Profile a HIP kernel with PMC counters (hipprof --pmc)
  - Set up a reproducible benchmarking pipeline for DCU kernels
  - Compare two .so files or kernel variants head-to-head
  This skill handles the HOW of benchmarking, not what to optimize (use matrixcore-optimizer for optimization, kernel-audit for quality review).
---

# DCU Kernel Benchmarking — Thermal-Aware Methodology

Standardized benchmark workflow for DCU/HIP GPU kernels. The key insight: GPU thermal
state and clock frequency drift dominate measurements below ~3% difference, so methodology
matters more than measurement precision.

---

## The Alternating Benchmark Protocol

**Never run variant A 100× then variant B 100×.** Thermal state drifts across runs:
GPU starting cold appears faster; GPU starting warm appears slower. Always interleave:

```
A B A B A B ... (alternating, 3-5 rounds)
```

### Standard Benchmark Script Pattern

```python
import ctypes, torch, time, statistics

# ── Setup (shared between variants) ──
# Define your problem dimensions
M, K = <your_M>, <your_K>
N_VALUES = [<your_N_values>]
s = torch.cuda.current_stream()

for N in N_VALUES:
    # Prepare data (same seed for both variants)
    torch.manual_seed(42 + N)
    # ... prepare B (pre-pack if needed), A, scales ...

    results = {}
    for variant_name in ["baseline", "candidate"]:
        lib = lib_baseline if variant_name == "baseline" else lib_candidate

        # Warmup (3-5 iterations, interleaved with other variant)
        for _ in range(3):
            lib.launch(...)  # your kernel launch
        torch.cuda.synchronize()

        # Timing (100 iterations per round, 3-5 rounds)
        for round_num in range(5):
            t0 = time.perf_counter()
            for _ in range(100):
                lib.launch(...)
            torch.cuda.synchronize()
            t_us = (time.perf_counter() - t0) / 100 * 1e6
            bw = compute_bandwidth(M, K, N, t_us)
            print(f"  {variant_name} N={N} round={round_num}: {t_us:.1f}us ({bw:.0f} GB/s)")
```

### Key Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Warmup iterations | 3-5 | Cold caches + power state transitions |
| Timed iterations | 100-200 | Statistical significance, amortizes sync overhead |
| Rounds | 3-5 | Detects thermal drift |
| Sync granularity | Per-round | `torch.cuda.synchronize()` once per ~100 iterations |
| Seed | Fixed per N | Reproducible data, same across variants |

---

## Bandwidth Calculation

Calculate **total effective HBM bandwidth**, not just the dominant component:

```python
def compute_bandwidth(M, K, N, t_us, bytes_per_element=None):
    """t_us = per-iteration time in microseconds.

    Count ALL HBM traffic components:
      - A reads (M * K * sizeof(input_dtype))
      - A writes if quantized (M * K * sizeof(quantized_dtype))
      - B reads (K * N * sizeof(B_dtype))
      - C writes (M * N * sizeof(output_dtype))
      - Scale reads/writes (if applicable)
      - Bias reads (if applicable)
    """
    total_bytes = (
        M * K * sizeof_A +
        M * K * sizeof_A_quantized +  # if quantize step exists
        K * N * sizeof_B +
        M * N * sizeof_C +
        # + scale terms, bias terms as applicable
    )
    bw_gb_s = total_bytes / t_us * 1e6 / 1e9
    return bw_gb_s
```

**Do NOT use simplified formulas** (e.g., only counting B bandwidth). While one component
may dominate at large N, omitting smaller terms inflates the number and makes small-N
comparisons inaccurate.

---

## Thermal Stability Verification

Before trusting benchmark results, verify the GPU is thermally stable:

```bash
# Check GPU temperature and power state
rocm-smi  # Shows Temp, AvgPwr, Perf, PwrCap

# Run alternating benchmark and check for drift
python3 benchmark.py | grep "round="
# Look for: first round consistently faster/slower than later rounds
```

**Signs of thermal instability:**
- First round >2% different from subsequent rounds → increase warmup
- Std dev >1% across rounds → increase cooling delay between rounds
- Monotonic drift (each round slower than previous) → GPU overheating, add `time.sleep(1)` between rounds

---

## Regression Detection

For comparing two kernel variants:

```python
def is_regression(baseline_times, candidate_times, threshold_pct=1.0):
    """Returns True if candidate is significantly slower than baseline."""
    baseline_mean = statistics.mean(baseline_times)
    candidate_mean = statistics.mean(candidate_times)
    delta_pct = (candidate_mean - baseline_mean) / baseline_mean * 100

    baseline_std = statistics.stdev(baseline_times)
    candidate_std = statistics.stdev(candidate_times)

    # Only claim regression if delta exceeds noise
    noise_floor = max(baseline_std, candidate_std) * 2  # 2-sigma
    if abs(delta_pct) < noise_floor / baseline_mean * 100:
        return False, f"within noise (±{noise_floor/baseline_mean*100:.1f}%)"

    if delta_pct > threshold_pct:
        return True, f"+{delta_pct:.1f}% regression (threshold: +{threshold_pct}%)"
    return False, f"{delta_pct:+.1f}% (within threshold)"
```

**Statistical significance rules of thumb:**
- 100 iterations × 5 rounds: can detect ≥0.5% differences reliably
- 100 iterations × 3 rounds: can detect ≥1.0% differences
- <50 iterations: only reliable for >2% differences
- Always report mean ± stddev, not just mean

---

## Profiling with PMC Counters

For deeper analysis, use `hipprof --pmc`. **IMPORTANT**: hipprof inflates timing ~10-15×,
so PMC values are valid but timing is NOT. Use standard timing for performance numbers
and hipprof only for counter values.

```bash
# Compile with debug info for hipprof
hipcc -std=c++17 --offload-arch=gfx928 -O2 -g \
  -fno-honor-nans -fno-honor-infinities \
  -fno-signed-zeros -fno-trapping-math \
  -o bench bench.cpp

# Profile with PMC counters
hipprof --pmc ./bench
```

**Key PMC metrics (gfx928):**

| Metric | What it tells you |
|--------|-------------------|
| VGPR count | Register pressure per kernel |
| SGPR count | Scalar register usage |
| Scratch size | Register spills (should be 0 in inner loops) |
| L1 cache unit active (%) | L1 utilization |
| L1 cache unit stalled (%) | >1% indicates L1 bottleneck |
| L2 cache hit rate (%) | Low = streaming (expected for B data) |
| Processed ALU instructions (%) | <15% = memory-bound |
| Fetch size | Instructions fetched (I-cache pressure indicator) |

---

## Benchmark Report Template

```
# Benchmark Report: <variant-A> vs <variant-B>

## Environment
- GPU: K500SM_AI (gfx928)
- Compiler: hipcc <version>
- DTK: <version>
- Compile flags: <flags>
- GPU temp at start: <temp>C, perf level: <level>

## Results

| dtype | Shape | A (us) | A (GB/s) | B (us) | B (GB/s) | Delta |
|-------|-------|--------|----------|--------|----------|-------|

## Stability
- Std dev across rounds: <value>%
- Thermal drift detected: yes/no

## Verdict
- [ ] B is faster (delta < -1%)
- [ ] B is neutral (|delta| ≤ 1%)
- [ ] B is slower (delta > +1%)
```

---

## Common Benchmarking Mistakes

1. **Sequential (not alternating) benchmarks**: GPU thermal state changes between runs.
   Always alternate A/B.

2. **Too few warmup iterations**: The first 1-2 launches are slower. Use ≥5 warmup iterations.

3. **Sync inside the timing loop**: `torch.cuda.synchronize()` per iteration adds ~3µs overhead
   per call. Batch 100-200 iterations per sync.

4. **Using `time.time()` instead of `time.perf_counter()`**: `time.time()` has ~1ms resolution
   on some systems. `time.perf_counter()` has µs resolution.

5. **Not verifying data is pre-loaded to GPU**: CPU→GPU copies inside the timing loop
   dominate measurement. Pre-load all data before benchmarking.

6. **Background GPU load**: Other processes using the GPU (inference, training) add noise.
   Check `rocm-smi` for GPU utilization before benchmarking.

7. **Different seeds for different variants**: Random data differences can cause small timing
   differences. Use the same seed for both variants.

8. **Omitting small terms from bandwidth calculation**: Small-N comparisons are especially
   sensitive. Always use the full formula with all HBM traffic components.
