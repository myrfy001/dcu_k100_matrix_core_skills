#!/bin/bash
# Convenience script for compiling and running DCU MatrixCore benchmarks
# Usage: ./run_bench.sh [M] [N] [K] [dtype]

M=${1:-4096}
N=${2:-4096}
K=${3:-7168}
DTYPE=${4:-bf16}

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== Compiling GEMM benchmark ==="
hipcc -std=c++17 --offload-arch=gfx928 -O3 -o "${SCRIPT_DIR}/bench_gemm" "${SCRIPT_DIR}/bench_template.cpp"
if [ $? -ne 0 ]; then
    echo "Compilation failed!"
    exit 1
fi

echo "=== Running: M=$M N=$N K=$K dtype=$DTYPE ==="
"${SCRIPT_DIR}/bench_gemm" "$M" "$N" "$K" "$DTYPE"

echo ""
echo "=== To verify MMAC correctness: ==="
echo "  cd ${SCRIPT_DIR} && ./verify_mmac"
