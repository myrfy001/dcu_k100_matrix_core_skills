/**
 * DCU MatrixCore GEMM Benchmark Template
 *
 * Compile:
 *   hipcc -std=c++17 --offload-arch=gfx928 -O3 -o bench_gemm bench_template.cpp
 *
 * Usage:
 *   ./bench_gemm [M] [N] [K] [dtype]
 *   dtype: f32, f16, bf16 (default: bf16)
 *
 * Customize the kernel (gemm_kernel) with your optimization variant.
 * The harness handles correctness checking, warmup, timing, and TFLOPS reporting.
 */

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <random>
#include <cstring>
#include <chrono>

#define HIP_CHECK(cmd) do { \
    hipError_t _e = (cmd); \
    if (_e != hipSuccess) { \
        std::cerr << "HIP ERR " << __LINE__ << ": " \
                  << hipGetErrorString(_e) << std::endl; exit(1); \
    } \
} while(0)

typedef float __f32x4 __attribute__((__vector_size__(16)));
typedef float __f32x2 __attribute__((__vector_size__(8)));

// ============================================================
// GEMM Kernel (BF16 example — replace with your implementation)
// ============================================================
// Tile: 256×128, TK=16, 1024 threads
constexpr int TM = 256, TN = 128, TK = 16;

__global__ void __launch_bounds__(1024)
gemm_kernel(const __hip_bfloat16* __restrict__ A,
            const __hip_bfloat16* __restrict__ B,
            float* __restrict__ C, int M, int N, int K)
{
    __shared__ __hip_bfloat16 sA[TM * TK];  // [256][16]
    __shared__ __hip_bfloat16 sB[TN * TK];  // [128][16] — transposed B[N][K]

    int tid = threadIdx.x, wid = tid >> 6, lid = tid & 63;
    int row = lid & 15, cg = lid >> 4;          // cg ∈ {0,1,2,3}, row ∈ {0..15}
    int bm = blockIdx.y * TM, bn = blockIdx.x * TN;
    int ms = wid;                                 // wavefront handles M-sub-block ms
    int kb = cg << 2;                             // kb = cg*4 ∈ {0,4,8,12}
    int a_row_base = (ms * 16 + row) * TK;

    // 8 accumulators (one per N sub-block)
    __f32x4 c0 = {0,0,0,0}, c1 = {0,0,0,0}, c2 = {0,0,0,0}, c3 = {0,0,0,0};
    __f32x4 c4 = {0,0,0,0}, c5 = {0,0,0,0}, c6 = {0,0,0,0}, c7 = {0,0,0,0};

    for (int kk = 0; kk < K; kk += TK) {
        // Load A: [TM][TK] row-major
        for (int i = 0; i < 4; i++) {
            int idx = tid * 4 + i, r = idx / TK, c = idx % TK;
            int gm = bm + r, gk = kk + c;
            sA[r * TK + c] = (gm < M && gk < K) ? A[gm * K + gk] : __hip_bfloat16(0.f);
        }
        // Load B: store as [TN][TK] (transposed from B[K][N])
        for (int i = 0; i < 2; i++) {
            int idx = tid * 2 + i, gn_local = idx / TK, gk_local = idx % TK;
            int gk = kk + gk_local, gn = bn + gn_local;
            sB[gn_local * TK + gk_local] = (gk < K && gn < N) ? B[gk * N + gn] : __hip_bfloat16(0.f);
        }
        __syncthreads();

        // Pack A (4 bf16 via memcpy)
        __f32x2 a0;
        __builtin_memcpy(&a0, &sA[a_row_base + kb], sizeof(__f32x2));

        // Pack B + MMAC for each N-sub-block
        __f32x2 b0;
        __builtin_memcpy(&b0, &sB[(  0 + row) * TK + kb], sizeof(__f32x2));
        c0 = __builtin_amdgcn_mmac_f32_16x16x16bf16(a0, b0, c0);
        __builtin_memcpy(&b0, &sB[( 16 + row) * TK + kb], sizeof(__f32x2));
        c1 = __builtin_amdgcn_mmac_f32_16x16x16bf16(a0, b0, c1);
        __builtin_memcpy(&b0, &sB[( 32 + row) * TK + kb], sizeof(__f32x2));
        c2 = __builtin_amdgcn_mmac_f32_16x16x16bf16(a0, b0, c2);
        __builtin_memcpy(&b0, &sB[( 48 + row) * TK + kb], sizeof(__f32x2));
        c3 = __builtin_amdgcn_mmac_f32_16x16x16bf16(a0, b0, c3);
        __builtin_memcpy(&b0, &sB[( 64 + row) * TK + kb], sizeof(__f32x2));
        c4 = __builtin_amdgcn_mmac_f32_16x16x16bf16(a0, b0, c4);
        __builtin_memcpy(&b0, &sB[( 80 + row) * TK + kb], sizeof(__f32x2));
        c5 = __builtin_amdgcn_mmac_f32_16x16x16bf16(a0, b0, c5);
        __builtin_memcpy(&b0, &sB[( 96 + row) * TK + kb], sizeof(__f32x2));
        c6 = __builtin_amdgcn_mmac_f32_16x16x16bf16(a0, b0, c6);
        __builtin_memcpy(&b0, &sB[(112 + row) * TK + kb], sizeof(__f32x2));
        c7 = __builtin_amdgcn_mmac_f32_16x16x16bf16(a0, b0, c7);

        __syncthreads();
    }

    // Writeback
    int gm = bm + ms * 16 + row;
    if (gm >= M) return;
    #define STORE(acc, noff) do { \
        int bb = bn + (noff); \
        if (bb + cg +  0 < N) C[gm * N + bb + cg +  0] = acc[0]; \
        if (bb + cg +  4 < N) C[gm * N + bb + cg +  4] = acc[1]; \
        if (bb + cg +  8 < N) C[gm * N + bb + cg +  8] = acc[2]; \
        if (bb + cg + 12 < N) C[gm * N + bb + cg + 12] = acc[3]; \
    } while(0)
    STORE(c0, 0); STORE(c1, 16); STORE(c2, 32); STORE(c3, 48);
    STORE(c4, 64); STORE(c5, 80); STORE(c6, 96); STORE(c7, 112);
    #undef STORE
}

// ============================================================
// HIPBLAS reference (for correctness)
// ============================================================
void hipblas_gemm(const __hip_bfloat16* A, const __hip_bfloat16* B, float* C,
                  int M, int N, int K);

// ============================================================
// CPU Reference
// ============================================================
template<typename T, typename AccT>
void cpu_gemm(const std::vector<T>& A, const std::vector<T>& B,
              std::vector<AccT>& C, int M_sub, int N_sub, int K_val, int K_global, int N_global)
{
    // K_val: K dimension used for computation (same as original K)
    // K_global: original K dimension of A (for index calculation = global K)
    // N_global: original N dimension of B (for index calculation = global N)
    for (int m = 0; m < M_sub; m++)
        for (int n = 0; n < N_sub; n++) {
            AccT sum = 0;
            for (int k = 0; k < K_val; k++)
                sum += (AccT)(float)A[m * K_global + k] * (AccT)(float)B[k * N_global + n];
            C[m * N_sub + n] = sum;
        }
}

// ============================================================
// Benchmark Harness
// ============================================================
int main(int argc, char** argv) {
    int M = (argc > 1) ? atoi(argv[1]) : 4096;
    int N = (argc > 2) ? atoi(argv[2]) : 4096;
    int K = (argc > 3) ? atoi(argv[3]) : 7168;
    const char* dtype = (argc > 4) ? argv[4] : "bf16";

    std::cout << "============================================================" << std::endl;
    std::cout << " DCU MatrixCore GEMM Benchmark" << std::endl;
    std::cout << "============================================================" << std::endl;
    std::cout << "  M=" << M << " N=" << N << " K=" << K << " dtype=" << dtype << std::endl;
    std::cout << "  Tile: TM=" << TM << " TN=" << TN << " TK=" << TK << std::endl;
    std::cout << "  Threads: " << 1024 << std::endl;

    // Generate data
    std::vector<__hip_bfloat16> hA(M * K), hB(K * N);
    std::vector<float> hC(M * N, 0.0f);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int i = 0; i < M * K; i++) hA[i] = __hip_bfloat16(dist(rng));
    for (int i = 0; i < K * N; i++) hB[i] = __hip_bfloat16(dist(rng));

    // Allocate device memory
    __hip_bfloat16 *dA, *dB;
    float *dC;
    HIP_CHECK(hipMalloc(&dA, M * K * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&dB, K * N * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&dC, M * N * sizeof(float)));
    HIP_CHECK(hipMemcpy(dA, hA.data(), M * K * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dB, hB.data(), K * N * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));

    // Launch config
    dim3 grid((N + TN - 1) / TN, (M + TM - 1) / TM);
    dim3 block(1024);
    std::cout << "  Grid: " << grid.x << "×" << grid.y
              << " (" << grid.x * grid.y << " blocks)" << std::endl;

    constexpr int WARMUP = 5, TIMED = 20;

    // Warmup
    for (int i = 0; i < WARMUP; i++)
        gemm_kernel<<<grid, block>>>(dA, dB, dC, M, N, K);
    HIP_CHECK(hipDeviceSynchronize());

    // Timed runs
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));

    float total_ms = 0;
    for (int i = 0; i < TIMED; i++) {
        HIP_CHECK(hipMemset(dC, 0, M * N * sizeof(float)));
        HIP_CHECK(hipEventRecord(start));
        gemm_kernel<<<grid, block>>>(dA, dB, dC, M, N, K);
        HIP_CHECK(hipEventRecord(stop));
        HIP_CHECK(hipEventSynchronize(stop));
        float ms;
        HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
        total_ms += ms;
    }

    float avg_ms = total_ms / TIMED;
    double total_ops = 2.0 * M * N * K;
    double tflops = total_ops / (avg_ms / 1000.0) / 1e12;

    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));

    // Retrieve result for correctness check
    HIP_CHECK(hipMemcpy(hC.data(), dC, M * N * sizeof(float), hipMemcpyDeviceToHost));

    // Quick correctness (check a few elements against CPU)
    int check_M = std::min(M, 32), check_N = std::min(N, 32);
    std::vector<float> cpu_c(check_M * check_N);
    cpu_gemm(hA, hB, cpu_c, check_M, check_N, K, K, N);
    double max_rel_err = 0;
    for (int m = 0; m < check_M; m++)
        for (int n = 0; n < check_N; n++) {
            double ref = cpu_c[m * check_N + n];
            double gpu = hC[m * N + n];
            double rel = (std::fabs(ref) > 1e-3) ? std::fabs(ref - gpu) / std::fabs(ref)
                                                  : std::fabs(ref - gpu);
            if (rel > max_rel_err) max_rel_err = rel;
        }
    bool correct = (max_rel_err < 0.05);  // bf16 has 2% error per element, allow accumulation

    // Report
    std::cout << std::endl;
    std::cout << "  Avg time:    " << std::fixed << std::setprecision(3) << avg_ms << " ms" << std::endl;
    std::cout << "  Throughput:  " << std::setprecision(4) << tflops << " TFLOPS" << std::endl;
    std::cout << "  Correctness: " << (correct ? "PASS" : "FAIL")
              << " (max_rel_err=" << std::scientific << max_rel_err << ")" << std::endl;
    std::cout << "  % Peak (bf16): " << std::fixed << std::setprecision(1)
              << (tflops / 170.0 * 100) << "%" << std::endl;

    // Cleanup
    HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dB)); HIP_CHECK(hipFree(dC));

    return correct ? 0 : 1;
}
