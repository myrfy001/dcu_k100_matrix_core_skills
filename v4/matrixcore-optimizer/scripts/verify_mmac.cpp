/**
 * MatrixCore MMAC Instruction Correctness Test (all 7 types)
 *
 * Verifies each v_mmac variant produces correct results against CPU reference.
 * Compile: hipcc -std=c++17 --offload-arch=gfx928 -O2 -o verify_mmac verify_mmac.cpp
 * Run: ./verify_mmac
 *
 * Expected: All 7 tests PASS.
 */

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <cstring>
#include <cstdint>

#define HIP_CHECK(cmd) do { \
    hipError_t _e = (cmd); \
    if (_e != hipSuccess) { \
        std::cerr << "HIP ERR " << __LINE__ << ": " \
                  << hipGetErrorString(_e) << std::endl; exit(1); \
    } \
} while(0)

// clang native vector types
typedef float __f32x4 __attribute__((__vector_size__(16)));
typedef float __f32x2 __attribute__((__vector_size__(8)));
typedef int   __i32x4 __attribute__((__vector_size__(16)));

// ============================================================
// Test 1: FP32 K=4
// ============================================================
__global__ void k_test_f32_k4(const float* A, const float* B, float* C) {
    int tid = threadIdx.x, row = tid % 16, col_grp = tid / 16;
    float a = A[row * 4 + col_grp];
    float b = B[col_grp * 16 + row];
    __f32x4 c = {0,0,0,0};
    c = __builtin_amdgcn_mmac_f32_16x16x4f32(a, b, c);
    C[row * 16 + col_grp + 0]  = c[0];
    C[row * 16 + col_grp + 4]  = c[1];
    C[row * 16 + col_grp + 8]  = c[2];
    C[row * 16 + col_grp + 12] = c[3];
}

// ============================================================
// Test 2: FP32 K=8
// ============================================================
__global__ void k_test_f32_k8(const float* A, const float* B, float* C) {
    int tid = threadIdx.x, row = tid % 16, k_base = (tid / 16) * 2;
    __f32x2 a = {A[row * 8 + k_base], A[row * 8 + k_base + 1]};
    __f32x2 b = {B[k_base * 16 + row], B[(k_base + 1) * 16 + row]};
    __f32x4 c = {0,0,0,0};
    c = __builtin_amdgcn_mmac_f32_16x16x8f32(a, b, c);
    int col_grp = tid / 16;
    C[row * 16 + col_grp + 0]  = c[0];
    C[row * 16 + col_grp + 4]  = c[1];
    C[row * 16 + col_grp + 8]  = c[2];
    C[row * 16 + col_grp + 12] = c[3];
}

// ============================================================
// Test 3: TF32 K=8
// ============================================================
__global__ void k_test_tf32(const float* A, const float* B, float* C) {
    int tid = threadIdx.x, row = tid % 16, k_base = (tid / 16) * 2;
    __f32x2 a = {A[row * 8 + k_base], A[row * 8 + k_base + 1]};
    __f32x2 b = {B[k_base * 16 + row], B[(k_base + 1) * 16 + row]};
    __f32x4 c = {0,0,0,0};
    c = __builtin_amdgcn_mmac_f32_16x16x8tf32(a, b, c);
    int col_grp = tid / 16;
    C[row * 16 + col_grp + 0]  = c[0];
    C[row * 16 + col_grp + 4]  = c[1];
    C[row * 16 + col_grp + 8]  = c[2];
    C[row * 16 + col_grp + 12] = c[3];
}

// ============================================================
// Test 4: FP16 K=16
// ============================================================
__global__ void k_test_f16(const __half* A, const __half* B, float* C) {
    int tid = threadIdx.x, row = tid % 16, k_base = (tid / 16) * 4;
    __f32x2 a, b;
    {
        __half ha[4];
        for (int i = 0; i < 4; i++) ha[i] = A[row * 16 + k_base + i];
        __builtin_memcpy(&a, ha, sizeof(__f32x2));
    }
    {
        __half hb[4];
        for (int i = 0; i < 4; i++) hb[i] = B[(k_base + i) * 16 + row];
        __builtin_memcpy(&b, hb, sizeof(__f32x2));
    }
    __f32x4 c = {0,0,0,0};
    c = __builtin_amdgcn_mmac_f32_16x16x16f16(a, b, c);
    int col_grp = tid / 16;
    C[row * 16 + col_grp + 0]  = c[0];
    C[row * 16 + col_grp + 4]  = c[1];
    C[row * 16 + col_grp + 8]  = c[2];
    C[row * 16 + col_grp + 12] = c[3];
}

// ============================================================
// Test 5: BF16 K=16
// ============================================================
__global__ void k_test_bf16(const __hip_bfloat16* A, const __hip_bfloat16* B, float* C) {
    int tid = threadIdx.x, row = tid % 16, k_base = (tid / 16) * 4;
    __f32x2 a, b;
    {
        __hip_bfloat16 ba[4];
        for (int i = 0; i < 4; i++) ba[i] = A[row * 16 + k_base + i];
        __builtin_memcpy(&a, ba, sizeof(__f32x2));
    }
    {
        __hip_bfloat16 bb[4];
        for (int i = 0; i < 4; i++) bb[i] = B[(k_base + i) * 16 + row];
        __builtin_memcpy(&b, bb, sizeof(__f32x2));
    }
    __f32x4 c = {0,0,0,0};
    c = __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c);
    int col_grp = tid / 16;
    C[row * 16 + col_grp + 0]  = c[0];
    C[row * 16 + col_grp + 4]  = c[1];
    C[row * 16 + col_grp + 8]  = c[2];
    C[row * 16 + col_grp + 12] = c[3];
}

// ============================================================
// Test 6: INT8 K=32
// ============================================================
__global__ void k_test_i8(const int8_t* A, const int8_t* B, int32_t* C) {
    int tid = threadIdx.x, row = tid % 16, k_base = (tid / 16) * 8;

    long a_pack = 0;
    {
        uint8_t* p = (uint8_t*)&a_pack;
        for (int i = 0; i < 8; i++) p[i] = (uint8_t)A[row * 32 + k_base + i];
    }
    long b_pack = 0;
    {
        uint8_t* p = (uint8_t*)&b_pack;
        for (int i = 0; i < 8; i++) p[i] = (uint8_t)B[(k_base + i) * 16 + row];
    }
    __i32x4 c = {0,0,0,0};
    c = __builtin_amdgcn_mmac_i32_16x16x32i8(a_pack, b_pack, c);
    int col_grp = tid / 16;
    C[row * 16 + col_grp + 0]  = c[0];
    C[row * 16 + col_grp + 4]  = c[1];
    C[row * 16 + col_grp + 8]  = c[2];
    C[row * 16 + col_grp + 12] = c[3];
}

// ============================================================
// Test 7: UINT8 K=32
// ============================================================
__global__ void k_test_u8(const uint8_t* A, const uint8_t* B, int32_t* C) {
    int tid = threadIdx.x, row = tid % 16, k_base = (tid / 16) * 8;

    unsigned long a_pack = 0;
    {
        uint8_t* p = (uint8_t*)&a_pack;
        for (int i = 0; i < 8; i++) p[i] = A[row * 32 + k_base + i];
    }
    unsigned long b_pack = 0;
    {
        uint8_t* p = (uint8_t*)&b_pack;
        for (int i = 0; i < 8; i++) p[i] = B[(k_base + i) * 16 + row];
    }
    __i32x4 c = {0,0,0,0};
    c = __builtin_amdgcn_mmac_i32_16x16x32u8(a_pack, b_pack, c);
    int col_grp = tid / 16;
    C[row * 16 + col_grp + 0]  = c[0];
    C[row * 16 + col_grp + 4]  = c[1];
    C[row * 16 + col_grp + 8]  = c[2];
    C[row * 16 + col_grp + 12] = c[3];
}

// ============================================================
// CPU Reference: C[M][N] += A[M][K] × B[K][N]
// ============================================================
template<typename T, typename AccT>
void cpu_gemm(const T* A, const T* B, AccT* C, int M, int N, int K) {
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++)
            for (int k = 0; k < K; k++)
                C[m * N + n] += (AccT)A[m * K + k] * (AccT)B[k * N + n];
}

// ============================================================
// Test harness
// ============================================================
struct TestResult {
    const char* name;
    bool pass;
    double max_error;
};

template<typename T>
TestResult run_float_test(const char* name, int K,
    void (*kernel)(const T*, const T*, float*),
    const std::vector<T>& A, const std::vector<T>& B,
    double rel_tol)
{
    constexpr int M = 16, N = 16;
    int threads = 64;

    T *dA, *dB;
    float *dC;
    HIP_CHECK(hipMalloc(&dA, M * K * sizeof(T)));
    HIP_CHECK(hipMalloc(&dB, K * N * sizeof(T)));
    HIP_CHECK(hipMalloc(&dC, M * N * sizeof(float)));

    HIP_CHECK(hipMemcpy(dA, A.data(), M * K * sizeof(T), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dB, B.data(), K * N * sizeof(T), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(dC, 0, M * N * sizeof(float)));

    kernel<<<1, threads>>>(dA, dB, dC);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> gpu_result(M * N);
    HIP_CHECK(hipMemcpy(gpu_result.data(), dC, M * N * sizeof(float), hipMemcpyDeviceToHost));

    // CPU reference
    std::vector<float> cpu_result(M * N, 0.0f);
    cpu_gemm(A.data(), B.data(), cpu_result.data(), M, N, K);

    // Compare
    double max_err = 0.0;
    bool pass = true;
    for (int i = 0; i < M * N; i++) {
        double ref = cpu_result[i];
        double gpu = gpu_result[i];
        double abs_err = std::fabs(ref - gpu);
        double rel_err = (std::fabs(ref) > 1e-6) ? abs_err / std::fabs(ref) : abs_err;
        if (rel_err > rel_tol) {
            pass = false;
            if (rel_err > max_err) max_err = rel_err;
        }
    }

    HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dB)); HIP_CHECK(hipFree(dC));

    if (!pass) {
        std::cout << "  [FAIL] " << name << " max_rel_err=" << max_err
                  << " tol=" << rel_tol << std::endl;
    }
    return {name, pass, max_err};
}

TestResult run_int_test(const char* name,
    void (*kernel)(const int8_t*, const int8_t*, int32_t*),
    const std::vector<int8_t>& A, const std::vector<int8_t>& B)
{
    constexpr int M = 16, N = 16, K = 32;

    int8_t *dA, *dB;
    int32_t *dC;
    HIP_CHECK(hipMalloc(&dA, M * K));
    HIP_CHECK(hipMalloc(&dB, K * N));
    HIP_CHECK(hipMalloc(&dC, M * N * sizeof(int32_t)));

    HIP_CHECK(hipMemcpy(dA, A.data(), M * K, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dB, B.data(), K * N, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(dC, 0, M * N * sizeof(int32_t)));

    kernel<<<1, 64>>>(dA, dB, dC);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<int32_t> gpu_result(M * N);
    HIP_CHECK(hipMemcpy(gpu_result.data(), dC, M * N * sizeof(int32_t), hipMemcpyDeviceToHost));

    std::vector<int32_t> cpu_result(M * N, 0);
    cpu_gemm(A.data(), B.data(), cpu_result.data(), M, N, K);

    bool pass = true;
    for (int i = 0; i < M * N; i++) {
        if (cpu_result[i] != gpu_result[i]) {
            pass = false;
            std::cout << "  [FAIL] " << name << " idx=" << i
                      << " ref=" << cpu_result[i] << " gpu=" << gpu_result[i] << std::endl;
            break;
        }
    }

    HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dB)); HIP_CHECK(hipFree(dC));
    return {name, pass, 0.0};
}

TestResult run_uint_test(const char* name,
    void (*kernel)(const uint8_t*, const uint8_t*, int32_t*),
    const std::vector<uint8_t>& A, const std::vector<uint8_t>& B)
{
    constexpr int M = 16, N = 16, K = 32;

    uint8_t *dA, *dB;
    int32_t *dC;
    HIP_CHECK(hipMalloc(&dA, M * K));
    HIP_CHECK(hipMalloc(&dB, K * N));
    HIP_CHECK(hipMalloc(&dC, M * N * sizeof(int32_t)));

    HIP_CHECK(hipMemcpy(dA, A.data(), M * K, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dB, B.data(), K * N, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(dC, 0, M * N * sizeof(int32_t)));

    kernel<<<1, 64>>>(dA, dB, dC);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<int32_t> gpu_result(M * N);
    HIP_CHECK(hipMemcpy(gpu_result.data(), dC, M * N * sizeof(int32_t), hipMemcpyDeviceToHost));

    std::vector<int32_t> cpu_result(M * N, 0);
    cpu_gemm(A.data(), B.data(), cpu_result.data(), M, N, K);

    bool pass = true;
    for (int i = 0; i < M * N; i++) {
        if (cpu_result[i] != gpu_result[i]) {
            pass = false;
            break;
        }
    }

    HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dB)); HIP_CHECK(hipFree(dC));
    return {name, pass, 0.0};
}

// ============================================================
int main() {
    std::cout << "============================================================" << std::endl;
    std::cout << " DCU MatrixCore MMAC Correctness Test (all 7 types)" << std::endl;
    std::cout << "============================================================" << std::endl;

    // Generate test data
    auto make_f32 = [](int K) {
        std::vector<float> A(16 * K), B(K * 16);
        for (int i = 0; i < 16 * K; i++) A[i] = (float)((i + 1) % 7 + 1);
        for (int i = 0; i < K * 16; i++) B[i] = (float)((i % 7) + 1);
        return std::make_pair(A, B);
    };
    auto make_f16 = [](int K) {
        std::vector<__half> A(16 * K), B(K * 16);
        for (int i = 0; i < 16 * K; i++) A[i] = __float2half((float)((i + 1) % 7 + 1));
        for (int i = 0; i < K * 16; i++) B[i] = __float2half((float)((i % 7) + 1));
        return std::make_pair(A, B);
    };
    auto make_bf16 = [](int K) {
        std::vector<__hip_bfloat16> A(16 * K), B(K * 16);
        for (int i = 0; i < 16 * K; i++) A[i] = __hip_bfloat16((float)((i + 1) % 7 + 1));
        for (int i = 0; i < K * 16; i++) B[i] = __hip_bfloat16((float)((i % 7) + 1));
        return std::make_pair(A, B);
    };
    auto make_i8 = []() {
        std::vector<int8_t> A(16 * 32), B(32 * 16);
        for (int i = 0; i < 16 * 32; i++) A[i] = (int8_t)((i + 1) % 5 + 1);
        for (int i = 0; i < 32 * 16; i++) B[i] = (int8_t)((i % 5) + 1);
        return std::make_pair(A, B);
    };
    auto make_u8 = []() {
        std::vector<uint8_t> A(16 * 32), B(32 * 16);
        for (int i = 0; i < 16 * 32; i++) A[i] = (uint8_t)((i + 1) % 5 + 1);
        for (int i = 0; i < 32 * 16; i++) B[i] = (uint8_t)((i % 5) + 1);
        return std::make_pair(A, B);
    };

    std::vector<TestResult> results;

    // Test 1: FP32 K=4
    {
        auto [A, B] = make_f32(4);
        results.push_back(run_float_test<float>("FP32 K=4", 4,
            (void(*)(const float*,const float*,float*))k_test_f32_k4, A, B, 1e-5));
    }

    // Test 2: FP32 K=8
    {
        auto [A, B] = make_f32(8);
        results.push_back(run_float_test<float>("FP32 K=8", 8,
            (void(*)(const float*,const float*,float*))k_test_f32_k8, A, B, 1e-5));
    }

    // Test 3: TF32 K=8
    {
        auto [A, B] = make_f32(8);
        results.push_back(run_float_test<float>("TF32 K=8", 8,
            (void(*)(const float*,const float*,float*))k_test_tf32, A, B, 0.005));
    }

    // Test 4: FP16 K=16
    {
        auto [A, B] = make_f16(16);
        results.push_back(run_float_test<__half>("FP16 K=16", 16,
            (void(*)(const __half*,const __half*,float*))k_test_f16, A, B, 1e-3));
    }

    // Test 5: BF16 K=16
    {
        auto [A, B] = make_bf16(16);
        results.push_back(run_float_test<__hip_bfloat16>("BF16 K=16", 16,
            (void(*)(const __hip_bfloat16*,const __hip_bfloat16*,float*))k_test_bf16,
            A, B, 0.02));
    }

    // Test 6: INT8 K=32
    {
        auto [A, B] = make_i8();
        results.push_back(run_int_test("INT8 K=32",
            (void(*)(const int8_t*,const int8_t*,int32_t*))k_test_i8, A, B));
    }

    // Test 7: UINT8 K=32
    {
        auto [A, B] = make_u8();
        results.push_back(run_uint_test("UINT8 K=32",
            (void(*)(const uint8_t*,const uint8_t*,int32_t*))k_test_u8, A, B));
    }

    // Summary
    std::cout << std::endl;
    int pass_count = 0;
    for (auto& r : results) {
        if (r.pass) {
            std::cout << "  [PASS] " << r.name << std::endl;
            pass_count++;
        }
    }
    std::cout << std::endl;
    std::cout << pass_count << "/" << results.size() << " tests passed" << std::endl;

    return (pass_count == (int)results.size()) ? 0 : 1;
}
