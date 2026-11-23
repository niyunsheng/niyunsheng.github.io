// nvcc -arch=sm_90 --ptxas-options=-v fp32_gemm_nk_test.cu -lcublas -o fp32_gemm_nk_test && ./fp32_gemm_nk_test
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(err__));                                \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t st__ = (call);                                          \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                   \
            fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__,   \
                    (int)st__);                                                \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)


#define TILE_SIZE 32
#define WARMUP_ITER 2
#define RUN_ITER 2

// ---------------------------------------------------------
// Kernel 1: Naive Implementation (Global Memory Only)
// Input: A (M, K), B (N, K) - Row-Major
// ---------------------------------------------------------
__global__ void kernel_naive_nk(float* A, float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float ans = 0.0f;
        for (int k = 0; k < K; ++k) {
            // A[row][k] * B[col][k]
            // Causes severe uncoalesced memory access for B
            ans += A[row * K + k] * B[col * K + k];
        }
        C[row * N + col] = ans;
    }
}

// ---------------------------------------------------------
// Kernel 2: Shared Memory
// ---------------------------------------------------------
__global__ void kernel_smem_read_conflict_nk(float* A, float* B, float* C, int M, int N, int K) {
    // gridDim (N/T, M/T)
    int tx = threadIdx.x; 
    int ty = threadIdx.y;
    int n_start = blockIdx.x * TILE_SIZE;
    int m_start = blockIdx.y * TILE_SIZE;

    __shared__ float Tile_A[TILE_SIZE][TILE_SIZE];
    __shared__ float Tile_B[TILE_SIZE][TILE_SIZE];

    float ans = 0.0f;
    for (int ph = 0; ph < (K + TILE_SIZE - 1) / TILE_SIZE; ph++) {
        // Load A into Shared Memory [m_start, k_start]
        int k_start = ph * TILE_SIZE;
        if (m_start+ty < M && k_start+tx < K)
            Tile_A[ty][tx] = A[(m_start+ty) * K + (k_start+tx)];
        else 
            Tile_A[ty][tx] = 0.0f;

        // Load B into Shared Memory [n_start, k_start]
        if (n_start+ty < N && k_start+tx < K)
            Tile_B[ty][tx] = B[(n_start+ty) * K + (k_start+tx)];
        else 
            Tile_B[ty][tx] = 0.0f;

        __syncthreads();

        // Compute Phase
        for (int k = 0; k < TILE_SIZE; k++) {
            // Reading Tile_B[tx][k] causes column-wise access.
            // In FP32 with TILE_SIZE=32, this results in a 32-way bank conflict.
            ans += Tile_A[ty][k] * Tile_B[tx][k];
        }
        __syncthreads();
    }
    if (m_start+ty < M && n_start+tx < N) 
        C[(m_start+ty) * N + (n_start+tx)] = ans;
}

// ---------------------------------------------------------
// Kernel 3: Shared Memory Optimized (Transposed Store, Write Bank Conflict)
// ---------------------------------------------------------
__global__ void kernel_smem_write_conflict_nk(float* A, float* B, float* C, int M, int N, int K) {
    // gridDim (N/T, M/T)
    int tx = threadIdx.x; 
    int ty = threadIdx.y;
    int n_start = blockIdx.x * TILE_SIZE;
    int m_start = blockIdx.y * TILE_SIZE;

    __shared__ float Tile_A[TILE_SIZE][TILE_SIZE];
    __shared__ float Tile_B[TILE_SIZE][TILE_SIZE];

    float ans = 0.0f;
    for (int ph = 0; ph < (K + TILE_SIZE - 1) / TILE_SIZE; ph++) {
        // Load A into Shared Memory [m_start, k_start]
        int k_start = ph * TILE_SIZE;
        if (m_start+ty < M && k_start+tx < K)
            Tile_A[ty][tx] = A[(m_start+ty) * K + (k_start+tx)];
        else 
            Tile_A[ty][tx] = 0.0f;

        // Load B into Shared Memory [n_start, k_start]
        if (n_start+ty < N && k_start+tx < K)
            Tile_B[tx][ty] = B[(n_start+ty) * K + (k_start+tx)];
        else 
            Tile_B[tx][ty] = 0.0f;

        __syncthreads();

        // Compute Phase
        for (int k = 0; k < TILE_SIZE; k++) {
            // Reading Tile_B[tx][k] causes column-wise access.
            // In FP32 with TILE_SIZE=32, this results in a 32-way bank conflict.
            ans += Tile_A[ty][k] * Tile_B[k][tx];
        }
        __syncthreads();
    }
    if (m_start+ty < M && n_start+tx < N) 
        C[(m_start+ty) * N + (n_start+tx)] = ans;
}


// ---------------------------------------------------------
// Kernel 4: Shared Memory Swizzled (Zero Conflict, Zero Waste)
// ---------------------------------------------------------

// Helper macro for Swizzle address calculation
#define SWIZZLE(row, col) (row * TILE_SIZE + (col ^ row))

__global__ void kernel_shared_swizzled_nk(float* A, float* B, float* C, int M, int N, int K) {
    int tx = threadIdx.x; 
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE_SIZE + ty;
    int col = blockIdx.x * TILE_SIZE + tx;

    __shared__ float Tile_A[TILE_SIZE][TILE_SIZE];
    __shared__ float Tile_B[TILE_SIZE * TILE_SIZE]; // 1D array for explicit address control

    float ans = 0.0f;
    for (int ph = 0; ph < (K + TILE_SIZE - 1) / TILE_SIZE; ph++) {
        // Load A (Coalesced)
        if (row < M && (ph * TILE_SIZE + tx) < K)
            Tile_A[ty][tx] = A[row * K + ph * TILE_SIZE + tx];
        else 
            Tile_A[ty][tx] = 0.0f;

        // Load B with Swizzled Write (Transposed logically)
        int b_row = blockIdx.x * TILE_SIZE + ty;
        int b_col = ph * TILE_SIZE + tx;
        if (b_row < N && b_col < K) {
            // Logical transpose: row=tx, col=ty. Apply XOR Swizzle.
            Tile_B[SWIZZLE(tx, ty)] = B[b_row * K + b_col]; 
        } else {
            Tile_B[SWIZZLE(tx, ty)] = 0.0f;
        }

        __syncthreads();

        // Compute Phase with Swizzled Read
        for (int k = 0; k < TILE_SIZE; k++) {
            // Read expects logical row=k, col=tx. Apply exact same XOR Swizzle.
            ans += Tile_A[ty][k] * Tile_B[SWIZZLE(k, tx)];
        }
        __syncthreads();
    }
    if (row < M && col < N) 
        C[row * N + col] = ans;
}

// ---------------------------------------------------------
// Benchmark Sub-function
// ---------------------------------------------------------
// Function pointer type for the kernels
typedef void (*GemmKernel)(float*, float*, float*, int, int, int);

float benchmark_kernel(GemmKernel kernel, float* d_A, float* d_B, float* d_C, 
                       int M, int N, int K, dim3 dimGrid, dim3 dimBlock, const char* kernel_name) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Warmup
    for (int i = 0; i < WARMUP_ITER; ++i) {
        kernel<<<dimGrid, dimBlock>>>(d_A, d_B, d_C, M, N, K);
        CUDA_CHECK(cudaGetLastError());
    }
    cudaDeviceSynchronize();

    // Measurement
    cudaEventRecord(start);
    for (int i = 0; i < RUN_ITER; ++i) {
        kernel<<<dimGrid, dimBlock>>>(d_A, d_B, d_C, M, N, K);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float total_ms = 0;
    cudaEventElapsedTime(&total_ms, start, stop);
    
    float avg_s = total_ms / RUN_ITER / 1e3;
    float tflops = 2.0f * M * N * K * 1e-12f / avg_s;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    printf("[Benchmark] %-30s : %8.3f TFLOPS\n", kernel_name, tflops);
    return tflops;
}


float benchmark_cublas(float* d_A, float* d_B, float* d_C, int M, int N, int K, dim3 dimGrid, dim3 dimBlock, const char* kernel_name) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));

    // Warmup
    float alpha = 1.f, beta = 0.f;
    for (int i = 0; i < WARMUP_ITER; ++i) {
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_T, N, M, K, &alpha, d_B, K, d_A, K, &beta, d_C, N));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Measurement
    cudaEventRecord(start);
    for (int i = 0; i < RUN_ITER; ++i) {
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_T, N, M, K, &alpha, d_B, K, d_A, K, &beta, d_C, N));
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float total_ms = 0;
    cudaEventElapsedTime(&total_ms, start, stop);
    float avg_s = total_ms / RUN_ITER / 1e3;
    float tflops = 2.0f * M * N * K * 1e-12f / avg_s;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    printf("[Benchmark] %-30s : %8.3f TFLOPS\n", kernel_name, tflops);
    return tflops;
    cublasDestroy(handle);
}

// ---------------------------------------------------------
// Main
// ---------------------------------------------------------
int main() {
    // Matrix dimensions
    int M = 4096, N = 4096, K = 4096; 
    
    size_t size_A = M * K * sizeof(float);
    size_t size_B = N * K * sizeof(float);
    size_t size_C = M * N * sizeof(float);

    float *h_A = (float*)malloc(size_A);
    float *h_B = (float*)malloc(size_B);
    float *h_C = (float*)malloc(size_C);
    
    // Host Initialization
    for (int i = 0; i < M * K; ++i) h_A[i] = 0.01f;
    for (int i = 0; i < N * K; ++i) h_B[i] = 0.01f;

    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, size_A);
    cudaMalloc(&d_B, size_B);
    cudaMalloc(&d_C, size_C);

    cudaMemcpy(d_A, h_A, size_A, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size_B, cudaMemcpyHostToDevice);

    // Grid and Block configuration
    dim3 dimBlock(TILE_SIZE, TILE_SIZE);
    // x dimension maps to N, y dimension maps to M
    dim3 dimGrid((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);

    printf("Matrix Size: M=%d, N=%d, K=%d\n", M, N, K);
    printf("Iterations: Warmup=%d, Run=%d\n\n", WARMUP_ITER, RUN_ITER);

    // cuBLAS reference
    benchmark_cublas(d_A, d_B, d_C, M, N, K, dimGrid, dimBlock, "cuBLAS");

    // Run Benchmarks
    benchmark_kernel(kernel_naive_nk, d_A, d_B, d_C, M, N, K, dimGrid, dimBlock, "Naive (Global Memory)");
    benchmark_kernel(kernel_smem_read_conflict_nk, d_A, d_B, d_C, M, N, K, dimGrid, dimBlock, "Shared Memory (Read Bank Conflict)");
    benchmark_kernel(kernel_smem_write_conflict_nk, d_A, d_B, d_C, M, N, K, dimGrid, dimBlock, "Shared Memory (Write Bank Conflict)");
    benchmark_kernel(kernel_shared_swizzled_nk, d_A, d_B, d_C, M, N, K, dimGrid, dimBlock, "Shared Memory (Swizzled)");

    // Cleanup
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C);

    return 0;
}