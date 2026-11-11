/*
 * gpu_cuda.cu — Задача 2, версия GPU (CUDA): умножение матриц C = A * B.
 *
 * Те же входные данные, что в cpu_omp.c (checksum должен совпасть).
 *
 * Как устроено (тема W6: CUDA):
 *   Каждый поток GPU считает ОДИН элемент C[i][j].
 *   Потоки собраны в блоки 16x16. Блок по кусочкам ("тайлам") загружает
 *   части A и B в быструю общую память (shared memory) и переиспользует их
 *   16 раз — так меньше обращений к медленной глобальной памяти GPU.
 *
 * Что замеряем:
 *   kernel_s — только вычисление;
 *   total_s  — вычисление + копирование A, B на GPU и C обратно.
 *   Для умножения матриц копирование заметно — это тот же overhead,
 *   который у QPU огромный (загрузка данных в кубиты).
 *
 * Сборка:  nvcc -O2 -ccbin g++-13 -o mm_gpu gpu_cuda.cu
 * Запуск:  ./mm_gpu n
 * Вывод:   n,kernel_s,total_s,gflops_kernel,checksum
 */
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define TILE 16
#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error: %s (line %d)\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

__global__ void matmul_tiled(const double *A, const double *B, double *C, int n) {
    __shared__ double As[TILE][TILE];
    __shared__ double Bs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    double sum = 0.0;
    for (int t = 0; t < (n + TILE - 1) / TILE; t++) {
        int ak = t * TILE + threadIdx.x;      /* столбец A для этого потока */
        int bk = t * TILE + threadIdx.y;      /* строка B для этого потока  */
        As[threadIdx.y][threadIdx.x] = (row < n && ak < n) ? A[(long)row * n + ak] : 0.0;
        Bs[threadIdx.y][threadIdx.x] = (bk < n && col < n) ? B[(long)bk * n + col] : 0.0;
        __syncthreads();                      /* ждём, пока весь тайл загружен */
        for (int k = 0; k < TILE; k++) sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();                      /* ждём, пока все дочитали тайл */
    }
    if (row < n && col < n) C[(long)row * n + col] = sum;
}

static void init(double *A, double *B, int n) {
    for (long i = 0; i < n; i++)
        for (long j = 0; j < n; j++) {
            A[i * n + j] = (double)((i * 7 + j * 3) % 10) / 10.0;
            B[i * n + j] = (double)((i * 3 + j * 5) % 10) / 10.0;
        }
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s n\n", argv[0]); return 1; }
    int n = atoi(argv[1]);
    size_t bytes = sizeof(double) * n * n;
    double *A = (double *)malloc(bytes), *B = (double *)malloc(bytes), *C = (double *)malloc(bytes);
    if (!A || !B || !C) { fprintf(stderr, "not enough memory\n"); return 1; }
    init(A, B, n);

    double *dA, *dB, *dC;
    CHECK(cudaMalloc(&dA, bytes)); CHECK(cudaMalloc(&dB, bytes)); CHECK(cudaMalloc(&dC, bytes));
    dim3 block(TILE, TILE), grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);

    /* Прогрев: первый запуск ядра медленный (загрузка кода на GPU) */
    CHECK(cudaMemcpy(dA, A, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dB, B, bytes, cudaMemcpyHostToDevice));
    matmul_tiled<<<grid, block>>>(dA, dB, dC, n);
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t t0, k0, k1, t1;
    cudaEventCreate(&t0); cudaEventCreate(&k0); cudaEventCreate(&k1); cudaEventCreate(&t1);
    cudaEventRecord(t0);
    CHECK(cudaMemcpy(dA, A, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dB, B, bytes, cudaMemcpyHostToDevice));
    cudaEventRecord(k0);
    matmul_tiled<<<grid, block>>>(dA, dB, dC, n);
    cudaEventRecord(k1);
    CHECK(cudaMemcpy(C, dC, bytes, cudaMemcpyDeviceToHost));
    cudaEventRecord(t1);
    CHECK(cudaEventSynchronize(t1));
    CHECK(cudaGetLastError());

    float k_ms, t_ms;
    cudaEventElapsedTime(&k_ms, k0, k1);
    cudaEventElapsedTime(&t_ms, t0, t1);
    double checksum = 0.0;
    for (long i = 0; i < (long)n * n; i++) checksum += C[i];
    printf("%d,%.6f,%.6f,%.3f,%.6e\n", n, k_ms / 1e3, t_ms / 1e3,
           2.0 * n * n * n / (k_ms / 1e3) / 1e9, checksum);

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    free(A); free(B); free(C);
    return 0;
}
