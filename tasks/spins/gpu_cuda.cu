/*
 * gpu_cuda.cu — Задача 1, версия GPU (CUDA).
 *
 * Та же модель и те же шаги, что в cpu_omp.c:
 *     H = -J * sum_i Z_i Z_{i+1}  -  h * sum_i X_i,   старт |00...0>,
 *     шаги Троттера dt, в конце намагниченность <Z>.
 * Разница только в том, КТО обновляет амплитуды:
 *   в cpu_omp.c их делят ~16 потоков CPU,
 *   здесь каждой амплитуде (или паре амплитуд) — свой поток GPU.
 *
 * Что замеряем (две цифры — это важно для отчёта):
 *   kernel_s — только вычисления на GPU;
 *   total_s  — вычисления + копирование вектора CPU -> GPU и обратно.
 *   Разница = накладные расходы на передачу данных (overhead в законе Амдала).
 *
 * Сборка:  nvcc -O2 -ccbin g++-13 -o gpu_cuda gpu_cuda.cu
 * Запуск:  ./gpu_cuda n steps [width]     (width — ширина решётки, как в cpu_omp)
 *          пример: ./gpu_cuda 20 10   (ответ mz должен совпасть с cpu_omp)
 * Вывод:   одна строка CSV: n,steps,kernel_s,total_s,mz
 * Память:  2^n * 16 байт. RTX 3050 (4 ГБ) выдержит максимум n = 27.
 */
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* Комплексное число = double2: .x — действительная часть, .y — мнимая */
typedef double2 amp_t;

#define J  1.0
#define H  1.0
#define DT 0.05
#define BLOCK 256   /* потоков в одном блоке GPU */

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error: %s (line %d)\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

/* Шаг ZZ: один поток GPU = одна амплитуда, умножаем на фазу exp(i*J*dt*e) */
__global__ void apply_zz(amp_t *psi, int n, long dim, int W) {
    long idx = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (idx >= dim) return;
    int e = 0;
    for (int i = 0; i < n; i++) {               /* W = n: цепочка; W < n: решётка W x (n/W) */
        int si = ((idx >> i) & 1) ? -1 : 1;
        if (i % W != W - 1 && i + 1 < n) e += si * (((idx >> (i + 1)) & 1) ? -1 : 1);
        if (i + W < n)                   e += si * (((idx >> (i + W)) & 1) ? -1 : 1);
    }
    double th = J * DT * e, c = cos(th), s = sin(th);
    amp_t a = psi[idx];
    psi[idx] = make_double2(a.x * c - a.y * s, a.x * s + a.y * c);
}

/* Шаг X на кубите q: один поток GPU = одна пара амплитуд (бит q = 0 и 1) */
__global__ void apply_x(amp_t *psi, int q, long half, double c, double s) {
    long k = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (k >= half) return;
    long low = (1L << q) - 1;
    long i = ((k & ~low) << 1) | (k & low);
    long j = i | (1L << q);
    amp_t a = psi[i], b = psi[j];
    /* new_a = c*a + i*s*b,  new_b = i*s*a + c*b   (i*z = (-z.y, z.x)) */
    psi[i] = make_double2(c * a.x - s * b.y, c * a.y + s * b.x);
    psi[j] = make_double2(c * b.x - s * a.y, c * b.y + s * a.x);
}

/* Намагниченность считаем на CPU после копирования (в замер не входит) */
static double magnetization(const amp_t *psi, int n, long dim) {
    double total = 0.0;
    for (long idx = 0; idx < dim; idx++) {
        double p = psi[idx].x * psi[idx].x + psi[idx].y * psi[idx].y;
        int up = n - __builtin_popcountl(idx);
        total += p * (2.0 * up - n);
    }
    return total / n;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s n steps\n", argv[0]); return 1; }
    int n = atoi(argv[1]), steps = atoi(argv[2]);
    int W = (argc > 3) ? atoi(argv[3]) : n;         /* необязательная ширина решётки */
    if (W < 1 || W > n) W = n;
    long dim = 1L << n, half = dim / 2;
    size_t bytes = dim * sizeof(amp_t);

    amp_t *h_psi = (amp_t *)calloc(dim, sizeof(amp_t));
    if (!h_psi) { fprintf(stderr, "not enough host memory for n=%d\n", n); return 1; }
    h_psi[0] = make_double2(1.0, 0.0);
    amp_t *d_psi;
    CHECK(cudaMalloc(&d_psi, bytes));

    int grid_zz = (int)((dim + BLOCK - 1) / BLOCK);
    int grid_x  = (int)((half + BLOCK - 1) / BLOCK);
    double c = cos(H * DT), s = sin(H * DT);

    /* "Прогрев": первый вызов CUDA и ПЕРВЫЙ запуск каждого ядра медленные
       (CUDA 12 загружает код ядра на GPU только при первом запуске).
       Запускаем каждое ядро один раз до замера. Результат прогрева не важен:
       перед замером вектор заново копируется с CPU. */
    CHECK(cudaMemcpy(d_psi, h_psi, bytes, cudaMemcpyHostToDevice));
    apply_zz<<<grid_zz, BLOCK>>>(d_psi, n, dim, W);
    apply_x<<<grid_x, BLOCK>>>(d_psi, 0, half, c, s);
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t t_start, k_start, k_end, t_end;
    cudaEventCreate(&t_start); cudaEventCreate(&k_start);
    cudaEventCreate(&k_end);   cudaEventCreate(&t_end);

    cudaEventRecord(t_start);
    CHECK(cudaMemcpy(d_psi, h_psi, bytes, cudaMemcpyHostToDevice));   /* CPU -> GPU */
    cudaEventRecord(k_start);
    for (int t = 0; t < steps; t++) {
        apply_zz<<<grid_zz, BLOCK>>>(d_psi, n, dim, W);
        for (int q = 0; q < n; q++) apply_x<<<grid_x, BLOCK>>>(d_psi, q, half, c, s);
    }
    cudaEventRecord(k_end);
    CHECK(cudaMemcpy(h_psi, d_psi, bytes, cudaMemcpyDeviceToHost));   /* GPU -> CPU */
    cudaEventRecord(t_end);
    CHECK(cudaEventSynchronize(t_end));
    CHECK(cudaGetLastError());

    float k_ms, t_ms;
    cudaEventElapsedTime(&k_ms, k_start, k_end);
    cudaEventElapsedTime(&t_ms, t_start, t_end);

    double mz = magnetization(h_psi, n, dim);
    printf("%d,%d,%.6f,%.6f,%.6f\n", n, steps, k_ms / 1000.0, t_ms / 1000.0, mz);

    cudaFree(d_psi);
    free(h_psi);
    return 0;
}
