/*
 * cpu_omp.c — Задача 2, версия CPU (OpenMP): умножение матриц C = A * B.
 *
 * Зачем эта задача в проекте:
 *   Это "контрольная" задача, НЕвыгодная для QPU: чтобы умножить матрицы
 *   на квантовом компьютере, все n*n чисел надо сначала загрузить в кубиты,
 *   и одна эта загрузка дольше, чем всё умножение на CPU/GPU.
 *   Здесь мы меряем, сколько это стоит на CPU и GPU.
 *
 * Работа: 2*n^3 операций (умножение + сложение), память: 3*n*n чисел.
 *
 * Параллельность (OpenMP):
 *   Каждая строка C считается независимо → строки делим между потоками.
 *   Порядок циклов i-k-j: внутренний цикл идёт по строке B и строке C подряд
 *   в памяти, поэтому кэш используется хорошо (тема W4: память).
 *
 * Сборка:  gcc -O3 -march=native -fopenmp -o mm_cpu cpu_omp.c
 * Запуск:  ./mm_cpu n threads
 * Вывод:   n,threads,time_s,gflops,checksum
 *          checksum (сумма всех C) должен совпадать с GPU-версией.
 */
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

/* Одинаковые входные данные во всех версиях (CPU и GPU) */
static void init(double *A, double *B, int n) {
    for (long i = 0; i < n; i++)
        for (long j = 0; j < n; j++) {
            A[i * n + j] = (double)((i * 7 + j * 3) % 10) / 10.0;
            B[i * n + j] = (double)((i * 3 + j * 5) % 10) / 10.0;
        }
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s n threads\n", argv[0]); return 1; }
    int n = atoi(argv[1]), threads = atoi(argv[2]);
    omp_set_num_threads(threads);

    double *A = malloc(sizeof(double) * n * n);
    double *B = malloc(sizeof(double) * n * n);
    double *C = calloc((size_t)n * n, sizeof(double));
    if (!A || !B || !C) { fprintf(stderr, "not enough memory\n"); return 1; }
    init(A, B, n);

    double t0 = omp_get_wtime();
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            double a = A[(long)i * n + k];
            for (int j = 0; j < n; j++)
                C[(long)i * n + j] += a * B[(long)k * n + j];
        }
    double elapsed = omp_get_wtime() - t0;

    double checksum = 0.0;
    for (long i = 0; i < (long)n * n; i++) checksum += C[i];
    printf("%d,%d,%.6f,%.3f,%.6e\n", n, threads, elapsed,
           2.0 * n * n * n / elapsed / 1e9, checksum);
    free(A); free(B); free(C);
    return 0;
}
