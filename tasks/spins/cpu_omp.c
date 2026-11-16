/*
 * cpu_omp.c — Задача 1, версия CPU (OpenMP).
 *
 * Что считаем:
 *   Цепочка из n спинов (кубитов) в модели Изинга с поперечным полем:
 *       H = -J * sum_i Z_i Z_{i+1}  -  h * sum_i X_i
 *   Начинаем с состояния |00...0> (все спины "вверх") и моделируем
 *   эволюцию во времени маленькими шагами dt (метод Троттера).
 *   В конце считаем среднюю намагниченность <Z> = (1/n) * sum_i <Z_i>.
 *
 * Почему это тяжело для классического компьютера:
 *   Состояние n кубитов = вектор из 2^n комплексных чисел.
 *   Каждый новый кубит удваивает память и время. Это и есть
 *   "классический baseline", с которым мы сравниваем QPU.
 *
 * Где тут параллельность (OpenMP):
 *   На каждом шаге мы обновляем все 2^n амплитуд. Обновления
 *   независимы друг от друга, поэтому цикл делится между потоками.
 *
 * Сборка:  gcc -O3 -march=native -fopenmp -o cpu_omp cpu_omp.c -lm
 * Запуск:  ./cpu_omp n steps threads [width]
 *          width — ширина решётки (необязательно): ./cpu_omp 20 10 8 4 = решётка 4x5
 *          пример: ./cpu_omp 20 50 8
 * Вывод:   одна строка CSV: n,threads,steps,time_s,mz
 */
#include <complex.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

typedef double complex amp_t;   /* одна амплитуда = комплексное число */

/* Параметры модели (одинаковые во всех версиях: CPU, GPU, Qiskit) */
static const double J  = 1.0;   /* сила взаимодействия соседних спинов */
static const double H  = 1.0;   /* поперечное поле */
static const double DT = 0.05;  /* шаг по времени */

/* Ширина решётки. W = n — цепочка (по умолчанию). W < n — решётка W x (n/W):
 * спин i стоит в столбце i % W, соседи — справа и снизу. Двумерная решётка —
 * трудный случай для классики: одномерную цепочку умеют считать и без 2^n
 * (тензорные сети), двумерную — гораздо хуже. */
static int W;

/*
 * Шаг 1 из Троттера: взаимодействие ZZ.
 * В базисе |0>,|1> оператор Z_i Z_{i+1} диагональный, поэтому каждая
 * амплитуда просто умножается на фазу. Все индексы независимы → parallel for.
 */
static void apply_zz(amp_t *psi, int n) {
    long dim = 1L << n;
    #pragma omp parallel for schedule(static)
    for (long idx = 0; idx < dim; idx++) {
        int e = 0;                              /* сумма s_i * s_{i+1}, s = ±1 */
        for (int i = 0; i < n; i++) {
            int si = ((idx >> i) & 1) ? -1 : 1;
            if (i % W != W - 1 && i + 1 < n)        /* сосед справа */
                e += si * (((idx >> (i + 1)) & 1) ? -1 : 1);
            if (i + W < n)                          /* сосед снизу (только решётка) */
                e += si * (((idx >> (i + W)) & 1) ? -1 : 1);
        }
        psi[idx] *= cexp(I * J * DT * e);      /* exp(-i * (-J e) * dt) */
    }
}

/*
 * Шаг 2 из Троттера: поле X на кубите q.
 * exp(i h dt X) смешивает пары амплитуд (i, i с перевёрнутым битом q).
 * Пары не пересекаются, поэтому их тоже можно обрабатывать параллельно.
 */
static void apply_x(amp_t *psi, int n, int q) {
    long half = 1L << (n - 1);
    long low  = (1L << q) - 1;                  /* маска младших битов */
    long bit  = 1L << q;
    double c = cos(H * DT), s = sin(H * DT);
    #pragma omp parallel for schedule(static)
    for (long k = 0; k < half; k++) {
        long i = ((k & ~low) << 1) | (k & low); /* индекс с битом q = 0 */
        long j = i | bit;                       /* тот же индекс с битом q = 1 */
        amp_t a = psi[i], b = psi[j];
        psi[i] = c * a + I * s * b;
        psi[j] = I * s * a + c * b;
    }
}

/* Средняя намагниченность <Z> = (1/n) * sum_i <Z_i> */
static double magnetization(const amp_t *psi, int n) {
    long dim = 1L << n;
    double total = 0.0;
    #pragma omp parallel for reduction(+ : total) schedule(static)
    for (long idx = 0; idx < dim; idx++) {
        double p = creal(psi[idx]) * creal(psi[idx]) + cimag(psi[idx]) * cimag(psi[idx]);
        int up = n - __builtin_popcountl(idx);  /* число спинов "вверх" */
        total += p * (2.0 * up - n);            /* sum_i s_i для этого состояния */
    }
    return total / n;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s n steps threads\n", argv[0]);
        return 1;
    }
    int n = atoi(argv[1]), steps = atoi(argv[2]), threads = atoi(argv[3]);
    omp_set_num_threads(threads);
    W = (argc > 4) ? atoi(argv[4]) : n;             /* необязательная ширина решётки */
    if (W < 1 || W > n) W = n;

    long dim = 1L << n;
    amp_t *psi = malloc(dim * sizeof(amp_t));
    if (!psi) { fprintf(stderr, "not enough memory for n=%d\n", n); return 1; }

    /* Начальное состояние |00...0> */
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < dim; i++) psi[i] = 0;
    psi[0] = 1;

    /* Замеряем только саму эволюцию (без выделения памяти) */
    double t0 = omp_get_wtime();
    for (int t = 0; t < steps; t++) {
        apply_zz(psi, n);
        for (int q = 0; q < n; q++) apply_x(psi, n, q);
    }
    double elapsed = omp_get_wtime() - t0;

    double mz = magnetization(psi, n);
    printf("%d,%d,%d,%.6f,%.6f\n", n, threads, steps, elapsed, mz);
    free(psi);
    return 0;
}
