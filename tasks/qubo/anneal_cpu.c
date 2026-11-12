/*
 * anneal_cpu.c — Задача 3, версия CPU (OpenMP): распределение задач как QUBO,
 * решаем методом имитации отжига (simulated annealing).
 *
 * Задача (это P&D-задача сама по себе — балансировка нагрузки):
 *   Есть n задач с длительностями w_i. Разделить их между двумя машинами
 *   так, чтобы обе закончили как можно ближе по времени.
 *   s_i = +1 → задача на машину A,  s_i = -1 → на машину B.
 *   Дисбаланс = |sum_i w_i * s_i|.  Минимизируем E = (sum_i w_i s_i)^2.
 *   E — квадратичная функция от двоичных переменных = QUBO / модель Изинга.
 *   Ровно такую же E решает QAOA на QPU (qaoa_qiskit.py) — так сравниваем честно.
 *
 * Алгоритм (отжиг):
 *   Начинаем со случайного разбиения, по одной переставляем задачи.
 *   Улучшение принимаем всегда, ухудшение — с вероятностью exp(-dE/T).
 *   Температура T постепенно падает — в начале ищем широко, в конце "застываем".
 *
 * Параллельность (OpenMP):
 *   Отжиг случайный, поэтому его запускают много раз (restarts) и берут лучший.
 *   Запуски независимы → делим их между потоками ("embarrassingly parallel").
 *   У каждого запуска свой генератор случайных чисел, лучший результат
 *   собираем в критической секции.
 *
 * Сборка:  gcc -O2 -fopenmp -o anneal anneal_cpu.c -lm
 * Запуск:  ./anneal n restarts threads [seed]
 * Вывод:   n,restarts,threads,time_s,best_imbalance,lower_bound
 *          lower_bound = 0 или 1 (если сумма нечётная, идеально поровну нельзя).
 */
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

/* Простой быстрый генератор случайных чисел (xorshift64), свой у каждого запуска */
static inline unsigned long long next_rand(unsigned long long *s) {
    *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; return *s;
}
static inline double rand01(unsigned long long *s) { return (next_rand(s) >> 11) * (1.0 / 9007199254740992.0); }

/* Длительности задач: одинаковые во всех версиях (CPU и QAOA) при одном seed */
void make_weights(int n, unsigned long long seed, long *w) {
    unsigned long long s = seed * 2654435761ULL + 1;
    for (int i = 0; i < n; i++) w[i] = 1 + (long)(next_rand(&s) % 100);
}

/* Один запуск отжига; возвращает лучший найденный дисбаланс |S| */
static long anneal_once(int n, const long *w, unsigned long long seed, int sweeps) {
    int *s = malloc(n * sizeof(int));
    unsigned long long rng = seed;
    long S = 0, wmax = 0;
    for (int i = 0; i < n; i++) {
        s[i] = (next_rand(&rng) & 1) ? 1 : -1;
        S += w[i] * s[i];
        if (w[i] > wmax) wmax = w[i];
    }
    long best = labs(S);
    double T = (double)wmax * wmax * 4.0, T_end = 0.1;
    double cool = pow(T_end / T, 1.0 / sweeps);         /* T умножаем на cool каждый проход */
    for (int sw = 0; sw < sweeps && best > 0; sw++, T *= cool) {
        for (int k = 0; k < n; k++) {
            int i = (int)(next_rand(&rng) % n);
            long S_new = S - 2 * w[i] * s[i];           /* перенос задачи i на другую машину */
            double dE = (double)S_new * S_new - (double)S * S;
            if (dE <= 0 || rand01(&rng) < exp(-dE / T)) {
                s[i] = -s[i];
                S = S_new;
                if (labs(S) < best) best = labs(S);
            }
        }
    }
    free(s);
    return best;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s n restarts threads [seed]\n", argv[0]); return 1; }
    int n = atoi(argv[1]), restarts = atoi(argv[2]), threads = atoi(argv[3]);
    unsigned long long seed = argc > 4 ? strtoull(argv[4], NULL, 10) : 1;
    omp_set_num_threads(threads);

    long *w = malloc(n * sizeof(long)), total = 0;
    make_weights(n, seed, w);
    for (int i = 0; i < n; i++) total += w[i];
    int sweeps = 2000;

    long best = total;
    double t0 = omp_get_wtime();
    #pragma omp parallel for schedule(dynamic)
    for (int r = 0; r < restarts; r++) {
        long b = anneal_once(n, w, seed * 1000003ULL + r + 1, sweeps);
        #pragma omp critical
        if (b < best) best = b;
    }
    double elapsed = omp_get_wtime() - t0;

    printf("%d,%d,%d,%.6f,%ld,%ld\n", n, restarts, threads, elapsed, best, total % 2);
    free(w);
    return 0;
}
