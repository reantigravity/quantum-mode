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
 * Сборка:  gcc -O3 -march=native -fopenmp -o anneal anneal_cpu.c -lm
 * Запуск:  ./anneal n restarts threads [seed] [bits] [target]
 *          bits = 0 (по умолчанию): длительности 1..100, лёгкий случай;
 *          bits = n: длительности до 2^n, трудный случай (см. make_weights).
 *          target — известный оптимум: программа посчитает, сколько запусков его нашли.
 * Вывод:   n,restarts,threads,time_s,best_imbalance,lower_bound,restarts_used,bits,hits
 *          time_s — время ДО НАХОЖДЕНИЯ оптимума (или до конца бюджета restarts).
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

/* Перемешивание seed (splitmix64): без него генераторы с соседними seed похожи */
static inline unsigned long long splitmix(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x ? x : 1;
}

/* Длительности задач: одинаковые во всех версиях (CPU и QAOA) при одном seed */
/* bits = 0: длительности 1..100 (лёгкий случай: почти всегда есть идеальное разбиение).
   bits > 0: длительности 1..2^bits. При bits примерно равном n задача становится
   ТРУДНОЙ (фазовый переход в задаче разбиения): идеального разбиения обычно нет,
   а найти лучшее среди 2^n вариантов тяжело. Именно этот случай сравниваем с QAOA. */
void make_weights(int n, unsigned long long seed, int bits, long *w) {
    unsigned long long s = seed * 2654435761ULL + 1;
    unsigned long long range = bits > 0 ? (1ULL << bits) : 100ULL;
    for (int i = 0; i < n; i++) w[i] = 1 + (long)(next_rand(&s) % range);
}

/* Один запуск отжига; возвращает лучший найденный дисбаланс |S| */
static long anneal_once(int n, const long *w, unsigned long long seed, int sweeps, long lb) {
    /* lb: остановиться, как только найден дисбаланс <= lb (оптимум известен) */
    int *s = malloc(n * sizeof(int));
    unsigned long long rng = splitmix(seed);            /* соседние seed → независимые потоки */
    long S = 0, wmax = 0;
    for (int i = 0; i < n; i++) {
        s[i] = (next_rand(&rng) & 1) ? 1 : -1;
        S += w[i] * s[i];
        if (w[i] > wmax) wmax = w[i];
    }
    long best = labs(S);
    double T = (double)wmax * wmax * 4.0, T_end = 0.1;
    double cool = pow(T_end / T, 1.0 / sweeps);         /* T умножаем на cool каждый проход */
    for (int sw = 0; sw < sweeps && best > lb; sw++, T *= cool) {   /* lb = лучший возможный ответ */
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
    if (argc < 4) { fprintf(stderr, "usage: %s n restarts threads [seed] [bits]\n", argv[0]); return 1; }
    int n = atoi(argv[1]), restarts = atoi(argv[2]), threads = atoi(argv[3]);
    unsigned long long seed = argc > 4 ? strtoull(argv[4], NULL, 10) : 1;
    int bits = argc > 5 ? atoi(argv[5]) : 0;
    /* target (необязательно): известный оптимум. Тогда каждый запуск останавливается,
       как только его достиг, а программа считает, сколько запусков из restarts его
       нашли (hits) — это вероятность успеха одного запуска. Без target: hits = -1. */
    long target = argc > 6 ? atol(argv[6]) : -1;
    if (bits < 0 || bits > 40) { fprintf(stderr, "bits must be 0..40\n"); return 1; }
    omp_set_num_threads(threads);

    long *w = malloc(n * sizeof(long)), total = 0;
    make_weights(n, seed, bits, w);
    for (int i = 0; i < n; i++) total += w[i];
    int sweeps = 2000;

    long best = total, lb = total % 2;      /* сумма нечётная → лучше 1 не бывает */
    long stop_at = target >= 0 ? target : lb;
    int done = 0, used = 0, hits = 0;       /* done: оптимум найден, остальные запуски не нужны */
    double t0 = omp_get_wtime();
    #pragma omp parallel for schedule(dynamic)
    for (int r = 0; r < restarts; r++) {
        int stop;
        #pragma omp atomic read
        stop = done;
        if (stop) continue;                 /* время до решения, а не время на весь бюджет */
        long b = anneal_once(n, w, seed * 1000003ULL + r + 1, sweeps, stop_at);
        #pragma omp critical
        {
            used++;
            if (b < best) best = b;
            if (target >= 0) hits += (b <= target);   /* считаем все запуски, не останавливаемся */
            else if (best <= lb) done = 1;
        }
    }
    double elapsed = omp_get_wtime() - t0;

    printf("%d,%d,%d,%.6f,%ld,%ld,%d,%d,%d\n", n, restarts, threads, elapsed, best, lb, used, bits,
           target >= 0 ? hits : -1);
    free(w);
    return 0;
}
