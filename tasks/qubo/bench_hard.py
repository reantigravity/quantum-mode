"""
bench_hard.py — задача 3 на ТРУДНЫХ весах: отжиг (CPU), честная метрика успеха.

Почему отдельный замер. С весами 1..100 задача лёгкая: почти всегда есть
идеальное разбиение, и отжиг находит его с первой попытки. Сравнивать с QAOA
там нечего. С весами до 2^n (bits = n) идеального разбиения обычно нет, и
найти лучшее из 2^n — по-настоящему трудно (фазовый переход задачи разбиения).

Что меряем:
  - точный оптимум каждого экземпляра — полным перебором (n <= 22);
  - p_success_per_run: доля запусков отжига, нашедших ТОЧНЫЙ оптимум
    (по RESTARTS запусков на каждом из нескольких экземпляров);
  - t_run_s: среднее время одного запуска (1 поток);
  - tts99_s: время до решения с вероятностью 99%:  t_run * ln(0.01) / ln(1 - p);
  - parallel_*: те же RESTARTS запусков на 16 потоках — ускорение OpenMP.

Сравнение с QAOA: p_success_per_run отжига и p_optimal (за один shot) из
results/qubo_qaoa_hard.csv — одна и та же величина "успех за одну попытку".
Но попытка разной цены: запуск отжига — доли миллисекунды на CPU, а QAOA до
этого ещё сотни итераций оптимизатора на QPU.

Запуск (из tasks/qubo; нужен numpy):
    gcc -O3 -march=native -fopenmp -o anneal anneal_cpu.c -lm
    python3 bench_hard.py           # ~1-3 минуты -> results/qubo_hard.csv
    python3 bench_hard.py --quick
"""
import csv
import math
import os
import statistics
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from qaoa_qiskit import make_weights  # noqa: E402  те же веса, что в C (проверено на равенство)

QUICK = "--quick" in sys.argv
OUT = os.path.join(HERE, "..", "..", "results", "qubo_hard_quick.csv" if QUICK else "qubo_hard.csv")
SIZES = [10, 14] if QUICK else [10, 12, 14, 16, 18, 20, 22]
SEEDS = list(range(1, 4) if QUICK else range(1, 11))   # разные экземпляры задачи
RESTARTS = 64
THREADS = 16


def exact_optimum(w):
    """Минимальный |sum w_i s_i| полным перебором: суммы строятся удвоением."""
    sums = np.zeros(1, dtype=np.int64)
    for wi in w:
        sums = np.concatenate([sums + wi, sums - wi])
    return int(np.abs(sums).min())


def anneal(n, restarts, threads, seed, bits, target):
    out = subprocess.run([os.path.join(HERE, "anneal"), str(n), str(restarts), str(threads),
                          str(seed), str(bits), str(target)],
                         capture_output=True, text=True, check=True).stdout.strip().split(",")
    return dict(time=float(out[3]), best=int(out[4]), hits=int(out[8]))


def main():
    if not os.path.exists(os.path.join(HERE, "anneal")):
        sys.exit("build first: gcc -O3 -march=native -fopenmp -o anneal anneal_cpu.c -lm")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["n", "bits", "instances", "restarts_per_instance", "p_success_per_run",
                     "t_run_s", "tts99_s", "parallel_threads", "parallel_time_s", "serial_time_s",
                     "parallel_speedup"])
        for n in SIZES:
            bits = n
            hits = runs = 0
            ser, par = [], []
            for seed in SEEDS:
                w = make_weights(n, seed, bits)
                opt = exact_optimum(w)
                s = anneal(n, RESTARTS, 1, seed, bits, opt)
                p = anneal(n, RESTARTS, THREADS, seed, bits, opt)
                if s["best"] < opt:
                    sys.exit("BUG: annealer beat the exact optimum (weights differ between C and Python?)")
                hits += s["hits"]
                runs += RESTARTS
                ser.append(s["time"])
                par.append(p["time"])
            p_one = hits / runs
            t_run = statistics.median(ser) / RESTARTS
            if p_one >= 1:
                tts = t_run
            elif p_one > 0:
                tts = t_run * math.log(0.01) / math.log(1 - p_one)
            else:
                tts = float("inf")
            st, pt = statistics.median(ser), statistics.median(par)
            row = [n, bits, len(SEEDS), RESTARTS, "%.4f" % p_one, "%.6f" % t_run, "%.6f" % tts,
                   THREADS, "%.6f" % pt, "%.6f" % st, "%.2f" % (st / pt)]
            wr.writerow(row)
            f.flush()
            print(",".join(map(str, row)), flush=True)
    print("saved to", os.path.normpath(OUT))
    print("p_success_per_run = chance that ONE annealing run finds the exact optimum.")
    print("Compare with p_optimal (per shot) in results/qubo_qaoa_hard.csv.")


if __name__ == "__main__":
    main()
