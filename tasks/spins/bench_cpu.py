"""
bench_cpu.py — серия замеров для задачи 1 (CPU, OpenMP).

Для каждого числа спинов n и числа потоков запускает ./cpu_omp
несколько раз и записывает медиану времени в results/spins_cpu.csv.

Запуск (из папки tasks/spins):
    gcc -O3 -march=native -fopenmp -o cpu_omp cpu_omp.c -lm
    python3 bench_cpu.py            # полный замер (~10-15 минут)
    python3 bench_cpu.py --quick    # быстрая проверка (пишет в *_quick.csv, полные результаты не трогает) (~1 минута)

Перед замером закройте тяжёлые программы, и пусть ноутбук будет на зарядке.
"""
import os
import platform
import statistics
import subprocess
import sys

QUICK = "--quick" in sys.argv
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "results", "spins_cpu_quick.csv" if QUICK else "spins_cpu.csv")

N_VALUES = [10, 14, 18] if QUICK else [10, 12, 14, 16, 18, 20, 22, 24, 26]
THREADS = [1, 2, 4, 8, 16]
STEPS = 10


def repeats_for(n):
    """Меньше повторов для больших n, иначе замер займёт часы."""
    if QUICK:
        return 3
    return 5 if n <= 22 else 3


def run_once(n, threads):
    out = subprocess.run([os.path.join(HERE, "cpu_omp"), str(n), str(STEPS), str(threads)],
                         capture_output=True, text=True, check=True).stdout.strip()
    _, _, _, time_s, mz = out.split(",")
    return float(time_s), float(mz)


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write("# cpu=%s machine=%s\n" % (platform.processor() or platform.machine(), platform.node()))
        f.write("n,threads,steps,repeats,time_median_s,time_min_s,time_max_s,mz\n")
        for n in N_VALUES:
            for p in THREADS:
                times, mz = [], None
                for _ in range(repeats_for(n)):
                    t, mz = run_once(n, p)
                    times.append(t)
                row = "%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f" % (
                    n, p, STEPS, len(times), statistics.median(times), min(times), max(times), mz)
                f.write(row + "\n")
                f.flush()
                print(row, flush=True)
    print("saved to", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
