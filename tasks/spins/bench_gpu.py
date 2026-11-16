"""
bench_gpu.py — серия замеров для задачи 1 (GPU, CUDA).

Для каждого n запускает ./gpu_cuda несколько раз и записывает медианы
в results/spins_gpu.csv. Две колонки времени:
    kernel — только вычисления на GPU,
    total  — вычисления + копирование CPU <-> GPU (с накладными расходами).

Запуск (из папки tasks/spins):
    nvcc -O2 -ccbin g++-13 -o gpu_cuda gpu_cuda.cu
    python3 bench_gpu.py            # полный замер (~2-3 минуты)
    python3 bench_gpu.py --quick    # быстрая проверка (пишет в *_quick.csv, полные результаты не трогает)

Перед замером: nvidia-smi должен показывать ~0% загрузки GPU.
"""
import os
import statistics
import subprocess
import sys

QUICK = "--quick" in sys.argv
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "results", "spins_gpu_quick.csv" if QUICK else "spins_gpu.csv")

# n = 27 — предел для 4 ГБ видеопамяти (2^27 * 16 байт = 2 ГБ)
N_VALUES = [10, 14, 18] if QUICK else [10, 12, 14, 16, 18, 20, 22, 24, 26, 27]
STEPS = 10          # столько же, сколько в bench_cpu.py, чтобы сравнивать
REPEATS = 3 if QUICK else 5


def gpu_name():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
    except OSError:
        return "unknown"


def run_once(n):
    out = subprocess.run([os.path.join(HERE, "gpu_cuda"), str(n), str(STEPS)],
                         capture_output=True, text=True, check=True).stdout.strip()
    _, _, kernel_s, total_s, mz = out.split(",")
    return float(kernel_s), float(total_s), float(mz)


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write("# gpu=%s\n" % gpu_name())
        f.write("n,steps,repeats,kernel_median_s,total_median_s,overhead_s,mz\n")
        for n in N_VALUES:
            kernels, totals, mz = [], [], None
            for _ in range(REPEATS):
                k, t, mz = run_once(n)
                kernels.append(k)
                totals.append(t)
            km, tm = statistics.median(kernels), statistics.median(totals)
            row = "%d,%d,%d,%.6f,%.6f,%.6f,%.6f" % (n, STEPS, REPEATS, km, tm, tm - km, mz)
            f.write(row + "\n")
            f.flush()
            print(row, flush=True)
    print("saved to", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
