"""
bench.py — замеры для задачи 2 (умножение матриц), CPU и GPU.

Запуск (из tasks/matmul):
    gcc -O3 -march=native -fopenmp -o mm_cpu cpu_omp.c
    nvcc -O2 -ccbin g++-13 -o mm_gpu gpu_cuda.cu
    python3 bench.py            # ~5-8 минут
    python3 bench.py --quick    # ~1 минута
Результат: results/matmul_cpu.csv и results/matmul_gpu.csv
Если mm_gpu не собран, GPU-часть пропускается.
"""
import os
import statistics
import subprocess
import sys

QUICK = "--quick" in sys.argv
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results")
SIZES = [256, 512, 1024] if QUICK else [256, 512, 1024, 2048]
THREADS = [1, 4, 8, 16]
REPEATS = 3 if QUICK else 5


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip().split(",")


def bench_cpu():
    path = os.path.join(RES, ("matmul_cpu_quick.csv" if QUICK else "matmul_cpu.csv"))
    with open(path, "w") as f:
        f.write("n,threads,repeats,time_median_s,gflops,checksum\n")
        for n in SIZES:
            for p in THREADS:
                if n == 2048 and p == 1:
                    reps = 1            # самый долгий случай (~10 с), одного раза хватит
                else:
                    reps = REPEATS
                times, chk = [], None
                for _ in range(reps):
                    out = run([os.path.join(HERE, "mm_cpu"), str(n), str(p)])
                    times.append(float(out[2]))
                    chk = out[4]
                tm = statistics.median(times)
                row = "%d,%d,%d,%.6f,%.3f,%s" % (n, p, reps, tm, 2.0 * n ** 3 / tm / 1e9, chk)
                f.write(row + "\n")
                f.flush()
                print("cpu", row, flush=True)
    print("saved to", os.path.normpath(path))


def bench_gpu():
    exe = os.path.join(HERE, "mm_gpu")
    if not os.path.exists(exe):
        print("mm_gpu not built, skipping GPU")
        return
    path = os.path.join(RES, ("matmul_gpu_quick.csv" if QUICK else "matmul_gpu.csv"))
    with open(path, "w") as f:
        f.write("n,repeats,kernel_median_s,total_median_s,overhead_s,gflops_kernel,checksum\n")
        for n in SIZES:
            ks, ts, chk = [], [], None
            for _ in range(REPEATS):
                out = run([exe, str(n)])
                ks.append(float(out[1]))
                ts.append(float(out[2]))
                chk = out[4]
            km, tm = statistics.median(ks), statistics.median(ts)
            row = "%d,%d,%.6f,%.6f,%.6f,%.3f,%s" % (n, REPEATS, km, tm, tm - km, 2.0 * n ** 3 / km / 1e9, chk)
            f.write(row + "\n")
            f.flush()
            print("gpu", row, flush=True)
    print("saved to", os.path.normpath(path))


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    bench_cpu()
    bench_gpu()
