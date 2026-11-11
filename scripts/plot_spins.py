"""
plot_spins.py — графики для задачи 1 (цепочка спинов) из results/*.csv.

Запуск (из корня репозитория):
    python3 scripts/plot_spins.py
Картинки сохраняются в figures/.
Нужен matplotlib:  pip install matplotlib
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")


def read_csv(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def main():
    os.makedirs(FIG, exist_ok=True)
    cpu = read_csv("spins_cpu.csv")
    gpu = read_csv("spins_gpu.csv")
    threads = sorted({int(r["threads"]) for r in cpu})
    ns = sorted({int(r["n"]) for r in cpu})
    t = {(int(r["n"]), int(r["threads"])): float(r["time_median_s"]) for r in cpu}

    # 1. Время от числа спинов (лог. шкала): экспоненциальный рост
    plt.figure(figsize=(6.4, 4.2))
    plt.plot(ns, [t[(n, 1)] for n in ns], "o-", label="CPU, 1 thread")
    plt.plot(ns, [min(t[(n, p)] for p in threads) for n in ns], "s-", label="CPU, best of 1-16 threads")
    if gpu:
        gn = [int(r["n"]) for r in gpu]
        plt.plot(gn, [float(r["kernel_median_s"]) for r in gpu], "^-", label="GPU, kernel only")
        plt.plot(gn, [float(r["total_median_s"]) for r in gpu], "v--", label="GPU, incl. CPU<->GPU copy")
    plt.yscale("log")
    plt.xlabel("number of spins (qubits) n")
    plt.ylabel("time for 10 Trotter steps, s (median)")
    plt.title("Task 1: spin-chain simulation time grows as 2^n")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "spins_time_vs_n.png"), dpi=150)
    plt.close()

    # 2. Ускорение от числа потоков: упираемся в память
    plt.figure(figsize=(6.4, 4.2))
    # n=18 не показываем: на этом ноутбуке 1 поток при n<=18 аномально медленный
    # (см. README, "Open issues"), из-за этого "ускорение" там завышено.
    for n in [14, 20, 22, 24, 26]:
        if (n, 1) in t:
            plt.plot(threads, [t[(n, 1)] / t[(n, p)] for p in threads], "o-",
                     label="n=%d (%s)" % (n, mem_label(n)))
    plt.plot(threads, threads, "k:", label="ideal")
    plt.xscale("log", base=2)
    plt.xticks(threads, [str(p) for p in threads])
    plt.xlabel("OpenMP threads")
    plt.ylabel("speedup vs 1 thread")
    plt.title("Task 1, CPU: speedup is limited by memory, not cores")
    plt.ylim(0, 17)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "spins_cpu_speedup.png"), dpi=150)
    plt.close()
    print("saved to", os.path.normpath(FIG))


def mem_label(n):
    b = (1 << n) * 16
    return "%d MB" % (b >> 20) if b >= 1 << 20 else "%d KB" % (b >> 10)


if __name__ == "__main__":
    main()
