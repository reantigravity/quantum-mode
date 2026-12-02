"""
requirements_map.py — главный график проекта: КАРТА ТРЕБОВАНИЙ К QPU.

Вопрос не "окупается ли QPU при n > N" (ответ зависел бы от параметров QPU,
которые мы не измеряли), а наоборот:
    каким должен быть QPU, чтобы окупиться на задаче 1 размера n?

Оси: ошибка двухкубитного гейта e2 (по горизонтали) и накладные расходы на
одно задание — задержка + очередь (по вертикали). Для каждого n рисуем линию:
ниже и левее неё QPU быстрее лучшего из CPU/GPU, выше и правее — медленнее.
Точками отмечены наши сценарии (cloud / local / future) — это ПРЕДПОЛОЖЕНИЯ;
когда появятся запуски на Quantum Inspire, туда встанет измеренная точка.

Если классический компьютер задачу не может решить вообще (не хватает памяти),
QPU считается полезным, пока укладывается в лимит времени T_MAX.

Классическое время — из наших замеров (results/spins_cpu.csv, spins_gpu.csv).
ВАЖНО: классика здесь — перебор 2^n (вектор состояния). Для одномерной цепочки
на коротком времени метод MPS (tasks/spins/mps_tebd.py) решает задачу за доли
секунды при любом n, и там QPU не выигрывает вообще. Карта осмысленна для
случаев, где MPS не работает: длинная эволюция и двумерная решётка.
Остальные параметры QPU (время гейта, измерения) — как в сценарии "local".

Запуск (из корня):  python3 scripts/requirements_map.py
Результат: figures/requirements_map.png и таблица в терминале.
"""
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "qpu_model"))
import model as M  # noqa: E402

T_MAX = 24 * 3600.0          # если классика не может вообще: QPU полезен до суток
EPS = M.DEFAULT_EPS
STEPS = 10
SIZES = [20, 24, 28, 32, 40]
# Опубликованные ошибки двухкубитного гейта лучших машин (не наши замеры):
PUBLISHED = [
    ("Quantinuum Helios", 1 - 0.99921),       # 99.921% 2Q fidelity, 98 qubits
    ("IBM Heron r3", 2.15e-3),            # error per layered gate, 100 qubits
    ("IQM Garnet", 1 - 0.994),                 # 99.4% 2Q fidelity, 20 qubits
    ("IQM Emerald", 1 - 0.9886),               # 98.86% 2Q fidelity, 54 qubits
]


def classical_best(n, fits):
    t = min(M.classical_spins_time("cpu", n, fits, STEPS), M.classical_spins_time("gpu", n, fits, STEPS))
    return t if t < M.INF else T_MAX


def max_overhead(n, e2, fits):
    """Наибольшие накладные расходы (с), при которых QPU ещё не медленнее классики."""
    sc = dict(M.SCENARIOS["local"], e2=e2, latency_s=0.0, queue_s=0.0)
    wait, busy, _ = M.qpu_time(M.spins_circuit(n, STEPS), sc, EPS)
    return classical_best(n, fits) - busy          # <= 0: QPU проигрывает даже без накладных


def main():
    fits = M.spins_fits()
    if "cpu" not in fits:
        print("need results/spins_cpu.csv")
        return
    e2s = np.logspace(-4, -1.3, 120)
    plt.figure(figsize=(7.2, 4.8))
    print("Max overhead (latency + queue, s) at which the QPU still wins, eps = %g" % EPS)
    print("%4s %12s " % ("n", "classical,s") + " ".join("e2=%-7g" % e for e in (1e-4, 1e-3, 3e-3, 1e-2)))
    for n in SIZES:
        ys = np.array([max_overhead(n, e, fits) for e in e2s])
        ok = ys > 0
        if ok.any():
            plt.plot(e2s[ok], ys[ok], label="n = %d%s" % (n, "" if n <= M.MEM_LIMIT_N["cpu"] else " (classical: out of memory)"))
        row = [max_overhead(n, e, fits) for e in (1e-4, 1e-3, 3e-3, 1e-2)]
        print("%4d %12.3g " % (n, classical_best(n, fits)) +
              " ".join("%-10s" % ("%.3g" % v if v > 0 else "never") for v in row))
    # ОПУБЛИКОВАННЫЕ машины: только ошибка гейта известна (задержка очереди — нет),
    # поэтому рисуем вертикальной линией. Источники — в README, раздел "Best published QPUs".
    for i, (label, e) in enumerate(PUBLISHED):
        plt.axvline(e, color="seagreen", ls="--", lw=1, alpha=0.8)
        last = i == len(PUBLISHED) - 1                # подпись последней — слева от линии
        plt.text(e / 1.05 if last else e * 1.05, 3e2, label, rotation=90, fontsize=7, color="seagreen",
                 va="bottom", ha="right" if last else "left")

    # измеренные точки: настоящий QPU (scripts/analyze_qi.py -> results/qi_fit.json)
    fit_path = os.path.join(ROOT, "results", "qi_fit.json")
    if os.path.exists(fit_path):
        import json
        with open(fit_path) as f:
            qi = json.load(f)
        over = qi["overhead"]["median_s"]
        measured = [f for f in qi["fits"] if not f["layout"].startswith("auto")]   # смешанные кубиты не годятся
        for i, fit in enumerate(measured):
            e = fit["loss_per_cz"]
            err = fit["loss_per_cz_stderr"]
            plt.errorbar([e], [over], xerr=[[min(err, e * 0.9)], [err]],
                         yerr=[[over - qi["overhead"]["min_s"]], [qi["overhead"]["max_s"] - over]],
                         fmt="o", color="crimson", capsize=3, zorder=6)
            plt.annotate("%s qubits %s\n(MEASURED)" % (fit["backend"], fit["layout"]), (e, over),
                         textcoords="offset points", xytext=(-8, -30) if i % 2 else (8, -28), fontsize=7,
                         color="crimson", ha="right" if i % 2 else "left")
            print("measured: %s qubits %s  e = %.2f%%  overhead median %.0f s" % (
                fit["backend"], fit["layout"], 100 * e, over))
    for name, sc in M.SCENARIOS.items():
        if name == "cloud":
            continue                                  # облако теперь измерено (красные точки)
        plt.scatter([sc["e2"]], [max(sc["latency_s"] + sc["queue_s"], 1e-3)], marker="x", color="k", zorder=5)
        plt.annotate(name + " (assumed)", (sc["e2"], max(sc["latency_s"] + sc["queue_s"], 1e-3)),
                     textcoords="offset points", xytext=(6, 4), fontsize=8)
    plt.xscale("log")
    plt.yscale("log")
    plt.ylim(1e-3, 2e5)
    plt.xlabel("two-qubit gate error e2")
    plt.ylabel("overhead per job: latency + queue, s")
    plt.title("QPU requirements map, task 1 vs our measured CPU/GPU (state vector):\nbelow a solid line the QPU wins; red = measured by us, green = published", fontsize=10)
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(fontsize=8, loc="lower left")
    plt.tight_layout()
    out = os.path.join(ROOT, "figures", "requirements_map.png")
    plt.savefig(out, dpi=150)
    print("\nsaved to", os.path.normpath(out))
    if "gpu" not in fits:
        print("note: no GPU data yet — classical time is CPU only")


if __name__ == "__main__":
    main()
