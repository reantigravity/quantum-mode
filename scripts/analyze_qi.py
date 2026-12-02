"""
analyze_qi.py — разбор запусков на настоящем QPU (results/spins_qi.csv).

Что считаем:
  Доля сигнала  r = <Z>_измеренный / <Z>_точный  для каждого запуска.
  Шум уменьшает r. Модель:  r = R * (1 - e)^N
     N — число двухкубитных гейтов CZ после transpile,
     R — потеря на считывании (при N = 0),
     e — эффективная потеря сигнала на один гейт CZ.
  Подгоняем прямую  ln r = ln R + N ln(1 - e)  отдельно для каждой раскладки
  (набора физических кубитов), потому что у разных кубитов разная ошибка.

Почему это и есть параметр e2 нашей модели (qpu_model/model.py):
  чтобы восстановить <Z> с точностью eps из сигнала, сжатого в F раз, нужно
  примерно 1/(eps*F)^2 измерений — ровно формула shots в модели. Значит,
  измеренное F = (1 - e)^N можно прямо подставить в карту требований.

Накладные расходы на задание: медиана wall_s (отправка -> ответ) по запускам
на QPU. Сам расчёт на чипе занимает доли секунды, остальное — очередь и сеть.

Запуск (из корня):  python3 scripts/analyze_qi.py
Результат: figures/qi_decay.png, results/qi_fit.json и таблица в терминале.
"""
import csv
import json
import math
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SRC = os.path.join(ROOT, "results", "spins_qi.csv")
OUT_JSON = os.path.join(ROOT, "results", "qi_fit.json")
OUT_FIG = os.path.join(ROOT, "figures", "qi_decay.png")


def fit_line(xs, ys):
    """Наименьшие квадраты y = a + b x. Возвращает a, b и стандартную ошибку b."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    if n > 2:
        resid = sum((y - a - b * x) ** 2 for x, y in zip(xs, ys))
        se_b = math.sqrt(resid / (n - 2) / sxx)
    else:
        se_b = float("nan")
    return a, b, se_b


def main():
    with open(SRC) as f:
        rows = [r for r in csv.DictReader(f) if r["backend"].startswith("Tuna")]
    if not rows:
        print("no QPU runs in", SRC)
        return

    groups = {}
    for r in rows:
        key = (r["backend"], r["n"], r.get("layout") or "auto (not fixed)")
        groups.setdefault(key, []).append(r)

    fits = []
    plt.figure(figsize=(7, 4.5))
    print("%-8s %-20s %6s %9s %15s %8s" % ("backend", "physical qubits", "points", "readout", "loss per CZ", "time"))
    for (backend, n, layout), rs in sorted(groups.items()):
        pts = [(int(r["two_qubit_gates_transpiled"]), float(r["mz_measured"]) / float(r["mz_exact"]), r)
               for r in rs]
        xs = [p[0] for p in pts]
        if len(set(xs)) < 3:
            continue                                   # для наклона нужно хотя бы 3 разных N
        if layout.startswith("auto"):              # кубиты менялись от точки к точке: не подгоняем
            plt.plot(xs, [p[1] for p in pts], "o", mfc="none", color="grey",
                     label="%s, qubits chosen by Qiskit, differ per point (not fitted)" % backend)
            continue
        a, b, se = fit_line(xs, [math.log(p[1]) for p in pts])
        e, readout = 1 - math.exp(b), math.exp(a)
        first, last = min(r["time_utc"] for r in rs), max(r["time_utc"] for r in rs)
        fits.append(dict(backend=backend, n=int(n), layout=layout, points=len(pts),
                         readout_factor=round(readout, 4), loss_per_cz=round(e, 5),
                         loss_per_cz_stderr=round(se, 5), time_from=first, time_to=last))
        print("%-8s %-20s %6d %9.3f %8.2f%% ± %.2f %s–%s" % (
            backend, layout, len(pts), readout, 100 * e, 100 * se, first[11:16], last[11:16]))
        line = plt.plot(xs, [p[1] for p in pts], "o", label="%s, qubits %s (%s–%s UTC)" % (
            backend, layout, first[11:16], last[11:16]))[0]
        xx = [0, max(xs)]
        plt.plot(xx, [readout * math.exp(b * x) for x in xx], "-", color=line.get_color(), alpha=0.6)

    walls = [float(r["wall_s"]) for r in rows]
    overhead = dict(median_s=statistics.median(walls), min_s=min(walls), max_s=max(walls), runs=len(walls))
    print("\nwall time per job (queue + run + network): median %.0f s, min %.0f s, max %.0f s, %d runs" % (
        overhead["median_s"], overhead["min_s"], overhead["max_s"], overhead["runs"]))

    plt.yscale("log")
    plt.ylim(0.3, 1.05)
    plt.yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], ["0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"])
    plt.xlabel("two-qubit (CZ) gates after transpile")
    plt.ylabel("signal kept: <Z> measured / <Z> exact")
    plt.title("Real QPU (Quantum Inspire): signal decays with every CZ gate\ntask 1, n = 5 spins, 2000 shots per point")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(fontsize=7, loc="lower left")
    plt.tight_layout()
    os.makedirs(os.path.dirname(OUT_FIG), exist_ok=True)
    plt.savefig(OUT_FIG, dpi=150)
    plt.close()

    with open(OUT_JSON, "w") as f:
        json.dump(dict(fits=fits, overhead=overhead, source="results/spins_qi.csv"), f, indent=1)
    print("saved", os.path.normpath(OUT_FIG), "and", os.path.normpath(OUT_JSON))
    print("note: the 'auto' series mixes different physical qubits per point, so it is plotted but not fitted.")


if __name__ == "__main__":
    main()
