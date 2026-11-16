"""
simulate.py — smart scheduler и trace-driven симуляция.

Что происходит:
  1. Поток задач (trace): задачи 1 (спины), 2 (матрицы), 3 (QUBO) приходят
     в случайные моменты.
  2. Узел = устройства, у каждого своя очередь (одна задача за раз).
       System A: CPU + GPU
       System B: CPU + GPU + QPU (сценарий cloud / local / future)
  3. Политики:
       cpu_only, gpu_first, qpu_first — фиксированные правила;
       smart      — для каждой задачи ПРЕДСКАЗЫВАЕМ время окончания на каждом
                    устройстве (очередь устройства + время по модели) и берём
                    минимум;
       smart_cost — то же, но минимизируем время + lambda * цена;
       oracle     — как smart, но знает НАСТОЯЩЕЕ время (недостижимый идеал).
  4. Предсказание и реальность — РАЗНЫЕ: scheduler видит время по модели, а
     задача выполняется за время модель * случайная ошибка (разброс NOISE).
     Разница smart и oracle = сколько мы теряем из-за неточной модели.
  5. Очередь облачного QPU — это ожидание, а не занятость: пока задание ждёт
     в чужой очереди, наш слот QPU свободен для следующего задания.
  6. Метрики считаем по ОБЩЕМУ набору задач — тем, которые смогли выполнить
     все сравниваемые системы; невыполнимые задачи показаны отдельно.
  7. Повторяем на нескольких случайных потоках (SEEDS) → среднее ± разброс.

Откуда времена: спины CPU/GPU — наши замеры (results/spins_*.csv); матрицы и
QUBO — из results/matmul_*.csv и results/qubo_anneal.csv, если они есть, иначе
ПРЕДПОЛОЖЕНИЯ; все параметры QPU — ПРЕДПОЛОЖЕНИЯ (qpu_model/model.py).
Пока QPU не измерен, числа отсюда — демонстрация метода, а не результат.

Запуск (из корня):  python3 scheduler/simulate.py     -> results/scheduler.csv
"""
import csv
import math
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qpu_model"))
import model as M  # noqa: E402

INF = float("inf")
FITS = M.spins_fits()
SEEDS = [1, 2, 3, 4, 5]
NOISE = 0.15              # ASSUMED: разброс "реальное / предсказанное" (лог-нормальный)
EPS = M.DEFAULT_EPS


def _measured_gflops(name, col):
    rows = M.read_csv(name)
    if not rows:
        return None
    big = max(rows, key=lambda r: int(r["n"]))
    best = min((r for r in rows if r["n"] == big["n"]), key=lambda r: float(r[col]))
    n = int(best["n"])
    return 2.0 * n ** 3 / float(best[col]) / 1e9


def _measured_anneal():
    rows = M.read_csv("qubo_anneal.csv")
    if not rows:
        return None
    best = {}                                              # лучшее число потоков для каждого n
    for r in rows:
        n, t = int(r["n"]), float(r["time_s"])
        best[n] = min(best.get(n, INF), t)
    # время на одну задачу отжига / (n * бюджет restarts) — в тех же единицах, что ANNEAL_S
    return statistics.median(t / (n * ANNEAL_RESTARTS) for n, t in best.items())


ANNEAL_RESTARTS = 64
CPU_GFLOPS = _measured_gflops("matmul_cpu.csv", "time_median_s")
GPU_GFLOPS = _measured_gflops("matmul_gpu.csv", "total_median_s")
ANNEAL_S = _measured_anneal()
SOURCES = {
    "spins cpu": "measured" if "cpu" in FITS else "MISSING",
    "spins gpu": "measured" if "gpu" in FITS else "MISSING (GPU cannot run task 1 in this run)",
    "matmul cpu": "measured" if CPU_GFLOPS else "ASSUMED 20 GFLOPS",
    "matmul gpu": "measured" if GPU_GFLOPS else "ASSUMED 100 GFLOPS",
    "qubo cpu": "measured" if ANNEAL_S else "ASSUMED",
    "qpu": "ASSUMED (all scenarios)",
}
CPU_GFLOPS = CPU_GFLOPS or 20.0
GPU_GFLOPS = GPU_GFLOPS or 100.0
ANNEAL_S = ANNEAL_S or 5e-5


def circuit(task):
    kind, size = task["kind"], task["size"]
    if kind == "spins":
        return M.spins_circuit(size)
    if kind == "matmul":
        return M.matmul_circuit(size)
    return M.qubo_circuit(size)


def predict(task, device, sc=None):
    """Предсказание модели: (ожидание вне устройства, время занятости устройства)."""
    kind, size = task["kind"], task["size"]
    if device == "qpu":
        n_qubits = size if kind != "matmul" else 2 * math.ceil(math.log2(size))
        if n_qubits > 100:                                 # ASSUMED: размер QPU
            return INF, INF
        wait, busy, _ = M.qpu_time(circuit(task), sc, EPS)
        return wait, busy
    if kind == "spins":
        return 0.0, M.classical_spins_time(device, size, FITS)
    if kind == "matmul":
        if device == "cpu":
            return 0.0, 2.0 * size ** 3 / (CPU_GFLOPS * 1e9)
        return 0.0, 2.0 * size ** 3 / (GPU_GFLOPS * 1e9)   # GFLOPS по total уже с копированием
    if device == "cpu":
        return 0.0, ANNEAL_S * size * ANNEAL_RESTARTS
    return 0.0, INF                                        # отжиг на GPU не делали


def price(task, device, busy, sc=None):
    if device == "cpu":
        return busy * M.CPU_PRICE_S
    if device == "gpu":
        return busy * M.GPU_PRICE_S
    return M.qpu_cost(circuit(task), sc, EPS)


def make_trace(n_tasks=300, seed=42, rate=0.2, mix=(1, 1, 1)):
    """Поток задач: пуассоновский приход + тип (доли mix) + размер."""
    rnd = random.Random(seed)
    t, trace = 0.0, []
    for i in range(n_tasks):
        t += rnd.expovariate(rate)
        kind = rnd.choices(["spins", "matmul", "qubo"], weights=mix)[0]
        size = {"spins": rnd.randrange(10, 33, 2),
                "matmul": rnd.choice([256, 512, 1024, 2048, 4096]),
                "qubo": rnd.choice([8, 12, 20, 50, 200])}[kind]
        # случайная ошибка модели для этой задачи на каждом устройстве
        err = {d: rnd.lognormvariate(0.0, NOISE) for d in ("cpu", "gpu", "qpu")}
        trace.append(dict(id=i, arrival=t, kind=kind, size=size, err=err))
    return trace


def simulate(trace, devices, policy, sc=None, lam=10.0):
    """Возвращает {id задачи: turnaround}, а также долю QPU, цену, невыполнимые."""
    free = {d: 0.0 for d in devices}                       # когда устройство освободится
    tat, on_qpu, cost, failed = {}, 0, 0.0, 0
    for task in trace:
        options = []
        for d in devices:
            wait, busy = predict(task, d, sc)
            if busy == INF:
                continue
            real = busy * task["err"][d]                   # настоящее время != предсказанное
            ready = task["arrival"] + wait                 # очередь облака — вне устройства
            pred_finish = max(ready, free[d]) + busy
            real_finish = max(ready, free[d]) + real
            options.append(dict(d=d, busy=busy, real=real, pred=pred_finish, fin=real_finish))
        if policy == "cpu_only":
            pick = [o for o in options if o["d"] == "cpu"]
        elif policy == "gpu_first":
            pick = [o for o in options if o["d"] == "gpu"] or [o for o in options if o["d"] == "cpu"]
        elif policy == "qpu_first":
            pick = [o for o in options if o["d"] == "qpu"] or options
        else:
            pick = options
        if not pick:
            failed += 1
            continue
        if policy == "oracle":
            o = min(pick, key=lambda x: x["fin"])
        elif policy == "smart_cost":
            o = min(pick, key=lambda x: (x["pred"] - task["arrival"]) + lam * price(task, x["d"], x["busy"], sc))
        else:
            o = min(pick, key=lambda x: x["pred"])
        free[o["d"]] = o["fin"]
        cost += price(task, o["d"], o["real"], sc)
        on_qpu += o["d"] == "qpu"
        tat[task["id"]] = o["fin"] - task["arrival"]
    return dict(tat=tat, qpu_share=on_qpu / len(trace), cost=cost, failed=failed)


def configs():
    rows = [("A: CPU+GPU", ["cpu", "gpu"], p, None) for p in ("cpu_only", "gpu_first", "smart", "oracle")]
    for s in ("cloud", "local", "future"):
        rows += [("B: +QPU-%s" % s, ["cpu", "gpu", "qpu"], p, M.SCENARIOS[s])
                 for p in ("qpu_first", "smart", "smart_cost", "oracle")]
    return rows


def run(mix=(1, 1, 1), lam=10.0):
    """Все конфигурации на всех SEEDS; метрики по общему набору задач."""
    table = {}
    for seed in SEEDS:
        trace = make_trace(seed=seed, mix=mix)
        res = {(name, pol): simulate(trace, devs, pol, sc, lam) for name, devs, pol, sc in configs()}
        common = set.intersection(*[set(r["tat"]) for r in res.values()])
        for key, r in res.items():
            mean_common = statistics.mean(r["tat"][i] for i in common) if common else INF
            table.setdefault(key, []).append(
                (mean_common, r["failed"], r["qpu_share"], r["cost"], len(common)))
    return table


def main():
    if "cpu" not in FITS:
        print("need results/spins_cpu.csv")
        return
    print("Data sources:")
    for k, v in SOURCES.items():
        print("  %-11s %s" % (k, v))
    print("\n%d traces x 300 tasks, model error sigma = %.2f, accuracy eps = %g" % (len(SEEDS), NOISE, EPS))
    print("turnaround = mean over tasks that EVERY configuration completed\n")
    table = run()
    out = os.path.join(M.RES, "scheduler.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["# sources: " + "; ".join("%s=%s" % kv for kv in SOURCES.items())])
        w.writerow(["system", "policy", "turnaround_mean_s", "turnaround_std_s", "failed_mean",
                    "qpu_share", "cost_mean_usd", "common_tasks"])
        print("%-34s %22s %7s %7s %10s" % ("system / policy", "turnaround, s", "failed", "on QPU", "cost, $"))
        for (name, pol), vals in table.items():
            tats = [v[0] for v in vals]
            m, sd = statistics.mean(tats), statistics.pstdev(tats)
            failed = statistics.mean(v[1] for v in vals)
            share = statistics.mean(v[2] for v in vals)
            cost = statistics.mean(v[3] for v in vals)
            w.writerow([name, pol, "%.3f" % m, "%.3f" % sd, "%.1f" % failed,
                        "%.3f" % share, "%.2f" % cost, vals[0][4]])
            print("%-34s %12.2f ± %-7.2f %7.1f %6.0f%% %10.2f" % (name + " / " + pol, m, sd, failed, 100 * share, cost))
    print("\nsaved to", os.path.normpath(out))

    print("\nSensitivity: share of tasks sent to QPU by 'smart' (QPU-future) vs task mix")
    for mix, label in [((1, 1, 1), "equal mix"), ((3, 1, 1), "mostly spins"),
                       ((1, 3, 1), "mostly matmul"), ((1, 1, 3), "mostly QUBO")]:
        t = run(mix=mix)
        share = statistics.mean(v[2] for v in t[("B: +QPU-future", "smart")])
        print("  %-14s %4.0f%%" % (label, 100 * share))
    print("\nQPU parameters are ASSUMED: these numbers show the method, not a result.")


if __name__ == "__main__":
    main()
