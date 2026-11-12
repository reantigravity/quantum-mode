"""
simulate.py — smart scheduler и trace-driven симуляция (ответ на главный вопрос:
стоит ли добавлять QPU в узел?).

Что происходит:
  1. Генерируем поток задач (trace): задачи 1 (спины, n кубитов),
     2 (матрицы N x N) и 3 (QUBO, n задач) приходят в случайные моменты.
  2. Узел = несколько устройств, у каждого своя очередь (одна задача за раз).
       System A: CPU + GPU
       System B: CPU + GPU + QPU (сценарий cloud / local / future)
  3. Политики распределения:
       cpu_only   — всё на CPU;
       gpu_first  — на GPU всё, что GPU умеет, остальное на CPU;
       qpu_first  — на QPU всё, что QPU умеет;
       smart      — для каждой задачи ПРЕДСКАЗЫВАЕМ время окончания на каждом
                    устройстве (ожидание в его очереди + время по модели) и
                    берём минимум. Это и есть наш smart scheduler.
       smart_cost — то же, но минимизируем время + lambda * цена.
  4. Считаем: makespan (когда закончилась последняя задача), среднее время
     ответа (turnaround), долю задач на QPU, суммарную цену, невыполнимые задачи.

Времена берутся из qpu_model/model.py: спины CPU/GPU — из наших замеров;
матрицы, QUBO и все QPU-параметры пока ASSUMED (помечено в коде), будут
заменены нашими замерами (tasks/matmul, tasks/qubo, Quantum Inspire).

Запуск (из корня):  python3 scheduler/simulate.py
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qpu_model"))
import model as M  # noqa: E402

INF = float("inf")
FITS = M.spins_fits()

# ASSUMED до замеров tasks/matmul и tasks/qubo (будут заменены подгонкой по CSV)
CPU_GFLOPS, GPU_GFLOPS = 20.0, 100.0
ANNEAL_S_PER_TASK_ITEM = 5e-5          # отжиг: ~ секунды на (n * restarts), 16 потоков


def runtime(task, device, sc=None):
    """Предсказанное время задачи на устройстве (секунды); INF = не может."""
    kind, size = task["kind"], task["size"]
    if kind == "spins":
        if device in ("cpu", "gpu"):
            return M.classical_spins_time(device, size, FITS)
        c = M.spins_circuit(size)
    elif kind == "matmul":
        if device == "cpu":
            return 2 * size ** 3 / (CPU_GFLOPS * 1e9)
        if device == "gpu":
            return 2 * size ** 3 / (GPU_GFLOPS * 1e9) + 3 * 8 * size * size / 10e9  # + копирование
        c = M.matmul_circuit(size)
    else:  # qubo
        if device == "cpu":
            return ANNEAL_S_PER_TASK_ITEM * size * 64
        if device == "gpu":
            return INF                                     # отжиг на GPU не делали
        c = M.qubo_circuit(size)
    if device == "qpu":
        n_qubits = size if kind != "matmul" else 2 * max(1, int(size).bit_length())
        if n_qubits > 100:                                 # ASSUMED: размер QPU
            return INF
        return M.qpu_time(c["depth"], c["n_2q"], 1000, c["iters"], sc)
    return INF


def price(task, device, t, sc=None):
    if device == "cpu":
        return t * M.CPU_PRICE_S
    if device == "gpu":
        return t * M.GPU_PRICE_S
    c = {"spins": M.spins_circuit, "matmul": M.matmul_circuit, "qubo": M.qubo_circuit}[task["kind"]](task["size"])
    return M.qpu_cost(1000, c["iters"], sc)


def make_trace(n_tasks=300, seed=42, rate=0.2):
    """Поток задач: время прихода (пуассоновский поток) + тип + размер."""
    rnd = random.Random(seed)
    t, trace = 0.0, []
    for i in range(n_tasks):
        t += rnd.expovariate(rate)
        kind = rnd.choice(["spins", "matmul", "qubo"])
        size = {"spins": rnd.randrange(10, 33, 2),
                "matmul": rnd.choice([256, 512, 1024, 2048, 4096]),
                "qubo": rnd.choice([8, 12, 20, 50, 200])}[kind]
        trace.append(dict(id=i, arrival=t, kind=kind, size=size))
    return trace


def simulate(trace, devices, policy, sc=None, lam=1000.0):
    free = {d: 0.0 for d in devices}                       # когда устройство освободится
    done, on_qpu, cost, failed = [], 0, 0.0, 0
    for task in trace:
        options = []
        for d in devices:
            t = runtime(task, d, sc)
            if t == INF:
                continue
            start = max(task["arrival"], free[d])
            finish = start + t
            options.append((d, start, finish, t))
        if not options:
            failed += 1
            continue
        if policy == "cpu_only":
            pick = [o for o in options if o[0] == "cpu"]
        elif policy == "gpu_first":
            pick = [o for o in options if o[0] == "gpu"] or [o for o in options if o[0] == "cpu"]
        elif policy == "qpu_first":
            pick = [o for o in options if o[0] == "qpu"] or options
        else:
            pick = options
        if not pick:
            failed += 1
            continue
        if policy == "smart_cost":
            d, start, finish, t = min(pick, key=lambda o: (o[2] - task["arrival"]) + lam * price(task, o[0], o[3], sc))
        else:
            d, start, finish, t = min(pick, key=lambda o: o[2])
        free[d] = finish
        cost += price(task, d, t, sc)
        on_qpu += d == "qpu"
        done.append(finish - task["arrival"])
    makespan = max(free.values())
    mean_tat = sum(done) / len(done) if done else INF
    return dict(makespan=makespan, mean_turnaround=mean_tat, qpu_share=on_qpu / len(trace),
                cost=cost, failed=failed)


def main():
    if "cpu" not in FITS:
        print("need results/spins_cpu.csv")
        return
    trace = make_trace()
    print("trace: %d tasks; QPU parameters and matmul/QUBO times are ASSUMED\n" % len(trace))
    print("%-30s %10s %12s %8s %9s %7s" % ("system / policy", "makespan", "turnaround", "on QPU", "cost $", "failed"))
    rows = [("A: CPU+GPU", ["cpu", "gpu"], p, None) for p in ("cpu_only", "gpu_first", "smart")]
    for s in ("cloud", "local", "future"):
        rows += [("B: +QPU-%s" % s, ["cpu", "gpu", "qpu"], p, M.SCENARIOS[s])
                 for p in ("qpu_first", "smart", "smart_cost")]
    for name, devs, pol, sc in rows:
        r = simulate(trace, devs, pol, sc)
        print("%-30s %10.1f %12.2f %7.0f%% %9.2f %7d" % (
            name + " / " + pol, r["makespan"], r["mean_turnaround"], 100 * r["qpu_share"], r["cost"], r["failed"]))


if __name__ == "__main__":
    main()
