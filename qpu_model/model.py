"""
model.py — модель времени и стоимости для CPU, GPU и QPU.

По размеру задачи и требуемой точности предсказывает, сколько задача займёт
на каждом устройстве. Используется в scheduler/simulate.py и
scripts/requirements_map.py.

--- CPU и GPU (задача 1): из НАШИХ замеров -----------------------------------
Один шаг Троттера = (n+1) проходов по 2^n амплитудам, поэтому
    t(n) = c * (n+1) * 2^n * steps
c подгоняем по замерам с n >= 22 (там вектор уже не помещается в кэш).

--- QPU: формула (замеров пока нет) ------------------------------------------
    T_QPU = queue  +  jobs * ( L + shots * t_shot / k )
    L      — задержка одного задания (сеть, компиляция);
    queue  — ожидание в очереди. В облаке без сессии платится за КАЖДОЕ задание,
             с сессией / у локального QPU — один раз или ноль;
    jobs   — сколько заданий (1 для симуляции спинов, сотни итераций для QAOA);
    t_shot — глубина * время гейта + измерение + сброс;
    k      — сколько QPU делят shots параллельно.

  Точность. CPU даёт ответ почти точно, QPU — со статистической ошибкой.
  Чтобы сравнение было честным, задаём целевую точность eps:
      shots = (1 / eps^2) * (1 / F^2),     F = (1 - e2)^(число 2-кубитных гейтов)
  Первый множитель — обычная статистика. Второй — цена шума: чем меньше
  доля "чистых" запусков F, тем больше повторов нужно, чтобы вытащить сигнал
  (так растёт стоимость методов подавления ошибок). Жёсткого порога
  "работает / не работает" нет: шум просто делает QPU всё медленнее.
  Это грубая и скорее пессимистичная оценка (для локальных величин вроде <Z>
  важны не все гейты схемы) — отмечено как ограничение модели.
  Если задание получается дольше 30 суток (MAX_QPU_S), считаем его невыполнимым.

ВАЖНО: параметры в SCENARIOS — ПРЕДПОЛОЖЕНИЯ (ASSUMED), не замеры. Их заменяем
на (1) наши запуски на Quantum Inspire, (2) данные статей [12], [13].
Главный результат проекта поэтому не "QPU окупается при n > N", а карта
требований: при каких e2 и задержке QPU окупается (scripts/requirements_map.py).

Запуск: python3 qpu_model/model.py
"""
import csv
import math
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
INF = float("inf")

# ---------------------------------------------------------------- QPU scenarios
# ASSUMED: порядки величин для сверхпроводящих QPU.
#   e2       — ошибка двухкубитного гейта
#   session  — True: очередь платится один раз; False: за каждое задание
#   price_*  — облако: за задание + за shot; локальный QPU: за секунду работы
SCENARIOS = {
    "cloud":  dict(latency_s=5.0, queue_s=300.0, session=False, t_gate_s=300e-9,
                   t_readout_s=300e-6, t_reset_s=250e-6, e2=1e-2, k=1,
                   price_task=0.30, price_shot=0.0009, price_s=0.0),
    "local":  dict(latency_s=0.05, queue_s=0.0, session=True, t_gate_s=300e-9,
                   t_readout_s=300e-6, t_reset_s=250e-6, e2=1e-2, k=1,
                   price_task=0.0, price_shot=0.0, price_s=0.05),
    "future": dict(latency_s=0.005, queue_s=0.0, session=True, t_gate_s=30e-9,
                   t_readout_s=30e-6, t_reset_s=25e-6, e2=1e-3, k=4,
                   price_task=0.0, price_shot=0.0, price_s=0.05),
}
CPU_PRICE_S = 0.0001      # ASSUMED: условная цена секунды CPU-узла, $/s
GPU_PRICE_S = 0.0005      # ASSUMED: условная цена секунды GPU, $/s
DEFAULT_EPS = 0.01        # целевая точность ответа (абсолютная ошибка <Z>)
MAX_QPU_S = 30 * 86400.0  # задание дольше 30 суток считаем невыполнимым


# ---------------------------------------------------------------- QPU time / cost
def qpu_shots(n_2q, eps, sc):
    """Сколько shots нужно для точности eps с учётом шума."""
    log_f = n_2q * math.log1p(-sc["e2"])           # ln F
    if -2 * log_f > 600:                           # 1/F^2 > e^600: считать бессмысленно
        return INF
    return math.ceil(1.0 / eps ** 2) * math.exp(-2 * log_f)


def qpu_time(circ, sc, eps=DEFAULT_EPS):
    """Возвращает (ожидание_в_очереди, время_работы_QPU, shots). INF, если невозможно."""
    shots = qpu_shots(circ["n_2q"], eps, sc)
    if shots == INF:
        return INF, INF, INF
    t_shot = circ["depth"] * sc["t_gate_s"] + sc["t_readout_s"] + sc["t_reset_s"]
    jobs = circ["jobs"]
    busy = jobs * (sc["latency_s"] + shots * t_shot / sc["k"])
    if busy > MAX_QPU_S:
        return INF, INF, INF
    wait = sc["queue_s"] * (1 if sc["session"] else jobs)
    return wait, busy, shots


def qpu_cost(circ, sc, eps=DEFAULT_EPS):
    wait, busy, shots = qpu_time(circ, sc, eps)
    if busy == INF:
        return INF
    jobs = circ["jobs"]
    return jobs * sc["price_task"] + jobs * shots * sc["price_shot"] + busy * sc["price_s"]


# ---------------------------------------------------------------- task -> circuit size
def spins_circuit(n, steps=10, width=None):
    """Задача 1. RZZ = 2 CNOT + RZ (3 слоя). Цепочка: 2 слоя пар, решётка: 4."""
    w = width if width and 1 <= width < n else n
    n_bonds = sum((i % w != w - 1 and i + 1 < n) + (i + w < n) for i in range(n))
    pair_layers = 2 if w == n else 4
    return dict(depth=(3 * pair_layers + 1) * steps, n_2q=2 * n_bonds * steps, jobs=1)


def qubo_circuit(n, p=2, iters=150, swap_overhead=3):
    """Задача 3, QAOA: все пары → n(n-1)/2 RZZ на слой. На реальном чипе нет связи
    "каждый с каждым", нужны SWAP: число 2-кубитных гейтов ~ в 3 раза больше (ASSUMED)."""
    pairs = n * (n - 1) // 2
    return dict(depth=p * 3 * n * swap_overhead, n_2q=2 * pairs * p * swap_overhead, jobs=iters)


def matmul_circuit(N):
    """Задача 2: ЗАГРУЗКА N*N чисел в кубиты ~ N^2 гейтов, и чтение N*N чисел
    результата ~ N^2 разных измерений (jobs). Само умножение даже не считаем."""
    return dict(depth=N * N, n_2q=N * N, jobs=N * N)


# ---------------------------------------------------------------- classical fits
def read_csv(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))


def _fit_c(points, steps):
    """Подгонка c в t = c*(n+1)*2^n*steps (среднее геометрическое по точкам)."""
    logs = [math.log(t / ((n + 1) * 2.0 ** n * steps)) for n, t in points]
    return math.exp(sum(logs) / len(logs))


def spins_fits(n_min=22):
    """c для CPU и GPU по нашим замерам. Возвращает {} для устройств без данных."""
    fits = {}
    cpu = read_csv("spins_cpu.csv")
    if cpu:
        best, steps = {}, int(cpu[0]["steps"])
        for r in cpu:
            n, t = int(r["n"]), float(r["time_median_s"])
            if n >= n_min:
                best[n] = min(best.get(n, INF), t)       # лучшее число потоков
        if best:
            fits["cpu"] = _fit_c(sorted(best.items()), steps)
    gpu = read_csv("spins_gpu.csv")
    if gpu:
        steps = int(gpu[0]["steps"])
        pts = [(int(r["n"]), float(r["total_median_s"])) for r in gpu if int(r["n"]) >= n_min]
        if pts:
            fits["gpu"] = _fit_c(pts, steps)
    return fits


# 2^n * 16 байт: 16 ГБ RAM (WSL даёт ~8 ГБ → n = 28) / 4 ГБ видеопамяти (n = 27)
MEM_LIMIT_N = {"cpu": 28, "gpu": 27}


def classical_spins_time(device, n, fits, steps=10):
    if device not in fits or n > MEM_LIMIT_N[device]:
        return INF
    return fits[device] * (n + 1) * 2.0 ** n * steps


def fit_error(n_min=22):
    """Проверка модели (H5): подгоняем по всем точкам, кроме одной, предсказываем её."""
    cpu = read_csv("spins_cpu.csv")
    if not cpu:
        return []
    best, steps = {}, int(cpu[0]["steps"])
    for r in cpu:
        n, t = int(r["n"]), float(r["time_median_s"])
        if n >= n_min:
            best[n] = min(best.get(n, INF), t)
    out = []
    for n_test, t_true in sorted(best.items()):
        train = [(n, t) for n, t in best.items() if n != n_test]
        if train:
            pred = _fit_c(train, steps) * (n_test + 1) * 2.0 ** n_test * steps
            out.append((n_test, t_true, pred, 100 * (pred - t_true) / t_true))
    return out


def main():
    fits = spins_fits()
    if "cpu" not in fits:
        print("no results/spins_cpu.csv yet")
        return
    print("CPU: t = %.3g s * (n+1) * 2^n * steps" % fits["cpu"])
    if "gpu" in fits:
        print("GPU: t = %.3g s * (n+1) * 2^n * steps" % fits["gpu"])
    else:
        print("GPU: no results/spins_gpu.csv yet (run tasks/spins/bench_gpu.py)")
    print("\nModel check (leave-one-out, CPU):")
    for n, t, pred, err in fit_error():
        print("  n=%d  measured %.3f s  predicted %.3f s  error %+.1f%%" % (n, t, pred, err))

    print("\nTask 1 (chain, 10 steps), target accuracy eps = %g." % DEFAULT_EPS)
    print("Total time in seconds (queue + run). inf = impossible / out of memory.")
    print("%4s %10s %10s %11s %11s %11s" % ("n", "CPU", "GPU", "QPU-cloud", "QPU-local", "QPU-future"))
    for n in range(10, 42, 2):
        c = spins_circuit(n)
        row = [classical_spins_time("cpu", n, fits), classical_spins_time("gpu", n, fits)]
        for s in ("cloud", "local", "future"):
            wait, busy, _ = qpu_time(c, SCENARIOS[s])
            row.append(wait + busy)
        print("%4d " % n + " ".join("%10.3g" % v for v in row))
    print("\nQPU columns use ASSUMED parameters (SCENARIOS) — not measurements.")


if __name__ == "__main__":
    main()
