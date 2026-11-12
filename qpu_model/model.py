"""
model.py — модель времени и стоимости для CPU, GPU и QPU.

Это "мозг" проекта: по размеру задачи предсказать, сколько она займёт на каждом
устройстве. Им пользуется scheduler (scheduler/simulate.py).

CPU и GPU: время берём из НАШИХ замеров (results/*.csv) и продлеваем по формуле
  t(n) = a * b^n   (подгонка прямой к log t; для спинов b ~ 2 на кубит).
QPU: замеров пока нет, поэтому формула (раздел Methodology в отчёте):
  T_QPU = L + queue + iters * shots * t_shot / k
    L      — задержка на одно задание (сеть, компиляция), платится 1 раз
    queue  — ожидание в очереди (у облачного QPU — минуты)
    iters  — сколько раз гоняем схему (1 для симуляции спинов, сотни для QAOA)
    shots  — повторов измерения на один запуск
    t_shot — длительность одного shot = глубина схемы * время гейта + измерение + сброс
    k      — сколько QPU делят shots параллельно
  Шум: вероятность "чистого" запуска ~ F2^(число 2-кубитных гейтов);
  если она ниже порога — результат бесполезен, считаем задачу невыполнимой.

ВАЖНО: все числа в SCENARIOS с пометкой ASSUMED — предположения, а не замеры.
Их заменяем на: (1) наши запуски на Quantum Inspire, (2) данные из статей
[12] Teegarden et al. (очереди) и [13] Shinde & Szefer (цены).

Запуск: python3 qpu_model/model.py    -> таблица "кто быстрее" для задачи 1
"""
import csv
import math
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
INF = float("inf")

# ---------------------------------------------------------------- QPU scenarios
# ASSUMED: порядки величин для сверхпроводящих QPU; уточняются по [12], [13]
# и нашим запускам. cloud = как сегодня через облако, local = QPU в том же узле,
# future = local, но в 10 раз лучше по скорости и ошибкам.
SCENARIOS = {
    "cloud":  dict(latency_s=5.0, queue_s=300.0, t_gate_s=300e-9, t_readout_s=300e-6,
                   f2=0.99, k=1, price_task=0.30, price_shot=0.00090),     # ASSUMED
    "local":  dict(latency_s=0.05, queue_s=0.0, t_gate_s=300e-9, t_readout_s=300e-6,
                   f2=0.99, k=1, price_task=0.0, price_shot=0.00090),      # ASSUMED
    "future": dict(latency_s=0.005, queue_s=0.0, t_gate_s=30e-9, t_readout_s=30e-6,
                   f2=0.999, k=4, price_task=0.0, price_shot=0.00009),     # ASSUMED
}
MIN_CLEAN = 0.01          # ASSUMED: при вероятности "чистого" shot < 1% ответа нет
CPU_PRICE_S = 0.0001      # ASSUMED: условная цена секунды CPU-узла, $/s
GPU_PRICE_S = 0.0005      # ASSUMED: условная цена секунды GPU, $/s


# ---------------------------------------------------------------- QPU time
def qpu_time(depth, n_2q, shots, iters, sc):
    """Время задачи на QPU (секунды) или INF, если шум съедает результат."""
    if sc["f2"] ** n_2q < MIN_CLEAN:
        return INF
    t_shot = depth * sc["t_gate_s"] + sc["t_readout_s"]
    return sc["latency_s"] + sc["queue_s"] + iters * shots * t_shot / sc["k"]


def qpu_cost(shots, iters, sc):
    """Цена по модели 'за задание + за shot' (AWS-подобная, [13])."""
    return sc["price_task"] + iters * shots * sc["price_shot"]


# ---------------------------------------------------------------- task -> circuit size
def spins_circuit(n, steps=10):
    """Задача 1: RZZ = 2 CNOT; слои: чётные пары, нечётные пары, RX → глубина ~ 5 на шаг."""
    return dict(depth=5 * steps, n_2q=2 * (n - 1) * steps, iters=1)


def qubo_circuit(n, p=2, iters=150):
    """Задача 3, QAOA: все пары → n(n-1)/2 RZZ на слой; оптимизатор гоняет схему iters раз."""
    pairs = n * (n - 1) // 2
    return dict(depth=p * (2 * n + 1), n_2q=2 * pairs * p, iters=iters)


def matmul_circuit(N):
    """Задача 2: только ЗАГРУЗКА N*N чисел в кубиты (amplitude encoding) ~ N^2 гейтов."""
    return dict(depth=N * N, n_2q=N * N, iters=1)


# ---------------------------------------------------------------- classical fits
def _read(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))


def _fit_exp(points):
    """Подгонка t = a * b^n методом наименьших квадратов по log t."""
    xs = [p[0] for p in points]
    ys = [math.log(p[1]) for p in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return math.exp(my - slope * mx), math.exp(slope)


def spins_fits():
    """Модели t(n) для задачи 1 по нашим замерам (n >= 20, где состояние не в кэше)."""
    fits = {}
    cpu = _read("spins_cpu.csv")
    if cpu:
        best = {}
        for r in cpu:
            n, t = int(r["n"]), float(r["time_median_s"])
            if n >= 20:
                best[n] = min(best.get(n, INF), t)
        fits["cpu"] = _fit_exp(sorted(best.items()))
    gpu = _read("spins_gpu.csv")
    if gpu:
        pts = [(int(r["n"]), float(r["total_median_s"])) for r in gpu if int(r["n"]) >= 20]
        if len(pts) >= 2:
            fits["gpu"] = _fit_exp(pts)
    return fits


MEM_LIMIT_N = {"cpu": 29, "gpu": 27}   # 2^n * 16 байт: 16 ГБ RAM / 4 ГБ видеопамяти


def classical_spins_time(device, n, fits):
    if device not in fits or n > MEM_LIMIT_N[device]:
        return INF
    a, b = fits[device]
    return a * b ** n


def main():
    fits = spins_fits()
    if "cpu" not in fits:
        print("no results/spins_cpu.csv yet")
        return
    a, b = fits["cpu"]
    print("CPU fit: t(n) = %.3g * %.3f^n  (x%.2f per 2 qubits)" % (a, b, b * b))
    if "gpu" in fits:
        print("GPU fit: t(n) = %.3g * %.3f^n" % fits["gpu"])
    print("\nTask 1, 10 Trotter steps, 1000 shots. Time in seconds (inf = impossible).")
    print("%4s %10s %10s %10s %10s %10s" % ("n", "CPU", "GPU", "QPU-cloud", "QPU-local", "QPU-future"))
    for n in range(10, 42, 2):
        c = spins_circuit(n)
        row = [classical_spins_time("cpu", n, fits), classical_spins_time("gpu", n, fits)]
        row += [qpu_time(c["depth"], c["n_2q"], 1000, c["iters"], SCENARIOS[s])
                for s in ("cloud", "local", "future")]
        print("%4d " % n + " ".join("%10.3g" % v for v in row))
    print("\nQPU numbers use ASSUMED parameters (see SCENARIOS) — not measurements.")


if __name__ == "__main__":
    main()
