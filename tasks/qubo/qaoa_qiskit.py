"""
qaoa_qiskit.py — Задача 3, версия QPU: та же балансировка нагрузки, алгоритм QAOA.

Задача та же, что в anneal_cpu.c: n задач с длительностями w_i (те же числа при
том же seed) разделить между двумя машинами. s_i = +1/-1 (машина A/B),
минимизируем E = (sum_i w_i s_i)^2.

Как это становится квантовой схемой (QAOA, Farhi et al. 2014):
  1. Каждая задача = 1 кубит. Измерили 0 → машина A, 1 → машина B.
  2. Старт: H на всех кубитах = равная суперпозиция всех 2^n разбиений.
  3. p слоёв, в каждом:
       "стоимость":  RZZ(2*gamma*w_i*w_j) на КАЖДОЙ паре (i, j)
                     (E = const + 2 * sum_{i<j} w_i w_j Z_i Z_j);
       "смешивание": RX(2*beta) на каждом кубите.
  4. Углы gamma, beta подбирает КЛАССИЧЕСКИЙ оптимизатор (COBYLA), много раз
     запуская схему. Это гибридный цикл CPU <-> QPU: на настоящем QPU каждая
     итерация = отдельное задание с задержкой и очередью.
  5. Измеряем схему shots раз.

Как мы считаем здесь:
  - Состояние схемы считаем напрямую в numpy (qaoa_state) — это быстрее и не
    требует Qiskit. Та же схема строится и в Qiskit (build_qaoa) — для числа
    гейтов, запуска на симуляторе Aer и на настоящем QPU.
    Режим check сверяет numpy с Qiskit.
  - Оптимизация идеальная (без шума, точные вероятности) — это ВЕРХНЯЯ оценка
    того, что может QAOA. На реальном QPU будет хуже.
  - Слой p стартует с лучших углов слоя p-1 (плюс нулевой новый слой), поэтому
    результат не может стать хуже с ростом p.

Что считать успехом. При n <= 12 всего 2^n <= 4096 разбиений, и 1000 случайных
попыток тоже почти всегда находят оптимум. Поэтому "QAOA нашёл оптимум" ничего
не значит. Честная метрика: p_optimal — вероятность получить оптимум за ОДИН
shot — против p_random (случайное угадывание). Отношение = выигрыш QAOA.

Запуск:
    python3 qaoa_qiskit.py 8 2          # n=8 задач, до p=2 слоёв
    python3 qaoa_qiskit.py sweep        # n=4..12, p=1..3 -> results/qubo_qaoa.csv
    python3 qaoa_qiskit.py hard         # то же на ТРУДНЫХ весах (до 2^n) -> results/qubo_qaoa_hard.csv
    python3 qaoa_qiskit.py check        # сверка numpy с Qiskit (нужен qiskit)
Нужны numpy и scipy; qiskit и qiskit-aer — для check и для сэмплирования на Aer.
"""
import csv
import itertools
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "results", "qubo_qaoa.csv")
MASK = (1 << 64) - 1


def make_weights(n, seed=1, bits=0):
    """Те же длительности, что make_weights() в anneal_cpu.c (xorshift64).
    bits = 0: 1..100 (лёгкий случай); bits > 0: 1..2^bits (bits ~ n — трудный случай)."""
    rng_size = (1 << bits) if bits > 0 else 100
    s = (seed * 2654435761 + 1) & MASK
    w = []
    for _ in range(n):
        s ^= (s << 13) & MASK
        s ^= s >> 7
        s ^= (s << 17) & MASK
        w.append(1 + s % rng_size)
    return w


def signs(n):
    """z[q][idx] = +1/-1: значение спина q в разбиении idx (бит q = кубит q, как в Qiskit)."""
    idx = np.arange(2 ** n)
    return [1 - 2 * ((idx >> q) & 1) for q in range(n)]


def imbalance_table(w):
    """|sum w_i s_i| для всех 2^n разбиений."""
    return np.abs(sum(wi * z for wi, z in zip(w, signs(len(w)))))


def qaoa_state(w, gammas, betas):
    """Состояние после схемы QAOA (numpy). Те же гейты, что в build_qaoa."""
    n = len(w)
    wn = np.array(w) / max(w)                        # нормируем: углы порядка 1
    z = signs(n)
    # sum_{i<j} wn_i wn_j z_i z_j = ((sum wn_i z_i)^2 - sum wn_i^2) / 2
    zz = (sum(a * b for a, b in zip(wn, z)) ** 2 - np.sum(wn ** 2)) / 2.0
    psi = np.full(2 ** n, 2.0 ** (-n / 2), dtype=complex)
    for g, b in zip(gammas, betas):
        psi = psi * np.exp(-1j * g * zz)             # все RZZ(2 g wn_i wn_j) = exp(-i g wn wn ZZ)
        c, s = np.cos(b), np.sin(b)                  # RX(2b) = [[c, -i s], [-i s, c]]
        u = np.array([[c, -1j * s], [-1j * s, c]])
        for q in range(n):
            t = psi.reshape([2] * n)
            ax = n - 1 - q
            psi = np.moveaxis(np.tensordot(u, t, axes=([1], [ax])), 0, ax).reshape(-1)
    return psi


def build_qaoa(w, gammas, betas, measure=False):
    """Та же схема в Qiskit (для числа гейтов, Aer и настоящего QPU)."""
    from qiskit import QuantumCircuit
    n = len(w)
    wn = np.array(w) / max(w)
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for g, b in zip(gammas, betas):
        for i, j in itertools.combinations(range(n), 2):
            qc.rzz(2 * g * wn[i] * wn[j], i, j)
        for q in range(n):
            qc.rx(2 * b, q)
    if measure:
        qc.measure_all()
    return qc


def expected_cost(params, w, table2, p):
    """Среднее (дисбаланс^2) по состоянию схемы — это минимизирует оптимизатор."""
    probs = np.abs(qaoa_state(w, params[:p], params[p:])) ** 2
    return float(np.dot(probs, table2))


def optimize(w, p_max, seed=1, random_starts=3):
    """Оптимизируем слой за слоем: p стартует с углов p-1. Возвращает список по p."""
    table = imbalance_table(w)
    table2 = table ** 2
    rng = np.random.default_rng(seed)
    results, prev, evals = [], None, 0
    for p in range(1, p_max + 1):
        starts = []
        if prev is not None:                          # тёплый старт: старые слои + нулевой новый
            g, b = prev[:p - 1], prev[p - 1:]
            starts.append(np.concatenate([g, [0.0], b, [0.0]]))
        starts += [rng.uniform(0, np.pi, 2 * p) for _ in range(random_starts)]
        best = None
        for x0 in starts:
            res = minimize(expected_cost, x0, args=(w, table2, p), method="COBYLA",
                           options={"maxiter": 300})
            evals += res.nfev
            if best is None or res.fun < best.fun:
                best = res
        prev = best.x
        results.append(dict(p=p, x=best.x, cost=best.fun, evals=evals))
    return table, results


def sample(w, x, p, shots, seed=1):
    """shots измерений: на Aer, если есть Qiskit, иначе numpy по тем же вероятностям."""
    try:
        from qiskit import transpile
        from qiskit_aer import AerSimulator
        sim = AerSimulator(seed_simulator=seed)
        qc = transpile(build_qaoa(w, x[:p], x[p:], measure=True), sim)
        counts = sim.run(qc, shots=shots).result().get_counts()
        return {int(bits, 2): c for bits, c in counts.items()}, "aer"
    except ImportError:
        probs = np.abs(qaoa_state(w, x[:p], x[p:])) ** 2
        draws = np.random.default_rng(seed).choice(len(probs), size=shots, p=probs / probs.sum())
        idx, cnt = np.unique(draws, return_counts=True)
        return dict(zip(idx.tolist(), cnt.tolist())), "numpy"


def run_qaoa(n, p_max, shots=1000, seed=1, bits=0):
    w = make_weights(n, seed, bits)
    t0 = time.perf_counter()
    table, results = optimize(w, p_max, seed)
    opt_time = time.perf_counter() - t0
    optimum = table.min()
    p_random = float(np.mean(table == optimum))       # шанс угадать оптимум случайно
    rows = []
    for r in results:
        p = r["p"]
        probs = np.abs(qaoa_state(w, r["x"][:p], r["x"][p:])) ** 2
        p_opt = float(probs[table == optimum].sum())  # точная вероятность оптимума за 1 shot
        counts, backend = sample(w, r["x"], p, shots, seed)
        found = min(table[i] for i in counts)
        rows.append(dict(n=n, bits=bits, p=p, shots=shots, optimum=int(optimum), best_in_shots=int(found),
                         p_optimal=round(p_opt, 5), p_random=round(p_random, 5),
                         gain_vs_random=round(p_opt / p_random, 2),
                         mean_cost=round(r["cost"], 2), circuit_evals=r["evals"],
                         rzz_gates=p * n * (n - 1) // 2, sampler=backend,
                         opt_time_s=round(opt_time, 3)))
    return rows


def check():
    """Сверка: numpy-состояние должно совпасть с состоянием схемы Qiskit."""
    from qiskit.quantum_info import Statevector
    w = make_weights(6)
    g, b = [0.37, 0.81], [0.52, 0.19]
    a = qaoa_state(w, g, b)
    q = Statevector(build_qaoa(w, g, b)).data
    diff = float(np.max(np.abs(np.abs(a) ** 2 - np.abs(q) ** 2)))
    print("max |prob_numpy - prob_qiskit| = %.2e  (%s)" % (diff, "OK" if diff < 1e-9 else "MISMATCH"))


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    if sys.argv[1] == "check":
        check()
        return
    if sys.argv[1] in ("sweep", "hard"):
        hard = sys.argv[1] == "hard"            # hard: веса до 2^n (трудный случай)
        out = OUT.replace(".csv", "_hard.csv") if hard else OUT
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", newline="") as f:
            wr = None
            for n in range(4, 13, 2):
                for r in run_qaoa(n, 3, bits=n if hard else 0):
                    if wr is None:
                        wr = csv.DictWriter(f, fieldnames=list(r))
                        wr.writeheader()
                    wr.writerow(r)
                    f.flush()
                    print(",".join(str(v) for v in r.values()), flush=True)
        print("saved to", os.path.normpath(out))
        return
    n, p = int(sys.argv[1]), int(sys.argv[2])
    print("weights:", make_weights(n))
    for r in run_qaoa(n, p):
        print("p=%d  P(optimum per shot)=%.4f  random=%.4f  gain x%.2f  mean cost %.1f  [%s]" % (
            r["p"], r["p_optimal"], r["p_random"], r["gain_vs_random"], r["mean_cost"], r["sampler"]))


if __name__ == "__main__":
    main()
