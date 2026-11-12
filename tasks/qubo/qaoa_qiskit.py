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
  4. Углы gamma, beta подбирает КЛАССИЧЕСКИЙ оптимизатор (COBYLA), гоняя схему
     много раз — это гибридный цикл CPU <-> QPU, именно его накладные
     расходы (очередь, задержка на каждую итерацию) важны для нашего проекта.
  5. Измеряем схему shots раз, берём лучшее найденное разбиение.

Почему это "спорная" задача: схема требует n(n-1)/2 RZZ-гейтов на слой
(все пары), на реальном QPU это глубокая шумная схема, а отжиг на CPU
уже находит оптимум за миллисекунды. Проверяем гипотезу H3.

Запуск (venv с qiskit, qiskit-aer, scipy):
    python3 qaoa_qiskit.py 8 2          # n=8 задач, p=2 слоя
    python3 qaoa_qiskit.py sweep        # n=4..12, p=1..3 -> results/qubo_qaoa.csv
"""
import csv
import itertools
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "results", "qubo_qaoa.csv")
MASK = (1 << 64) - 1


def make_weights(n, seed=1):
    """Те же длительности, что make_weights() в anneal_cpu.c (xorshift64)."""
    s = (seed * 2654435761 + 1) & MASK
    w = []
    for _ in range(n):
        s ^= (s << 13) & MASK
        s ^= s >> 7
        s ^= (s << 17) & MASK
        w.append(1 + s % 100)
    return w


def imbalance_table(w):
    """|sum w_i s_i| для всех 2^n разбиений. Индекс: бит q = кубит q (как в Qiskit)."""
    n = len(w)
    idx = np.arange(2 ** n)
    total = np.zeros(2 ** n)
    for q in range(n):
        s = 1 - 2 * ((idx >> q) & 1)          # бит 0 -> +1 (машина A), 1 -> -1 (B)
        total += w[q] * s
    return np.abs(total)


def build_qaoa(w, gammas, betas, measure=False):
    n = len(w)
    wn = np.array(w) / max(w)                 # нормируем, чтобы углы были порядка 1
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


def expected_cost(params, w, table, p):
    """Среднее (дисбаланс^2) по состоянию схемы — это и минимизирует оптимизатор."""
    probs = Statevector(build_qaoa(w, params[:p], params[p:])).probabilities()
    return float(np.dot(probs, table ** 2))


def run_qaoa(n, p, shots=1000, seed=1, starts=4):
    w = make_weights(n, seed)
    table = imbalance_table(w)
    optimum = table.min()
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    best_res, evals = None, 0
    for _ in range(starts):                   # несколько стартов: оптимизатор застревает
        x0 = rng.uniform(0, np.pi, 2 * p)
        res = minimize(expected_cost, x0, args=(w, table, p), method="COBYLA",
                       options={"maxiter": 200})
        evals += res.nfev
        if best_res is None or res.fun < best_res.fun:
            best_res = res
    opt_time = time.perf_counter() - t0

    sim = AerSimulator()
    qc = transpile(build_qaoa(w, best_res.x[:p], best_res.x[p:], measure=True), sim)
    counts = sim.run(qc, shots=shots).result().get_counts()
    found = min(table[int(bits, 2)] for bits in counts)
    p_opt = sum(c for bits, c in counts.items() if table[int(bits, 2)] == optimum) / shots
    p_random = float(np.mean(table == optimum))   # шанс угадать оптимум случайно
    rzz = build_qaoa(w, best_res.x[:p], best_res.x[p:]).count_ops().get("rzz", 0)
    return dict(n=n, p=p, shots=shots, optimum=int(optimum), qaoa_best=int(found),
                p_optimal=p_opt, p_random=p_random, circuit_evals=evals,
                rzz_gates=rzz, opt_time_s=opt_time)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    if sys.argv[1] == "sweep":
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, "w", newline="") as f:
            wr = None
            for n in range(4, 13, 2):
                for p in (1, 2, 3):
                    r = run_qaoa(n, p)
                    if wr is None:
                        wr = csv.DictWriter(f, fieldnames=list(r))
                        wr.writeheader()
                    wr.writerow(r)
                    f.flush()
                    print(r, flush=True)
        print("saved to", os.path.normpath(OUT))
        return
    n, p = int(sys.argv[1]), int(sys.argv[2])
    print("weights:", make_weights(n))
    r = run_qaoa(n, p)
    for k, v in r.items():
        print("%-14s %s" % (k, v))


if __name__ == "__main__":
    main()
