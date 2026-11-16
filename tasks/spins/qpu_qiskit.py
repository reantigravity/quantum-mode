"""
qpu_qiskit.py — Задача 1, версия QPU: та же система спинов как КВАНТОВАЯ СХЕМА.

Та же модель, что в cpu_omp.c и gpu_cuda.cu:
    H = -J * sum_<i,j> Z_i Z_j  -  h * sum_i X_i,  старт |00...0>,
    шаги Троттера dt, в конце намагниченность <Z>.
    Соседи <i,j>: цепочка (по умолчанию) или решётка шириной width.

Разница в главном:
  CPU/GPU хранят все 2^n амплитуд в памяти и пересчитывают их.
  QPU хранит состояние в n кубитах. Один шаг Троттера = по одному гейту RZZ
  на каждую пару соседей и n гейтов RX. Размер схемы растёт ЛИНЕЙНО по n.
  Зато ответ мы получаем только через измерения (shots), с шумом.

Как гейты Qiskit соответствуют нашему шагу:
  exp(+i J dt Z_i Z_j)  =  RZZ(theta = -2 J dt)    (RZZ(t) = exp(-i t/2 ZZ))
  exp(+i h dt X_q)      =  RX(theta  = -2 h dt)     (RX(t)  = exp(-i t/2 X))

Слои: все RZZ коммутируют между собой, поэтому их можно ставить в любом порядке.
Мы раскладываем пары по слоям так, чтобы в одном слое каждый кубит участвовал
один раз (цепочка: 2 слоя — чётные и нечётные пары; решётка: до 4 слоёв).
Тогда глубина схемы НЕ растёт с n — на реальном QPU это меньше шума.

Режимы:
  exact  — точное состояние схемы (Statevector), без шума. <Z> должен
           совпасть с cpu_omp до ~1e-6 (те же шаги Троттера).
  shots  — как на настоящем QPU: измеряем схему shots раз (симулятор Aer).
           Ошибка ~ 1/sqrt(shots).
  sweep  — серия n=4..20 -> results/spins_qiskit.csv

Запуск (из tasks/spins, в venv с qiskit и qiskit-aer):
    python3 qpu_qiskit.py exact 6 20        # сравни с: ./cpu_omp 6 20 1    -> 0.203697
    python3 qpu_qiskit.py exact 12 10 4     # решётка 3x4: ./cpu_omp 12 10 1 4 -> 0.743058
    python3 qpu_qiskit.py shots 6 20 1000
    python3 qpu_qiskit.py sweep
"""
import csv
import os
import sys
import time

J, H, DT = 1.0, 1.0, 0.05      # те же параметры, что в cpu_omp.c
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "results", "spins_qiskit.csv")


def bonds(n, width=None):
    """Пары соседей: то же правило, что в cpu_omp.c (справа и снизу)."""
    w = width if width and 1 <= width <= n else n
    out = []
    for i in range(n):
        if i % w != w - 1 and i + 1 < n:
            out.append((i, i + 1))
        if i + w < n:
            out.append((i, i + w))
    return out


def layers(pairs):
    """Раскладываем пары по слоям: в слое каждый кубит не больше одного раза."""
    result = []
    for a, b in pairs:
        for layer in result:
            if all(a not in p and b not in p for p in layer):
                layer.append((a, b))
                break
        else:
            result.append([(a, b)])
    return result


def build_circuit(n, steps, width=None, measure=False):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(n)
    lay = layers(bonds(n, width))
    for _ in range(steps):
        for layer in lay:
            for a, b in layer:
                qc.rzz(-2 * J * DT, a, b)
        for q in range(n):
            qc.rx(-2 * H * DT, q)
    if measure:
        qc.measure_all()
    return qc


def mz_exact(n, steps, width=None):
    """<Z> по точному состоянию схемы (без шума, без измерений)."""
    from qiskit.quantum_info import SparsePauliOp, Statevector
    state = Statevector(build_circuit(n, steps, width))
    z_sum = SparsePauliOp.from_sparse_list([("Z", [i], 1.0 / n) for i in range(n)], num_qubits=n)
    return float(state.expectation_value(z_sum).real)


def mz_from_counts(counts, n):
    """Каждый результат измерения — строка битов. Бит 0 -> спин +1, бит 1 -> спин -1."""
    total = sum(counts.values())
    s = 0.0
    for bits, c in counts.items():
        s += c * (n - 2 * bits.count("1")) / n
    return s / total


def run_shots(n, steps, shots, sim, width=None):
    from qiskit import transpile
    qc = transpile(build_circuit(n, steps, width, measure=True), sim)
    t0 = time.perf_counter()
    counts = sim.run(qc, shots=shots).result().get_counts()
    return mz_from_counts(counts, n), time.perf_counter() - t0


def circuit_stats(n, steps, width=None):
    """Размер схемы: число RZZ, RX и глубина (в логических гейтах)."""
    qc = build_circuit(n, steps, width)
    ops = qc.count_ops()
    return ops.get("rzz", 0), ops.get("rx", 0), qc.depth()


def sweep():
    from qiskit_aer import AerSimulator
    sim = AerSimulator()
    steps, shots = 10, 1000
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        # classical_sim_time_s — время КЛАССИЧЕСКОГО симулятора Aer, а не время QPU!
        w.writerow(["n", "steps", "shots", "rzz_gates", "rx_gates", "depth",
                    "mz_exact", "mz_shots", "abs_error", "classical_sim_time_s"])
        for n in range(4, 21, 2):
            rzz, rx, depth = circuit_stats(n, steps)
            exact = mz_exact(n, steps)
            meas, t = run_shots(n, steps, shots, sim)
            row = [n, steps, shots, rzz, rx, depth, "%.6f" % exact, "%.6f" % meas,
                   "%.6f" % abs(meas - exact), "%.4f" % t]
            w.writerow(row)
            f.flush()
            print(",".join(map(str, row)), flush=True)
    print("saved to", os.path.normpath(OUT))


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    mode = sys.argv[1]
    if mode == "sweep":
        sweep()
        return
    n, steps = int(sys.argv[2]), int(sys.argv[3])
    if mode == "exact":
        width = int(sys.argv[4]) if len(sys.argv) > 4 else None
        rzz, rx, depth = circuit_stats(n, steps, width)
        print("circuit: %d qubits, %d RZZ + %d RX gates, depth %d" % (n, rzz, rx, depth))
        print("mz (exact circuit state) = %.6f" % mz_exact(n, steps, width))
    elif mode == "shots":
        from qiskit_aer import AerSimulator
        shots = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
        mz, t = run_shots(n, steps, shots, AerSimulator())
        print("mz (%d shots) = %.6f   classical simulator time %.3f s" % (shots, mz, t))
    else:
        print("unknown mode:", mode)


if __name__ == "__main__":
    main()
