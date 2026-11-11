"""
qpu_qiskit.py — Задача 1, версия QPU: та же цепочка спинов как КВАНТОВАЯ СХЕМА.

Та же модель, что в cpu_omp.c и gpu_cuda.cu:
    H = -J * sum_i Z_i Z_{i+1}  -  h * sum_i X_i,  старт |00...0>,
    шаги Троттера dt, в конце намагниченность <Z>.

Разница в главном:
  CPU/GPU хранят все 2^n амплитуд в памяти и пересчитывают их.
  QPU хранит состояние в n кубитах. Один шаг Троттера = n-1 гейтов RZZ
  и n гейтов RX. Размер схемы растёт ЛИНЕЙНО по n, а не как 2^n.
  Зато ответ мы получаем только через измерения (shots), с шумом.

Как гейты Qiskit соответствуют нашему шагу:
  exp(+i J dt Z_i Z_j)  =  RZZ(theta = -2 J dt)    (RZZ(t) = exp(-i t/2 ZZ))
  exp(+i h dt X_q)      =  RX(theta  = -2 h dt)     (RX(t)  = exp(-i t/2 X))

Режимы:
  exact  — точное состояние схемы (Statevector), без шума. <Z> должен
           совпасть с cpu_omp до ~1e-6 (те же шаги Троттера).
  shots  — как на настоящем QPU: измеряем схему shots раз (симулятор Aer),
           <Z> считаем по результатам. Ошибка ~ 1/sqrt(shots).

Запуск (из tasks/spins, в venv с qiskit и qiskit-aer):
    python3 qpu_qiskit.py exact 6 20      # сравни с: ./cpu_omp 6 20 1  -> 0.203697
    python3 qpu_qiskit.py shots 6 20 1000
    python3 qpu_qiskit.py sweep           # серия n=4..20 -> results/spins_qiskit.csv
"""
import csv
import os
import sys
import time

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer import AerSimulator

J, H, DT = 1.0, 1.0, 0.05      # те же параметры, что в cpu_omp.c
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "results", "spins_qiskit.csv")


def build_circuit(n, steps, measure=False):
    """Схема Троттера: steps раз (RZZ на соседях, потом RX на каждом кубите)."""
    qc = QuantumCircuit(n)
    for _ in range(steps):
        for i in range(n - 1):
            qc.rzz(-2 * J * DT, i, i + 1)
        for q in range(n):
            qc.rx(-2 * H * DT, q)
    if measure:
        qc.measure_all()
    return qc


def mz_exact(n, steps):
    """<Z> по точному состоянию схемы (без шума, без измерений)."""
    state = Statevector(build_circuit(n, steps))
    z_sum = SparsePauliOp.from_sparse_list([("Z", [i], 1.0 / n) for i in range(n)], num_qubits=n)
    return float(state.expectation_value(z_sum).real)


def mz_from_counts(counts, n):
    """Каждый результат измерения — строка битов. Бит 0 -> спин +1, бит 1 -> спин -1."""
    total = sum(counts.values())
    s = 0.0
    for bits, c in counts.items():
        ones = bits.count("1")
        s += c * (n - 2 * ones) / n
    return s / total


def run_shots(n, steps, shots, sim):
    qc = transpile(build_circuit(n, steps, measure=True), sim)
    t0 = time.perf_counter()
    counts = sim.run(qc, shots=shots).result().get_counts()
    elapsed = time.perf_counter() - t0
    return mz_from_counts(counts, n), elapsed


def circuit_stats(n, steps):
    """Размер схемы: число гейтов и глубина. Растёт линейно по n и steps."""
    qc = build_circuit(n, steps)
    ops = qc.count_ops()
    return ops.get("rzz", 0), ops.get("rx", 0), qc.depth()


def sweep():
    sim = AerSimulator()
    steps, shots = 10, 1000
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "steps", "shots", "rzz_gates", "rx_gates", "depth",
                    "mz_exact", "mz_shots", "abs_error", "sim_time_s"])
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
    rzz, rx, depth = circuit_stats(n, steps)
    print("circuit: %d qubits, %d RZZ + %d RX gates, depth %d" % (n, rzz, rx, depth))
    if mode == "exact":
        print("mz (exact circuit state) = %.6f" % mz_exact(n, steps))
    elif mode == "shots":
        shots = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
        mz, t = run_shots(n, steps, shots, AerSimulator())
        print("mz (%d shots) = %.6f   time %.3f s" % (shots, mz, t))
    else:
        print("unknown mode:", mode)


if __name__ == "__main__":
    main()
