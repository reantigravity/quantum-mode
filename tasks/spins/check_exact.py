"""
check_exact.py — проверка правильности cpu_omp на маленькой цепочке.

Строит матрицу гамильтониана целиком (так можно только для маленьких n),
считает точную эволюцию и сравнивает намагниченность с результатом cpu_omp.
Небольшая разница (около 0.001) нормальна: это ошибка шага по времени (Троттер).

Запуск (из папки tasks/spins, после сборки cpu_omp):
    python3 check_exact.py
Нужны numpy и scipy:  pip install numpy scipy
"""
import os
import subprocess

import numpy as np
from scipy.linalg import expm

N, STEPS = 6, 20
J, H, DT = 1.0, 1.0, 0.05      # те же параметры, что в cpu_omp.c

X = np.array([[0, 1], [1, 0]])
Z = np.diag([1, -1])
I2 = np.eye(2)


def op(single, site):
    """Оператор single на кубите site (кубит k = бит k индекса, как в cpu_omp.c)."""
    m = np.array([[1.0]])
    for k in range(N):
        m = np.kron(single if k == site else I2, m)
    return m


ham = -J * sum(op(Z, i) @ op(Z, i + 1) for i in range(N - 1)) - H * sum(op(X, i) for i in range(N))
psi = np.zeros(2 ** N, dtype=complex)
psi[0] = 1.0
psi = expm(-1j * ham * DT * STEPS) @ psi
mz_exact = np.real(psi.conj() @ sum(op(Z, i) for i in range(N)) @ psi) / N

here = os.path.dirname(os.path.abspath(__file__))
out = subprocess.run([os.path.join(here, "cpu_omp"), str(N), str(STEPS), "1"],
                     capture_output=True, text=True, check=True).stdout.strip()
mz_cpu = float(out.split(",")[-1])

print("exact   <Z> = %.6f" % mz_exact)
print("cpu_omp <Z> = %.6f" % mz_cpu)
print("difference  = %.6f  (%s)" % (abs(mz_exact - mz_cpu),
                                     "OK" if abs(mz_exact - mz_cpu) < 0.01 else "CHECK THE CODE"))
