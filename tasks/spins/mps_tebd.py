"""
mps_tebd.py — Задача 1, СИЛЬНАЯ классическая база: тензорные сети (MPS / TEBD).

Зачем этот файл. cpu_omp.c и gpu_cuda.cu хранят все 2^n амплитуд — это перебор
"в лоб". Но для ОДНОМЕРНОЙ цепочки есть метод гораздо лучше: состояние
записывается как цепочка маленьких тензоров (matrix product state, MPS).
Память и время растут ЛИНЕЙНО по n, а не как 2^n, пока запутанность мала.
Честное сравнение с QPU должно идти против лучшего классического метода,
а не против перебора — поэтому этот файл нужен.

Что считаем — ТО ЖЕ, что cpu_omp.c: H = -J sum Z_i Z_{i+1} - h sum X_i,
старт |00...0>, тот же шаг Троттера (сначала все ZZ, потом все X), <Z> в конце.
Поэтому на малых n ответ должен совпасть с cpu_omp до ~1e-6.

Как устроено (алгоритм TEBD, Vidal 2004):
  - у каждого спина тензор G[i] размера (D_слева, 2, D_справа), между соседями —
    вектор весов L[i] (числа Шмидта). D — "bond dimension": сколько запутанности
    мы храним. В начале D = 1 (нет запутанности).
  - гейт ZZ на паре соседей: склеиваем два тензора, умножаем на фазу, делаем SVD
    и оставляем не больше CHI_MAX самых больших весов. Отброшенное = ошибка.
  - гейт X на одном спине: просто умножаем его тензор на матрицу 2x2.
  Цена шага: O(n * D^3). Запутанность растёт со временем, поэтому D растёт с
  числом шагов — при длинной эволюции метод становится дорогим. Для 2D-решётки
  D растёт экспоненциально с шириной — там MPS не спасает. Это и есть область,
  где у QPU есть шанс.

Запуск (нужен только numpy):
    python3 mps_tebd.py 20 10          # сравни с ./cpu_omp 20 10 8 -> 0.648535
    python3 mps_tebd.py 1000 10        # 1000 спинов — перебору нужно 2^1000 чисел
    python3 mps_tebd.py sweep          # -> results/spins_mps.csv
Вывод: n,steps,chi_max_used,truncation_error,time_s,mz
"""
import os
import sys
import time

import numpy as np

J, H, DT = 1.0, 1.0, 0.05          # те же параметры, что в cpu_omp.c
CHI_MAX = 64                       # предел bond dimension
CUTOFF = 1e-12                     # веса меньше этого отбрасываем
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "results", "spins_mps.csv")


def run(n, steps, chi_max=CHI_MAX):
    """Возвращает (mz, наибольший использованный D, накопленная ошибка отсечения, время)."""
    # состояние |00...0>: все тензоры 1x2x1, спин "вверх" (индекс 0)
    G = [np.zeros((1, 2, 1), dtype=complex) for _ in range(n)]
    for g in G:
        g[0, 0, 0] = 1.0
    L = [np.ones(1) for _ in range(n + 1)]             # L[i] — веса слева от спина i

    z = np.array([1.0, -1.0])
    zz_phase = np.exp(1j * J * DT * np.outer(z, z))    # exp(+i J dt z1 z2), как в cpu_omp
    c, s = np.cos(H * DT), np.sin(H * DT)
    ux = np.array([[c, 1j * s], [1j * s, c]])          # exp(+i h dt X)

    chi_used, trunc = 1, 0.0
    t0 = time.perf_counter()
    for _ in range(steps):
        for parity in (0, 1):                          # чётные пары, потом нечётные
            for i in range(parity, n - 1, 2):
                dl, dr = G[i].shape[0], G[i + 1].shape[2]
                # склеиваем: L[i] G[i] L[i+1] G[i+1] L[i+2]
                theta = np.einsum("a,asb,b,btc,c->astc", L[i], G[i], L[i + 1], G[i + 1], L[i + 2])
                theta = theta * zz_phase[None, :, :, None]
                u, sv, vh = np.linalg.svd(theta.reshape(dl * 2, 2 * dr), full_matrices=False)
                keep = min(chi_max, int(np.sum(sv > CUTOFF)))
                trunc += float(np.sum(sv[keep:] ** 2))
                sv = sv[:keep]
                sv = sv / np.linalg.norm(sv)
                chi_used = max(chi_used, keep)
                # возвращаем в форму G-L-G, убирая внешние веса
                G[i] = (u[:, :keep].reshape(dl, 2, keep)) / L[i][:, None, None]
                G[i + 1] = (vh[:keep, :].reshape(keep, 2, dr)) / L[i + 2][None, None, :]
                L[i + 1] = sv
        for i in range(n):                             # поле X на каждом спине
            G[i] = np.einsum("st,atb->asb", ux, G[i])
    elapsed = time.perf_counter() - t0

    # <Z_i> = sum L[i]^2 |G[i]|^2 L[i+1]^2 z
    mz = 0.0
    for i in range(n):
        p = np.einsum("a,asb,b->s", L[i] ** 2, np.abs(G[i]) ** 2, L[i + 1] ** 2)
        mz += float(np.dot(p, z) / np.sum(p))
    return mz / n, chi_used, trunc, elapsed


def sweep():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write("n,steps,chi_max_used,truncation_error,time_s,mz\n")
        # короткая эволюция (как в остальных замерах) и длинная — запутанность растёт
        for steps in (10, 100, 200):
            for n in (10, 20, 26, 50, 100, 1000):
                if steps > 10 and n > 50:      # длинная эволюция дорогая: D упирается в CHI_MAX
                    continue
                mz, chi, tr, t = run(n, steps)
                row = "%d,%d,%d,%.2e,%.4f,%.6f" % (n, steps, chi, tr, t, mz)
                f.write(row + "\n")
                f.flush()
                print(row, flush=True)
    print("saved to", os.path.normpath(OUT))


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    if sys.argv[1] == "sweep":
        sweep()
        return
    n, steps = int(sys.argv[1]), int(sys.argv[2])
    mz, chi, tr, t = run(n, steps)
    print("%d,%d,%d,%.2e,%.4f,%.6f" % (n, steps, chi, tr, t, mz))


if __name__ == "__main__":
    main()
