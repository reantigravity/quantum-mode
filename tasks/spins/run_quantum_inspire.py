"""
run_quantum_inspire.py — запуск задачи 1 на НАСТОЯЩЕМ квантовом компьютере
(Quantum Inspire, QuTech: Tuna-5 / Tuna-9 / Tuna-17) и запись результата.

Что делает:
  1. строит ту же схему, что qpu_qiskit.py (те же гейты RZZ и RX);
  2. переводит её в гейты, которые умеет выбранная машина (transpile);
  3. отправляет задание, ждёт ответ и замеряет полное время ожидания;
  4. считает <Z> из результатов измерений и сравнивает с точным ответом;
  5. дописывает строку в results/spins_qi.csv и сохраняет сырой ответ.
Эта строка — измеренная точка QPU для нашей карты требований.

ВНИМАНИЕ: файл написан по документации плагина qiskit-quantuminspire и ещё
НИ РАЗУ не запускался. Сначала проверьте его на эмуляторе (шаг 3 ниже).

Подготовка (один раз, в том же venv):
    pip install qiskit qiskit-quantuminspire
    qi login            # откроется браузер, войдите в свой аккаунт Quantum Inspire
  Вход хранится на вашем компьютере, вне репозитория. Никаких токенов в коде,
  в git и в чате.

Запуск (из tasks/spins):
    python3 run_quantum_inspire.py list                      # 1. какие машины есть
    python3 run_quantum_inspire.py dry "Tuna-5" 5 2          # 2. без отправки: размер схемы после transpile
    python3 run_quantum_inspire.py run "QX emulator" 5 2     # 3. проверка на эмуляторе (бесплатно, без шума)
    python3 run_quantum_inspire.py run "Tuna-5" 5 2 2000     # 4. настоящий QPU: n=5, 2 шага, 2000 shots
    python3 run_quantum_inspire.py run "Tuna-17" 5 2 2000 3,4,5,6,7   # 5. то же на ЗАДАННЫХ кубитах чипа
  Последний аргумент — физические кубиты (по одному на каждый спин). Без него
  Qiskit выбирает кубиты сам, и для разного числа шагов может выбрать разные.
  Имена машин берите ТОЧНО как их печатает команда list.

Советы:
  - Начинайте с малого числа шагов (2-4). Каждый шаг — это новые двухкубитные
    гейты и новый шум; на 10 шагах сигнал может утонуть.
  - n не больше числа кубитов машины (5, 9, 17).
  - wall_s — полное время от отправки до ответа: очередь + выполнение + сеть.
    Запишите отдельно, сколько показывает сайт Quantum Inspire для самого
    выполнения, если он это показывает.
"""
import csv
import datetime
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mps_tebd      # noqa: E402  точный ответ для сравнения (numpy)
import qpu_qiskit    # noqa: E402  та же схема, что в остальных версиях

RES = os.path.join(HERE, "..", "..", "results")
OUT = os.path.join(RES, "spins_qi.csv")
RAW = os.path.join(RES, "qi_raw")
FAIL = os.path.join(RES, "spins_qi_failures.csv")   # таймауты и выключенные машины — тоже данные
TIMEOUT_S = 3600                                     # сколько ждать ответ (по умолчанию плагин ждёт ~1 мин)
FIELDS = ["time_utc", "backend", "n", "steps", "shots", "depth_logical", "depth_transpiled",
          "two_qubit_gates_transpiled", "wall_s", "mz_measured", "mz_exact", "abs_error", "layout"]


def provider():
    try:
        from qiskit_quantuminspire.qi_provider import QIProvider
    except ImportError:
        sys.exit("Не установлен плагин: pip install qiskit-quantuminspire")
    try:
        return QIProvider()
    except Exception as e:                                  # чаще всего — не выполнен вход
        sys.exit("Не удалось подключиться (%s). Выполните: qi login" % e)


def two_qubit_count(circ):
    return sum(1 for inst in circ.data if len(inst.qubits) == 2)


def prepare(backend, n, steps, layout=None):
    """layout: список физических кубитов для логических 0..n-1 (None — выбирает Qiskit).
    Фиксированный layout нужен, чтобы сравнивать разное число шагов на ОДНИХ И ТЕХ ЖЕ
    кубитах: у каждого кубита своя ошибка, и иначе меняются сразу две вещи."""
    from qiskit import transpile
    logical = qpu_qiskit.build_circuit(n, steps, measure=True)
    compiled = transpile(logical, backend, optimization_level=2, initial_layout=layout,
                         seed_transpiler=1)
    return logical, compiled


def physical_qubits(compiled, n):
    """Какие физические кубиты чипа реально использованы для логических 0..n-1."""
    try:
        return list(compiled.layout.final_index_layout())[:n]
    except Exception:
        return []


def parse_layout(text):
    return [int(x) for x in text.split(",")] if text else None


def append_row(row):
    """Дописывает строку; если файл в старом формате (без layout), переписывает заголовок."""
    os.makedirs(RES, exist_ok=True)
    rows = []
    if os.path.exists(OUT):
        with open(OUT) as f:
            rows = list(csv.DictReader(f))
    rows.append(row)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def counts_to_mz(counts, n):
    """Строки битов -> <Z>. Пробелы между регистрами убираем."""
    clean = {}
    for bits, c in counts.items():
        key = bits.replace(" ", "")[-n:]
        clean[key] = clean.get(key, 0) + c
    return qpu_qiskit.mz_from_counts(clean, n)


def log_failure(name, n, steps, shots, wall, err):
    os.makedirs(RES, exist_ok=True)
    new = not os.path.exists(FAIL)
    with open(FAIL, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time_utc", "backend", "n", "steps", "shots", "wall_s", "error"])
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        w.writerow([stamp, name, n, steps, shots, "%.1f" % wall, "%s: %s" % (type(err).__name__, err)])


def cmd_list():
    for b in provider().backends():
        try:
            print("%-20s qubits: %s" % (b.name, b.num_qubits))
        except Exception:
            print(b.name)


def cmd_dry(name, n, steps, layout=None):
    backend = provider().get_backend(name)
    logical, compiled = prepare(backend, n, steps, layout)
    print("backend:", backend.name)
    print("physical qubits used:", ",".join(map(str, physical_qubits(compiled, n))))
    print("logical circuit:    depth %d, two-qubit gates %d" % (logical.depth(), two_qubit_count(logical)))
    print("after transpile:    depth %d, two-qubit gates %d" % (compiled.depth(), two_qubit_count(compiled)))
    print("gates used:", dict(compiled.count_ops()))


def cmd_run(name, n, steps, shots, layout=None):
    backend = provider().get_backend(name)
    logical, compiled = prepare(backend, n, steps, layout)
    used = ",".join(map(str, physical_qubits(compiled, n)))
    exact = mps_tebd.run(n, steps)[0]
    print("backend %s: n=%d steps=%d shots=%d" % (backend.name, n, steps, shots))
    print("after transpile: depth %d, two-qubit gates %d" % (compiled.depth(), two_qubit_count(compiled)))
    print("physical qubits used:", used)
    print("submitting... (ожидание может занять от секунд до часов — зависит от очереди)")

    t0 = time.time()
    try:
        job = backend.run(compiled, shots=shots)
        result = job.result(timeout=TIMEOUT_S)              # ждём ответ, до TIMEOUT_S секунд
    except Exception as e:                                  # машина выключена или ответ не пришёл
        wall = time.time() - t0
        log_failure(backend.name, n, steps, shots, wall, e)
        print("\nFAILED after %.1f s: %s" % (wall, e))
        print("recorded in", os.path.normpath(FAIL), "— just run the same command again")
        return
    wall = time.time() - t0

    counts = result.get_counts()
    if isinstance(counts, list):
        counts = counts[0]
    mz = counts_to_mz(counts, n)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    row = dict(time_utc=stamp, backend=backend.name, n=n, steps=steps, shots=shots,
               depth_logical=logical.depth(), depth_transpiled=compiled.depth(),
               two_qubit_gates_transpiled=two_qubit_count(compiled), wall_s="%.2f" % wall,
               mz_measured="%.6f" % mz, mz_exact="%.6f" % exact, abs_error="%.6f" % abs(mz - exact),
               layout=used)

    os.makedirs(RAW, exist_ok=True)
    append_row(row)
    raw_path = os.path.join(RAW, "%s_%s_n%d_s%d.json" % (stamp.replace(":", ""), backend.name.replace(" ", "_"), n, steps))
    try:                                                    # сырой ответ — на случай, если там есть времена
        raw = result.to_dict()
    except Exception:
        raw = {"counts": counts}
    with open(raw_path, "w") as f:
        json.dump(raw, f, default=str, indent=1)

    print("\nmz measured = %.6f   exact = %.6f   error = %.6f" % (mz, exact, abs(mz - exact)))
    print("wall time (queue + run + network) = %.1f s" % wall)
    print("saved: %s\n       %s" % (os.path.normpath(OUT), os.path.normpath(raw_path)))


def main():
    a = sys.argv[1:]
    if not a:
        print(__doc__)
    elif a[0] == "list":
        cmd_list()
    elif a[0] == "dry" and len(a) >= 4:
        cmd_dry(a[1], int(a[2]), int(a[3]), parse_layout(a[4]) if len(a) > 4 else None)
    elif a[0] == "run" and len(a) >= 4:
        cmd_run(a[1], int(a[2]), int(a[3]), int(a[4]) if len(a) > 4 else 2000,
                parse_layout(a[5]) if len(a) > 5 else None)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
