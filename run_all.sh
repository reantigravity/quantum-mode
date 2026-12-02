#!/usr/bin/env bash
# run_all.sh — собрать всё и провести все замеры одной командой.
#
# Запуск (в WSL, из корня репозитория, ноутбук на зарядке, тяжёлые программы закрыты):
#     bash run_all.sh            # полный прогон, ~30-40 минут
#     bash run_all.sh --quick    # быстрая проверка, что всё работает, ~3 минуты
#
# Что нужно заранее:
#     gcc, nvcc (CUDA) и g++-13 — уже стоят;
#     Python-пакеты (один раз):
#         python3 -m venv .venv && source .venv/bin/activate
#         pip install numpy scipy matplotlib qiskit qiskit-aer
#     Если qiskit не ставится — не страшно: шаги с Qiskit будут пропущены.
#
# Каждый шаг независим: если один упал, остальные всё равно выполняются.
# В конце печатается список: что прошло (OK), что упало (FAIL), что пропущено (SKIP).
# Весь вывод дублируется в results/run_all.log — его можно прислать целиком.

cd "$(dirname "$0")" || exit 1
ROOT=$(pwd)
QUICK=${1:-}
mkdir -p results figures
LOG="$ROOT/results/run_all.log"
: > "$LOG"
exec > >(tee -a "$LOG") 2>&1

if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; else PY=python3; fi
export OMP_PROC_BIND=true          # потоки не прыгают между ядрами → меньше разброс
CFLAGS="-O3 -march=native -fopenmp"
SUMMARY=()
step() { echo; echo "=================== $1 ==================="; }
ok()   { SUMMARY+=("OK    $1"); }
fail() { SUMMARY+=("FAIL  $1"); }
skip() { SUMMARY+=("SKIP  $1"); echo "skip: $1"; }
has_py() { "$PY" -c "import $1" 2>/dev/null; }

echo "date: $(date)   quick: ${QUICK:-no}   python: $($PY --version 2>&1)"
echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)   threads: $(nproc)"
echo "gcc: $(gcc --version | head -1)   flags: $CFLAGS"

# ------------------------------------------------------------------ Task 1, CPU
step "Task 1 (spins) — CPU build + correctness"
cd "$ROOT/tasks/spins"
if gcc $CFLAGS -o cpu_omp cpu_omp.c -lm; then
    out=$(./cpu_omp 6 20 1); echo "$out   (expect mz 0.203697)"
    case "$out" in *0.203697) ok "spins CPU correctness";; *) fail "spins CPU correctness";; esac
    out=$(./cpu_omp 12 10 2 4); echo "$out   (lattice 3x4, expect mz 0.743058)"
    case "$out" in *0.743058) ok "spins CPU lattice";; *) fail "spins CPU lattice";; esac
    step "Task 1 — CPU benchmark"
    if $PY bench_cpu.py $QUICK; then ok "spins CPU benchmark"; else fail "spins CPU benchmark"; fi
else fail "spins CPU build"; fi

# ------------------------------------------------------------------ Task 1, GPU
step "Task 1 (spins) — GPU"
if command -v nvcc >/dev/null; then
    if nvcc -O2 -ccbin g++-13 -o gpu_cuda gpu_cuda.cu; then
        out=$(./gpu_cuda 6 20); echo "$out   (expect mz 0.203697)"
        case "$out" in *0.203697) ok "spins GPU correctness";; *) fail "spins GPU correctness";; esac
        out=$(./gpu_cuda 12 10 4); echo "$out   (lattice 3x4, expect mz 0.743058)"
        case "$out" in *0.743058) ok "spins GPU lattice";; *) fail "spins GPU lattice";; esac
        if $PY bench_gpu.py $QUICK; then ok "spins GPU benchmark"; else fail "spins GPU benchmark"; fi
    else fail "spins GPU build"; fi
else skip "spins GPU (nvcc not found)"; fi

# ------------------------------------------------------------------ Task 1, MPS baseline
step "Task 1 (spins) — strong classical baseline: MPS / TEBD"
cd "$ROOT/tasks/spins"
if has_py numpy; then
    out=$($PY mps_tebd.py 20 10); echo "$out   (expect mz 0.648535, same as cpu_omp)"
    case "$out" in *0.648535) ok "spins MPS == CPU";; *) fail "spins MPS == CPU";; esac
    if [ -z "$QUICK" ]; then
        $PY mps_tebd.py sweep && ok "spins MPS sweep" || fail "spins MPS sweep"
    else
        $PY mps_tebd.py 1000 10 && ok "spins MPS n=1000" || fail "spins MPS n=1000"
    fi
else skip "spins MPS (numpy not installed)"; fi

# ------------------------------------------------------------------ Task 2
step "Task 2 (matmul) — CPU + GPU"
cd "$ROOT/tasks/matmul"
rm -f mm_gpu
if gcc $CFLAGS -o mm_cpu cpu_omp.c; then
    if command -v nvcc >/dev/null; then
        nvcc -O2 -ccbin g++-13 -o mm_gpu gpu_cuda.cu || fail "matmul GPU build"
    fi
    c1=$(./mm_cpu 256 4 | cut -d, -f5); echo "CPU checksum n=256: $c1   (expect 3.392666e+06)"
    [ "$c1" = "3.392666e+06" ] && ok "matmul CPU correctness" || fail "matmul CPU correctness"
    if [ -x mm_gpu ]; then
        c2=$(./mm_gpu 256 | cut -d, -f5); echo "GPU checksum n=256: $c2"
        [ "$c1" = "$c2" ] && ok "matmul GPU correctness" || fail "matmul GPU correctness (checksum differs)"
    fi
    if $PY bench.py $QUICK; then ok "matmul benchmark"; else fail "matmul benchmark"; fi
else fail "matmul CPU build"; fi

# ------------------------------------------------------------------ Task 3, CPU
step "Task 3 (QUBO) — simulated annealing on CPU"
cd "$ROOT/tasks/qubo"
if gcc $CFLAGS -o anneal anneal_cpu.c -lm; then
    csv="$ROOT/results/qubo_anneal.csv"
    echo "n,restarts,threads,time_s,best_imbalance,lower_bound,restarts_used,bits,hits" > "$csv"
    for n in 8 12 20 50 200 1000; do
        for t in 1 4 16; do
            ./anneal $n 64 $t | tee -a "$csv"
        done
    done
    ok "QUBO annealing"
    if has_py numpy; then
        $PY bench_hard.py $QUICK && ok "QUBO hard instances (annealing)" || fail "QUBO hard instances (annealing)"
    else skip "QUBO hard instances (numpy not installed)"; fi
else fail "QUBO annealing build"; fi

# ------------------------------------------------------------------ Task 3, QAOA
step "Task 3 (QUBO) — QAOA"
if has_py numpy && has_py scipy; then
    if has_py qiskit; then
        $PY qaoa_qiskit.py check && ok "QAOA numpy == Qiskit" || fail "QAOA numpy == Qiskit"
    else skip "QAOA Qiskit cross-check (qiskit not installed)"; fi
    if [ -n "$QUICK" ]; then
        $PY qaoa_qiskit.py 8 2 && ok "QAOA quick run" || fail "QAOA quick run"
    else
        $PY qaoa_qiskit.py sweep && ok "QAOA sweep" || fail "QAOA sweep"
        $PY qaoa_qiskit.py hard && ok "QAOA hard instances" || fail "QAOA hard instances"
    fi
else skip "QAOA (numpy/scipy not installed)"; fi

# ------------------------------------------------------------------ Task 1, quantum circuit
step "Task 1 (spins) — quantum circuit in Qiskit"
cd "$ROOT/tasks/spins"
if has_py qiskit && has_py qiskit_aer; then
    out=$($PY qpu_qiskit.py exact 6 20); echo "$out   (expect mz 0.203697)"
    case "$out" in *0.203697) ok "spins circuit == CPU";; *) fail "spins circuit == CPU";; esac
    out=$($PY qpu_qiskit.py exact 12 10 4); echo "$out   (lattice, expect 0.743058)"
    case "$out" in *0.743058) ok "spins circuit lattice == CPU";; *) fail "spins circuit lattice == CPU";; esac
    if [ -z "$QUICK" ]; then
        $PY qpu_qiskit.py sweep && ok "spins circuit sweep" || fail "spins circuit sweep"
    fi
else skip "spins quantum circuit (qiskit / qiskit-aer not installed)"; fi

# ------------------------------------------------------------------ model, scheduler, plots
cd "$ROOT"
step "Model"
$PY qpu_model/model.py && ok "model" || fail "model"
step "Scheduler simulation"
$PY scheduler/simulate.py && ok "scheduler" || fail "scheduler"
step "Plots"
if has_py matplotlib; then
    $PY scripts/plot_spins.py && ok "plots: spins" || fail "plots: spins"
    if [ -f results/spins_qi.csv ]; then
        $PY scripts/analyze_qi.py && ok "real QPU analysis" || fail "real QPU analysis"
    fi
    $PY scripts/requirements_map.py && ok "plots: requirements map" || fail "plots: requirements map"
else skip "plots (matplotlib not installed)"; fi

step "SUMMARY"
printf '%s\n' "${SUMMARY[@]}"
echo
echo "Log saved to results/run_all.log"
echo "Next: git add results figures && git commit -m 'Benchmark results' && git push"
