# Should We Add a QPU?
Evaluating CPU–GPU–QPU nodes with a cost-aware smart scheduler.
Course project, Parallel & Distributed Computing (CSS416), SDU.

**Research question.** If a node has a CPU, a GPU *and* a QPU, for which tasks and
problem sizes is it worth sending work to the QPU, once all overheads
(data loading, queue, latency, shots, noise, cost) are counted? How does that
boundary move as QPUs improve? A smart scheduler makes this decision per task.

We do **not** try to prove quantum advantage. We measure CPU and GPU for real,
model the QPU from real hardware runs and published data, and find the break-even points.

## Tasks
| # | Task | Why chosen | Expected winner |
|---|------|------------|-----------------|
| 1 | Spin-chain (transverse-field Ising) time evolution | classical cost grows as 2^n, natural for a QPU | QPU beyond some n (if noise allows) |
| 2 | Matrix multiplication | data must be loaded into the QPU | GPU |
| 3 | Task scheduling as QUBO (simulated annealing vs QAOA) | contested; itself a P&D problem | open question |

## Progress (as of 12 Nov 2026)
| Part | Status |
|------|--------|
| Topic, research questions, hypotheses H1–H8 | done |
| Literature review (≈25 papers, gap: no CPU–GPU–QPU break-even model) | done |
| Repository and measurement rules (5 repeats, median, CSV) | done |
| Task 1 — CPU OpenMP simulator, validated against exact solution | **done, measured** |
| Task 1 — GPU CUDA simulator, validated (same ⟨Z⟩ as CPU) | **done**, full benchmark next |
| Task 1 — quantum circuit (Qiskit), `tasks/spins/qpu_qiskit.py` | code written, gate logic checked against CPU result; Qiskit/QPU runs next |
| Task 2 — matmul CPU (OpenMP) + GPU (CUDA), `tasks/matmul/` | code written, CPU checked against NumPy; benchmarks next |
| Task 3 — simulated annealing (OpenMP) + QAOA (Qiskit), `tasks/qubo/` | code written, annealer tested; QAOA runs next |
| QPU time/cost model, `qpu_model/model.py` | code written; CPU part fitted to our data, **QPU parameters are assumptions** until measured |
| Smart scheduler + trace-driven simulation, `scheduler/simulate.py` | code written, runs end-to-end; outputs are **not results yet** (assumed QPU parameters) |
| Real QPU access | IBM Quantum is not available in Kazakhstan; **Quantum Inspire (QuTech) account works** — Tuna-5/9/17 superconducting QPUs |

**Honest status:** only Task 1 on CPU is fully measured. Everything else is code that
is written and tested for correctness, with measurements starting now.

## Task 1 results so far (laptop: i7-11800H 8C/16T, RTX 3050 4 GB)

**Correctness.** For n = 6 the simulator gives ⟨Z⟩ = 0.203697 vs exact 0.204368
(difference 0.0007 = Trotter step error). CPU (any number of threads) and GPU give identical results.

![time vs n](figures/spins_time_vs_n.png)

Simulation time grows ≈4.4× for every 2 extra spins. n = 26 already takes 24–55 s
and 1 GB of memory; n ≈ 40 would need 16 TB. This is the classical baseline the QPU competes with.

![speedup](figures/spins_cpu_speedup.png)

OpenMP speedup is limited by **memory bandwidth**, not by core count: for n = 26 (1 GB state)
16 threads give only 2.3×. For tiny problems (n = 10–14) 16 threads are *slower* than 1 —
thread overhead dominates (Amdahl). Both effects are the same kind of overhead we will
later measure for the QPU (queue, latency).

## Open issues
- On this laptop, single-thread runs for n ≤ 18 are ~3× slower per amplitude than for n ≥ 20
  (reproducible; not seen on another machine). Suspect CPU power management or WSL memory paging.
  n = 18 is excluded from the speedup plot until explained.
- Real QPU runs limited by free-tier quotas → few, carefully planned runs.

## Next steps
1. GPU benchmark (`bench_gpu.py`) → add GPU curve, find CPU/GPU crossover.
2. Qiskit circuit for task 1 → simulator, then Quantum Inspire Tuna hardware (time, queue, noise).
3. Task 2 (matmul CPU/GPU) and task 3 (annealing vs QAOA).
4. QPU time/cost model → smart scheduler, trace-driven simulation, break-even map.

## How to reproduce (task 1)
```bash
cd tasks/spins
gcc -O2 -fopenmp -o cpu_omp cpu_omp.c -lm
python3 check_exact.py        # correctness check
python3 bench_cpu.py          # -> results/spins_cpu.csv
nvcc -O2 -ccbin g++-13 -o gpu_cuda gpu_cuda.cu
python3 bench_gpu.py          # -> results/spins_gpu.csv
cd ../.. && python3 scripts/plot_spins.py   # -> figures/
```

## Structure
- tasks/spins   - task 1: spin chain simulation (CPU OpenMP, GPU CUDA, Qiskit)
- tasks/matmul  - task 2: matrix multiplication (CPU OpenMP, GPU CUDA)
- tasks/qubo    - task 3: scheduling as QUBO (simulated annealing, QAOA)
- qpu_model     - QPU time and cost model
- scheduler     - smart scheduler and trace-driven simulation
- results       - CSV measurements
- figures       - plots
