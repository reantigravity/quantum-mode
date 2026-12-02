# Should We Add a QPU?
Evaluating CPU–GPU–QPU nodes with a cost-aware smart scheduler.
Course project, Parallel & Distributed Computing (CSS416), SDU.

**Research question.** If a node has a CPU, a GPU *and* a QPU, for which tasks and
problem sizes is it worth sending work to the QPU, once all overheads
(data loading, queue, latency, shots, noise, cost) are counted? A smart scheduler
makes this decision per task.

**Main result we aim for: a QPU requirements map.** We cannot measure a future QPU,
so we do not claim "a QPU pays off for n > N". We turn the question around:
*how good must a QPU be* (gate error, latency + queue) to beat our measured CPU and GPU
at the same accuracy? Today's machines are then placed on that map.

We do **not** try to prove quantum advantage. CPU and GPU are measured for real;
the QPU is a model whose parameters are assumptions until we measure them on hardware.

## Tasks
| # | Task | Why chosen | Expected winner |
|---|------|------------|-----------------|
| 1 | Spin-chain (transverse-field Ising) time evolution | classical cost grows as 2^n, natural for a QPU | QPU beyond some n (if noise allows) |
| 2 | Matrix multiplication | data must be loaded into the QPU | GPU |
| 3 | Task scheduling as QUBO (simulated annealing vs QAOA) | contested; itself a P&D problem | open question |

## Progress (as of 16 Nov 2026)
| Part | Status |
|------|--------|
| Topic, research questions, literature review | done |
| Task 1 — CPU OpenMP simulator (chain + 2D lattice), validated against exact solution | **measured** (chain) |
| Task 1 — GPU CUDA simulator, validated (same ⟨Z⟩ as CPU) | code validated; full benchmark not run yet |
| Task 1 — quantum circuit, `tasks/spins/qpu_qiskit.py` | written; gate logic checked against CPU; not yet run in Qiskit or on a QPU |
| Task 2 — matmul CPU + GPU, `tasks/matmul/` | written; CPU checked against NumPy; GPU not compiled yet |
| Task 1 — MPS/TEBD strong classical baseline, `tasks/spins/mps_tebd.py` | written; matches the state-vector code on small n |
| Task 3 — annealing (CPU) + QAOA, `tasks/qubo/` | measured on easy weights (1..100: trivially solved); **hard weights (up to 2^n) added** — `bench_hard.py` and `qaoa_qiskit.py hard` |
| QPU time/cost model, `qpu_model/model.py` | CPU part fitted to our data (10–25% error); **QPU parameters are assumptions** |
| Requirements map, `scripts/requirements_map.py` | runs on measured CPU data; GPU and a measured QPU point still missing |
| Scheduler simulation, `scheduler/simulate.py` | runs end-to-end; numbers are a **method demo, not a result** |
| Real QPU access | IBM Quantum is not available in Kazakhstan; Quantum Inspire account works (Tuna-5/9/17) |

**Honest status:** only Task 1 on CPU is fully measured. `bash run_all.sh` runs everything else.

## QPU requirements map (preliminary)
![requirements map](figures/requirements_map.png)

Below a line the QPU beats the best classical device for that problem size, at the same
target accuracy (ε = 0.01). Crosses are our *assumed* scenarios, not measurements.
Preliminary reading, CPU data only: at today's typical gate error (~10⁻²) the QPU does not
win for any size; it needs roughly 3·10⁻³ or better, and then only for n ≳ 28.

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

## Limitations (read before trusting any number)
- **State-vector simulation is a brute-force classical baseline.** `tasks/spins/mps_tebd.py`
  (tensor networks, MPS/TEBD) reproduces our CPU result to 6 digits (n = 20, 26) with bond
  dimension 7 and handles n = 1000 for the same 10 steps. So for the 1D chain at short times
  the QPU cannot win at any size, and the map above (drawn against the 2^n baseline) overstates
  its chances. MPS stops working when entanglement grows: at 200 steps (t = 10/J) bond dimension
  64 is not enough (truncation error 2.5e-2, wrong ⟨Z⟩). The regimes worth studying are therefore
  long evolution and the 2D lattice (`width` argument) — where the QPU circuit is also much deeper.
- **Short evolution.** 10 Trotter steps of 0.05 is t = 0.5/J; interesting dynamics need 10× more
  steps, which multiplies QPU gate count and noise by 10.
- **QPU noise model is crude:** shots scale as 1/(ε²F²) with F = (1−e2)^(two-qubit gates). No
  readout error, decoherence, or qubit connectivity for task 1.
- **CPU and GPU codes are straightforward, not state of the art** (no cache blocking / gate fusion,
  no BLAS). Stronger baselines would move the lines against the QPU.
- **Scheduler:** arrival mix, model-error spread (15%) and the cost weight are assumptions;
  the sensitivity table shows how the QPU share changes with the task mix.
- **One machine**, WSL2. Single-thread runs for n ≤ 18 are ~3× slower per amplitude than for
  n ≥ 20 on this laptop — unexplained; n = 18 is excluded from the speedup plot.
- The "16 threads are slower for tiny problems" effect has a large run-to-run spread
  (median 0.073 s, min 0.006 s at n = 10): report it with min–max, not as a single factor.

## How to run everything
```bash
python3 -m venv .venv && source .venv/bin/activate          # once
pip install numpy scipy matplotlib qiskit qiskit-aer        # once
bash run_all.sh --quick     # ~3 min: checks that every part builds and gives the right answer
bash run_all.sh             # ~30-40 min: all benchmarks -> results/*.csv, figures/*.png
```
Each step checks a known answer (⟨Z⟩ = 0.203697 for n = 6; lattice 3×4 → 0.743058; matmul
checksum) and prints OK / FAIL / SKIP at the end. The full log is saved to `results/run_all.log`.

## Structure
- tasks/spins   - task 1: spin system simulation (CPU OpenMP, GPU CUDA, quantum circuit)
- tasks/matmul  - task 2: matrix multiplication (CPU OpenMP, GPU CUDA)
- tasks/qubo    - task 3: scheduling as QUBO (simulated annealing, QAOA)
- qpu_model     - time and cost model for CPU, GPU, QPU
- scheduler     - smart scheduler and trace-driven simulation
- scripts       - plots, including the requirements map
- results       - CSV measurements
- figures       - plots
