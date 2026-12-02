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

## Progress (as of 2 Dec 2026)
| Part | Status |
|------|--------|
| Topic, research questions, literature review | done |
| Task 1 — CPU OpenMP (chain + 2D lattice), validated against exact solution | **measured** (chain, n = 10–26) |
| Task 1 — GPU CUDA, same ⟨Z⟩ as CPU | **measured** (n = 10–27) |
| Task 1 — MPS/TEBD strong classical baseline | **measured** (n up to 1000; 10, 100, 200 steps) |
| Task 1 — quantum circuit in Qiskit (`qpu_qiskit.py`) | **measured** on the Aer simulator; matches CPU exactly |
| Task 1 — **real QPU**, Quantum Inspire Tuna-17 (`run_quantum_inspire.py`) | **measured**: n = 5, 0–4 Trotter steps, two fixed qubit layouts |
| Task 2 — matmul CPU + GPU | **measured** (N = 256–2048) |
| Task 3 — annealing (CPU) + QAOA | **measured**, easy and hard instances (weights up to 2^n) |
| QPU time/cost model (`qpu_model/model.py`) | CPU and GPU fitted to our data (CPU error 0.5–7.8%); QPU parameters: measured point from Tuna-17 + assumed scenarios |
| Requirements map (`scripts/requirements_map.py`) | with measured Tuna-17 points |
| Scheduler simulation (`scheduler/simulate.py`) | runs end-to-end; QPU numbers still a **method demo** |

`bash run_all.sh` reproduces all classical results; real-QPU runs are done separately (queue times vary).

## Real QPU results (Quantum Inspire Tuna-17, 2 Dec 2026)
![decay](figures/qi_decay.png)

Signal kept = ⟨Z⟩ measured / ⟨Z⟩ exact, for the same 5-spin circuit with 0–4 Trotter steps
on two fixed sets of physical qubits. Fit r = R·(1−e)^N over N two-qubit (CZ) gates
(`scripts/analyze_qi.py`, `results/qi_fit.json`):

| Physical qubits | Readout factor R | Loss per CZ gate e |
|---|---|---|
| 1,4,7,10,13 | 0.91 | 1.2% ± 0.3% |
| 1,0,2,5,3 | 0.95 | 2.8% ± 0.3% |

- **Qubit choice matters as much as circuit size:** two regions of the same chip differ by 2.3× in
  error per gate. Without a fixed layout the transpiler picks different qubits for different circuits,
  which produced an apparent outlier in our first series (grey points).
- **The chip drifts within hours:** the same circuit on the same qubits gave noticeably different
  results 1–2 hours apart (recalibration). Every run is time-stamped.
- **Overhead per job (submit → answer): median 133 s, range 34–1328 s** over 16 runs, while the
  circuit itself runs in well under a second. A cloud QPU is dominated by queue and network.
- Tuna-5 and Tuna-9 were **offline** during our session: availability is a real factor too.
- Emulator check: the same circuit on the QX emulator gives ⟨Z⟩ = 0.982 vs exact 0.980.

## QPU requirements map
![requirements map](figures/requirements_map.png)

Below a solid line the QPU beats our best measured classical device (CPU or GPU) for that problem
size, at the same target accuracy (ε = 0.01). **Red** = measured by us on Tuna-17 (error bars: fit
uncertainty and the full range of job times). **Green dashed** = gate errors published by vendors
(their queue/latency is unknown to us, so they are drawn as vertical lines).

## Best published QPUs vs the QPU we could access

Classical simulation can no longer keep up with the best real QPUs on specific tasks. Google reports
that its Quantum Echoes algorithm on the 105-qubit Willow chip ran 13,000× faster than the best
classical algorithm on one of the world's fastest supercomputers (Nature, Oct 2025). Quantinuum and
Sandia report in Nature that the 98-qubit Helios operates beyond the capabilities of classical
simulation. The free QPU available to us is far from this level. Our model places each machine:

| Machine | Qubits | 2-qubit gate error | Source | In our model (task 1) |
|---|---|---|---|---|
| Quantinuum Helios | 98, all-to-all | 0.079% | [Quantinuum](https://quantinuum.com/blog/introducing-helios-the-most-accurate-quantum-computer-in-the-world), [Nature paper / Sandia](https://newsreleases.sandia.gov/?p=116786) | **wins** from n = 28 (if job overhead < ~95 s) and for n ≥ 30 |
| IBM Heron r3 (ibm_boston) | 156 | 0.215% (error per layered gate, 100 qubits) | [IBM](https://quantum.cloud.ibm.com/announcements/en/product-updates/2026-01-05-nighthawk) | **wins** from n = 28 (if overhead < ~50 s) and for n ≥ 30 |
| IQM Garnet | 20 | 0.6% | [Scaleway](https://www.scaleway.com/en/docs/quantum-computing/additional-content/iqm-qpus/) | wins only for n ≥ 30, where our laptop runs out of memory — but Garnet has only 20 qubits |
| IQM Emerald | 54 | 1.14% | [Scaleway](https://www.scaleway.com/en/docs/quantum-computing/additional-content/iqm-qpus/) | never |
| **Tuna-17 (measured by us)** | 17 | **1.2–2.8%** (effective, per CZ) | this repo, `results/qi_fit.json` | never |

**Answer to our question:** a QPU pays off once its two-qubit gate error is below roughly 0.3%.
The best machines (Helios, Heron r3) are already past this boundary; the QPU freely available to us
is 4–10× short of it.

Caveats: (1) vendor numbers are their own published benchmarks, not our measurements; (2) "wins for
n ≥ 30" means *our laptop* cannot run the state vector at all — a supercomputer can simulate ~45 qubits
([Häner & Steiger, SC17](https://arxiv.org/pdf/1704.01127)); (3) for the 1D chain at short times
MPS is a much stronger classical method (see Limitations), so the QPU window is real only for harder
cases such as long evolution or 2D lattices.

## Task 1 results so far (laptop: i7-11800H 8C/16T, RTX 3050 4 GB)

**Correctness.** For n = 6 the simulator gives ⟨Z⟩ = 0.203697 vs exact 0.204368
(difference 0.0007 = Trotter step error). CPU (any number of threads) and GPU give identical results.

![time vs n](figures/spins_time_vs_n.png)

Simulation time grows ≈4.5× for every 2 extra spins. n = 26 takes 25 s on 16 threads (65 s on one)
and 1 GB of memory; n ≈ 40 would need 16 TB. The GPU is 5.4× faster than the best CPU run at n = 26
(4.7 s including copies). This is the classical baseline the QPU competes with.

![speedup](figures/spins_cpu_speedup.png)

OpenMP speedup is limited by **memory bandwidth**, not by core count: for n = 26 (1 GB state)
16 threads give only 2.6×. For tiny problems (n = 10–12) more than 4 threads makes it slower —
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
