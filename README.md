# Should We Add a QPU?
Evaluating CPU–GPU–QPU nodes with a cost-aware smart scheduler.
Course project, Parallel & Distributed Computing, SDU.

## Structure
- tasks/spins   - task 1: spin chain simulation (CPU OpenMP, GPU CUDA, Qiskit)
- tasks/matmul  - task 2: matrix multiplication (CPU OpenMP, GPU CUDA)
- tasks/qubo    - task 3: scheduling as QUBO (simulated annealing, QAOA)
- qpu_model     - QPU time and cost model
- scheduler     - smart scheduler and trace-driven simulation
- results       - CSV measurements
- figures       - plots
