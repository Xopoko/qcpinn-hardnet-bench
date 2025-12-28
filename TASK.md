YOU = autonomous coding agent at the "research engineer" level.
YOUR GOAL: in a single repository, implement (or carefully vendor/adapt) and
reproducibly test two approaches:
1) DAE-HardNet (projection-based hard-constraint PINN for DAE/ODE/PDE),
2) DV-Circuit QCPINN (hybrid quantum-classical PINN) + cases from the reservoir
   seepage paper.

IMPORTANT:
- No "roughly like this" or "seems": if a detail is unclear, open the original source
  (paper / official repo) and implement strictly from it.
- Code must be reproducible: fix seeds, dependency versions, save configs, logs, and
  artifacts.
- All tests must pass in CI (GitHub Actions) on CPU. Quick smoke tests must be short
  (small epochs/points).
- Separate "quick" and "full" experiment modes (quick for CI/local checks; full for
  reproducing table metrics).
- Save results (metrics + figures) to ./runs/<timestamp_or_hash>/...

================================================================================
0) LINKS (use as source of truth)
================================================================================
DAE-HardNet paper (arXiv HTML): https://arxiv.org/html/2512.05881v1
DAE-HardNet official code (MIT): https://github.com/SOULS-TAMU/DAE-HardNet

Reservoir DV-Circuit QCPINN paper (PDF): https://www.arxiv.org/pdf/2512.03923
QCPINN original repo (MIT, base code+structure): https://github.com/afrah/QCPINN

================================================================================
1) DELIVERABLES (Definition of Done)
================================================================================
Consider the task done only if all items below are completed:

A. Repository
- Clean structure, readable modules:
  - src/dae_hardnet/...
  - src/qcpinn/...
  - src/pde/ (shared PDE/BC/IC utilities)
  - experiments/ (CLI scripts for cases)
  - tests/ (pytest)
  - configs/ (yaml/json experiment configs)
  - scripts/ (run utilities)
  - README.md + docs/REPORT.md (results and how to reproduce)

B. Implementation
- DAE-HardNet:
  - differentiable projection layer based on a KKT distance-minimization system;
  - multiple-point neighborhood approximation (Taylor 1st/2nd order) to tie
    derivative-variables to outputs;
  - equality + inequality support (slack + complementarity; Fischer-Burmeister);
  - loss: data MSE + (reg_factor)*MSE( autodiff_derivatives(y_hat), projected_derivatives(d*) );
  - "train" mode (no BC/IC in projection) and "inference" mode (BC/IC added through
    projection layer selection/config).
- DV-Circuit QCPINN (reservoir):
  - classical preprocessor: FC( d_in -> d_h=50 ) + Tanh + FC( -> q_d ) (Eq.7 style);
  - quantum core: RX angle embedding for each feature/qubit; 3 topologies:
    - Cascade: ring connection, single-qubit rotations + CRX entanglement;
    - Cross-mesh: fully-connected CRZ entanglement;
    - Alternate: alternating single-qubit (RY/RZ) and nearest-neighbor entanglement (CNOT);
  - measurement: Pauli-Z expectations -> y_q in [-1, 1];
  - classical postprocessor: FC(q_d -> d_h) + Tanh + FC -> y (pressure/saturation/concentration);
  - loss: L_total = L_PDE + lambda1 L_BC + lambda2 L_IC (paper uses lambda1=lambda2=lambda3=1;
    use the same);
  - PennyLane device shots=None (analytic gradients), backprop must work.

C. Experiments and comparisons
- For DAE-HardNet: at least 2 cases from the paper:
  1) Lotka-Volterra predator-prey (ODE)
  2) transient heat conduction (PDE)
  + baselines: MLP and vanilla PINN (comparable architecture) to compare data loss and
    physics/constraint violations.
- For Reservoir QCPINN: implement 3 PDE examples as in the paper:
  1) Pressure diffusion / elliptic form (2D, heterogeneous permeability) with BC:
     top/bottom Dirichlet, left/right no-flow.
  2) 1D Buckley-Leverett, IC/BC as in Eq.(13): S(0,t)=1, S(x,0)=0 on [0,1]x[0,1].
  3) 2D convection-diffusion with adsorption: parameters phi=0.3, rho_b=2000, Kd=1e-4,
     D=0.5, v=(0.5,0), IC=0, left boundary Dirichlet c=1, right boundary zero diffusion
     flux, top/bottom no-flux.
  For each: compare 3 topologies (Cascade/Cross-mesh/Alternate), compute metrics:
   - relative L2 error (as in paper),
   - MAE / MaxAE where applicable,
   - model parameter counts (to show parameter efficiency),
   - loss convergence plot.
  Add a baseline classical PINN (fully classical) as a control.

D. Tests
- Unit tests:
  - DAE-HardNet projection layer: after projection, constraint residuals must be < 1e-6
    (or better) on synthetic simple constraints;
  - gradient test: ensure backprop through projection and quantum core works (gradients
    not None, finite, match finite-diff on a small toy case).
- Integration/smoke:
  - `python -m experiments.dae_hardnet.lotka_volterra --quick` runs and produces artifacts.
  - `python -m experiments.qcpinn_reservoir.example1_pressure --quick` runs and produces artifacts.
  - Same for Example2 and Example3 (quick mode).
- CI:
  - GitHub Actions workflow: install, `pytest -q`, run 1-2 quick experiments.

================================================================================
2) WORK PLAN (follow steps and commit after each meaningful block)
================================================================================
Step 1 - bootstrap
- Create repo, set up pyproject.toml (or requirements.txt), pre-commit (black/ruff),
  pytest, simple CLI.
- Add `make test`, `make lint`, `make quick`.

Step 2 - shared PDE/PINN utilities
- Implement `src/pde/`:
  - sampling collocation points (interior/boundary/initial),
  - autodiff helpers (grad, jacobian, laplacian),
  - metrics (relative L2, MAE, MaxAE),
  - basic PINN training (Adam + scheduler).

Step 3 - DAE-HardNet
- In `src/dae_hardnet/` implement:
  - backbone MLP (y_hat and optional multipliers initial guess),
  - Taylor multiple-point neighborhood approximation (1st/2nd order) + neighbor sampling,
  - KKT system construction:
     - variables include y, derivative-variables, multipliers, slack for inequalities;
     - complementarity via Fischer-Burmeister;
  - Newton/root solver (iterations + stop criteria) in a differentiable way:
     - either unrolled Newton with autograd,
     - or custom torch.autograd.Function with implicit differentiation.
- Implement training loop:
  - forward: backbone -> autodiff d(y_hat) -> projection -> d*,
  - loss = MSE(y_pred, y_data) + alpha*MSE(d_autodiff, d*),
  - log: data loss, derivative loss, constraint residuals (pre/post projection), time.
- Implement inference mode:
  - ability to include BC/IC in projection (separate "projection config" or selection
    by input flags).

Step 4 - DAE-HardNet experiments
- `experiments/dae_hardnet/lotka_volterra.py`
- `experiments/dae_hardnet/heat_conduction.py`
- Baselines: MLP, PINN (same code path, fair metrics/architecture).
- Quick mode uses fewer points/epochs; full mode matches paper or is sufficient for
  stable metrics.

Step 5 - DV-Circuit QCPINN (reservoir)
- In `src/qcpinn/` implement:
  - preprocessor (Eq.7 style), postprocessor (Eq.9 style),
  - PennyLane QNode + torch interface,
  - RX angle embedding,
  - 3 circuit topologies (Cascade/Cross-mesh/Alternate), parametrized,
  - measurement Pauli-Z expval,
  - shared trainer: compute PDE residual via autodiff, BC/IC losses, total loss
    (weights=1), Adam + scheduler + gradient clipping.
- Important: allow changing q_d (#qubits) and L (#layers) via config.

Step 6 - Reservoir PDE cases
- `experiments/qcpinn_reservoir/example1_pressure.py` (2D elliptic pressure)
- `experiments/qcpinn_reservoir/example2_buckley_leverett.py` (1D transient)
- `experiments/qcpinn_reservoir/example3_convection_diffusion_adsorption.py` (2D transient)
- Reference solution:
  - Use a simple FDM/upwind solver (saved as "reference"), or reproduce the paper
    reference if described.
  - Key: reference must be deterministic, reproducible, and stored/generated in code.
- For each case: run 3 topologies + baseline classical PINN. Save metrics tables and plots.

Step 7 - Tests + CI
- Write pytest tests:
  - projection satisfiable toy constraint;
  - QCPINN circuit forward/backward smoke;
  - PDE residual sanity (analytic solution residual near 0).
- Add GitHub Actions.

Step 8 - Documentation and final report
- README.md:
  - install,
  - quick runs,
  - full runs,
  - where to see results.
- docs/REPORT.md:
  - short implementation description,
  - metrics tables per case,
  - conclusions (which topology is best where),
  - links to original sources.

================================================================================
3) REQUIRED CLI (minimum)
================================================================================
- `python -m experiments.dae_hardnet.lotka_volterra --quick`
- `python -m experiments.dae_hardnet.heat_conduction --quick`
- `python -m experiments.qcpinn_reservoir.example1_pressure --quick --topology {cascade|cross_mesh|alternate}`
- `python -m experiments.qcpinn_reservoir.example2_buckley_leverett --quick --topology ...`
- `python -m experiments.qcpinn_reservoir.example3_convection_diffusion_adsorption --quick --topology ...`
- `pytest -q`

================================================================================
4) CRITICAL DETAILS (do not mess up)
================================================================================
DAE-HardNet:
- Projection = KKT distance-minimization; derivative terms are independent variables and
  are tied to y via Taylor multi-point neighborhood.
- Inequalities: slack >=0 + complementarity; Fischer-Burmeister.
- Training: do NOT add BC/IC into projection during train, but add at inference (as in paper).

Reservoir DV-Circuit QCPINN:
- Preprocessor/postprocessor are symmetric MLPs with one hidden layer and Tanh;
  preprocessor outputs q_d features on qubits.
- RX angle embedding on each qubit; circuit topology changes the entanglement pattern.
- Measurement is Pauli-Z expval; postprocessor maps to the physical range.
- Loss = PDE residual + BC + IC (weights=1).
- PennyLane shots=None for analytic gradients.

================================================================================
5) COMMUNICATION FORMAT (inside your work)
================================================================================
- Each commit: short message + what was added.
- In REPORT.md: include commands that reproduce your results.

START FROM STEP 1.
