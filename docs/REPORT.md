# REPORT

Implementation summary for the DAE-HardNet projection PINN and DV-Circuit QCPINN reservoir benchmarks. All runs emit configs, metrics, and loss curves to `./runs/<timestamp>/<experiment>/`.

## What is implemented
- **DAE-HardNet**: differentiable KKT projection with Fischer–Burmeister complementarity, Taylor multi-point consistency (1st/2nd order), equality/inequality support. Baselines: plain MLP and vanilla PINN with identical backbones. Train uses PDE/Taylor constraints only; inference can attach extra neighborhood targets (BC/IC) through the projection context.
- **Reservoir DV-Circuit QCPINN**: classical pre/post MLP (Eq.7/9 style, `hidden_dim=50`), quantum core with RX angle embedding and three topologies (Cascade CRX ring, Cross-mesh fully connected CRZ, Alternate RY/RZ + staggered CNOT). PennyLane `default.qubit` with `shots=None` (analytic backprop). Classical baseline retained.
- **PDE cases**:
  - Lotka–Volterra ODE and transient heat conduction for DAE-HardNet with data/derivative loss logging.
  - Reservoir examples: heterogeneous elliptic pressure, 1D Buckley–Leverett, 2D convection–diffusion with adsorption. Reference solutions via deterministic finite-difference solvers; metrics include relative L2, MAE, MaxAE, parameter counts, and loss convergence plots.
- **Tests**: projection feasibility/gradients (finite-diff checked), QCPINN forward/backward with parameter finite-difference, analytic PDE residual sanity.
- **CI**: GitHub Actions installs deps, runs pytest, and executes two quick smoke experiments on CPU.

## Quick reproduction
```bash
# env
python -m venv .venv && source .venv/bin/activate
pip install -e .[dev]

# smoke tests
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q

# DAE-HardNet quick
python -m experiments.dae_hardnet.lotka_volterra --quick --baseline hardnet
python -m experiments.dae_hardnet.heat_conduction --quick --baseline hardnet

# QCPINN quick (topologies: cascade|cross_mesh|alternate|classical|all)
python -m experiments.qcpinn_reservoir.example1_pressure --quick --topology all
python -m experiments.qcpinn_reservoir.example2_buckley_leverett --quick --topology all
python -m experiments.qcpinn_reservoir.example3_convection_diffusion_adsorption --quick --topology all
```

Use `--config configs/..._full.yaml` for longer runs, or override qubit/layer counts via `--n_qubits` / `--n_layers`. Metrics and loss curves live alongside saved configs and checkpoints under the run directory.

## Reproduction notes
- DAE-HardNet matches the paper settings for backbone width (64-64 tanh), projection Newton iterations (12), Fischer–Burmeister complementarity, Taylor neighborhood radius (`0.02/0.05`) and 2nd-order consistency. Training uses only PDE/Taylor residuals; BC/IC are attached only at inference by concatenating the BC/IC neighbor points `extra_neighbors=(pts, targets)` to the learned neighborhood inside the projection context.
- Projection tweaks for stability/speed: Newton damping (`newton_step_length=0.3`, `newton_reg=1e-3`), minimum Taylor offset (`taylor_offset=1e-2`), projection warmup (`projection_eta` gates Newton until data loss small) and stride (`projection_interval`) to reduce projection frequency—mirrors the “eta warmup” from the paper.
- HardNet baselines (`mlp` / `pinn`) share the same backbone. PINN residuals reuse autograd gradients (Lotka: dy/dt; Heat: u_t-κΔu) with Adam lr `5e-4`, epochs per `*_full.yaml`.
- QCPINN keeps the DV-circuit setup: pre/post MLP (hidden 50), RX angle embedding, topologies {cascade (CRX ring), cross_mesh (CRZ all-to-all), alternate (staggered CNOT+RZ)}, analytic `default.qubit` (`shots=None`), lr `5e-4`, epochs per full configs, n_qubits/n_layers pulled from `configs/qcpinn_reservoir/example*_full.yaml` (6 qubits, 3 layers).
- Deviations vs hardware runs: CPU-only analytic simulator, no shot noise; projection uses Laplacian diagonal as Hessian proxy (per original HardNet release); full-batch optimization for DAE cases (matches provided configs).

## Results (auto-generated)
<!-- AUTO-GENERATED:RUNS START -->
No runs found. Run `make full` then `make report`.

<!-- AUTO-GENERATED:RUNS END -->
