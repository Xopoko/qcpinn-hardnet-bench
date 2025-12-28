# Final project summary

## Goal
Reproduce two approaches from the specified papers in a single repository:
- **DAE-HardNet** - projection-based hard-constraint PINN for DAE/ODE/PDE.
- **DV-Circuit QCPINN** - hybrid quantum-classical PINN for reservoir seepage tasks.

## Structure
- `src/dae_hardnet` - backbone MLP, Taylor approximation, KKT projection
  (equalities/inequalities, Fischer-Burmeister), inference mode with BC/IC in context.
- `src/qcpinn` - pre/postprocessor (Tanh, hidden=50), quantum core with RX embedding and
  Cascade/Cross-mesh/Alternate topologies, Pauli-Z measurements, parameterized
  `n_qubits`/`n_layers`.
- `src/pde` - domain/boundary/initial sampling, autodiff (grad/jac/div/lap), metrics
  (Relative L2/MAE/MaxAE), basic trainer.
- `experiments/...` - CLI for DAE-HardNet (Lotka-Volterra, heat conduction) and QCPINN
  (pressure diffusion, Buckley-Leverett, convection-diffusion with adsorption).
- `configs/...` - quick/full configurations.
- `tests/` - unit/smoke tests.
- Artifacts: `runs/<timestamp>/<experiment>/<topology>/` (config, history, metrics,
  loss.png, checkpoint).

## Implementation
- **DAE-HardNet**: loss = data MSE + alpha*MSE(autodiff_derivatives, projected_derivatives).
  Projection uses damped Newton on the KKT system with inequality support. Taylor 1st/2nd
  order, neighbor generation, and projection context can include BC/IC at inference.
- **QCPINN**: pre/postprocessor as in Eq.7/9 style; quantum layers: Cascade (CRX ring),
  Cross-mesh (fully connected CRZ), Alternate (RY/RZ + staggered CNOT NN). PennyLane
  `default.qubit`, `shots=None`, backprop enabled.
- **Reference solutions**: deterministic FDM/upwind solvers for all reservoir cases
  (heterogeneous pressure, BL shock, convection-diffusion with adsorption).
- **Metrics**: Relative L2, MAE, MaxAE, parameter counts, loss convergence plots per
  topology/baseline PINN.

## Quick runs
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .[dev]
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q -s

python -m experiments.dae_hardnet.lotka_volterra --quick --baseline hardnet
python -m experiments.dae_hardnet.heat_conduction --quick --baseline hardnet

python -m experiments.qcpinn_reservoir.example1_pressure --quick --topology all
python -m experiments.qcpinn_reservoir.example2_buckley_leverett --quick --topology all
python -m experiments.qcpinn_reservoir.example3_convection_diffusion_adsorption --quick --topology all
```
Artifacts/metrics are saved under `runs/...`.

## Tests and CI
- Unit: projection (equalities/inequalities, gradients), PDE residual for analytic heat,
  QCPINN forward/backward and finite-diff parameter check.
- CI (GitHub Actions): install deps, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q`, quick
  runs of all 5 CLI on CPU.

## Current status / next steps
- All tests pass with `python3 -m pytest -q -s` (Matplotlib 3D warning is non-critical).
- Quick runs produce metrics/plots for all topologies and the baseline.
- To fully match TASK.md: run full configs, add final tables to REPORT.md, confirm
  hyperparameters against sources, and verify BC/IC projection details per paper.
