# PROJECT.md

This project reproduces two approaches from the papers: projection-based DAE-HardNet and
hybrid quantum-classical DV-Circuit QCPINN. Everything is implemented in PyTorch and
PennyLane; experiments run via scripts in `experiments/`, and artifacts are written to
`runs/<timestamp>/`.

## Repository map and roles

- `README.md` - short install/run commands.
- `TASK.md` - project requirements and links to original papers/repos.
- `pyproject.toml` / `requirements.txt` - dependencies. `dependencies` lists core
  libraries (torch, numpy, pennylane, matplotlib, etc.), `dev` lists dev tools (pytest,
  black, ruff). Versions can be pinned via `requirements.txt`.
- `Makefile` - ready targets: `install`, `lint`, `test`/`quick`, `full` (all experiments)
  and `report` (metrics aggregation).
- `configs/` - YAML configs for quick/full modes (per case).
- `src/` - all core logic:
  - `pde/` - point sampling, autodiff helpers, metrics, and a basic trainer.
  - `dae_hardnet/` - HardNet implementations: MLP backbone, Taylor neighborhood,
    projection context, and the KKT projection layer.
  - `qcpinn/` - PennyLane quantum circuits and the hybrid QCPINN + classical PINN model.
- `experiments/` - CLI scripts for the paper tasks: Lotka-Volterra, heat conduction,
  and three reservoir examples. Includes shared config loading and run directory helpers.
- `tests/` - pytest: projection, quantum model, PDE autodiff, and import smoke tests.
- `docs/REPORT.md` and `docs/FINAL_REPORT.md` - implementation/results notes;
  `scripts/aggregate_runs.py` collects metrics from `runs/` and inserts them into REPORT.
- `runs/` - auto-generated artifacts (config, metrics, plots, model weights).

## Core entities and naming

The main idea is shared by both approaches: there is a model, a physics formulation via
derivatives, and special blocks that keep predictions within constraints.

- **Domain** (`src/pde/utils.py`, class). Stores lower/upper bounds of the domain
  (`lower`, `upper`) and can sample points inside (`sample_interior`), on boundaries
  (`sample_boundary`, `sample_side`), and on the initial time slice (`sample_initial`).
  The name emphasizes that the object describes PDE geometry.
- **Autodiff helpers** (`gradient`, `jacobian`, `divergence`, `laplacian`). All use
  `torch.autograd` to provide basic derivative/divergence/Laplacian operations on
  selected coordinates.
- **Metrics** (`relative_l2`, `mae`, `maxae`). Simple errors between prediction and
  reference values.
- **BasicPINNTrainer** - minimal trainer for classical PINNs: takes a PDE residual
  function, point samplers, and optional BC/IC functions; runs Adam with gradient clipping.
- **HardNetBackbone** (`src/dae_hardnet/backbone.py`). A plain MLP (tanh) without
  physics awareness. The name stresses the role as a network "skeleton".
- **HardNetConfig** (`model.py`). Collects projection hyperparameters: neighbor count,
  Taylor radius, Newton damping, tolerance, warmup threshold `projection_eta`, frequency
  `projection_interval`, second-order flag `second_order`, etc.
- **ProjectionContext** (`constraints.py`). Container that passes current points `x`,
  predictions `y`, neighbor points/values (`neighbors`, `y_neighbors`), offsets `delta`,
  and a flag for second-order derivatives. Required so equations know which data the
  derivative vector refers to.
- **unpack_derivatives** - unpacks a flat derivative vector into a Jacobian matrix and
  (optionally) a Laplacian vector. Used inside equations.
- **taylor_residuals** - computes mismatch between neighbor predictions and the Taylor
  approximation built from projected derivatives. The name reflects its meaning: the
  Taylor residual.
- **generate_neighborhood / taylor_approx / finite_difference_derivatives** (`taylor.py`).
  Generate neighbor clouds (radius `radius`, minimum offset `min_offset`), build Taylor
  approximations, and estimate derivatives via least squares. Names describe their roles
  in the Taylor neighborhood.
- **fischer_burmeister** (`projection.py`). Fischer-Burmeister function for a smooth
  merge of inequality constraints and slack variables (complementarity).
- **ProjectionLayer** - solves the KKT system for minimizing the distance from predicted
  derivatives to the closest constraint-satisfying point. Internals: explicit stationarity
  construction, equality/inequality handling, slack variables, damped Newton iterations
  with regularization (`damping`, `reg`). Diagnostics (`eq_res`, `ineq_res`, iterations)
  are returned together with projected derivatives.
- **HardNet** (`model.py`). Wraps backbone and projection. `forward` steps:
  1) Forward pass through backbone to get `y`.
  2) Compute Jacobian/Laplacian in float32 (`jacobian`, `_pack_derivatives`).
  3) Generate neighbors (`generate_neighborhood`) and optionally add external neighbors
     (BC/IC) via `extra_neighbors`.
  4) Build `ProjectionContext` and call `ProjectionLayer`.
  5) Loss `loss = data_mse + reg_factor * derivative_mse`.
     `forward` supports `use_projection=False` (no projection) and warmup via
     `projection_active` in experiments.
- **QCPINN** (`src/qcpinn/model.py`). Hybrid: preprocessor MLP (`pre`) -> quantum
  circuit (`qnode`) -> postprocessor MLP (`post`). Circuit parameters are stored in
  `theta_rot` (single-qubit rotations) and `theta_ent` (entanglement angles).
  `parameter_breakdown` gives separate counts of classical/quantum parameters.
- **ClassicalPINN** - fully classical MLP PINN baseline.
- **QCPINN circuits** (`src/qcpinn/circuits.py`):
  - `angle_embedding_rx` - encodes inputs into RX rotations.
  - `_single_qubit_block` - per-qubit RY+RZ block.
  - `cascade_layer` - ring entanglement via CRX ("cascade" emphasizes sequential links).
  - `cross_mesh_layer` - fully connected CRZ mesh (cross-mesh = cross connections).
  - `alternate_layer` - alternates neighbor CNOT and phase shifts ("alternate").
  - `build_circuit` / `make_qnode` - assemble the circuit with the chosen topology in a
    PennyLane `QNode` (`default.qubit`, `shots=None` for analytic gradients).

## Experiments (CLI under `experiments/`)

Shared utility `experiments/utils.py`:

- `load_config(path)` - reads YAML.
- `make_run_dir(name, root="runs")` - creates `runs/20250101-123000/<name>/`.
- `save_dict` - saves a dict to YAML (used for metrics and configs).

### DAE-HardNet

- `experiments/dae_hardnet/lotka_volterra.py`

  - Data generation `generate_data`: explicit Euler for predator-prey populations
    (parameters ALPHA/BETA/DELTA/GAMMA).
  - `build_eq_func` builds projection constraints: takes `dx_dt`, `dy_dt` from the
    Jacobian, compares to the system RHS, and adds the Taylor residual `taylor_residuals`.
  - `pinn_residual` - PDE residual for the baseline PINN (no projection).
  - `train` - reads config (quick/full), selects device, builds the model in one of the
    modes (`hardnet`, `mlp`, `pinn`), enables projection warmup (threshold `projection_eta`
    or `projection_warmup_epochs`), logs history, saves weights/metrics/plots. At inference
    time for HardNet, adds `extra_neighbors` with initial conditions.
- `experiments/dae_hardnet/heat_conduction.py`

  - `analytic_solution` - exact solution u(t, x) = sin(pi x) e^{-pi^2 t}.
  - `build_eq_func` - combines time derivative and Laplacian (from `unpack_derivatives`)
    plus the Taylor residual inside the projection.
  - `pinn_residual` - classical residual u_t - kappa * Laplacian(u).
  - `generate_data` - random points and analytic solution values.
  - `train` - same structure as Lotka: projection warmup, logging, BC as `extra_neighbors`
    on evaluation.

### QCPINN reservoir

Each script supports `--quick`, `--cpu`, `--topology` (cascade/cross_mesh/alternate/
classical/all), `--n_qubits`, `--n_layers`, `--config`.

- `example1_pressure.py` (elliptic pressure equation)

  - `permeability_field` defines heterogeneous permeability.
  - `reference_pressure_field` - stationary FDM Jacobi iteration with mixed BC:
    top/bottom Dirichlet, left/right Neumann. Returns coordinate grid and pressure.
  - `residual_pressure` - divergence of flux k * grad(p).
  - `build_model`/`run_single` - builds the chosen topology (or classical), computes PDE
    + BC losses (Dirichlet top/bottom, Neumann left/right via derivatives), logs and saves
    metrics/plots.
- `example2_buckley_leverett.py` (1D transient Buckley-Leverett)

  - `flux` - fractional-flow function f(s).
  - `residual` - discretization of ds/dt + f'(s) * ds/dx.
  - `reference_buckley_leverett` - upwind solver with CFL control, BC: left saturation 1,
    right no-flow.
  - `run_single` - adds IC/BC losses and Neumann on the right via gradient.
- `example3_convection_diffusion_adsorption.py` (2D convection-diffusion with adsorption)

  - Constants PHI, RHO_B, KD, D, VEL define the physics.
  - `residual` - adsorption retardation term, advection via dot(grad, velocity), Laplacian
    for diffusion.
  - `reference_convection_diffusion` - explicit FDM with upwind advection and
    Neumann/Dirichlet BC. Returns concentration field at `t_end`.
  - Topology loop is similar: losses for PDE + IC + left Dirichlet + Neumann on other
    sides; metrics and plots saved.

## Configs (`configs/...`)

Quick versions reduce epochs/points and qubits/layers; full runs are closer to the
papers. Common fields:

- `seed` - fixed seed.
- `lr`, `epochs` - learning rate and duration.
- For HardNet: `n_steps`/`n_samples`, projection params (`projection_max_iter`, `tol`,
  `eta`, `interval`, `newton_step_length`, `newton_reg`, `projection_batch_fraction`),
  Taylor neighborhood (`neighborhood_radius`, `n_neigh`, `second_order`, `taylor_offset`).
- For QCPINN: sampling sizes (`collocation`, `boundary`, `initial`), quantum params
  (`n_qubits`, `n_layers`), topology list.

## Tests (`tests/`)

- `test_projection.py` - checks ProjectionLayer satisfies equalities, handles
  inequalities via slack, gradients are finite and close to finite differences.
- `test_qcpinn.py` - forward/backward for all topologies, plus autograd vs finite
  difference on a parameter.
- `test_pde_utils.py` - analytic heat residual is near zero.
- `test_smoke.py` - import checks. `conftest.py` sets Matplotlib to offscreen and
  suppresses warnings.

## Results aggregation

`scripts/aggregate_runs.py` finds `metrics.*` files in `runs/`, takes the latest for each
experiment/topology, builds a table (RelL2/MAE/MaxAE/params/time) and inserts it between
`<!-- AUTO-GENERATED:RUNS ... -->` markers in `docs/REPORT.md`. Images `loss.png` and
`pred_vs_true.png` are picked up automatically.

## How the process runs

1. Install deps: `python -m venv .venv && source .venv/bin/activate && pip install -e .[dev]`
   (or `pip install -r requirements.txt` for pinned versions).
2. Smoke tests: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q`.
3. Quick runs: commands from README/Makefile (`python -m experiments... --quick`).
   Artifacts appear in `runs/<timestamp>/...`.
4. Full runs: same scripts with `--config configs/..._full.yaml` or `make full`.
5. Report: `make report` updates `docs/REPORT.md`.

## Component relationships

- All experiments rely on `pde.utils` for sampling, derivatives, and metrics.
- HardNet uses `ProjectionLayer` to align derivatives with constraints/Taylor; each
  experiment defines its own `eq_func` to encode the specific PDE/ODE.
- QCPINN builds on the quantum circuit (`circuits.py`) and MLP wrappers (`model.py`);
  experiments define PDE residuals and BC/IC losses.
- Configs -> experiments -> models -> metrics -> `runs/` -> `docs/REPORT.md` (via
  the aggregator).

## Why the names

- Function names reflect physics meaning: `residual_*` for PDE residuals;
  `reference_*` for reference numerical solutions; `build_model` as model factory;
  `run_single` for a single topology run.
- In HardNet: `ProjectionLayer` highlights geometric projection; `ProjectionContext` is
  the required projection data; `taylor_residuals` is the Taylor mismatch.
- In QCPINN: `cascade`/`cross_mesh`/`alternate` describe entanglement patterns (ring,
  fully connected, alternating neighbors).
- `Domain.sample_*` methods are named by sampling type (interior, boundary, side,
  initial) for immediate readability.

This document is a guide: it shows where each piece lives, how modules interact, and
which parameters control model behavior.
