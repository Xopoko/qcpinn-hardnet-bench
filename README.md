# DAE-HardNet and DV-Circuit QCPINN Benchmarks

A reproducible benchmark suite for projection-based PINNs (DAE-HardNet) and
DV-circuit QCPINN reservoir seepage experiments. Includes quick/full modes,
baselines, and automated reports.

## Highlights
- Baselines for HardNet vs MLP vs PINN.
- Multiple QCPINN reservoir topologies.
- Reproducible run artifacts under `runs/`.

## Project Guide
See `PROJECT.md` for a detailed repository map, core entities, and experiment notes.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
pre-commit install
```

## Common Commands
```bash
make lint
make test
make quick
make full
make report
```

## Experiment CLI
DAE-HardNet:
```bash
python -m experiments.dae_hardnet.lotka_volterra --quick --baseline hardnet
python -m experiments.dae_hardnet.heat_conduction --quick --baseline hardnet
```

QCPINN reservoir:
```bash
python -m experiments.qcpinn_reservoir.example1_pressure --quick --topology cascade
python -m experiments.qcpinn_reservoir.example2_buckley_leverett --quick --topology cascade
python -m experiments.qcpinn_reservoir.example3_convection_diffusion_adsorption --quick --topology cascade
```

## Outputs
Artifacts are written to `runs/<timestamp>/<experiment_name>/` and aggregated
into `docs/REPORT.md`.

## Status
Benchmark suite is ready for reproduction and extension.

## Contributing
See `CONTRIBUTING.md` for development setup and guidelines.

## References
- DAE-HardNet paper (arXiv HTML): https://arxiv.org/html/2512.05881v1
- DAE-HardNet official code: https://github.com/SOULS-TAMU/DAE-HardNet
- DV-Circuit QCPINN paper (arXiv PDF): https://www.arxiv.org/pdf/2512.03923
- QCPINN original repo: https://github.com/afrah/QCPINN

## License
MIT
