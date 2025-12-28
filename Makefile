PYTHON=python

.PHONY: install lint format test quick full report

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e .[dev]

lint:
	ruff check .
	black --check .

format:
	black .
	ruff check --fix .
	ruff format .
	ruff check .
	ruff format --check .

test:
	PYTHONHASHSEED=0 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q --capture=no

quick:
	PYTHONHASHSEED=0 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q --capture=no

full:
	$(PYTHON) -m experiments.dae_hardnet.lotka_volterra --config configs/dae_hardnet/lotka_full.yaml --baseline hardnet
	$(PYTHON) -m experiments.dae_hardnet.lotka_volterra --config configs/dae_hardnet/lotka_full.yaml --baseline mlp
	$(PYTHON) -m experiments.dae_hardnet.lotka_volterra --config configs/dae_hardnet/lotka_full.yaml --baseline pinn
	$(PYTHON) -m experiments.dae_hardnet.heat_conduction --config configs/dae_hardnet/heat_full.yaml --baseline hardnet
	$(PYTHON) -m experiments.dae_hardnet.heat_conduction --config configs/dae_hardnet/heat_full.yaml --baseline mlp
	$(PYTHON) -m experiments.dae_hardnet.heat_conduction --config configs/dae_hardnet/heat_full.yaml --baseline pinn
	$(PYTHON) -m experiments.qcpinn_reservoir.example1_pressure --config configs/qcpinn_reservoir/example1_full.yaml --topology all
	$(PYTHON) -m experiments.qcpinn_reservoir.example2_buckley_leverett --config configs/qcpinn_reservoir/example2_full.yaml --topology all
	$(PYTHON) -m experiments.qcpinn_reservoir.example3_convection_diffusion_adsorption --config configs/qcpinn_reservoir/example3_full.yaml --topology all

report:
	$(PYTHON) scripts/aggregate_runs.py docs/REPORT.md
