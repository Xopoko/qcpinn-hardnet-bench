# Contributing

Thanks for your interest in improving this benchmark suite.

## Before you start
- Check existing issues/PRs to avoid duplicate work.
- If you plan a larger change, open an issue to discuss scope and approach.

## Development setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
pre-commit install
```

## Quality checks
```bash
make lint
make test
make quick
```

## Guidelines
- Keep experiments reproducible: fix seeds, log configs, and avoid hidden defaults.
- Avoid committing generated artifacts in `runs/`.
- Update docs when behavior or CLI changes (README, PROJECT.md, docs/REPORT.md).
- Prefer small, focused PRs with clear descriptions.

## Tests for new features
- Add or update pytest coverage for new functionality.
- For new experiment cases, include a quick-mode path suitable for CI.
