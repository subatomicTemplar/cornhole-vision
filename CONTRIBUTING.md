# Contributing

## Local dev setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[dev]"
pre-commit install
```

## Checks

```bash
ruff format .
ruff check .
mypy src
pytest
```

## Style
- Prefer small, testable modules.
- Keep detector/tracker backends behind interfaces.
- Add logging for decisions that affect scoring.
