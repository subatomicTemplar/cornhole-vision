.PHONY: install dev lint format type test

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

format:
	ruff format .

lint:
	ruff check .

type:
	mypy src

test:
	pytest
