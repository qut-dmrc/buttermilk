.PHONY: all install test lint format typecheck schema check clean

all: check

install:
	uv sync --locked --group dev

test:
	uv run --no-sync pytest tests/

lint:
	uv run --no-sync ruff check

format:
	uv run --no-sync ruff format --check

typecheck:
	uv run --no-sync mypy buttermilk

schema:
	uv run --no-sync python -c "from buttermilk.config import export_config_schema; export_config_schema('schemas/buttermilk.schema.json')"

check: lint format typecheck test

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist coverage.xml
