INPUT_FILE	= data/input/function_calling_tests.json
OUTPUT_FILE	= data/output/function_calls.json
FUNC_FILE	= data/input/functions_definition.json
ARGS        = --functions_definition $(FUNC_FILE) \
              --input $(INPUT_FILE) --output $(OUTPUT_FILE)
MYPY_FLAGS  = --warn-return-any --warn-unused-ignores \
              --ignore-missing-imports --disallow-untyped-defs \
              --check-untyped-defs

install:
	uv sync

run:
	uv run python -m src $(ARGS)

debug:
	uv run python -m pdb -m src $(ARGS)

clean:
	find . -name __pycache__ -not -path "./.venv/*" -prune -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache

lint:
	uv run flake8 .
	uv run mypy . $(MYPY_FLAGS)

lint-strict:
	uv run flake8 .
	uv run mypy . --strict

.PHONY: install run debug clean lint lint-strict