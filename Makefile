PYTHON		= python3
INPUT_FILE	= data/input/function_calling_tests.json
OUTPUT_FILE	= data/output/function_calls.json
FUNC_FILE	= /data/input/functions_definition.json
MYPY_FLAGS 	= --warn-return-any --warn-unused-ignores \
	--ignore-missing-imports --disallow-untyped-defs --check-untyped-defs


install:
	$(PYTHON) -m pip install -r requirements.txt

run:
	uv run python -m src --functions_definition $(FUNC_FILE) \
	--input $(INPUT_FILE) --output $(OUTPUT_FILE)

debug:

clean:

lint:
	flake8 .
	mypy . $(MYPY_FLAGS)

lint-strict:
	flake8 .
	mypy . --strict

.PHONY: install run debug clean lint lint-strict