"""Reading the input files and writing the output file."""

import json
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter, ValidationError

from .errors import InputError, OutputError
from .models import FunctionCall, FunctionDefinition, PromptItem


def _validation_error_message(error: ValidationError) -> str:
    first = error.errors()[0]
    location = ".".join(str(part) for part in first["loc"])
    count = error.error_count()
    extra = f" (and {count - 1} more)" if count > 1 else ""
    return f"at [{location}]: {first['msg']}{extra}"


def load_json(path: Path) -> Any:
    """Read and parse a JSON file.

    Args:
        path: File to read.

    Returns:
        The parsed JSON document.

    Raises:
        InputError: If the file is missing, unreadable or not valid JSON.
    """
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        raise InputError(
            path, "file not found", hint="check the path or create the file"
        ) from None
    except IsADirectoryError:
        raise InputError(path, "is a directory, not a file") from None
    except PermissionError:
        raise InputError(
            path, "permission denied", hint="chmod +r /path/to/file"
        ) from None
    except UnicodeDecodeError:
        raise InputError(path, "file is not valid UTF-8 text") from None
    except json.JSONDecodeError as err:
        raise InputError(
            path,
            f"invalid JSON at line {err.lineno}, column {err.colno}: "
            f"{err.msg}",
        ) from None
    except OSError as err:
        raise InputError(path, f"cannot read file: {err.strerror}") from None


def load_function_definitions(path: Path) -> list[FunctionDefinition]:
    """Load and validate functions_definition.json.

    Args:
        path: Path to the definition file.

    Returns:
        The validated function definitions in the file.

    Raises:
        InputError: If the content does not follow the expected schema.
    """
    raw = load_json(path)
    if not isinstance(raw, list):
        raise InputError(path, "top level value must be a JSON array")
    try:
        functions = TypeAdapter(list[FunctionDefinition]).validate_python(raw)
    except ValidationError as err:
        raise InputError(
            path,
            _validation_error_message(err),
            hint="supported parameter types are "
            "number, integer, string and boolean",
        ) from None
    if not functions:
        raise InputError(path, "no function is defined")
    seen: set[str] = set()
    for function in functions:
        if function.name in seen:
            raise InputError(path, f"duplicate function name {function.name}")
        seen.add(function.name)
    return functions


def load_prompts(path: Path) -> list[PromptItem]:
    """Load and validate function_calling_tests.json.

    Args:
        path: Path to the prompts file.

    Returns:
        The prompts in the file.

    Raises:
        InputError: If the content does not follow the expected schema.
    """
    raw = load_json(path)
    if not isinstance(raw, list):
        raise InputError(path, "top level value must be a JSON array")
    try:
        prompts = TypeAdapter(list[PromptItem]).validate_python(raw)
        return prompts
    except ValidationError as err:
        raise InputError(path, _validation_error_message(err)) from None


def write_function_calls(path: Path, calls: list[FunctionCall]) -> None:
    """Write the results as a JSON array.

    Args:
        path: Destination file.
        calls: Generated functions calls.

    Raises:
        OutputError: If the file cannot be written.
    """
    payload = [call.model_dump() for call in calls]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            json.dump(
                payload, file, indent=2, ensure_ascii=False, allow_nan=False
            )
            file.write("\n")
    except (OSError, ValueError) as err:
        raise OutputError(path, f"cannot write output: {err}") from None
