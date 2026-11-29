"""Entry point for the Call Me Maybe function calling tool.

Parses command line arguments, loads the function definitions and
prompts, generates a function call for each prompt and writes the
results to the output file.

Usage:
    uv run python -m src [--functions_definition FILE]
                         [--input FILE] [--output FILE]
"""

import argparse
import sys
from pathlib import Path

from .errors import CallMeMaybeError
from .io_utils import (
    load_function_definitions,
    load_prompts,
    write_function_call,
)
from .models import FunctionCall

DEFAULT_FUNCTIONS = Path("data/input/functions_definition.json")
DEFAULT_INPUT = Path("data/input/function_calling_tests.json")
DEFAULT_OUTPUT = Path("output/function_calls.json")

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_INTERRUPTED = 130


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Translate natural language prompts into function calls.",
    )
    parser.add_argument(
        "--functions_definition",
        type=Path,
        default=DEFAULT_FUNCTIONS,
        help=f"function definitions file (default: {DEFAULT_FUNCTIONS})",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"prompts file (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"output file (default: {DEFAULT_OUTPUT})",
    )
    return parser.parse_args(argv)


def print_error(error: BaseException) -> None:
    if isinstance(error, CallMeMaybeError):
        message = str(error)
    else:
        message = f"Unexpected {type(error).__name__}: {error}"
    print(message, file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        # TODO: load functions
        #       load prompts
        #       make calls

        from llm_sdk import Small_LLM_Model
        import json

        model = Small_LLM_Model()
        prompt = (
            "<|im_start|>user\nWhat is 2+3?<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        ids = model.encode(prompt)[0].tolist()
        for _ in range(50):
            logits = model.get_logits_from_input_ids(ids)
            next_id = max(range(len(logits)), key=logits.__getitem__)
            ids.append(next_id)
        print(model.decode(ids))

        path = model.get_path_to_vocab_file()
        vocab = json.load(open(path, encoding="utf-8"))
        print(len(vocab))  # ~151 643
        print(list(vocab.items())[:10])  # ilk 10 kayıt
        print(vocab.get("Ġhello"))

        print(args)
        functions = load_function_definitions(args.functions_definition)
        for func in functions:
            print(func.signature())
        prompts = load_prompts(args.input)
        for p in prompts:
            print(f"{p.prompt}")
        write_function_call(
            DEFAULT_OUTPUT,
            [
                FunctionCall(
                    prompt="What is the sum of 3 and 5?",
                    name="fn_add_numbers",
                    parameters={"a": 3, "b": 5},
                ),
                FunctionCall(
                    prompt="What is the multiplication of 3 and 5?",
                    name="fn_multipy_numbers",
                    parameters={"a": 3, "b": 5},
                ),
            ],
        )
    except CallMeMaybeError as err:
        print_error(err)
        return EXIT_ERROR
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED
    except BaseException as err:
        print_error(err)
        return EXIT_ERROR
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
