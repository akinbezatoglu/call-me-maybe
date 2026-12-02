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
import time
from pathlib import Path

from .decoder import ConstrainedDecoder
from .errors import CallMeMaybeError
from .function_caller import FunctionCaller
from .io_utils import (
    load_function_definitions,
    load_prompts,
    write_function_calls,
)
from .llm import DEFAULT_MODEL, LanguageModel
from .models import FunctionCall

DEFAULT_FUNCTIONS = Path("data/input/functions_definition.json")
DEFAULT_INPUT = Path("data/input/function_calling_tests.json")
DEFAULT_OUTPUT = Path("data/output/function_calls.json")

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_INTERRUPTED = 130


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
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
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Hugging Face model name (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="show every decoding step on stderr",
    )
    return parser.parse_args(argv)


def print_error(error: BaseException) -> None:
    """Print an error on stderr without a traceback."""
    if isinstance(error, CallMeMaybeError):
        message = str(error)
    else:
        message = f"Unexpected {type(error).__name__}: {error}"
    print(message, file=sys.stderr)


def run(args: argparse.Namespace) -> None:
    """Load the inputs, generate every call and write the output."""
    functions = load_function_definitions(args.functions_definition)
    prompts = load_prompts(args.input)
    print(
        f"Loaded {len(functions)} functions and {len(prompts)} prompts",
        file=sys.stderr,
    )

    print(f"Loading model {args.model}...", file=sys.stderr)
    llm = LanguageModel.load(args.model)
    decoder = ConstrainedDecoder(
        llm=llm, vocab=llm.vocabulary(), verbose=args.verbose
    )
    caller = FunctionCaller(decoder=decoder, functions=functions)

    calls: list[FunctionCall] = []
    start = time.perf_counter()
    for index, item in enumerate(prompts, start=1):
        print(f"[{index}/{len(prompts)}] {item.prompt}", file=sys.stderr)
        call = caller.call(item.prompt)
        print(f"    -> {call.name} {call.parameters}", file=sys.stderr)
        calls.append(call)

    write_function_calls(args.output, calls)
    elapsed = time.perf_counter() - start
    print(
        f"Wrote {len(calls)} calls to {args.output} in {elapsed:.1f}s "
        f"({decoder.model_calls} model calls)",
        file=sys.stderr,
    )


def main(argv: list[str] | None = None) -> int:
    """Program entry point; returns the process exit code."""
    args = parse_args(argv)
    try:
        run(args)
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
