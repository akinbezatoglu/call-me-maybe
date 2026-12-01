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

import numpy as np


from .errors import CallMeMaybeError
from .io_utils import (
    load_function_definitions,
    load_prompts,
)
from .llm import DEFAULT_MODEL, LanguageModel
from .vocabulary import Vocabulary
from .prompt_builder import PromptBuilder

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
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Hugging Face model name (default: {DEFAULT_MODEL})",
    )
    return parser.parse_args(argv)


def print_error(error: BaseException) -> None:
    if isinstance(error, CallMeMaybeError):
        message = str(error)
    else:
        message = f"Unexpected {type(error).__name__}: {error}"
    print(message, file=sys.stderr)


def show_top_k(logits: list[float], vocab: Vocabulary, k: int) -> None:
    scores = np.asarray(logits)
    for token_id in np.argsort(scores)[::-1][:k]:
        text = vocab.text(int(token_id)) or "<special>"
        print(f"      {scores[token_id]:7.2f}  {text!r}")


def free_generate(
    llm: LanguageModel, vocab: Vocabulary, ids: list[int], max_new_tokens: int
) -> str:
    ids = list(ids)
    pieces: list[str] = []
    for _ in range(max_new_tokens):
        token_id = int(np.argmax(llm.logits(ids)))
        text = vocab.text(token_id)
        if not text:  # special token such as <|im_end|>: stop
            break
        pieces.append(text)
        ids.append(token_id)
    return "".join(pieces)


def run(args: argparse.Namespace) -> None:
    functions = load_function_definitions(args.functions_definition)
    prompts = load_prompts(args.input)
    print(f"Loaded {len(functions)} functions, {len(prompts)} prompts")

    builder = PromptBuilder(functions=functions)
    llm = LanguageModel.load(args.model)
    print(f"Loading model {args.model}...")
    vocab = llm.vocabulary()
    print(f"Vocabulary: {len(vocab.texts)} entries")

    system_ids = llm.encode(builder.system_block())
    for item in prompts:
        ids = system_ids + llm.encode(builder.request_block(item.prompt))
        print(f"\n[{item.prompt}]  prompt = {len(ids)} tokens")

        start = time.perf_counter()
        logits = llm.logits(ids)
        elapsed = time.perf_counter() - start
        print(f"    one model call: {elapsed:.2f}s, {len(logits)} logits")
        print(f"    top {10} next tokens:")
        show_top_k(logits, vocab, 10)

        text = free_generate(llm, vocab, ids, 30)
        print(f"    unconstrained output: {text!r}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        # TODO: load functions
        #       load prompts
        #       make calls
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
