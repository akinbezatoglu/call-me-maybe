*This project has been created as part of the 42 curriculum by abezatog.*

![42 Istanbul](https://img.shields.io/badge/42-Istanbul-000000?style=flat-square&logo=42&logoColor=white)
![Python](https://img.shields.io/badge/Language-Python-blue?style=flat-square&logo=python&logoColor=white)

## Description

Call Me Maybe translates natural language requests into function calls. Given `What is the sum of 2 and 3?` it does not answer `5`; it returns the function to call and its typed arguments:

```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": {"a": 2.0, "b": 3.0}
}
```

The model is Qwen3-0.6B, which is too small to produce reliable JSON from a prompt alone. The program uses **constrained decoding** instead: before each token is chosen, every token that would break the JSON or the function's schema is masked out. The model decides *what* to write, and the mask guarantees that it is valid.

## Instructions

Requirements: Python 3.10 or later and [uv](https://docs.astral.sh/uv/). The first run downloads the model from Hugging Face.

```sh
make install      # uv sync
make run          # run on the files in data/input/
make debug        # run under pdb
make lint         # flake8 + mypy with the flags of the subject
make lint-strict  # flake8 + mypy --strict
make clean        # remove caches
```

| Option | Default |
|---|---|
| `--functions_definition` | `data/input/functions_definition.json` |
| `--input` | `data/input/function_calling_tests.json` |
| `--output` | `data/output/function_calls.json` |
| `--model` | `Qwen/Qwen3-0.6B` |
| `--verbose` | off; prints every decoding step on stderr |

Supported argument types are `number`, `integer`, `string` and `boolean`.

## Example usage

```sh
uv run python -m src \
    --functions_definition data/input/functions_definition.json \
    --input data/input/function_calling_tests.json \
    --output data/output/function_calls.json
```

Progress goes to stderr and the results go to the output file:

```
[5/11] Reverse the string 'hello'
    -> fn_reverse_string {'s': 'hello'}
```

Errors are reported without a traceback, with exit code 1:

```
Input Error: missing.json: file not found
 hint: check the path or create the file
```

## Algorithm explanation

The output always has the same shape, so only the parts in angle brackets are generated:

```
{"name": "<NAME>", "parameters": {"a": <VALUE>, "b": <VALUE>}}
```

1. **Prompt.** The available functions and the request are written in Qwen's chat format and encoded ([prompt_builder.py](src/prompt_builder.py)).
2. **Forced text.** Keys and braces are known in advance, so they are appended without asking the model.
3. **Generated text.** Each value has a *rule* ([rules.py](src/rules.py)): a fixed start, a body and a fixed end. For `"a": -2.5,` these are a space, `-2.5` and `,`. The body is one of the function names, a JSON number, an integer, a boolean or the inside of a JSON string.
4. **Mask.** For each token, the rule looks at the text written so far plus that token and answers `done`, `partial` (it can still become valid) or `invalid`. Invalid tokens get a logit of minus infinity, and the highest remaining logit wins ([decoder.py](src/decoder.py)).
5. **Stop.** The value is finished when its end has been written. If the token budget runs out first, the shortest valid ending is added, so the result is valid in every case.

The text of each token comes from the model's `vocab.json`. That file uses the byte-level BPE alphabet (a space is written `Ġ`), which [vocabulary.py](src/vocabulary.py) converts back to normal text.

Checking about 150,000 tokens at every step would be slow. Tokens are therefore grouped by first character, and tokens without quotes, backslashes or control characters are known in advance to be safe inside a string. Only the remaining ones are checked one by one.

## Design decisions

- **The model chooses the function.** The name is generated under a rule that allows exactly the defined names. There are no keyword heuristics.
- **Values are generated one at a time, in schema order.** Missing arguments, extra keys and wrong types are impossible by construction.
- **Greedy selection.** The best allowed token is always taken, with no random sampling.
- **The model writes the punctuation around a value.** See the first point of [Challenges faced](#challenges-faced).
- **The token budget follows the length of the request**, so long arguments are not cut and a repeating model still stops.
- **The model is skipped when only one token is allowed.**
- **Pydantic everywhere.** Input files, the vocabulary, rules and results are validated models. The exception classes are the only ones that are not, because they must inherit from `Exception`.

## Performance analysis

Measured with Qwen3-0.6B on a Mac:

| | Result |
|---|---|
| Accuracy on the provided prompts | 11 of 11 |
| Time for the provided prompts | about 30 s, after loading the model (159 model calls) |
| Valid, correctly typed output | 240 of 240 calls generated from random logits |

On 18 deliberately difficult prompts with other functions (negative numbers, paths, empty and very long strings, emoji, regexes), 15 were correct. Known limits:

- Strings that contain double quotes may be cut or have their quotes changed.
- Rare characters that the tokenizer splits over several tokens (`龘`, for instance) cannot be written.
- `<|` in a request is changed to `< |`, so that a request cannot imitate Qwen's chat markers.

Most of the time is spent in the model. The SDK has no public key/value cache, so each new token processes the whole context again.

## Challenges faced

- **Tokens do not stop where JSON punctuation does.** The program used to force `"a": ` including the space. For Qwen, ` -` is a single token, so with the space already written the model skipped the minus sign and returned `5` for `-5`. `/home` lost its slash in the same way, because ` "/` is one token. Now the model writes the space, the opening quote and the closing punctuation itself, under the rule.
- **Function names that begin with another name.** Qwen writes `",` as one token. If only `"` were allowed after `fn_greet`, the model would be pushed towards a longer name such as `fn_greet_formally`. The end of a name is therefore `",`.
- **Backslashes in regexes.** The model tends to write `\d` or `\b` where JSON needs `\\d` or `\\b`. `\b` is valid JSON but means a backspace, and a lone `\` left only wrong continuations such as `\n`. Tokens that stop in the middle of an escape are now masked, and so are the `\b` and `\f` escapes.
- **Truncated arguments.** A fixed limit of 64 tokens cut long strings. The limit now depends on the request.

## Testing strategy

- **Provided prompts**, with the results checked by hand.
- **Other functions and prompts**, since the evaluation uses different files: integers, booleans, functions without arguments, negative and large numbers, paths, empty and long strings, accents, emoji and regexes.
- **Random logits.** The model is replaced by random numbers and the budget is made very small. Every call must still have the right keys and types and survive a JSON round trip. This tests the guarantee of the decoder separately from the quality of the model.
- **Broken input**: missing, empty, binary, malformed or deeply nested files, wrong top-level types, unsupported argument types, an unknown model and an output path that cannot be written.
- **Static checks**: `make lint` and `make lint-strict`.

## Resources

- [Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702) (Willard and Louf), on constrained decoding
- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) (Sennrich et al.), on BPE
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [The JSON format](https://www.json.org/json-en.html)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [Pyproject.toml: tool.mypy & tool.mypy.overrides](https://mypy.readthedocs.io/en/stable/config_file.html#example-pyproject-toml)

### Use of AI

Claude Code was used to review the project against the subject, to test it with edge cases, to fix the problems found that way (the start of values, escapes and the token budget in `rules.py`, `decoder.py` and `function_caller.py`) and to draft this README.
