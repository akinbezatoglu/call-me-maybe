"""Builds the text the model reads before it starts writing JSON.

The prompt follows the Qwen3 chat template::

    <|im_start|>system
    <instructions and available functions><|im_end|>
    <|im_start|>user
    <request><|im_end|>
    <|im_start|>assistant
    <think>

    </think>

The system block does not depend on the request, so the caller can
encode it once and reuse its token ids for every prompt.
"""

from pydantic import BaseModel

from .models import FunctionDefinition

SYSTEM_TEMPLATE = """\
You are a function calling assistant. Pick the ONE function that best \
answers the user's request and extract its arguments from the request.
Reply with a JSON object: \
{{"name": <function name>, "parameters": {{<argument>: <value>}}}}

Rules:
- Copy text arguments exactly as written in the request, without the \
surrounding quotes.
- Keep every argument short and never repeat yourself.
- Numbers are plain JSON numbers.
- A regex argument is the shortest pattern that does the job: plain \
characters and simple classes like [abc] or [0-9]+, no groups, no |.

Available functions:
{functions}"""

ASSISTANT_START = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def chat_turn(role: str, content: str) -> str:
    """Wrap one message in Qwen's chat markers."""
    return f"<|im_start|>{role}\n{content}<|im_end|>\n"


def describe(function: FunctionDefinition) -> str:
    """Describe one function: signature, description, argument notes."""
    line = f"- {function.signature()}"
    if function.description:
        line += f": {function.description}"
    notes = [
        f"    {name}: {spec.description}"
        for name, spec in function.parameters.items()
        if spec.description
    ]
    return "\n".join([line, *notes])


class PromptBuilder(BaseModel):
    """Renders the Qwen chat template for a request.

    Attributes:
        functions: Functions offered to the model.
    """

    functions: list[FunctionDefinition]

    def system_block(self) -> str:
        """Return the part of the prompt shared by every request."""
        functions = "\n".join(describe(f) for f in self.functions)
        return chat_turn("system", SYSTEM_TEMPLATE.format(functions=functions))

    def request_block(self, user_prompt: str) -> str:
        """Return the per-request part, up to where the answer starts.

        "<|" is broken up so a request cannot open a fake chat turn.
        """
        safe_prompt = user_prompt.replace("<|", "< |")
        return chat_turn("user", safe_prompt) + ASSISTANT_START
