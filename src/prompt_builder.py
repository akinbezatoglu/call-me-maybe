"""Builds the text the model reads before it starts writing JSON."""

from pydantic import BaseModel

from .models import FunctionDefinition


class PromptBuilder(BaseModel):
    """Renders the Qwen chat template for a request.

    Attributes:
        functions: Functions offered to the model.
    """

    functions: list[FunctionDefinition]

    def describe_functions(self) -> str:
        """One line per function: signature and description."""
        lines: list[str] = []
        for function in self.functions:
            line = f"- {function.signature()}: {function.description}"
            for name, spec in function.parameters.items():
                if spec.description:
                    line += f"\n    {name}: {spec.description}"
            lines.append(line)
        return "\n".join(lines)

    def system_block(self) -> str:
        """Part of the prompt shared by every request."""
        system = f"You are a function calling assistant. \
        Available functions: {self.describe_functions()}"
        return f"<|im_start|>system\n{system}<|im_end|>\n"

    def request_block(self, user_prompt: str) -> str:
        """Per-request part, ending where the assistant answer starts.

        The empty <think> block tells Qwen3 to skip its reasoning
        mode and answer directly.
        """
        return (
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
