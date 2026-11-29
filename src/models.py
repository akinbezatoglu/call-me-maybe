"""Pydantic data models shared by the whole project."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

ParamType = Literal["number", "integer", "string", "boolean"]
JsonScalar = int | float | str | bool


class ParameterSpec(BaseModel):
    """Type description of a single argument or return value."""

    model_config = ConfigDict(extra="ignore")
    type: ParamType
    description: str | None = None


class FunctionDefinition(BaseModel):
    """A function the model is allowed to call."""

    model_config = ConfigDict(extra="ignore")

    name: str = Field(min_length=1, max_length=1024)
    description: str | None = None
    parameters: dict[str, ParameterSpec] = Field(default_factory=dict)
    returns: ParameterSpec | None = None

    @field_validator("name")
    @staticmethod
    def name_is_printable(value: str) -> str:
        """Reject names that cannot be written safely inside JSON."""
        if any(ch in value for ch in '"\\') or not value.isprintable():
            raise ValueError("function name contains forbidden characters")
        return value

    def signature(self) -> str:
        """Return a short human readable signature for the prompt.

        Returns:
            Something like fn_add_numbers(a: number, b: number) -> number.
        """
        params = ", ".join(
            f"{name}: {spec.type}" for name, spec in self.parameters.items()
        )
        result = f"{self.name}({params})"
        if self.returns is not None:
            result += f" -> {self.returns.type}"
        return result


class PromptItem(BaseModel):
    """One natural language request read from the input file."""

    model_config = ConfigDict(extra="ignore")

    prompt: str


class FunctionCall(BaseModel):
    """One entry of the output file."""

    model_config = ConfigDict(extra="forbid")

    prompt: str
    name: str
    parameters: dict[str, JsonScalar]
