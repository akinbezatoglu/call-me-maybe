"""Turns one natural language prompt into one FunctionCall.

The JSON object is written in a fixed order; only the function name
and the argument values are chosen by the model::

    {"name": "<NAME>", "parameters": {"a": <VALUE>, "b": <VALUE>}}
"""

import json
from typing import Any

from pydantic import BaseModel, PrivateAttr

from .decoder import ConstrainedDecoder
from .models import FunctionCall, FunctionDefinition, JsonScalar, ParamType
from .prompt_builder import PromptBuilder
from .rules import ChoiceRule, IntegerRule, NumberRule, Rule, StringRule


def value_rule(param_type: ParamType, separator: str) -> Rule:
    """Return the rule for one argument value and its separator.

    The opening quote of a string is forced together with its key, so
    a string rule ends with the closing quote plus the separator.
    """
    if param_type == "string":
        return StringRule(end='"' + separator)
    if param_type == "boolean":
        return ChoiceRule(options=("true", "false"), end=separator)
    if param_type == "integer":
        return IntegerRule(end=separator)
    return NumberRule(end=separator)


def parse_value(body: str, param_type: ParamType) -> JsonScalar:
    """Turn the body written by the model into a Python value."""
    if param_type == "string":
        return str(json.loads(f'"{body}"'))
    if param_type == "boolean":
        return body == "true"
    if param_type == "integer":
        return int(body)
    return float(body)


class FunctionCaller(BaseModel):
    """Generates function calls for prompts.

    Attributes:
        decoder: The constrained decoder.
        functions: Available functions.
    """

    decoder: ConstrainedDecoder
    functions: list[FunctionDefinition]
    _prompt: PromptBuilder = PrivateAttr()
    _system_ids: list[int] = PrivateAttr(default_factory=list)

    def model_post_init(self, context: Any, /) -> None:
        """Encode the system block once; it is shared by every prompt."""
        self._prompt = PromptBuilder(functions=self.functions)
        system = self._prompt.system_block()
        self._system_ids = self.decoder.llm.encode(system)

    def call(self, user_prompt: str) -> FunctionCall:
        """Generate the function call for one prompt."""
        request = self._prompt.request_block(user_prompt)
        context = self._system_ids + self.decoder.llm.encode(request)
        function = self._choose_function(context)
        parameters = self._fill_parameters(context, function)
        return FunctionCall(
            prompt=user_prompt, name=function.name, parameters=parameters
        )

    def _choose_function(self, context: list[int]) -> FunctionDefinition:
        """Let the model pick one of the function names.

        The rule ends with '",' rather than '"' because the tokenizer
        writes '",' as one token: masking it would push the model to
        keep writing (fn_greet -> fn_greet_formally).
        """
        self.decoder.force(context, '{"name": "')
        names = tuple(function.name for function in self.functions)
        rule = ChoiceRule(options=names, end='",')
        name = self.decoder.generate(context, rule)
        return next(f for f in self.functions if f.name == name)

    def _fill_parameters(
        self, context: list[int], function: FunctionDefinition
    ) -> dict[str, JsonScalar]:
        """Write the "parameters" object, one argument after the other.

        The last value ends with "}}", closing both objects, so the
        model can use the "}}" token it would naturally write.
        """
        self.decoder.force(context, ' "parameters": {')
        if not function.parameters:
            self.decoder.force(context, "}}")
            return {}
        parameters: dict[str, JsonScalar] = {}
        last = len(function.parameters) - 1
        for index, (name, spec) in enumerate(function.parameters.items()):
            key = json.dumps(name) if index == 0 else " " + json.dumps(name)
            separator = "}}" if index == last else ","
            parameters[name] = self._write_value(
                context, key, spec.type, separator
            )
        return parameters

    def _write_value(
        self,
        context: list[int],
        key: str,
        param_type: ParamType,
        separator: str,
    ) -> JsonScalar:
        """Write `key: value` and its separator; return the value."""
        opening = '"' if param_type == "string" else ""
        self.decoder.force(context, f"{key}: {opening}")
        rule = value_rule(param_type, separator)
        body = self.decoder.generate(context, rule)
        return parse_value(body, param_type)
