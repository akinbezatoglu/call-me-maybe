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


# Tokens a value may use on top of the length of the request: room for
# the punctuation, for escapes and for text that is not a plain copy.
EXTRA_TOKENS = 48


def value_rule(param_type: ParamType, separator: str) -> Rule:
    """Return the rule for what follows `"key":`, separator included."""
    if param_type == "string":
        return StringRule(start=' "', end='"' + separator)
    if param_type == "boolean":
        return ChoiceRule(
            options=("true", "false"), start=" ", end=separator
        )
    if param_type == "integer":
        return IntegerRule(start=" ", end=separator)
    return NumberRule(start=" ", end=separator)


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
        """Generate the function call for one prompt.

        The token budget of a value grows with the request, so an
        argument copied from a long request is not cut short.
        """
        request = self._prompt.request_block(user_prompt)
        request_ids = self.decoder.llm.encode(request)
        context = self._system_ids + request_ids
        max_tokens = len(request_ids) + EXTRA_TOKENS
        function = self._choose_function(context, max_tokens)
        parameters = self._fill_parameters(context, function, max_tokens)
        return FunctionCall(
            prompt=user_prompt, name=function.name, parameters=parameters
        )

    def _choose_function(
        self, context: list[int], max_tokens: int
    ) -> FunctionDefinition:
        """Let the model pick one of the function names.

        The rule ends with '",' rather than '"' because the tokenizer
        writes '",' as one token: masking it would push the model to
        keep writing (fn_greet -> fn_greet_formally).
        """
        self.decoder.force(context, '{"name":')
        names = tuple(function.name for function in self.functions)
        rule = ChoiceRule(options=names, start=' "', end='",')
        name = self.decoder.generate(context, rule, max_tokens)
        return next(f for f in self.functions if f.name == name)

    def _fill_parameters(
        self,
        context: list[int],
        function: FunctionDefinition,
        max_tokens: int,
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
            self.decoder.force(context, f"{key}:")
            rule = value_rule(spec.type, separator)
            body = self.decoder.generate(context, rule, max_tokens)
            parameters[name] = parse_value(body, spec.type)
        return parameters
