"""The constrained decoding loop: logits -> mask -> best allowed token."""

import sys

import numpy as np
from pydantic import BaseModel, Field

from .llm import LanguageModel
from .rules import Rule
from .vocabulary import IdArray, Vocabulary


class ConstrainedDecoder(BaseModel):
    """Writes one value token by token under a rule.

    Attributes:
        llm: The language model.
        vocab: Decoded vocabulary of that model.
        max_tokens: Token budget per value; when it runs out the value
            is closed with Rule.finish, so generation always ends.
        verbose: Print every decision on stderr.
        model_calls: How many times the model was asked (statistics).
    """

    llm: LanguageModel
    vocab: Vocabulary
    max_tokens: int = Field(default=64, gt=0)
    verbose: bool = False
    model_calls: int = 0

    def force(self, context: list[int], text: str) -> None:
        """Append fixed text (JSON punctuation, keys...) to the context."""
        context.extend(self.llm.encode(text))
        self._log(f"forced    {text!r}")

    def generate(self, context: list[int], rule: Rule) -> str:
        """Write one value; the context is extended in place.

        Args:
            context: Prompt + JSON written so far (token ids).
            rule: What the value may look like.

        Returns:
            The body of the value, without its end.
        """
        text = ""
        for _ in range(self.max_tokens):
            if rule.check(text) == "done":
                return rule.body(text)
            allowed = self.allowed_ids(text, rule)
            if allowed.size == 0:
                break
            token = self.pick(context, allowed)
            piece = self.vocab.texts[token]
            context.append(token)
            text += piece
            self._log(f"generated {piece!r}  ({allowed.size} allowed)")
        ending = rule.finish(text)
        if ending:
            self.force(context, ending)
        return rule.body(text + ending)

    def allowed_ids(self, text: str, rule: Rule) -> IdArray:
        """Return every token that keeps the value valid."""
        sure, unsure = rule.candidates(text, self.vocab)
        texts = self.vocab.texts
        checked = [
            token
            for token in unsure.tolist()
            if rule.check(text + texts[token]) != "invalid"
        ]
        return np.concatenate([sure, np.array(checked, dtype=np.int64)])

    def pick(self, context: list[int], allowed: IdArray) -> int:
        """Return the allowed token the model likes best.

        This is the masking step: every other token gets a logit of
        -inf, then the highest logit wins. When only one token is
        allowed the model is not asked at all.
        """
        if allowed.size == 1:
            return int(allowed[0])
        logits = np.asarray(self.llm.logits(context), dtype=np.float64)
        self.model_calls += 1
        allowed = allowed[allowed < logits.size]
        masked = np.full_like(logits, -np.inf)
        masked[allowed] = logits[allowed]
        return int(np.argmax(masked))

    def _log(self, message: str) -> None:
        if self.verbose:
            print(f"    {message}", file=sys.stderr)
