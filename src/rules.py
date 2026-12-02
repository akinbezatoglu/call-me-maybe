"""Rules for the values the model is allowed to write.

Every generated value is a *body* followed by an *end*::

    {"name": "fn_greet",     body: fn_greet    end: ",
    "a": 2.5,                body: 2.5         end: ,
    "s": "hello"}}           body: hello       end: "}}

(the opening quote of a string is forced together with its key).
The end starts with a character the body cannot contain, so it tells
the decoder exactly where the value stops. It holds all the
punctuation that follows the value, so the model can write it with
the tokens it would naturally choose, such as '",' or "}}".

While a value is being written, its text is in one of three states:

    "done"      a complete body followed by the whole end
    "partial"   not done yet, but more text can still make it done
    "invalid"   can never become done: the token is masked out
"""

import re
from abc import abstractmethod
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from .vocabulary import NO_IDS, IdArray, Vocabulary

State = Literal["invalid", "partial", "done"]


class Rule(BaseModel):
    """What one value may look like: a body and the end that closes it.

    Subclasses describe the body; this class handles the end and the
    three states.

    Attributes:
        end: Text that must follow the body, e.g. '",', "," or "}}".
    """

    model_config = ConfigDict(frozen=True)

    end: str = Field(min_length=1)

    @abstractmethod
    def is_body(self, text: str) -> bool:
        """Return True if text is a complete body."""

    @abstractmethod
    def is_body_prefix(self, text: str) -> bool:
        """Return True if text is the beginning of a complete body."""

    @abstractmethod
    def complete_body(self, text: str) -> str:
        """Return the shortest text that turns a body prefix into a body."""

    def check(self, text: str) -> State:
        """Classify the text written so far for this value."""
        written = self._end_written(text)
        if written == len(self.end):
            return "done"
        if written is not None or self.is_body_prefix(text):
            return "partial"
        return "invalid"

    def finish(self, text: str) -> str:
        """Return the shortest text that makes a partial text done."""
        written = self._end_written(text)
        if written is not None:
            return self.end[written:]
        return self.complete_body(text) + self.end

    def body(self, text: str) -> str:
        """Return a done text without its end."""
        return text[: len(text) - len(self.end)]

    def candidates(
        self, text: str, vocab: Vocabulary
    ) -> tuple[IdArray, IdArray]:
        """Sort the vocabulary before the exact, token by token check.

        A token can only be allowed if its first character is, so only
        the tokens starting with an allowed character are kept.

        Returns:
            (sure, unsure): tokens known to be allowed, and tokens that
            still need check(). Every other token is invalid.
        """
        first_chars = {
            char
            for char in vocab.by_first_char
            if self.check(text + char) != "invalid"
        }
        return NO_IDS, vocab.starting_with(first_chars)

    def _end_written(self, text: str) -> int | None:
        """Return how much of the end follows a complete body, if any."""
        for size in range(len(self.end), 0, -1):
            body = text[: len(text) - size]
            if text.endswith(self.end[:size]) and self.is_body(body):
                return size
        return None


class PatternRule(Rule):
    """A body described by a regular expression.

    Python's re module only tells whether a text matches completely,
    not whether it is the beginning of a match. FILLERS bridges the
    gap: short suffixes that complete any valid beginning of the
    pattern ("-" + "0", "1." + "0", "\\" + "n"). A text is a beginning
    of a match when it matches with one of them appended.
    """

    PATTERN: ClassVar[re.Pattern[str]]
    FILLERS: ClassVar[tuple[str, ...]]

    def is_body(self, text: str) -> bool:
        """Return True if text matches the whole pattern."""
        return self.PATTERN.fullmatch(text) is not None

    def is_body_prefix(self, text: str) -> bool:
        """Return True if a filler completes text into a match."""
        return any(self.is_body(text + filler) for filler in self.FILLERS)

    def complete_body(self, text: str) -> str:
        """Return the first filler that completes text into a match."""
        fillers = (f for f in self.FILLERS if self.is_body(text + f))
        return next(fillers, "")


class NumberRule(PatternRule):
    """A JSON number such as 2, -0.5 or 1e10.

    The exponent is limited to two digits so float() never gives inf.
    """

    PATTERN = re.compile(
        r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]{1,2})?"
    )
    FILLERS = ("", "0")


class IntegerRule(PatternRule):
    """A JSON number without fraction or exponent."""

    PATTERN = re.compile(r"-?(?:0|[1-9][0-9]*)")
    FILLERS = ("", "0")


class StringRule(PatternRule):
    """The inside of a JSON string.

    Raw quotes, backslashes and control characters are not allowed;
    escapes are limited to \\" \\\\ \\/ \\b \\f \\n \\r \\t.
    """

    PATTERN = re.compile(r'(?:[^"\\\x00-\x1f]|\\["\\/bfnrt])*')
    FILLERS = ("", "n")

    def candidates(
        self, text: str, vocab: Vocabulary
    ) -> tuple[IdArray, IdArray]:
        """Skip the check for plain tokens when no escape is open.

        After a complete body, any token without a quote, a backslash
        or a control character keeps the body complete, so only the
        tokens containing a quote or a backslash need check().
        """
        if self.is_body(text):
            return vocab.plain_string_ids, vocab.special_string_ids
        return super().candidates(text, vocab)


class ChoiceRule(Rule):
    """A body that is one of a few fixed texts (function names, booleans).

    No regex is needed: being the beginning of an option is a plain
    startswith() test.

    Attributes:
        options: The allowed bodies.
    """

    options: tuple[str, ...] = Field(min_length=1)

    def is_body(self, text: str) -> bool:
        """Return True if text is one of the options."""
        return text in self.options

    def is_body_prefix(self, text: str) -> bool:
        """Return True if some option starts with text."""
        return any(option.startswith(text) for option in self.options)

    def complete_body(self, text: str) -> str:
        """Return the shortest rest of an option that starts with text."""
        rests = [o[len(text):] for o in self.options if o.startswith(text)]
        return min(rests, key=len, default="")
