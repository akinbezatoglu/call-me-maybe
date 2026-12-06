"""Rules for the values the model is allowed to write.

Every generated value is a *start*, a *body* and an *end*::

    {"name": "fn_greet",     start: ' "'   body: fn_greet   end: '",'
    "a": -2.5,               start: ' '    body: -2.5       end: ','
    "s": "hello"}}           start: ' "'   body: hello      end: '"}}'

The end starts with a character the body cannot contain, so it tells
the decoder exactly where the value stops.

The start and the end are fixed, but the model still writes them
itself, because its tokens do not stop where the JSON punctuation
does: ' -', ' "/', '",' and '"}}' are all single tokens. Forcing the
space before a number would make ' -' impossible to pick, and the
model would then write 5 instead of -5.

While a value is being written, its text is in one of three states:

    "done"      the start, a complete body and the whole end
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
    """What one value may look like: a start, a body and an end.

    Subclasses describe the body; this class handles the start, the
    end and the three states.

    Attributes:
        start: Text that must come before the body: ' ' or ' "'.
        end: Text that must follow the body, e.g. '",', "," or "}}".
    """

    model_config = ConfigDict(frozen=True)

    start: str = ""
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
        if not text.startswith(self.start):
            return "partial" if self.start.startswith(text) else "invalid"
        rest = text[len(self.start):]
        written = self._end_written(rest)
        if written == len(self.end):
            return "done"
        if written is not None or self.is_body_prefix(rest):
            return "partial"
        return "invalid"

    def finish(self, text: str) -> str:
        """Return the shortest text that makes a partial text done."""
        if not text.startswith(self.start):
            return self.start[len(text):] + self.complete_body("") + self.end
        rest = text[len(self.start):]
        written = self._end_written(rest)
        if written is not None:
            return self.end[written:]
        return self.complete_body(rest) + self.end

    def body(self, text: str) -> str:
        """Return a done text without its start and its end."""
        return text[len(self.start): len(text) - len(self.end)]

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

    def _end_written(self, rest: str) -> int | None:
        """Return how much of the end follows a complete body, if any.

        Args:
            rest: The text written after the start.
        """
        for size in range(len(self.end), 0, -1):
            body = rest[: len(rest) - size]
            if rest.endswith(self.end[:size]) and self.is_body(body):
                return size
        return None


class PatternRule(Rule):
    """A body described by a regular expression.

    Python's re module only tells whether a text matches completely,
    not whether it is the beginning of a match. FILLERS bridges the
    gap: short suffixes that complete any valid beginning of the
    pattern ("-" + "0", "1." + "0", "1e" + "0"). A text is a beginning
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
    escapes are limited to \\" \\\\ \\/ \\n \\r \\t. The JSON escapes \\b
    (backspace) and \\f (form feed) are left out on purpose: nobody asks
    for those characters, but the model writes \\b when it means the
    regex word boundary, which has to be \\\\b in JSON.

    "" is the only filler, so a token may not stop in the middle of an
    escape. A lone backslash would be a trap: the model writes it to
    start the regex \\d, "d" is then masked, and the result is \\n.
    Nothing is lost, as every escape is also a token of its own.
    """

    PATTERN = re.compile(r'(?:[^"\\\x00-\x1f]|\\["\\/nrt])*')
    FILLERS = ("",)

    def candidates(
        self, text: str, vocab: Vocabulary
    ) -> tuple[IdArray, IdArray]:
        """Skip the check for plain tokens inside the string.

        After a complete body, any token without a quote, a backslash
        or a control character keeps the body complete, so only the
        tokens containing a quote or a backslash need check().
        """
        if text.startswith(self.start) and self.is_body(
            text[len(self.start):]
        ):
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
