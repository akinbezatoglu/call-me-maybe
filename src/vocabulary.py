"""Token id <-> text mapping built from the model's vocab.json."""

from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from .errors import ModelError
from .io_utils import load_json

IdArray = NDArray[np.int64]

NUMBER_CHARS = frozenset("0123456789-+.eE,}")


def bytes_to_unicode() -> dict[int, str]:
    """Return byte -> unicode character table."""
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    table: dict[int, str] = {b: chr(b) for b in printable}
    shift = 0
    for byte in range(256):
        if byte not in table:
            table[byte] = chr(256 + shift)
            shift += 1
    return table


def _to_ids(ids: list[int]) -> IdArray:
    return np.array(ids, dtype=np.int64)


class Vocabulary(BaseModel):
    """Decoded vocabulary plus a few lookup tables used by the decoder.

    Attributes:
        texts: texts[i] is the text of token i.
        by_first_char: Token ids grouped by their first character.
        plain_string_ids: Tokens that can always appear inside a JSON string.
        special_string_ids: Tokens containing a quote or a backslash.
        number_ids: Tokens made only of characters a number can use.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    texts: list[str]
    by_first_char: dict[str, IdArray]
    plain_string_ids: IdArray
    special_string_ids: IdArray
    number_ids: IdArray

    @classmethod
    def from_token_map(cls, token_to_id: dict[str, int]) -> "Vocabulary":
        """Build the vocabulary from the raw vocab.json mapping.

        Args:
            token_to_id: Byte-level token string -> token id.

        Returns:
            A ready to use vocabulary.
        """
        byte_decoder = {ch: b for b, ch in bytes_to_unicode().items()}
        size = max(token_to_id.values(), default=-1) + 1
        texts = [""] * size
        groups: dict[str, list[int]] = {}
        plain: list[int] = []
        special: list[int] = []
        numeric: list[int] = []
        for token, token_id in token_to_id.items():
            try:
                raw = bytes(byte_decoder[ch] for ch in token)
                text = raw.decode("utf-8")
            except (KeyError, UnicodeDecodeError):
                continue
            if not text or token_id < 0:
                continue
            texts[token_id] = text
            groups.setdefault(text[0], []).append(token_id)
            if any(ord(ch) < 0x20 for ch in text):
                continue
            if '"' in text or "\\" in text:
                special.append(token_id)
            else:
                plain.append(token_id)
            if all(ch in NUMBER_CHARS for ch in text):
                numeric.append(token_id)
        return cls(
            texts=texts,
            by_first_char={ch: _to_ids(ids) for ch, ids in groups.items()},
            plain_string_ids=_to_ids(plain),
            special_string_ids=_to_ids(special),
            number_ids=_to_ids(numeric),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "Vocabulary":
        """Load vocab.json from disk.

        Raises:
            ModelError: If the file is unusable.
        """
        try:
            raw = load_json(Path(path))
        except Exception as err:
            raise ModelError(f"cannot load vocabulary: {err}") from None
        if not isinstance(raw, dict):
            raise ModelError(
                "vocabulary file has an unexpected format", context=str(path)
            )
        raw = cast(dict[Any, Any], raw)
        if not all(
            isinstance(k, str) and isinstance(v, int) for k, v in raw.items()
        ):
            raise ModelError(
                "vocabulary file has an unexpected format", context=str(path)
            )
        return cls.from_token_map(raw)

    def text(self, token_id: int) -> str:
        """Return the text of a token."""
        if 0 <= token_id < len(self.texts):
            return self.texts[token_id]
        return ""

    def starting_with(self, chars: set[str]) -> IdArray:
        """Return all token ids whose text starts with one of chars."""
        arrays = [
            self.by_first_char[c] for c in chars if c in self.by_first_char
        ]
        if not arrays:
            return _to_ids([])
        return np.concatenate(arrays)
