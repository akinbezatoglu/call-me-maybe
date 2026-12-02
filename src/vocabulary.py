"""Token id <-> text mapping built from the model's vocab.json.

vocab.json maps every token to its id, but it writes a token's bytes
in the byte-level BPE alphabet of GPT-2: every byte is shown as one
printable character (a space is "Ġ", a newline "Ċ"). Decoding a token
therefore means: characters -> bytes -> UTF-8 text.
"""

from collections.abc import Iterable
from pathlib import Path
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    TypeAdapter,
    ValidationError,
)

from .errors import InputError, ModelError
from .io_utils import load_json

IdArray = NDArray[np.int64]

NO_IDS: IdArray = np.array([], dtype=np.int64)

# vocab.json must be a non-empty {token: id} object with ids >= 0.
TokenId = Annotated[int, Field(strict=True, ge=0)]
TokenMap = Annotated[dict[StrictStr, TokenId], Field(min_length=1)]
TOKEN_MAP = TypeAdapter(TokenMap)


def bytes_to_unicode() -> dict[int, str]:
    """Return the byte -> character table of byte-level BPE.

    Printable bytes keep their own character. The others (space,
    newline, control bytes...) are given the characters from chr(256)
    on, in byte order, so the space byte 32 becomes chr(288) == "Ġ".
    """
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    table = {byte: chr(byte) for byte in printable}
    shift = 0
    for byte in range(256):
        if byte not in table:
            table[byte] = chr(256 + shift)
            shift += 1
    return table


def decode_token(token: str, byte_decoder: dict[str, int]) -> str | None:
    """Return the text of one vocab.json token.

    Returns None when the bytes are not whole UTF-8 characters (half of
    an emoji, for instance): such a token cannot be checked against a
    rule on its own, so it is never allowed.
    """
    try:
        return bytes(byte_decoder[char] for char in token).decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return None


def _to_ids(ids: list[int]) -> IdArray:
    return np.array(ids, dtype=np.int64)


class Vocabulary(BaseModel):
    """Decoded vocabulary plus the token groups used by the rules.

    Attributes:
        texts: texts[i] is the text of token i; "" for special tokens
            (they are not in vocab.json) and for undecodable ones.
        by_first_char: Token ids grouped by their first character.
        plain_string_ids: Tokens that can always go inside a JSON
            string: no quote, backslash or control character.
        special_string_ids: Tokens with a quote or a backslash but no
            control character: they may escape or close a string.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    texts: list[str]
    by_first_char: dict[str, IdArray]
    plain_string_ids: IdArray
    special_string_ids: IdArray

    @classmethod
    def from_token_map(cls, token_to_id: dict[str, int]) -> "Vocabulary":
        """Build the vocabulary from the validated vocab.json mapping.

        Args:
            token_to_id: Byte-level token -> token id (ids >= 0).

        Returns:
            A ready to use vocabulary.
        """
        byte_decoder = {char: b for b, char in bytes_to_unicode().items()}
        texts = [""] * (max(token_to_id.values()) + 1)
        groups: dict[str, list[int]] = {}
        plain: list[int] = []
        special: list[int] = []
        for token, token_id in token_to_id.items():
            text = decode_token(token, byte_decoder)
            if not text:
                continue
            texts[token_id] = text
            groups.setdefault(text[0], []).append(token_id)
            if any(ord(char) < 0x20 for char in text):
                continue
            if '"' in text or "\\" in text:
                special.append(token_id)
            else:
                plain.append(token_id)
        return cls(
            texts=texts,
            by_first_char={char: _to_ids(ids) for char, ids in groups.items()},
            plain_string_ids=_to_ids(plain),
            special_string_ids=_to_ids(special),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "Vocabulary":
        """Load and validate vocab.json.

        Raises:
            ModelError: If the file cannot be read or has the wrong shape.
        """
        try:
            token_to_id = TOKEN_MAP.validate_python(load_json(Path(path)))
        except InputError as err:
            raise ModelError(
                f"cannot load vocabulary: {err.detail}", context=str(path)
            ) from None
        except ValidationError:
            raise ModelError(
                "vocabulary file has an unexpected format", context=str(path)
            ) from None
        return cls.from_token_map(token_to_id)

    def starting_with(self, chars: Iterable[str]) -> IdArray:
        """Return the ids of all tokens whose text starts with one of chars."""
        groups = [
            self.by_first_char[c] for c in chars if c in self.by_first_char
        ]
        return np.concatenate(groups) if groups else NO_IDS
