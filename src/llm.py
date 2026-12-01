"""Thin wrapper around llm_sdk.Small_LLM_Model."""

from typing import Any

from pydantic import BaseModel, ConfigDict

from .errors import ModelError
from .vocabulary import Vocabulary

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


class LanguageModel(BaseModel):
    """Everything the decoder needs from the model.

    Attributes:
        backend: An object with encode, get_logits_from_input_ids
            and get_path_to_vocab_file.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    backend: Any

    @classmethod
    def load(cls, model_name: str = DEFAULT_MODEL) -> "LanguageModel":
        """Load a model through the SDK.

        Raises:
            ModelError: If the SDK or the weights cannot be loaded.
        """
        try:
            from llm_sdk import Small_LLM_Model
        except ImportError as err:
            raise ModelError(
                f"cannot import llm_sdk: {err}", hint="run 'uv sync' first"
            ) from None
        try:
            backend = Small_LLM_Model(model_name)
        except Exception as err:
            raise ModelError(
                f"cannot load model '{model_name}': {err}",
                hint="check your internet connection or the "
                "Hugging Face cache (~/.cache/huggingface)",
            ) from None
        return cls(backend=backend)

    def encode(self, text: str) -> list[int]:
        """Text -> token ids (no special tokens added)."""
        if not text:
            return []
        try:
            tensor = self.backend.encode(text)
            return [int(token) for token in tensor[0].tolist()]
        except Exception as err:
            raise ModelError(f"tokenization failed: {err}") from None

    def logits(self, input_ids: list[int]) -> list[float]:
        """Raw next-token logits for input_ids."""
        try:
            values = self.backend.get_logits_from_input_ids(input_ids)
            return [float(v) for v in values]
        except Exception as err:
            raise ModelError(f"model inference failed: {err}") from None

    def vocabulary(self) -> Vocabulary:
        """Load and decode the model vocabulary."""
        try:
            path = str(self.backend.get_path_to_vocab_file())
        except Exception as err:
            raise ModelError(f"cannot locate vocab file: {err}") from None
        return Vocabulary.from_file(path)
