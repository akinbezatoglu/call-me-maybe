"""Custom exception hierarchy for the Call Me Maybe project."""

from pathlib import Path
from typing import ClassVar


class CallMeMaybeError(Exception):
    """Base class for all project-specific errors."""

    label: ClassVar[str] = "Error"

    def __init__(
        self,
        detail: str,
        *,
        context: str | None = None,
        hint: str | None = None,
    ) -> None:
        """Store the error details.

        Args:
            detail: What went wrong.
            context: Where it went wrong (file path, prompt, etc.).
            hint: Optinal suggestion for the user.
        """
        super().__init__(detail)
        self.detail = detail
        self.context = context
        self.hint = hint

    def __str__(self) -> str:
        """Return the formatted, user-facing error message."""
        message = f"{self.label}: "
        if self.context:
            message += f"{self.context}: "
        message += self.detail
        if self.hint:
            message += f"\n hint: {self.hint}"
        return message


class InputError(CallMeMaybeError):
    """Raised when an input file cannot be read or is invalid."""

    label: ClassVar[str] = "Input Error"

    def __init__(
        self,
        path: str | Path,
        detail: str,
        *,
        hint: str | None = None,
    ) -> None:
        """Store the offending input path and error details.

        Args:
            path: Path of the input file that caused the error.
            detail: What went wrong.
            hint: Optional suggestion for the user.
        """

        self.path = Path(path)
        super().__init__(detail, context=str(self.path), hint=hint)


class OutputError(CallMeMaybeError):
    """Raised when the output directory or file cannot be written."""

    label: ClassVar[str] = "Output Error"

    def __init__(
        self,
        path: str | Path,
        detail: str,
        *,
        hint: str | None = None,
    ) -> None:
        """Store the output path and error details.

        Args:
            path: Path of the output file or directory.
            detail: What went wrong.
            hint: Optional suggestion for the user.
        """

        self.path = Path(path)
        super().__init__(detail, context=str(self.path), hint=hint)


class ModelError(CallMeMaybeError):
    """Raised when the language model cannot be loaded or queried."""

    label: ClassVar[str] = "Model Error"
