"""Typed exceptions and warnings shared across the package."""

from __future__ import annotations

from typing import Any


class QuantOSError(Exception):
    """Base class for all package errors."""


class ConfigurationError(QuantOSError):
    """Missing or invalid configuration (e.g. an API key not set)."""


class InsufficientDataError(QuantOSError):
    """A computation needs more observations than are available (Spec 00 §4.3)."""


class DataQualityError(QuantOSError):
    """A data-quality check failed with severity ``error`` and aborted a run."""


class ProviderError(QuantOSError):
    """A data vendor returned an error or an unparseable response."""


class IngestionError(QuantOSError):
    """An ingestion run failed. ``report`` carries the logged run summary."""

    def __init__(self, message: str, report: Any = None) -> None:
        super().__init__(message)
        self.report = report


class NumericalWarning(UserWarning):
    """Ill-conditioned or numerically fragile computation (Spec 00 §5)."""
