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


class NumericalError(QuantOSError):
    """A matrix violates a numerical contract beyond tolerance (e.g. not PSD, Spec 00 §5)."""


class DegenerateAssetError(QuantOSError):
    """One or more assets have variance ``<= VAR_FLOOR`` (Spec 00 Rev 1 R1).

    ``assets`` lists the offending asset ids.
    """

    def __init__(self, message: str, assets: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.assets = assets


class OptimizationError(QuantOSError):
    """A solver did not return ``optimal`` or an output violates its contract (Spec 00 §5, Spec 06)."""


class InfeasibleConstraintsError(OptimizationError):
    """The constraint set admits no portfolio (Spec 06 §5.4).

    ``diagnosis`` names the offending constraints.
    """

    def __init__(self, message: str, diagnosis: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.diagnosis = diagnosis


class NumericalWarning(UserWarning):
    """Ill-conditioned or numerically fragile computation (Spec 00 §5)."""


class ConvergenceWarning(UserWarning):
    """An iterative estimator (e.g. EM, Spec 08 §6.3) stopped before its tolerance."""


class DataIntegrityError(QuantOSError):
    """Inputs contradict a contract that upstream code guarantees, e.g. a held asset
    without a return (Spec 10 §5.3)."""
