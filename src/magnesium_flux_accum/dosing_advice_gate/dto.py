"""Data contracts for the partial-assay dosing advice readiness gate."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class AdviceStatus(str, Enum):
    """Readiness disposition for a refining flux dosing recommendation."""

    READY = "READY"
    PROVISIONAL = "PROVISIONAL"
    WAITING = "WAITING"


@dataclass(frozen=True)
class DosingAdvicePolicy:
    """Tunable thresholds deciding when partial assay coverage may drive dosing.

    Purge pads and samples beyond the sampling deadline (watermark) never count toward
    coverage and therefore can never move the readiness decision or the advice itself.
    """

    expected_hearths: tuple[str, ...] = ("H01", "H02", "H03", "H04")
    min_samples_per_hearth: int = 2
    min_coverage_ratio: float = 0.75
    deadline_ms: int | None = None
    provisional_min_samples: int = 1

    def to_dict(self) -> dict[str, Any]:
        """Serialize policy thresholds into JSON-compatible primitives."""
        return {
            "expected_hearths": list(self.expected_hearths),
            "min_samples_per_hearth": self.min_samples_per_hearth,
            "min_coverage_ratio": self.min_coverage_ratio,
            "deadline_ms": self.deadline_ms,
            "provisional_min_samples": self.provisional_min_samples,
        }


@dataclass(frozen=True)
class DosingAdvice:
    """Flux dosing recommendation paired with an explicit readiness rationale."""

    status: AdviceStatus
    epoch_version: int
    flux_ratio_recommendation: tuple[float, float, float]
    base_flux_ratio: tuple[float, float, float]
    confidence: float
    total_active_samples: int
    covered_hearths: tuple[str, ...]
    expected_hearths: tuple[str, ...]
    missing_hearths: tuple[str, ...]
    coverage_ratio: float
    overdue: bool
    rationale: tuple[str, ...] = field(default_factory=tuple)
    advice_basis: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the advice decision into JSON-compatible primitives."""
        return {
            "status": self.status.value,
            "epoch_version": self.epoch_version,
            "flux_ratio_recommendation": list(self.flux_ratio_recommendation),
            "base_flux_ratio": list(self.base_flux_ratio),
            "confidence": round(self.confidence, 6),
            "total_active_samples": self.total_active_samples,
            "covered_hearths": list(self.covered_hearths),
            "expected_hearths": list(self.expected_hearths),
            "missing_hearths": list(self.missing_hearths),
            "coverage_ratio": round(self.coverage_ratio, 6),
            "overdue": self.overdue,
            "rationale": list(self.rationale),
            "advice_basis": dict(self.advice_basis),
        }
