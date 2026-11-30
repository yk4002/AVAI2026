"""Metric aggregation for report tables and figures."""
from __future__ import annotations

from dataclasses import dataclass
from statistics import mean, pstdev, stdev
from typing import Mapping

from report_assets.config import (
    STANDARD_DEVIATION_DDOF,
)


@dataclass(frozen=True)
class MetricSummary:
    """Mean and standard deviation for one run and metric."""

    mean: float
    std: float


@dataclass(frozen=True)
class RunMetrics:
    """Per-image metrics loaded from one evaluate results CSV."""

    method: str
    condition: str
    per_image: Mapping[int, Mapping[str, float]]

    def summary(self, metric: str) -> MetricSummary:
        """Return the dataset mean and population standard deviation."""
        values = [self.per_image[index][metric] for index in sorted(self.per_image)]
        if not values:
            raise ValueError(f"No {metric} values for {self.method}/{self.condition}")
        if STANDARD_DEVIATION_DDOF == 0:
            deviation = pstdev(values)
        else:
            deviation = stdev(values)
        return MetricSummary(mean(values), deviation)

