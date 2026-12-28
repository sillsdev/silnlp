from typing import List, Optional, Sequence

from .statistics import BandRule, BootstrapInterval


class IndicatorTotals:
    """A per-verse indicator over a unit of verses. A verse's deviation is how far its value falls from what the
    baselines expect of that verse, after shifting the expectations by the translation's own average offset (the
    centre)."""

    def __init__(self) -> None:
        self._weights: List[float] = []
        self._values: List[float] = []
        self._expected_weights: List[float] = []
        self._expected_values: List[float] = []
        self._expectations: List[float] = []

    def add(self, value: float, weight: float, expected: Optional[float]) -> None:
        if weight <= 0:
            return
        self._weights.append(weight)
        self._values.append(value)
        if expected is not None:
            self._expected_weights.append(weight)
            self._expected_values.append(value)
            self._expectations.append(expected)

    def total_weight(self) -> float:
        return sum(self._weights)

    def mean_offset(self) -> Optional[float]:
        if len(self._expectations) == 0:
            return None
        return self._weighted_mean(
            self._expected_weights, [v - e for v, e in zip(self._expected_values, self._expectations)]
        )

    def deviation(self, centre: Optional[float]) -> Optional[float]:
        if len(self._expectations) == 0 or centre is None:
            return None
        return self._weighted_mean(
            self._expected_weights, [v - e - centre for v, e in zip(self._expected_values, self._expectations)]
        )

    def value_cells(self, interval: BootstrapInterval) -> List[str]:
        if len(self._values) == 0:
            return ["", "", ""]
        low, high = interval.interval(self._weights, self._values)
        return [f"{self._weighted_mean(self._weights, self._values):.4f}", f"{low:.4f}", f"{high:.4f}"]

    def deviation_cells(self, interval: BootstrapInterval, band_rule: BandRule, centre: Optional[float]) -> List[str]:
        if len(self._expectations) == 0 or centre is None:
            return ["", "", "", "", ""]
        expected = [e + centre for e in self._expectations]
        deviations = [v - e for v, e in zip(self._expected_values, expected)]
        deviation = self._weighted_mean(self._expected_weights, deviations)
        low, high = interval.interval(self._expected_weights, deviations)
        return [
            f"{self._weighted_mean(self._expected_weights, expected):.4f}",
            f"{deviation:.4f}",
            f"{low:.4f}",
            f"{high:.4f}",
            band_rule.label(deviation, low, high, len(self._expectations)),
        ]

    def _weighted_mean(self, weights: Sequence[float], values: Sequence[float]) -> float:
        return sum(w * v for w, v in zip(weights, values)) / sum(weights)
