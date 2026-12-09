from typing import Sequence, Tuple

import numpy as np


class BootstrapInterval:
    """95% percentile bootstrap of a token-weighted mean, resampling whole verses (Koehn 2004)."""

    def __init__(self, samples: int, rng: np.random.Generator) -> None:
        self._samples = samples
        self._rng = rng

    def interval(self, weights: Sequence[float], values: Sequence[float]) -> Tuple[float, float]:
        weights_arr = np.asarray(weights, dtype=float)
        values_arr = np.asarray(values, dtype=float)
        resampled = self._rng.integers(0, len(values_arr), size=(self._samples, len(values_arr)))
        means = np.sum(weights_arr[resampled] * values_arr[resampled], axis=1) / np.sum(weights_arr[resampled], axis=1)
        low, high = np.percentile(means, [2.5, 97.5])
        return float(low), float(high)


class BandRule:
    """Labels a deviation from the expected score. Being significantly below expected is not enough on its own: big
    units have intervals so narrow that trivial differences are significant, so the deviation must also exceed the
    tolerance."""

    def __init__(self, tolerance: float, min_verses: int = 3) -> None:
        self._tolerance = tolerance
        self._min_verses = min_verses

    def label(self, deviation: float, low: float, high: float, num_verses: int) -> str:
        # A bootstrap over one or two verses has a degenerate interval, which would look falsely certain.
        if num_verses < self._min_verses:
            return "too few verses"
        if high < 0:
            return "below expected" if deviation < -self._tolerance else "slightly below"
        if low > 0:
            return "above expected"
        return "as expected"
