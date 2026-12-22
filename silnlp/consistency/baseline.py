import csv
import logging
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest
from machine.scripture import ORIGINAL_VERSIFICATION, VerseRef

from .statistics import BandRule

LOGGER = logging.getLogger(__name__)


class BaselineScores:
    """One baseline translation's per-verse values of an indicator, centred on its own weighted mean, so that what
    remains is how much easier or harder each verse is than a typical verse of that translation."""

    def __init__(self, rows: Sequence[Dict[str, str]], column: str = "score", weight_column: str = "tokens") -> None:
        scored = [row for row in rows if row.get(column) and row.get(weight_column) and float(row[weight_column]) > 0]
        total_weight = sum(float(row[weight_column]) for row in scored)
        self._level = (
            sum(float(row[column]) * float(row[weight_column]) for row in scored) / total_weight if scored else 0.0
        )
        self._offsets: Dict[str, Tuple[VerseRef, float, float]] = {}
        for row in scored:
            vref = self._first_vref(row["reference"])
            self._offsets[str(vref)] = (vref, float(row[column]) - self._level, float(row[weight_column]))

    def is_empty(self) -> bool:
        return len(self._offsets) == 0

    def level(self) -> float:
        return self._level

    def offset_for(self, key: str) -> Optional[float]:
        entry = self._offsets.get(key)
        return None if entry is None else entry[1]

    def verses(self) -> Iterator[Tuple[str, VerseRef, float, float]]:
        for key, (vref, offset, tokens) in self._offsets.items():
            yield key, vref, offset, tokens

    # Baselines may merge different verses into ranges, so each verse range is keyed by its first verse.
    def _first_vref(self, reference: str) -> VerseRef:
        first = reference.split("-")[0] if "-" in reference.split(":")[-1] else reference
        return VerseRef.from_string(first, ORIGINAL_VERSIFICATION)


class ExpectedScores:
    """How well each verse is expected to score: the mean of the baselines' centred verse scores."""

    def __init__(self, baselines: Sequence[BaselineScores]) -> None:
        self._baselines = list(baselines)
        offsets: Dict[str, List[float]] = defaultdict(list)
        for baseline in self._baselines:
            for key, _, offset, _ in baseline.verses():
                offsets[key].append(offset)
        self._expected = {key: sum(values) / len(values) for key, values in offsets.items()}

    @staticmethod
    def from_reports(report_dirs: Sequence[Path]) -> "ExpectedScores":
        baselines = []
        for report_dir in report_dirs:
            with (report_dir / "verses.tsv").open(encoding="utf-8", newline="") as file:
                baselines.append(BaselineScores(list(csv.DictReader(file, delimiter="\t"))))
        return ExpectedScores(baselines)

    def expected_for(self, vref: VerseRef) -> Optional[float]:
        return self._expected.get(str(vref))

    def can_calibrate(self) -> bool:
        return len(self._baselines) >= 2

    def leave_one_out(self) -> Iterator[Tuple[BaselineScores, "ExpectedScores"]]:
        for i, baseline in enumerate(self._baselines):
            yield baseline, ExpectedScores(self._baselines[:i] + self._baselines[i + 1 :])


class LevelCalibration:
    """What the baselines say about one unit level: the band tolerance, how widely well-checked translations' unit
    deviations spread, and the share of their units allowed below expected."""

    def __init__(self, tolerance: float, reference_spreads: Optional[Sequence[float]], share: Optional[float]) -> None:
        self._tolerance = tolerance
        self._reference_spreads = None if reference_spreads is None else sorted(reference_spreads)
        self._share = share

    def tolerance_cell(self) -> str:
        return f"{self._tolerance:.4f}"

    def band_rule(self) -> BandRule:
        return BandRule(self._tolerance)

    def evenness_cells(self, spread: float) -> List[str]:
        if not self._reference_spreads:
            return ["", "", "", ""]
        low, high = self._reference_spreads[0], self._reference_spreads[-1]
        if spread > high:
            band = "less even than typical"
        elif spread < low:
            band = "more even than typical"
        else:
            band = "typical"
        return [f"{low:.4f}", f"{float(np.median(self._reference_spreads)):.4f}", f"{high:.4f}", band]

    def below_expected_cells(self, below: int, units: int) -> List[str]:
        if self._share is None or units == 0:
            return ["", ""]
        if binomtest(below, units, self._share, alternative="greater").pvalue < 0.05:
            band = "more often below expected than typical"
        elif binomtest(below, units, self._share, alternative="less").pvalue < 0.05:
            band = "less often below expected than typical"
        else:
            band = "typical"
        return [f"{self._share:.3f}", band]


class TolerancePolicy(ABC):
    @abstractmethod
    def calibrate(self, unit_of: Callable[[VerseRef], str]) -> LevelCalibration:
        pass


class FixedTolerance(TolerancePolicy):
    def __init__(self, tolerance: float) -> None:
        self._tolerance = tolerance

    def calibrate(self, unit_of: Callable[[VerseRef], str]) -> LevelCalibration:
        return LevelCalibration(self._tolerance, None, None)


class ToleranceCalibration(TolerancePolicy):
    """Sets the band tolerance from how far well-checked translations stray: each baseline is compared with the
    expected scores of the others, exactly as a project is, and the tolerance is the unit deviation that only `share`
    of the baselines' units fall below."""

    def __init__(self, expected_scores: ExpectedScores, share: float) -> None:
        self._expected_scores = expected_scores
        self._share = share

    def calibrate(self, unit_of: Callable[[VerseRef], str]) -> LevelCalibration:
        by_baseline = self._unit_deviations(unit_of)
        pooled = [d for deviations in by_baseline for d in deviations]
        tolerance = float(-np.percentile(pooled, 100 * self._share))
        return LevelCalibration(tolerance, [float(np.std(d)) for d in by_baseline], self._share)

    def _unit_deviations(self, unit_of: Callable[[VerseRef], str]) -> List[List[float]]:
        by_baseline: List[List[float]] = []
        for baseline, others in self._expected_scores.leave_one_out():
            verses = []
            for _, vref, offset, tokens in baseline.verses():
                expected = others.expected_for(vref)
                if expected is not None:
                    verses.append((unit_of(vref), offset - expected, tokens))
            if len(verses) == 0:
                continue
            centre = sum(d * w for _, d, w in verses) / sum(w for _, _, w in verses)
            sums: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0])
            for unit, deviation, tokens in verses:
                sums[unit][0] += (deviation - centre) * tokens
                sums[unit][1] += tokens
            by_baseline.append([total / weight for total, weight in sums.values()])
        return by_baseline


@dataclass(frozen=True)
class IndicatorBaseline:
    expected_scores: ExpectedScores
    tolerance_policy: TolerancePolicy


class IndicatorBaselineLoader:
    """Loads each indicator's expected values from the baselines' consistency reports. A baseline whose overall level
    of an indicator is far from the others' is left out for that indicator: the indicator doesn't work for that
    language (key-term matching across Bantu noun-class prefixes, say), and keeping it would widen every tolerance."""

    def __init__(self, report_dirs: Sequence[Path], tolerance: Optional[float], calibration_share: float) -> None:
        self._rows: Dict[str, List[Dict[str, str]]] = {}
        for report_dir in report_dirs:
            with (report_dir / "verses.tsv").open(encoding="utf-8", newline="") as file:
                self._rows[report_dir.name] = list(csv.DictReader(file, delimiter="	"))
        self._tolerance = tolerance
        self._calibration_share = calibration_share

    def load(self, column: str, weight_column: str) -> Optional[IndicatorBaseline]:
        baselines = {name: BaselineScores(rows, column, weight_column) for name, rows in self._rows.items()}
        baselines = {name: b for name, b in baselines.items() if not b.is_empty()}
        for name in self._outliers(baselines):
            LOGGER.warning(f"The baseline {name} is left out for {column}: its overall level is an outlier.")
            del baselines[name]
        if len(baselines) == 0:
            return None
        expected_scores = ExpectedScores(list(baselines.values()))
        tolerance_policy: TolerancePolicy
        if self._tolerance is not None:
            tolerance_policy = FixedTolerance(self._tolerance)
        elif expected_scores.can_calibrate():
            tolerance_policy = ToleranceCalibration(expected_scores, self._calibration_share)
        else:
            LOGGER.warning(f"One baseline can't calibrate the tolerance for {column}, so 0.1 is used.")
            tolerance_policy = FixedTolerance(0.1)
        return IndicatorBaseline(expected_scores, tolerance_policy)

    def _outliers(self, baselines: Dict[str, BaselineScores]) -> List[str]:
        if len(baselines) < 4:
            return []
        levels = np.array([b.level() for b in baselines.values()])
        median = float(np.median(levels))
        # The median absolute deviation, scaled to match a standard deviation for normally distributed levels.
        spread = 1.4826 * float(np.median(np.abs(levels - median)))
        if spread == 0:
            return []
        return [name for name, b in baselines.items() if abs(b.level() - median) > 3 * spread]
