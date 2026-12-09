import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from machine.scripture import VerseRef

from .baseline import ExpectedScores, IndicatorBaseline, LevelCalibration
from .pericopes import Pericope, Pericopes
from .reverse import MissingContentFlagger
from .scored_verse import ScoredVerse, ScoreTotals, WordFlagger
from .statistics import BootstrapInterval


@dataclass(frozen=True)
class BaselineComparison:
    indicators: Dict[str, IndicatorBaseline] = field(default_factory=dict)


class ConsistencyReport:
    """Words are flagged relative to the whole scored text: those whose score is in its lowest flag_percentile
    percent."""

    def __init__(
        self,
        verses: Sequence[ScoredVerse],
        flag_percentile: float,
        pericopes: Optional[Pericopes],
        interval: BootstrapInterval,
        baseline: Optional[BaselineComparison] = None,
        missing_content_percentile: float = 5.0,
    ) -> None:
        self._verses = verses
        self._pericopes = pericopes
        self._interval = interval
        self._baselines = {} if baseline is None else dict(baseline.indicators)
        word_scores = [score for verse in verses for score in verse.word_scores()]
        threshold = float(np.percentile(word_scores, flag_percentile)) if len(word_scores) > 0 else -np.inf
        self._flagger = WordFlagger(threshold)
        reverse_scores = [s for s in (verse.reverse_score() for verse in verses) if s is not None]
        self._missing_content_flagger = (
            MissingContentFlagger(float(np.percentile(reverse_scores, missing_content_percentile)))
            if len(reverse_scores) > 0
            else None
        )
        self._indicator_names = list(dict.fromkeys(name for verse in verses for name in verse.indicator_names()))
        self._expected_scores: Dict[str, ExpectedScores] = {
            name: b.expected_scores for name, b in self._baselines.items()
        }
        all_verses = ScoreTotals()
        for verse in verses:
            verse.add_to(all_verses, self._flagger, self._expected_scores, self._missing_content_flagger)
        self._centres = {name: all_verses.mean_offset(name) for name in ["score"] + self._indicator_names}

    def write(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        deviation_columns = ["expected_score", "deviation", "deviation_ci_low", "deviation_ci_high", "band"]
        totals_columns = ["verses", "words", "tokens", "score", "score_ci_low", "score_ci_high"]
        totals_columns += ["flagged_words", "flagged_per_100"]
        verse_columns = ["reference", "words", "tokens", "score", "flagged_words", "flagged_per_100"]
        if "score" in self._baselines:
            totals_columns += deviation_columns
            verse_columns += ["expected_score", "deviation"]
        if self._missing_content_flagger is not None:
            verse_columns += ["reverse_score", "missing_content", "unexplained_source_words"]
            totals_columns += ["missing_content_verses"]
        for name in self._indicator_names:
            totals_columns += [name, f"{name}_ci_low", f"{name}_ci_high"]
            verse_columns += [name, f"{name}_weight"]
            if name in self._baselines:
                totals_columns += [f"{name}_{c}" for c in ("expected", "deviation", "deviation_ci_low")]
                totals_columns += [f"{name}_deviation_ci_high", f"{name}_band"]
                verse_columns += [f"{name}_expected", f"{name}_deviation"]
        self._write_tsv(
            output_dir / "words.tsv",
            ["reference", "word_index", "word", "score", "predicted", "flagged"],
            [row for verse in self._verses for row in verse.word_rows(self._flagger)],
        )
        self._write_tsv(
            output_dir / "verses.tsv",
            verse_columns + ["flagged_phrases", "text"],
            [
                verse.to_row(
                    self._flagger,
                    self._expected_scores,
                    self._centres,
                    self._missing_content_flagger,
                    self._indicator_names,
                )
                for verse in self._verses
            ],
        )
        summaries: List[LevelSummary] = []
        self._write_tsv(
            output_dir / "chapters.tsv",
            ["chapter"] + totals_columns,
            self._unit_rows(
                "chapter",
                lambda v: f"{v.book} {v.chapter_num}",
                self._group(lambda v: v.chapter()),
                lambda chapter, _: [str(chapter)],
                totals_columns,
                summaries,
            ),
        )
        self._write_tsv(
            output_dir / "books.tsv",
            ["book"] + totals_columns,
            self._unit_rows(
                "book",
                lambda v: v.book,
                self._group(lambda v: v.book()),
                lambda book, _: [str(book)],
                totals_columns,
                summaries,
            ),
        )
        if self._pericopes is not None:
            pericopes = self._pericopes
            self._write_tsv(
                output_dir / "pericopes.tsv",
                ["passage", "heading"] + totals_columns,
                self._unit_rows(
                    "pericope",
                    lambda v: self._pericope_unit(v, pericopes),
                    self._group(lambda v: self._pericope_key(v, pericopes)),
                    lambda key, totals: [totals.passage(), key[1].heading],
                    totals_columns,
                    summaries,
                ),
            )
        if len(self._baselines) > 0:
            self._write_tsv(output_dir / "project.tsv", LevelSummary.columns(), [s.to_row() for s in summaries])

    def _unit_rows(
        self,
        level: str,
        unit_of: Callable[[VerseRef], str],
        groups: Dict[object, ScoreTotals],
        labels: Callable[[object, ScoreTotals], List[str]],
        totals_columns: List[str],
        summaries: List["LevelSummary"],
    ) -> List[List[str]]:
        calibrations = {name: b.tolerance_policy.calibrate(unit_of) for name, b in self._baselines.items()}
        level_summaries = {name: LevelSummary(name, level, c) for name, c in calibrations.items()}
        rows = []
        for key, totals in groups.items():
            score_rule = calibrations["score"].band_rule() if "score" in calibrations else None
            row = totals.to_row(self._interval, score_rule, self._centres["score"])
            if score_rule is not None:
                level_summaries["score"].add(totals.deviation("score", self._centres["score"]), row[-1])
            if self._missing_content_flagger is not None:
                row.append(totals.missing_content_cell())
            for name in self._indicator_names:
                rule = calibrations[name].band_rule() if name in calibrations else None
                cells = totals.indicator_cells(name, self._interval, rule, self._centres[name])
                if rule is not None:
                    level_summaries[name].add(totals.deviation(name, self._centres[name]), cells[-1])
                row += cells
            rows.append(labels(key, totals) + row)
        summaries += level_summaries.values()
        return rows

    def _pericope_unit(self, vref: VerseRef, pericopes: Pericopes) -> str:
        pericope = pericopes.find(vref)
        return pericope.start if pericope is not None else f"{vref.book} {vref.chapter_num}"

    def _pericope_key(self, verse: ScoredVerse, pericopes: Pericopes) -> Tuple[str, Pericope]:
        pericope = verse.pericope_in(pericopes)
        # Verses missing from the project's text (e.g. after a versification error) are grouped by chapter.
        if pericope is None:
            pericope = Pericope(verse.chapter(), "")
        return pericope.start, pericope

    def _group(self, key: Callable[[ScoredVerse], object]) -> Dict[object, ScoreTotals]:
        groups: Dict[object, ScoreTotals] = {}
        for verse in self._verses:
            verse.add_to(
                groups.setdefault(key(verse), ScoreTotals()),
                self._flagger,
                self._expected_scores,
                self._missing_content_flagger,
            )
        return groups

    def _write_tsv(self, path: Path, header: List[str], rows: List[List[str]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, delimiter="\t", quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)


class ConsistencyReportFactory:
    def __init__(
        self,
        flag_percentile: float = 2.0,
        interval: Optional[BootstrapInterval] = None,
        baseline: Optional[BaselineComparison] = None,
        missing_content_percentile: float = 5.0,
    ) -> None:
        self._flag_percentile = flag_percentile
        self._missing_content_percentile = missing_content_percentile
        self._interval = interval if interval is not None else BootstrapInterval(1000, np.random.default_rng(0))
        self._baseline = baseline

    def create(self, verses: Sequence[ScoredVerse], pericopes: Optional[Pericopes]) -> ConsistencyReport:
        return ConsistencyReport(
            verses, self._flag_percentile, pericopes, self._interval, self._baseline, self._missing_content_percentile
        )


class LevelSummary:
    """How a translation's units of one level compare, as a whole, with well-checked translations' units, on one
    indicator."""

    def __init__(self, indicator: str, level: str, calibration: LevelCalibration) -> None:
        self._indicator = indicator
        self._level = level
        self._calibration = calibration
        self._deviations: List[float] = []
        self._num_below_expected = 0

    @staticmethod
    def columns() -> List[str]:
        return [
            "indicator",
            "level",
            "units",
            "tolerance",
            "deviation_sd",
            "reference_sd_min",
            "reference_sd_median",
            "reference_sd_max",
            "evenness",
            "below_expected",
            "below_expected_share",
            "reference_share",
            "below_expected_comparison",
        ]

    def add(self, deviation: Optional[float], band: str) -> None:
        if deviation is None:
            return
        self._deviations.append(deviation)
        self._num_below_expected += int(band == "below expected")

    def to_row(self) -> List[str]:
        units = len(self._deviations)
        spread = float(np.std(self._deviations)) if units > 0 else 0.0
        return (
            [self._indicator, self._level, str(units), self._calibration.tolerance_cell(), f"{spread:.4f}"]
            + self._calibration.evenness_cells(spread)
            + [str(self._num_below_expected), f"{self._num_below_expected / units if units else 0.0:.3f}"]
            + self._calibration.below_expected_cells(self._num_below_expected, units)
        )
