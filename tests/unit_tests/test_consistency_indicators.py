import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
from machine.scripture import ORIGINAL_VERSIFICATION, VerseRef

from silnlp.common.corpus import Term
from silnlp.nmt.consistency.alignment import AlignedVerse, VerseAligner
from silnlp.nmt.consistency.alignment_analysis import AlignmentAnalysis
from silnlp.nmt.consistency.baseline import BaselineScores, ExpectedScores, FixedTolerance, IndicatorBaseline
from silnlp.nmt.consistency.baseline import IndicatorBaselineLoader
from silnlp.nmt.consistency.key_terms import TermList
from silnlp.nmt.consistency.report import BaselineComparison, ConsistencyReport
from silnlp.nmt.consistency.scored_verse import ScoredVerse
from silnlp.nmt.consistency.statistics import BootstrapInterval
from silnlp.nmt.consistency.verse_segments import VerseSegment
from silnlp.nmt.translation_scorer import TokenScore


def vref(text: str) -> VerseRef:
    return VerseRef.from_string(text, ORIGINAL_VERSIFICATION)


def read_tsv(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def verse_with_indicator(reference: str, value: float, weight: float = 10.0) -> ScoredVerse:
    segment = VerseSegment(vref(reference), vref(reference), "text", {"en-SRC": "source"})
    return ScoredVerse(segment, [TokenScore("▁a", math.log(0.5), "▁a", False)], None, {"key_terms": (value, weight)})


def indicator_baseline(*values: Tuple[str, float]) -> IndicatorBaseline:
    rows = [{"reference": r, "key_terms": str(v), "key_terms_weight": "10"} for r, v in values]
    return IndicatorBaseline(
        ExpectedScores([BaselineScores(rows, "key_terms", "key_terms_weight")]), FixedTolerance(0.1)
    )


def write_report(tmp_path: Path, verses: Sequence[ScoredVerse], baseline: Optional[BaselineComparison] = None) -> Path:
    ConsistencyReport(verses, 0.0, None, BootstrapInterval(200, np.random.default_rng(0)), baseline).write(tmp_path)
    return tmp_path


def write_baseline_report(directory: Path, values: Dict[str, float]) -> Path:
    directory.mkdir(parents=True)
    with (directory / "verses.tsv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t", lineterminator="\n")
        writer.writerow(["reference", "tokens", "score", "key_terms", "key_terms_weight"])
        for reference, value in values.items():
            writer.writerow([reference, 5, -1.0, value, 10])
    return directory


def diagonal(source: str, target: str) -> AlignedVerse:
    s, t = tuple(source.split()), tuple(target.split())
    return AlignedVerse(s, t, tuple((i, i) for i in range(min(len(s), len(t)))))


class DiagonalAligner(VerseAligner):
    """Links each source word to the target word at the same position."""

    def align(self, pairs: Sequence[Tuple[str, str]]) -> List[AlignedVerse]:
        return [diagonal(source.lower(), target.lower()) for source, target in pairs]


def segment(reference: str, target: str, sources: Dict[str, str]) -> VerseSegment:
    return VerseSegment(vref(reference), vref(reference), target, sources)


def test_an_indicator_is_averaged_over_each_unit_by_its_weights(tmp_path: Path) -> None:
    verses = [verse_with_indicator("GEN 1:1", 1.0, 30.0), verse_with_indicator("GEN 1:2", 0.0, 10.0)]

    [book] = read_tsv(write_report(tmp_path, verses) / "books.tsv")

    assert float(book["key_terms"]) == pytest.approx(0.75)
    assert "key_terms_band" not in book


def test_an_indicator_with_a_baseline_is_banded(tmp_path: Path) -> None:
    gen = [verse_with_indicator(f"GEN 1:{v}", 0.9 - 0.001 * v) for v in range(1, 21)]
    exo = [verse_with_indicator(f"EXO 1:{v}", 0.4 - 0.001 * v) for v in range(1, 21)]
    baseline = BaselineComparison(
        {"key_terms": indicator_baseline(*[(f"{b} 1:{v}", 0.8) for b in ("GEN", "EXO") for v in range(1, 21)])}
    )

    books = {b["book"]: b for b in read_tsv(write_report(tmp_path, gen + exo, baseline) / "books.tsv")}

    assert (books["GEN"]["key_terms_band"], books["EXO"]["key_terms_band"]) == ("above expected", "below expected")
    assert "band" not in books["GEN"]


def test_the_project_summary_has_rows_for_each_baselined_indicator(tmp_path: Path) -> None:
    verses = [verse_with_indicator(f"GEN 1:{v}", 0.9) for v in range(1, 4)]
    baseline = BaselineComparison({"key_terms": indicator_baseline(*[(f"GEN 1:{v}", 0.8) for v in range(1, 4)])})

    project = read_tsv(write_report(tmp_path, verses, baseline) / "project.tsv")

    assert [(p["indicator"], p["level"]) for p in project] == [("key_terms", "chapter"), ("key_terms", "book")]


def test_verse_rows_record_each_indicator_with_its_weight(tmp_path: Path) -> None:
    [row] = read_tsv(write_report(tmp_path, [verse_with_indicator("GEN 1:1", 0.5, 4.0)]) / "verses.tsv")

    assert (row["key_terms"], row["key_terms_weight"]) == ("0.5000", "4")


def test_a_baseline_whose_level_is_an_outlier_is_left_out(tmp_path: Path) -> None:
    levels = {"a": 0.85, "b": 0.86, "c": 0.84, "d": 0.87, "odd": 0.5}
    dirs = [
        write_baseline_report(tmp_path / n, {"GEN 1:1": v, "GEN 1:2": v + (0.1 if n == "odd" else 0.0)})
        for n, v in levels.items()
    ]

    baseline = IndicatorBaselineLoader(dirs, None, 0.1).load("key_terms", "key_terms_weight")

    # Without the odd baseline, the two verses are expected to score alike.
    assert baseline is not None
    expected = baseline.expected_scores
    assert expected.expected_for(vref("GEN 1:1")) == pytest.approx(expected.expected_for(vref("GEN 1:2")))


def test_fewer_than_four_baselines_are_all_kept(tmp_path: Path) -> None:
    dirs = [
        write_baseline_report(tmp_path / "a", {"GEN 1:1": 0.8, "GEN 1:2": 0.8}),
        write_baseline_report(tmp_path / "b", {"GEN 1:1": 0.2, "GEN 1:2": 0.4}),
    ]

    baseline = IndicatorBaselineLoader(dirs, None, 0.1).load("key_terms", "key_terms_weight")

    assert baseline is not None
    assert baseline.expected_scores.expected_for(vref("GEN 1:2")) == pytest.approx(0.05)


def test_an_indicator_no_baseline_reports_has_no_baseline(tmp_path: Path) -> None:
    dirs = [write_baseline_report(tmp_path / "a", {"GEN 1:1": 0.8})]

    assert IndicatorBaselineLoader(dirs, None, 0.1).load("source_coverage", "source_coverage_weight") is None


def test_an_explicit_tolerance_overrides_calibration(tmp_path: Path) -> None:
    dirs = [write_baseline_report(tmp_path / n, {"GEN 1:1": 0.8, "GEN 1:2": 0.6}) for n in ("a", "b")]

    baseline = IndicatorBaselineLoader(dirs, 0.3, 0.1).load("key_terms", "key_terms_weight")

    assert baseline is not None
    assert baseline.tolerance_policy.calibrate(lambda v: v.book).tolerance_cell() == "0.3000"


def test_verses_without_the_aligned_source_get_no_alignment_indicators() -> None:
    segments = [
        segment("ACT 13:9", "pol tu", {"en-A": "paul went"}),
        segment("ACT 14:1", "pol tu", {"en-B": "paul went"}),
    ]

    result = AlignmentAnalysis(DiagonalAligner(), "en-A").analyse(segments, None)

    assert "source_coverage" in result.indicators_for(0) and result.indicators_for(1) == {}


def test_the_source_most_verses_have_is_aligned_by_default() -> None:
    segments = [segment("ACT 13:9", "x", {"en-A": "a", "en-B": "b"}), segment("ACT 14:1", "y", {"en-B": "b"})]

    result = AlignmentAnalysis(DiagonalAligner()).analyse(segments, None)

    assert result.indicators_for(1) != {}


def test_key_term_consistency_becomes_a_verse_indicator() -> None:
    segments = [segment(r, "pol tu", {"en-A": "paul went"}) for r in ("ACT 13:9", "ACT 14:1")]
    paul = Term("Major:Paul", "PN", "", ["Paul"], [], {vref("ACT 13:9"), vref("ACT 14:1")})

    result = AlignmentAnalysis(DiagonalAligner(), "en-A").analyse(segments, TermList([paul]))

    assert result.indicators_for(0)["key_terms"] == (1.0, 1.0)


def test_key_term_tables_are_written(tmp_path: Path) -> None:
    segments = [segment(r, "pol tu", {"en-A": "paul went"}) for r in ("ACT 13:9", "ACT 14:1")]
    paul = Term("Major:Paul", "PN", "", ["Paul"], [], {vref("ACT 13:9"), vref("ACT 14:1")})

    AlignmentAnalysis(DiagonalAligner(), "en-A").analyse(segments, TermList([paul])).write(tmp_path)

    assert [r["gloss"] for r in read_tsv(tmp_path / "key_terms.tsv")] == ["Paul"]
    assert read_tsv(tmp_path / "name_variants.tsv") == []
