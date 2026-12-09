import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from machine.corpora import ScriptureRef, TextRow
from machine.scripture import ENGLISH_VERSIFICATION, ORIGINAL_VERSIFICATION, VerseRef

from silnlp.nmt.consistency.pericopes import Pericope, Pericopes
import numpy as np
import pytest

from silnlp.nmt.consistency.baseline import BaselineScores, ExpectedScores, FixedTolerance, IndicatorBaseline
from silnlp.nmt.consistency.report import BaselineComparison, ConsistencyReport
from silnlp.nmt.consistency.reverse import ReverseScore
from silnlp.nmt.consistency.scored_verse import ScoredVerse
from silnlp.nmt.consistency.statistics import BootstrapInterval
from silnlp.nmt.consistency.verse_segments import VerseSegment
from silnlp.nmt.translation_scorer import TokenScore


def vref(text: str) -> VerseRef:
    return VerseRef.from_string(text, ORIGINAL_VERSIFICATION)


# Each token is (token, probability); "▁" starts a word and the language code and "</s>" are special.
def scored_verse(reference: str, *tokens: Tuple[str, float], predicted: str = "▁x") -> ScoredVerse:
    first, _, last = reference.partition("-")
    last_vref = vref(first.rsplit(":", 1)[0] + ":" + last) if last else vref(first)
    segment = VerseSegment(vref(first), last_vref, "text of " + reference, {"en-SRC": "source"})
    token_scores = (
        [TokenScore("xyz_Latn", 0.0, "xyz_Latn", True)]
        + [TokenScore(token, math.log(prob), predicted, False) for token, prob in tokens]
        + [TokenScore("</s>", math.log(0.5), "</s>", True)]
    )
    return ScoredVerse(segment, token_scores)


def write_report(
    tmp_path: Path,
    verses: Sequence[ScoredVerse],
    flag_percentile: float = 0.0,
    pericopes: Optional[Pericopes] = None,
    baseline: Optional[BaselineComparison] = None,
) -> Path:
    interval = BootstrapInterval(200, np.random.default_rng(0))
    ConsistencyReport(verses, flag_percentile, pericopes, interval, baseline).write(tmp_path)
    return tmp_path


def probability(score: str) -> float:
    return round(math.exp(float(score)), 4)


def read_tsv(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def heading_row(ref: str, text: str) -> TextRow:
    return TextRow("text", ScriptureRef.parse(ref, ENGLISH_VERSIFICATION), [text])


def verse_row(ref: str) -> TextRow:
    return TextRow("text", ScriptureRef.parse(ref, ENGLISH_VERSIFICATION), ["verse text"])


def test_subword_tokens_are_grouped_into_words(tmp_path: Path) -> None:
    verse = scored_verse("GEN 1:1", ("▁Im", 0.5), ("gb", 0.5), ("▁ta", 0.8), (",", 1.0))

    words = read_tsv(write_report(tmp_path, [verse]) / "words.tsv")

    assert [(w["word"], probability(w["score"])) for w in words] == [("Imgb", 0.25), ("ta,", 0.8)]


def test_special_tokens_are_not_scored(tmp_path: Path) -> None:
    verse = scored_verse("GEN 1:1", ("▁a", 0.5), ("▁b", 0.5))

    [row] = read_tsv(write_report(tmp_path, [verse]) / "verses.tsv")

    assert (row["words"], row["tokens"], probability(row["score"])) == ("2", "2", 0.5)


def test_a_verse_score_is_the_mean_log_probability_of_its_tokens(tmp_path: Path) -> None:
    verse = scored_verse("GEN 1:1", ("▁a", 0.9), ("▁b", 0.1))

    [row] = read_tsv(write_report(tmp_path, [verse]) / "verses.tsv")

    assert float(row["score"]) == pytest.approx((math.log(0.9) + math.log(0.1)) / 2, abs=1e-4)


def test_a_predicted_new_word_is_shown_without_its_word_start_marker(tmp_path: Path) -> None:
    verse = scored_verse("GEN 1:1", ("▁a", 0.5), predicted="▁word")

    [word] = read_tsv(write_report(tmp_path, [verse]) / "words.tsv")

    assert word["predicted"] == "word"


def test_a_predicted_continuation_of_the_previous_word_is_marked(tmp_path: Path) -> None:
    verse = scored_verse("GEN 1:1", ("▁a", 0.5), predicted="ing")

    [word] = read_tsv(write_report(tmp_path, [verse]) / "words.tsv")

    assert word["predicted"] == "+ing"


def test_words_in_the_lowest_percentile_are_flagged(tmp_path: Path) -> None:
    verses = [scored_verse("GEN 1:1", *[("▁w" + str(i), (i + 1) / 100) for i in range(100)])]

    words = read_tsv(write_report(tmp_path, verses, flag_percentile=5.0) / "words.tsv")

    assert [w["word"] for w in words if w["flagged"] == "1"] == ["w0", "w1", "w2", "w3", "w4"]


def test_adjacent_flagged_words_are_reported_as_one_phrase(tmp_path: Path) -> None:
    verse = scored_verse(
        "GEN 1:1", ("▁a", 0.01), ("▁b", 0.01), ("▁c", 0.9), ("▁d", 0.01), ("▁e", 0.9), ("▁f", 0.9), ("▁g", 0.9)
    )

    [row] = read_tsv(write_report(tmp_path, [verse], flag_percentile=50.0) / "verses.tsv")

    assert (row["flagged_words"], row["flagged_phrases"]) == ("3", "a b | d")


def test_chapters_and_books_total_their_verses(tmp_path: Path) -> None:
    verses = [
        scored_verse("GEN 1:1", ("▁a", 0.25)),
        scored_verse("GEN 1:2", ("▁a", 0.5), ("▁b", 0.125)),
        scored_verse("GEN 2:1", ("▁a", 1.0)),
        scored_verse("EXO 1:1", ("▁a", 1.0)),
    ]

    report_dir = write_report(tmp_path, verses)

    chapters = read_tsv(report_dir / "chapters.tsv")
    assert [(c["chapter"], c["verses"], c["tokens"], probability(c["score"])) for c in chapters] == [
        ("GEN 1", "2", "3", 0.25),
        ("GEN 2", "1", "1", 1.0),
        ("EXO 1", "1", "1", 1.0),
    ]
    books = read_tsv(report_dir / "books.tsv")
    assert [(b["book"], b["verses"]) for b in books] == [("GEN", "3"), ("EXO", "1")]


def test_a_verse_range_is_reported_under_its_full_reference(tmp_path: Path) -> None:
    verse = scored_verse("GEN 1:1-2", ("▁a", 0.5))

    [row] = read_tsv(write_report(tmp_path, [verse]) / "verses.tsv")

    assert row["reference"] == "GEN 1:1-2"


def test_pericopes_start_at_each_section_heading(tmp_path: Path) -> None:
    pericopes = Pericopes(
        [
            heading_row("MAT 1:0/1:s1", "Genealogy"),
            verse_row("MAT 1:1"),
            verse_row("MAT 1:2"),
            heading_row("MAT 1:2/1:s1", "Birth"),
            verse_row("MAT 1:3"),
        ]
    )
    verses = [scored_verse(ref, ("▁a", 0.5)) for ref in ("MAT 1:1", "MAT 1:2", "MAT 1:3")]

    rows = read_tsv(write_report(tmp_path, verses, pericopes=pericopes) / "pericopes.tsv")

    assert [(r["passage"], r["heading"], r["verses"]) for r in rows] == [
        ("MAT 1:1-2", "Genealogy", "2"),
        ("MAT 1:3", "Birth", "1"),
    ]


def test_no_pericope_report_is_written_without_pericopes(tmp_path: Path) -> None:
    report_dir = write_report(tmp_path, [scored_verse("GEN 1:1", ("▁a", 0.5))])

    assert not (report_dir / "pericopes.tsv").exists()


def test_verses_before_a_books_first_heading_form_their_own_pericope() -> None:
    pericopes = Pericopes([verse_row("MAT 1:1"), heading_row("MAT 1:1/1:s1", "Heading"), verse_row("MAT 1:2")])

    assert pericopes.find(vref("MAT 1:1")) == Pericope("MAT 1:1", "")
    assert pericopes.find(vref("MAT 1:2")) == Pericope("MAT 1:2", "Heading")


def test_a_new_book_starts_a_new_pericope() -> None:
    pericopes = Pericopes([heading_row("MAT 1:0/1:s1", "Heading"), verse_row("MAT 1:1"), verse_row("MRK 1:1")])

    assert pericopes.find(vref("MRK 1:1")) == Pericope("MRK 1:1", "")


def test_markers_other_than_section_headings_do_not_start_pericopes() -> None:
    pericopes = Pericopes([verse_row("MAT 1:1"), heading_row("MAT 1:1/1:r", "(Luke 3:23)"), verse_row("MAT 1:2")])

    assert pericopes.find(vref("MAT 1:2")) == Pericope("MAT 1:1", "")


def test_pericope_verses_are_found_in_the_original_versification() -> None:
    pericopes = Pericopes([heading_row("MAL 4:0/1:s1", "The Day"), verse_row("MAL 4:1")])

    assert pericopes.find(vref("MAL 3:19")) == Pericope("MAL 3:19", "The Day")


def test_a_verse_missing_from_the_pericopes_is_grouped_by_chapter(tmp_path: Path) -> None:
    pericopes = Pericopes([heading_row("MAT 1:0/1:s1", "Heading"), verse_row("MAT 1:1")])
    verses = [scored_verse("MAT 1:1", ("▁a", 0.5)), scored_verse("MAT 2:1", ("▁a", 0.5))]

    rows = read_tsv(write_report(tmp_path, verses, pericopes=pericopes) / "pericopes.tsv")

    assert [(r["passage"], r["heading"]) for r in rows] == [("MAT 1:1", "Heading"), ("MAT 2:1", "")]


def baseline_comparison(*scores: Tuple[str, float], tolerance: float = 0.1) -> BaselineComparison:
    rows = [{"reference": reference, "score": str(score), "tokens": "1"} for reference, score in scores]
    return BaselineComparison(
        {"score": IndicatorBaseline(ExpectedScores([BaselineScores(rows)]), FixedTolerance(tolerance))}
    )


def test_unit_scores_have_a_bootstrap_interval(tmp_path: Path) -> None:
    verses = [scored_verse(f"GEN 1:{v}", ("▁a", p)) for v, p in ((1, 0.9), (2, 0.5), (3, 0.2), (4, 0.7))]

    [book] = read_tsv(write_report(tmp_path, verses) / "books.tsv")

    assert float(book["score_ci_low"]) <= float(book["score"]) <= float(book["score_ci_high"])
    assert float(book["score_ci_low"]) < float(book["score_ci_high"])


def test_a_verse_deviation_is_its_score_minus_its_expected_score(tmp_path: Path) -> None:
    # GEN 1:1 scores 1 below GEN 1:2, but the baseline expects it to be 1 below, so neither deviates.
    verses = [scored_verse("GEN 1:1", ("▁a", math.exp(-2.0))), scored_verse("GEN 1:2", ("▁a", math.exp(-1.0)))]
    baseline = baseline_comparison(("GEN 1:1", -3.0), ("GEN 1:2", -2.0))

    rows = read_tsv(write_report(tmp_path, verses, baseline=baseline) / "verses.tsv")

    assert [float(r["deviation"]) for r in rows] == pytest.approx([0.0, 0.0], abs=1e-4)


def test_a_book_that_scores_lower_than_its_verses_lead_us_to_expect_is_below_expected(tmp_path: Path) -> None:
    gen = [scored_verse(f"GEN 1:{v}", ("▁a", math.exp(-1.0 - 0.01 * v))) for v in range(1, 21)]
    exo = [scored_verse(f"EXO 1:{v}", ("▁a", math.exp(-2.0 - 0.01 * v))) for v in range(1, 21)]
    baseline = baseline_comparison(
        *[(f"GEN 1:{v}", -1.0) for v in range(1, 21)], *[(f"EXO 1:{v}", -1.0) for v in range(1, 21)]
    )

    books = {b["book"]: b for b in read_tsv(write_report(tmp_path, gen + exo, baseline=baseline) / "books.tsv")}

    assert (books["GEN"]["band"], books["EXO"]["band"]) == ("above expected", "below expected")
    assert float(books["EXO"]["deviation"]) == pytest.approx(-0.5, abs=0.01)


def test_genre_differences_the_baseline_shares_are_as_expected(tmp_path: Path) -> None:
    gen = [scored_verse(f"GEN 1:{v}", ("▁a", math.exp(-1.0 - 0.01 * v))) for v in range(1, 21)]
    exo = [scored_verse(f"EXO 1:{v}", ("▁a", math.exp(-2.0 - 0.01 * v))) for v in range(1, 21)]
    baseline = baseline_comparison(
        *[(f"GEN 1:{v}", -1.0 - 0.01 * v) for v in range(1, 21)],
        *[(f"EXO 1:{v}", -2.0 - 0.01 * v) for v in range(1, 21)],
    )

    books = read_tsv(write_report(tmp_path, gen + exo, baseline=baseline) / "books.tsv")

    assert [b["band"] for b in books] == ["as expected", "as expected"]


def test_units_without_a_baseline_expectation_get_no_band(tmp_path: Path) -> None:
    verses = [scored_verse(f"GEN 1:{v}", ("▁a", 0.5)) for v in range(1, 4)] + [scored_verse("EXO 1:1", ("▁a", 0.5))]
    baseline = baseline_comparison(*[(f"GEN 1:{v}", -1.0) for v in range(1, 4)])

    books = {b["book"]: b for b in read_tsv(write_report(tmp_path, verses, baseline=baseline) / "books.tsv")}

    assert books["EXO"]["band"] == ""


def test_without_a_baseline_no_deviation_columns_are_written(tmp_path: Path) -> None:
    [book] = read_tsv(write_report(tmp_path, [scored_verse("GEN 1:1", ("▁a", 0.5))]) / "books.tsv")

    assert "band" not in book


def test_the_project_summary_records_each_levels_tolerance_and_spread(tmp_path: Path) -> None:
    verses = [scored_verse(f"GEN 1:{v}", ("▁a", 0.5)) for v in range(1, 4)]
    baseline = baseline_comparison(*[(f"GEN 1:{v}", -1.0) for v in range(1, 4)], tolerance=0.25)

    project = read_tsv(write_report(tmp_path, verses, baseline=baseline) / "project.tsv")

    assert [(p["level"], float(p["tolerance"]), p["units"]) for p in project] == [
        ("chapter", 0.25, "1"),
        ("book", 0.25, "1"),
    ]


def test_the_project_summary_counts_units_below_expected(tmp_path: Path) -> None:
    gen = [scored_verse(f"GEN 1:{v}", ("▁a", math.exp(-1.0 - 0.01 * v))) for v in range(1, 21)]
    exo = [scored_verse(f"EXO 1:{v}", ("▁a", math.exp(-2.0 - 0.01 * v))) for v in range(1, 21)]
    baseline = baseline_comparison(*[(f"{b} 1:{v}", -1.0) for b in ("GEN", "EXO") for v in range(1, 21)])

    project = {p["level"]: p for p in read_tsv(write_report(tmp_path, gen + exo, baseline=baseline) / "project.tsv")}

    assert (project["book"]["below_expected"], float(project["book"]["deviation_sd"])) == (
        "1",
        pytest.approx(0.5, abs=0.01),
    )


def test_without_a_baseline_no_project_summary_is_written(tmp_path: Path) -> None:
    report_dir = write_report(tmp_path, [scored_verse("GEN 1:1", ("▁a", 0.5))])

    assert not (report_dir / "project.tsv").exists()


def test_a_single_verse_unit_is_too_small_to_band(tmp_path: Path) -> None:
    verses = [scored_verse("GEN 1:1", ("▁a", 0.01))] + [scored_verse(f"EXO 1:{v}", ("▁a", 0.5)) for v in range(1, 6)]
    baseline = baseline_comparison(("GEN 1:1", -1.0), *[(f"EXO 1:{v}", -1.0) for v in range(1, 6)])

    books = {b["book"]: b for b in read_tsv(write_report(tmp_path, verses, baseline=baseline) / "books.tsv")}

    assert books["GEN"]["band"] == "too few verses"


def verse_with_reverse(reference: str, reverse: float) -> ScoredVerse:
    vr = vref(reference)
    segment = VerseSegment(vr, vr, "text", {"en-SRC": "source"})
    return ScoredVerse(
        segment, [TokenScore("▁a", math.log(0.5), "▁a", False)], ReverseScore(reverse, ("en-SRC: lost",))
    )


def test_verses_with_the_lowest_reverse_scores_are_flagged_for_missing_content(tmp_path: Path) -> None:
    verses = [verse_with_reverse(f"GEN 1:{v}", -1.0 - (5.0 if v == 3 else 0.0)) for v in range(1, 21)]

    rows = read_tsv(write_report(tmp_path, verses) / "verses.tsv")

    assert [r["reference"] for r in rows if r["missing_content"] == "1"] == ["GEN 1:3"]
    assert rows[2]["unexplained_source_words"] == "en-SRC: lost"


def test_units_count_their_verses_flagged_for_missing_content(tmp_path: Path) -> None:
    verses = [verse_with_reverse(f"GEN 1:{v}", -1.0 - (5.0 if v == 3 else 0.0)) for v in range(1, 21)]
    verses += [verse_with_reverse(f"EXO 1:{v}", -1.0) for v in range(1, 21)]

    books = {b["book"]: b for b in read_tsv(write_report(tmp_path, verses) / "books.tsv")}

    assert (books["GEN"]["missing_content_verses"], books["EXO"]["missing_content_verses"]) == ("1", "0")


def test_without_reverse_scores_no_missing_content_columns_are_written(tmp_path: Path) -> None:
    [row] = read_tsv(write_report(tmp_path, [scored_verse("GEN 1:1", ("▁a", 0.5))]) / "verses.tsv")

    assert "missing_content" not in row
