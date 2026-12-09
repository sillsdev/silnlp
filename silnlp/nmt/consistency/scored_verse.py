from typing import Dict, List, Optional, Sequence, Tuple

from machine.scripture import VerseRef

from ..translation_scorer import TokenScore
from .baseline import ExpectedScores
from .indicators import IndicatorTotals
from .pericopes import Pericope, Pericopes
from .reverse import MissingContentFlagger, ReverseScore
from .statistics import BandRule, BootstrapInterval
from .verse_segments import VerseSegment
from .words import ScoredWord, WordGrouping


class WordFlagger:
    def __init__(self, threshold: float) -> None:
        self._threshold = threshold

    def is_flagged(self, word: ScoredWord) -> bool:
        return word.score < self._threshold


class ScoreTotals:
    """Totals over a run of verses: the model score and any other per-verse indicators, with word and flag counts."""

    def __init__(self) -> None:
        self._first_vref: Optional[VerseRef] = None
        self._last_vref: Optional[VerseRef] = None
        self._num_verses = 0
        self._num_words = 0
        self._num_flagged_words = 0
        self._num_missing_content_verses = 0
        self._indicators: Dict[str, IndicatorTotals] = {}

    def add(
        self, first_vref: VerseRef, last_vref: VerseRef, num_words: int, num_flagged_words: int, missing_content: bool
    ) -> None:
        if self._first_vref is None:
            self._first_vref = first_vref
        self._last_vref = last_vref
        self._num_verses += 1
        self._num_words += num_words
        self._num_flagged_words += num_flagged_words
        self._num_missing_content_verses += int(missing_content)

    def add_indicator(self, name: str, value: float, weight: float, expected: Optional[float]) -> None:
        self._indicators.setdefault(name, IndicatorTotals()).add(value, weight, expected)

    def mean_offset(self, name: str) -> Optional[float]:
        return self._indicators[name].mean_offset() if name in self._indicators else None

    def deviation(self, name: str, centre: Optional[float]) -> Optional[float]:
        return self._indicators[name].deviation(centre) if name in self._indicators else None

    def passage(self) -> str:
        if self._first_vref is None or self._last_vref is None:
            return ""
        first, last = self._first_vref, self._last_vref
        if first == last:
            return str(first)
        if first.book_num == last.book_num and first.chapter_num == last.chapter_num:
            return f"{first}-{last.verse}"
        return f"{first}-{last.chapter_num}:{last.verse}"

    def missing_content_cell(self) -> str:
        return str(self._num_missing_content_verses)

    def to_row(self, interval: BootstrapInterval, band_rule: Optional[BandRule], centre: Optional[float]) -> List[str]:
        score = self._indicators.get("score", IndicatorTotals())
        flagged_per_100_words = 100 * self._num_flagged_words / self._num_words if self._num_words > 0 else 0.0
        row = [str(self._num_verses), str(self._num_words), str(int(score.total_weight()))]
        row += self._filled(score.value_cells(interval))
        row += [str(self._num_flagged_words), f"{flagged_per_100_words:.2f}"]
        if band_rule is not None:
            row += score.deviation_cells(interval, band_rule, centre)
        return row

    def indicator_cells(
        self, name: str, interval: BootstrapInterval, band_rule: Optional[BandRule], centre: Optional[float]
    ) -> List[str]:
        totals = self._indicators.get(name, IndicatorTotals())
        cells = totals.value_cells(interval)
        if band_rule is not None:
            cells += totals.deviation_cells(interval, band_rule, centre)
        return cells

    # A unit with no scored tokens still gets a row, with zeros where the model score would be.
    def _filled(self, cells: List[str]) -> List[str]:
        return [cell if cell else "0.0000" for cell in cells]


class ScoredVerse:
    def __init__(
        self,
        segment: VerseSegment,
        token_scores: Sequence[TokenScore],
        reverse_score: Optional[ReverseScore] = None,
        indicators: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> None:
        self._segment = segment
        scores = [score for score in token_scores if not score.is_special]
        self._num_tokens = len(scores)
        self._score_sum = sum(score.log_prob for score in scores)
        self._words = WordGrouping().group(scores)
        self._reverse_score = reverse_score
        self._indicators = dict(indicators or {})
        if self._num_tokens > 0:
            self._indicators["score"] = (self._score_sum / self._num_tokens, float(self._num_tokens))

    def word_scores(self) -> List[float]:
        return [word.score for word in self._words]

    def reverse_score(self) -> Optional[float]:
        return None if self._reverse_score is None else self._reverse_score.score

    def indicator_names(self) -> List[str]:
        return [name for name in self._indicators if name != "score"]

    def book(self) -> str:
        return self._segment.first_vref.book

    def chapter(self) -> str:
        return f"{self._segment.first_vref.book} {self._segment.first_vref.chapter_num}"

    def pericope_in(self, pericopes: Pericopes) -> Optional[Pericope]:
        return pericopes.find(self._segment.first_vref)

    def add_to(
        self,
        totals: ScoreTotals,
        flagger: WordFlagger,
        expected_scores: Dict[str, ExpectedScores],
        missing_content_flagger: Optional[MissingContentFlagger] = None,
    ) -> None:
        totals.add(
            self._segment.first_vref,
            self._segment.last_vref,
            len(self._words),
            sum(1 for word in self._words if flagger.is_flagged(word)),
            missing_content_flagger is not None and missing_content_flagger.is_flagged(self._reverse_score),
        )
        for name, (value, weight) in self._indicators.items():
            expected = expected_scores[name].expected_for(self._segment.first_vref) if name in expected_scores else None
            totals.add_indicator(name, value, weight, expected)

    def to_row(
        self,
        flagger: WordFlagger,
        expected_scores: Dict[str, ExpectedScores],
        centres: Dict[str, Optional[float]],
        missing_content_flagger: Optional[MissingContentFlagger],
        indicator_names: Sequence[str],
    ) -> List[str]:
        score = self._score_sum / self._num_tokens if self._num_tokens > 0 else 0.0
        num_flagged = sum(1 for word in self._words if flagger.is_flagged(word))
        row = [
            self._segment.reference(),
            str(len(self._words)),
            str(self._num_tokens),
            f"{score:.4f}",
            str(num_flagged),
            f"{100 * num_flagged / len(self._words) if self._words else 0.0:.2f}",
        ]
        if "score" in expected_scores:
            row += self._deviation_cells("score", expected_scores["score"], centres.get("score"))
        if missing_content_flagger is not None:
            row += self._reverse_cells(missing_content_flagger)
        for name in indicator_names:
            value = self._indicators.get(name)
            row += ["", ""] if value is None else [f"{value[0]:.4f}", f"{value[1]:g}"]
            if name in expected_scores:
                row += self._deviation_cells(name, expected_scores[name], centres.get(name))
        return row + [" | ".join(self._flagged_phrases(flagger)), self._segment.target]

    def word_rows(self, flagger: WordFlagger) -> List[List[str]]:
        return [
            [
                self._segment.reference(),
                str(index + 1),
                word.text,
                f"{word.score:.4f}",
                word.predicted,
                "1" if flagger.is_flagged(word) else "0",
            ]
            for index, word in enumerate(self._words)
        ]

    def _deviation_cells(self, name: str, expected_scores: ExpectedScores, centre: Optional[float]) -> List[str]:
        value = self._indicators.get(name)
        expected = expected_scores.expected_for(self._segment.first_vref)
        if value is None or expected is None or centre is None:
            return ["", ""]
        return [f"{expected + centre:.4f}", f"{value[0] - expected - centre:.4f}"]

    # Adjacent flagged words are reported together, so an inconsistently rendered phrase shows up as one unit.
    def _flagged_phrases(self, flagger: WordFlagger) -> List[str]:
        phrases: List[List[str]] = []
        previous_flagged = False
        for word in self._words:
            flagged = flagger.is_flagged(word)
            if flagged and previous_flagged:
                phrases[-1].append(word.text)
            elif flagged:
                phrases.append([word.text])
            previous_flagged = flagged
        return [" ".join(phrase) for phrase in phrases]

    def _reverse_cells(self, missing_content_flagger: MissingContentFlagger) -> List[str]:
        if self._reverse_score is None:
            return ["", "", ""]
        return [
            f"{self._reverse_score.score:.4f}",
            "1" if missing_content_flagger.is_flagged(self._reverse_score) else "0",
            " | ".join(self._reverse_score.least_explained),
        ]
