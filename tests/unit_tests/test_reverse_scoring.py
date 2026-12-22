from typing import Dict, Iterable, Iterator, List

import pytest
from machine.scripture import ORIGINAL_VERSIFICATION, VerseRef

from silnlp.common.utils import Side
from silnlp.consistency.reverse import ReverseScoring
from silnlp.consistency.verse_segments import VerseSegment
from silnlp.nmt.tokenizer import Tokenizer
from silnlp.consistency.translation_scorer import ScoringRequest, TokenScore, TokenScorer


class WordTokenizer(Tokenizer):
    """Each word is one token, between a language token and an end-of-sentence token."""

    def __init__(self) -> None:
        self._src_lang = ""
        self._trg_lang = ""

    def set_src_lang(self, src_lang: str) -> None:
        self._src_lang = src_lang

    def set_trg_lang(self, trg_lang: str) -> None:
        self._trg_lang = trg_lang

    def tokenize(
        self,
        side: Side,
        line: str,
        add_dummy_prefix: bool = True,
        sample_subwords: bool = False,
        add_special_tokens: bool = True,
    ) -> str:
        lang = self._src_lang if side == Side.SOURCE else self._trg_lang
        return " ".join([f"<{lang}>"] + ["▁" + word for word in line.split()] + ["</s>"])

    def normalize(self, side: Side, line: str) -> str:
        return line

    def detokenize(self, line: str) -> str:
        return line


class WordScorer(TokenScorer):
    """Scores each word token by a fixed table (default -1) and records the requests it was given."""

    def __init__(self, scores: Dict[str, float]) -> None:
        self._scores = scores
        self.requests: List[ScoringRequest] = []

    def score(self, requests: Iterable[ScoringRequest]) -> Iterator[List[TokenScore]]:
        for request in requests:
            self.requests.append(request)
            yield [
                TokenScore(t, 0.0 if self._is_special(t) else self._scores.get(t[1:], -1.0), t, self._is_special(t))
                for t in request.target
            ]

    def _is_special(self, token: str) -> bool:
        return token.startswith("<")


def segment(target: str, **sources: str) -> VerseSegment:
    vref = VerseRef.from_string("GEN 1:1", ORIGINAL_VERSIFICATION)
    return VerseSegment(vref, vref, target, {name.replace("_", "-"): text for name, text in sources.items()})


def test_the_reverse_score_is_the_mean_over_all_source_tokens() -> None:
    scorer = WordScorer({"a": -1.0, "b": -3.0, "c": -2.0})
    reverse = ReverseScoring(WordTokenizer(), scorer)

    [score] = list(reverse.score([segment("t", en_A="a b", en_B="c")], {"en-A": "en", "en-B": "en"}, "xyz"))

    assert score is not None
    assert score.score == pytest.approx((-1.0 - 3.0 - 2.0) / 3)


def test_the_least_explained_source_words_are_reported_with_their_source() -> None:
    scorer = WordScorer({"kept": -0.1, "missing": -9.0, "lost": -5.0})
    reverse = ReverseScoring(WordTokenizer(), scorer, least_explained_count=2)

    [score] = list(
        reverse.score([segment("t", en_A="kept missing", en_B="lost kept")], {"en-A": "en", "en-B": "en"}, "x")
    )

    assert score is not None
    assert score.least_explained == ("en-A: missing", "en-B: lost")


def test_each_source_is_scored_given_the_target_with_the_empty_target_as_prior() -> None:
    scorer = WordScorer({})
    reverse = ReverseScoring(WordTokenizer(), scorer)

    list(reverse.score([segment("target words", ha_X="source words")], {"ha-X": "ha"}, "xyz"))

    [request] = scorer.requests
    assert request.sources == [["<xyz>", "▁target", "▁words", "</s>"]]
    assert request.target == ["<ha>", "▁source", "▁words", "</s>"]
    assert request.prior_source == ["<xyz>", "</s>"]


def test_sources_the_reverse_model_was_not_trained_on_are_skipped() -> None:
    scorer = WordScorer({"a": -1.0, "z": -9.0})
    reverse = ReverseScoring(WordTokenizer(), scorer)

    [score] = list(reverse.score([segment("t", en_A="a", en_Z="z")], {"en-A": "en"}, "xyz"))

    assert score is not None
    assert score.score == pytest.approx(-1.0)


def test_a_verse_with_no_scored_source_has_no_reverse_score() -> None:
    reverse = ReverseScoring(WordTokenizer(), WordScorer({}))

    assert list(reverse.score([segment("t", en_Z="z")], {"en-A": "en"}, "xyz")) == [None]


def test_scores_stay_with_their_verses() -> None:
    scorer = WordScorer({"low": -8.0, "high": -0.5})
    reverse = ReverseScoring(WordTokenizer(), scorer)
    segments = [segment("t", en_A="low", en_B="low"), segment("t", en_A="high"), segment("t", en_B="low")]

    scores = list(reverse.score(segments, {"en-A": "en", "en-B": "en"}, "xyz"))

    assert [s.score if s else None for s in scores] == pytest.approx([-8.0, -0.5, -8.0])
