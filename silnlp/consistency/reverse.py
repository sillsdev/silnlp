from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from ..common.utils import Side
from ..nmt.tokenizer import Tokenizer
from .translation_scorer import ScoringRequest, TokenScore, TokenScorer
from .verse_segments import VerseSegment
from .words import WordGrouping


@dataclass(frozen=True)
class ReverseScore:
    score: float
    least_explained: Tuple[str, ...]


class ReverseScoring:
    """Scores how well each verse's source texts are predicted from its target text by a target-to-source model.
    Content the target leaves out (an omission, a truncated verse) leaves source words unexplained, which scoring the
    target itself cannot see."""

    def __init__(self, tokenizer: Tokenizer, scorer: TokenScorer, least_explained_count: int = 3) -> None:
        self._tokenizer = tokenizer
        self._scorer = scorer
        self._least_explained_count = least_explained_count
        self._word_grouping = WordGrouping()

    def score(
        self, segments: Sequence[VerseSegment], source_isos: Dict[str, str], target_iso: str
    ) -> Iterator[Optional[ReverseScore]]:
        # Results come back in request order: segment by segment, and source by source within a segment.
        results = self._scorer.score(self._requests(segments, source_isos, target_iso))
        for segment in segments:
            per_source = [(name, next(results)) for name in self._scored_sources(segment, source_isos)]
            yield self._combine(per_source) if len(per_source) > 0 else None

    def _requests(
        self, segments: Sequence[VerseSegment], source_isos: Dict[str, str], target_iso: str
    ) -> Iterator[ScoringRequest]:
        self._tokenizer.set_src_lang(target_iso)
        empty_target = self._tokenizer.tokenize(Side.SOURCE, "").split()
        for segment in segments:
            self._tokenizer.set_src_lang(target_iso)
            target = self._tokenizer.tokenize(Side.SOURCE, segment.target).split()
            for name in self._scored_sources(segment, source_isos):
                self._tokenizer.set_trg_lang(source_isos[name])
                source = self._tokenizer.tokenize(Side.TARGET, segment.sources[name]).split()
                yield ScoringRequest([target], source, empty_target)

    def _scored_sources(self, segment: VerseSegment, source_isos: Dict[str, str]) -> List[str]:
        return [name for name in segment.sources if name in source_isos]

    def _combine(self, per_source: List[Tuple[str, List[TokenScore]]]) -> ReverseScore:
        score_sum = 0.0
        num_tokens = 0
        words: List[Tuple[float, str]] = []
        for name, token_scores in per_source:
            kept = [s for s in token_scores if not s.is_special]
            score_sum += sum(s.log_prob for s in kept)
            num_tokens += len(kept)
            words += [(word.score, f"{name}: {word.text}") for word in self._word_grouping.group(kept)]
        words.sort()
        least_explained = tuple(text for _, text in words[: self._least_explained_count])
        return ReverseScore(score_sum / num_tokens if num_tokens > 0 else 0.0, least_explained)


class MissingContentFlagger:
    def __init__(self, threshold: float) -> None:
        self._threshold = threshold

    def is_flagged(self, reverse_score: Optional[ReverseScore]) -> bool:
        return reverse_score is not None and reverse_score.score < self._threshold
