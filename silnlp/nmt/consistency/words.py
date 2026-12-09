from dataclasses import dataclass
from typing import List, Sequence

from ..translation_scorer import TokenScore


@dataclass(frozen=True)
class ScoredWord:
    text: str
    score: float
    predicted: str


class WordGrouping:
    """Groups SentencePiece tokens into words, where a word starts at each token with the word-start marker. A word's
    score is the sum of its tokens' scores."""

    def __init__(self) -> None:
        self._word_start = "▁"

    def group(self, scores: Sequence[TokenScore]) -> List[ScoredWord]:
        words: List[ScoredWord] = []
        tokens: List[str] = []
        score_sum = 0.0
        predicted = ""
        for score in scores:
            if score.is_special:
                continue
            if score.token.startswith(self._word_start) and len(tokens) > 0:
                words.append(ScoredWord("".join(tokens), score_sum, predicted))
                tokens = []
                score_sum = 0.0
            if len(tokens) == 0:
                predicted = self._display_predicted_token(score.predicted_token)
            tokens.append(score.token.replace(self._word_start, ""))
            score_sum += score.log_prob
        if len(tokens) > 0:
            words.append(ScoredWord("".join(tokens), score_sum, predicted))
        return words

    # The model may expect the previous word to continue instead of a new word starting; "+" marks that case.
    def _display_predicted_token(self, token: str) -> str:
        if token.startswith(self._word_start):
            return token[len(self._word_start) :]
        return "+" + token
