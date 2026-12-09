import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterable, Iterator, List, Optional, Sequence

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase


@dataclass(frozen=True)
class ScoringRequest:
    sources: Sequence[Sequence[str]]
    target: Sequence[str]
    prior_source: Optional[Sequence[str]] = None


@dataclass(frozen=True)
class TokenScore:
    token: str
    log_prob: float
    predicted_token: str
    is_special: bool


class TokenScorer(ABC):
    @abstractmethod
    def score(self, requests: Iterable[ScoringRequest]) -> Iterator[List[TokenScore]]:
        pass


class PriorAdjustedScorer(TokenScorer):
    """Scores log P(token | sources) - prior_weight * log P(token | empty source). Subtracting the target-only prior
    keeps rare but well-supported words from looking inconsistent; a full subtraction over-corrects."""

    def __init__(self, scorer: TokenScorer, prior_weight: float) -> None:
        self._scorer = scorer
        self._prior_weight = prior_weight

    def score(self, requests: Iterable[ScoringRequest]) -> Iterator[List[TokenScore]]:
        scores = self._scorer.score(self._with_priors(requests))
        for conditional in scores:
            prior = next(scores)
            yield [
                TokenScore(c.token, c.log_prob - self._prior_weight * p.log_prob, c.predicted_token, c.is_special)
                for c, p in zip(conditional, prior)
            ]

    def _with_priors(self, requests: Iterable[ScoringRequest]) -> Iterator[ScoringRequest]:
        for request in requests:
            if request.prior_source is None:
                raise ValueError("Prior-adjusted scoring needs each request's prior source.")
            yield request
            yield ScoringRequest([request.prior_source], request.target)


class TranslationScorer(TokenScorer):
    """Each target token is scored under the mixture of the model's distributions for all of its sources, so a token
    that any one source accounts for well is not penalized."""

    def __init__(
        self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, max_batch_rows: int, device: torch.device
    ) -> None:
        self._device = device
        self._model = model.to(device)
        self._model.eval()
        self._tokenizer = tokenizer
        self._max_batch_rows = max_batch_rows
        self._special_tokens = set(tokenizer.all_special_tokens)

    def score(self, requests: Iterable[ScoringRequest]) -> Iterator[List[TokenScore]]:
        batch: List[ScoringRequest] = []
        batch_rows = 0
        for request in requests:
            if len(batch) > 0 and batch_rows + len(request.sources) > self._max_batch_rows:
                yield from self._score_batch(batch)
                batch = []
                batch_rows = 0
            batch.append(request)
            batch_rows += len(request.sources)
        if len(batch) > 0:
            yield from self._score_batch(batch)

    def _score_batch(self, batch: List[ScoringRequest]) -> Iterator[List[TokenScore]]:
        source_ids = [self._token_ids(source) for request in batch for source in request.sources]
        target_ids = [self._token_ids(request.target) for request in batch]
        row_target_ids = [ids for request, ids in zip(batch, target_ids) for _ in request.sources]

        encoder_inputs = self._tokenizer.pad({"input_ids": source_ids}, padding=True, return_tensors="pt")
        decoder_input_ids = self._pad([self._shift_right(ids) for ids in row_target_ids])
        with torch.no_grad():
            logits = self._model(
                input_ids=encoder_inputs["input_ids"].to(self._device),
                attention_mask=encoder_inputs["attention_mask"].to(self._device),
                decoder_input_ids=decoder_input_ids.to(self._device),
            ).logits

        row = 0
        for request, ids in zip(batch, target_ids):
            num_sources = len(request.sources)
            log_probs = torch.log_softmax(logits[row : row + num_sources, : len(ids)].float(), dim=-1)
            mixture_log_probs = torch.logsumexp(log_probs, dim=0) - math.log(num_sources)
            target = torch.tensor(ids, device=mixture_log_probs.device)
            token_log_probs = mixture_log_probs.gather(1, target.unsqueeze(1)).squeeze(1).tolist()
            predicted_tokens = self._tokenizer.convert_ids_to_tokens(mixture_log_probs.argmax(dim=-1).tolist())
            yield [
                TokenScore(token, log_prob, predicted_token, token in self._special_tokens)
                for token, log_prob, predicted_token in zip(request.target, token_log_probs, predicted_tokens)
            ]
            row += num_sources

    def _token_ids(self, tokens: Sequence[str]) -> List[int]:
        return self._tokenizer.convert_tokens_to_ids(list(tokens))

    # Matches how training derives decoder inputs from labels.
    def _shift_right(self, ids: List[int]) -> List[int]:
        return [self._model.config.decoder_start_token_id] + ids[:-1]

    def _pad(self, rows: List[List[int]]) -> torch.Tensor:
        length = max(len(row) for row in rows)
        return torch.tensor([row + [self._tokenizer.pad_token_id] * (length - len(row)) for row in rows])
