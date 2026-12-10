import math
from typing import List

import pytest
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from silnlp.consistency.translation_scorer import PriorAdjustedScorer, ScoringRequest, TokenScore, TranslationScorer


@pytest.fixture(scope="module")
def tokenizer() -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-nllb")


@pytest.fixture(scope="module")
def model() -> PreTrainedModel:
    return AutoModelForSeq2SeqLM.from_pretrained("hf-internal-testing/tiny-random-nllb")


def create_scorer(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, max_batch_rows: int) -> TranslationScorer:
    return TranslationScorer(model, tokenizer, max_batch_rows, torch.device("cpu"))


def tokens(tokenizer: PreTrainedTokenizerBase, *ids: int) -> List[str]:
    return tokenizer.convert_ids_to_tokens(list(ids))


# Id 5 stands in for the target language code that starts every target.
def target_tokens(tokenizer: PreTrainedTokenizerBase, *ids: int) -> List[str]:
    return tokens(tokenizer, 5, *ids) + [tokenizer.eos_token]


def log_probs(scores: List[TokenScore]) -> List[float]:
    return [score.log_prob for score in scores]


# Scores with the model's own label handling, which derives the decoder inputs itself.
def reference_log_probs(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, source: List[str], target: List[str]
) -> torch.Tensor:
    device = next(model.parameters()).device
    input_ids = torch.tensor([tokenizer.convert_tokens_to_ids(source)], device=device)
    labels = torch.tensor([tokenizer.convert_tokens_to_ids(target)], device=device)
    with torch.no_grad():
        logits = model(input_ids=input_ids, labels=labels).logits
    return torch.log_softmax(logits[0].float(), dim=-1)


def reference_token_log_probs(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, source: List[str], target: List[str]
) -> List[float]:
    all_log_probs = reference_log_probs(model, tokenizer, source, target)
    labels = torch.tensor(tokenizer.convert_tokens_to_ids(target), device=all_log_probs.device)
    return all_log_probs.gather(1, labels.unsqueeze(1)).squeeze(1).tolist()


def test_token_log_probs_match_the_models_own_label_scoring(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase
) -> None:
    scorer = create_scorer(model, tokenizer, 8)
    source = tokens(tokenizer, 10, 11, 12, 2)
    target = target_tokens(tokenizer, 20, 21)

    [scores] = list(scorer.score([ScoringRequest([source], target)]))

    assert log_probs(scores) == pytest.approx(reference_token_log_probs(model, tokenizer, source, target), abs=1e-4)


def test_scores_do_not_depend_on_the_other_requests_in_the_batch(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase
) -> None:
    short_request = ScoringRequest([tokens(tokenizer, 10, 2)], target_tokens(tokenizer, 20))
    long_request = ScoringRequest([tokens(tokenizer, 30, 31, 32, 33, 34, 2)], target_tokens(tokenizer, 40, 41, 42, 43))

    batched = list(create_scorer(model, tokenizer, 8).score([short_request, long_request]))
    unbatched = list(create_scorer(model, tokenizer, 1).score([short_request, long_request]))

    assert [log_probs(s) for s in batched] == [pytest.approx(log_probs(s), abs=1e-4) for s in unbatched]


def test_a_request_with_more_sources_than_the_batch_limit_is_still_scored(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase
) -> None:
    scorer = create_scorer(model, tokenizer, 1)
    request = ScoringRequest([tokens(tokenizer, 10, 2), tokens(tokenizer, 11, 2)], target_tokens(tokenizer, 20))

    [scores] = list(scorer.score([request]))

    assert len(scores) == len(request.target)


def test_duplicate_sources_score_the_same_as_a_single_source(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase
) -> None:
    scorer = create_scorer(model, tokenizer, 8)
    source = tokens(tokenizer, 10, 11, 2)
    target = target_tokens(tokenizer, 20, 21)

    [single] = list(scorer.score([ScoringRequest([source], target)]))
    [duplicated] = list(scorer.score([ScoringRequest([source, source], target)]))

    assert log_probs(duplicated) == pytest.approx(log_probs(single), abs=1e-4)


def test_multiple_sources_score_the_mean_of_their_token_probabilities(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase
) -> None:
    scorer = create_scorer(model, tokenizer, 8)
    first_source = tokens(tokenizer, 10, 11, 2)
    second_source = tokens(tokenizer, 50, 51, 52, 2)
    target = target_tokens(tokenizer, 20, 21)

    [first] = list(scorer.score([ScoringRequest([first_source], target)]))
    [second] = list(scorer.score([ScoringRequest([second_source], target)]))
    [combined] = list(scorer.score([ScoringRequest([first_source, second_source], target)]))

    expected = [math.log((math.exp(a) + math.exp(b)) / 2) for a, b in zip(log_probs(first), log_probs(second))]
    assert log_probs(combined) == pytest.approx(expected, abs=1e-4)


def test_each_score_names_its_token_and_whether_it_is_special(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase
) -> None:
    scorer = create_scorer(model, tokenizer, 8)
    target = [tokenizer.eos_token] + tokens(tokenizer, 20, 21) + [tokenizer.eos_token]

    [scores] = list(scorer.score([ScoringRequest([tokens(tokenizer, 10, 2)], target)]))

    assert [(s.token, s.is_special) for s in scores] == [(t, t == tokenizer.eos_token) for t in target]


def test_the_predicted_token_is_the_most_probable_token(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase
) -> None:
    scorer = create_scorer(model, tokenizer, 8)
    source = tokens(tokenizer, 10, 11, 2)
    target = target_tokens(tokenizer, 20, 21)

    [scores] = list(scorer.score([ScoringRequest([source], target)]))

    most_probable_ids = reference_log_probs(model, tokenizer, source, target).argmax(dim=-1).tolist()
    assert [s.predicted_token for s in scores] == tokenizer.convert_ids_to_tokens(most_probable_ids)


def test_prior_adjustment_subtracts_the_weighted_empty_source_log_probs(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase
) -> None:
    scorer = create_scorer(model, tokenizer, 8)
    source = tokens(tokenizer, 10, 11, 2)
    empty_source = tokens(tokenizer, 2)
    target = target_tokens(tokenizer, 20, 21)
    [conditional] = list(scorer.score([ScoringRequest([source], target)]))
    [prior] = list(scorer.score([ScoringRequest([empty_source], target)]))

    [adjusted] = list(PriorAdjustedScorer(scorer, 0.5).score([ScoringRequest([source], target, empty_source)]))

    expected = [c - 0.5 * p for c, p in zip(log_probs(conditional), log_probs(prior))]
    assert log_probs(adjusted) == pytest.approx(expected, abs=1e-4)


def test_prior_adjustment_keeps_the_conditional_prediction(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase
) -> None:
    scorer = create_scorer(model, tokenizer, 8)
    source = tokens(tokenizer, 10, 11, 2)
    target = target_tokens(tokenizer, 20, 21)
    [conditional] = list(scorer.score([ScoringRequest([source], target)]))

    [adjusted] = list(PriorAdjustedScorer(scorer, 0.5).score([ScoringRequest([source], target, tokens(tokenizer, 2))]))

    assert [s.predicted_token for s in adjusted] == [s.predicted_token for s in conditional]


def test_prior_adjusted_requests_stay_in_order(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> None:
    scorer = create_scorer(model, tokenizer, 3)
    requests = [
        ScoringRequest(
            [tokens(tokenizer, 10 + i, 2)], target_tokens(tokenizer, *range(20, 21 + i)), tokens(tokenizer, 2)
        )
        for i in range(4)
    ]

    adjusted = list(PriorAdjustedScorer(scorer, 0.5).score(requests))

    assert [len(scores) for scores in adjusted] == [len(request.target) for request in requests]


def test_prior_adjustment_requires_a_prior_source(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> None:
    scorer = PriorAdjustedScorer(create_scorer(model, tokenizer, 8), 0.5)

    with pytest.raises(ValueError):
        list(scorer.score([ScoringRequest([tokens(tokenizer, 10, 2)], target_tokens(tokenizer, 20))]))
