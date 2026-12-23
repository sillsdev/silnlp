import json
from typing import Dict, Optional, Sequence, Tuple

from machine.scripture import ORIGINAL_VERSIFICATION, VerseRef

from silnlp.common.context_verses import TrainingCorpus, VerseRow
from silnlp.common.posteditor import (
    DraftPosteditor,
    DraftPosteditorFactory,
    DryRunSegmentPosteditorFactory,
    OpenRouterSegmentPosteditorFactory,
    SegmentPosteditorFactory,
)
from silnlp.nmt.llm_usage import UsageTotal
from silnlp.nmt.usage_summary_table import UsageSummaryTable
from tests.smoke_tests.mock_llm_completion_client import (
    MockDryRunSegmentPosteditorFactory,
    MockLlmCompletionClient,
    MockOpenRouterClientFactory,
    WordCountingLiteLLM,
)
from tests.utils.posteditor_test_utils import DRAFTS, REFS, SOURCES
from tests.utils.usage_summary_test_utils import logged_estimates, summary_table_rows

MODEL = "openai/gpt-6.1-terra"
PROMPT_PRICE = 0.001
COMPLETION_PRICE = 0.002

TRAINING_ROWS = [
    VerseRow(VerseRef.from_string("GEN 1:1", ORIGINAL_VERSIFICATION), "In the beginning", "En el principio de todo"),
    VerseRow(VerseRef.from_string("GEN 1:2", ORIGINAL_VERSIFICATION), "God created", "Dios fue quien creó"),
]


def _listing(model: str = MODEL, supported_parameters: Sequence[str] = ()) -> dict:
    return {
        "id": model,
        "pricing": {"prompt": str(PROMPT_PRICE), "completion": str(COMPLETION_PRICE)},
        "top_provider": {"max_completion_tokens": 4096},
        "supported_parameters": list(supported_parameters),
    }


def _create_posteditor_using(
    segment_posteditor_factory: SegmentPosteditorFactory,
    settings: Optional[dict] = None,
    training_rows: Sequence[VerseRow] = (),
) -> DraftPosteditor:
    return DraftPosteditorFactory(
        {"model": MODEL, "max_workers": 1, "context_verses": 1, "segments_per_request": 1, **(settings or {})},
        segment_posteditor_factory,
    ).create_posteditor("en", "es", TrainingCorpus(training_rows), [])


def _run_dry(
    caplog,
    settings: Optional[dict] = None,
    drafts: Sequence[str] = DRAFTS,
    models: Sequence[dict] = (),
    training_rows: Sequence[VerseRow] = (),
    factory: Optional[DryRunSegmentPosteditorFactory] = None,
) -> Dict[str, Tuple[str, str]]:
    factory = factory if factory is not None else MockDryRunSegmentPosteditorFactory(models or [_listing()])
    with caplog.at_level("INFO"):
        with _create_posteditor_using(factory, settings, training_rows) as posteditor:
            posteditor.postedit(REFS, SOURCES, drafts)
        factory.report_estimate()
    [estimate] = logged_estimates(caplog)
    return summary_table_rows(estimate)


def test_a_dry_run_keeps_every_draft():
    with _create_posteditor_using(MockDryRunSegmentPosteditorFactory()) as posteditor:
        assert posteditor.postedit(REFS, SOURCES, DRAFTS) == DRAFTS


def test_a_dry_run_estimates_a_request_for_each_group_of_segments_per_request(caplog):
    assert _run_dry(caplog, {"segments_per_request": 2})["Requests"][0] == "2"


def test_a_dry_run_counts_the_prompt_of_several_verses_a_real_run_would_send(caplog):
    settings = {"segments_per_request": len(REFS)}
    client = MockLlmCompletionClient()
    with _create_posteditor_using(
        OpenRouterSegmentPosteditorFactory(MockOpenRouterClientFactory(client)), settings
    ) as posteditor:
        posteditor.postedit(REFS, SOURCES, DRAFTS)
    expected = WordCountingLiteLLM().token_counter(MODEL, messages=client.requests[0])

    rows = _run_dry(caplog, settings)

    assert (rows["Requests"][0], rows["Prompt tokens"][0]) == ("1", f"{expected:,}")


def test_a_verse_without_a_draft_is_estimated_at_its_source_scaled_by_the_training_corpus(caplog):
    with_source_as_draft = _run_dry(caplog, drafts=[SOURCES[0], *DRAFTS[1:]], training_rows=TRAINING_ROWS)
    caplog.clear()

    without_draft = _run_dry(caplog, drafts=["", *DRAFTS[1:]], training_rows=TRAINING_ROWS)

    # The 16-word source, scaled by the training corpus's 9 target words per 5 source words, is 13 words longer
    for label in ("Prompt tokens", "Completion tokens"):
        expected = int(with_source_as_draft[label][0].replace(",", "")) + 13
        assert without_draft[label][0] == f"{expected:,}"
    assert "1.80 target tokens per source token, as in the training corpus" in caplog.text


def test_a_dry_run_prices_requests_at_openrouters_listed_rates(caplog):
    rows = _run_dry(caplog)
    prompt_tokens, completion_tokens = (
        int(rows[label][0].replace(",", "")) for label in ("Prompt tokens", "Completion tokens")
    )
    expected = prompt_tokens * PROMPT_PRICE + completion_tokens * COMPLETION_PRICE

    assert rows["Cost"][0] == f"${expected:.4f}"


def test_a_model_openrouter_does_not_list_leaves_the_cost_unavailable(caplog):
    assert _run_dry(caplog, models=[_listing("openai/another-model")])["Cost"] == (
        "unavailable",
        "no pricing for this model",
    )


def test_the_estimate_notes_how_many_predictions_a_real_run_would_skip_as_already_postedited(caplog):
    factory = MockDryRunSegmentPosteditorFactory([_listing()])
    factory.should_postedit(already_postedited=True)
    factory.should_postedit(already_postedited=False)

    assert _run_dry(caplog, factory=factory)["Predictions already post-edited"] == (
        "1",
        "included above, but skipped by a real run without --force-infer",
    )


def test_a_model_reasoning_until_a_configured_limit_is_estimated_to_spend_the_whole_limit(caplog):
    gemini = "google/gemini-3.7-flash"
    settings = {"model": gemini, "openrouter": {"max_tokens": 4096}}

    rows = _run_dry(caplog, settings, models=[_listing(gemini, supported_parameters=["reasoning"])])

    # Each of the 3 requests reasons until its 4,096-token limit runs out
    assert rows["Completion tokens"][0] == "12,288"


def test_reasoning_until_a_limit_is_left_out_of_the_estimate_when_no_limit_is_configured(caplog):
    gemini = "google/gemini-3.7-flash"
    counter = WordCountingLiteLLM()
    expected = sum(
        counter.token_counter(gemini, text=json.dumps({"translation": draft}, ensure_ascii=False)) for draft in DRAFTS
    )

    rows = _run_dry(caplog, {"model": gemini}, models=[_listing(gemini, supported_parameters=["reasoning"])])

    assert rows["Completion tokens"][0] == f"{expected:,}"


def test_a_dry_run_adds_the_usage_it_reports_to_a_total(caplog):
    factory = MockDryRunSegmentPosteditorFactory([_listing()])
    reported = _run_dry(caplog, factory=factory)
    total = UsageTotal()
    table = UsageSummaryTable("Total")

    factory.add_usage_to(total)
    total.add_rows_to(table)

    totalled = summary_table_rows(table.render())
    for label in ("Requests", "Prompt tokens", "Completion tokens", "Cost"):
        assert totalled[label][0] == reported[label][0]
