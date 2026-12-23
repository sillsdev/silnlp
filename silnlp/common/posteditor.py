import json
import logging
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from types import TracebackType
from typing import Any, Dict, List, Optional, Sequence, Type

from iso639 import Lang
from iso639.exceptions import InvalidLanguageValue
from machine.scripture import VerseRef
from machine.translation.llm import (
    Completion,
    ExampleRetrievalMethod,
    ExampleRetrieverFactory,
    LlmCompletionClient,
    LlmPostEditor,
    OpenRouterLlmCompletionClient,
    PostEditBatchError,
    PostEditResult,
    PostEditSegment,
)
from tqdm import tqdm

from ..nmt.chat_token_counter import LiteLLMTokenCounter
from ..nmt.dry_run_report import DryRunEstimate
from ..nmt.example_retrieval import LengthRatio
from ..nmt.litellm_loader import LiteLLMLoader
from ..nmt.llm_usage import UsageTotal
from ..nmt.openrouter_models import OpenRouterListing, OpenRouterListings, OpenRouterModelList
from ..nmt.prompt_caching import PromptCachingPolicy
from ..nmt.reasoning_estimate import LiteLLMReasoningEstimator, ReasoningEstimate, UnknownReasoning
from ..nmt.token_counter import TokenCounter
from ..nmt.usage_estimate import PriceList, RequestCostEstimator, UnknownPrices, UsageEstimator
from ..nmt.usage_summary_table import UsageSummaryTable
from .context_verses import ContextVerseFinder, SourceVerse, TrainingCorpus
from .utils import merge_dict

LOGGER = logging.getLogger(__name__)


class PosteditConfig:
    def __init__(self, config: dict) -> None:
        self._passage_consistency = bool(config.get("passage_consistency", False))

    def is_posteditor_required(self) -> bool:
        return self._passage_consistency

    def is_base_config(self) -> bool:
        return not self._passage_consistency

    def get_postedit_suffix(self) -> str:
        # "-" rather than postprocessing's "_", so a postedit letter can never be mistaken for a postprocess one
        return "-c" if self._passage_consistency else ""

    def get_options_label(self) -> str:
        return "passage_consistency" if self._passage_consistency else ""

    def get_postedit_remarks(self) -> List[str]:
        return ["The Passage Consistency option has been applied."] if self._passage_consistency else []

    def __eq__(self, other: object) -> bool:
        return isinstance(other, PosteditConfig) and self._passage_consistency == other._passage_consistency

    def __hash__(self) -> int:
        return hash(self._passage_consistency)


class MissingApiKeyError(Exception):
    pass


@dataclass(frozen=True)
class PosteditRequestSettings:
    model: str
    request_parameters: Dict[str, Any]
    max_workers: int
    segments_per_request: int


class LlmPostEditorFactory:
    """Builds machine.py's post-editor, with its examples and languages, around whichever client a run sends through."""

    def __init__(
        self,
        training_corpus: TrainingCorpus,
        example_retrieval_method: ExampleRetrievalMethod,
        src_language: str,
        trg_language: str,
        num_examples: int,
        max_attempts: int,
    ) -> None:
        self._training_corpus = training_corpus
        self._example_retriever = ExampleRetrieverFactory.create_example_retriever(
            example_retrieval_method, training_corpus.examples()
        )
        self._src_language = src_language
        self._trg_language = trg_language
        self._num_examples = num_examples
        self._max_attempts = max_attempts

    def create(self, completion_client: LlmCompletionClient) -> LlmPostEditor:
        return LlmPostEditor(
            completion_client,
            self._example_retriever,
            self._src_language,
            self._trg_language,
            num_examples=self._num_examples,
            max_attempts=self._max_attempts,
        )

    def create_length_ratio(self, token_counter: TokenCounter) -> LengthRatio:
        return self._training_corpus.create_length_ratio(token_counter)


class SegmentPosteditor(AbstractContextManager["SegmentPosteditor"]):
    @abstractmethod
    def postedit(self, segments: Sequence[PostEditSegment], consecutive: bool) -> Sequence[PostEditResult]:
        """Returns a result per segment, in order, with the draft kept for each one that failed."""

    def produces_postedits(self) -> bool:
        return True

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        pass


class OpenRouterSegmentPosteditor(SegmentPosteditor):
    def __init__(
        self, completion_client: LlmCompletionClient, llm_posteditor: LlmPostEditor, settings: PosteditRequestSettings
    ) -> None:
        self._completion_client = completion_client
        self._llm_posteditor = llm_posteditor
        self._settings = settings

    def __enter__(self) -> "OpenRouterSegmentPosteditor":
        self._completion_client.__enter__()
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        self._completion_client.__exit__(exc_type, exc_value, traceback)

    def postedit(self, segments: Sequence[PostEditSegment], consecutive: bool) -> Sequence[PostEditResult]:
        with tqdm(total=len(segments), desc="Post-editing", unit="verse") as progress_bar:
            try:
                results = self._llm_posteditor.post_edit_batch(
                    segments,
                    max_workers=self._settings.max_workers,
                    segments_per_request=self._settings.segments_per_request,
                    # Segments sent together are shown as one passage only if no other verse comes between them
                    consecutive=consecutive,
                    # The status counts every verse finished so far, where tqdm adds to its count
                    progress=lambda status: progress_bar.update(status.step - progress_bar.n),
                )
            except PostEditBatchError as error:
                LOGGER.warning(f"{error} The first error was: {error.__cause__}")
                results = error.results
        num_changed = sum(result.changed for result in results)
        cost = sum(result.total_cost for result in results)
        LOGGER.info(f"Post-edited {len(results)} verses, {num_changed} changed, at a cost of ${cost:.4f}")
        return results


class OpenRouterClientFactory:
    def __init__(self, api_key: Optional[str]) -> None:
        self._api_key = api_key

    def create(self, model: str, request_parameters: Dict[str, Any]) -> LlmCompletionClient:
        if not self._api_key:
            raise MissingApiKeyError("No OpenRouter API key was found. Set OPENROUTER_API_KEY.")
        return OpenRouterLlmCompletionClient(model, api_key=self._api_key, **request_parameters)


class SegmentPosteditorFactory(ABC):
    @abstractmethod
    def create(
        self, settings: PosteditRequestSettings, llm_posteditor_factory: LlmPostEditorFactory
    ) -> SegmentPosteditor:
        pass

    def should_postedit(self, already_postedited: bool) -> bool:
        return not already_postedited


class OpenRouterSegmentPosteditorFactory(SegmentPosteditorFactory):
    def __init__(self, client_factory: OpenRouterClientFactory) -> None:
        self._client_factory = client_factory

    def create(
        self, settings: PosteditRequestSettings, llm_posteditor_factory: LlmPostEditorFactory
    ) -> SegmentPosteditor:
        completion_client = self._client_factory.create(settings.model, settings.request_parameters)
        return OpenRouterSegmentPosteditor(
            completion_client, llm_posteditor_factory.create(completion_client), settings
        )


class DraftPosteditor(AbstractContextManager["DraftPosteditor"]):
    def __init__(self, segment_posteditor: SegmentPosteditor, context_verse_finder: ContextVerseFinder) -> None:
        self._segment_posteditor = segment_posteditor
        self._context_verse_finder = context_verse_finder

    def __enter__(self) -> "DraftPosteditor":
        self._segment_posteditor.__enter__()
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        self._segment_posteditor.__exit__(exc_type, exc_value, traceback)

    def produces_postedits(self) -> bool:
        return self._segment_posteditor.produces_postedits()

    def postedit(
        self, verse_refs: Sequence[Optional[VerseRef]], sources: Sequence[str], drafts: Sequence[str]
    ) -> List[str]:
        verse_rows = [
            row for row, (ref, source) in enumerate(zip(verse_refs, sources)) if ref is not None and source.strip()
        ]
        verse_refs_to_postedit = [verse_refs[row] for row in verse_rows]
        context_verses = self._context_verse_finder.find(verse_refs_to_postedit, [sources[row] for row in verse_rows])
        segments = [
            PostEditSegment(sources[row], drafts[row], context) for row, context in zip(verse_rows, context_verses)
        ]
        results = self._segment_posteditor.postedit(
            segments, self._context_verse_finder.are_consecutive(verse_refs_to_postedit)
        )

        failed_vrefs = [str(verse_refs[row]) for row, result in zip(verse_rows, results) if not result.succeeded]
        if len(failed_vrefs) > 0:
            LOGGER.warning(f"These verses failed to post-edit and keep their draft: {' '.join(failed_vrefs)}")

        postedited = list(drafts)
        for row, result in zip(verse_rows, results):
            postedited[row] = result.translation
        return postedited


class DraftPosteditorFactory:
    def __init__(self, config: dict, segment_posteditor_factory: SegmentPosteditorFactory) -> None:
        self._segment_posteditor_factory = segment_posteditor_factory
        self._config = merge_dict(
            {
                "model": "openai/gpt-6.1-sol",
                "provider": ["openai/flex", "openai"],
                "num_examples": 300,
                "example_retrieval": "coverage",
                "context_verses": 2,
                "max_workers": 8,
                "segments_per_request": 15,
                "max_attempts": 3,
                "source_language": None,
                "target_language": None,
                "openrouter": {"seed": 111},
            },
            config,
        )

    def create_posteditor(
        self,
        src_iso: str,
        trg_iso: str,
        training_corpus: TrainingCorpus,
        source_verses: Sequence[SourceVerse],
    ) -> DraftPosteditor:
        llm_posteditor_factory = LlmPostEditorFactory(
            training_corpus,
            self._example_retrieval_method(),
            self._language_name(src_iso, "source_language"),
            self._language_name(trg_iso, "target_language"),
            self._config["num_examples"],
            self._config["max_attempts"],
        )
        settings = PosteditRequestSettings(
            self._config["model"],
            self._request_parameters(),
            self._config["max_workers"],
            self._config["segments_per_request"],
        )
        segment_posteditor = self._segment_posteditor_factory.create(settings, llm_posteditor_factory)
        return DraftPosteditor(
            segment_posteditor,
            ContextVerseFinder(training_corpus, source_verses, self._config["context_verses"]),
        )

    def _request_parameters(self) -> Dict[str, Any]:
        routing: Dict[str, Any] = {}
        providers = self._providers()
        if providers:
            routing["provider"] = {"only": providers, "order": providers, "allow_fallbacks": False}
        return merge_dict(routing, self._config["openrouter"])

    def _providers(self) -> List[str]:
        provider = self._config["provider"]
        if not provider:
            return []
        return [provider] if isinstance(provider, str) else list(provider)

    def _example_retrieval_method(self) -> ExampleRetrievalMethod:
        method = self._config["example_retrieval"]
        if method.upper() not in ExampleRetrievalMethod.__members__:
            raise ValueError(f"Unknown postedit example_retrieval '{method}'. Use 'coverage' or 'tfidf'.")
        return ExampleRetrievalMethod[method.upper()]

    def _language_name(self, iso: str, config_key: str) -> str:
        if self._config[config_key]:
            return self._config[config_key]
        try:
            return Lang(iso).name
        except InvalidLanguageValue as error:
            raise ValueError(
                f"No language name was found for the ISO code '{iso}'. "
                f"Set infer.posteditor.{config_key} in config.yml."
            ) from error


class PosteditUsageEstimatorFactory:
    """Builds the estimator a dry run uses for the post-editing requests that would go to an OpenRouter model."""

    def __init__(self, openrouter_models: Optional[OpenRouterModelList] = None, litellm: Any = None) -> None:
        """Nothing is fetched from `openrouter_models` unless a run's post-editing has to be estimated."""
        self._openrouter_models = openrouter_models if openrouter_models is not None else OpenRouterModelList()
        self._litellm = litellm

    def create(self, settings: PosteditRequestSettings, llm_posteditor_factory: LlmPostEditorFactory) -> UsageEstimator:
        litellm = self._litellm if self._litellm is not None else LiteLLMLoader().load()
        # LiteLLM's name for the model, under which it knows its tokenizer and whether it can reason
        litellm_model = f"openrouter/{settings.model}"
        token_counter = LiteLLMTokenCounter(litellm_model, litellm)
        listing = OpenRouterListings(self._openrouter_models).find(settings.model)
        cost_estimator = RequestCostEstimator(
            self._prices(listing),
            self._reasoning(litellm_model, settings.request_parameters, listing, litellm),
            PromptCachingPolicy.for_model(settings.model),
        )
        length_ratio = llm_posteditor_factory.create_length_ratio(token_counter)
        LOGGER.info(
            "Dry run: nothing is sent to OpenRouter. Each post-edit is estimated at its draft's length, or, where "
            "there is no draft, at its source's length scaled by %s.",
            length_ratio.describe(),
        )
        return UsageEstimator(token_counter, length_ratio, cost_estimator, settings.max_workers)

    def _prices(self, listing: Optional[OpenRouterListing]) -> PriceList:
        return listing.prices() if listing is not None else UnknownPrices()

    def _reasoning(
        self,
        litellm_model: str,
        request_parameters: Dict[str, Any],
        listing: Optional[OpenRouterListing],
        litellm: Any,
    ) -> ReasoningEstimate:
        configured_max_tokens = request_parameters.get("max_tokens")
        max_tokens = configured_max_tokens or (listing.max_output_tokens() if listing is not None else None)
        if max_tokens is None:
            return UnknownReasoning(litellm_model)
        estimator = LiteLLMReasoningEstimator(litellm_model, request_parameters, int(max_tokens), litellm)
        estimate = estimator.estimate(listed_as_reasoning=listing is not None and listing.can_reason())
        return estimate if configured_max_tokens else estimate.for_uncapped_requests()


class EstimatingLlmCompletionClient(LlmCompletionClient):
    """Stands in for OpenRouter in a dry run, answering a request with the texts its reply is estimated from."""

    def __init__(self, estimator: UsageEstimator, texts: Sequence[str], stand_in_sources: Sequence[str]) -> None:
        super().__init__()
        self._estimator = estimator
        self._texts = texts
        self._stand_in_sources = stand_in_sources

    def complete(
        self, messages: List[Dict[str, str]], logprobs: bool = False, response_schema: Optional[Dict[str, Any]] = None
    ) -> Completion:
        text = self._reply(response_schema)
        self._estimator.estimate_with_stand_ins(messages, text, self._stand_in_sources)
        # A reply in the shape asked for, since machine.py splits and retries a request whose reply it can't read
        return Completion(text=text)

    def _reply(self, response_schema: Optional[Dict[str, Any]]) -> str:
        reply: Dict[str, Any]
        if response_schema is not None and "verses" in response_schema["properties"]:
            reply = {"verses": [{"number": n, "translation": text} for n, text in enumerate(self._texts, 1)]}
        else:
            reply = {"translation": self._texts[0]}
        return json.dumps(reply, ensure_ascii=False)


class EstimatingSegmentPosteditor(SegmentPosteditor):
    """Builds every request a run would send and estimates its cost, but sends nothing and keeps every draft."""

    def __init__(
        self, estimator: UsageEstimator, llm_posteditor_factory: LlmPostEditorFactory, segments_per_request: int
    ) -> None:
        self._estimator = estimator
        self._llm_posteditor_factory = llm_posteditor_factory
        self._segments_per_request = segments_per_request

    def postedit(self, segments: Sequence[PostEditSegment], consecutive: bool) -> Sequence[PostEditResult]:
        # A blank draft, as a dry run of a hosted LLM leaves, gets its source in its place, as machine.py needs text
        stand_ins = [not segment.draft.strip() for segment in segments]
        segments = [
            replace(segment, draft=segment.source) if stand_in else segment
            for segment, stand_in in zip(segments, stand_ins)
        ]
        results: List[PostEditResult] = []
        with tqdm(total=len(segments), desc="Estimating post-editing", unit="verse") as progress_bar:
            for start in range(0, len(segments), self._segments_per_request):
                request_segments = segments[start : start + self._segments_per_request]
                # Each request gets its own client, since a client sees only the prompt and not which verses it covers
                texts = [segment.draft for segment in request_segments]
                request_stand_ins = stand_ins[start : start + self._segments_per_request]
                stand_in_sources = [
                    segment.source for segment, stand_in in zip(request_segments, request_stand_ins) if stand_in
                ]
                client = EstimatingLlmCompletionClient(self._estimator, texts, stand_in_sources)
                results.extend(
                    self._llm_posteditor_factory.create(client).post_edit_batch(
                        request_segments, segments_per_request=len(request_segments), consecutive=consecutive
                    )
                )
                progress_bar.update(len(request_segments))
        return results

    def produces_postedits(self) -> bool:
        return False


class DryRunSegmentPosteditorFactory(SegmentPosteditorFactory, DryRunEstimate):
    """Builds post-editors that estimate what their requests to OpenRouter would cost, and send nothing."""

    def __init__(self, estimator_factory: Optional[PosteditUsageEstimatorFactory] = None) -> None:
        self._estimator_factory = (
            estimator_factory if estimator_factory is not None else PosteditUsageEstimatorFactory()
        )
        self._model: Optional[str] = None
        self._estimator: Optional[UsageEstimator] = None
        self._num_already_postedited = 0

    def create(
        self, settings: PosteditRequestSettings, llm_posteditor_factory: LlmPostEditorFactory
    ) -> SegmentPosteditor:
        # One estimator for the whole run, as a run post-edits with one model, so its notes cover every request
        if self._estimator is None:
            self._model = settings.model
            self._estimator = self._estimator_factory.create(settings, llm_posteditor_factory)
        return EstimatingSegmentPosteditor(self._estimator, llm_posteditor_factory, settings.segments_per_request)

    def should_postedit(self, already_postedited: bool) -> bool:
        if already_postedited:
            self._num_already_postedited += 1
        # Even finished predictions are estimated, so that the dry run can say what post-editing them again would take
        return True

    def would_postedit(self) -> bool:
        return self._estimator is not None

    def add_usage_to(self, total: UsageTotal) -> None:
        if self._estimator is not None:
            self._estimator.add_usage_to(total)

    def report_estimate(self) -> None:
        if self._model is None or self._estimator is None:
            return
        table = UsageSummaryTable(f"Dry run: post-editing with {self._model} would take")
        self._estimator.add_rows_to(table)
        if self._num_already_postedited > 0:
            table.add_row(
                "Predictions already post-edited",
                f"{self._num_already_postedited:,}",
                "included above, but skipped by a real run without --force-infer",
            )
        # One record, so that nothing logged alongside can come between the table's rows.
        LOGGER.info(table.render())
