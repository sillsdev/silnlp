import logging
from contextlib import AbstractContextManager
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

from .context_verses import ContextVerseFinder, SourceVerse, TrainingCorpus
from .llm_request_log import ChatPrompt, LLMRequestDescription, LLMRequestLog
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


class OpenRouterClientFactory:
    def __init__(self, api_key: Optional[str]) -> None:
        self._api_key = api_key

    def create(self, model: str, request_parameters: Dict[str, Any]) -> LlmCompletionClient:
        if not self._api_key:
            raise MissingApiKeyError("No OpenRouter API key was found. Set OPENROUTER_API_KEY.")
        return OpenRouterLlmCompletionClient(model, api_key=self._api_key, **request_parameters)


class RecordingLlmCompletionClient(LlmCompletionClient):
    """Usage is counted by the client it wraps, not by this one."""

    def __init__(
        self, client: LlmCompletionClient, request_log: LLMRequestLog, request_description: LLMRequestDescription
    ) -> None:
        super().__init__()
        self._client = client
        self._request_group = request_log.create_group()
        self._request_description = request_description

    def complete(
        self, messages: List[Dict[str, str]], logprobs: bool = False, response_schema: Optional[Dict[str, Any]] = None
    ) -> Completion:
        request_record = self._request_group.start_request(self._request_description, ChatPrompt(messages))
        try:
            completion = self._client.complete(messages, logprobs, response_schema)
        except Exception as error:
            request_record.save_with_error(error)
            raise
        request_record.save_with_responses([completion.text])
        return completion

    def save_requests(self) -> None:
        self._request_group.save()

    def supports_logprobs(self) -> bool:
        return self._client.supports_logprobs()

    def count_tokens(self, text: str) -> Optional[int]:
        return self._client.count_tokens(text)

    def __enter__(self) -> "RecordingLlmCompletionClient":
        self._client.__enter__()
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        self._client.__exit__(exc_type, exc_value, traceback)


class DraftPosteditor(AbstractContextManager["DraftPosteditor"]):
    def __init__(
        self,
        completion_client: RecordingLlmCompletionClient,
        llm_posteditor: LlmPostEditor,
        context_verse_finder: ContextVerseFinder,
        max_workers: int,
        segments_per_request: int,
    ) -> None:
        self._completion_client = completion_client
        self._llm_posteditor = llm_posteditor
        self._context_verse_finder = context_verse_finder
        self._max_workers = max_workers
        self._segments_per_request = segments_per_request

    def __enter__(self) -> "DraftPosteditor":
        self._completion_client.__enter__()
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        self._completion_client.__exit__(exc_type, exc_value, traceback)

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
        results = self._postedit_segments(segments, self._context_verse_finder.are_consecutive(verse_refs_to_postedit))

        failed_vrefs = [str(verse_refs[row]) for row, result in zip(verse_rows, results) if not result.succeeded]
        if len(failed_vrefs) > 0:
            LOGGER.warning(f"These verses failed to post-edit and keep their draft: {' '.join(failed_vrefs)}")
        num_changed = sum(result.changed for result in results)
        cost = sum(result.total_cost for result in results)
        LOGGER.info(f"Post-edited {len(results)} verses, {num_changed} changed, at a cost of ${cost:.4f}")

        postedited = list(drafts)
        for row, result in zip(verse_rows, results):
            postedited[row] = result.translation
        return postedited

    def _postedit_segments(self, segments: List[PostEditSegment], consecutive: bool) -> Sequence[PostEditResult]:
        with tqdm(total=len(segments), desc="Post-editing", unit="verse") as progress_bar:
            try:
                return self._llm_posteditor.post_edit_batch(
                    segments,
                    max_workers=self._max_workers,
                    segments_per_request=self._segments_per_request,
                    # Segments sent together are shown as one passage only if no other verse comes between them
                    consecutive=consecutive,
                    # The status counts every verse finished so far, where tqdm adds to its count
                    progress=lambda status: progress_bar.update(status.step - progress_bar.n),
                )
            except PostEditBatchError as error:
                LOGGER.warning(f"{error} The first error was: {error.__cause__}")
                return error.results
            finally:
                # Saved for each text, so that its post-editing prompts follow the prompts that drafted it
                self._completion_client.save_requests()


class PosteditorFactory:
    _LLM_REQUEST_TYPE = "post-editing"

    def __init__(self, config: dict, client_factory: OpenRouterClientFactory, request_log: LLMRequestLog) -> None:
        self._client_factory = client_factory
        self._request_log = request_log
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
                "openrouter": {},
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
        example_retrieval_method = self._example_retrieval_method()
        src_language = self._language_name(src_iso, "source_language")
        trg_language = self._language_name(trg_iso, "target_language")
        completion_client = self._create_completion_client()
        example_retriever = ExampleRetrieverFactory.create_example_retriever(
            example_retrieval_method, training_corpus.examples()
        )
        llm_posteditor = LlmPostEditor(
            completion_client,
            example_retriever,
            src_language,
            trg_language,
            num_examples=self._config["num_examples"],
            max_attempts=self._config["max_attempts"],
        )
        return DraftPosteditor(
            completion_client,
            llm_posteditor,
            ContextVerseFinder(training_corpus, source_verses, self._config["context_verses"]),
            self._config["max_workers"],
            self._config["segments_per_request"],
        )

    def _create_completion_client(self) -> RecordingLlmCompletionClient:
        request_parameters = self._request_parameters()
        return RecordingLlmCompletionClient(
            self._client_factory.create(self._config["model"], request_parameters),
            self._request_log,
            LLMRequestDescription(self._LLM_REQUEST_TYPE, self._config["model"], request_parameters),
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
