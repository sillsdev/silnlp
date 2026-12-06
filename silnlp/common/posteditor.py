import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

from iso639 import Lang
from iso639.exceptions import InvalidLanguageValue
from machine.corpora import ScriptureRef
from machine.translation.llm import (
    ContextVerse,
    Example,
    ExampleRetrievalMethod,
    ExampleRetrieverFactory,
    LlmCompletionClient,
    LlmPostEditor,
    OpenRouterLlmCompletionClient,
    PostEditBatchError,
    PostEditResult,
    PostEditSegment,
)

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

    def get_postedit_remarks(self) -> List[str]:
        return ["The Passage Consistency option has been applied."] if self._passage_consistency else []

    def __eq__(self, other: object) -> bool:
        return isinstance(other, PosteditConfig) and self._passage_consistency == other._passage_consistency

    def __hash__(self) -> int:
        return hash(self._passage_consistency)


class OpenRouterClientFactory:
    def __init__(self, api_key: Optional[str]) -> None:
        self._api_key = api_key

    def create(self, model: str, request_parameters: Dict[str, Any]) -> LlmCompletionClient:
        if not self._api_key:
            raise ValueError("Post-editing needs an OpenRouter API key. Set OPENROUTER_API_KEY.")
        return OpenRouterLlmCompletionClient(model, api_key=self._api_key, **request_parameters)


class TrainingCorpus:
    def __init__(self, sources: Sequence[str], targets: Sequence[str], vrefs: Sequence[str]) -> None:
        self._sources = sources
        self._targets = targets
        self._targets_by_vref = dict(zip(vrefs, targets))

    def examples(self) -> List[Example]:
        return [Example(source, target) for source, target in zip(self._sources, self._targets) if source and target]

    def target_of(self, vref: str) -> str:
        return self._targets_by_vref.get(vref, "")


class DraftPosteditor:
    def __init__(
        self,
        llm_posteditor: LlmPostEditor,
        training_corpus: TrainingCorpus,
        context_verses: int,
        max_workers: int,
        segments_per_request: int,
    ) -> None:
        self._llm_posteditor = llm_posteditor
        self._training_corpus = training_corpus
        self._context_verses = context_verses
        self._max_workers = max_workers
        self._segments_per_request = segments_per_request

    def postedit(self, refs: Sequence[ScriptureRef], sources: Sequence[str], drafts: Sequence[str]) -> List[str]:
        verse_rows = [row for row, (ref, source) in enumerate(zip(refs, sources)) if ref.is_verse and source.strip()]
        vrefs = [str(refs[row].verse_ref) for row in verse_rows]
        verse_sources = [sources[row] for row in verse_rows]
        verse_targets = [self._training_corpus.target_of(vref) for vref in vrefs]
        segments = [
            PostEditSegment(
                verse_sources[position], drafts[row], self._context_verses_of(position, verse_sources, verse_targets)
            )
            for position, row in enumerate(verse_rows)
        ]
        results = self._postedit_segments(segments)

        failed_vrefs = [vref for vref, result in zip(vrefs, results) if not result.succeeded]
        if len(failed_vrefs) > 0:
            LOGGER.warning(f"These verses failed to post-edit and keep their draft: {' '.join(failed_vrefs)}")
        num_changed = sum(result.changed for result in results)
        cost = sum(result.total_cost for result in results)
        LOGGER.info(f"Post-edited {len(results)} verses, {num_changed} changed, at a cost of ${cost:.4f}")

        postedited = list(drafts)
        for row, result in zip(verse_rows, results):
            postedited[row] = result.translation
        return postedited

    def _context_verses_of(
        self, position: int, verse_sources: List[str], verse_targets: List[str]
    ) -> Tuple[ContextVerse, ...]:
        context_verses = []
        for offset in range(-self._context_verses, self._context_verses + 1):
            neighbour = position + offset
            if offset != 0 and 0 <= neighbour < len(verse_sources):
                context_verses.append(ContextVerse(offset, verse_sources[neighbour], verse_targets[neighbour]))
        return tuple(context_verses)

    def _postedit_segments(self, segments: List[PostEditSegment]) -> Sequence[PostEditResult]:
        try:
            return self._llm_posteditor.post_edit_batch(
                segments, max_workers=self._max_workers, segments_per_request=self._segments_per_request
            )
        except PostEditBatchError as error:
            LOGGER.warning(f"{error} The first error was: {error.__cause__}")
            return error.results


class PosteditorFactory:
    def __init__(self, config: dict) -> None:
        self._config = merge_dict(
            {
                "model": "openai/gpt-6.1-terra",
                "provider": None,
                "num_examples": 50,
                "example_retrieval": "coverage",
                "context_verses": 2,
                "max_workers": 8,
                "segments_per_request": 1,
                "max_attempts": 3,
                "source_language": None,
                "target_language": None,
                "openrouter": {},
            },
            config,
        )

    def create_completion_client(self, client_factory: OpenRouterClientFactory) -> LlmCompletionClient:
        return client_factory.create(self._config["model"], self._request_parameters())

    def create_posteditor(
        self, completion_client: LlmCompletionClient, src_iso: str, trg_iso: str, training_corpus: TrainingCorpus
    ) -> DraftPosteditor:
        example_retriever = ExampleRetrieverFactory.create_example_retriever(
            self._example_retrieval_method(), training_corpus.examples()
        )
        src_language = self._language_name(src_iso, "source_language")
        trg_language = self._language_name(trg_iso, "target_language")
        llm_posteditor = LlmPostEditor(
            completion_client,
            example_retriever,
            src_language,
            trg_language,
            num_examples=self._config["num_examples"],
            max_attempts=self._config["max_attempts"],
        )
        return DraftPosteditor(
            llm_posteditor,
            training_corpus,
            self._config["context_verses"],
            self._config["max_workers"],
            self._config["segments_per_request"],
        )

    def _request_parameters(self) -> Dict[str, Any]:
        # Without require_parameters, a provider that can't honor the JSON response schema ignores it
        provider: Dict[str, Any] = {"require_parameters": True}
        if self._config["provider"]:
            provider.update({"only": [self._config["provider"]], "allow_fallbacks": False})
        return merge_dict({"provider": provider}, self._config["openrouter"])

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
