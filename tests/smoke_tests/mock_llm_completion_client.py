import json
from types import TracebackType
from typing import Any, Dict, List, Optional, Sequence, Type

from machine.translation.llm import Completion, LlmCompletionClient, RefusalError

from silnlp.common.posteditor import (
    DryRunSegmentPosteditorFactory,
    OpenRouterClientFactory,
    PosteditUsageEstimatorFactory,
)
from silnlp.nmt.openrouter_models import OpenRouterModelList


class MockLlmCompletionClient(LlmCompletionClient):
    """Post-edits every verse to the same text, but refuses verses whose source is in refused_sources."""

    def __init__(self, postedit: str = "Texto poseditado.", refused_sources: Sequence[str] = ()) -> None:
        super().__init__()
        self.postedit = postedit
        self.requests: List[List[Dict[str, str]]] = []
        self._refused_sources = refused_sources
        self.closed = False

    def complete(
        self, messages: List[Dict[str, str]], logprobs: bool = False, response_schema: Optional[Dict[str, Any]] = None
    ) -> Completion:
        self.requests.append(messages)
        # The prompt ends with the source of the verse to post-edit
        if any(messages[-1]["content"].endswith(source) for source in self._refused_sources):
            raise RefusalError(messages, "The provider refused the request.")
        if response_schema is not None and "verses" in response_schema["properties"]:
            verses = [
                {"number": number, "translation": self.postedit}
                for number in range(1, self._num_drafts_in(messages) + 1)
            ]
            return Completion(text=json.dumps({"verses": verses}), cost=0.01)
        return Completion(text=json.dumps({"translation": self.postedit}), cost=0.01)

    def _num_drafts_in(self, messages: List[Dict[str, str]]) -> int:
        return messages[-1]["content"].count("<draft number=")

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        self.closed = True


class MockOpenRouterClientFactory(OpenRouterClientFactory):
    def __init__(self, client: MockLlmCompletionClient) -> None:
        super().__init__(api_key=None)
        self._client = client
        self.models: List[str] = []
        self.request_parameters: List[Dict[str, Any]] = []

    def create(self, model: str, request_parameters: Dict[str, Any]) -> LlmCompletionClient:
        self.models.append(model)
        self.request_parameters.append(request_parameters)
        return self._client


class WordCountingLiteLLM:
    """LiteLLM's token counting, narrowed to a count of words, for a model it doesn't know can reason."""

    def token_counter(
        self, model: str, text: Optional[str] = None, messages: Optional[List[Dict[str, str]]] = None
    ) -> int:
        if messages is not None:
            return sum(len(message["content"].split()) for message in messages)
        assert text is not None
        return len(text.split())

    def supports_reasoning(self, model: str) -> bool:
        return False


class FixedOpenRouterModelList(OpenRouterModelList):
    def __init__(self, models: List[dict]) -> None:
        super().__init__()
        self._models = models

    def fetch(self) -> List[dict]:
        return self._models


class MockPosteditUsageEstimatorFactory(PosteditUsageEstimatorFactory):
    """Estimates from the listings given and a count of words, so a dry run needs neither the network nor LiteLLM."""

    def __init__(self, models: Sequence[dict] = ()) -> None:
        super().__init__(FixedOpenRouterModelList(list(models)), WordCountingLiteLLM())


class MockDryRunSegmentPosteditorFactory(DryRunSegmentPosteditorFactory):
    def __init__(self, models: Sequence[dict] = ()) -> None:
        super().__init__(MockPosteditUsageEstimatorFactory(models))
