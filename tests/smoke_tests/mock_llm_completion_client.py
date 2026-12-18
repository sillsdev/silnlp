import json
from types import TracebackType
from typing import Any, Dict, List, Optional, Sequence, Type

from machine.translation.llm import Completion, LlmCompletionClient, RefusalError

from silnlp.common.posteditor import OpenRouterClientFactory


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
