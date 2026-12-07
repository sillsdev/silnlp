import re
from typing import Any, Dict, List, Optional


class TiktokenChatCounter:
    """Counts a chat as OpenAI bills it: each message's strings plus 3 framing tokens, and 3 that prime the reply."""

    def __init__(self, encoding: Any) -> None:
        self._encoding = encoding

    def count(self, text: str) -> int:
        return len(self._encoding.encode(text, disallowed_special=()))

    def count_messages(self, messages: List[Dict[str, str]]) -> int:
        return 3 + sum(3 + sum(self.count(value) for value in m.values() if isinstance(value, str)) for m in messages)


class OpenAIModelName:
    def __init__(self, model: str) -> None:
        self._path = model.split("/")
        # OpenRouter's variants, such as ':free', name the same model.
        self._base_name = self._path[-1].split(":")[0]

    def billing_encoding(self, tiktoken: Any) -> Optional[str]:
        if not self._is_openai():
            return None
        try:
            return tiktoken.encoding_name_for_model(self._base_name)
        except KeyError:
            # OpenAI models newer than the installed tiktoken, such as gpt-6.1-sol, bill with o200k_base.
            return "o200k_base" if re.match(r"gpt-\d|o\d", self._base_name) else None

    def _is_openai(self) -> bool:
        providers = self._path[:-1]
        return not providers or "openai" in providers or providers[0] in ("azure", "azure_ai")


class OpenAIEncodings:
    """LiteLLM counts OpenAI models it doesn't know with cl100k_base, overcounting most scripts billed in o200k_base."""

    def __init__(self, tiktoken: Any) -> None:
        self._tiktoken = tiktoken

    def chat_counter_for(self, model: str) -> Optional[TiktokenChatCounter]:
        name = OpenAIModelName(model).billing_encoding(self._tiktoken)
        return None if name is None else TiktokenChatCounter(self._tiktoken.get_encoding(name))


class TiktokenLoader:
    def __init__(self, litellm_loader: Any) -> None:
        self._litellm_loader = litellm_loader

    def load(self) -> Any:
        # LiteLLM points tiktoken at the encodings it bundles, so counting needs no download.
        self._litellm_loader.load()
        import tiktoken

        return tiktoken
