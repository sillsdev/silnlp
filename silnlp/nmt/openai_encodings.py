import re
from typing import Any, Dict, List, Optional


class TiktokenChatCounter:
    """Counts a chat as OpenAI bills it: each message's content plus 3 framing tokens, and 3 that prime the reply."""

    def __init__(self, encoding: Any) -> None:
        self._encoding = encoding

    def count(self, text: str) -> int:
        return len(self._encoding.encode(text, disallowed_special=()))

    def count_messages(self, messages: List[Dict[str, str]]) -> int:
        return sum(self.count(message["content"]) + 3 for message in messages) + 3


class OpenAIEncodings:
    """LiteLLM counts OpenAI models it doesn't know with cl100k_base, overcounting most scripts billed in o200k_base."""

    def __init__(self, tiktoken: Any) -> None:
        self._tiktoken = tiktoken

    def chat_counter_for(self, model: str) -> Optional[TiktokenChatCounter]:
        name = self._encoding_name(model.split("/")[-1])
        return None if name is None else TiktokenChatCounter(self._tiktoken.get_encoding(name))

    def _encoding_name(self, model_name: str) -> Optional[str]:
        try:
            return self._tiktoken.encoding_name_for_model(model_name)
        except KeyError:
            # OpenAI models newer than the installed tiktoken, such as gpt-6.1-sol, bill with o200k_base.
            return "o200k_base" if re.match(r"gpt-|o\d", model_name) else None


class TiktokenLoader:
    def load(self) -> Any:
        # Deferred like LiteLLM, which installs it and must be imported first to point it at the bundled encodings.
        import tiktoken

        return tiktoken
