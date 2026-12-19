from abc import ABC, abstractmethod
from typing import Dict, Sequence


class ChatFormat(ABC):
    """The tokens a provider wraps around a chat's messages and its reply, which it bills like their text."""

    @abstractmethod
    def count_framing_tokens(self, messages: Sequence[Dict[str, str]]) -> int:
        pass

    def count_reply_framing_tokens(self) -> int:
        return 0


class HarmonyChatFormat(ChatFormat):
    """OpenAI's harmony format, whose framing matched what GPT-6 models bill to the token."""

    # <|start|>, the role, <|message|> and <|end|>.
    _TOKENS_PER_MESSAGE = 4
    # <|channel|> and the channel's name, which only an assistant's message carries.
    _TOKENS_PER_ASSISTANT_CHANNEL = 2
    # <|start|>assistant, which opens the reply.
    _REPLY_OPENING_TOKENS = 2
    # <|channel|>final<|message|> before the reply's text and <|return|> after it.
    _REPLY_FRAMING_TOKENS = 4

    def count_framing_tokens(self, messages: Sequence[Dict[str, str]]) -> int:
        num_assistant_messages = sum(1 for message in messages if message["role"] == "assistant")
        return (
            self._TOKENS_PER_MESSAGE * len(messages)
            + self._TOKENS_PER_ASSISTANT_CHANNEL * num_assistant_messages
            + self._REPLY_OPENING_TOKENS
        )

    def count_reply_framing_tokens(self) -> int:
        return self._REPLY_FRAMING_TOKENS


class Gemini3ChatFormat(ChatFormat):
    """Gemini 3's format, which bills one token for each turn and none for the system instruction."""

    def count_framing_tokens(self, messages: Sequence[Dict[str, str]]) -> int:
        return sum(1 for message in messages if message["role"] != "system")


class Gemini4ChatFormat(ChatFormat):
    """Gemini 4 bills every request for a hidden preamble, as well as for each message's framing."""

    _HIDDEN_PREAMBLE_TOKENS = 29
    _TOKENS_PER_MESSAGE = 5

    def count_framing_tokens(self, messages: Sequence[Dict[str, str]]) -> int:
        return self._HIDDEN_PREAMBLE_TOKENS + self._TOKENS_PER_MESSAGE * len(messages)
