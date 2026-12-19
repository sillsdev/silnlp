import logging
import threading
from typing import Any, Dict, List, Optional

from .chat_format import ChatFormat
from .model_tokenizer import ModelTokenizer
from .token_counter import TokenCounter

LOGGER = logging.getLogger(__name__)


class LiteLLMTokenCounter(TokenCounter):
    def __init__(self, model: str, litellm: Any) -> None:
        self._model = model
        self._litellm = litellm

    def count_tokens(self, text: str) -> Optional[int]:
        try:
            return int(self._litellm.token_counter(model=self._model, text=text))
        except Exception:
            LOGGER.warning("Could not count tokens for '%s'.", self._model, exc_info=True)
            return None

    def count_message_tokens(self, messages: List[Dict[str, str]]) -> Optional[int]:
        try:
            return int(self._litellm.token_counter(model=self._model, messages=messages))
        except Exception:
            LOGGER.warning("Could not count tokens for '%s'.", self._model, exc_info=True)
            return None


class FormattedChatTokenCounter(TokenCounter):
    """Counts a chat as its provider bills it: the text with the model's own tokenizer, plus the format around it."""

    def __init__(
        self, model: str, tokenizer: ModelTokenizer, chat_format: ChatFormat, tokenizer_description: str
    ) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._chat_format = chat_format
        self._tokenizer_description = tokenizer_description
        self._announced = False
        # Requests are counted from several threads.
        self._lock = threading.Lock()

    def count_tokens(self, text: str) -> Optional[int]:
        try:
            tokens = self._tokenizer.count(text)
        except Exception:
            LOGGER.warning(
                "Could not count tokens for '%s' with %s.", self._model, self._tokenizer_description, exc_info=True
            )
            return None
        self._announce()
        return tokens

    def count_message_tokens(self, messages: List[Dict[str, str]]) -> Optional[int]:
        text_tokens = super().count_message_tokens(messages)
        return None if text_tokens is None else text_tokens + self._chat_format.count_framing_tokens(messages)

    def count_reply_tokens(self, text_tokens: int) -> int:
        return text_tokens + self._chat_format.count_reply_framing_tokens()

    def _announce(self) -> None:
        with self._lock:
            if self._announced:
                return
            self._announced = True
        LOGGER.info("Counting the tokens of %s with %s.", self._model, self._tokenizer_description)


class PreferredTokenCounter(TokenCounter):
    """Counts with a more accurate counter for as long as it can count, and with LiteLLM's after."""

    def __init__(self, preferred: TokenCounter, fallback: LiteLLMTokenCounter) -> None:
        self._preferred = preferred
        self._fallback = fallback
        self._preferred_failed = False
        # Requests are counted from several threads.
        self._lock = threading.Lock()

    def count_tokens(self, text: str) -> Optional[int]:
        if not self._preferred_failed:
            tokens = self._preferred.count_tokens(text)
            if tokens is not None:
                return tokens
            self._give_up_on_preferred()
        return self._fallback.count_tokens(text)

    def count_message_tokens(self, messages: List[Dict[str, str]]) -> Optional[int]:
        if not self._preferred_failed:
            tokens = self._preferred.count_message_tokens(messages)
            if tokens is not None:
                return tokens
            self._give_up_on_preferred()
        return self._fallback.count_message_tokens(messages)

    def count_reply_tokens(self, text_tokens: int) -> int:
        counter = self._fallback if self._preferred_failed else self._preferred
        return counter.count_reply_tokens(text_tokens)

    def _give_up_on_preferred(self) -> None:
        with self._lock:
            if self._preferred_failed:
                return
            self._preferred_failed = True
        LOGGER.warning(
            "Counting tokens with LiteLLM from now on, which can be far off for text outside the Latin script, so "
            "estimates may be less accurate."
        )
