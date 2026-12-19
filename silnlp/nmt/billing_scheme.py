import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class BilledTokenCount:
    """The tokens a provider bills one request for, which can be more than the request sends and gets back."""

    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int


class BillingScheme(ABC):
    @abstractmethod
    def count_billed_tokens(self, prompt_tokens: int, reply_tokens: int, reasoning_tokens: int) -> BilledTokenCount:
        pass


class DirectBillingScheme(BillingScheme):
    def count_billed_tokens(self, prompt_tokens: int, reply_tokens: int, reasoning_tokens: int) -> BilledTokenCount:
        return BilledTokenCount(prompt_tokens, reply_tokens + reasoning_tokens, reasoning_tokens)


class DraftAndJudgeBillingScheme(BillingScheme):
    """GPT-6's pro models bill a request as two drafts, then a judge that reads both behind a hidden prompt."""

    _NUM_DRAFTS = 2
    _JUDGE_REPLY_TOKENS = 15

    def __init__(self, model: str, hidden_prompt_tokens: int) -> None:
        self._model = model
        self._hidden_prompt_tokens = hidden_prompt_tokens
        self._announced = False
        # Requests are estimated from several threads.
        self._lock = threading.Lock()

    def count_billed_tokens(self, prompt_tokens: int, reply_tokens: int, reasoning_tokens: int) -> BilledTokenCount:
        self._announce()
        judge_prompt_tokens = self._hidden_prompt_tokens + prompt_tokens + self._NUM_DRAFTS * reply_tokens
        return BilledTokenCount(
            self._NUM_DRAFTS * prompt_tokens + judge_prompt_tokens,
            self._NUM_DRAFTS * (reply_tokens + reasoning_tokens) + self._JUDGE_REPLY_TOKENS,
            self._NUM_DRAFTS * reasoning_tokens,
        )

    def _announce(self) -> None:
        with self._lock:
            if self._announced:
                return
            self._announced = True
        LOGGER.info(
            "Dry run: %s bills each request as two drafts and a judge that reads both behind a hidden prompt of about "
            "%s tokens, so it is estimated at about three times the prompt tokens it sends and twice the reply tokens.",
            self._model,
            f"{self._hidden_prompt_tokens:,}",
        )
