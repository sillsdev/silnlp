"""In-context learning translation with a hosted LLM: a Config/NMTModel implementation that
prompts with examples from the training corpus instead of fine-tuning, via LiteLLM."""

import hashlib
import json
import logging
import random
import re
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime
from email.utils import parsedate_to_datetime
from itertools import zip_longest
from pathlib import Path
from typing import (
    Any,
    Callable,
    ContextManager,
    Dict,
    Generator,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    TextIO,
    Tuple,
    Union,
)

import yaml

from ..common.environment import SilNlpEnv
from ..common.llm_request_log import (
    ChatPrompt,
    LLMRequestDescription,
    LLMRequestGroup,
    LLMRequestLog,
    NullLLMRequestLog,
)
from ..common.translation_data_structures import DraftGroup, SentenceTranslation, SentenceTranslationGroup
from ..common.translator import generate_confidence_files
from ..common.utils import merge_dict
from .config import CheckpointType, DryRunModel, Language, NMTModel
from .chat_token_counter import LiteLLMTokenCounter
from .example_retrieval import (
    CorpusPair,
    CorpusPairProvider,
    CoverageExampleRetriever,
    Example,
    PreferredCorpusPairProvider,
    TargetLanguageProfile,
    TranslationMemory,
)
from .llm_config import (
    LLMConfig,
    PlainPromptMessagesFactory,
    PromptBuilder,
    PromptConfig,
    PromptDefaults,
    PromptMessages,
    PromptMessagesFactory,
    PromptTemplate,
    PromptTemplateCollection,
)
from .hosted_model_profile import HostedModelProfile, HostedModelProfileCatalog
from .llm_usage import RequestUsage, RunUsage
from .openrouter_models import OpenRouterListing, OpenRouterListings, OpenRouterModelList
from .prompt_caching import PromptCachingPolicy
from .reasoning_estimate import LiteLLMReasoningEstimator
from .token_counter import TokenCounter
from .usage_estimate import LiteLLMPriceList, RequestCostEstimator, UnknownPrices, UsageEstimator
from .usage_summary_table import UsageSummaryTable

LOGGER = logging.getLogger(__name__)


class CodeFenceRemover:
    """Removes the ``` fence that a model may wrap a whole reply in."""

    _PATTERN = re.compile(r"^\s*```[^\n]*\n(.*?)\n?\s*```\s*$", re.DOTALL)

    def remove_from(self, text: str) -> str:
        match = self._PATTERN.match(text.strip())
        return match.group(1) if match is not None else text


class TranslationLabelRemover:
    """Removes a label such as "Spanish:" or "Translation:" that a model may put before its answer."""

    _WORDS = ("target", "translation", "output", "answer")

    def __init__(self, trg_lang_name: str) -> None:
        words = "|".join(re.escape(word) for word in (trg_lang_name, *self._WORDS) if word != "")
        self._pattern = re.compile(rf"^\s*({words})\s*[:\-]\s*", re.IGNORECASE)

    def remove_from(self, line: str) -> str:
        return self._pattern.sub("", line)


class SingleReplyReader:
    """Reads the reply to a request for one segment."""

    def __init__(self, label_remover: TranslationLabelRemover, profile: TargetLanguageProfile) -> None:
        self._fence = CodeFenceRemover()
        self._label = label_remover
        self._profile = profile

    def read(self, text: str) -> str:
        """One line per segment, so a reply with an aside keeps only its most target-like line."""
        lines = []
        for raw_line in self._fence.remove_from(text).strip().splitlines():
            line = self._label.remove_from(raw_line.strip().strip("`").strip()).strip()
            if line != "":
                lines.append(line)
        if len(lines) == 0:
            return ""
        # On a tie, as when there is no target corpus, the last line wins, since asides tend to come first.
        return max(reversed(lines), key=self._profile.resemblance)


class BatchReplyReader:
    """Reads the reply to a batched request, which asks for one numbered line per segment."""

    _NUMBERED_LINE = re.compile(r"^\s*(\d{1,4})\s*[.):\]]\s*(.*)$")

    def __init__(self, num_segments: int) -> None:
        self._fence = CodeFenceRemover()
        self._num_segments = num_segments

    def read(self, text: str) -> Optional[List[str]]:
        """None when the reply is malformed, which is the signal for the caller's recovery ladder.
        Unnumbered lines continue the preceding translation, and any preamble is ignored."""
        if self._num_segments <= 0:
            return []
        parsed: Dict[int, List[str]] = {}
        current: Optional[int] = None
        for line in self._fence.remove_from(text).splitlines():
            match = self._NUMBERED_LINE.match(line)
            if match is not None:
                index = int(match.group(1))
                if index in parsed:
                    return None
                current = index
                parsed[index] = [match.group(2).strip()]
            elif current is not None and line.strip() != "":
                parsed[current].append(line.strip())
        numbers = range(1, self._num_segments + 1)
        if set(parsed) != set(numbers):
            return None
        translations = [" ".join(part for part in parsed[i] if part != "").strip() for i in numbers]
        # Only segments with a source are sent, so a blank entry is as unusable as a missing one.
        return None if "" in translations else translations


@dataclass(frozen=True)
class TokenLogprob:
    token: str
    logprob: float


@dataclass(frozen=True)
class Completion:
    """A reply from the model, with whatever the provider reported alongside it."""

    text: str
    token_logprobs: List[TokenLogprob] = field(default_factory=list)
    usage: RequestUsage = field(default_factory=RequestUsage)
    # True for a reply saved by an earlier run, whose cost that run already paid.
    reused: bool = False

    def to_sentence_translation(self) -> SentenceTranslation:
        """``tokens`` holds the whole translation, not the provider's subword tokens, because the
        predictions file is raw text written by space-joining them."""
        return SentenceTranslation(
            self.text,
            [self.text],
            [entry.logprob for entry in self.token_logprobs],
            self.mean_logprob(),
            starts_with_special_token=False,
        )

    def mean_logprob(self) -> Optional[float]:
        if len(self.token_logprobs) == 0:
            return None
        return sum(entry.logprob for entry in self.token_logprobs) / len(self.token_logprobs)

    def is_empty(self) -> bool:
        return self.text.strip() == ""

    def with_usage_of(self, earlier: "Completion") -> "Completion":
        """This reply, also billed for an earlier attempt that was discarded."""
        return replace(self, usage=self.usage.including_retried_attempt(earlier.usage))

    def count_in(self, run_usage: RunUsage) -> None:
        if self.reused:
            run_usage.add_reused_reply()
        else:
            run_usage.add_request(self.usage)


@dataclass(frozen=True)
class CompletionSettings:
    """What a provider needs for one request, apart from the messages themselves."""

    temperature: float
    max_new_tokens: int
    num_retries: int
    request_timeout: int


class LiteLLMResponse:
    def __init__(self, response: Any, litellm: Any) -> None:
        self._response = response
        self._litellm = litellm

    def to_completion(self, want_logprobs: bool) -> Completion:
        return Completion(self.text(), self.token_logprobs() if want_logprobs else [], self.usage())

    def text(self) -> str:
        content = self._field(self._field(self._choice(), "message"), "content")
        return content if content is not None else ""

    def token_logprobs(self) -> List[TokenLogprob]:
        """A provider without logprobs omits them rather than failing, so every level is optional."""
        content = self._field(self._field(self._choice(), "logprobs"), "content")
        if not content:
            return []
        token_logprobs: List[TokenLogprob] = []
        for entry in content:
            token = self._field(entry, "token")
            logprob = self._field(entry, "logprob")
            if token is None or logprob is None:
                continue
            token_logprobs.append(TokenLogprob(str(token), float(logprob)))
        return token_logprobs

    def usage(self) -> RequestUsage:
        prompt_tokens = int(self._field(self._reported_usage(), "prompt_tokens") or 0)
        completion_tokens = int(self._field(self._reported_usage(), "completion_tokens") or 0)
        # OpenRouter reports what it billed, which LiteLLM, having no prices for OpenRouter, can't work out.
        reported_cost = self._field(self._reported_usage(), "cost")
        if reported_cost is not None:
            return RequestUsage.of_priced_request(prompt_tokens, completion_tokens, float(reported_cost))
        try:
            cost = float(self._litellm.completion_cost(completion_response=self._response))
        except Exception:
            LOGGER.debug("No pricing available for this response; reporting its cost as unknown.", exc_info=True)
            return RequestUsage.of_unpriced_request(prompt_tokens, completion_tokens)
        return RequestUsage.of_priced_request(prompt_tokens, completion_tokens, cost)

    def _choice(self) -> Any:
        return self._field(self._response, "choices")[0]

    def _reported_usage(self) -> Any:
        return self._field(self._response, "usage")

    def _field(self, obj: Any, name: str) -> Any:
        """A LiteLLM response may be a dict or a pydantic model."""
        if obj is None:
            return None
        if isinstance(obj, dict):
            return obj.get(name)
        return getattr(obj, name, None)


class CompletionClient(TokenCounter):
    # Indirected so tests can substitute a scripted client without a network call.

    @abstractmethod
    def complete(self, messages: List[Dict[str, str]], logprobs: bool = False) -> Completion: ...

    def supports_logprobs(self) -> bool:
        return False

    def count_tokens(self, text: str) -> Optional[int]:
        return None


class LiteLLMLoader:
    def load(self) -> Any:
        # Deferred import, because the import is slow and the package is optional.
        try:
            import litellm
        except ImportError as e:
            raise ImportError(
                "Remote LLM experiments require the 'litellm' package, which is part of the "
                "'llm' extra. Install it with `uv sync --extra llm`."
            ) from e
        # Its feedback banner, printed on every failure, buries the warnings that say what failed.
        litellm.suppress_debug_info = True
        return litellm


class LiteLLMModelName:
    """A model as LiteLLM names it: the providers that route requests to it, then the last one's own name for it."""

    # LiteLLM providers that sign in to an account, interactively if need be, whenever a model is looked up.
    _SIGN_IN_PROVIDERS = ("chatgpt", "github_copilot")

    def __init__(self, name: str) -> None:
        self._name = name

    def is_on_openrouter(self) -> bool:
        return self._name.startswith("openrouter/")

    def find_in(self, listings: OpenRouterListings) -> Optional[OpenRouterListing]:
        return listings.find(self._name.removeprefix("openrouter/"))

    def ensure_lookups_need_no_sign_in(self) -> None:
        *providers, _ = self._name.split("/")
        signing_in = [provider for provider in providers if provider in self._SIGN_IN_PROVIDERS]
        if len(signing_in) == 0:
            return
        message = (
            f"LiteLLM signs in to an account through its '{signing_in[0]}' provider whenever it looks up "
            f"{self._name}, so a dry run can't estimate its usage without signing in."
        )
        if providers[0] != signing_in[0]:
            message += (
                f" If it is meant to be served by {providers[0]}, the part of its name after '{providers[0]}/' "
                f"must be {providers[0]}'s own name for it."
            )
        raise RuntimeError(message)


class LiteLLMCompletionClient(CompletionClient):
    def __init__(
        self,
        model: str,
        settings: CompletionSettings,
        litellm_options: Optional[dict] = None,
        litellm: Any = None,
        token_counter: Optional[TokenCounter] = None,
    ) -> None:
        """`litellm` is the test injection seam; production leaves it to be imported."""
        self._model = model
        self._settings = settings
        self._litellm_options: Dict[str, Any] = dict(litellm_options or {})
        self._litellm = litellm if litellm is not None else LiteLLMLoader().load()
        self._token_counter = token_counter if token_counter is not None else LiteLLMTokenCounter(model, self._litellm)
        self._caching_policy = PromptCachingPolicy.for_model(model)

    def count_tokens(self, text: str) -> Optional[int]:
        return self._token_counter.count_tokens(text)

    def count_message_tokens(self, messages: List[Dict[str, str]]) -> Optional[int]:
        return self._token_counter.count_message_tokens(messages)

    def count_reply_tokens(self, text_tokens: int) -> int:
        return self._token_counter.count_reply_tokens(text_tokens)

    def complete(self, messages: List[Dict[str, str]], logprobs: bool = False) -> Completion:
        # Configured options win, so that a run can still choose its own routing.
        litellm_options = {**self._routing_options(messages), **self._litellm_options}
        if logprobs:
            litellm_options["logprobs"] = True
        response = self._litellm.completion(
            model=self._model,
            messages=self._caching_policy.mark(messages),
            temperature=self._settings.temperature,
            max_tokens=self._settings.max_new_tokens,
            # RetryingCompletionClient owns retries; LiteLLM's need tenacity and hide the error that caused them.
            num_retries=0,
            timeout=self._settings.request_timeout,
            **litellm_options,
        )
        return LiteLLMResponse(response, self._litellm).to_completion(logprobs)

    def supports_logprobs(self) -> bool:
        try:
            supported = self._litellm.get_supported_openai_params(self._model) or []
        except Exception:
            LOGGER.warning("Could not determine which parameters %s supports.", self._model, exc_info=True)
            return False
        return "logprobs" in supported

    def _routing_options(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        return {}


class OpenRouterCompletionClient(LiteLLMCompletionClient):
    def _routing_options(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        system_message = next((message["content"] for message in messages if message["role"] == "system"), None)
        if system_message is None:
            return {}
        # Requests sharing a session go to one provider, the one whose cache already holds their system message.
        return {"session_id": hashlib.sha256(system_message.encode("utf-8")).hexdigest()}


class RequestedRetryDelay:
    def __init__(self, headers: Mapping[str, str]) -> None:
        lowercase_headers: Dict[str, str] = {name.lower(): value for name, value in headers.items()}
        self._seconds: Optional[float] = self._parse_seconds(lowercase_headers)

    def is_present(self) -> bool:
        return self._seconds is not None

    def is_longer_than(self, seconds: float) -> bool:
        return self._seconds is not None and self._seconds > seconds

    def choose_longer_wait(self, backoff_seconds: float) -> float:
        return backoff_seconds if self._seconds is None else max(backoff_seconds, self._seconds)

    def _parse_seconds(self, headers: Dict[str, str]) -> Optional[float]:
        milliseconds: Optional[float] = self._parse_non_negative_number(headers.get("retry-after-ms"))
        if milliseconds is not None:
            return milliseconds / 1000
        retry_after: Optional[str] = headers.get("retry-after")
        if retry_after is None:
            return None
        seconds: Optional[float] = self._parse_non_negative_number(retry_after)
        return seconds if seconds is not None else self._calculate_seconds_until(retry_after)

    def _parse_non_negative_number(self, text: Optional[str]) -> Optional[float]:
        if text is None:
            return None
        try:
            number: float = float(text)
        except ValueError:
            return None
        return number if number >= 0 else None

    def _calculate_seconds_until(self, http_date: str) -> Optional[float]:
        try:
            retry_time: datetime = parsedate_to_datetime(http_date)
        except (TypeError, ValueError):
            return None
        return max(retry_time.timestamp() - time.time(), 0.0)


class RetryPolicy:
    """Which failed requests are worth sending again, and how long to wait before each retry."""

    _RETRYABLE_CLIENT_ERRORS = (408, 409, 429)
    # Not "quota" or "billing": Gemini words its per-minute rate limits with both.
    _BILLING_PHRASES = ("credit", "insufficient_quota", "spend", "key limit")
    # A provider asking for longer is reporting a daily cap or an outage, which isn't worth holding a run for.
    _LONGEST_REQUESTED_RETRY_DELAY_SECONDS = 300

    def __init__(
        self, max_retries: int, delay_seconds: float = 5.0, sleep: Callable[[float], None] = time.sleep
    ) -> None:
        self._max_retries = max_retries
        self._delay_seconds = delay_seconds
        self._sleep = sleep

    def allows_retry(self, retry_number: int) -> bool:
        return retry_number <= self._max_retries

    def is_retryable(self, error: Exception) -> bool:
        requested_retry_delay = self._read_requested_retry_delay(error)
        if requested_retry_delay.is_longer_than(self._LONGEST_REQUESTED_RETRY_DELAY_SECONDS):
            LOGGER.warning(
                "The provider asked for a wait of over %d seconds before retrying; giving up.",
                self._LONGEST_REQUESTED_RETRY_DELAY_SECONDS,
            )
            return False
        status = getattr(error, "status_code", None)
        # A 402 usually means the account is out of credit, which waiting won't fix. OpenRouter also sends one when
        # running requests have reserved too much of the balance; only that 402 has Retry-After, and it soon clears.
        if status == 402:
            return requested_retry_delay.is_present()
        # Some providers report exhausted credit as a rate limit, and waiting never clears it.
        if any(phrase in str(error).lower() for phrase in self._BILLING_PHRASES):
            return False
        if isinstance(status, int) and 400 <= status < 500:
            return status in self._RETRYABLE_CLIENT_ERRORS
        return True

    def wait_before_retry(self, retry_number: int, error: Optional[Exception] = None) -> None:
        backoff_seconds = min(self._delay_seconds * retry_number, 8 * self._delay_seconds)
        if error is None:
            self._sleep(backoff_seconds)
        else:
            self._sleep(self._read_requested_retry_delay(error).choose_longer_wait(backoff_seconds))

    def _read_requested_retry_delay(self, error: Exception) -> RequestedRetryDelay:
        # LiteLLM keeps the provider's headers here; on OpenRouter errors `error.response` has lost them.
        return RequestedRetryDelay(getattr(error, "litellm_response_headers", None) or {})


class RetryingCompletionClient(CompletionClient):
    """Retries a malformed or empty reply, which providers send intermittently and LiteLLM does not retry."""

    def __init__(self, client: CompletionClient, policy: RetryPolicy) -> None:
        self._client = client
        self._policy = policy

    def complete(self, messages: List[Dict[str, str]], logprobs: bool = False) -> Completion:
        discarded: Optional[Completion] = None
        retries = 0
        while True:
            failure: Optional[Exception] = None
            try:
                completion = self._client.complete(messages, logprobs)
            except Exception as error:
                if not (self._policy.is_retryable(error) and self._policy.allows_retry(retries + 1)):
                    raise
                LOGGER.warning("A request failed (%s); retrying it.", error)
                failure = error
            else:
                if discarded is not None:
                    completion = completion.with_usage_of(discarded)
                if not completion.is_empty() or not self._policy.allows_retry(retries + 1):
                    return completion
                discarded = completion
                LOGGER.warning("The model returned an empty reply; retrying the request.")
            retries += 1
            self._policy.wait_before_retry(retries, failure)

    def supports_logprobs(self) -> bool:
        return self._client.supports_logprobs()

    def count_tokens(self, text: str) -> Optional[int]:
        return self._client.count_tokens(text)

    def count_message_tokens(self, messages: List[Dict[str, str]]) -> Optional[int]:
        return self._client.count_message_tokens(messages)

    def count_reply_tokens(self, text_tokens: int) -> int:
        return self._client.count_reply_tokens(text_tokens)


class RecordingCompletionClient(CompletionClient):
    def __init__(
        self, client: CompletionClient, request_group: LLMRequestGroup, request_description: LLMRequestDescription
    ) -> None:
        self._client = client
        self._request_group = request_group
        self._request_description = request_description

    def complete(self, messages: List[Dict[str, str]], logprobs: bool = False) -> Completion:
        request_record = self._request_group.start_request(self._request_description, ChatPrompt(messages))
        try:
            completion = self._client.complete(messages, logprobs)
        except Exception as error:
            request_record.save_with_error(error)
            raise
        request_record.save_with_responses([completion.text])
        return completion

    def supports_logprobs(self) -> bool:
        return self._client.supports_logprobs()

    def count_tokens(self, text: str) -> Optional[int]:
        return self._client.count_tokens(text)

    def count_message_tokens(self, messages: List[Dict[str, str]]) -> Optional[int]:
        return self._client.count_message_tokens(messages)

    def count_reply_tokens(self, text_tokens: int) -> int:
        return self._client.count_reply_tokens(text_tokens)


class SavedReplies:
    """Replies kept as they arrive, so that a run that stops partway can resume without paying for them again."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._replies: Dict[Tuple[str, int], Completion] = {}
        self._loaded = False
        self._discarded = False
        self._claims: Dict[str, int] = {}
        self._in_session = False
        self._file: Optional[TextIO] = None
        # Requests run on a thread pool.
        self._lock = threading.Lock()

    @contextmanager
    def session(self) -> Iterator[None]:
        # Read once, since save() keeps the replies in memory and a run opens a session per file or book.
        if not self._loaded:
            self._load()
            self._loaded = True
        with self._open_for_saving() as file:
            self._file = file
            self._in_session = True
            try:
                yield
            finally:
                self._file = None
                self._in_session = False
                self._claims = {}

    def discard(self) -> None:
        """Forgets the replies of earlier runs, once, so that replies saved since are kept."""
        with self._lock:
            if self._discarded:
                return
            self._discarded = True
            self._replies = {}
            self._loaded = True
            self._remove_file()

    def claim(self, key: str) -> Tuple[int, Optional[Completion]]:
        """Counts identical requests apart, so that several drafts of one segment each get their own reply."""
        with self._lock:
            if not self._in_session:
                return 0, None
            occurrence = self._claims.get(key, 0)
            self._claims[key] = occurrence + 1
            return occurrence, self._replies.get((key, occurrence))

    def save(self, key: str, occurrence: int, completion: Completion) -> None:
        with self._lock:
            if self._file is None:
                return
            self._replies[(key, occurrence)] = completion
            self._file.write(json.dumps(self._to_record(key, occurrence, completion), ensure_ascii=False) + "\n")
            self._file.flush()

    def _load(self) -> None:
        self._replies = {}
        if not self._path.is_file():
            return
        # Split on newlines alone, since JSON leaves U+2028 and U+0085 unescaped and splitlines() breaks at them.
        for line_number, line in enumerate(self._path.read_bytes().split(b"\n"), 1):
            if line.strip() == b"":
                continue
            try:
                key, occurrence, completion = self._from_record(json.loads(line.decode("utf-8")))
            except (ValueError, KeyError, TypeError):
                # A run killed mid-write leaves a partial last line, which can end inside a multibyte character.
                LOGGER.warning("Skipping unreadable line %d of %s.", line_number, self._path)
                continue
            self._replies[(key, occurrence)] = completion
        if len(self._replies) > 0:
            LOGGER.info(
                "%s holds %d replies from an earlier run; matching requests will reuse them.",
                self._path,
                len(self._replies),
            )

    @contextmanager
    def _open_for_saving(self) -> Iterator[Optional[TextIO]]:
        ends_mid_line = self._ends_mid_line()
        with self._path.open("a", encoding="utf-8") as file:
            if ends_mid_line:
                # Otherwise the first new reply would be appended to the partial line and lost with it.
                file.write("\n")
            yield file

    def _remove_file(self) -> None:
        self._path.unlink(missing_ok=True)

    def _ends_mid_line(self) -> bool:
        if not self._path.is_file() or self._path.stat().st_size == 0:
            return False
        with self._path.open("rb") as file:
            file.seek(-1, 2)
            return file.read(1) != b"\n"

    def _to_record(self, key: str, occurrence: int, completion: Completion) -> dict:
        return {
            "key": key,
            "occurrence": occurrence,
            "text": completion.text,
            "token_logprobs": [[entry.token, entry.logprob] for entry in completion.token_logprobs],
            **completion.usage.to_record(),
        }

    def _from_record(self, record: dict) -> Tuple[str, int, Completion]:
        completion = Completion(
            str(record["text"]),
            [TokenLogprob(str(token), float(logprob)) for token, logprob in record["token_logprobs"]],
            RequestUsage.from_record(record),
        )
        return str(record["key"]), int(record["occurrence"]), completion


class ReadOnlySavedReplies(SavedReplies):
    """The replies an earlier run saved, looked up without changing the file, so that a dry run leaves no trace."""

    def _open_for_saving(self) -> ContextManager[Optional[TextIO]]:
        return nullcontext()

    def _remove_file(self) -> None:
        pass


class ReplyCheck(ABC):
    @abstractmethod
    def is_usable(self, reply: Completion) -> bool: ...


class NonEmptyReplyCheck(ReplyCheck):
    def is_usable(self, reply: Completion) -> bool:
        return not reply.is_empty()


class SingleReplyCheck(ReplyCheck):
    def __init__(self, reader: SingleReplyReader) -> None:
        self._reader = reader

    def is_usable(self, reply: Completion) -> bool:
        return self._reader.read(reply.text) != ""


class ReplyReusingClient:
    """Answers a request from a reply an earlier run saved, if there is one, and saves each new reply."""

    def __init__(self, saved: SavedReplies, request_settings: str) -> None:
        self._saved = saved
        self._request_settings = request_settings

    def session(self) -> ContextManager[None]:
        return self._saved.session()

    def discard_saved_replies(self) -> None:
        self._saved.discard()

    def complete(
        self,
        client: CompletionClient,
        messages: List[Dict[str, str]],
        logprobs: bool,
        reply_check: ReplyCheck,
    ) -> Completion:
        key = self._key(messages, logprobs)
        occurrence, saved = self._saved.claim(key)

        if saved is not None and reply_check.is_usable(saved):
            return replace(saved, reused=True)
        completion = client.complete(messages, logprobs)

        if reply_check.is_usable(completion):
            self._saved.save(key, occurrence, completion)
        return completion

    def _key(self, messages: List[Dict[str, str]], logprobs: bool) -> str:
        payload = json.dumps([self._request_settings, messages, logprobs], ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class CompletionClientFactory(ABC):
    """Builds, for a configured model, the client that sends its requests and the cost estimator a dry run uses."""

    @abstractmethod
    def create(self, config: "RemoteLLMConfig") -> CompletionClient: ...

    def create_cost_estimator(self, config: "RemoteLLMConfig") -> RequestCostEstimator:
        return RequestCostEstimator.of_unknown_model()


class LiteLLMCompletionClientFactory(CompletionClientFactory):
    def __init__(
        self,
        openrouter_models: Optional[OpenRouterModelList] = None,
        litellm: Any = None,
        profile_catalog: Optional[HostedModelProfileCatalog] = None,
    ) -> None:
        """Nothing is fetched from `openrouter_models` unless a run's requests have to be estimated."""
        self._openrouter_models = openrouter_models if openrouter_models is not None else OpenRouterModelList()
        self._litellm = litellm
        self._profile_catalog = profile_catalog

    def create(self, config: "RemoteLLMConfig") -> CompletionClient:
        settings = config.create_completion_settings()
        options = config.get_litellm_options()
        litellm = self._load_litellm()
        token_counter = self._find_profile(config.model, litellm).create_token_counter()
        if LiteLLMModelName(config.model).is_on_openrouter():
            client: LiteLLMCompletionClient = OpenRouterCompletionClient(
                config.model, settings, options, litellm, token_counter
            )
        else:
            client = LiteLLMCompletionClient(config.model, settings, options, litellm, token_counter)
        return RetryingCompletionClient(client, RetryPolicy(settings.num_retries))

    def create_cost_estimator(self, config: "RemoteLLMConfig") -> RequestCostEstimator:
        name = LiteLLMModelName(config.model)
        # Checked first, since even looking the model up could sign in to an account.
        name.ensure_lookups_need_no_sign_in()
        litellm = self._load_litellm()
        max_new_tokens = config.create_completion_settings().max_new_tokens
        reasoning_estimator = LiteLLMReasoningEstimator(
            config.model, config.get_litellm_options(), max_new_tokens, litellm
        )
        caching_policy = PromptCachingPolicy.for_model(config.model)
        billing_scheme = self._find_profile(config.model, litellm).create_billing_scheme()
        if not name.is_on_openrouter():
            return RequestCostEstimator(
                LiteLLMPriceList(config.model, litellm), reasoning_estimator.estimate(), caching_policy, billing_scheme
            )
        # LiteLLM has neither OpenRouter's prices nor which of its models reason, but OpenRouter's own listing does.
        listing = name.find_in(OpenRouterListings(self._openrouter_models))
        if listing is None:
            return RequestCostEstimator(UnknownPrices(), reasoning_estimator.estimate(), caching_policy, billing_scheme)
        return RequestCostEstimator(
            listing.prices(),
            reasoning_estimator.estimate(listed_as_reasoning=listing.can_reason()),
            caching_policy,
            billing_scheme,
        )

    def _load_litellm(self) -> Any:
        return self._litellm if self._litellm is not None else LiteLLMLoader().load()

    def _find_profile(self, model: str, litellm: Any) -> HostedModelProfile:
        # Kept, so that every client this factory creates shares the tokenizers it loads.
        if self._profile_catalog is None:
            self._profile_catalog = HostedModelProfileCatalog.create_standard(litellm)
        return self._profile_catalog.find(model)


class SharedCompletionClient:
    """Creates the client on first use only, since that can load LiteLLM, which a run that sends nothing never needs."""

    def __init__(self, factory: CompletionClientFactory, config: "RemoteLLMConfig") -> None:
        self._factory = factory
        self._config = config
        self._client: Optional[CompletionClient] = None
        # Requests run on a thread pool.
        self._lock = threading.Lock()

    def create(self) -> CompletionClient:
        """The same client on every call."""
        with self._lock:
            if self._client is None:
                self._client = self._factory.create(self._config)
            return self._client


class CorpusSizeCheck:
    def __init__(self, max_context_tokens: int) -> None:
        self._max_context_tokens = max_context_tokens

    def check(self, corpus_tokens: Optional[int]) -> None:
        if corpus_tokens is None:
            LOGGER.warning(
                "The training corpus's tokens could not be counted, so it is not checked against "
                "infer.max_context_tokens (%d).",
                self._max_context_tokens,
            )
        elif corpus_tokens > self._max_context_tokens:
            LOGGER.warning(
                "The training corpus is %d tokens, which exceeds infer.max_context_tokens (%d). "
                "Requests may be rejected for exceeding the model's context window. Lower "
                "infer.prompt.num_examples so that only the most relevant examples are sent.",
                corpus_tokens,
                self._max_context_tokens,
            )


class BatchPromptBuilder(PromptBuilder[PromptMessages]):
    """Builds one request carrying several segments, numbered so the reply can be split apart."""

    def build_batch(
        self,
        sources: Sequence[str],
        src_lang: Language,
        trg_lang: Language,
        examples: Optional[Sequence[Example]] = None,
    ) -> PromptMessages:
        numbered = "\n".join(f"{i}. {text}" for i, text in enumerate(sources, 1))
        return self._build(numbered, src_lang, trg_lang, len(sources), examples=examples)


@dataclass(frozen=True)
class RemotePromptDefaults(PromptDefaults):
    batch_system_message: str
    batch_instruction_template: str
    few_shot_batch_instruction_template: str
    back_translation_guidance: str


class RemotePromptConfig(PromptConfig):
    """The infer.prompt section of a hosted-model experiment, which also has a batch system message and template."""

    def __init__(self, settings: dict, defaults: RemotePromptDefaults) -> None:
        self._remote_defaults = defaults
        # Captured before the defaults land, since a whole-corpus prompt needs the plain default, not few-shot.
        self._corpus_instruction_template = settings["instruction_template"] or defaults.instruction_template
        self._corpus_batch_instruction_template = (
            settings["batch_instruction_template"] or defaults.batch_instruction_template
        )
        super().__init__(settings, "infer.prompt", defaults)

    def _apply_defaults(self, defaults: PromptDefaults) -> None:
        if self._is_unset("batch_system_message"):
            # Decided before the base class fills in system_message, so that a custom one governs batches too.
            self._settings["batch_system_message"] = (
                self._remote_defaults.batch_system_message
                if self._is_unset("system_message")
                else self._settings["system_message"]
            )
        super()._apply_defaults(defaults)
        if self._is_unset("batch_instruction_template"):
            self._settings["batch_instruction_template"] = (
                self._remote_defaults.few_shot_batch_instruction_template
                if self.get_num_examples() > 0
                else self._remote_defaults.batch_instruction_template
            )
        if self._settings["back_translation"]:
            for key in ("system_message", "batch_system_message"):
                self._settings[key] = self._with_back_translation_guidance(self._settings[key])

    def _with_back_translation_guidance(self, system_message: str) -> str:
        guidance = self._remote_defaults.back_translation_guidance
        # An effective config run again as a config already has it.
        if guidance in system_message:
            return system_message
        return f"{system_message}\n{guidance}" if system_message else guidance

    def create_batch_template(self, instruction_template: str) -> PromptTemplate:
        return self.create_template(instruction_template, self._settings["batch_system_message"])

    def get_batch_instruction_template(self) -> str:
        return self._settings["batch_instruction_template"]

    def get_corpus_instruction_template(self) -> str:
        return self._corpus_instruction_template

    def get_corpus_batch_instruction_template(self) -> str:
        return self._corpus_batch_instruction_template


class RemoteLLMConfig(LLMConfig[PromptMessages]):
    _GUIDANCE = (
        "Use the examples as evidence for {trg_lang} vocabulary, grammar, inflection, names, spelling and "
        "punctuation. Retain shared words and established borrowings when the examples support them; use "
        "natural target constructions instead of mechanically copying source wording.\n"
        "Preserve the full meaning of the source: participants, actions, negation, relationships and "
        "emphasis. Adapt an example's wording to the current sentence; similar examples may describe "
        "different people or events."
    )

    # Word for word the benchmarked prompt, including its sentence about nearby verses, which are never sent.
    _SYSTEM_MESSAGE = (
        "Translate the final {src_lang} Bible verse into {trg_lang}, following the translation conventions "
        "demonstrated by this project's parallel examples.\n"
        + _GUIDANCE
        + " Nearby translations provide context, not additional content to translate.\n"
        "Return only the {trg_lang} translation of the final source verse on one line, without a label, "
        "verse number, explanation or alternative translations."
    )

    _BATCH_SYSTEM_MESSAGE = (
        "Translate the numbered {src_lang} Bible passages at the end into {trg_lang}, following the "
        "translation conventions demonstrated by this project's parallel examples.\n"
        + _GUIDANCE
        + "\nReturn only the {trg_lang} translations, one numbered line per source passage, without labels, "
        "explanations or alternative translations."
    )

    _BACK_TRANSLATION_GUIDANCE = (
        "A back-translation shows what the {src_lang} text ACTUALLY says, so a reviewer who does not read "
        "{src_lang} can check it. Render the {src_lang} wording faithfully, including anything unexpected, "
        "unusual, added, missing or apparently mistaken — do NOT smooth it toward a familiar or expected wording, "
        "and do not supply content that is not in the {src_lang}."
    )

    _SINGLE_TASK = (
        "only this {src_lang} verse into {trg_lang}.\n<source_to_translate>\n{source}\n</source_to_translate>\n"
        "{trg_lang}:"
    )

    _BATCH_TASK = (
        "each of these {num_segments} consecutive {src_lang} passages into {trg_lang}. Some may be section "
        "headings rather than verses. Read them together, so that participants, pronouns, and the flow of the "
        "passage stay consistent across them, but translate each one on its own.\n"
        "Reply with exactly {num_segments} lines, one per passage, in the same order, each formatted as "
        "`<number>. <translation>`. Do not merge, split, reorder, or omit passages, and do not add any other "
        "text.\n<source_to_translate>\n{source}\n</source_to_translate>"
    )

    _EXAMPLES_BLOCK = "<translation_examples>\n{examples}\n</translation_examples>"

    _FOLLOWING_THE_EXAMPLES = _EXAMPLES_BLOCK + "\n\nFollowing the project's examples above, translate "

    _SINGLE_INSTRUCTION = "Translate " + _SINGLE_TASK

    _BATCH_INSTRUCTION = "Translate " + _BATCH_TASK

    _FEW_SHOT_BATCH_INSTRUCTION = _FOLLOWING_THE_EXAMPLES + _BATCH_TASK

    DEFAULT_SYSTEM_MESSAGE = _SYSTEM_MESSAGE
    DEFAULT_INSTRUCTION_TEMPLATE = _SINGLE_INSTRUCTION
    DEFAULT_FEW_SHOT_INSTRUCTION_TEMPLATE = _FOLLOWING_THE_EXAMPLES + _SINGLE_TASK
    DEFAULT_EXAMPLE_FORMAT = {
        "type": "text",
        "template": "{src_lang}: {source}\n{trg_lang}: {target}",
        "separator": "\n\n",
        "escape": True,
    }

    def __init__(self, exp_dir: Path, config: dict, environment: SilNlpEnv) -> None:
        super().__init__(exp_dir, config, environment)
        self._validate()
        prompt = self._infer_prompt_config()
        self._batch_prompt_builder = self._create_batch_prompt_builder(
            prompt.get_batch_instruction_template(), "infer.prompt.batch_instruction_template"
        )
        self._corpus_prompt_builder = self._create_single_prompt_builder(prompt.get_corpus_instruction_template())
        self._corpus_batch_prompt_builder = self._create_batch_prompt_builder(
            prompt.get_corpus_batch_instruction_template()
        )
        self._disable_eval_if_no_val_split()

    def _default_config(self, exp_dir: Path) -> dict:
        return merge_dict(
            super()._default_config(exp_dir),
            {
                "train": {
                    "output_dir": str(exp_dir / "run"),
                },
                # No training loop, so these exist only because the shared config plumbing reads them.
                "eval": {
                    "eval_strategy": "no",
                    "early_stopping": None,
                    "load_best_model_at_end": False,
                    "metric_for_best_model": None,
                    "greater_is_better": False,
                    "multi_ref_eval": False,
                },
                "infer": {
                    "prompt": {
                        "num_examples": 300,
                        "example_selection": {"method": CoverageExampleRetriever.method, "model": None},
                        "batch_system_message": None,
                        "batch_instruction_template": None,
                        "back_translation": False,
                    },
                    "infer_batch_size": 25,
                    "num_drafts": 1,
                    "temperature": 0.2,
                    "max_new_tokens": 4096,
                    "concurrency": 4,
                    "num_retries": 8,
                    "request_timeout": 120,
                    "max_context_tokens": 180000,
                    "reuse_saved_replies": True,
                    "copy_exact_matches": True,
                },
                "params": {
                    # Passed straight through to litellm.completion (api_base, extra_headers, ...).
                    "litellm": {},
                },
                "model": "openrouter/openai/gpt-6.1-sol",
            },
        )

    def _create_corpus_pair_provider(self) -> CorpusPairProvider:
        """An experiment preprocessed for a tokenized model has readable text only in the detok files."""
        detokenized = CorpusPair(
            self.exp_dir / self.train_src_detok_filename(),
            self.exp_dir / self.train_trg_detok_filename(),
        )
        return PreferredCorpusPairProvider(detokenized, self._train_corpus_pair())

    def build_corpus_block(self, rendered_examples: str) -> str:
        return self._EXAMPLES_BLOCK.format(examples=rendered_examples) if rendered_examples else ""

    def prompt_defaults(self) -> RemotePromptDefaults:
        return RemotePromptDefaults(
            system_message=self.DEFAULT_SYSTEM_MESSAGE,
            instruction_template=self.DEFAULT_INSTRUCTION_TEMPLATE,
            few_shot_instruction_template=self.DEFAULT_FEW_SHOT_INSTRUCTION_TEMPLATE,
            example_format=self.DEFAULT_EXAMPLE_FORMAT,
            batch_system_message=self._BATCH_SYSTEM_MESSAGE,
            batch_instruction_template=self._BATCH_INSTRUCTION,
            few_shot_batch_instruction_template=self._FEW_SHOT_BATCH_INSTRUCTION,
            back_translation_guidance=self._BACK_TRANSLATION_GUIDANCE,
        )

    def _create_infer_prompt_config(self, settings: dict) -> RemotePromptConfig:
        self._infer_prompt = RemotePromptConfig(settings, self.prompt_defaults())
        return self._infer_prompt

    def create_messages_factory(self) -> PromptMessagesFactory[PromptMessages]:
        return PlainPromptMessagesFactory()

    def _create_single_prompt_builder(self, instruction_template: str) -> PromptBuilder[PromptMessages]:
        prompt = self._infer_prompt_config()
        return PromptBuilder(
            self._variant_templates(prompt.create_template(instruction_template)),
            prompt.get_num_examples(),
            self._infer_example_pool,
            self.create_messages_factory(),
        )

    def _create_batch_prompt_builder(
        self, instruction_template: str, validate_as: Optional[str] = None
    ) -> BatchPromptBuilder:
        prompt = self._infer_prompt_config()
        templates = self._variant_templates(prompt.create_batch_template(instruction_template))
        if validate_as is not None:
            templates.validate_for_icl(prompt.get_num_examples(), validate_as)
        return BatchPromptBuilder(
            templates, prompt.get_num_examples(), self._infer_example_pool, self.create_messages_factory()
        )

    def _infer_prompt_config(self) -> RemotePromptConfig:
        return self._infer_prompt

    def _variant_templates(self, template: PromptTemplate) -> PromptTemplateCollection:
        """Every variant draws on the single-segment builder's examples, so the corpus is indexed once."""
        return PromptTemplateCollection.from_fixed_prompt_template(template)

    def _validate(self) -> None:
        if not str(self.model).strip():
            raise ValueError(
                "An in-context learning experiment needs a 'model' in LiteLLM format, "
                "e.g. 'anthropic/claude-sonnet-4-5', 'gpt-4o', or 'gemini/gemini-2.5-pro'."
            )
        for name, value in (
            ("infer.get_infer_batch_size()", self.get_infer_batch_size()),
            ("infer.num_drafts", self.infer["num_drafts"]),
            ("infer.concurrency", self.infer["concurrency"]),
        ):
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer of at least 1, but it is {value!r}.")

    def create_completion_settings(self) -> CompletionSettings:
        return CompletionSettings(
            self.infer["temperature"],
            self.infer["max_new_tokens"],
            self.infer["num_retries"],
            self.infer["request_timeout"],
        )

    def get_litellm_options(self) -> dict:
        return self.params.get("litellm", {})

    def get_max_context_tokens(self) -> int:
        return self.infer["max_context_tokens"]

    def get_concurrency(self) -> int:
        return self.infer["concurrency"]

    def drafts_would_be_identical(self, num_drafts: int) -> bool:
        return num_drafts > 1 and not self.infer["temperature"]

    def get_infer_batch_size(self) -> int:
        return self.infer["infer_batch_size"]

    def get_prompt(self) -> dict:
        return self.infer["prompt"]

    def _single_prompt_builder_for(self, has_corpus_block: bool) -> PromptBuilder[PromptMessages]:
        return self._corpus_prompt_builder if has_corpus_block else self.get_infer_prompt_builder()

    def _batch_prompt_builder_for(self, has_corpus_block: bool) -> BatchPromptBuilder:
        return self._corpus_batch_prompt_builder if has_corpus_block else self._batch_prompt_builder

    def build_messages(
        self,
        sources: Sequence[str],
        examples: Sequence[Example],
        src_lang: Language,
        trg_lang: Language,
        corpus_block: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        has_corpus_block = bool(corpus_block)
        selected = [] if has_corpus_block else examples
        if len(sources) == 1:
            builder = self._single_prompt_builder_for(has_corpus_block)
            messages = builder.build(sources[0], src_lang, trg_lang, examples=selected)
        else:
            messages = self._batch_prompt_builder_for(has_corpus_block).build_batch(
                sources, src_lang, trg_lang, examples=selected
            )
        if has_corpus_block:
            messages = messages.with_additional_context(corpus_block)
        return messages.to_chat_messages()

    def create_model(
        self,
        mixed_precision: bool = True,
        num_devices: int = 1,
        clearml_queue: Optional[str] = None,
        completion_client_factory: Optional[CompletionClientFactory] = None,
        *,
        request_log: Optional[LLMRequestLog] = None,
    ) -> NMTModel:
        if completion_client_factory is None:
            completion_client_factory = LiteLLMCompletionClientFactory()
        return RemoteLLMModel(self, completion_client_factory, request_log)

    def create_dry_run_model(
        self,
        completion_client_factory: Optional[CompletionClientFactory] = None,
        *,
        request_log: Optional[LLMRequestLog] = None,
    ) -> DryRunModel:
        if completion_client_factory is None:
            completion_client_factory = LiteLLMCompletionClientFactory()
        return DryRunRemoteLLMModel(self, completion_client_factory, request_log)


class CorpusBlock:
    """The whole corpus, for the system message, when num_examples covers all of it."""

    def __init__(self, config: RemoteLLMConfig, client: SharedCompletionClient) -> None:
        self._config = config
        self._client = client
        self._rendered: Optional[str] = None
        # Requests run on a thread pool.
        self._lock = threading.Lock()

    def render(self, src_lang: Language, trg_lang: Language) -> Optional[str]:
        builder = self._config.get_infer_prompt_builder()
        if not builder.covers_whole_pool():
            return None
        # Taken before the lock, which creating the client also acquires.
        client = self._client.create()
        with self._lock:
            if self._rendered is None:
                rendered = builder.render_pool(src_lang, trg_lang)
                CorpusSizeCheck(self._config.get_max_context_tokens()).check(client.count_tokens(rendered))
                self._rendered = self._config.build_corpus_block(rendered)
            return self._rendered


class RequestSender:
    def __init__(
        self,
        reply_reusing_client: Optional[ReplyReusingClient],
        request_description: LLMRequestDescription,
        run_usage: RunUsage,
    ) -> None:
        self._reply_reusing_client = reply_reusing_client
        self._request_description = request_description
        self._run_usage = run_usage

    def send(
        self,
        client: CompletionClient,
        messages: List[Dict[str, str]],
        request_group: LLMRequestGroup,
        logprobs: bool,
        reply_check: ReplyCheck,
    ) -> Completion:
        recording_client = RecordingCompletionClient(client, request_group, self._request_description)
        if self._reply_reusing_client is None:
            completion = recording_client.complete(messages, logprobs)
        else:
            completion = self._reply_reusing_client.complete(recording_client, messages, logprobs, reply_check)
        completion.count_in(self._run_usage)
        return completion


class TranslationMessageBuilder:
    def __init__(
        self, config: RemoteLLMConfig, src_lang: Language, trg_lang: Language, corpus_block: CorpusBlock
    ) -> None:
        self._config = config
        self._src_lang = src_lang
        self._trg_lang = trg_lang
        self._corpus_block = corpus_block

    def build(self, texts: Sequence[str]) -> List[Dict[str, str]]:
        corpus_block = self._corpus_block.render(self._src_lang, self._trg_lang)
        examples = [] if corpus_block else self._select_examples(texts)
        return self._config.build_messages(texts, examples, self._src_lang, self._trg_lang, corpus_block)

    def _select_examples(self, texts: Sequence[str]) -> List[Example]:
        return self._config.get_infer_prompt_builder().select_examples("\n".join(texts))


class BatchTranslator(ABC):
    def __init__(
        self,
        request_sender: RequestSender,
        message_builder: TranslationMessageBuilder,
        single_reply_reader: SingleReplyReader,
        want_logprobs: bool,
    ) -> None:
        self._request_sender = request_sender
        self._message_builder = message_builder
        self._single_reply_reader = single_reply_reader
        self._want_logprobs = want_logprobs

    @abstractmethod
    def translate(self, texts: Sequence[str], request_group: LLMRequestGroup) -> List[Completion]: ...

    def _choose_reply_check(self, texts: Sequence[str]) -> ReplyCheck:
        """Decides which saved replies a run reuses, so a dry run must ask it too, or it will count requests as free."""
        if len(texts) > 1:
            return NonEmptyReplyCheck()
        return SingleReplyCheck(self._single_reply_reader)


class LLMBatchTranslator(BatchTranslator):
    def __init__(
        self,
        client: SharedCompletionClient,
        request_sender: RequestSender,
        message_builder: TranslationMessageBuilder,
        single_reply_reader: SingleReplyReader,
        want_logprobs: bool,
    ) -> None:
        super().__init__(request_sender, message_builder, single_reply_reader, want_logprobs)
        self._client = client

    def translate(self, texts: Sequence[str], request_group: LLMRequestGroup) -> List[Completion]:
        """Recovers from a miscounted reply by correcting, then halving the batch, then falling
        back to one request per segment. Only that last case can carry log probabilities, since a
        batched reply's token stream cannot be split per segment."""
        if len(texts) == 1:
            return [self._translate_alone(texts[0], request_group)]
        translations = self._translate_together(texts, request_group)
        if translations is not None:
            return [Completion(translation) for translation in translations]

        LOGGER.warning(
            "Could not read %d translations from the model's reply; splitting the batch and retrying.", len(texts)
        )
        middle = len(texts) // 2
        return self.translate(texts[:middle], request_group) + self.translate(texts[middle:], request_group)

    def _translate_alone(self, text: str, request_group: LLMRequestGroup) -> Completion:
        completion = self._send(self._message_builder.build([text]), [text], request_group, self._want_logprobs)
        translation = self._single_reply_reader.read(completion.text)
        if translation == completion.text:
            return completion
        # The scores still cover the discarded text, so drop them rather than misalign them.
        return replace(completion, text=translation, token_logprobs=[])

    def _translate_together(self, texts: Sequence[str], request_group: LLMRequestGroup) -> Optional[List[str]]:
        reader = BatchReplyReader(len(texts))
        messages = self._message_builder.build(texts)
        response = self._send(messages, texts, request_group).text
        translations = reader.read(response)
        if translations is not None:
            return translations
        correction = self._build_correction(messages, response, len(texts))
        return reader.read(self._send(correction, texts, request_group).text)

    def _build_correction(
        self, messages: List[Dict[str, str]], malformed_response: str, num_texts: int
    ) -> List[Dict[str, str]]:
        return messages + [
            {"role": "assistant", "content": malformed_response},
            {
                "role": "user",
                "content": (
                    f"That reply did not have the required format. Reply again with exactly "
                    f"{num_texts} lines, one per segment, in the same order, each formatted as "
                    f"`<number>. <translation>`, and nothing else."
                ),
            },
        ]

    def _send(
        self,
        messages: List[Dict[str, str]],
        texts: Sequence[str],
        request_group: LLMRequestGroup,
        logprobs: bool = False,
    ) -> Completion:
        reply_check = self._choose_reply_check(texts)
        return self._request_sender.send(self._client.create(), messages, request_group, logprobs, reply_check)


class CopyingTranslator:
    """Copies the translations that the training corpus already has, so that only the other texts are sent."""

    def __init__(
        self,
        memory: TranslationMemory,
        run_usage: RunUsage,
        batch_translator: BatchTranslator,
    ) -> None:
        self._memory = memory
        self._run_usage = run_usage
        self._batch_translator = batch_translator

    def translate(self, texts: Sequence[str], request_group: LLMRequestGroup) -> List[Completion]:
        translations: List[Completion] = [Completion("")] * len(texts)
        unknown: List[Tuple[int, str]] = []
        for index, text in enumerate(texts):
            known = self._memory.translate(text)
            if known is not None:
                translations[index] = Completion(known)
                self._run_usage.add_copied_translation()
            # Blank segments are verses absent from the source; no request needed.
            elif text.strip() != "":
                unknown.append((index, text))
        if len(unknown) == 0:
            return translations
        completions = self._batch_translator.translate([text for _, text in unknown], request_group)
        for (index, _), completion in zip(unknown, completions):
            translations[index] = completion
        return translations


class DraftCompletions:
    """The completion of every sentence in every draft, gathered from batches that finish in any order."""

    def __init__(self, sentences: Sequence[str], num_drafts: int) -> None:
        self._sentences = sentences
        # Batches write to disjoint slots, so no lock is needed.
        self._drafts: List[List[Optional[Completion]]] = [[None] * len(sentences) for _ in range(num_drafts)]

    def add(self, draft_index: int, first_sentence_index: int, completions: Sequence[Completion]) -> None:
        for sentence_index, completion in enumerate(completions, first_sentence_index):
            self._drafts[draft_index][sentence_index] = completion

    def count_sentences(self) -> int:
        return len(self._sentences)

    def count_blank_translations(self) -> int:
        return sum(
            1
            for draft in self._drafts
            for sentence, completion in zip(self._sentences, draft)
            if sentence.strip() != "" and (completion is None or completion.is_empty())
        )

    def to_translation_groups(self) -> Iterator[SentenceTranslationGroup]:
        for sentence_index in range(len(self._sentences)):
            yield SentenceTranslationGroup(
                [(draft[sentence_index] or Completion("")).to_sentence_translation() for draft in self._drafts]
            )


class DraftBatch:
    """A batch of consecutive sentences to translate for one of the drafts."""

    def __init__(
        self, draft_index: int, first_sentence_index: int, sentences: Sequence[str], request_group: LLMRequestGroup
    ) -> None:
        self._draft_index = draft_index
        self._first_sentence_index = first_sentence_index
        self._sentences = sentences
        self._request_group = request_group

    def translate(
        self,
        translator: CopyingTranslator,
        completions: DraftCompletions,
    ) -> None:
        completions.add(
            self._draft_index, self._first_sentence_index, translator.translate(self._sentences, self._request_group)
        )

    def save_prompts(self) -> None:
        self._request_group.save()


class DraftBatchRunner:
    """Translates batches several at a time, while saving their prompts in the order of the text."""

    def __init__(self, concurrency: int) -> None:
        self._concurrency = concurrency

    def run(
        self,
        draft_batches: Sequence[DraftBatch],
        translator: CopyingTranslator,
        completions: DraftCompletions,
    ) -> None:
        def translate(draft_batch: DraftBatch) -> DraftBatch:
            draft_batch.translate(translator, completions)
            return draft_batch

        try:
            if self._concurrency == 1 or len(draft_batches) <= 1:
                for draft_batch in draft_batches:
                    translate(draft_batch).save_prompts()
            else:
                with ThreadPoolExecutor(max_workers=self._concurrency) as executor:
                    # map() returns the batches in the order of the text, and raises here what a worker raised.
                    for draft_batch in executor.map(translate, draft_batches):
                        draft_batch.save_prompts()
        finally:
            # A failure stops the loops above before they reach every batch that has sent prompts.
            for draft_batch in draft_batches:
                draft_batch.save_prompts()


class RemoteLLMModel(NMTModel):
    _LLM_REQUEST_TYPE = "translation"
    # The train step writes this checkpoint so that CheckpointType.LAST resolves to step 1.
    _CHECKPOINT_STEP = 1
    _MODEL_INFO_FILENAME = "remote_llm_model.json"
    _SAVED_REPLIES_FILENAME = "remote_llm_replies.jsonl"

    def __init__(
        self,
        config: RemoteLLMConfig,
        completion_client_factory: Optional[CompletionClientFactory] = None,
        request_log: Optional[LLMRequestLog] = None,
    ) -> None:
        super().__init__(config)
        self._config: RemoteLLMConfig = config
        self._request_log = request_log if request_log is not None else NullLLMRequestLog()
        self._client_factory = completion_client_factory or LiteLLMCompletionClientFactory()
        self._client = SharedCompletionClient(self._client_factory, config)
        self._corpus_block = CorpusBlock(config, self._client)
        self._target_profile: Optional[TargetLanguageProfile] = None
        self._translation_memory: Optional[TranslationMemory] = None
        # Kept in the experiment folder because experiment.py deletes the run folder after every run.
        self._reply_reusing_client: Optional[ReplyReusingClient] = (
            ReplyReusingClient(
                self._create_saved_replies(config.exp_dir / self._SAVED_REPLIES_FILENAME), self._request_settings()
            )
            if config.infer["reuse_saved_replies"]
            else None
        )

    def train(self) -> None:
        """Build the retrieval index; there is no fine-tuning. The index is only a cache, since
        experiment.py deletes the run directory unless --save-checkpoints is passed."""
        self._config.check_example_corpora()
        checkpoint_dir = self._checkpoint_dir()
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        builder = self._config.get_infer_prompt_builder()
        info: Dict[str, Any] = {"model": self._config.model, "num_examples": builder.get_num_examples()}
        summary = self._config.summarize_example_pool()
        if summary is None:
            LOGGER.info("No in-context examples are configured, so there is no retrieval index to build.")
        elif builder.covers_whole_pool():
            rendered = builder.render_pool(
                self._config.language(self._config.get_train_src_iso()),
                self._config.language(self._config.get_train_trg_iso()),
            )
            corpus_tokens = self._client.create().count_tokens(rendered)
            info["num_training_pairs"] = summary.corpus_size
            info["corpus_tokens"] = corpus_tokens
            LOGGER.info(
                "num_examples covers the whole corpus: %d training examples (%s tokens) go in every request.",
                summary.corpus_size,
                corpus_tokens if corpus_tokens is not None else "an unknown number of",
            )
            CorpusSizeCheck(self._config.get_max_context_tokens()).check(corpus_tokens)
        else:
            self._config.save_example_index(checkpoint_dir)
            info["num_training_pairs"] = summary.corpus_size
            info["retrieval_method"] = summary.selection_method
            LOGGER.info(
                "Built a %s retrieval index over %d training examples.",
                summary.selection_method,
                summary.corpus_size,
            )

        with (checkpoint_dir / self._MODEL_INFO_FILENAME).open("w", encoding="utf-8") as file:
            json.dump(info, file, indent=2)

    def save_effective_config(self, path: Path) -> None:
        # There are no training arguments to overlay, so the merged config is the effective one.
        with path.open("w") as file:
            yaml.dump(deepcopy(self._config.root), file)

    def _checkpoint_dir(self) -> Path:
        return self._config.model_dir / f"checkpoint-{self._CHECKPOINT_STEP}"

    def _request_settings(self) -> str:
        """What besides the messages shapes a reply, so that a saved reply is only reused under the same settings."""
        settings = self._config.create_completion_settings()
        return json.dumps(
            {
                "model": self._config.model,
                "temperature": settings.temperature,
                "max_new_tokens": settings.max_new_tokens,
                "litellm": self._config.get_litellm_options(),
            },
            sort_keys=True,
            default=str,
        )

    def _create_saved_replies(self, path: Path) -> SavedReplies:
        return SavedReplies(path)

    def _saved_replies_session(self) -> ContextManager[None]:
        return self._reply_reusing_client.session() if self._reply_reusing_client is not None else nullcontext()

    def _load_saved_index(self) -> None:
        self._config.check_example_corpora()
        self._config.load_example_index(self._checkpoint_dir())

    def translate(
        self,
        sentences: Iterable[str],
        src_iso: str,
        trg_iso: str,
        produce_multiple_translations: bool = False,
        ckpt: Union[CheckpointType, str, int] = CheckpointType.LAST,
    ) -> Generator[SentenceTranslationGroup, None, None]:
        self._load_saved_index()
        yield from self._translate_batches(
            list(sentences),
            self._config.language(src_iso),
            self._config.language(trg_iso),
            produce_multiple_translations,
        )

    def translate_test_files(
        self,
        input_paths: List[Path],
        translation_paths: List[Path],
        produce_multiple_translations: bool = False,
        save_confidences: bool = False,
        ckpt: Union[CheckpointType, str, int] = CheckpointType.LAST,
    ) -> None:
        if save_confidences:
            # Fail before paying for inference, rather than on test.py's missing confidences file.
            self._check_confidences_supported()
        self._load_saved_index()

        default_src_iso = self._config.get_train_src_iso()
        default_trg_iso = self._config.get_train_trg_iso()
        for input_path, translation_path in zip(input_paths, translation_paths):
            src_iso, trg_iso = self._isos_for_test_file(input_path, default_src_iso, default_trg_iso)
            sentences = self._read_lines(input_path)
            groups = list(
                self._translate_batches(
                    sentences,
                    self._config.language(src_iso),
                    self._config.language(trg_iso),
                    produce_multiple_translations,
                    save_confidences,
                    input_path,
                )
            )
            self._save_test_translations(groups, translation_path, produce_multiple_translations, save_confidences)

    def _save_test_translations(
        self,
        groups: List[SentenceTranslationGroup],
        translation_path: Path,
        produce_multiple_translations: bool,
        save_confidences: bool,
    ) -> None:
        draft_group = DraftGroup(groups)
        for draft_index, translated_draft in enumerate(draft_group.get_drafts(), 1):
            if produce_multiple_translations:
                draft_path = translation_path.with_suffix(f".{draft_index}{translation_path.suffix}")
            else:
                draft_path = translation_path
            with draft_path.open("w", encoding="utf-8", newline="\n") as out_file:
                out_file.write("\n".join(translated_draft.get_all_tokenized_translations()) + "\n")
            if save_confidences:
                generate_confidence_files(translated_draft, draft_path)

    def has_completed_translation(self, input_path: Path, translation_path: Path) -> bool:
        if not super().has_completed_translation(input_path, translation_path):
            return False
        # Blank lines indicate failed LLM translations -- only re-translate those
        lines = zip_longest(self._read_lines(input_path), self._read_lines(translation_path), fillvalue="")
        num_blank = sum(1 for source, translation in lines if source != "" and translation == "")
        if num_blank > 0:
            LOGGER.info("%s has %s blank translations, which are asked for again.", translation_path, f"{num_blank:,}")
        return num_blank == 0

    def discard_saved_inference(self) -> None:
        if self._reply_reusing_client is not None:
            self._reply_reusing_client.discard_saved_replies()

    def _check_confidences_supported(self) -> None:
        if self._config.get_infer_batch_size() != 1:
            raise RuntimeError(
                "Confidence scores are only available when each request translates a single "
                "segment, because a batched reply's token log probabilities cannot be attributed "
                "to individual segments. Set infer.get_infer_batch_size() to 1, or run without "
                "--save-confidences."
            )
        if not self._client.create().supports_logprobs():
            raise RuntimeError(
                f"Confidence scores are not available for '{self._config.model}', because the "
                "provider does not return token log probabilities (Anthropic models never do). "
                "Use a model that supports logprobs, such as an OpenAI, Azure, or Gemini "
                "model, or run without --save-confidences."
            )

    def _isos_for_test_file(self, input_path: Path, default_src_iso: str, default_trg_iso: str) -> Tuple[str, str]:
        match = re.match(r"^test\.([a-z]{2,3})\.([a-z]{2,3})\..*", input_path.name)
        if match:
            return match.group(1), match.group(2)
        return default_src_iso, default_trg_iso

    def _read_lines(self, path: Path) -> List[str]:
        with path.open("r", encoding="utf-8-sig") as file:
            return [line.strip() for line in file]

    def _translate_batches(
        self,
        sentences: Sequence[str],
        src_lang: Language,
        trg_lang: Language,
        produce_multiple_translations: bool,
        want_logprobs: bool = False,
        source: Optional[Path] = None,
    ) -> Generator[SentenceTranslationGroup, None, None]:
        num_drafts = self.get_num_drafts() if produce_multiple_translations else 1
        self._warn_if_drafts_would_be_identical(num_drafts)
        run_usage = RunUsage()
        completions = DraftCompletions(sentences, num_drafts)
        draft_batches = self._create_draft_batches(sentences, num_drafts)

        request_sender = RequestSender(self._reply_reusing_client, self._describe_request(), run_usage)
        batch_translator = self._create_batch_translator(src_lang, trg_lang, request_sender, want_logprobs)
        translator = CopyingTranslator(self._get_translation_memory(), run_usage, batch_translator)
        with self._saved_replies_session():
            try:
                DraftBatchRunner(self._config.get_concurrency()).run(draft_batches, translator, completions)
            except Exception:
                self._log_failure(run_usage)
                raise

        self._report_translation(source, completions, run_usage)
        yield from completions.to_translation_groups()

    def _warn_if_drafts_would_be_identical(self, num_drafts: int) -> None:
        if self._config.drafts_would_be_identical(num_drafts):
            LOGGER.warning(
                "infer.num_drafts is %d but infer.temperature is 0, so the drafts are likely to be "
                "identical. Raise the temperature to get varied drafts.",
                num_drafts,
            )

    def _create_draft_batches(self, sentences: Sequence[str], num_drafts: int) -> List[DraftBatch]:
        size = max(1, self._config.get_infer_batch_size())
        return [
            DraftBatch(draft_index, start, sentences[start : start + size], self._request_log.create_group())
            for draft_index in range(num_drafts)
            for start in range(0, len(sentences), size)
        ]

    def _log_failure(self, run_usage: RunUsage) -> None:
        resume_hint = (
            " The replies received are saved, so rerunning resumes." if self._reply_reusing_client is not None else ""
        )
        LOGGER.error("Translation failed after %s.%s", run_usage.describe(), resume_hint)

    def _report_translation(self, source: Optional[Path], completions: DraftCompletions, run_usage: RunUsage) -> None:
        LOGGER.info("Translated %s using %s.", self._describe_translated(source, completions), run_usage.describe())
        num_blank = completions.count_blank_translations()
        if num_blank > 0:
            LOGGER.warning(
                "%s translations were left blank although their source segment was not.%s",
                f"{num_blank:,}",
                " Rerunning sends only those again." if self._reply_reusing_client is not None else "",
            )

    def _describe_translated(self, source: Optional[Path], completions: DraftCompletions) -> str:
        segments = f"{completions.count_sentences():,} segments"
        return segments if source is None else f"{source.name} ({segments})"

    def _create_batch_translator(
        self, src_lang: Language, trg_lang: Language, request_sender: RequestSender, want_logprobs: bool
    ) -> BatchTranslator:
        return LLMBatchTranslator(
            self._client,
            request_sender,
            self._create_message_builder(src_lang, trg_lang),
            self._create_single_reply_reader(trg_lang),
            want_logprobs,
        )

    def _create_message_builder(self, src_lang: Language, trg_lang: Language) -> TranslationMessageBuilder:
        return TranslationMessageBuilder(self._config, src_lang, trg_lang, self._corpus_block)

    def _create_single_reply_reader(self, trg_lang: Language) -> SingleReplyReader:
        return SingleReplyReader(TranslationLabelRemover(trg_lang.name), self._get_target_profile())

    def _get_target_profile(self) -> TargetLanguageProfile:
        if self._target_profile is None:
            self._target_profile = self._config.get_infer_prompt_builder().create_target_language_profile()
        return self._target_profile

    def _get_translation_memory(self) -> TranslationMemory:
        if self._translation_memory is None:
            # Seeded, so that a rerun or a resumed run picks the same translation.
            rng = random.Random(self._config.data["seed"])
            self._translation_memory = (
                self._config.get_infer_prompt_builder().create_translation_memory(rng)
                if self._config.infer["copy_exact_matches"]
                else TranslationMemory([], rng)
            )
        return self._translation_memory

    def _describe_request(self) -> LLMRequestDescription:
        settings = self._config.create_completion_settings()
        # The LiteLLM options are left out, because they can hold an API key.
        return LLMRequestDescription(
            self._LLM_REQUEST_TYPE,
            self._config.model,
            {"temperature": settings.temperature, "max_new_tokens": settings.max_new_tokens},
        )


class EstimatingCompletionClient(CompletionClient):
    """Stands in for the provider in a dry run, answering a request with what it would use instead of a reply."""

    def __init__(self, estimator: UsageEstimator, texts: Sequence[str]) -> None:
        self._estimator = estimator
        self._texts = texts

    def complete(self, messages: List[Dict[str, str]], logprobs: bool = False) -> Completion:
        return Completion("", usage=self._estimator.estimate(messages, self._texts))


class SharedUsageEstimator:
    """Builds the dry run's estimator on first use only, since measuring the corpus's length ratio counts its tokens."""

    def __init__(
        self, config: RemoteLLMConfig, client: SharedCompletionClient, cost_estimator: RequestCostEstimator
    ) -> None:
        self._config = config
        self._client = client
        self._cost_estimator = cost_estimator
        self._estimator: Optional[UsageEstimator] = None
        # Requests run on a thread pool.
        self._lock = threading.Lock()

    def create(self) -> UsageEstimator:
        """The same estimator on every call."""
        # Taken before the lock, which creating the client also acquires.
        client = self._client.create()
        with self._lock:
            if self._estimator is None:
                length_ratio = self._config.get_infer_prompt_builder().create_length_ratio(client)
                LOGGER.info(
                    "Dry run: nothing is sent to %s. Each reply is estimated at %s.",
                    self._config.model,
                    length_ratio.describe(),
                )
                self._estimator = UsageEstimator(
                    client, length_ratio, self._cost_estimator, self._config.get_concurrency()
                )
            return self._estimator

    def add_notes_to(self, table: UsageSummaryTable) -> None:
        with self._lock:
            if self._estimator is not None:
                self._estimator.add_notes_to(table)


class EstimatingBatchTranslator(BatchTranslator):
    def __init__(
        self,
        estimator: SharedUsageEstimator,
        request_sender: RequestSender,
        message_builder: TranslationMessageBuilder,
        single_reply_reader: SingleReplyReader,
        want_logprobs: bool,
    ) -> None:
        super().__init__(request_sender, message_builder, single_reply_reader, want_logprobs)
        self._estimator = estimator

    def translate(self, texts: Sequence[str], request_group: LLMRequestGroup) -> List[Completion]:
        messages = self._message_builder.build(texts)
        estimating_client = EstimatingCompletionClient(self._estimator.create(), texts)
        reply_check = self._choose_reply_check(texts)
        self._request_sender.send(estimating_client, messages, request_group, self._want_logprobs, reply_check)
        return [Completion("") for _ in texts]


class DryRunRemoteLLMModel(RemoteLLMModel, DryRunModel):
    """Builds every request a run would send and estimates its cost, but sends nothing and writes no translations."""

    def __init__(
        self,
        config: RemoteLLMConfig,
        completion_client_factory: Optional[CompletionClientFactory] = None,
        request_log: Optional[LLMRequestLog] = None,
    ) -> None:
        super().__init__(config, completion_client_factory, request_log)
        # Built before any step runs, since even looking the model up could sign in to an account.
        self._estimator = SharedUsageEstimator(config, self._client, self._client_factory.create_cost_estimator(config))
        self._run_usage = RunUsage()
        self._sources_with_finished_predictions: Set[Path] = set()

    def has_completed_translation(self, input_path: Path, translation_path: Path) -> bool:
        if super().has_completed_translation(input_path, translation_path):
            self._sources_with_finished_predictions.add(input_path)
        # Even a finished file is estimated, so that the dry run can say what translating it again would take.
        return False

    def _create_saved_replies(self, path: Path) -> SavedReplies:
        return ReadOnlySavedReplies(path)

    def _save_test_translations(
        self,
        groups: List[SentenceTranslationGroup],
        translation_path: Path,
        produce_multiple_translations: bool,
        save_confidences: bool,
    ) -> None:
        pass

    def _report_translation(self, source: Optional[Path], completions: DraftCompletions, run_usage: RunUsage) -> None:
        self._run_usage.include(run_usage)

    def report_estimate(self) -> None:
        table = UsageSummaryTable(f"Dry run: a real run with {self._config.model} would take")
        self._run_usage.add_rows_to(table)
        self._estimator.add_notes_to(table)
        finished_sources = len(self._sources_with_finished_predictions)
        if finished_sources > 0:
            table.add_row(
                "Test files already done",
                f"{finished_sources:,}",
                "included above, but skipped by a real run without --force-infer",
            )
        # One record, so that nothing logged alongside can come between the table's rows.
        LOGGER.info(table.render())

    def _create_batch_translator(
        self, src_lang: Language, trg_lang: Language, request_sender: RequestSender, want_logprobs: bool
    ) -> BatchTranslator:
        return EstimatingBatchTranslator(
            self._estimator,
            request_sender,
            self._create_message_builder(src_lang, trg_lang),
            self._create_single_reply_reader(trg_lang),
            want_logprobs,
        )
