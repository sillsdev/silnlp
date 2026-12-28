import logging
import threading
import time
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Dict, List, Mapping, Optional, Sequence, TextIO, Tuple, Type

LOGGER = logging.getLogger(__name__)


class SystemMessageReferences:
    """Shows each system message once, since many prompts can share one that holds a whole training corpus."""

    def __init__(self) -> None:
        self._first_prompt_numbers: Dict[str, int] = {}

    def shorten_if_repeated(self, system_message: str, prompt_number: int) -> str:
        first_prompt_number = self._first_prompt_numbers.setdefault(system_message, prompt_number)
        if first_prompt_number == prompt_number:
            return system_message
        return f"(the same as in prompt {first_prompt_number})"


class LLMRequestEntry:
    """The description of one request, laid out for a person to read."""

    _WIDTH = 100
    _SYSTEM_MESSAGE_LABEL = "system message"

    def __init__(self) -> None:
        self._fields: List[Tuple[str, str]] = []
        self._sections: List[Tuple[str, str]] = []

    def add_field(self, label: str, value: str) -> None:
        self._fields.append((f"{label}:", value))

    def add_section(self, label: str, text: str) -> None:
        self._sections.append((label, text))

    def add_system_message(self, text: str) -> None:
        self.add_section(self._SYSTEM_MESSAGE_LABEL, text)

    def render(self, prompt_number: int, references: SystemMessageReferences) -> str:
        label_width = max((len(label) for label, _ in self._fields), default=0)
        lines = [f"===== Prompt {prompt_number} ".ljust(self._WIDTH, "=")]
        lines.extend(f"{label:<{label_width}} {value}" for label, value in self._fields)
        for label, text in self._sections:
            if label == self._SYSTEM_MESSAGE_LABEL:
                text = references.shorten_if_repeated(text, prompt_number)
            lines.extend(["", f"----- {label} ".ljust(self._WIDTH, "-"), text])
        return "\n".join(lines) + "\n\n\n"


class LLMRequestDescription:
    def __init__(self, request_type: str, model: str, settings: Mapping[str, Any]) -> None:
        """`request_type` says what the request is for, in a name owned by whatever sends it, such as "translation"."""
        self._request_type = request_type
        self._model = model
        self._settings = settings

    def add_to(self, entry: LLMRequestEntry) -> None:
        entry.add_field("Request type", self._request_type)
        entry.add_field("Model", self._model)
        entry.add_field("Settings", ", ".join(f"{name}={value}" for name, value in self._settings.items()) or "(none)")


class LLMPrompt(ABC):
    @abstractmethod
    def add_to(self, entry: LLMRequestEntry) -> None: ...


class ChatPrompt(LLMPrompt):
    def __init__(self, messages: Sequence[Mapping[str, str]]) -> None:
        self._messages = messages

    def add_to(self, entry: LLMRequestEntry) -> None:
        for message in self._messages:
            if message["role"] == "system":
                entry.add_system_message(message["content"])
            else:
                entry.add_section(f"{message['role']} message", message["content"])


class RenderedPrompt(LLMPrompt):
    """The single text that a local model's chat template makes of a prompt's messages."""

    def __init__(self, text: str) -> None:
        self._text = text

    def add_to(self, entry: LLMRequestEntry) -> None:
        entry.add_section("prompt", self._text)


class LLMRequestRecord(ABC):
    """A request that has started, to be saved once its outcome is known."""

    @abstractmethod
    def save_with_responses(self, responses: Sequence[str]) -> None:
        """One prompt gets several responses when a model generates all of its drafts together."""

    @abstractmethod
    def save_with_error(self, error: Exception) -> None: ...


class NullLLMRequestRecord(LLMRequestRecord):
    def save_with_responses(self, responses: Sequence[str]) -> None:
        pass

    def save_with_error(self, error: Exception) -> None:
        pass


class LLMRequestEntries(ABC):
    @abstractmethod
    def add(self, entry: LLMRequestEntry) -> None: ...


class LLMRequestPlace(LLMRequestEntries):
    """Keeps a request's position in its group from when it is sent until its outcome is known."""

    def __init__(self) -> None:
        self._entry: Optional[LLMRequestEntry] = None

    def add(self, entry: LLMRequestEntry) -> None:
        self._entry = entry

    def save_to(self, entries: LLMRequestEntries) -> None:
        if self._entry is not None:
            entries.add(self._entry)


class LLMRequestLog(LLMRequestEntries, AbstractContextManager["LLMRequestLog"]):
    """Where every feature that uses an LLM records what it sends, so that one option covers them all."""

    @classmethod
    def create(cls, exp_dir: Path, save_prompts: bool, dry_run: bool) -> "LLMRequestLog":
        if not save_prompts:
            return NullLLMRequestLog()
        return DryRunLLMRequestLog(exp_dir) if dry_run else FileLLMRequestLog(exp_dir)

    def start_request(self, description: LLMRequestDescription, prompt: LLMPrompt) -> LLMRequestRecord:
        return self.create_record(description, prompt, self)

    def create_group(self) -> "LLMRequestGroup":
        return LLMRequestGroup(self)

    @abstractmethod
    def create_record(
        self, description: LLMRequestDescription, prompt: LLMPrompt, entries: LLMRequestEntries
    ) -> LLMRequestRecord: ...


class LLMRequestGroup:
    """A holder for related requests, so that requests sent at the same time can be saved in a logical order."""

    def __init__(self, request_log: LLMRequestLog) -> None:
        self._request_log = request_log
        self._places: List[LLMRequestPlace] = []
        # Post-editing sends a group's requests from several threads.
        self._lock = threading.Lock()

    def start_request(self, description: LLMRequestDescription, prompt: LLMPrompt) -> LLMRequestRecord:
        place = LLMRequestPlace()
        with self._lock:
            self._places.append(place)
        return self._request_log.create_record(description, prompt, place)

    def save(self) -> None:
        with self._lock:
            places, self._places = self._places, []
        for place in places:
            place.save_to(self._request_log)


class NullLLMRequestLog(LLMRequestLog):
    def create_record(
        self, description: LLMRequestDescription, prompt: LLMPrompt, entries: LLMRequestEntries
    ) -> LLMRequestRecord:
        return NullLLMRequestRecord()

    def add(self, entry: LLMRequestEntry) -> None:
        pass

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        pass


class FileLLMRequestLog(LLMRequestLog):
    _FILENAME = "llm_prompts.txt"

    def __init__(self, exp_dir: Path) -> None:
        self._path = exp_dir / self._FILENAME
        self._file: Optional[TextIO] = None
        self._num_prompts = 0
        self._references = SystemMessageReferences()
        # Requests run on thread pools.
        self._lock = threading.Lock()

    def create_record(
        self, description: LLMRequestDescription, prompt: LLMPrompt, entries: LLMRequestEntries
    ) -> LLMRequestRecord:
        entry = LLMRequestEntry()
        description.add_to(entry)
        prompt.add_to(entry)
        return self._create_record_of(entry, entries)

    def add(self, entry: LLMRequestEntry) -> None:
        with self._lock:
            if self._file is None:
                self._file = self._replace_file()
            self._num_prompts += 1
            self._file.write(entry.render(self._num_prompts, self._references))
            self._file.flush()

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        if self._file is not None:
            self._file.close()
            LOGGER.info("Saved %s in %s.", self._describe_contents(f"{self._num_prompts:,}"), self._path)
        elif exc_type is None:
            LOGGER.warning(
                "There were no prompts to save in %s, because this run had none to send to an LLM. Either nothing in "
                "it uses an LLM, or it could reuse everything from an earlier run.",
                self._path,
            )

    def _create_record_of(self, entry: LLMRequestEntry, entries: LLMRequestEntries) -> LLMRequestRecord:
        return FileLLMRequestRecord(entry, entries)

    def _replace_file(self) -> TextIO:
        """Not called until there is a prompt, so that a run which reuses another's replies keeps its prompts too."""
        # A response can hold a lone surrogate, which must not fail a run that has already paid for it.
        return self._path.open("w", encoding="utf-8", errors="backslashreplace", newline="\n")

    def _describe_contents(self, prompt_count: str) -> str:
        return f"{prompt_count} prompts sent to an LLM, with their responses,"


class DryRunLLMRequestLog(FileLLMRequestLog):
    def _create_record_of(self, entry: LLMRequestEntry, entries: LLMRequestEntries) -> LLMRequestRecord:
        return DryRunLLMRequestRecord(entry, entries)

    def _describe_contents(self, prompt_count: str) -> str:
        return f"{prompt_count} prompts that this dry run built but did not send"


class FileLLMRequestRecord(LLMRequestRecord):
    def __init__(self, entry: LLMRequestEntry, entries: LLMRequestEntries) -> None:
        self._entry = entry
        self._entries = entries
        self._start_time = time.monotonic()
        entry.add_field("Sent", f"{datetime.now().astimezone():%Y-%m-%d %H:%M:%S %Z}")

    def save_with_responses(self, responses: Sequence[str]) -> None:
        self._entry.add_field("Answered", self._describe_time_taken())
        for number, response in enumerate(responses, 1):
            label = "response" if len(responses) == 1 else f"response {number} of {len(responses)}"
            self._entry.add_section(label, response if response != "" else "(empty)")
        self._entries.add(self._entry)

    def save_with_error(self, error: Exception) -> None:
        self._entry.add_field("Failed", self._describe_time_taken())
        self._entry.add_section("error", f"{type(error).__name__}: {error}")
        self._entries.add(self._entry)

    def _describe_time_taken(self) -> str:
        return f"after {time.monotonic() - self._start_time:.1f} seconds"


class DryRunLLMRequestRecord(LLMRequestRecord):
    """Saved without a response, since whatever answers a dry run's requests is only a placeholder."""

    def __init__(self, entry: LLMRequestEntry, entries: LLMRequestEntries) -> None:
        self._entry = entry
        self._entries = entries
        entry.add_field("Sent", f"no, this was a dry run at {datetime.now().astimezone():%Y-%m-%d %H:%M:%S %Z}")

    def save_with_responses(self, responses: Sequence[str]) -> None:
        self._entries.add(self._entry)

    def save_with_error(self, error: Exception) -> None:
        self._entries.add(self._entry)
