import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional


class ModelTokenizer(ABC):
    def __init__(self) -> None:
        self._tokenizer: Any = None
        self._load_error: Optional[Exception] = None
        # Requests are counted from several threads.
        self._lock = threading.Lock()

    def count(self, text: str) -> int:
        return self._count_with(self._get_tokenizer(), text)

    def _get_tokenizer(self) -> Any:
        with self._lock:
            # A failed load is not retried, since it would fail again for every text a dry run counts.
            if self._load_error is not None:
                raise self._load_error
            # Loaded on first use, since a real run may never count, and a tokenizer can take a download to load.
            if self._tokenizer is None:
                try:
                    self._tokenizer = self._load()
                except Exception as error:
                    self._load_error = error
                    raise
            return self._tokenizer

    @abstractmethod
    def _load(self) -> Any:
        pass

    @abstractmethod
    def _count_with(self, tokenizer: Any, text: str) -> int:
        pass


class TiktokenTokenizer(ModelTokenizer):
    def __init__(self, encoding_name: str) -> None:
        super().__init__()
        self._encoding_name = encoding_name

    def _load(self) -> Any:
        # tiktoken downloads the encoding once and caches it, unless LiteLLM has pointed it at the copies it bundles.
        import tiktoken

        return tiktoken.get_encoding(self._encoding_name)

    def _count_with(self, tokenizer: Any, text: str) -> int:
        return len(tokenizer.encode(text, disallowed_special=()))


class TokenizerFile(ABC):
    @abstractmethod
    def fetch(self) -> Path:
        pass


class HuggingFaceHubTokenizerFile(TokenizerFile):
    """A tokenizer.json pinned to one revision of a Hugging Face repository, so that counts never change unseen."""

    def __init__(self, repo_id: str, revision: str) -> None:
        self._repo_id = repo_id
        self._revision = revision

    def fetch(self) -> Path:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(self._repo_id, "tokenizer.json", revision=self._revision))


class HuggingFaceTokenizer(ModelTokenizer):
    def __init__(self, tokenizer_file: TokenizerFile) -> None:
        super().__init__()
        self._tokenizer_file = tokenizer_file

    def _load(self) -> Any:
        from tokenizers import Tokenizer

        return Tokenizer.from_file(str(self._tokenizer_file.fetch()))

    def _count_with(self, tokenizer: Any, text: str) -> int:
        # Special tokens such as <bos> belong to a chat format, which counts them itself.
        return len(tokenizer.encode(text, add_special_tokens=False).ids)
