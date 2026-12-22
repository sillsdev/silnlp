from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from silnlp.nmt.model_tokenizer import HuggingFaceTokenizer, TiktokenTokenizer, TokenizerFile


class LocalTokenizerFile(TokenizerFile):
    def __init__(self, path: Path) -> None:
        self._path = path
        self.fetches = 0

    def fetch(self) -> Path:
        self.fetches += 1
        return self._path


class UnreachableTokenizerFile(TokenizerFile):
    def __init__(self) -> None:
        self.fetches = 0

    def fetch(self) -> Path:
        self.fetches += 1
        raise ConnectionError("Hugging Face is unreachable")


def _word_tokenizer_file(tmp_path: Path) -> LocalTokenizerFile:
    """A tokenizer of whole words that, like Gemma's, starts every encoding with <bos> unless told not to."""
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "<bos>": 1, "hello": 2, "world": 3}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", 1)])
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    return LocalTokenizerFile(path)


def test_a_hugging_face_tokenizer_counts_a_texts_tokens_without_special_ones(tmp_path: Path):
    assert HuggingFaceTokenizer(_word_tokenizer_file(tmp_path)).count("hello world") == 2


def test_a_hugging_face_tokenizer_fetches_its_file_once(tmp_path: Path):
    tokenizer_file = _word_tokenizer_file(tmp_path)
    tokenizer = HuggingFaceTokenizer(tokenizer_file)

    tokenizer.count("hello")
    tokenizer.count("world")

    assert tokenizer_file.fetches == 1


def test_a_hugging_face_tokenizer_fetches_nothing_until_it_counts(tmp_path: Path):
    tokenizer_file = _word_tokenizer_file(tmp_path)

    HuggingFaceTokenizer(tokenizer_file)

    assert tokenizer_file.fetches == 0


def test_a_tokenizer_that_failed_to_load_fails_again_without_retrying():
    tokenizer_file = UnreachableTokenizerFile()
    tokenizer = HuggingFaceTokenizer(tokenizer_file)

    for _ in range(2):
        with pytest.raises(ConnectionError):
            tokenizer.count("hello")

    assert tokenizer_file.fetches == 1


@pytest.mark.slow
def test_a_tiktoken_tokenizer_counts_with_its_encoding():
    assert TiktokenTokenizer("o200k_base").count("Reply with OK.") == 4
