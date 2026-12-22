from typing import Any, Dict, List, Optional

from silnlp.nmt.chat_format import HarmonyChatFormat
from silnlp.nmt.chat_token_counter import FormattedChatTokenCounter, LiteLLMTokenCounter, PreferredTokenCounter
from silnlp.nmt.model_tokenizer import ModelTokenizer


class WordTokenizer(ModelTokenizer):
    def _load(self) -> Any:
        return None

    def _count_with(self, tokenizer: Any, text: str) -> int:
        return len(text.split())


class UnloadableTokenizer(ModelTokenizer):
    def _load(self) -> Any:
        raise ConnectionError("Hugging Face is unreachable")

    def _count_with(self, tokenizer: Any, text: str) -> int:
        raise AssertionError("never loaded")


class FixedCountLiteLLM:
    """LiteLLM counting every text and every chat as the same number of tokens."""

    def __init__(self, tokens: int) -> None:
        self._tokens = tokens

    def token_counter(self, model: str, text: Optional[str] = None, messages: Optional[list] = None) -> int:
        return self._tokens


def _system_and_user() -> List[Dict[str, str]]:
    return [{"role": "system", "content": "translate this"}, {"role": "user", "content": "hello"}]


def _counter(tokenizer: Optional[ModelTokenizer] = None) -> FormattedChatTokenCounter:
    return FormattedChatTokenCounter(
        "gpt-6.1-sol", tokenizer if tokenizer is not None else WordTokenizer(), HarmonyChatFormat(), "words"
    )


def _preferring(tokenizer: ModelTokenizer) -> PreferredTokenCounter:
    return PreferredTokenCounter(_counter(tokenizer), LiteLLMTokenCounter("gpt-6.1-sol", FixedCountLiteLLM(1000)))


def test_a_formatted_counter_counts_a_text_with_its_tokenizer():
    assert _counter().count_tokens("three short words") == 3


def test_a_formatted_counter_adds_the_chat_format_to_a_chats_text():
    assert _counter().count_message_tokens(_system_and_user()) == 3 + 4 * 2 + 2


def test_a_formatted_counter_adds_the_chat_format_to_a_reply():
    assert _counter().count_reply_tokens(100) == 104


def test_a_formatted_counter_says_once_which_tokenizer_counts(caplog):
    counter = _counter()

    with caplog.at_level("INFO"):
        counter.count_tokens("one")
        counter.count_tokens("two")

    assert caplog.text.count("Counting the tokens of gpt-6.1-sol with words.") == 1


def test_a_formatted_counter_whose_tokenizer_cannot_load_warns_and_counts_nothing(caplog):
    with caplog.at_level("WARNING"):
        assert _counter(UnloadableTokenizer()).count_message_tokens(_system_and_user()) is None

    assert "Could not count tokens for 'gpt-6.1-sol' with words." in caplog.text


def test_a_preferred_counter_counts_with_the_preferred_counter():
    assert _preferring(WordTokenizer()).count_message_tokens(_system_and_user()) == 13


def test_a_preferred_counter_frames_a_reply_with_the_preferred_counter():
    assert _preferring(WordTokenizer()).count_reply_tokens(100) == 104


def test_a_preferred_counter_falls_back_to_litellm_when_the_preferred_one_cannot_count():
    assert _preferring(UnloadableTokenizer()).count_tokens("hello") == 1000


def test_a_preferred_counter_frames_a_reply_as_litellm_would_after_falling_back():
    counter = _preferring(UnloadableTokenizer())

    counter.count_tokens("hello")

    assert counter.count_reply_tokens(100) == 100


def test_a_preferred_counter_warns_once_that_it_falls_back(caplog):
    counter = _preferring(UnloadableTokenizer())

    with caplog.at_level("WARNING"):
        counter.count_tokens("hello")
        counter.count_message_tokens(_system_and_user())

    assert caplog.text.count("Counting tokens with LiteLLM from now on") == 1
