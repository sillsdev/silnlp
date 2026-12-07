from typing import Dict, List, Optional

from silnlp.nmt.openai_encodings import OpenAIEncodings, TiktokenChatCounter


class CharacterEncoding:
    """A tiktoken encoding that makes one token of each character."""

    def encode(self, text: str, disallowed_special: tuple = ()) -> List[str]:
        return list(text)


class FakeTiktoken:
    """tiktoken's module interface, knowing only the models it is given."""

    def __init__(self, known: Optional[Dict[str, str]] = None) -> None:
        self._known = known or {}
        self.loaded: List[str] = []

    def encoding_name_for_model(self, model_name: str) -> str:
        if model_name not in self._known:
            raise KeyError(model_name)
        return self._known[model_name]

    def get_encoding(self, name: str) -> CharacterEncoding:
        self.loaded.append(name)
        return CharacterEncoding()


def _loaded_for(model: str, known: Optional[Dict[str, str]] = None) -> List[str]:
    tiktoken = FakeTiktoken(known)
    OpenAIEncodings(tiktoken).chat_counter_for(model)
    return tiktoken.loaded


def test_a_gpt_model_newer_than_tiktoken_is_counted_with_o200k_base():
    assert _loaded_for("gpt-6.1-sol") == ["o200k_base"]


def test_an_o_series_model_newer_than_tiktoken_is_counted_with_o200k_base():
    assert _loaded_for("o7-mini") == ["o200k_base"]


def test_a_model_tiktoken_knows_is_counted_with_the_encoding_tiktoken_names():
    assert _loaded_for("gpt-4", {"gpt-4": "cl100k_base"}) == ["cl100k_base"]


def test_the_provider_prefix_is_ignored():
    assert _loaded_for("openrouter/openai/gpt-6.1-sol") == ["o200k_base"]


def test_a_model_from_another_provider_is_left_to_litellm():
    assert OpenAIEncodings(FakeTiktoken()).chat_counter_for("anthropic/claude-sonnet-5-5") is None


def test_a_model_whose_name_only_contains_gpt_is_left_to_litellm():
    assert OpenAIEncodings(FakeTiktoken()).chat_counter_for("huggingface/my-gpt-model") is None


def test_a_chat_is_counted_with_three_framing_tokens_per_message_and_three_for_the_reply():
    counter = TiktokenChatCounter(CharacterEncoding())
    messages = [{"role": "system", "content": "abc"}, {"role": "user", "content": "de"}]

    assert counter.count_messages(messages) == 5 + 2 * 3 + 3
