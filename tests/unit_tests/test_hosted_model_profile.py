from typing import Any, Dict, List, Optional

from silnlp.nmt.billing_scheme import BilledTokenCount
from silnlp.nmt.hosted_model_profile import HostedModelProfileCatalog
from silnlp.nmt.model_tokenizer import ModelTokenizer


class WordTokenizer(ModelTokenizer):
    def __init__(self) -> None:
        super().__init__()
        self.loads = 0

    def _load(self) -> Any:
        self.loads += 1
        return None

    def _count_with(self, tokenizer: Any, text: str) -> int:
        return len(text.split())


class CharacterTokenizer(ModelTokenizer):
    def _load(self) -> Any:
        return None

    def _count_with(self, tokenizer: Any, text: str) -> int:
        return len(text)


class UnloadableTokenizer(ModelTokenizer):
    def _load(self) -> Any:
        raise ConnectionError("Hugging Face is unreachable")

    def _count_with(self, tokenizer: Any, text: str) -> int:
        raise AssertionError("never loaded")


class FixedCountLiteLLM:
    """LiteLLM counting every text and every chat as a thousand tokens."""

    def token_counter(self, model: str, text: Optional[str] = None, messages: Optional[list] = None) -> int:
        return 1000


def _catalog(
    openai_tokenizer: Optional[ModelTokenizer] = None, gemini_tokenizer: Optional[ModelTokenizer] = None
) -> HostedModelProfileCatalog:
    return HostedModelProfileCatalog(
        FixedCountLiteLLM(),
        openai_tokenizer if openai_tokenizer is not None else WordTokenizer(),
        gemini_tokenizer if gemini_tokenizer is not None else CharacterTokenizer(),
    )


def _system_and_user() -> List[Dict[str, str]]:
    """Three words and nineteen characters of text."""
    return [{"role": "system", "content": "translate this"}, {"role": "user", "content": "hello"}]


def _count_chat(model: str, catalog: Optional[HostedModelProfileCatalog] = None) -> Optional[int]:
    return (catalog or _catalog()).find(model).create_token_counter().count_message_tokens(_system_and_user())


def _bill(model: str) -> BilledTokenCount:
    return _catalog().find(model).create_billing_scheme().count_billed_tokens(1000, 100, 0)


def test_gpt_6_through_openrouter_is_counted_with_the_openai_tokenizer_in_harmony_format():
    assert _count_chat("openrouter/openai/gpt-6.1-sol") == 3 + 4 * 2 + 2


def test_gpt_6_named_without_a_provider_is_counted_with_the_openai_tokenizer():
    assert _count_chat("gpt-6.2-sol") == 13


def test_an_openrouter_variant_of_gpt_6_is_counted_like_the_model_itself():
    assert _count_chat("openrouter/openai/gpt-6.1-sol:batch") == 13


def test_a_gpt_6_pro_model_is_counted_with_the_openai_tokenizer():
    assert _count_chat("openai/gpt-6.2-sol-pro") == 13


def test_gpt_6_is_billed_for_what_it_is_sent_and_replies():
    assert _bill("openrouter/openai/gpt-6.1-sol") == BilledTokenCount(1000, 100, 0)


def test_a_gpt_6_pro_model_is_billed_for_drafts_and_a_judge_behind_its_measured_hidden_prompt():
    assert _bill("openai/gpt-6.2-sol-pro").prompt_tokens == 2 * 1000 + 1605 + 1000 + 2 * 100


def test_an_unmeasured_gpt_6_pro_model_is_billed_for_the_longest_measured_hidden_prompt():
    assert _bill("openai/gpt-6.9-astra-pro").prompt_tokens == 2 * 1000 + 1606 + 1000 + 2 * 100


def test_gpt_5_is_counted_by_litellm():
    assert _count_chat("openrouter/openai/gpt-5") == 1000


def test_claude_is_counted_by_litellm():
    assert _count_chat("openrouter/anthropic/claude-opus-5.5") == 1000


def test_a_model_from_another_family_is_billed_for_what_it_is_sent_and_replies():
    assert _bill("openrouter/anthropic/claude-opus-5.5") == BilledTokenCount(1000, 100, 0)


def test_gemini_3_is_counted_with_the_gemini_tokenizer_and_a_token_for_each_turn():
    assert _count_chat("gemini/gemini-3.8-flash") == 19 + 1


def test_an_unversioned_gemini_alias_is_counted_like_gemini_3():
    assert _count_chat("gemini/gemini-flash-latest") == 20


def test_gemini_4_is_counted_with_the_gemini_tokenizer_and_its_hidden_preamble():
    assert _count_chat("openrouter/google/gemini-4-argon") == 19 + 29 + 5 * 2


def test_gemini_4_is_billed_for_what_it_is_sent_and_replies():
    assert _bill("gemini/gemini-4-hydrogen") == BilledTokenCount(1000, 100, 0)


def test_a_model_whose_tokenizer_cannot_load_is_counted_by_litellm():
    assert _count_chat("openrouter/openai/gpt-6.1-sol", _catalog(openai_tokenizer=UnloadableTokenizer())) == 1000


def test_creating_a_token_counter_loads_no_tokenizer():
    tokenizer = WordTokenizer()

    _catalog(openai_tokenizer=tokenizer).find("openai/gpt-6.1-sol").create_token_counter()

    assert tokenizer.loads == 0
