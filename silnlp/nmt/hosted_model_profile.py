import re
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from .billing_scheme import BillingScheme, DirectBillingScheme, DraftAndJudgeBillingScheme
from .chat_format import ChatFormat, Gemini3ChatFormat, Gemini4ChatFormat, HarmonyChatFormat
from .chat_token_counter import FormattedChatTokenCounter, LiteLLMTokenCounter, PreferredTokenCounter
from .model_tokenizer import HuggingFaceHubTokenizerFile, HuggingFaceTokenizer, ModelTokenizer, TiktokenTokenizer
from .token_counter import TokenCounter


class HostedModelName:
    """A LiteLLM model name, read for the model it names rather than for the providers that route requests to it."""

    def __init__(self, model: str) -> None:
        # OpenRouter's variants, such as ':free', name the same model.
        self._base_name = model.split("/")[-1].split(":")[0].lower()

    def is_in_family(self, family: str) -> bool:
        return self._base_name.startswith(f"{family}-")

    def find_major_version(self, family: str) -> Optional[int]:
        match = re.match(rf"{re.escape(family)}-(\d+)", self._base_name)
        return None if match is None else int(match.group(1))

    def is_pro(self) -> bool:
        return self._base_name.endswith("-pro")

    def look_up_in(self, table: Dict[str, int]) -> Optional[int]:
        return table.get(self._base_name)


class HostedModelProfile(ABC):
    """A family of hosted models, and what estimating its requests has to know: how it counts and bills tokens."""

    def __init__(self, model: str, litellm: Any) -> None:
        self._model = model
        self._litellm = litellm

    @abstractmethod
    def create_token_counter(self) -> TokenCounter:
        pass

    def create_billing_scheme(self) -> BillingScheme:
        return DirectBillingScheme()


class LiteLLMDefaultProfile(HostedModelProfile):
    """A model nobody has measured, counted with whichever tokenizer LiteLLM picks for its name."""

    def create_token_counter(self) -> TokenCounter:
        return LiteLLMTokenCounter(self._model, self._litellm)


class LocalTokenizerProfile(HostedModelProfile):
    def __init__(self, model: str, litellm: Any, tokenizer: ModelTokenizer) -> None:
        super().__init__(model, litellm)
        self._tokenizer = tokenizer

    def create_token_counter(self) -> TokenCounter:
        counter = FormattedChatTokenCounter(
            self._model, self._tokenizer, self._create_chat_format(), self._describe_tokenizer()
        )
        return PreferredTokenCounter(counter, LiteLLMTokenCounter(self._model, self._litellm))

    @abstractmethod
    def _create_chat_format(self) -> ChatFormat:
        pass

    @abstractmethod
    def _describe_tokenizer(self) -> str:
        pass


class GPT6Profile(LocalTokenizerProfile):
    def _create_chat_format(self) -> ChatFormat:
        return HarmonyChatFormat()

    def _describe_tokenizer(self) -> str:
        return "tiktoken's o200k_base encoding, which matched GPT-6's billing exactly"


class GPT6ProProfile(GPT6Profile):

    # Measured through OpenRouter on 2026-12-14, for a request of a system and a user message.
    _HIDDEN_PROMPT_TOKENS = {
        "gpt-6-luna-pro": 1450,
        "gpt-6-sol-pro": 1361,
        "gpt-6-astra-pro": 1438,
        "gpt-6.1-sol-pro": 1418,
        "gpt-6.1-terra-pro": 1368,
        "gpt-6.2-sol-pro": 1605,
        "gpt-6.2-astra-pro": 1606,
    }

    def create_billing_scheme(self) -> BillingScheme:
        hidden_prompt_tokens = HostedModelName(self._model).look_up_in(self._HIDDEN_PROMPT_TOKENS)
        # An unmeasured pro model is taken to be as new as the newest measured, whose hidden prompts were longest.
        if hidden_prompt_tokens is None:
            hidden_prompt_tokens = max(self._HIDDEN_PROMPT_TOKENS.values())
        return DraftAndJudgeBillingScheme(self._model, hidden_prompt_tokens)


class Gemini3Profile(LocalTokenizerProfile):
    def _create_chat_format(self) -> ChatFormat:
        return Gemini3ChatFormat()

    def _describe_tokenizer(self) -> str:
        return "Gemma 4's tokenizer, which matched Gemini 3's billing exactly"


class Gemini4Profile(LocalTokenizerProfile):
    def _create_chat_format(self) -> ChatFormat:
        return Gemini4ChatFormat()

    def _describe_tokenizer(self) -> str:
        return (
            "Gemma 4's tokenizer, the closest published to Gemini 4's own: about 5% off a text on average, and up to "
            "a third off in some scripts, such as Odia"
        )


class HostedModelProfileCatalog:
    def __init__(self, litellm: Any, openai_tokenizer: ModelTokenizer, gemini_tokenizer: ModelTokenizer) -> None:
        self._litellm = litellm
        self._openai_tokenizer = openai_tokenizer
        self._gemini_tokenizer = gemini_tokenizer

    @classmethod
    def create_standard(cls, litellm: Any) -> "HostedModelProfileCatalog":
        # Gemma 4's tokenizer is published under Apache 2.0, so it downloads without a Hugging Face login.
        gemma_tokenizer_file = HuggingFaceHubTokenizerFile(
            "google/gemma-4-E2B-it", "4adf15748de9e1a0097b6274cee9c15836c41c37"
        )
        return cls(litellm, TiktokenTokenizer("o200k_base"), HuggingFaceTokenizer(gemma_tokenizer_file))

    def find(self, model: str) -> HostedModelProfile:
        name = HostedModelName(model)
        gpt_version = name.find_major_version("gpt")
        if gpt_version is not None and gpt_version >= 6:
            if name.is_pro():
                return GPT6ProProfile(model, self._litellm, self._openai_tokenizer)
            return GPT6Profile(model, self._litellm, self._openai_tokenizer)
        if name.is_in_family("gemini"):
            gemini_version = name.find_major_version("gemini")
            # Unversioned names, such as gemini-flash-latest and gemini-omni-1.2-flash, matched Gemini 3 exactly.
            if gemini_version is not None and gemini_version >= 4:
                return Gemini4Profile(model, self._litellm, self._gemini_tokenizer)
            return Gemini3Profile(model, self._litellm, self._gemini_tokenizer)
        return LiteLLMDefaultProfile(model, self._litellm)
