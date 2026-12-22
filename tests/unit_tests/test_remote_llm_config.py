import json
import math
import re
import threading
import time
from dataclasses import replace
from email.utils import formatdate
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from unittest.mock import Mock

import pytest
import yaml

import silnlp.nmt.test as test_step
from silnlp.common.draft_options import DraftOptions, DraftVariant
from silnlp.common.environment import SilNlpEnv
from silnlp.common.llm_request_log import LLMRequestDescription, LLMRequestLog
from silnlp.nmt.config import Language
from silnlp.nmt.config_utils import is_local_llm_config, is_remote_llm_config, load_config
from silnlp.nmt.example_retrieval import Example, LengthRatio, TargetLanguageProfile
from silnlp.nmt.hosted_model_profile import HostedModelProfileCatalog
from silnlp.nmt.llm_usage import RequestUsage, RunUsage
from silnlp.nmt.model_tokenizer import ModelTokenizer
from silnlp.nmt.openrouter_models import OpenRouterModelList
from silnlp.nmt.prompt_caching import (
    AnthropicPromptCachingPolicy,
    PromptCachingPolicy,
    PromptTokenCount,
    SharedSystemMessageCacheStatus,
)
from silnlp.nmt.reasoning_estimate import (
    LiteLLMReasoningEstimator,
    MeasuredReasoning,
    NoReasoning,
    ReasoningBudget,
    ReasoningEstimate,
    UnknownReasoning,
)
from silnlp.nmt.remote_llm_config import (
    BatchReplyReader,
    CodeFenceRemover,
    Completion,
    CompletionClient,
    CompletionClientFactory,
    CompletionSettings,
    DryRunRemoteLLMModel,
    LiteLLMCompletionClient,
    LiteLLMCompletionClientFactory,
    LiteLLMLoader,
    LiteLLMModelName,
    LiteLLMResponse,
    NonEmptyReplyCheck,
    OpenRouterCompletionClient,
    ReadOnlySavedReplies,
    RecordingCompletionClient,
    RemoteLLMConfig,
    RemoteLLMModel,
    ReplyReusingClient,
    RetryingCompletionClient,
    RetryPolicy,
    SavedReplies,
    SingleReplyCheck,
    SingleReplyReader,
    TokenLogprob,
    TranslationLabelRemover,
)
from silnlp.nmt.token_counter import TokenCounter
from silnlp.nmt.translate import DryRunTranslator, NMTTranslator, TranslationTask

from silnlp.nmt.usage_estimate import LiteLLMPriceList, PriceList, RequestCostEstimator, RequestEstimate, UsageEstimator
from tests.smoke_tests.mock_llm_completion_client import MockLlmCompletionClient, MockOpenRouterClientFactory

EN = Language("en", "English")
ES = Language("es", "Spanish")


# --- dispatch ---------------------------------------------------------------------------


def test_is_remote_llm_config_requires_an_explicit_model_type():
    assert is_remote_llm_config({"model_type": "remote_llm", "model": "anthropic/claude-sonnet-4-5"})
    assert is_remote_llm_config({"model_type": "REMOTE_LLM", "model": "gpt-4o"})
    # A LiteLLM model string is arbitrary, so it is never recognized on its own.
    assert not is_remote_llm_config({"model": "anthropic/claude-sonnet-4-5"})
    assert not is_remote_llm_config({})


def test_an_remote_llm_config_is_not_claimed_by_the_llm_dispatch():
    # google/gemma matches LLM_MODEL_PREFIXES, but the explicit model_type has to win.
    config = {"model_type": "remote_llm", "model": "google/gemma-2-2b-it"}
    assert is_remote_llm_config(config)
    assert not is_local_llm_config(config)


# --- response parsing -------------------------------------------------------------------


def test_batch_reply_reader_reads_one_translation_per_line():
    assert BatchReplyReader(3).read("1. uno\n2. dos\n3. tres") == ["uno", "dos", "tres"]


def test_batch_reply_reader_accepts_numbers_followed_by_a_parenthesis():
    assert BatchReplyReader(2).read("1) uno\n2) dos") == ["uno", "dos"]


def test_batch_reply_reader_accepts_numbers_followed_by_a_colon():
    assert BatchReplyReader(2).read("1: uno\n2: dos") == ["uno", "dos"]


def test_batch_reply_reader_accepts_numbers_followed_by_a_bracket():
    assert BatchReplyReader(2).read("1] uno\n2] dos") == ["uno", "dos"]


def test_batch_reply_reader_ignores_preamble_and_reorders():
    assert BatchReplyReader(2).read("Certainly! Here you go:\n\n2. dos\n1. uno") == ["uno", "dos"]


def test_batch_reply_reader_strips_code_fences():
    assert BatchReplyReader(2).read("```text\n1. uno\n2. dos\n```") == ["uno", "dos"]


def test_batch_reply_reader_treats_unnumbered_lines_as_continuations():
    assert BatchReplyReader(2).read("1. uno\nand more\n2. dos") == ["uno and more", "dos"]


def test_batch_reply_reader_rejects_a_miscount():
    assert BatchReplyReader(3).read("1. uno\n2. dos") is None
    assert BatchReplyReader(2).read("1. uno\n2. dos\n3. tres") is None


def test_batch_reply_reader_rejects_gaps_and_duplicates():
    assert BatchReplyReader(2).read("1. uno\n3. tres") is None
    assert BatchReplyReader(2).read("1. uno\n1. otro") is None


def test_batch_reply_reader_rejects_unnumbered_prose():
    assert BatchReplyReader(3).read("uno dos tres") is None


def test_batch_reply_reader_rejects_a_blank_entry():
    assert BatchReplyReader(3).read("1. uno\n2.\n3. tres") is None


def test_code_fence_leaves_unfenced_text_alone():
    assert CodeFenceRemover().remove_from("plain text") == "plain text"
    assert CodeFenceRemover().remove_from("```\nfenced\n```") == "fenced"


def test_translation_label_naming_the_target_language_is_removed():
    assert TranslationLabelRemover("Spanish").remove_from("Spanish: sea la luz") == "sea la luz"


def test_translation_label_is_removed_whatever_its_case_and_when_a_dash_follows_it():
    assert TranslationLabelRemover("Spanish").remove_from("SPANISH - sea la luz") == "sea la luz"


def test_translation_label_saying_translation_is_removed():
    assert TranslationLabelRemover("Spanish").remove_from("Translation: sea la luz") == "sea la luz"


def test_translation_label_saying_target_is_removed():
    assert TranslationLabelRemover("Spanish").remove_from("Target: sea la luz") == "sea la luz"


def test_translation_label_saying_output_is_removed():
    assert TranslationLabelRemover("Spanish").remove_from("Output: sea la luz") == "sea la luz"


def test_translation_label_saying_answer_is_removed():
    assert TranslationLabelRemover("Spanish").remove_from("Answer: sea la luz") == "sea la luz"


def test_translation_label_leaves_a_leading_dash_when_the_language_has_no_name():
    assert TranslationLabelRemover("").remove_from("- sea la luz") == "- sea la luz"


@pytest.fixture
def spanish() -> TargetLanguageProfile:
    return TargetLanguageProfile(["en el principio creó Dios los cielos y la tierra", "sea la luz"])


@pytest.fixture
def spanish_reader(spanish: TargetLanguageProfile) -> SingleReplyReader:
    return SingleReplyReader(TranslationLabelRemover("Spanish"), spanish)


def test_single_reply_reader_strips_a_leading_label(spanish_reader: SingleReplyReader):
    assert spanish_reader.read("Spanish: sea la luz") == "sea la luz"


def test_single_reply_reader_keeps_the_line_most_like_the_target_corpus(spanish_reader: SingleReplyReader):
    assert spanish_reader.read("Here is the translation of the verse:\n\nsea la luz") == "sea la luz"


def test_single_reply_reader_without_a_target_corpus_skips_a_leading_aside():
    reader = SingleReplyReader(TranslationLabelRemover("Spanish"), TargetLanguageProfile([]))
    assert reader.read("Here is the translation of the verse:\n\nsea la luz") == "sea la luz"


def test_single_reply_reader_strips_code_fences_and_backticks(spanish_reader: SingleReplyReader):
    assert spanish_reader.read("```text\nsea la luz\n```") == "sea la luz"
    assert spanish_reader.read("`sea la luz`") == "sea la luz"


def test_single_reply_reader_keeps_quotation_marks_and_apostrophes(spanish_reader: SingleReplyReader):
    # A verse can open and close with a quotation mark, and an apostrophe is a letter in some orthographies.
    reply = '"ŋa\'a sea la luz."'
    assert spanish_reader.read(reply) == reply


def test_single_reply_reader_of_an_empty_reply_is_empty(spanish_reader: SingleReplyReader):
    assert spanish_reader.read("  \n ") == ""


# --- batching ---------------------------------------------------------------------------


# --- config -----------------------------------------------------------------------------


def make_config(exp_dir: Path, **overrides) -> RemoteLLMConfig:
    config: dict = {
        "model_type": "remote_llm",
        "model": "gpt-4o",
        "data": {"corpus_pairs": [], "lang_codes": {"en": "English", "es": "Spanish"}},
    }
    for key, value in overrides.items():
        section = config.setdefault(key, {})
        if isinstance(section, dict) and isinstance(value, dict):
            section.update(value)
        else:
            config[key] = value
    # Fewer examples than the default, so that a test's small training corpus is not sent whole.
    config.setdefault("infer", {}).setdefault("prompt", {}).setdefault("num_examples", 10)
    # One request per segment, which most of these tests count on.
    config["infer"].setdefault("infer_batch_size", 1)
    return RemoteLLMConfig(exp_dir, config, Mock())


def test_model_defaults_to_gpt_6_1_sol_on_openrouter(tmp_path: Path):
    config = RemoteLLMConfig(tmp_path, {"model_type": "remote_llm", "data": {"corpus_pairs": []}}, Mock())
    assert config.model == "openrouter/openai/gpt-6.1-sol"


def test_config_defaults(tmp_path: Path):
    config = RemoteLLMConfig(
        tmp_path, {"model_type": "remote_llm", "model": "gpt-4o", "data": {"corpus_pairs": []}}, Mock()
    )
    assert config.get_prompt()["example_selection"]["method"] == "coverage"
    assert config.get_prompt()["num_examples"] == 300
    assert config.get_infer_batch_size() == 25
    assert config.infer["num_retries"] == 8
    assert config.infer["reuse_saved_replies"] is True
    assert config.infer["copy_exact_matches"] is True
    assert config.get_prompt()["back_translation"] is False
    # The hosted model tokenizes for itself, so preprocessing writes raw text.
    assert config.data["tokenize"] is False
    assert config.model_dir == tmp_path / "run"


def test_config_requires_a_model(tmp_path: Path):
    with pytest.raises(ValueError, match="LiteLLM format"):
        RemoteLLMConfig(tmp_path, {"model_type": "remote_llm", "model": "", "data": {"corpus_pairs": []}}, Mock())


def test_config_rejects_an_unknown_example_selection_method(tmp_path: Path):
    with pytest.raises(ValueError, match="Unknown example_selection.method"):
        make_config(tmp_path, infer={"prompt": {"example_selection": {"method": "embeddings"}}})


def test_config_rejects_a_batch_size_below_one(tmp_path: Path):
    with pytest.raises(ValueError, match="infer.get_infer_batch_size()"):
        make_config(tmp_path, infer={"infer_batch_size": 0})


def test_config_rejects_fewer_than_one_draft(tmp_path: Path):
    with pytest.raises(ValueError, match="infer.num_drafts"):
        make_config(tmp_path, infer={"num_drafts": 0})


def test_config_rejects_a_concurrency_below_one(tmp_path: Path):
    with pytest.raises(ValueError, match="infer.concurrency"):
        make_config(tmp_path, infer={"concurrency": 0})


def test_config_rejects_a_negative_number_of_examples(tmp_path: Path):
    with pytest.raises(ValueError, match="num_examples"):
        make_config(tmp_path, infer={"prompt": {"num_examples": -1}})


def test_language_falls_back_to_the_iso_code(tmp_path: Path):
    config = make_config(tmp_path)
    assert config.language("en") == EN
    assert config.language("xyz") == Language("xyz", "xyz")


def test_create_tokenizer_is_a_no_op(tmp_path: Path):
    from silnlp.common.utils import Side

    tokenizer = make_config(tmp_path).create_tokenizer()
    assert tokenizer.tokenize(Side.SOURCE, "unchanged text") == "unchanged text"
    assert tokenizer.detokenize("unchanged text") == "unchanged text"


# --- prompts ----------------------------------------------------------------------------


def test_single_segment_prompt_has_no_numbering(tmp_path: Path):
    config = make_config(tmp_path)
    messages = config.build_messages(["hello"], [], EN, ES)

    assert [message["role"] for message in messages] == ["system", "user"]
    assert "English" in messages[0]["content"] and "Spanish" in messages[0]["content"]
    assert "<source_to_translate>\nhello\n</source_to_translate>" in messages[1]["content"]
    assert "1. hello" not in messages[1]["content"]


def test_the_default_prompt_is_the_benchmarked_prompt_word_for_word(tmp_path: Path):
    # The default rests on a benchmark of exactly this prompt, so any change to it is a new, unmeasured prompt.
    examples = [
        Example("God so loved the world.", "Porque de tal manera amó Dios al mundo."),
        Example("Love one another & <all>.", "Amaos 'unos' a otros."),
    ]
    system, user = (m["content"] for m in make_config(tmp_path).build_messages(["God is love."], examples, EN, ES))

    assert system == (
        "Translate the final English Bible verse into Spanish, following the translation conventions demonstrated "
        "by this project's parallel examples.\nUse the examples as evidence for Spanish vocabulary, grammar, "
        "inflection, names, spelling and punctuation. Retain shared words and established borrowings when the "
        "examples support them; use natural target constructions instead of mechanically copying source wording."
        "\nPreserve the full meaning of the source: participants, actions, negation, relationships and emphasis. "
        "Adapt an example's wording to the current sentence; similar examples may describe different people or "
        "events. Nearby translations provide context, not additional content to translate.\nReturn only the "
        "Spanish translation of the final source verse on one line, without a label, verse number, explanation or "
        "alternative translations."
    )
    assert user == (
        "<translation_examples>\nEnglish: God so loved the world.\nSpanish: Porque de tal manera amó Dios al "
        "mundo.\n\nEnglish: Love one another &amp; &lt;all&gt;.\nSpanish: Amaos 'unos' a otros.\n"
        "</translation_examples>\n\nFollowing the project's examples above, translate only this English verse "
        "into Spanish.\n<source_to_translate>\nGod is love.\n</source_to_translate>\nSpanish:"
    )


def test_markup_in_the_source_is_escaped_but_apostrophes_are_kept(tmp_path: Path):
    user = make_config(tmp_path).build_messages(["Bread & <fish> for 'all'"], [], EN, ES)[1]["content"]
    assert "<source_to_translate>\nBread &amp; &lt;fish&gt; for 'all'\n</source_to_translate>" in user


def test_a_zero_shot_prompt_has_no_examples_block(tmp_path: Path):
    user = make_config(tmp_path, infer={"prompt": {"num_examples": 0}}).build_messages(["hello"], [], EN, ES)[1]

    assert user["content"] == (
        "Translate only this English verse into Spanish.\n<source_to_translate>\nhello\n</source_to_translate>\n"
        "Spanish:"
    )


def test_batch_prompt_numbers_the_segments(tmp_path: Path):
    config = make_config(tmp_path)
    user = config.build_messages(["one", "two", "three"], [], EN, ES)[1]["content"]

    assert "1. one\n2. two\n3. three" in user
    assert "exactly 3 lines" in user


def test_a_batch_prompt_follows_the_examples_it_is_given(tmp_path: Path):
    user = make_config(tmp_path).build_messages(["one", "two"], [Example("greeting", "saludo")], EN, ES)[1]

    assert "<translation_examples>\nEnglish: greeting\nSpanish: saludo\n</translation_examples>" in user["content"]
    assert "Following the project's examples above, translate each of these 2 consecutive" in user["content"]


def test_a_batch_system_message_asks_for_numbered_lines_rather_than_one(tmp_path: Path):
    # The single-segment system message asks for one line, which would contradict a batched request.
    system = make_config(tmp_path).build_messages(["one", "two"], [], EN, ES)[0]["content"]

    assert "one numbered line per source passage" in system
    assert "on one line" not in system


def test_a_custom_system_message_also_governs_batches(tmp_path: Path):
    config = make_config(tmp_path, infer={"prompt": {"system_message": "Be terse."}})
    assert config.build_messages(["one", "two"], [], EN, ES)[0]["content"] == "Be terse."


def test_a_batch_system_message_applies_only_to_batches(tmp_path: Path):
    config = make_config(tmp_path, infer={"prompt": {"batch_system_message": "Number them."}})

    assert config.build_messages(["one", "two"], [], EN, ES)[0]["content"] == "Number them."
    assert config.build_messages(["one"], [], EN, ES)[0]["content"].startswith("Translate the final English")


def test_a_hoisted_corpus_is_wrapped_as_translation_examples(tmp_path: Path):
    model, client = make_model(tmp_path, lambda messages: "hola", infer={"prompt": {"num_examples": 1000000}})
    write_training_corpus(tmp_path)
    list(model.translate(["anything"], "en", "es"))

    system, user = client.calls[0][0]["content"], client.calls[0][1]["content"]
    assert system.endswith(
        "\n\n<translation_examples>\nEnglish: in the beginning\nSpanish: en el principio\n\n"
        "English: let there be light\nSpanish: sea la luz\n</translation_examples>"
    )
    assert user == (
        "Translate only this English verse into Spanish.\n<source_to_translate>\nanything\n</source_to_translate>\n"
        "Spanish:"
    )


def test_batch_prompt_tells_the_model_to_read_the_passages_together(tmp_path: Path):
    # Chapter batching exists so that the model can see a passage as a unit; the prompt has to
    # actually ask it to use that context for participants and pronouns.
    user = make_config(tmp_path).build_messages(["one", "two"], [], EN, ES)[1]["content"]
    assert "consecutive" in user
    assert "translate each one on its own" in user


def test_prompt_includes_retrieved_examples(tmp_path: Path):
    config = make_config(tmp_path)
    user = config.build_messages(["hello"], [Example("greeting", "saludo")], EN, ES)[1]["content"]

    assert "English: greeting" in user
    assert "Spanish: saludo" in user


def test_example_template_is_configurable(tmp_path: Path):
    config = make_config(
        tmp_path, infer={"prompt": {"example_format": {"type": "text", "template": "{source} => {target}"}}}
    )
    user = config.build_messages(["hello"], [Example("greeting", "saludo")], EN, ES)[1]["content"]
    assert "greeting => saludo" in user


def test_system_message_is_configurable(tmp_path: Path):
    config = make_config(tmp_path, infer={"prompt": {"system_message": "Be terse."}})
    assert config.build_messages(["hello"], [], EN, ES)[0]["content"] == "Be terse."


def test_full_corpus_block_goes_in_the_system_message(tmp_path: Path):
    # The corpus has to sit ahead of everything that varies per request, so that the prompt
    # prefix is byte-identical across requests and provider-side caching can apply.
    config = make_config(tmp_path)
    corpus_block = "CORPUS"
    first = config.build_messages(["one"], [], EN, ES, corpus_block)
    second = config.build_messages(["two"], [], EN, ES, corpus_block)

    assert first[0]["content"] == second[0]["content"]
    assert corpus_block in first[0]["content"]
    assert corpus_block not in first[1]["content"]


def test_a_back_translation_prompt_asks_for_the_source_wording_rendered_faithfully(tmp_path: Path):
    config = make_config(tmp_path, infer={"prompt": {"back_translation": True}})
    system = config.build_messages(["hola"], [], ES, EN)[0]["content"]

    assert system.startswith("Translate the final Spanish Bible verse into English")
    assert system.endswith(
        "alternative translations.\nA back-translation shows what the Spanish text ACTUALLY says, so a reviewer "
        "who does not read Spanish can check it. Render the Spanish wording faithfully, including anything "
        "unexpected, unusual, added, missing or apparently mistaken — do NOT smooth it toward a familiar or "
        "expected wording, and do not supply content that is not in the Spanish."
    )


def test_a_back_translation_batch_prompt_also_asks_for_the_source_wording_rendered_faithfully(tmp_path: Path):
    config = make_config(tmp_path, infer={"prompt": {"back_translation": True}})
    system = config.build_messages(["uno", "dos"], [], ES, EN)[0]["content"]

    assert "alternative translations.\nA back-translation shows what the Spanish text ACTUALLY says" in system


def test_back_translation_guidance_follows_a_custom_system_message(tmp_path: Path):
    config = make_config(tmp_path, infer={"prompt": {"system_message": "Be terse.", "back_translation": True}})
    system = config.build_messages(["hola"], [], ES, EN)[0]["content"]

    assert system.startswith("Be terse.\nA back-translation shows what the Spanish text ACTUALLY says")


def test_back_translation_guidance_follows_a_custom_batch_system_message(tmp_path: Path):
    config = make_config(tmp_path, infer={"prompt": {"batch_system_message": "Number them.", "back_translation": True}})
    system = config.build_messages(["uno", "dos"], [], ES, EN)[0]["content"]

    assert system.startswith("Number them.\nA back-translation shows what the Spanish text ACTUALLY says")


def test_back_translation_guidance_alone_replaces_an_empty_system_message(tmp_path: Path):
    config = make_config(tmp_path, infer={"prompt": {"system_message": "", "back_translation": True}})
    system = config.build_messages(["hola"], [], ES, EN)[0]

    assert system["role"] == "system"
    assert system["content"].startswith("A back-translation shows what the Spanish text ACTUALLY says")


# --- model ------------------------------------------------------------------------------

_NUMBERED_SOURCE = re.compile(r"^\d+\. ")


def priced(prompt_tokens: int, completion_tokens: int, cost: float) -> RequestUsage:
    return RequestUsage.of_priced_request(prompt_tokens, completion_tokens, cost)


def unpriced(prompt_tokens: int = 0, completion_tokens: int = 0) -> RequestUsage:
    return RequestUsage.of_unpriced_request(prompt_tokens, completion_tokens)


class ScriptedClient(CompletionClient):
    """A completion client that answers with a scripted function instead of a network call."""

    def __init__(
        self,
        responder: Callable[[List[Dict[str, str]]], str],
        logprobs_supported: bool = False,
        token_logprobs: Optional[List[TokenLogprob]] = None,
        tokens_per_word: Optional[int] = 1,
        usage: Optional[RequestUsage] = None,
    ) -> None:
        self._responder = responder
        self._logprobs_supported = logprobs_supported
        self._token_logprobs = token_logprobs
        self._tokens_per_word = tokens_per_word
        self._usage = usage if usage is not None else unpriced()
        self.calls: List[List[Dict[str, str]]] = []
        self.logprobs_requested: List[bool] = []

    def complete(self, messages: List[Dict[str, str]], logprobs: bool = False) -> Completion:
        self.calls.append(messages)
        self.logprobs_requested.append(logprobs)
        text = self._responder(messages)
        if logprobs and self._token_logprobs is not None:
            return Completion(text, list(self._token_logprobs), self._usage)
        return Completion(text, usage=self._usage)

    def supports_logprobs(self) -> bool:
        return self._logprobs_supported

    def count_tokens(self, text: str) -> Optional[int]:
        return None if self._tokens_per_word is None else len(text.split()) * self._tokens_per_word


class ScriptedClientFactory(CompletionClientFactory):
    def __init__(self, client: CompletionClient, cost_estimator: Optional[RequestCostEstimator] = None) -> None:
        self._client = client
        self._cost_estimator = cost_estimator

    def create(self, config: RemoteLLMConfig) -> CompletionClient:
        return self._client

    def create_cost_estimator(self, config: RemoteLLMConfig) -> RequestCostEstimator:
        return self._cost_estimator if self._cost_estimator is not None else super().create_cost_estimator(config)


def echo_translations(messages: List[Dict[str, str]]) -> str:
    """Reply in the requested format, for however many segments the prompt asked about."""
    user = messages[-1]["content"]
    num_segments = sum(1 for line in user.splitlines() if _NUMBERED_SOURCE.match(line))
    if num_segments == 0:
        return "translated"
    return "\n".join(f"{i}. translated {i}" for i in range(1, num_segments + 1))


def make_model(
    tmp_path: Path,
    responder,
    logprobs_supported: bool = False,
    token_logprobs: Optional[List[TokenLogprob]] = None,
    with_corpus: bool = True,
    tokens_per_word: Optional[int] = 1,
    **overrides,
) -> Tuple[RemoteLLMModel, ScriptedClient]:
    if with_corpus and not (tmp_path / "train.src.txt").is_file():
        write_training_corpus(tmp_path)
    client = ScriptedClient(responder, logprobs_supported, token_logprobs, tokens_per_word)
    config = make_config(tmp_path, **overrides)
    return RemoteLLMModel(config, ScriptedClientFactory(client)), client


def translations_of(groups, draft: int = 0) -> List[str]:
    return [list(group)[draft].get_translation() for group in groups]


def test_translate_yields_one_group_per_sentence_in_order(tmp_path: Path):
    model, _ = make_model(tmp_path, lambda messages: "hola")
    groups = list(model.translate(["one", "two", "three"], "en", "es"))

    assert len(groups) == 3
    assert translations_of(groups) == ["hola", "hola", "hola"]


def test_translate_batches_several_segments_into_one_request(tmp_path: Path):
    model, client = make_model(tmp_path, echo_translations, infer={"infer_batch_size": 3, "concurrency": 1})
    groups = list(model.translate(["one", "two", "three"], "en", "es"))

    assert len(client.calls) == 1
    assert translations_of(groups) == ["translated 1", "translated 2", "translated 3"]


def test_translate_leaves_blank_segments_blank_without_a_request(tmp_path: Path):
    model, client = make_model(tmp_path, echo_translations, infer={"infer_batch_size": 4, "concurrency": 1})
    groups = list(model.translate(["", "  ", ""], "en", "es"))

    assert translations_of(groups) == ["", "", ""]
    assert client.calls == []


def test_translate_keeps_blank_segments_aligned_within_a_batch(tmp_path: Path):
    model, _ = make_model(tmp_path, echo_translations, infer={"infer_batch_size": 3, "concurrency": 1})
    groups = list(model.translate(["one", "", "three"], "en", "es"))

    # The blank segment is not sent, so the two real segments are numbered 1 and 2.
    assert translations_of(groups) == ["translated 1", "", "translated 2"]


def test_translate_falls_back_to_single_requests_when_the_reply_is_malformed(tmp_path: Path):
    # The recovery ladder is: correct, split the batch, then one request per segment, which
    # cannot be miscounted.
    model, client = make_model(
        tmp_path, lambda messages: "I translated everything for you!", infer={"infer_batch_size": 2, "concurrency": 1}
    )
    groups = list(model.translate(["one", "two"], "en", "es"))

    assert translations_of(groups) == ["I translated everything for you!"] * 2
    # batch attempt, corrective retry, then one request per segment
    assert len(client.calls) == 4
    assert client.calls[1][-1]["content"].startswith("That reply did not have the required format")


def test_translate_recovers_after_a_corrective_retry(tmp_path: Path):
    replies = iter(["nonsense", "1. uno\n2. dos"])
    model, client = make_model(
        tmp_path, lambda messages: next(replies), infer={"infer_batch_size": 2, "concurrency": 1}
    )
    groups = list(model.translate(["one", "two"], "en", "es"))

    assert translations_of(groups) == ["uno", "dos"]
    assert len(client.calls) == 2


def test_multiple_translations_make_one_request_per_draft(tmp_path: Path):
    model, client = make_model(
        tmp_path, lambda messages: "hola", infer={"num_drafts": 3, "temperature": 0.8, "concurrency": 1}
    )
    groups = list(model.translate(["one"], "en", "es", produce_multiple_translations=True))

    assert len(groups) == 1
    assert groups[0].num_drafts == 3
    assert len(client.calls) == 3


def test_a_single_draft_is_produced_when_multiple_translations_are_not_requested(tmp_path: Path):
    model, client = make_model(tmp_path, lambda messages: "hola", infer={"num_drafts": 3, "concurrency": 1})
    groups = list(model.translate(["one"], "en", "es"))

    assert groups[0].num_drafts == 1
    assert len(client.calls) == 1


def test_drafts_that_are_likely_to_be_identical_are_warned_about(tmp_path: Path, caplog):
    infer = {"num_drafts": 2, "temperature": 0, "concurrency": 1}
    model, _ = make_model(tmp_path, lambda messages: "hola", infer=infer)

    with caplog.at_level("WARNING"):
        list(model.translate(["one"], "en", "es", produce_multiple_translations=True))

    assert "the drafts are likely to be identical" in caplog.text


def test_concurrent_requests_keep_the_translations_in_order(tmp_path: Path):
    model, _ = make_model(tmp_path, echo_translations, infer={"infer_batch_size": 1, "concurrency": 4})
    groups = list(model.translate([f"segment {i}" for i in range(20)], "en", "es"))

    assert translations_of(groups) == ["translated"] * 20


def test_translations_carry_no_confidence_scores_when_none_were_requested(tmp_path: Path):
    model, client = make_model(tmp_path, lambda messages: "hola")
    translation = list(list(model.translate(["one"], "en", "es"))[0])[0]

    assert not translation.has_sequence_confidence_score()
    assert client.logprobs_requested == [False]
    # The text has to survive the test-file path, which drops a leading special token for
    # seq2seq models but must not for this one.
    assert translation.join_tokens_for_test_file() == "hola"


def test_translate_test_files_writes_one_line_per_source(tmp_path: Path):
    (tmp_path / "test.src.txt").write_text("one\ntwo\n", encoding="utf-8")
    model, _ = make_model(tmp_path, lambda messages: "hola", infer={"concurrency": 1})

    model.translate_test_files([tmp_path / "test.src.txt"], [tmp_path / "out.txt"])

    assert (tmp_path / "out.txt").read_text(encoding="utf-8").splitlines() == ["hola", "hola"]


def test_translating_test_files_reports_the_usage_of_each_file_by_name(tmp_path: Path, caplog):
    (tmp_path / "test.src.txt").write_text("one\ntwo\n", encoding="utf-8")
    model, _ = make_model(tmp_path, lambda messages: "hola", infer={"concurrency": 1})

    with caplog.at_level("INFO"):
        model.translate_test_files([tmp_path / "test.src.txt"], [tmp_path / "out.txt"])

    assert "Translated test.src.txt (2 segments) using" in caplog.text


def test_a_reply_with_an_aside_still_writes_one_line_per_source(tmp_path: Path):
    (tmp_path / "test.src.txt").write_text("one\ntwo\n", encoding="utf-8")
    model, _ = make_model(tmp_path, lambda messages: "Sure! Here it is:\nsea la luz", infer={"concurrency": 1})

    model.translate_test_files([tmp_path / "test.src.txt"], [tmp_path / "out.txt"])

    assert (tmp_path / "out.txt").read_text(encoding="utf-8").splitlines() == ["sea la luz", "sea la luz"]


def test_translate_test_files_writes_one_file_per_draft(tmp_path: Path):
    (tmp_path / "test.src.txt").write_text("one\n", encoding="utf-8")
    model, _ = make_model(
        tmp_path, lambda messages: "hola", infer={"num_drafts": 2, "temperature": 0.8, "concurrency": 1}
    )

    model.translate_test_files([tmp_path / "test.src.txt"], [tmp_path / "out.txt"], produce_multiple_translations=True)

    assert (tmp_path / "out.1.txt").is_file()
    assert (tmp_path / "out.2.txt").is_file()


# --- training ---------------------------------------------------------------------------


def write_training_corpus(exp_dir: Path) -> None:
    (exp_dir / "train.src.txt").write_text("in the beginning\nlet there be light\n", encoding="utf-8")
    (exp_dir / "train.trg.txt").write_text("en el principio\nsea la luz\n", encoding="utf-8")


def test_train_records_the_retrieval_method_it_built(tmp_path: Path):
    write_training_corpus(tmp_path)
    model, _ = make_model(tmp_path, lambda messages: "hola", infer={"prompt": {"num_examples": 1}})

    model.train()

    checkpoint_dir = tmp_path / "run" / "checkpoint-1"
    info = json.loads((checkpoint_dir / "remote_llm_model.json").read_text(encoding="utf-8"))
    assert info["retrieval_method"] == "coverage"
    assert info["num_training_pairs"] == 2
    # A lexical index refits in seconds, so none is cached for inference to pick up.
    assert [path.name for path in checkpoint_dir.glob("retrieval*")] == []


def test_train_writes_a_checkpoint_so_the_last_checkpoint_resolves(tmp_path: Path):
    write_training_corpus(tmp_path)
    model, _ = make_model(tmp_path, lambda messages: "hola")

    model.train()

    path, step = model.get_checkpoint_path("last")
    assert step == 1
    assert path == tmp_path / "run" / "checkpoint-1"


def test_train_in_full_corpus_mode_writes_a_checkpoint_but_no_index(tmp_path: Path):
    write_training_corpus(tmp_path)
    model, _ = make_model(tmp_path, lambda messages: "hola", infer={"prompt": {"num_examples": 1000000}})

    model.train()

    checkpoint_dir = tmp_path / "run" / "checkpoint-1"
    assert checkpoint_dir.is_dir()
    info = json.loads((checkpoint_dir / "remote_llm_model.json").read_text(encoding="utf-8"))
    # Every example goes in the prompt, so no retrieval happens at all.
    assert "retrieval_method" not in info
    assert info["corpus_tokens"] is not None


def test_train_rejects_a_missing_training_corpus(tmp_path: Path):
    # Prompting with no examples when examples were asked for is a silent quality loss, so it
    # fails here rather than after a run's worth of requests has been paid for.
    model, _ = make_model(tmp_path, lambda messages: "hola", with_corpus=False)
    with pytest.raises(RuntimeError, match="Run preprocessing"):
        model.train()


def test_translate_rejects_a_missing_training_corpus(tmp_path: Path):
    model, _ = make_model(tmp_path, lambda messages: "hola", with_corpus=False)
    with pytest.raises(RuntimeError, match="Run preprocessing"):
        list(model.translate(["anything"], "en", "es"))


def test_a_missing_training_corpus_is_fine_without_examples(tmp_path: Path):
    model, _ = make_model(tmp_path, lambda messages: "hola", with_corpus=False, infer={"prompt": {"num_examples": 0}})
    model.train()
    assert (tmp_path / "run" / "checkpoint-1").is_dir()
    assert translations_of(model.translate(["anything"], "en", "es")) == ["hola"]


def test_retrieved_examples_reach_the_prompt(tmp_path: Path):
    write_training_corpus(tmp_path)
    model, client = make_model(tmp_path, lambda messages: "hola", infer={"prompt": {"num_examples": 1}})
    model.train()

    list(model.translate(["let there be more light"], "en", "es"))

    user = client.calls[0][1]["content"]
    assert "let there be light" in user
    assert "sea la luz" in user


def test_the_index_is_rebuilt_when_the_checkpoint_is_gone(tmp_path: Path):
    # experiment.py deletes the run directory unless --save-checkpoints is passed, so the saved
    # index is only a cache; inference has to rebuild it from the training corpus.
    write_training_corpus(tmp_path)
    model, client = make_model(tmp_path, lambda messages: "hola", infer={"prompt": {"num_examples": 1}})

    list(model.translate(["let there be more light"], "en", "es"))

    assert "sea la luz" in client.calls[0][1]["content"]


def test_a_segment_the_corpus_already_translates_is_copied_without_a_request(tmp_path: Path, caplog):
    model, client = make_model(tmp_path, lambda messages: "hola", infer={"concurrency": 1})

    with caplog.at_level("INFO"):
        groups = list(model.translate(["let there be light", "anything"], "en", "es"))

    assert translations_of(groups) == ["sea la luz", "hola"]
    assert len(client.calls) == 1
    assert "translations copied from the training corpus: 1" in caplog.text


def test_a_batch_leaves_out_the_segments_the_corpus_already_translates(tmp_path: Path):
    model, client = make_model(tmp_path, echo_translations, infer={"infer_batch_size": 3, "concurrency": 1})

    groups = model.translate(["one", "let there be light", "two"], "en", "es")

    assert translations_of(groups) == ["translated 1", "sea la luz", "translated 2"]
    assert len(client.calls) == 1


def test_a_segment_the_corpus_translates_two_ways_is_copied_too(tmp_path: Path):
    (tmp_path / "train.src.txt").write_text("amen\namen\n", encoding="utf-8")
    (tmp_path / "train.trg.txt").write_text("amén\nasí sea\n", encoding="utf-8")
    model, client = make_model(tmp_path, lambda messages: "hola")

    assert translations_of(model.translate(["amen"], "en", "es"))[0] in {"amén", "así sea"}
    assert len(client.calls) == 0


def test_exact_matches_go_to_the_model_when_copying_is_turned_off(tmp_path: Path):
    model, _ = make_model(tmp_path, lambda messages: "hola", infer={"copy_exact_matches": False})
    assert translations_of(model.translate(["let there be light"], "en", "es")) == ["hola"]


def test_a_zero_shot_run_never_copies_from_the_corpus(tmp_path: Path):
    model, _ = make_model(tmp_path, lambda messages: "hola", infer={"prompt": {"num_examples": 0}})
    assert translations_of(model.translate(["let there be light"], "en", "es")) == ["hola"]


def test_full_corpus_mode_puts_the_whole_corpus_in_the_system_message(tmp_path: Path):
    write_training_corpus(tmp_path)
    model, client = make_model(tmp_path, lambda messages: "hola", infer={"prompt": {"num_examples": 1000000}})

    list(model.translate(["anything"], "en", "es"))

    system = client.calls[0][0]["content"]
    assert "en el principio" in system
    assert "sea la luz" in system


def test_save_effective_config_writes_the_merged_config(tmp_path: Path):
    model, _ = make_model(tmp_path, lambda messages: "hola")
    path = tmp_path / "effective-config.yml"
    model.save_effective_config(path)

    with path.open(encoding="utf-8") as file:
        written = yaml.safe_load(file)
    assert written["model"] == "gpt-4o"
    assert written["infer"]["prompt"]["num_examples"] == 10


# --- confidence scores from log probabilities ---------------------------------------------


SCORES = [TokenLogprob("ho", -0.2), TokenLogprob("la", -0.4)]


def test_completion_mean_logprob():
    assert Completion("hola", SCORES).mean_logprob() == pytest.approx(-0.3)
    assert Completion("hola").mean_logprob() is None


def _response_with(choice) -> LiteLLMResponse:
    return LiteLLMResponse({"choices": [choice]}, litellm=None)


def test_token_logprobs_read_the_openai_shape():
    choice = {"logprobs": {"content": [{"token": "ho", "logprob": -0.2}, {"token": "la", "logprob": -0.4}]}}
    assert _response_with(choice).token_logprobs() == SCORES


class _Obj:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def test_token_logprobs_read_pydantic_style_objects():
    # LiteLLM returns model objects rather than plain dicts for most providers.
    choice = _Obj(logprobs=_Obj(content=[_Obj(token="ho", logprob=-0.2), _Obj(token="la", logprob=-0.4)]))
    assert _response_with(choice).token_logprobs() == SCORES


def test_token_logprobs_tolerate_a_provider_that_leaves_out_the_logprobs_field():
    assert _response_with({}).token_logprobs() == []


def test_token_logprobs_tolerate_a_provider_that_sends_null_logprobs():
    assert _response_with({"logprobs": None}).token_logprobs() == []


def test_token_logprobs_tolerate_a_provider_that_sends_null_logprob_content():
    assert _response_with({"logprobs": {"content": None}}).token_logprobs() == []


def test_token_logprobs_tolerate_a_provider_that_sends_empty_logprob_content():
    assert _response_with({"logprobs": {"content": []}}).token_logprobs() == []


def test_token_logprobs_skip_incomplete_entries():
    choice = {"logprobs": {"content": [{"token": "ho"}, {"token": "la", "logprob": -0.4}]}}
    assert _response_with(choice).token_logprobs() == [TokenLogprob("la", -0.4)]


class _Pricing:
    def __init__(self, cost: Optional[float]) -> None:
        self._cost = cost

    def completion_cost(self, completion_response) -> float:
        if self._cost is None:
            raise Exception("no pricing")
        return self._cost


def test_response_reads_the_text_and_usage_from_either_shape():
    raw = {"choices": [{"message": {"content": "hola"}}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}}
    assert LiteLLMResponse(raw, _Pricing(0.01)).text() == "hola"
    assert LiteLLMResponse(raw, _Pricing(0.01)).usage() == priced(7, 3, 0.01)

    obj = _Obj(choices=[_Obj(message=_Obj(content="hola"))], usage=_Obj(prompt_tokens=7, completion_tokens=3))
    assert LiteLLMResponse(obj, _Pricing(0.01)).usage() == priced(7, 3, 0.01)


def test_response_tolerates_a_missing_usage_block():
    raw = {"choices": [{"message": {"content": "hola"}}]}
    assert LiteLLMResponse(raw, _Pricing(0.0)).usage() == priced(0, 0, 0.0)


def test_response_reports_an_unknown_cost_when_litellm_has_no_pricing():
    raw = {"choices": [{"message": {"content": "hola"}}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}}
    assert LiteLLMResponse(raw, _Pricing(None)).usage() == unpriced(7, 3)


def test_response_is_priced_at_the_cost_the_provider_reports_when_litellm_has_no_pricing():
    usage = {"prompt_tokens": 7, "completion_tokens": 3, "cost": 0.05}
    raw = {"choices": [{"message": {"content": "hola"}}], "usage": usage}
    assert LiteLLMResponse(raw, _Pricing(None)).usage() == priced(7, 3, 0.05)


def test_the_cost_the_provider_reports_outweighs_litellms_price():
    usage = _Obj(prompt_tokens=7, completion_tokens=3, cost=0.05)
    raw = _Obj(choices=[_Obj(message=_Obj(content="hola"))], usage=usage)
    assert LiteLLMResponse(raw, _Pricing(0.01)).usage() == priced(7, 3, 0.05)


def test_confidence_scores_come_from_the_token_logprobs(tmp_path: Path):
    (tmp_path / "test.src.txt").write_text("one\n", encoding="utf-8")
    model, client = make_model(
        tmp_path,
        lambda messages: "hola",
        logprobs_supported=True,
        token_logprobs=SCORES,
        infer={"concurrency": 1},
    )

    model.translate_test_files([tmp_path / "test.src.txt"], [tmp_path / "out.txt"], save_confidences=True)

    assert client.logprobs_requested == [True]
    confidences = tmp_path / "out.txt.confidences.tsv"
    assert confidences.is_file()
    rows = confidences.read_text(encoding="utf-8").splitlines()
    # Two header rows, then one token row and one score row for the single sentence.
    assert len(rows) == 4
    # The score row leads with the exponentiated mean log probability.
    assert float(rows[3].split("\t")[0]) == pytest.approx(math.exp(-0.3))


def test_confidence_scores_do_not_corrupt_the_predictions_file(tmp_path: Path):
    # The predictions file is raw text, so it must hold the translation, not the provider's
    # subword tokens.
    (tmp_path / "test.src.txt").write_text("one\n", encoding="utf-8")
    model, _ = make_model(
        tmp_path,
        lambda messages: "hola mundo",
        logprobs_supported=True,
        token_logprobs=SCORES,
        infer={"concurrency": 1},
    )

    model.translate_test_files([tmp_path / "test.src.txt"], [tmp_path / "out.txt"], save_confidences=True)

    assert (tmp_path / "out.txt").read_text(encoding="utf-8").splitlines() == ["hola mundo"]


def test_confidences_are_rejected_in_chapter_mode(tmp_path: Path):
    model, client = make_model(
        tmp_path,
        lambda messages: "hola",
        logprobs_supported=True,
        token_logprobs=SCORES,
        infer={"infer_batch_size": 4},
    )

    with pytest.raises(RuntimeError, match="single segment"):
        model.translate_test_files([tmp_path / "test.src.txt"], [tmp_path / "out.txt"], save_confidences=True)
    # It fails before spending anything on inference.
    assert client.calls == []


def test_confidences_are_rejected_when_batches_hold_several_segments(tmp_path: Path):
    model, _ = make_model(
        tmp_path,
        lambda messages: "hola",
        logprobs_supported=True,
        token_logprobs=SCORES,
        infer={"infer_batch_size": 4},
    )

    with pytest.raises(RuntimeError, match="single segment"):
        model.translate_test_files([tmp_path / "test.src.txt"], [tmp_path / "out.txt"], save_confidences=True)


def test_confidences_are_rejected_when_the_provider_has_no_logprobs(tmp_path: Path):
    model, _ = make_model(tmp_path, lambda messages: "hola", logprobs_supported=False)

    with pytest.raises(RuntimeError, match="does not return token log probabilities"):
        model.translate_test_files([tmp_path / "test.src.txt"], [tmp_path / "out.txt"], save_confidences=True)


def test_scores_are_dropped_when_a_code_fence_is_stripped(tmp_path: Path):
    # Stripping the fence changes the text, so the per-token scores no longer line up with it.
    model, _ = make_model(
        tmp_path,
        lambda messages: "```\nhola\n```",
        logprobs_supported=True,
        token_logprobs=SCORES,
        infer={"concurrency": 1},
    )

    translation = list(list(model.translate(["one"], "en", "es"))[0])[0]
    assert translation.get_translation() == "hola"
    assert not translation.has_sequence_confidence_score()


def test_an_empty_system_message_is_omitted_rather_than_sent_blank(tmp_path: Path):
    config = make_config(tmp_path, infer={"prompt": {"system_message": ""}})
    messages = config.build_messages(["hello"], [], EN, ES)
    assert [message["role"] for message in messages] == ["user"]


def test_the_effective_config_records_the_prompts_actually_used(tmp_path: Path):
    # The prompt is the model here, so a run is only reproducible if the saved config has it.
    model, _ = make_model(tmp_path, lambda messages: "hola")
    path = tmp_path / "effective-config.yml"
    model.save_effective_config(path)

    prompt = yaml.safe_load(path.read_text(encoding="utf-8"))["infer"]["prompt"]
    assert "Translate the final {src_lang} Bible verse" in prompt["system_message"]
    assert "one numbered line per source passage" in prompt["batch_system_message"]
    assert "{source}" in prompt["instruction_template"]
    assert "{num_segments}" in prompt["batch_instruction_template"]


def test_the_effective_config_records_the_back_translation_guidance(tmp_path: Path):
    model, _ = make_model(tmp_path, lambda messages: "hola", infer={"prompt": {"back_translation": True}})
    path = tmp_path / "effective-config.yml"
    model.save_effective_config(path)

    prompt = yaml.safe_load(path.read_text(encoding="utf-8"))["infer"]["prompt"]
    assert "A back-translation shows what the {src_lang} text ACTUALLY says" in prompt["system_message"]
    assert "A back-translation shows what the {src_lang} text ACTUALLY says" in prompt["batch_system_message"]


def test_an_effective_config_run_again_does_not_repeat_the_back_translation_guidance(tmp_path: Path):
    model, _ = make_model(tmp_path, lambda messages: "hola", infer={"prompt": {"back_translation": True}})
    path = tmp_path / "effective-config.yml"
    model.save_effective_config(path)

    rerun = RemoteLLMConfig(tmp_path, yaml.safe_load(path.read_text(encoding="utf-8")), Mock())
    assert rerun.build_messages(["hola"], [], ES, EN)[0]["content"].count("A back-translation shows") == 1
    assert rerun.build_messages(["uno", "dos"], [], ES, EN)[0]["content"].count("A back-translation shows") == 1


# --- token counting -----------------------------------------------------------------------


@pytest.mark.slow
def test_count_tokens_uses_the_provider_tokenizer():
    # LiteLLM fetches the encoding over the network, which takes longer than the rest of the suite.
    pytest.importorskip("litellm")
    text = "In the beginning God created the heavens and the earth. " * 20
    tokens = LiteLLMCompletionClient("gpt-4o", CompletionSettings(0.0, 16, 0, 10)).count_tokens(text)
    assert tokens is not None
    # A real tokenization, not the character-count approximation it replaced.
    assert 150 < tokens < len(text) // 4


@pytest.mark.slow
def test_count_tokens_falls_back_to_none_for_an_unusable_model():
    pytest.importorskip("litellm")
    # LiteLLM tokenizes unknown models with a default tokenizer rather than failing, so this
    # asserts the contract (an int or None) rather than a specific outcome.
    client = LiteLLMCompletionClient("made-up/nonexistent", CompletionSettings(0.0, 16, 0, 10))
    assert client.count_tokens("hello") in (None, 1, 2)


def test_full_corpus_mode_warns_when_the_corpus_exceeds_the_context_limit(tmp_path: Path, caplog):
    write_training_corpus(tmp_path)
    model, _ = make_model(
        tmp_path,
        lambda messages: "hola",
        infer={"prompt": {"num_examples": 1000000}, "max_context_tokens": 1},
    )

    with caplog.at_level("WARNING"):
        list(model.translate(["anything"], "en", "es"))

    assert "exceeds infer.max_context_tokens" in caplog.text


def test_full_corpus_mode_is_quiet_when_the_corpus_fits(tmp_path: Path, caplog):
    write_training_corpus(tmp_path)
    model, _ = make_model(
        tmp_path,
        lambda messages: "hola",
        infer={"prompt": {"num_examples": 1000000}, "max_context_tokens": 100000},
    )

    with caplog.at_level("WARNING"):
        list(model.translate(["anything"], "en", "es"))

    assert "exceeds infer.max_context_tokens" not in caplog.text


@pytest.mark.slow
def test_count_tokens_handles_an_unrecognized_model():
    pytest.importorskip("litellm")
    # LiteLLM tokenizes with a default tokenizer rather than failing on an unknown model.
    client = LiteLLMCompletionClient("made-up/nonexistent", CompletionSettings(0.0, 16, 0, 10))
    assert client.count_tokens("In the beginning God created the heavens.") is not None


def test_a_client_that_cannot_count_tokens_makes_the_caller_skip_the_size_check(tmp_path: Path, caplog):
    model, _ = make_model(
        tmp_path,
        lambda messages: "hola",
        infer={"prompt": {"num_examples": 1000000}, "max_context_tokens": 1},
        tokens_per_word=None,
    )

    with caplog.at_level("WARNING"):
        list(model.translate(["anything"], "en", "es"))

    assert "exceeds infer.max_context_tokens" not in caplog.text


def test_a_client_that_cannot_count_tokens_warns_that_the_size_check_is_skipped(tmp_path: Path, caplog):
    model, _ = make_model(
        tmp_path,
        lambda messages: "hola",
        infer={"prompt": {"num_examples": 1000000}, "max_context_tokens": 1},
        tokens_per_word=None,
    )

    with caplog.at_level("WARNING"):
        list(model.translate(["anything"], "en", "es"))

    assert "could not be counted, so it is not checked against infer.max_context_tokens (1)" in caplog.text


# --- usage and cost reporting ---------------------------------------------------------------


def test_a_reply_counts_as_a_request_in_a_runs_usage():
    run_usage = RunUsage()
    Completion("hola", usage=priced(100, 10, 0.01)).count_in(run_usage)

    assert run_usage.describe() == "1 requests, 100 prompt + 10 completion tokens, $0.0100"


def test_a_reused_reply_counts_as_reused_rather_than_as_a_request_in_a_runs_usage():
    run_usage = RunUsage()
    Completion("hola", usage=priced(100, 10, 0.01), reused=True).count_in(run_usage)

    assert run_usage.describe() == (
        "0 requests, 0 prompt + 0 completion tokens, $0.0000; replies reused from an earlier run: 1"
    )


def test_translating_logs_the_usage_and_cost(tmp_path: Path, caplog):
    client = ScriptedClient(lambda messages: "hola", usage=priced(500, 5, 0.002))
    write_training_corpus(tmp_path)
    config = make_config(tmp_path, infer={"concurrency": 1})
    model = RemoteLLMModel(config, ScriptedClientFactory(client))

    with caplog.at_level("INFO"):
        list(model.translate(["one", "two"], "en", "es"))

    assert "Translated 2 segments using 2 requests" in caplog.text
    assert "1,000 prompt + 10 completion tokens" in caplog.text
    assert "$0.0040" in caplog.text


def test_translating_warns_of_translations_left_blank(tmp_path: Path, caplog):
    # Only a label is left once the reply is cleaned.
    model, _ = make_model(tmp_path, lambda messages: "Spanish:", infer={"concurrency": 1})

    with caplog.at_level("WARNING"):
        list(model.translate(["one", "", "two"], "en", "es"))

    assert "2 translations were left blank" in caplog.text


def test_an_empty_batch_reply_recovered_by_splitting_is_not_reported_as_blank(tmp_path: Path, caplog):
    def empty_for_a_batch(messages: List[Dict[str, str]]) -> str:
        return "hola" if echo_translations(messages) == "translated" else ""

    model, _ = make_model(tmp_path, empty_for_a_batch, infer={"infer_batch_size": 2, "concurrency": 1})

    with caplog.at_level("INFO"):
        assert translations_of(model.translate(["one", "two"], "en", "es")) == ["hola", "hola"]

    assert "left blank" not in caplog.text


def test_a_hoisted_corpus_does_not_leave_a_dangling_examples_block(tmp_path: Path):
    model, client = make_model(tmp_path, lambda messages: "hola", infer={"prompt": {"num_examples": 1000000}})
    write_training_corpus(tmp_path)
    list(model.translate(["anything"], "en", "es"))

    system, user = client.calls[0][0]["content"], client.calls[0][1]["content"]
    assert "<translation_examples>" in system
    assert "<translation_examples>" not in user
    assert "Following the project's examples above" not in user


def test_a_hoisted_corpus_keeps_a_custom_instruction_template(tmp_path: Path):
    model, client = make_model(
        tmp_path,
        lambda messages: "hola",
        infer={"prompt": {"num_examples": 1000000, "instruction_template": "Mine: {source}"}},
    )
    write_training_corpus(tmp_path)
    list(model.translate(["anything"], "en", "es"))

    assert client.calls[0][1]["content"] == "Mine: anything"


def test_retrieved_examples_keep_their_block_when_the_corpus_is_not_hoisted(tmp_path: Path):
    model, client = make_model(tmp_path, lambda messages: "hola", infer={"prompt": {"num_examples": 1}})
    write_training_corpus(tmp_path)
    list(model.translate(["let there be more light"], "en", "es"))

    assert "<translation_examples>" in client.calls[0][1]["content"]


def test_the_batch_prompt_drops_its_examples_block_when_the_corpus_is_hoisted(tmp_path: Path):
    model, client = make_model(
        tmp_path,
        lambda messages: "1. hola\n2. adios",
        infer={"prompt": {"num_examples": 1000000}, "infer_batch_size": 2},
    )
    write_training_corpus(tmp_path)
    list(model.translate(["one", "two"], "en", "es"))

    user = client.calls[0][1]["content"]
    assert "<translation_examples>" not in user
    assert "consecutive" in user


def test_the_remote_model_prefers_the_detokenized_corpus(tmp_path: Path):
    # An experiment preprocessed for a tokenized model leaves readable text only in the detok files.
    (tmp_path / "train.src.txt").write_text("let ▁there ▁be ▁light\n", encoding="utf-8")
    (tmp_path / "train.trg.txt").write_text("sea ▁la ▁luz\n", encoding="utf-8")
    (tmp_path / "train.src.detok.txt").write_text("let there be light\n", encoding="utf-8")
    (tmp_path / "train.trg.detok.txt").write_text("sea la luz\n", encoding="utf-8")

    config = make_config(tmp_path, infer={"prompt": {"num_examples": 1}})
    selected = config.get_infer_prompt_builder().select_examples("let there be light")
    assert [example.target for example in selected] == ["sea la luz"]


def test_the_remote_model_falls_back_to_the_plain_corpus(tmp_path: Path):
    write_training_corpus(tmp_path)
    config = make_config(tmp_path, infer={"prompt": {"num_examples": 1}})
    selected = config.get_infer_prompt_builder().select_examples("let there be light")
    assert [example.target for example in selected] == ["sea la luz"]


def test_the_example_index_serves_batched_requests(tmp_path: Path):
    write_training_corpus(tmp_path)
    model, client = make_model(
        tmp_path, lambda messages: "1. hola\n2. adios", infer={"prompt": {"num_examples": 1}, "infer_batch_size": 2}
    )
    model.train()

    list(model.translate(["let there be more light", "and so on"], "en", "es"))

    # A batched request draws on the same indexed corpus as a single-segment one.
    assert "sea la luz" in client.calls[0][1]["content"]


def test_the_batch_builder_numbers_the_segments_and_states_the_count(tmp_path: Path):
    model, client = make_model(tmp_path, lambda messages: "1. uno\n2. dos\n3. tres", infer={"infer_batch_size": 3})
    list(model.translate(["one", "two", "three"], "en", "es"))

    user = client.calls[0][1]["content"]
    assert "1. one\n2. two\n3. three" in user
    # The count is the contract BatchReplyReader checks the reply against.
    assert "exactly 3 lines" in user


def test_a_single_segment_request_does_not_use_the_batch_wording(tmp_path: Path):
    model, client = make_model(tmp_path, lambda messages: "hola", infer={"infer_batch_size": 1})
    list(model.translate(["one"], "en", "es"))

    assert "consecutive" not in client.calls[0][1]["content"]


# --- retries ------------------------------------------------------------------------------


class HttpError(Exception):
    def __init__(
        self, status_code: int, message: str = "request failed", headers: Optional[Dict[str, str]] = None
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        # LiteLLM attaches the provider's response headers to its errors under this name.
        self.litellm_response_headers = headers


class SequenceClient(CompletionClient):
    """Replies to, or fails, each request in turn from a fixed list of outcomes."""

    def __init__(self, outcomes: List[object]) -> None:
        self._outcomes = list(outcomes)
        self.calls = 0

    def complete(self, messages: List[Dict[str, str]], logprobs: bool = False) -> Completion:
        outcome = self._outcomes[self.calls]
        self.calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        assert isinstance(outcome, Completion)
        return outcome


def retrying(outcomes: List[object], max_retries: int = 2) -> Tuple[RetryingCompletionClient, SequenceClient]:
    inner = SequenceClient(outcomes)
    return RetryingCompletionClient(inner, RetryPolicy(max_retries, delay_seconds=0)), inner


def retrying_with_recorded_waits(
    outcomes: List[object],
) -> Tuple[RetryingCompletionClient, SequenceClient, List[float]]:
    inner = SequenceClient(outcomes)
    waits: List[float] = []
    return RetryingCompletionClient(inner, RetryPolicy(2, delay_seconds=1, sleep=waits.append)), inner, waits


def test_an_empty_reply_is_retried():
    client, inner = retrying([Completion(""), Completion("hola")])

    assert client.complete([]).text == "hola"
    assert inner.calls == 2


def test_a_retried_reply_is_billed_for_the_discarded_attempt():
    client, _ = retrying([Completion("", usage=priced(100, 5, 0.01)), Completion("hola", usage=priced(100, 2, 0.02))])

    assert client.complete([]).usage == priced(200, 7, 0.03)


def test_an_unpriced_attempt_leaves_the_cost_unknown():
    client, _ = retrying([Completion("", usage=unpriced(100, 5)), Completion("hola", usage=priced(100, 2, 0.01))])
    assert client.complete([]).usage == unpriced(200, 7)


def test_an_empty_reply_is_returned_once_the_retries_run_out():
    client, inner = retrying([Completion("")] * 3, max_retries=2)

    assert client.complete([]).is_empty()
    assert inner.calls == 3


def test_a_malformed_response_is_retried():
    # LiteLLM raises a plain exception, with no HTTP status, for a reply that has no choices.
    client, _ = retrying([Exception("Invalid response object"), Completion("hola")])
    assert client.complete([]).text == "hola"


def test_a_request_timeout_is_retried():
    client, _ = retrying([HttpError(408), Completion("hola")])
    assert client.complete([]).text == "hola"


def test_a_rate_limit_is_retried():
    client, _ = retrying([HttpError(429), Completion("hola")])
    assert client.complete([]).text == "hola"


def test_an_internal_server_error_is_retried():
    client, _ = retrying([HttpError(500), Completion("hola")])
    assert client.complete([]).text == "hola"


def test_an_unavailable_service_is_retried():
    client, _ = retrying([HttpError(503), Completion("hola")])
    assert client.complete([]).text == "hola"


def test_a_bad_request_is_not_retried():
    client, inner = retrying([HttpError(400), Completion("hola")])

    with pytest.raises(HttpError):
        client.complete([])
    assert inner.calls == 1


def test_an_unauthenticated_request_is_not_retried():
    client, inner = retrying([HttpError(401), Completion("hola")])

    with pytest.raises(HttpError):
        client.complete([])
    assert inner.calls == 1


def test_a_forbidden_request_is_not_retried():
    client, inner = retrying([HttpError(403), Completion("hola")])

    with pytest.raises(HttpError):
        client.complete([])
    assert inner.calls == 1


def test_a_request_for_something_not_found_is_not_retried():
    client, inner = retrying([HttpError(404), Completion("hola")])

    with pytest.raises(HttpError):
        client.complete([])
    assert inner.calls == 1


def test_insufficient_credits_reported_as_a_rate_limit_are_not_retried():
    client, inner = retrying([HttpError(429, "Insufficient credits"), Completion("hola")])

    with pytest.raises(HttpError):
        client.complete([])
    assert inner.calls == 1


def test_an_openai_insufficient_quota_error_is_not_retried():
    message = (
        "Error code: 429 - {'error': {'message': 'You exceeded your current quota.', 'code': 'insufficient_quota'}}"
    )
    client, inner = retrying([HttpError(429, message), Completion("hola")])

    with pytest.raises(HttpError):
        client.complete([])
    assert inner.calls == 1


def test_an_api_key_spending_limit_reported_as_a_rate_limit_is_not_retried():
    client, inner = retrying([HttpError(429, "Key limit exceeded"), Completion("hola")])

    with pytest.raises(HttpError):
        client.complete([])
    assert inner.calls == 1


def test_a_vertex_rate_limit_worded_as_an_exhausted_quota_is_retried():
    message = "VertexAIException - Resource has been exhausted (e.g. check quota)."
    client, _ = retrying([HttpError(429, message), Completion("hola")])
    assert client.complete([]).text == "hola"


def test_a_gemini_rate_limit_that_mentions_quota_and_billing_is_retried():
    message = "You exceeded your current quota, please check your plan and billing details. Please retry in 41.9s."
    client, _ = retrying([HttpError(429, message), Completion("hola")])
    assert client.complete([]).text == "hola"


def test_a_persistent_failure_is_raised_once_the_retries_run_out():
    client, inner = retrying([HttpError(503)] * 3, max_retries=2)

    with pytest.raises(HttpError):
        client.complete([])
    assert inner.calls == 3


def test_retries_back_off_longer_each_time():
    client, _, waits = retrying_with_recorded_waits([HttpError(503), HttpError(503), Completion("hola")])
    client.complete([])
    assert waits == [1, 2]


def test_an_empty_reply_is_retried_after_the_backoff():
    client, _, waits = retrying_with_recorded_waits([Completion(""), Completion("hola")])
    client.complete([])
    assert waits == [1]


def test_a_rate_limit_is_retried_after_the_wait_the_provider_asks_for():
    client, _, waits = retrying_with_recorded_waits([HttpError(429, headers={"retry-after": "17"}), Completion("hola")])

    assert client.complete([]).text == "hola"
    assert waits == [17]


def test_an_unavailable_service_is_retried_after_the_wait_the_provider_asks_for():
    client, _, waits = retrying_with_recorded_waits([HttpError(503, headers={"retry-after": "11"}), Completion("hola")])
    client.complete([])
    assert waits == [11]


def test_the_retry_after_header_is_found_whatever_its_capitalisation():
    client, _, waits = retrying_with_recorded_waits([HttpError(429, headers={"Retry-After": "17"}), Completion("hola")])
    client.complete([])
    assert waits == [17]


def test_a_requested_wait_shorter_than_the_backoff_waits_for_the_backoff():
    client, _, waits = retrying_with_recorded_waits(
        [HttpError(429, headers={"retry-after": "0.25"}), Completion("hola")]
    )
    client.complete([])
    assert waits == [1]


def test_a_requested_wait_in_milliseconds_takes_precedence_over_one_in_seconds():
    client, _, waits = retrying_with_recorded_waits(
        [HttpError(429, headers={"retry-after-ms": "17250", "retry-after": "18"}), Completion("hola")]
    )
    client.complete([])
    assert waits == [17.25]


def test_a_retry_after_date_is_waited_for():
    retry_date = formatdate(time.time() + 30, usegmt=True)
    client, _, waits = retrying_with_recorded_waits(
        [HttpError(429, headers={"retry-after": retry_date}), Completion("hola")]
    )
    client.complete([])
    assert waits == [pytest.approx(30, abs=2)]


def test_a_retry_after_date_in_the_past_waits_for_the_backoff():
    client, _, waits = retrying_with_recorded_waits(
        [HttpError(429, headers={"retry-after": "Wed, 21 Oct 2015 07:28:00 GMT"}), Completion("hola")]
    )
    client.complete([])
    assert waits == [1]


def test_an_unreadable_retry_after_header_waits_for_the_backoff():
    client, _, waits = retrying_with_recorded_waits(
        [HttpError(429, headers={"retry-after": "soon"}), Completion("hola")]
    )
    client.complete([])
    assert waits == [1]


def test_a_negative_retry_after_header_waits_for_the_backoff():
    client, _, waits = retrying_with_recorded_waits([HttpError(429, headers={"retry-after": "-5"}), Completion("hola")])
    client.complete([])
    assert waits == [1]


def test_a_request_to_wait_more_than_five_minutes_is_not_retried():
    client, inner, waits = retrying_with_recorded_waits(
        [HttpError(429, headers={"retry-after": "301"}), Completion("hola")]
    )

    with pytest.raises(HttpError):
        client.complete([])
    assert inner.calls == 1
    assert waits == []


def test_a_request_to_wait_exactly_five_minutes_is_retried():
    client, _, waits = retrying_with_recorded_waits(
        [HttpError(429, headers={"retry-after": "300"}), Completion("hola")]
    )

    assert client.complete([]).text == "hola"
    assert waits == [300]


def test_an_openrouter_in_flight_budget_error_is_retried_after_the_requested_wait():
    message = (
        "This request would exceed your available credits given your current in-flight requests. "
        "Retry after in-flight requests settle, or add credits."
    )
    client, _, waits = retrying_with_recorded_waits(
        [HttpError(402, message, headers={"retry-after": "7"}), Completion("hola")]
    )

    assert client.complete([]).text == "hola"
    assert waits == [7]


def test_a_payment_error_that_does_not_say_when_to_retry_is_not_retried():
    client, inner, _ = retrying_with_recorded_waits([HttpError(402, "Insufficient credits"), Completion("hola")])

    with pytest.raises(HttpError):
        client.complete([])
    assert inner.calls == 1


def test_the_retrying_client_reports_what_the_wrapped_client_supports():
    inner = ScriptedClient(lambda messages: "hola", logprobs_supported=True, tokens_per_word=2)
    client = RetryingCompletionClient(inner, RetryPolicy(0))

    assert client.supports_logprobs()
    assert client.count_tokens("two words") == 4


def test_the_retrying_client_counts_a_chat_with_the_wrapped_client():
    inner = ScriptedClient(lambda messages: "hola", tokens_per_word=2)
    client = RetryingCompletionClient(inner, RetryPolicy(0))

    assert client.count_message_tokens([{"role": "user", "content": "two words"}]) == 4


class ReplyFramingCounter(TokenCounter):
    """Counts a word as a token, and bills a reply for four tokens around its words."""

    def count_tokens(self, text: str) -> Optional[int]:
        return len(text.split())

    def count_reply_tokens(self, text_tokens: int) -> int:
        return text_tokens + 4


def test_the_retrying_client_frames_a_reply_as_the_wrapped_client_does():
    inner = LiteLLMCompletionClient(
        "gpt-6.1-sol",
        CompletionSettings(0.0, 16, 0, 10),
        litellm=FakeLiteLLMPrices(),
        token_counter=ReplyFramingCounter(),
    )

    assert RetryingCompletionClient(inner, RetryPolicy(0)).count_reply_tokens(100) == 104


class FakeLiteLLM:
    """LiteLLM's module interface, narrowed to what LiteLLMCompletionClient calls."""

    def __init__(self, outcome: object) -> None:
        self._outcome = outcome
        self.calls: List[dict] = []

    def completion(self, **kwargs) -> dict:
        self.calls.append(kwargs)
        if isinstance(self._outcome, Exception):
            raise self._outcome
        assert isinstance(self._outcome, dict)
        return self._outcome

    def completion_cost(self, completion_response) -> float:
        return 0.0


def test_litellm_is_asked_not_to_retry_on_its_own():
    # LiteLLM's retries need tenacity, and when it is missing they replace the provider's error with an import error.
    fake = FakeLiteLLM({"choices": [{"message": {"content": "hola"}}], "usage": {"prompt_tokens": 3}})
    LiteLLMCompletionClient("gpt-4o", CompletionSettings(0.0, 16, 5, 10), litellm=fake).complete([])
    assert fake.calls[0]["num_retries"] == 0


def test_a_provider_error_reaches_the_retry_policy_unchanged():
    fake = FakeLiteLLM(HttpError(429, "rate-limited upstream"))
    client = RetryingCompletionClient(
        LiteLLMCompletionClient("gpt-4o", CompletionSettings(0.0, 16, 1, 10), litellm=fake),
        RetryPolicy(1, delay_seconds=0),
    )

    with pytest.raises(HttpError, match="rate-limited upstream"):
        client.complete([])
    assert len(fake.calls) == 2


def test_importing_litellm_turns_off_its_feedback_banner():
    litellm = pytest.importorskip("litellm")
    LiteLLMCompletionClient("gpt-4o", CompletionSettings(0.0, 16, 0, 10))
    assert litellm.suppress_debug_info is True


def _hola() -> FakeLiteLLM:
    return FakeLiteLLM({"choices": [{"message": {"content": "hola"}}], "usage": {"prompt_tokens": 3}})


def _litellm_client(fake: FakeLiteLLM, model: str = "gpt-4o") -> LiteLLMCompletionClient:
    return LiteLLMCompletionClient(model, CompletionSettings(0.0, 16, 0, 10), litellm=fake)


def _openrouter_client(fake: FakeLiteLLM, litellm_options: Optional[dict] = None) -> OpenRouterCompletionClient:
    settings = CompletionSettings(0.0, 16, 0, 10)
    return OpenRouterCompletionClient("openrouter/anthropic/claude-haiku-5.5", settings, litellm_options, fake)


def _marked_prompt() -> List[dict]:
    system = {"type": "text", "text": "translate", "cache_control": {"type": "ephemeral"}}
    return [{"role": "system", "content": [system]}, {"role": "user", "content": "hello"}]


def test_a_request_to_claude_marks_its_system_message_for_caching():
    fake = _hola()

    _litellm_client(fake, model="anthropic/claude-sonnet-4-5").complete(_prompt())

    assert fake.calls[0]["messages"] == _marked_prompt()


def test_a_request_to_claude_through_openrouter_marks_its_system_message_for_caching():
    fake = _hola()

    _openrouter_client(fake).complete(_prompt())

    assert fake.calls[0]["messages"] == _marked_prompt()


def test_a_request_to_another_model_sends_its_system_message_as_it_is():
    fake = _hola()

    _litellm_client(fake).complete(_prompt())

    assert fake.calls[0]["messages"] == _prompt()


def test_a_retried_request_to_claude_is_marked_like_the_first():
    fake = FakeLiteLLM({"choices": [{"message": {"content": ""}}], "usage": {"prompt_tokens": 3}})
    client = RetryingCompletionClient(
        _litellm_client(fake, model="anthropic/claude-sonnet-4-5"), RetryPolicy(1, delay_seconds=0)
    )

    client.complete(_prompt())

    assert [call["messages"] for call in fake.calls] == [_marked_prompt(), _marked_prompt()]


def _openrouter_sessions(*requests: List[Dict[str, str]], litellm_options: Optional[dict] = None) -> List[object]:
    fake = _hola()
    client = _openrouter_client(fake, litellm_options)
    for messages in requests:
        client.complete(messages)
    return [call.get("session_id") for call in fake.calls]


def test_requests_through_openrouter_that_share_a_system_message_share_a_session():
    other_verse = [{"role": "system", "content": "translate"}, {"role": "user", "content": "goodbye"}]
    first, second = _openrouter_sessions(_prompt(), other_verse)
    assert first is not None and first == second


def test_requests_through_openrouter_with_different_system_messages_have_different_sessions():
    other_instructions = [{"role": "system", "content": "back-translate"}, {"role": "user", "content": "hello"}]
    first, second = _openrouter_sessions(_prompt(), other_instructions)
    assert first != second


def test_a_session_configured_for_openrouter_is_kept():
    assert _openrouter_sessions(_prompt(), litellm_options={"session_id": "mine"}) == ["mine"]


def test_a_request_through_openrouter_without_a_system_message_has_no_session():
    assert _openrouter_sessions([{"role": "user", "content": "hello"}]) == [None]


def test_the_client_factory_sends_a_request_through_openrouter_in_a_session(tmp_path: Path):
    fake = _hola()
    factory = LiteLLMCompletionClientFactory(CountingModelList(), fake)

    factory.create(make_config(tmp_path, model="openrouter/anthropic/claude-haiku-5.5")).complete(_prompt())

    assert fake.calls[0]["session_id"] is not None


def test_the_client_factory_sends_a_request_to_another_provider_without_a_session(tmp_path: Path):
    fake = _hola()
    factory = LiteLLMCompletionClientFactory(CountingModelList(), fake)

    factory.create(make_config(tmp_path, model="anthropic/claude-sonnet-4-5")).complete(_prompt())

    assert "session_id" not in fake.calls[0]


class WordTokenizer(ModelTokenizer):
    def _load(self) -> object:
        return None

    def _count_with(self, tokenizer: object, text: str) -> int:
        return len(text.split())


def test_the_client_factory_counts_tokens_as_the_models_family_is_billed(tmp_path: Path):
    fake = _hola()
    catalog = HostedModelProfileCatalog(fake, WordTokenizer(), WordTokenizer())
    factory = LiteLLMCompletionClientFactory(CountingModelList(), fake, catalog)

    client = factory.create(make_config(tmp_path, model="openrouter/openai/gpt-6.1-sol"))

    # Two words, framed in OpenAI's harmony format.
    assert client.count_message_tokens(_prompt()) == 2 + 4 * 2 + 2
    assert client.count_reply_tokens(100) == 104


def test_the_client_factory_counts_a_model_no_family_claims_with_litellm(tmp_path: Path):
    fake = FakeLiteLLMPrices(prompt_tokens=1000)
    catalog = HostedModelProfileCatalog(fake, WordTokenizer(), WordTokenizer())
    factory = LiteLLMCompletionClientFactory(CountingModelList(), fake, catalog)

    client = factory.create(make_config(tmp_path, model="anthropic/claude-sonnet-4-5"))

    assert client.count_message_tokens(_prompt()) == 1000


def test_a_request_to_a_provider_other_than_openrouter_has_no_session():
    fake = _hola()

    _litellm_client(fake, model="anthropic/claude-sonnet-4-5").complete(_prompt())

    assert "session_id" not in fake.calls[0]


# --- saved replies -------------------------------------------------------------------------


def reply(text: str) -> Completion:
    return Completion(text, usage=unpriced())


def save_reply(saved: SavedReplies, key: str, completion: Completion) -> None:
    occurrence, _ = saved.claim(key)
    saved.save(key, occurrence, completion)


def test_a_saved_reply_comes_back_whole_in_a_later_run(tmp_path: Path):
    saved = SavedReplies(tmp_path / "replies.jsonl")
    original = Completion("hola", [TokenLogprob("hola", -0.5)], priced(10, 2, 0.003))
    with saved.session():
        save_reply(saved, "request", original)

    resumed = SavedReplies(tmp_path / "replies.jsonl")
    with resumed.session():
        assert resumed.claim("request")[1] == original


def test_a_saved_reply_comes_back_in_a_later_session_of_the_same_run(tmp_path: Path):
    saved = SavedReplies(tmp_path / "replies.jsonl")
    with saved.session():
        save_reply(saved, "request", Completion("hola"))

    with saved.session():
        assert saved.claim("request")[1] == Completion("hola")


def test_a_reply_with_a_unicode_line_separator_comes_back_whole(tmp_path: Path):
    saved = SavedReplies(tmp_path / "replies.jsonl")
    with saved.session():
        save_reply(saved, "request", reply("one\u2028two\u0085three"))

    resumed = SavedReplies(tmp_path / "replies.jsonl")
    with resumed.session():
        assert resumed.claim("request")[1] == reply("one\u2028two\u0085three")


def test_identical_requests_in_one_session_are_told_apart(tmp_path: Path):
    saved = SavedReplies(tmp_path / "replies.jsonl")
    with saved.session():
        save_reply(saved, "request", reply("first"))
        save_reply(saved, "request", reply("second"))

    resumed = SavedReplies(tmp_path / "replies.jsonl")
    with resumed.session():
        assert [resumed.claim("request")[1] for _ in range(3)] == [reply("first"), reply("second"), None]


def test_nothing_is_saved_outside_a_session(tmp_path: Path):
    saved = SavedReplies(tmp_path / "replies.jsonl")
    save_reply(saved, "request", Completion("hola"))

    assert not (tmp_path / "replies.jsonl").exists()
    with saved.session():
        assert saved.claim("request")[1] is None


def test_a_partly_written_last_line_does_not_spoil_the_next_reply(tmp_path: Path):
    path = tmp_path / "replies.jsonl"
    saved = SavedReplies(path)
    with saved.session():
        save_reply(saved, "kept", reply("hola"))
    with path.open("a", encoding="utf-8") as file:
        file.write('{"key": "interrupted", "occ')

    with saved.session():
        save_reply(saved, "after", reply("adios"))

    resumed = SavedReplies(path)
    with resumed.session():
        assert resumed.claim("kept")[1] == reply("hola")
        assert resumed.claim("interrupted")[1] is None
        assert resumed.claim("after")[1] == reply("adios")


def test_a_last_line_cut_inside_a_character_does_not_spoil_the_earlier_replies(tmp_path: Path):
    path = tmp_path / "replies.jsonl"
    saved = SavedReplies(path)
    with saved.session():
        save_reply(saved, "kept", reply("ŋa'a"))
    with path.open("ab") as file:
        file.write('{"key": "interrupted", "text": "ŋ'.encode("utf-8")[:-1])

    resumed = SavedReplies(path)
    with resumed.session():
        assert resumed.claim("kept")[1] == reply("ŋa'a")


def test_a_failed_run_resumes_without_repeating_the_finished_requests(tmp_path: Path):
    calls: List[List[Dict[str, str]]] = []

    def fail_on_the_third(messages: List[Dict[str, str]]) -> str:
        calls.append(messages)
        if len(calls) == 3:
            raise RuntimeError("provider unavailable")
        return f"reply {len(calls)}"

    model, _ = make_model(tmp_path, fail_on_the_third, infer={"concurrency": 1})
    with pytest.raises(RuntimeError):
        list(model.translate(["one", "two", "three", "four"], "en", "es"))

    resumed, client = make_model(tmp_path, lambda messages: "fresh", infer={"concurrency": 1})
    groups = list(resumed.translate(["one", "two", "three", "four"], "en", "es"))

    assert translations_of(groups) == ["reply 1", "reply 2", "fresh", "fresh"]
    assert len(client.calls) == 2


def test_a_failed_run_says_that_rerunning_resumes(tmp_path: Path, caplog):
    def unavailable(messages: List[Dict[str, str]]) -> str:
        raise RuntimeError("provider unavailable")

    model, _ = make_model(tmp_path, unavailable, infer={"concurrency": 1})
    with caplog.at_level("ERROR"), pytest.raises(RuntimeError):
        list(model.translate(["one"], "en", "es"))

    assert "rerunning resumes" in caplog.text


def test_each_draft_of_a_segment_resumes_with_its_own_reply(tmp_path: Path):
    replies = iter(["draft a", "draft b", "draft c"])
    infer = {"num_drafts": 3, "temperature": 0.8, "concurrency": 1}
    model, _ = make_model(tmp_path, lambda messages: next(replies), infer=dict(infer))
    list(model.translate(["one"], "en", "es", produce_multiple_translations=True))

    resumed, client = make_model(tmp_path, lambda messages: "fresh", infer=dict(infer))
    group = list(resumed.translate(["one"], "en", "es", produce_multiple_translations=True))[0]

    assert sorted(translation.get_translation() for translation in group) == ["draft a", "draft b", "draft c"]
    assert client.calls == []


def test_an_empty_reply_is_asked_for_again_when_resuming(tmp_path: Path):
    model, _ = make_model(tmp_path, lambda messages: "", infer={"concurrency": 1})
    list(model.translate(["one"], "en", "es"))

    resumed, client = make_model(tmp_path, lambda messages: "hola", infer={"concurrency": 1})
    assert translations_of(list(resumed.translate(["one"], "en", "es"))) == ["hola"]
    assert len(client.calls) == 1


def test_a_reply_that_cleans_to_nothing_is_asked_for_again_when_resuming(tmp_path: Path):
    model, _ = make_model(tmp_path, lambda messages: "Spanish:", infer={"concurrency": 1})
    assert translations_of(list(model.translate(["one"], "en", "es"))) == [""]

    resumed, client = make_model(tmp_path, lambda messages: "hola", infer={"concurrency": 1})
    assert translations_of(list(resumed.translate(["one"], "en", "es"))) == ["hola"]
    assert len(client.calls) == 1


def test_a_batch_reply_with_a_blank_entry_is_recovered_by_splitting(tmp_path: Path):
    def blank_second(messages: List[Dict[str, str]]) -> str:
        return "hola" if echo_translations(messages) == "translated" else "1. uno\n2."

    model, _ = make_model(tmp_path, blank_second, infer={"infer_batch_size": 2, "concurrency": 1})
    assert translations_of(model.translate(["one", "two"], "en", "es")) == ["hola", "hola"]


def test_a_saved_reply_the_caller_cannot_use_is_asked_for_again(tmp_path: Path):
    path = tmp_path / "replies.jsonl"
    first = ReplyReusingClient(SavedReplies(path), "settings")
    with first.session():
        first.complete(ScriptedClient(lambda messages: "Spanish:"), [], False, NonEmptyReplyCheck())

    resumed = ReplyReusingClient(SavedReplies(path), "settings")
    client = ScriptedClient(lambda messages: "hola")
    with resumed.session():
        reply_check = SingleReplyCheck(SingleReplyReader(TranslationLabelRemover("Spanish"), TargetLanguageProfile([])))
        assert resumed.complete(client, [], False, reply_check).text == "hola"
    assert len(client.calls) == 1


def test_a_saved_reply_is_not_reused_under_different_settings(tmp_path: Path):
    model, _ = make_model(tmp_path, lambda messages: "cool", infer={"concurrency": 1, "temperature": 0.2})
    list(model.translate(["one"], "en", "es"))

    warmer, _ = make_model(tmp_path, lambda messages: "warm", infer={"concurrency": 1, "temperature": 0.9})
    assert translations_of(list(warmer.translate(["one"], "en", "es"))) == ["warm"]


def test_saved_replies_are_neither_kept_nor_reused_when_reuse_is_off(tmp_path: Path):
    infer = {"concurrency": 1, "reuse_saved_replies": False}
    model, _ = make_model(tmp_path, lambda messages: "first", infer=dict(infer))
    list(model.translate(["one"], "en", "es"))

    again, _ = make_model(tmp_path, lambda messages: "second", infer=dict(infer))
    assert translations_of(list(again.translate(["one"], "en", "es"))) == ["second"]
    assert list(tmp_path.glob("*.jsonl")) == []


def test_forcing_inference_sends_every_request_again(tmp_path: Path):
    model, _ = make_model(tmp_path, lambda messages: "first", infer={"concurrency": 1})
    list(model.translate(["one"], "en", "es"))

    forced, client = make_model(tmp_path, lambda messages: "second", infer={"concurrency": 1})
    forced.discard_saved_inference()
    assert translations_of(list(forced.translate(["one"], "en", "es"))) == ["second"]
    assert len(client.calls) == 1


def test_forcing_inference_again_in_the_same_run_keeps_the_replies_it_has_made(tmp_path: Path):
    model, client = make_model(tmp_path, lambda messages: "fresh", infer={"concurrency": 1})
    model.discard_saved_inference()
    list(model.translate(["one"], "en", "es"))

    model.discard_saved_inference()
    list(model.translate(["one"], "en", "es"))
    assert len(client.calls) == 1


def test_a_forced_run_that_failed_resumes_from_its_own_replies(tmp_path: Path):
    model, _ = make_model(tmp_path, lambda messages: "old", infer={"concurrency": 1})
    list(model.translate(["one", "two"], "en", "es"))

    def fail_on_two(messages: List[Dict[str, str]]) -> str:
        if "two" in messages[-1]["content"]:
            raise RuntimeError("provider unavailable")
        return "new"

    forced, _ = make_model(tmp_path, fail_on_two, infer={"concurrency": 1})
    forced.discard_saved_inference()
    with pytest.raises(RuntimeError):
        list(forced.translate(["one", "two"], "en", "es"))

    resumed, _ = make_model(tmp_path, lambda messages: "newer", infer={"concurrency": 1})
    assert translations_of(list(resumed.translate(["one", "two"], "en", "es"))) == ["new", "newer"]


def test_forcing_inference_still_copies_what_the_corpus_translates(tmp_path: Path):
    model, client = make_model(tmp_path, lambda messages: "hola", infer={"concurrency": 1})
    model.discard_saved_inference()
    assert translations_of(model.translate(["let there be light"], "en", "es")) == ["sea la luz"]
    assert client.calls == []


def test_forcing_inference_without_saved_replies_does_nothing(tmp_path: Path):
    model, _ = make_model(tmp_path, lambda messages: "hola", infer={"reuse_saved_replies": False})
    model.discard_saved_inference()
    assert translations_of(model.translate(["one"], "en", "es")) == ["hola"]


def test_test_predictions_are_complete_when_only_blank_sources_have_blank_translations(tmp_path: Path):
    (tmp_path / "test.src.txt").write_text("one\n\nthree\n", encoding="utf-8")
    (tmp_path / "predictions.txt").write_text("uno\n\ntres\n", encoding="utf-8")
    model, _ = make_model(tmp_path, lambda messages: "hola")

    assert model.has_completed_translation(tmp_path / "test.src.txt", tmp_path / "predictions.txt")


def test_test_predictions_are_incomplete_while_a_source_has_a_blank_translation(tmp_path: Path):
    (tmp_path / "test.src.txt").write_text("one\n\nthree\n", encoding="utf-8")
    (tmp_path / "predictions.txt").write_text("uno\ndos\n\n", encoding="utf-8")
    model, _ = make_model(tmp_path, lambda messages: "hola")

    assert not model.has_completed_translation(tmp_path / "test.src.txt", tmp_path / "predictions.txt")


def test_test_predictions_are_incomplete_when_they_have_fewer_lines_than_the_source(tmp_path: Path):
    (tmp_path / "test.src.txt").write_text("one\n\nthree\n", encoding="utf-8")
    (tmp_path / "predictions.txt").write_text("uno\n", encoding="utf-8")
    model, _ = make_model(tmp_path, lambda messages: "hola")

    assert not model.has_completed_translation(tmp_path / "test.src.txt", tmp_path / "predictions.txt")


def test_missing_test_predictions_are_unfinished(tmp_path: Path):
    (tmp_path / "test.src.txt").write_text("one\n", encoding="utf-8")
    model, _ = make_model(tmp_path, lambda messages: "hola")
    assert not model.has_completed_translation(tmp_path / "test.src.txt", tmp_path / "predictions.txt")


# --- read-only saved replies ---------------------------------------------------------------


def test_read_only_saved_replies_find_a_reply_an_earlier_run_saved(tmp_path: Path):
    saved = SavedReplies(tmp_path / "replies.jsonl")
    with saved.session():
        save_reply(saved, "request", reply("hola"))

    read_only = ReadOnlySavedReplies(tmp_path / "replies.jsonl")
    with read_only.session():
        assert read_only.claim("request")[1] == reply("hola")


def test_read_only_saved_replies_save_nothing(tmp_path: Path):
    read_only = ReadOnlySavedReplies(tmp_path / "replies.jsonl")
    with read_only.session():
        save_reply(read_only, "request", Completion("hola"))
        assert read_only.claim("request")[1] is None

    assert not (tmp_path / "replies.jsonl").exists()


def test_read_only_saved_replies_leave_a_partly_written_last_line_alone(tmp_path: Path):
    saved = SavedReplies(tmp_path / "replies.jsonl")
    with saved.session():
        save_reply(saved, "request", Completion("hola"))
    with (tmp_path / "replies.jsonl").open("a", encoding="utf-8") as file:
        file.write('{"key": "cut sh')
    before = (tmp_path / "replies.jsonl").read_bytes()

    read_only = ReadOnlySavedReplies(tmp_path / "replies.jsonl")
    with read_only.session():
        read_only.claim("request")

    assert (tmp_path / "replies.jsonl").read_bytes() == before


def test_read_only_saved_replies_forget_but_keep_the_file_when_discarded(tmp_path: Path):
    saved = SavedReplies(tmp_path / "replies.jsonl")
    with saved.session():
        save_reply(saved, "request", Completion("hola"))

    read_only = ReadOnlySavedReplies(tmp_path / "replies.jsonl")
    read_only.discard()
    with read_only.session():
        assert read_only.claim("request")[1] is None
    assert (tmp_path / "replies.jsonl").is_file()


# --- estimating with LiteLLM ------------------------------------------------------------------


class FakeLiteLLMPrices:
    """LiteLLM's token counting and price list, for a model it prices per token, or for one it does not know."""

    def __init__(
        self, model_info: Optional[dict] = None, supports_reasoning: bool = False, prompt_tokens: int = 1000
    ) -> None:
        self._model_info = model_info
        self._supports_reasoning = supports_reasoning
        self._prompt_tokens = prompt_tokens
        self.counted: List[List[Dict[str, str]]] = []

    def token_counter(self, model: str, messages: List[Dict[str, str]]) -> int:
        self.counted.append(messages)
        return self._prompt_tokens

    def get_model_info(self, model: str) -> dict:
        if self._model_info is None:
            raise Exception("This model isn't mapped yet.")
        return self._model_info

    def cost_per_token(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cache_read_input_tokens: int = 0,
        cache_creation_input_tokens: int = 0,
    ) -> Tuple[float, float]:
        info = self.get_model_info(model)
        # Like LiteLLM, a model with no cache price has its cached or written tokens billed at nothing.
        read_price = info.get("cache_read_input_token_cost") or 0.0
        write_price = info.get("cache_creation_input_token_cost") or 0.0
        plain_tokens = prompt_tokens - cache_read_input_tokens - cache_creation_input_tokens
        prompt_cost = (
            plain_tokens * info["input_cost_per_token"]
            + cache_read_input_tokens * read_price
            + cache_creation_input_tokens * write_price
        )
        return prompt_cost, completion_tokens * info["output_cost_per_token"]

    def supports_reasoning(self, model: str) -> bool:
        return self._supports_reasoning


def _priced_litellm(cache_price: Optional[float] = 0.0001, supports_reasoning: bool = False) -> FakeLiteLLMPrices:
    info = {"input_cost_per_token": 0.001, "output_cost_per_token": 0.002}
    if cache_price is not None:
        info["cache_read_input_token_cost"] = cache_price
    return FakeLiteLLMPrices(info, supports_reasoning)


def _cost_estimator(
    exp_dir: Path,
    model: str = "gpt-4o",
    litellm: object = None,
    model_list: Optional[OpenRouterModelList] = None,
    litellm_options: Optional[dict] = None,
) -> RequestCostEstimator:
    factory = LiteLLMCompletionClientFactory(
        model_list if model_list is not None else CountingModelList(),
        _priced_litellm() if litellm is None else litellm,
    )
    config = make_config(
        exp_dir, model=model, params={"litellm": litellm_options or {}}, infer={"max_new_tokens": 4096}
    )
    return factory.create_cost_estimator(config)


def _estimate(
    cost_estimator: RequestCostEstimator,
    cache_status: SharedSystemMessageCacheStatus = SharedSystemMessageCacheStatus(0, already_cached=False),
    prompt_tokens: int = 1000,
) -> RequestEstimate:
    return cost_estimator.estimate(prompt_tokens, 100, cache_status)


def _prompt() -> List[Dict[str, str]]:
    return [{"role": "system", "content": "translate"}, {"role": "user", "content": "hello"}]


def test_an_estimate_adds_the_prompt_and_completion_prices(tmp_path: Path):
    estimate = _estimate(_cost_estimator(tmp_path))
    assert estimate.usage.describe() == "1 requests, 1,000 prompt + 100 completion tokens, $1.2000"


def test_an_estimate_bills_cached_prompt_tokens_at_the_cache_price(tmp_path: Path):
    estimate = _estimate(
        _cost_estimator(tmp_path), SharedSystemMessageCacheStatus(1600, already_cached=True), prompt_tokens=2000
    )
    assert estimate.usage_if_cached.describe_cost() == "$0.7600"


def test_an_estimate_for_a_model_without_a_cache_price_saves_nothing_by_caching(tmp_path: Path):
    cost_estimator = _cost_estimator(tmp_path, litellm=_priced_litellm(cache_price=None))

    estimate = _estimate(cost_estimator, SharedSystemMessageCacheStatus(1600, already_cached=True), prompt_tokens=2000)

    assert estimate.usage.describe() == "1 requests, 2,000 prompt + 100 completion tokens, $2.2000"
    assert not estimate.usage_if_cached.costs_less_than(estimate.usage)


def test_an_estimate_is_unpriced_for_a_model_litellm_has_no_price_for(tmp_path: Path):
    estimate = _estimate(_cost_estimator(tmp_path, litellm=FakeLiteLLMPrices()))
    assert estimate.usage.describe().endswith("; cost unavailable (no pricing for this model)")


def test_the_client_factory_estimates_a_pro_models_requests_as_drafts_and_a_judge(tmp_path: Path):
    estimate = _estimate(_cost_estimator(tmp_path, model="openai/gpt-6.2-sol-pro"))

    assert estimate.usage.describe().startswith("1 requests, 4,805 prompt + 215 completion tokens")


@pytest.mark.slow
def test_the_client_factory_counts_gpt_6_chats_as_openrouter_billed_them(tmp_path: Path):
    # Prompt tokens OpenRouter billed GPT-6.2 Sol on 2026-12-14.
    system = {"role": "system", "content": "You are a careful Bible translator."}
    user = {"role": "user", "content": "Reply with OK."}
    reply = {"role": "assistant", "content": "OK"}
    correction = [system, user, reply, {"role": "user", "content": "Reply with OK again."}]
    chats = [[user], [system, user], correction]
    factory = LiteLLMCompletionClientFactory(CountingModelList(), LiteLLMLoader().load())

    client = factory.create(make_config(tmp_path, model="openrouter/openai/gpt-6.2-sol"))

    assert [client.count_message_tokens(chat) for chat in chats] == [10, 21, 37]


def test_a_litellm_client_counts_the_tokens_of_the_whole_chat():
    fake = _priced_litellm()
    client = LiteLLMCompletionClient("gpt-4o", CompletionSettings(0.0, 16, 0, 10), litellm=fake)

    assert client.count_message_tokens(_prompt()) == 1000
    assert fake.counted == [_prompt()]


def test_a_litellm_client_that_cannot_count_a_text_warns_and_counts_nothing(caplog):
    client = LiteLLMCompletionClient("gpt-4o", CompletionSettings(0.0, 16, 0, 10), litellm=UncountingLiteLLM())

    with caplog.at_level("WARNING"):
        assert client.count_tokens("hello") is None

    assert "Could not count tokens for 'gpt-4o'" in caplog.text


def test_a_litellm_client_that_cannot_count_a_chat_warns_and_counts_nothing(caplog):
    client = LiteLLMCompletionClient("gpt-4o", CompletionSettings(0.0, 16, 0, 10), litellm=UncountingLiteLLM())

    with caplog.at_level("WARNING"):
        assert client.count_message_tokens(_prompt()) is None

    assert "Could not count tokens for 'gpt-4o'" in caplog.text


def test_looking_up_a_chatgpt_subscription_model_would_sign_in():
    with pytest.raises(RuntimeError, match="signs in to an account through its 'chatgpt' provider"):
        LiteLLMModelName("chatgpt/gpt-5").ensure_lookups_need_no_sign_in()


def test_looking_up_a_github_copilot_model_would_sign_in():
    with pytest.raises(RuntimeError, match="signs in to an account through its 'github_copilot' provider"):
        LiteLLMModelName("github_copilot/gpt-4o").ensure_lookups_need_no_sign_in()


def test_a_sign_in_provider_inside_an_openrouter_model_name_is_pointed_out_as_a_naming_mistake():
    with pytest.raises(RuntimeError, match="the part of its name after 'openrouter/' must be openrouter's own name"):
        LiteLLMModelName("openrouter/chatgpt/gpt-6.1-sol").ensure_lookups_need_no_sign_in()


def test_looking_up_an_openrouter_model_needs_no_sign_in():
    LiteLLMModelName("openrouter/openai/gpt-6.1-sol").ensure_lookups_need_no_sign_in()


def test_looking_up_a_model_merely_named_after_chatgpt_needs_no_sign_in():
    LiteLLMModelName("openai/chatgpt-4o-latest").ensure_lookups_need_no_sign_in()


def test_the_client_factory_refuses_to_bill_a_model_it_would_sign_in_to_look_up(tmp_path: Path):
    fake = _priced_litellm()

    with pytest.raises(RuntimeError, match="signs in to an account"):
        _cost_estimator(tmp_path, "chatgpt/gpt-5", fake)

    assert fake.counted == []


# --- estimating with OpenRouter's prices ------------------------------------------------------


class CountingModelList(OpenRouterModelList):
    """Lists any given models after one billed per million tokens at $2.50 uncached, $0.10 cached and $10 completion."""

    def __init__(self, *others: dict) -> None:
        super().__init__()
        self.fetches = 0
        self._others = list(others)

    def fetch(self) -> List[dict]:
        self.fetches += 1
        pricing = {
            "prompt": "0.000002",
            "completion": "0.00001",
            "input_cache_read": "0.0000001",
            "input_cache_write": "0.0000025",
        }
        return [{"id": "mistralai/mistral-large", "pricing": pricing}, *self._others]


def _openrouter_cost_estimator(
    exp_dir: Path, model_list: OpenRouterModelList, model: str = "openrouter/mistralai/mistral-large"
) -> RequestCostEstimator:
    return _cost_estimator(exp_dir, model, FakeLiteLLMPrices(), model_list)


def test_an_openrouter_model_is_estimated_at_the_price_openrouter_lists(tmp_path: Path):
    estimate = _estimate(_openrouter_cost_estimator(tmp_path, CountingModelList()))
    assert estimate.usage.describe() == "1 requests, 1,000 prompt + 100 completion tokens, $0.0035"


def test_an_openrouter_estimate_bills_cached_prompt_tokens_at_openrouters_cache_read_price(tmp_path: Path):
    cost_estimator = _openrouter_cost_estimator(tmp_path, CountingModelList())

    estimate = _estimate(cost_estimator, SharedSystemMessageCacheStatus(1600, already_cached=True), prompt_tokens=2000)

    # 400 prompt tokens at the $2.50 write price, 1,600 at the $0.10 read price and 100 at $10 per million.
    assert estimate.usage_if_cached.describe_cost() == "$0.0022"


def test_openrouters_model_list_is_fetched_once_for_all_of_a_dry_runs_requests(tmp_path: Path):
    model_list = CountingModelList()
    cost_estimator = _openrouter_cost_estimator(tmp_path, model_list)

    _estimate(cost_estimator)
    _estimate(cost_estimator)

    assert model_list.fetches == 1


def test_a_model_openrouter_does_not_list_is_estimated_without_a_cost(tmp_path: Path):
    cost_estimator = _openrouter_cost_estimator(tmp_path, CountingModelList(), "openrouter/mistralai/mistral-huge")
    assert _estimate(cost_estimator).usage.describe().endswith("; cost unavailable (no pricing for this model)")


def test_a_model_openrouter_does_not_list_is_looked_up_once_for_all_of_a_dry_runs_requests(tmp_path: Path):
    model_list = CountingModelList()
    cost_estimator = _openrouter_cost_estimator(tmp_path, model_list, "openrouter/mistralai/mistral-huge")

    _estimate(cost_estimator)
    _estimate(cost_estimator)

    assert model_list.fetches == 1


def test_sending_a_request_to_openrouter_fetches_no_prices(tmp_path: Path):
    model_list = CountingModelList()
    fake = FakeLiteLLM({"choices": [{"message": {"content": "hola"}}], "usage": {"prompt_tokens": 3}})
    factory = LiteLLMCompletionClientFactory(model_list, fake)

    factory.create(make_config(tmp_path, model="openrouter/mistralai/mistral-large")).complete([])

    assert model_list.fetches == 0


def test_the_client_factory_prices_other_models_with_litellm_without_fetching_openrouters_list(tmp_path: Path):
    model_list = CountingModelList()

    estimate = _estimate(_cost_estimator(tmp_path, model_list=model_list))

    assert estimate.usage.describe() == "1 requests, 1,000 prompt + 100 completion tokens, $1.2000"
    assert model_list.fetches == 0


def _claude_listing() -> dict:
    """A Claude model billed per million tokens at $1 prompt, $1.25 cache write, $0.10 cache read and $5 completion."""
    pricing = {
        "prompt": "0.000001",
        "completion": "0.000005",
        "input_cache_read": "0.0000001",
        "input_cache_write": "0.00000125",
    }
    return {"id": "anthropic/claude-haiku-5.5", "pricing": pricing}


def _openrouter_claude_estimate(exp_dir: Path, cache_status: SharedSystemMessageCacheStatus) -> str:
    model_list = CountingModelList(_claude_listing())
    cost_estimator = _openrouter_cost_estimator(exp_dir, model_list, "openrouter/anthropic/claude-haiku-5.5")
    return _estimate(cost_estimator, cache_status).usage.describe()


def test_an_openrouter_claude_estimate_bills_a_system_message_not_yet_cached_at_the_cache_write_price(tmp_path: Path):
    # 200 prompt tokens at $1, 800 written to the cache at $1.25 and 100 completion tokens at $5 per million.
    described = _openrouter_claude_estimate(tmp_path, SharedSystemMessageCacheStatus(800, already_cached=False))
    assert described == "1 requests, 1,000 prompt + 100 completion tokens, $0.0017"


def test_an_openrouter_claude_estimate_bills_a_cached_system_message_at_the_cache_read_price(tmp_path: Path):
    # 200 prompt tokens at $1, 800 read from the cache at $0.10 and 100 completion tokens at $5 per million.
    described = _openrouter_claude_estimate(tmp_path, SharedSystemMessageCacheStatus(800, already_cached=True))
    assert described == "1 requests, 1,000 prompt + 100 completion tokens, $0.0008"


def test_an_openrouter_claude_estimate_bills_a_system_message_too_short_to_cache_at_the_prompt_price(tmp_path: Path):
    described = _openrouter_claude_estimate(tmp_path, SharedSystemMessageCacheStatus(400, already_cached=True))
    assert described == "1 requests, 1,000 prompt + 100 completion tokens, $0.0015"


def test_a_claude_estimate_through_litellm_bills_a_system_message_not_yet_cached_at_litellms_cache_write_price(
    tmp_path: Path,
):
    info = {
        "input_cost_per_token": 0.001,
        "output_cost_per_token": 0.002,
        "cache_read_input_token_cost": 0.0001,
        "cache_creation_input_token_cost": 0.00125,
    }
    cost_estimator = _cost_estimator(tmp_path, "anthropic/claude-sonnet-5-5", FakeLiteLLMPrices(info))

    estimate = _estimate(cost_estimator, SharedSystemMessageCacheStatus(800, already_cached=False))

    # 200 prompt tokens at 0.001, 800 written to the cache at 0.00125 and 100 completion tokens at 0.002.
    assert estimate.usage.describe() == "1 requests, 1,000 prompt + 100 completion tokens, $1.4000"


def _listed(model_id: str, *supported_parameters: str) -> dict:
    pricing = {"prompt": "0.000001", "completion": "0.000001"}
    return {"id": model_id, "pricing": pricing, "supported_parameters": list(supported_parameters)}


def _openrouter_reasoning_tokens(
    exp_dir: Path, model: str, model_list: OpenRouterModelList, litellm: object = None
) -> int:
    cost_estimator = _cost_estimator(exp_dir, model, FakeLiteLLMPrices() if litellm is None else litellm, model_list)
    return _estimate(cost_estimator).reasoning_tokens


def test_a_gpt_model_openrouter_lists_as_reasoning_reasons_at_the_measured_rate_without_reasoning_settings(
    tmp_path: Path,
):
    model_list = CountingModelList(_listed("openai/gpt-5", "max_tokens", "reasoning"))
    assert _openrouter_reasoning_tokens(tmp_path, "openrouter/openai/gpt-5", model_list) == 54


def test_a_gpt_model_openrouter_lists_as_not_reasoning_has_no_reasoning_to_estimate(tmp_path: Path, caplog):
    model_list = CountingModelList(_listed("openai/gpt-4o", "max_tokens", "temperature"))

    with caplog.at_level("INFO"):
        tokens = _openrouter_reasoning_tokens(tmp_path, "openrouter/openai/gpt-4o", model_list)

    assert tokens == 0
    assert "reason" not in caplog.text


def test_reasoning_is_left_out_with_a_warning_for_another_model_openrouter_lists_as_reasoning(tmp_path: Path, caplog):
    model_list = CountingModelList(_listed("mistralai/magistral-medium", "reasoning"))

    with caplog.at_level("WARNING"):
        tokens = _openrouter_reasoning_tokens(tmp_path, "openrouter/mistralai/magistral-medium", model_list)

    assert tokens == 0
    assert "leaves out" in caplog.text


def test_litellm_says_whether_a_model_openrouter_does_not_list_can_reason(tmp_path: Path, caplog):
    with caplog.at_level("WARNING"):
        _openrouter_reasoning_tokens(
            tmp_path,
            "openrouter/mistralai/mistral-huge",
            CountingModelList(),
            FakeLiteLLMPrices(supports_reasoning=True),
        )

    assert "leaves out" in caplog.text


def _warns_that_reasoning_is_left_out(cost_estimator: RequestCostEstimator, caplog) -> bool:
    with caplog.at_level("WARNING"):
        _estimate(cost_estimator)
    return "leaves out" in caplog.text


def test_reasoning_is_left_out_with_a_warning_for_a_model_that_litellm_says_supports_it(tmp_path: Path, caplog):
    cost_estimator = _cost_estimator(tmp_path, "mistral/magistral-medium", _priced_litellm(supports_reasoning=True))
    assert _warns_that_reasoning_is_left_out(cost_estimator, caplog)


def test_reasoning_is_left_out_with_a_warning_for_a_model_asked_to_reason_by_its_litellm_params(tmp_path: Path, caplog):
    cost_estimator = _cost_estimator(
        tmp_path, "mistral/magistral-medium", litellm_options={"reasoning": {"effort": "minimal"}}
    )
    assert _warns_that_reasoning_is_left_out(cost_estimator, caplog)


def test_there_is_no_reasoning_to_leave_out_for_a_model_that_neither_supports_nor_is_asked_to_reason(
    tmp_path: Path, caplog
):
    assert not _warns_that_reasoning_is_left_out(_cost_estimator(tmp_path), caplog)


class UncountingLiteLLM:
    """LiteLLM failing to count a model's tokens."""

    def token_counter(self, model: str, **request) -> int:
        raise ValueError("no tokenizer")


def test_estimating_fails_for_a_model_litellm_cannot_count():
    client = LiteLLMCompletionClient("made-up", CompletionSettings(0.0, 16, 0, 10), litellm=UncountingLiteLLM())
    estimator = UsageEstimator(client, LengthRatio([], client), RequestCostEstimator.of_unknown_model(), 1)

    with pytest.raises(RuntimeError, match="could not be counted"):
        estimator.estimate(_prompt(), ["hello"])


class UnrecognizingLiteLLM(FakeLiteLLMPrices):
    """LiteLLM failing to look up a model it does not recognize, though it can still count the model's tokens."""

    def supports_reasoning(self, model: str) -> bool:
        raise ValueError("unrecognized model")


def test_a_model_litellm_cannot_look_up_has_no_reasoning_to_leave_out(tmp_path: Path, caplog):
    assert not _warns_that_reasoning_is_left_out(_cost_estimator(tmp_path, "made-up", UnrecognizingLiteLLM()), caplog)


class FakeLiteLLMReasoning(FakeLiteLLMPrices):
    """LiteLLM translating reasoning settings into the parameters it would send, or failing to."""

    def __init__(self, optional_params: Optional[dict] = None, supports_reasoning: bool = False) -> None:
        super().__init__(supports_reasoning=supports_reasoning)
        self._optional_params = optional_params
        self.translated: List[dict] = []

    def get_llm_provider(self, model: str) -> Tuple[str, str, None, None]:
        provider, _, name = model.partition("/")
        return name, provider, None, None

    def get_optional_params(self, **settings) -> dict:
        self.translated.append(settings)
        if self._optional_params is None:
            raise ValueError("unsupported parameters")
        return self._optional_params


def _reasoning_tokens(model: str, litellm_options: dict, fake: FakeLiteLLMReasoning, reply_tokens: int = 100) -> int:
    return LiteLLMReasoningEstimator(model, litellm_options, 4096, fake).estimate().tokens_for(reply_tokens)


def test_a_thinking_budget_litellm_would_send_is_estimated_in_full():
    fake = FakeLiteLLMReasoning({"thinking": {"type": "enabled", "budget_tokens": 1024}})

    assert _reasoning_tokens("anthropic/claude-sonnet-4-5", {"reasoning_effort": "low"}, fake) == 1024


def test_a_gemini_thinking_budget_litellm_would_send_is_estimated_in_full():
    fake = FakeLiteLLMReasoning({"thinkingConfig": {"thinkingBudget": 2048, "includeThoughts": True}})

    assert _reasoning_tokens("gemini/gemini-2.5-pro", {"reasoning_effort": "medium"}, fake) == 2048


def test_litellm_is_asked_about_only_the_reasoning_settings_and_max_new_tokens():
    fake = FakeLiteLLMReasoning({"thinking": {"type": "enabled", "budget_tokens": 3000}})
    options = {"thinking": {"type": "enabled", "budget_tokens": 3000}, "api_base": "https://example.org"}

    _reasoning_tokens("anthropic/claude-sonnet-4-5", options, fake)

    assert fake.translated == [
        {
            "model": "claude-sonnet-4-5",
            "custom_llm_provider": "anthropic",
            "max_tokens": 4096,
            "thinking": {"type": "enabled", "budget_tokens": 3000},
        }
    ]


def test_a_budget_gemini_decides_for_itself_is_estimated_at_the_rate_measured_for_gemini():
    fake = FakeLiteLLMReasoning({"thinkingConfig": {"thinkingBudget": -1}}, supports_reasoning=True)

    assert _reasoning_tokens("gemini/gemini-2.5-pro", {"reasoning_effort": "high"}, fake) == 4096 - 100


def test_adaptive_thinking_without_a_budget_is_estimated_at_the_rate_measured_for_claude():
    fake = FakeLiteLLMReasoning({"thinking": {"type": "adaptive"}}, supports_reasoning=True)

    assert _reasoning_tokens("anthropic/claude-opus-4-6", {"reasoning_effort": "high"}, fake) == 1600


def test_an_openrouter_reasoning_budget_is_estimated_in_full():
    options = {"reasoning": {"max_tokens": 2000}}

    assert _reasoning_tokens("openrouter/anthropic/claude-haiku-5.5", options, FakeLiteLLMReasoning()) == 2000


def test_gpt_6_without_a_litellm_budget_reasons_at_its_measured_rate():
    fake = FakeLiteLLMReasoning({"reasoning_effort": "high"}, supports_reasoning=True)

    assert _reasoning_tokens("openrouter/openai/gpt-6.1-sol", {"reasoning_effort": "high"}, fake) == 570


def test_gpt_6_whose_reasoning_settings_litellm_rejects_reasons_at_its_measured_rate():
    fake = FakeLiteLLMReasoning()

    assert _reasoning_tokens("openrouter/openai/gpt-6.1-sol", {"reasoning_effort": "high"}, fake) == 570


def test_an_earlier_gpt_model_litellm_says_can_reason_reasons_at_the_measured_rate():
    assert _reasoning_tokens("gpt-5", {}, FakeLiteLLMReasoning(supports_reasoning=True)) == 54


def test_gpt_6_reasons_at_its_measured_rate_within_max_new_tokens():
    tokens = _reasoning_tokens("openai/gpt-6.1-sol", {"reasoning_effort": "xhigh"}, FakeLiteLLMReasoning(), 600)

    assert tokens == 4096 - 600


def test_litellm_is_not_asked_about_a_model_without_reasoning_settings():
    fake = FakeLiteLLMReasoning({"thinkingConfig": {"thinkingBudget": 2048}}, supports_reasoning=True)

    _reasoning_tokens("gemini/gemini-2.5-pro", {}, fake)

    assert fake.translated == []


def test_a_model_that_cannot_reason_has_no_reasoning_to_estimate(caplog):
    with caplog.at_level("INFO"):
        tokens = _reasoning_tokens("gpt-4o", {}, FakeLiteLLMReasoning())

    assert tokens == 0
    assert caplog.text == ""


def test_a_dry_runs_cost_estimator_works_out_its_reasoning_estimate_once_for_all_its_requests(tmp_path: Path, caplog):
    fake = FakeLiteLLMReasoning({"thinking": {"type": "enabled", "budget_tokens": 1024}})
    cost_estimator = _cost_estimator(
        tmp_path, "anthropic/claude-sonnet-4-5", fake, litellm_options={"reasoning_effort": "low"}
    )

    with caplog.at_level("INFO"):
        _estimate(cost_estimator)
        _estimate(cost_estimator)

    assert len(fake.translated) == 1
    assert caplog.text.count("thinking budget") == 1


@pytest.mark.slow
def test_an_estimate_prices_a_known_model_with_litellm_and_bills_cached_tokens_for_less(tmp_path: Path):
    pytest.importorskip("litellm")
    cost_estimator = LiteLLMCompletionClientFactory().create_cost_estimator(make_config(tmp_path, model="gpt-4o"))

    estimate = cost_estimator.estimate(10000, 1000, SharedSystemMessageCacheStatus(8000, True))

    assert "cost unavailable" not in estimate.usage.describe()
    assert estimate.usage_if_cached.costs_less_than(estimate.usage)


@pytest.mark.slow
def test_an_estimate_is_unpriced_for_a_model_missing_from_litellms_price_list():
    pytest.importorskip("litellm")
    prices = LiteLLMPriceList("openrouter/made-up/nonexistent", LiteLLMLoader().load())

    assert prices.price(PromptTokenCount(1000), 1000).to_record()["cost"] is None


@pytest.mark.slow
def test_litellm_gives_claude_a_thinking_budget_for_a_reasoning_effort():
    pytest.importorskip("litellm")
    reasoning_estimator = LiteLLMReasoningEstimator(
        "anthropic/claude-sonnet-4-5", {"reasoning_effort": "low"}, 8192, LiteLLMLoader().load()
    )

    assert reasoning_estimator.estimate().tokens_for(100) == 1024


@pytest.mark.slow
def test_litellm_gives_gemini_a_thinking_budget_for_a_reasoning_effort():
    pytest.importorskip("litellm")
    reasoning_estimator = LiteLLMReasoningEstimator(
        "gemini/gemini-2.5-pro", {"reasoning_effort": "high"}, 8192, LiteLLMLoader().load()
    )

    assert reasoning_estimator.estimate().tokens_for(100) == 4096


# --- dry runs -------------------------------------------------------------------------------


class FlatPrices(PriceList):
    """Flat per-token prices, which bill cached prompt tokens at a tenth of the price."""

    def __init__(self, prices_cached_prompts: bool = True, write_price: float = 0.001) -> None:
        self._prices_cached_prompts = prices_cached_prompts
        self._write_price = write_price

    def price(self, prompt_token_count: PromptTokenCount, completion_tokens: int) -> RequestUsage:
        if prompt_token_count.read_from_cache > 0 and not self._prices_cached_prompts:
            return unpriced(prompt_token_count.total, completion_tokens)
        plain_tokens = (
            prompt_token_count.total - prompt_token_count.read_from_cache - prompt_token_count.written_to_cache
        )
        cost = (
            plain_tokens * 0.001
            + prompt_token_count.written_to_cache * self._write_price
            + prompt_token_count.read_from_cache * 0.0001
            + completion_tokens * 0.002
        )
        return priced(prompt_token_count.total, completion_tokens, cost)


def flat_cost_estimator(
    prices_cached_prompts: bool = True,
    reasoning: Optional[ReasoningEstimate] = None,
    caching_policy: Optional[PromptCachingPolicy] = None,
    write_price: float = 0.001,
) -> RequestCostEstimator:
    return RequestCostEstimator(
        FlatPrices(prices_cached_prompts, write_price),
        reasoning if reasoning is not None else NoReasoning(),
        caching_policy if caching_policy is not None else PromptCachingPolicy.for_model("a-model"),
    )


def make_dry_run_model(
    tmp_path: Path,
    client: Optional[ScriptedClient] = None,
    with_corpus: bool = True,
    cost_estimator: Optional[RequestCostEstimator] = None,
    **overrides,
) -> Tuple[DryRunRemoteLLMModel, ScriptedClient]:
    if with_corpus and not (tmp_path / "train.src.txt").is_file():
        write_training_corpus(tmp_path)
    if client is None:
        client = ScriptedClient(lambda messages: "hola")
    factory = ScriptedClientFactory(client, cost_estimator)
    return DryRunRemoteLLMModel(make_config(tmp_path, **overrides), factory), client


def write_large_training_corpus(exp_dir: Path) -> None:
    """Enough examples that, sent whole, they make a system message long enough for a provider to cache."""
    (exp_dir / "train.src.txt").write_text("".join(f"verse {i} of the source\n" for i in range(300)), encoding="utf-8")
    (exp_dir / "train.trg.txt").write_text("".join(f"versículo {i} del texto\n" for i in range(300)), encoding="utf-8")


def words_in_the_first_request(exp_dir: Path, sources: List[str], **overrides) -> Tuple[int, int]:
    """The words a real run sends in its first request, and in that request's system message."""
    exp_dir.mkdir(exist_ok=True)
    model, client = make_model(exp_dir, lambda messages: "hola", **overrides)
    list(model.translate(sources, "en", "es"))
    messages = client.calls[0]
    system_message_words = len(messages[0]["content"].split()) if messages[0]["role"] == "system" else 0
    return sum(len(message["content"].split()) for message in messages), system_message_words


def dollars_in(text: str) -> List[float]:
    return [float(amount) for amount in re.findall(r"\$(\d+\.\d{4})", text)]


def estimates_logged(caplog) -> List[str]:
    return [record.getMessage() for record in caplog.records if "would take" in record.getMessage()]


def estimate_rows(caplog) -> Dict[str, Tuple[str, str]]:
    [estimate] = estimates_logged(caplog)
    rows = {}
    for line in estimate.splitlines()[1:]:
        label, value, *note = re.split(r"\s{2,}", line.strip(), maxsplit=2)
        rows[label] = (value, note[0] if note else "")
    return rows


def test_a_dry_run_sends_no_request(tmp_path: Path):
    model, client = make_dry_run_model(tmp_path)

    list(model.translate(["one", "two"], "en", "es"))

    assert client.calls == []


def test_a_dry_run_yields_a_blank_translation_for_each_segment(tmp_path: Path):
    model, _ = make_dry_run_model(tmp_path)

    assert translations_of(list(model.translate(["one", "two"], "en", "es"))) == ["", ""]


def test_a_dry_run_model_produces_no_translations(tmp_path: Path):
    model, _ = make_dry_run_model(tmp_path)
    assert not model.produces_translations()


def test_a_remote_model_produces_translations(tmp_path: Path):
    model, _ = make_model(tmp_path, lambda messages: "hola")
    assert model.produces_translations()


def test_a_remote_llm_config_creates_a_dry_run_model(tmp_path: Path):
    client = ScriptedClient(lambda messages: "hola")
    model = make_config(tmp_path).create_dry_run_model(ScriptedClientFactory(client))
    assert not model.produces_translations()


def test_a_dry_run_counts_the_tokens_of_the_prompt_a_real_run_would_send(tmp_path: Path, caplog):
    prompt_words, _ = words_in_the_first_request(tmp_path / "real", ["one"])
    model, _ = make_dry_run_model(tmp_path)

    with caplog.at_level("INFO"):
        list(model.translate(["one"], "en", "es"))
        model.report_estimate()

    rows = estimate_rows(caplog)
    assert rows["Requests"] == ("1", "")
    assert rows["Prompt tokens"] == (f"{prompt_words:,}", "")


def test_a_dry_run_estimates_a_reply_from_the_corpus_length_ratio(tmp_path: Path, caplog):
    # The corpus has 6 target words for its 7 source words.
    model, _ = make_dry_run_model(tmp_path)

    with caplog.at_level("INFO"):
        list(model.translate(["one two three four five six seven"], "en", "es"))
        model.report_estimate()

    assert estimate_rows(caplog)["Completion tokens"] == ("6", "")
    assert "0.86 target tokens per source token" in caplog.text


def test_a_dry_run_estimates_a_batched_reply_with_its_line_numbers(tmp_path: Path, caplog):
    model, _ = make_dry_run_model(tmp_path, infer={"infer_batch_size": 2})

    with caplog.at_level("INFO"):
        list(model.translate(["one two three four five six seven", "a b c d e f g"], "en", "es"))
        model.report_estimate()

    # 12 words for the 14 source words, and 2 for the line numbers.
    rows = estimate_rows(caplog)
    assert rows["Requests"] == ("1", "")
    assert rows["Completion tokens"] == ("14", "")


def test_a_dry_run_without_a_training_corpus_estimates_a_reply_as_long_as_its_source(tmp_path: Path, caplog):
    model, _ = make_dry_run_model(tmp_path, with_corpus=False, infer={"prompt": {"num_examples": 0}})

    with caplog.at_level("INFO"):
        list(model.translate(["one two three"], "en", "es"))
        model.report_estimate()

    assert estimate_rows(caplog)["Completion tokens"] == ("3", "")
    assert "no training corpus" in caplog.text


def test_a_dry_run_reports_the_estimated_cost(tmp_path: Path, caplog):
    prompt_words, _ = words_in_the_first_request(tmp_path / "real", ["one"])
    model, _ = make_dry_run_model(tmp_path, cost_estimator=flat_cost_estimator())

    with caplog.at_level("INFO"):
        list(model.translate(["one"], "en", "es"))
        model.report_estimate()

    # "one" is estimated to need one completion token.
    assert estimate_rows(caplog)["Cost"] == (f"${prompt_words * 0.001 + 0.002:.4f}", "")


def test_a_dry_run_of_a_model_without_a_price_reports_no_cost(tmp_path: Path, caplog):
    model, _ = make_dry_run_model(tmp_path)

    with caplog.at_level("INFO"):
        list(model.translate(["one"], "en", "es"))
        model.report_estimate()

    assert estimate_rows(caplog)["Cost"] == ("unavailable", "no pricing for this model")


def test_a_dry_run_reports_what_caching_the_shared_system_message_would_save(tmp_path: Path, caplog):
    settings = {"infer": {"prompt": {"num_examples": 1000}, "concurrency": 1}}
    (tmp_path / "real").mkdir()
    write_large_training_corpus(tmp_path / "real")
    _, system_message_words = words_in_the_first_request(tmp_path / "real", ["one"], **settings)
    write_large_training_corpus(tmp_path)
    model, _ = make_dry_run_model(tmp_path, cost_estimator=flat_cost_estimator(), **settings)

    with caplog.at_level("INFO"):
        list(model.translate(["one", "two"], "en", "es"))
        model.report_estimate()

    [estimate] = estimates_logged(caplog)
    uncached, cached = dollars_in(estimate)
    assert system_message_words >= 1024
    # The second request reads the system message from the cache at a tenth of the price.
    assert uncached - cached == pytest.approx(system_message_words * 0.0009, abs=0.0002)
    assert "if the provider caches the system message" in estimate


def test_a_dry_run_reports_no_cached_cost_for_a_system_message_too_short_to_cache(tmp_path: Path, caplog):
    model, _ = make_dry_run_model(tmp_path, cost_estimator=flat_cost_estimator())

    with caplog.at_level("INFO"):
        list(model.translate(["one", "two"], "en", "es"))
        model.report_estimate()

    assert "caches" not in caplog.text


def test_a_dry_run_reports_no_cached_cost_for_a_model_without_a_cache_price(tmp_path: Path, caplog):
    write_large_training_corpus(tmp_path)
    model, _ = make_dry_run_model(
        tmp_path,
        cost_estimator=flat_cost_estimator(prices_cached_prompts=False),
        infer={"prompt": {"num_examples": 1000}},
    )

    with caplog.at_level("INFO"):
        list(model.translate(["one", "two"], "en", "es"))
        model.report_estimate()

    assert "caches" not in caplog.text


def test_a_dry_run_counts_on_the_cache_only_after_the_requests_sent_together(tmp_path: Path, caplog):
    settings = {"infer": {"prompt": {"num_examples": 1000}, "concurrency": 2}}
    (tmp_path / "real").mkdir()
    write_large_training_corpus(tmp_path / "real")
    _, system_message_words = words_in_the_first_request(tmp_path / "real", ["one"], **settings)
    write_large_training_corpus(tmp_path)
    model, _ = make_dry_run_model(tmp_path, cost_estimator=flat_cost_estimator(), **settings)

    with caplog.at_level("INFO"):
        list(model.translate(["one", "two", "three"], "en", "es"))
        model.report_estimate()

    [estimate] = estimates_logged(caplog)
    uncached, cached = dollars_in(estimate)
    # Only the third request comes after one that has cached the system message.
    assert uncached - cached == pytest.approx(system_message_words * 0.0009, abs=0.0002)


def _claude_dry_run(tmp_path: Path, caplog) -> Tuple[int, int]:
    """The words in each request of a two-request dry run of Claude, and in the system message they share."""
    settings = {"infer": {"prompt": {"num_examples": 1000}, "concurrency": 1}}
    (tmp_path / "real").mkdir()
    write_large_training_corpus(tmp_path / "real")
    prompt_words, system_message_words = words_in_the_first_request(tmp_path / "real", ["one"], **settings)
    write_large_training_corpus(tmp_path)
    cost_estimator = flat_cost_estimator(
        caching_policy=AnthropicPromptCachingPolicy("anthropic/claude-sonnet-5-5"), write_price=0.00125
    )
    model, _ = make_dry_run_model(tmp_path, cost_estimator=cost_estimator, **settings)
    with caplog.at_level("INFO"):
        list(model.translate(["one", "two"], "en", "es"))
        model.report_estimate()
    return prompt_words, system_message_words


def test_a_dry_run_of_claude_bills_the_shared_system_message_at_the_write_price_then_the_read_price(
    tmp_path: Path, caplog
):
    prompt_words, system_message_words = _claude_dry_run(tmp_path, caplog)

    rows = estimate_rows(caplog)
    completion_tokens = int(rows["Completion tokens"][0])
    other_words = prompt_words - system_message_words
    expected = 2 * other_words * 0.001 + system_message_words * (0.00125 + 0.0001) + completion_tokens * 0.002
    assert dollars_in(rows["Cost"][0]) == [pytest.approx(expected, abs=0.0001)]
    assert rows["Cost"][1] == ""


def test_a_dry_run_of_claude_says_it_marks_the_shared_system_message_for_caching(tmp_path: Path, caplog):
    _claude_dry_run(tmp_path, caplog)

    assert caplog.text.count("mark the system message they share for caching") == 1


def test_a_dry_run_counts_a_request_for_each_draft(tmp_path: Path, caplog):
    model, _ = make_dry_run_model(tmp_path, infer={"num_drafts": 2, "temperature": 0.8})

    with caplog.at_level("INFO"):
        list(model.translate(["one"], "en", "es", produce_multiple_translations=True))
        model.report_estimate()

    assert estimate_rows(caplog)["Requests"] == ("2", "")


def test_a_dry_run_bills_nothing_for_a_segment_the_corpus_already_translates(tmp_path: Path, caplog):
    model, _ = make_dry_run_model(tmp_path)

    with caplog.at_level("INFO"):
        list(model.translate(["let there be light"], "en", "es"))
        model.report_estimate()

    rows = estimate_rows(caplog)
    assert rows["Requests"] == ("0", "")
    assert rows["Translations copied"][0] == "1"


def test_a_dry_run_explains_how_to_estimate_a_segment_the_corpus_already_translates(tmp_path: Path, caplog):
    model, _ = make_dry_run_model(tmp_path)

    with caplog.at_level("INFO"):
        list(model.translate(["let there be light"], "en", "es"))
        model.report_estimate()

    assert estimate_rows(caplog)["Translations copied"] == (
        "1",
        "from training data, no requests; disable with infer.copy_exact_matches: false",
    )


def test_a_dry_run_that_sends_every_request_reports_no_reuse_or_copies(tmp_path: Path, caplog):
    model, _ = make_dry_run_model(tmp_path)

    with caplog.at_level("INFO"):
        list(model.translate(["one"], "en", "es"))
        model.report_estimate()

    rows = estimate_rows(caplog)
    assert rows["Saved replies reused"] == ("0", "")
    assert rows["Translations copied"] == ("0", "")


def test_a_dry_run_logs_its_whole_estimate_as_one_table_naming_the_model(tmp_path: Path, caplog):
    model, _ = make_dry_run_model(tmp_path)

    with caplog.at_level("INFO"):
        list(model.translate(["one"], "en", "es"))
        model.report_estimate()

    [estimate] = estimates_logged(caplog)
    assert estimate.splitlines()[0] == "Dry run: a real run with gpt-4o would take"
    assert list(estimate_rows(caplog)) == [
        "Requests",
        "Saved replies reused",
        "Translations copied",
        "Prompt tokens",
        "Completion tokens",
        "Cost",
    ]


def test_a_dry_run_logs_no_estimate_until_asked_for_its_total(tmp_path: Path, caplog):
    model, _ = make_dry_run_model(tmp_path)

    with caplog.at_level("INFO"):
        list(model.translate(["one"], "en", "es"))

    assert estimates_logged(caplog) == []


def test_a_dry_runs_total_covers_every_translation_in_one_estimate(tmp_path: Path, caplog):
    model, _ = make_dry_run_model(tmp_path)

    with caplog.at_level("INFO"):
        list(model.translate(["one"], "en", "es"))
        list(model.translate(["two"], "en", "es"))
        model.report_estimate()

    assert estimate_rows(caplog)["Requests"] == ("2", "")


def test_a_dry_run_of_several_test_files_reports_one_total(tmp_path: Path, caplog):
    (tmp_path / "test.en.es.src.txt").write_text("one\n", encoding="utf-8")
    (tmp_path / "test.es.en.src.txt").write_text("uno\ndos\n", encoding="utf-8")
    model, _ = make_dry_run_model(tmp_path)

    with caplog.at_level("INFO"):
        model.translate_test_files(
            [tmp_path / "test.en.es.src.txt", tmp_path / "test.es.en.src.txt"], [tmp_path / "a.txt", tmp_path / "b.txt"]
        )
        model.report_estimate()

    assert len(estimates_logged(caplog)) == 1


def test_a_dry_run_that_translates_nothing_reports_that_a_real_run_would_send_nothing(tmp_path: Path, caplog):
    model, _ = make_dry_run_model(tmp_path)

    with caplog.at_level("INFO"):
        model.report_estimate()

    rows = estimate_rows(caplog)
    assert rows["Requests"] == ("0", "")
    assert rows["Prompt tokens"] == ("0", "")
    assert rows["Completion tokens"] == ("0", "")


def test_a_dry_run_does_not_warn_of_blank_translations(tmp_path: Path, caplog):
    model, _ = make_dry_run_model(tmp_path)

    with caplog.at_level("WARNING"):
        list(model.translate(["one"], "en", "es"))

    assert "left blank" not in caplog.text


def test_a_dry_run_warns_that_its_estimate_leaves_out_reasoning(tmp_path: Path, caplog):
    model, _ = make_dry_run_model(tmp_path, cost_estimator=flat_cost_estimator(reasoning=UnknownReasoning("a-model")))

    with caplog.at_level("WARNING"):
        list(model.translate(["one"], "en", "es"))

    assert "reasoning" in caplog.text


def test_a_dry_run_of_a_model_that_cannot_reason_says_nothing_of_reasoning(tmp_path: Path, caplog):
    model, _ = make_dry_run_model(tmp_path, cost_estimator=flat_cost_estimator())

    with caplog.at_level("INFO"):
        list(model.translate(["one"], "en", "es"))
        model.report_estimate()

    assert "reasoning" not in caplog.text


def test_a_dry_run_adds_estimated_reasoning_to_the_completion_tokens(tmp_path: Path, caplog):
    model, _ = make_dry_run_model(
        tmp_path, cost_estimator=flat_cost_estimator(reasoning=MeasuredReasoning("a-model", 4096, 2.0, "a test"))
    )

    with caplog.at_level("INFO"):
        list(model.translate(["one two three four five six seven"], "en", "es"))
        model.report_estimate()

    # A 6-token reply, and twice that in reasoning.
    assert estimate_rows(caplog)["Completion tokens"][0] == "18"


def test_a_dry_run_bills_estimated_reasoning_as_output(tmp_path: Path, caplog):
    prompt_words, _ = words_in_the_first_request(tmp_path / "real", ["one"])
    model, _ = make_dry_run_model(
        tmp_path, cost_estimator=flat_cost_estimator(reasoning=MeasuredReasoning("a-model", 4096, 2.0, "a test"))
    )

    with caplog.at_level("INFO"):
        list(model.translate(["one"], "en", "es"))
        model.report_estimate()

    # A 1-token reply and 2 tokens of reasoning.
    assert estimate_rows(caplog)["Cost"][0] == f"${prompt_words * 0.001 + 3 * 0.002:.4f}"


def test_a_dry_run_reports_how_much_of_its_total_is_measured_reasoning(tmp_path: Path, caplog):
    model, _ = make_dry_run_model(
        tmp_path, cost_estimator=flat_cost_estimator(reasoning=MeasuredReasoning("a-model", 4096, 2.0, "a test"))
    )

    with caplog.at_level("INFO"):
        list(model.translate(["one two three four five six seven"], "en", "es"))
        list(model.translate(["one"], "en", "es"))
        model.report_estimate()

    assert estimate_rows(caplog)["Completion tokens"][1] == "including about 14 reasoning tokens"


def test_a_dry_run_with_a_thinking_budget_reports_an_upper_bound(tmp_path: Path, caplog):
    model, _ = make_dry_run_model(
        tmp_path, cost_estimator=flat_cost_estimator(reasoning=ReasoningBudget("a-model", 4096, 100))
    )

    with caplog.at_level("INFO"):
        list(model.translate(["one"], "en", "es"))
        model.report_estimate()

    assert estimate_rows(caplog)["Completion tokens"] == (
        "101",
        "including up to 100 reasoning tokens, so the cost is an upper bound",
    )


def test_a_dry_run_announces_how_it_estimates_reasoning(tmp_path: Path, caplog):
    model, _ = make_dry_run_model(
        tmp_path, cost_estimator=flat_cost_estimator(reasoning=MeasuredReasoning("a-model", 4096, 2.0, "a test"))
    )

    with caplog.at_level("INFO"):
        list(model.translate(["one"], "en", "es"))

    assert "2 tokens per reply token, as measured for a test" in caplog.text


def test_a_dry_run_warns_once_that_reasoning_would_crowd_out_replies(tmp_path: Path, caplog):
    model, _ = make_dry_run_model(
        tmp_path,
        cost_estimator=flat_cost_estimator(reasoning=ReasoningBudget("a-model", 50, 100)),
        infer={"concurrency": 1},
    )

    with caplog.at_level("WARNING"):
        list(model.translate(["one", "two"], "en", "es"))

    assert caplog.text.count("cut short or blank") == 1


def test_a_dry_run_of_a_model_litellm_signs_in_to_look_up_stops_before_looking_anything_up(tmp_path: Path):
    write_training_corpus(tmp_path)
    fake = FakeLiteLLMPrices()
    model_list = CountingModelList()
    config = make_config(tmp_path, model="openrouter/chatgpt/gpt-6.1-sol")

    with pytest.raises(RuntimeError, match="signs in to an account"):
        DryRunRemoteLLMModel(config, LiteLLMCompletionClientFactory(model_list, fake))

    assert fake.counted == []
    assert model_list.fetches == 0


def test_a_dry_run_fails_when_the_model_tokens_cannot_be_counted(tmp_path: Path):
    model, _ = make_dry_run_model(tmp_path, ScriptedClient(lambda messages: "hola", tokens_per_word=None))

    with pytest.raises(RuntimeError, match="could not be counted"):
        list(model.translate(["one"], "en", "es"))


def test_estimating_fails_for_a_client_that_cannot_count_tokens():
    client = ScriptedClient(lambda messages: "hola", tokens_per_word=None)
    estimator = UsageEstimator(client, LengthRatio([], client), RequestCostEstimator.of_unknown_model(), 1)

    with pytest.raises(RuntimeError, match="could not be counted"):
        estimator.estimate([{"role": "user", "content": "hello"}], ["hello"])


def test_a_dry_run_bills_nothing_for_a_reply_an_earlier_run_saved(tmp_path: Path, caplog):
    real, _ = make_model(tmp_path, lambda messages: "hola", infer={"concurrency": 1})
    list(real.translate(["one"], "en", "es"))
    model, _ = make_dry_run_model(tmp_path, infer={"concurrency": 1})

    with caplog.at_level("INFO"):
        list(model.translate(["one", "two"], "en", "es"))
        model.report_estimate()

    rows = estimate_rows(caplog)
    assert rows["Requests"] == ("1", "")
    assert rows["Saved replies reused"][0] == "1"


def test_a_dry_run_explains_how_to_estimate_requests_whose_replies_an_earlier_run_saved(tmp_path: Path, caplog):
    real, _ = make_model(tmp_path, lambda messages: "hola", infer={"concurrency": 1})
    list(real.translate(["one"], "en", "es"))
    model, _ = make_dry_run_model(tmp_path, infer={"concurrency": 1})

    with caplog.at_level("INFO"):
        list(model.translate(["one", "two"], "en", "es"))
        model.report_estimate()

    assert estimate_rows(caplog)["Saved replies reused"] == (
        "1",
        "no requests; disable with --force-infer or infer.reuse_saved_replies: false",
    )


def save_a_label_as_the_reply_to(tmp_path: Path, source: str) -> None:
    real, _ = make_model(tmp_path, lambda messages: "hola", infer={"concurrency": 1})
    list(real.translate([source], "en", "es"))
    replies = tmp_path / "remote_llm_replies.jsonl"
    replies.write_text(replies.read_text(encoding="utf-8").replace('"hola"', '"Spanish:"'), encoding="utf-8")


def test_a_real_run_asks_again_for_a_segment_whose_saved_reply_is_only_a_label(tmp_path: Path):
    save_a_label_as_the_reply_to(tmp_path, "one")
    model, client = make_model(tmp_path, lambda messages: "hola", infer={"concurrency": 1})

    list(model.translate(["one"], "en", "es"))

    assert len(client.calls) == 1


def test_a_dry_run_counts_a_request_for_a_segment_whose_saved_reply_is_only_a_label(tmp_path: Path, caplog):
    save_a_label_as_the_reply_to(tmp_path, "one")
    model, _ = make_dry_run_model(tmp_path, infer={"concurrency": 1})

    with caplog.at_level("INFO"):
        list(model.translate(["one"], "en", "es"))
        model.report_estimate()

    rows = estimate_rows(caplog)
    assert rows["Requests"] == ("1", "")
    assert rows["Saved replies reused"][0] == "0"


def test_a_dry_run_estimates_test_predictions_that_are_already_complete(tmp_path: Path):
    (tmp_path / "test.src.txt").write_text("one\n", encoding="utf-8")
    (tmp_path / "predictions.txt").write_text("uno\n", encoding="utf-8")
    model, _ = make_dry_run_model(tmp_path)

    assert not model.has_completed_translation(tmp_path / "test.src.txt", tmp_path / "predictions.txt")


def test_a_dry_run_reports_how_many_test_files_a_real_run_would_skip(tmp_path: Path, caplog):
    (tmp_path / "test.src.txt").write_text("one\n", encoding="utf-8")
    (tmp_path / "predictions.txt").write_text("uno\n", encoding="utf-8")
    model, _ = make_dry_run_model(tmp_path)

    with caplog.at_level("INFO"):
        model.has_completed_translation(tmp_path / "test.src.txt", tmp_path / "predictions.txt")
        model.translate_test_files([tmp_path / "test.src.txt"], [tmp_path / "predictions.txt"])
        model.report_estimate()

    assert estimate_rows(caplog)["Test files already done"] == (
        "1",
        "included above, but skipped by a real run without --force-infer",
    )


def test_a_dry_run_says_nothing_of_complete_predictions_for_a_file_without_them(tmp_path: Path, caplog):
    (tmp_path / "test.src.txt").write_text("one\n", encoding="utf-8")
    model, _ = make_dry_run_model(tmp_path)

    with caplog.at_level("INFO"):
        model.has_completed_translation(tmp_path / "test.src.txt", tmp_path / "predictions.txt")
        model.translate_test_files([tmp_path / "test.src.txt"], [tmp_path / "predictions.txt"])
        model.report_estimate()

    assert "Test files already done" not in estimate_rows(caplog)


def test_a_dry_run_leaves_an_earlier_runs_saved_replies_as_it_found_them(tmp_path: Path):
    real, _ = make_model(tmp_path, lambda messages: "hola")
    list(real.translate(["one"], "en", "es"))
    before = (tmp_path / "remote_llm_replies.jsonl").read_bytes()
    model, _ = make_dry_run_model(tmp_path)

    list(model.translate(["one", "two"], "en", "es"))

    assert (tmp_path / "remote_llm_replies.jsonl").read_bytes() == before


def test_a_dry_run_saves_no_replies(tmp_path: Path):
    model, _ = make_dry_run_model(tmp_path)

    list(model.translate(["one"], "en", "es"))

    assert list(tmp_path.glob("*.jsonl")) == []


def test_a_forced_dry_run_bills_every_request_but_keeps_the_saved_replies(tmp_path: Path, caplog):
    real, _ = make_model(tmp_path, lambda messages: "hola")
    list(real.translate(["one"], "en", "es"))
    model, _ = make_dry_run_model(tmp_path)

    model.discard_saved_inference()
    with caplog.at_level("INFO"):
        list(model.translate(["one"], "en", "es"))
        model.report_estimate()

    rows = estimate_rows(caplog)
    assert rows["Requests"] == ("1", "")
    assert rows["Saved replies reused"] == ("0", "")
    assert (tmp_path / "remote_llm_replies.jsonl").is_file()


def test_a_dry_run_of_test_files_writes_no_predictions(tmp_path: Path):
    (tmp_path / "test.src.txt").write_text("one\ntwo\n", encoding="utf-8")
    model, client = make_dry_run_model(tmp_path)

    model.translate_test_files([tmp_path / "test.src.txt"], [tmp_path / "out.txt"])

    assert not (tmp_path / "out.txt").exists()
    assert client.calls == []


def test_a_dry_run_still_rejects_confidences_the_provider_cannot_give(tmp_path: Path):
    (tmp_path / "test.src.txt").write_text("one\n", encoding="utf-8")
    model, _ = make_dry_run_model(tmp_path)

    with pytest.raises(RuntimeError, match="log probabilities"):
        model.translate_test_files([tmp_path / "test.src.txt"], [tmp_path / "out.txt"], save_confidences=True)


def test_a_dry_run_of_the_test_step_writes_no_predictions_or_scores(tmp_path: Path):
    (tmp_path / "test.src.txt").write_text("one\ntwo\n", encoding="utf-8")
    (tmp_path / "test.trg.detok.txt").write_text("uno\ndos\n", encoding="utf-8")
    (tmp_path / "test.vref.txt").write_text("MAT 1:1\nMAT 1:2\n", encoding="utf-8")
    write_training_corpus(tmp_path)
    config = make_config(tmp_path)
    client = ScriptedClient(lambda messages: "hola")

    test_step.test(config, scorers={"bleu"}, model=DryRunRemoteLLMModel(config, ScriptedClientFactory(client)))

    assert list(tmp_path.glob("test.trg-predictions*")) == []
    assert list(tmp_path.glob("scores-*")) == []
    assert client.calls == []


def write_experiment(mt_experiments_dir: Path) -> Path:
    exp_dir = mt_experiments_dir / "exp"
    exp_dir.mkdir()
    config = {
        "model_type": "remote_llm",
        "model": "gpt-4o",
        "data": {"corpus_pairs": [], "lang_codes": {"en": "English", "es": "Spanish"}},
        "infer": {"prompt": {"num_examples": 10}},
    }
    (exp_dir / "config.yml").write_text(yaml.dump(config), encoding="utf-8")
    write_training_corpus(exp_dir)
    for side in ("src", "trg"):
        (exp_dir / f"train.{side}.detok.txt").write_text((exp_dir / f"train.{side}.txt").read_text(encoding="utf-8"))
    return exp_dir


def test_a_dry_run_translator_reports_the_estimate_once_its_translating_is_done(tmp_path: Path, caplog):
    model, _ = make_dry_run_model(tmp_path)

    with caplog.at_level("INFO"):
        with DryRunTranslator(model, "last", Mock()) as translator:
            list(translator.translate(["one"], "en", "es"))
            list(translator.translate(["two"], "en", "es"))
            assert estimates_logged(caplog) == []

    assert estimate_rows(caplog)["Requests"] == ("2", "")


def test_a_dry_run_translator_whose_translating_fails_reports_no_estimate(tmp_path: Path, caplog):
    model, _ = make_dry_run_model(tmp_path)

    with caplog.at_level("INFO"), pytest.raises(RuntimeError, match="the source could not be read"):
        with DryRunTranslator(model, "last", Mock()) as translator:
            list(translator.translate(["one"], "en", "es"))
            raise RuntimeError("the source could not be read")

    assert estimates_logged(caplog) == []


def dry_run_translation_task(mt_experiments_dir: Path, client: ScriptedClient) -> TranslationTask:
    environment = SilNlpEnv.create_environment_with_mt_experiments_dir(mt_experiments_dir)
    config = load_config("exp", environment)
    assert isinstance(config, RemoteLLMConfig)
    model = DryRunRemoteLLMModel(config, ScriptedClientFactory(client))
    return TranslationTask(name="exp", model=model, environment=environment)


def test_a_dry_run_translation_of_a_text_file_writes_nothing(tmp_path: Path):
    exp_dir = write_experiment(tmp_path)
    (exp_dir / "source.txt").write_text("one\ntwo\n", encoding="utf-8")
    client = ScriptedClient(lambda messages: "hola")

    dry_run_translation_task(tmp_path, client).translate_files("source.txt", None, "en", "es")

    assert not (exp_dir / "infer").exists()
    assert client.calls == []


def test_a_dry_run_translation_of_a_usfm_file_writes_nothing(tmp_path: Path):
    exp_dir = write_experiment(tmp_path)
    (exp_dir / "source.SFM").write_text("\\id MAT\n\\c 1\n\\v 1 one\n\\v 2 two\n", encoding="utf-8")
    client = ScriptedClient(lambda messages: "hola")

    dry_run_translation_task(tmp_path, client).translate_files("source.SFM", "out.SFM", "en", "es", vref=True)

    assert not (exp_dir / "out.SFM").exists()
    assert not (exp_dir / "out.txt").exists()
    assert client.calls == []


def test_a_dry_run_translation_with_postediting_makes_no_postedit_requests(tmp_path: Path):
    exp_dir = write_experiment(tmp_path)
    (exp_dir / "source.SFM").write_text("\\id MAT\n\\c 1\n\\v 1 one\n\\v 2 two\n", encoding="utf-8")
    client = ScriptedClient(lambda messages: "hola")
    postedit_client = MockLlmCompletionClient()
    translation_task = replace(
        dry_run_translation_task(tmp_path, client),
        completion_client_factory=MockOpenRouterClientFactory(postedit_client),
    )
    environment = SilNlpEnv.create_environment_with_mt_experiments_dir(tmp_path)
    passage_consistency = {"passage_consistency": True}

    translation_task.translate_files(
        "source.SFM", "out.SFM", "en", "es", draft_options=DraftOptions([passage_consistency], environment)
    )

    postedit_suffix = DraftVariant.from_options(passage_consistency, environment).get_draft_suffix()
    assert not (exp_dir / f"out{postedit_suffix}.SFM").exists()
    assert postedit_client.requests == []


def test_a_dry_run_translation_of_a_docx_file_writes_nothing(tmp_path: Path):
    docx = pytest.importorskip("docx")
    exp_dir = write_experiment(tmp_path)
    document = docx.Document()
    document.add_paragraph("One. Two.")
    document.save(str(exp_dir / "source.docx"))
    client = ScriptedClient(lambda messages: "hola")

    dry_run_translation_task(tmp_path, client).translate_files("source.docx", "out.docx", "en", "es")

    assert not (exp_dir / "out.docx").exists()
    assert client.calls == []


def test_a_dry_run_translation_of_a_folder_creates_no_output_folders(tmp_path: Path):
    exp_dir = write_experiment(tmp_path)
    (exp_dir / "sources" / "part").mkdir(parents=True)
    (exp_dir / "sources" / "part" / "source.txt").write_text("one\n", encoding="utf-8")
    client = ScriptedClient(lambda messages: "hola")

    dry_run_translation_task(tmp_path, client).translate_files("sources", "out", "en", "es")

    assert not (exp_dir / "out").exists()
    assert client.calls == []


def test_a_translation_task_given_a_dry_run_model_leaves_reporting_its_estimate_to_the_run_that_owns_it(
    tmp_path: Path, caplog
):
    exp_dir = write_experiment(tmp_path)
    (exp_dir / "source.txt").write_text("one\n", encoding="utf-8")

    with caplog.at_level("INFO"):
        dry_run_translation_task(tmp_path, ScriptedClient(lambda messages: "hola")).translate_files(
            "source.txt", None, "en", "es"
        )

    assert estimates_logged(caplog) == []


def test_a_dry_run_translation_does_not_estimate_quality(tmp_path: Path):
    exp_dir = write_experiment(tmp_path)
    (exp_dir / "source.txt").write_text("one\n", encoding="utf-8")
    client = ScriptedClient(lambda messages: "hola")

    # Quality estimation would fail on the missing linregress file and confidences.
    dry_run_translation_task(tmp_path, client).translate_files(
        "source.txt", None, "en", "es", linregress_path=exp_dir / "linregress.json"
    )

    assert not (exp_dir / "infer").exists()


# --- saving prompts ---------------------------------------------------------------------------


def translate_saving_prompts(tmp_path: Path, responder, sources: List[str], **overrides) -> ScriptedClient:
    write_training_corpus(tmp_path)
    client = ScriptedClient(responder)
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as request_log:
        model = RemoteLLMModel(make_config(tmp_path, **overrides), ScriptedClientFactory(client), request_log)
        list(model.translate(sources, "en", "es"))
    return client


def dry_run_saving_prompts(tmp_path: Path, sources: List[str], **overrides) -> None:
    write_training_corpus(tmp_path)
    factory = ScriptedClientFactory(ScriptedClient(lambda messages: "hola"))
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=True) as request_log:
        model = DryRunRemoteLLMModel(make_config(tmp_path, **overrides), factory, request_log)
        list(model.translate(sources, "en", "es"))


def saved_prompts(exp_dir: Path) -> str:
    return (exp_dir / "llm_prompts.txt").read_text(encoding="utf-8")


def count_saved_prompts(exp_dir: Path) -> int:
    return saved_prompts(exp_dir).count("===== Prompt ")


def test_every_prompt_a_run_sends_is_saved_with_its_response(tmp_path: Path):
    client = translate_saving_prompts(tmp_path, lambda messages: "hola", ["one", "two"])

    saved = saved_prompts(tmp_path)
    assert count_saved_prompts(tmp_path) == 2
    assert all(messages[-1]["content"] in saved for messages in client.calls)
    assert len(re.findall(r"^----- response -+\nhola$", saved, re.MULTILINE)) == 2


def test_a_saved_prompt_is_labelled_as_translation_by_the_configured_model(tmp_path: Path):
    translate_saving_prompts(tmp_path, lambda messages: "hola", ["one"], infer={"temperature": 0.7})

    saved = saved_prompts(tmp_path)
    assert re.search(r"^Request type: +translation$", saved, re.MULTILINE)
    assert re.search(r"^Model: +gpt-4o$", saved, re.MULTILINE)
    assert re.search(r"^Settings: +temperature=0.7, max_new_tokens=4096$", saved, re.MULTILINE)


def test_an_api_key_among_the_litellm_options_is_not_saved_with_the_prompts(tmp_path: Path):
    translate_saving_prompts(tmp_path, lambda messages: "hola", ["one"], params={"litellm": {"api_key": "sk-secret"}})

    assert "sk-secret" not in saved_prompts(tmp_path)


def test_the_response_is_saved_as_the_model_wrote_it(tmp_path: Path):
    translate_saving_prompts(tmp_path, lambda messages: "```\nSpanish: hola\n```", ["one"])

    assert "```\nSpanish: hola\n```" in saved_prompts(tmp_path)


def test_the_follow_up_to_a_malformed_batch_reply_is_saved_too(tmp_path: Path):
    replies = iter(["no numbers here", "1. uno\n2. dos"])
    translate_saving_prompts(tmp_path, lambda messages: next(replies), ["one", "two"], infer={"infer_batch_size": 2})

    saved = saved_prompts(tmp_path)
    assert count_saved_prompts(tmp_path) == 2
    assert re.search(r"^----- assistant message -+\nno numbers here$", saved, re.MULTILINE)


def test_prompts_follow_the_text_when_a_later_batch_is_answered_before_an_earlier_one_is_corrected(tmp_path: Path):
    second_batch_sent = threading.Event()

    def respond(messages: List[Dict[str, str]]) -> str:
        if "1. three" in messages[-1]["content"]:
            second_batch_sent.set()
        elif len(messages) == 2:
            assert second_batch_sent.wait(timeout=30)
            return "no numbers here"
        return "1. uno\n2. dos"

    sources = ["one", "two", "three", "four"]
    translate_saving_prompts(tmp_path, respond, sources, infer={"infer_batch_size": 2, "concurrency": 2})

    # The correction repeats the first batch's passages.
    assert re.findall(r"^1\. (one|three)$", saved_prompts(tmp_path), re.MULTILINE) == ["one", "one", "three"]


def test_the_prompts_of_a_batch_are_in_the_file_before_the_run_ends(tmp_path: Path):
    prompts_saved_so_far: List[int] = []

    def respond(messages: List[Dict[str, str]]) -> str:
        if "last segment" in messages[-1]["content"]:
            prompts_saved_so_far.append(count_saved_prompts(tmp_path))
        return "hola"

    translate_saving_prompts(tmp_path, respond, ["one", "two", "last segment"], infer={"concurrency": 1})

    assert prompts_saved_so_far == [2]


def test_a_prompt_answered_before_an_earlier_batch_fails_is_still_saved(tmp_path: Path):
    second_batch_sent = threading.Event()

    def respond(messages: List[Dict[str, str]]) -> str:
        if "failing segment" not in messages[-1]["content"]:
            second_batch_sent.set()
            return "dos"
        assert second_batch_sent.wait(timeout=30)
        raise ValueError("out of credit")

    with pytest.raises(ValueError, match="out of credit"):
        translate_saving_prompts(tmp_path, respond, ["failing segment", "two"], infer={"concurrency": 2})

    saved = saved_prompts(tmp_path)
    assert re.findall(r"^----- (error|response) -+$", saved, re.MULTILINE) == ["error", "response"]


def test_a_prompt_answered_by_a_saved_reply_is_not_saved(tmp_path: Path):
    real, _ = make_model(tmp_path, lambda messages: "hola", infer={"concurrency": 1})
    list(real.translate(["one"], "en", "es"))

    client = translate_saving_prompts(tmp_path, lambda messages: "hola", ["one", "two"], infer={"concurrency": 1})

    assert count_saved_prompts(tmp_path) == 1
    assert client.calls[0][-1]["content"] in saved_prompts(tmp_path)


def test_a_prompt_whose_request_fails_is_saved_with_the_error(tmp_path: Path):
    def fail(messages: List[Dict[str, str]]) -> str:
        raise ValueError("out of credit")

    with pytest.raises(ValueError, match="out of credit"):
        translate_saving_prompts(tmp_path, fail, ["one"])

    assert count_saved_prompts(tmp_path) == 1
    assert "ValueError: out of credit" in saved_prompts(tmp_path)


def test_a_request_retried_by_the_client_is_saved_once(tmp_path: Path):
    client, inner = retrying([HttpError(503), Completion("hola")])

    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as request_log:
        description = LLMRequestDescription("translation", "a-model", {})
        request_group = request_log.create_group()
        recording_client = RecordingCompletionClient(client, request_group, description)
        recording_client.complete([{"role": "user", "content": "one"}])
        request_group.save()

    assert inner.calls == 2
    assert count_saved_prompts(tmp_path) == 1


def test_the_recording_client_reports_what_the_wrapped_client_supports(tmp_path: Path):
    client = ScriptedClient(lambda messages: "hola", logprobs_supported=True, tokens_per_word=3)
    request_group = LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False).create_group()
    description = LLMRequestDescription("translation", "a-model", {})
    recording_client = RecordingCompletionClient(client, request_group, description)

    assert recording_client.supports_logprobs()
    assert recording_client.count_tokens("one two") == 6
    assert recording_client.count_message_tokens([{"role": "user", "content": "one two"}]) == 6


def test_the_recording_client_frames_a_reply_as_the_wrapped_client_does(tmp_path: Path):
    client = LiteLLMCompletionClient(
        "gpt-6.1-sol",
        CompletionSettings(0.0, 16, 0, 10),
        litellm=FakeLiteLLMPrices(),
        token_counter=ReplyFramingCounter(),
    )
    request_group = LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False).create_group()
    description = LLMRequestDescription("translation", "a-model", {})
    recording_client = RecordingCompletionClient(client, request_group, description)

    assert recording_client.count_reply_tokens(100) == 104


def test_a_dry_run_saves_the_prompts_a_real_run_would_send(tmp_path: Path):
    (tmp_path / "real").mkdir()
    client = translate_saving_prompts(tmp_path / "real", lambda messages: "hola", ["one", "two"])
    (tmp_path / "dry").mkdir()

    dry_run_saving_prompts(tmp_path / "dry", ["one", "two"])

    saved = saved_prompts(tmp_path / "dry")
    assert count_saved_prompts(tmp_path / "dry") == 2
    assert all(messages[-1]["content"] in saved for messages in client.calls)


def test_a_dry_run_does_not_save_a_prompt_whose_reply_an_earlier_run_saved(tmp_path: Path):
    real, _ = make_model(tmp_path, lambda messages: "hola", infer={"concurrency": 1})
    list(real.translate(["one"], "en", "es"))

    dry_run_saving_prompts(tmp_path, ["one", "two"], infer={"concurrency": 1})

    assert count_saved_prompts(tmp_path) == 1


def test_a_dry_run_saves_the_prompts_of_a_test_file_that_already_has_predictions(tmp_path: Path):
    write_training_corpus(tmp_path)
    input_path, translation_path = tmp_path / "test.src.txt", tmp_path / "test.trg-predictions.txt"
    input_path.write_text("finished segment\n", encoding="utf-8")
    translation_path.write_text("uno\n", encoding="utf-8")
    factory = ScriptedClientFactory(ScriptedClient(lambda messages: "hola"))

    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=True) as request_log:
        model = DryRunRemoteLLMModel(make_config(tmp_path), factory, request_log)
        model.has_completed_translation(input_path, translation_path)
        model.translate_test_files([input_path], [translation_path])

    assert "finished segment" in saved_prompts(tmp_path)


def test_a_translator_closes_the_prompt_log_it_is_given(tmp_path: Path, caplog):
    write_training_corpus(tmp_path)
    request_log = LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False)
    factory = ScriptedClientFactory(ScriptedClient(lambda messages: "hola"))
    model = RemoteLLMModel(make_config(tmp_path), factory, request_log)

    with caplog.at_level("INFO"):
        with NMTTranslator(model, "last", Mock(), request_log) as translator:
            list(translator.translate(["one"], "en", "es"))

    assert "Saved 1 prompts" in caplog.text


def test_a_dry_run_translator_closes_the_prompt_log_it_is_given(tmp_path: Path, caplog):
    write_training_corpus(tmp_path)
    request_log = LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=True)
    factory = ScriptedClientFactory(ScriptedClient(lambda messages: "hola"))
    model = DryRunRemoteLLMModel(make_config(tmp_path), factory, request_log)

    with caplog.at_level("INFO"):
        with DryRunTranslator(model, "last", Mock(), request_log) as translator:
            list(translator.translate(["one"], "en", "es"))

    assert "Saved 1 prompts that this dry run built but did not send" in caplog.text
