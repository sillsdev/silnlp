import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import List

import pytest
import torch
from datasets import Dataset
from jinja2.exceptions import UndefinedError
from transformers import BatchEncoding

from silnlp.common.environment import SilNlpEnv
from silnlp.common.llm_request_log import LLMRequestLog
from silnlp.nmt.config import CheckpointType
from silnlp.nmt.config import Language
from silnlp.nmt.config_utils import is_local_llm_config
from silnlp.nmt.example_retrieval import Example, ExampleFormatterFactory
from silnlp.nmt.llm_config import PromptBuilder, PromptMessages, PromptTemplate, PromptTemplateCollection
from silnlp.nmt.local_llm_config import (
    CausalLMProvider,
    CausalLMProviderFactory,
    LocalLLMPromptMessages,
    LocalLLMPromptMessagesFactory,
    DataCollatorForCausalLM,
    InterleavedEpochCallback,
    InterleavedTrainDataset,
    LocalLLMConfig,
    LocalLLMModel,
    OverlengthRowFilter,
    TranslateGemmaPromptMessages,
)


def test_is_local_llm_config_explicit_model_type():
    assert is_local_llm_config({"model_type": "local_llm", "model": "anything"})
    assert is_local_llm_config({"model_type": "llm", "model": "anything"})
    assert not is_local_llm_config({"model_type": "nmt", "model": "google/gemma-2-2b-it"})
    assert not is_local_llm_config({"model_type": "remote_llm", "model": "anything"})


def test_is_local_llm_config_prefix_fallback():
    assert is_local_llm_config({"model": "google/gemma-2-2b-it"})
    assert is_local_llm_config({"model": "tencent/Hunyuan-MT-7B"})
    assert not is_local_llm_config({"model": "facebook/nllb-200-distilled-1.3B"})
    assert not is_local_llm_config({"model": "google/madlad400-3b-mt"})


def test_prompt_messages_to_chat_messages():
    prompt = LocalLLMPromptMessages(
        system_message="You are a translator.", instruction="Translate: hello", target="bonjour"
    )
    assert prompt.to_chat_messages() == [
        {"role": "system", "content": "You are a translator."},
        {"role": "user", "content": "Translate: hello"},
        {"role": "assistant", "content": "bonjour"},
    ]


def test_prompt_messages_folds_system_message_into_user_turn():
    prompt = LocalLLMPromptMessages(system_message="You are a translator.", instruction="Translate: hello")
    assert prompt.to_folded_chat_messages() == [
        {"role": "user", "content": "You are a translator.\n\nTranslate: hello"}
    ]


def test_prompt_messages_without_system_message():
    prompt = LocalLLMPromptMessages(system_message="", instruction="Translate: hello")
    assert prompt.to_chat_messages() == [{"role": "user", "content": "Translate: hello"}]
    assert prompt.to_folded_chat_messages() == [{"role": "user", "content": "Translate: hello"}]


def test_translate_gemma_prompt_messages_is_a_prompt_messages():
    prompt = TranslateGemmaPromptMessages(
        source_language=Language("en", "English"), target_language=Language("fr", "French"), text="hello"
    )
    assert isinstance(prompt, PromptMessages)


def test_translate_gemma_prompt_messages_has_no_folding_or_plain_text_fallback():
    prompt = TranslateGemmaPromptMessages(
        source_language=Language("en", "English"), target_language=Language("fr", "French"), text="hello"
    )
    with pytest.raises(NotImplementedError):
        prompt.to_folded_chat_messages()
    with pytest.raises(NotImplementedError):
        prompt.to_plain_text()


@dataclass
class _StubTokenizer:
    pad_token_id: int = 0


def test_data_collator_right_pads_inputs_and_masks_label_padding():
    collator = DataCollatorForCausalLM(_StubTokenizer(pad_token_id=0))
    features = [
        {"input_ids": [5, 6, 7], "labels": [-100, 6, 7], "attention_mask": [1, 1, 1]},
        {"input_ids": [8, 9], "labels": [-100, 9], "attention_mask": [1, 1]},
    ]
    batch = collator(features)

    assert batch["input_ids"].tolist() == [[5, 6, 7], [8, 9, 0]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
    # Padding positions in labels are masked with -100 so they are ignored by the loss.
    assert batch["labels"].tolist() == [[-100, 6, 7], [-100, 9, -100]]


class _GenerationConfigStub(LocalLLMConfig):
    def __init__(self, infer: dict) -> None:
        self.root = {"infer": infer}


def _generation_config(infer: dict) -> _GenerationConfigStub:
    return _GenerationConfigStub(infer)


def test_build_generation_kwargs_beam_search():
    config = _generation_config({"max_new_tokens": 256, "num_beams": 4, "do_sample": False, "temperature": 0.7})
    gen_kwargs = config.build_generation_kwargs(num_return_sequences=2, pad_token_id=0)
    assert gen_kwargs["num_beams"] == 4
    assert gen_kwargs["num_return_sequences"] == 2
    assert "do_sample" not in gen_kwargs
    assert "temperature" not in gen_kwargs


def test_build_generation_kwargs_sampling_does_not_set_num_beams():
    config = _generation_config({"max_new_tokens": 256, "num_beams": 4, "do_sample": True, "temperature": 0.7})
    gen_kwargs = config.build_generation_kwargs(num_return_sequences=3, pad_token_id=0)
    assert gen_kwargs["do_sample"] is True
    assert gen_kwargs["temperature"] == 0.7
    assert gen_kwargs["num_return_sequences"] == 3
    assert "num_beams" not in gen_kwargs


def test_build_generation_kwargs_rejects_more_drafts_than_beams():
    config = _generation_config({"max_new_tokens": 256, "num_beams": 1, "do_sample": False, "temperature": 0.7})
    with pytest.raises(RuntimeError, match="num_beams"):
        config.build_generation_kwargs(num_return_sequences=2, pad_token_id=0)


def _encoded_rows(*lengths: int) -> Dataset:
    return Dataset.from_dict({"input_ids": [list(range(length)) for length in lengths]})


def test_overlength_row_filter_drops_only_rows_longer_than_max_seq_length():
    kept = OverlengthRowFilter(4).apply(_encoded_rows(3, 5, 4, 9), "train")
    assert [len(ids) for ids in kept["input_ids"]] == [3, 4]


def test_overlength_row_filter_warns_about_each_dropped_row(caplog):
    with caplog.at_level(logging.WARNING):
        OverlengthRowFilter(4).apply(_encoded_rows(3, 5, 4, 9), "val")
    warnings = [record.message for record in caplog.records if "Dropping" in record.message]
    assert warnings == [
        "Dropping val row 1: its 5 tokens exceed params.max_seq_length (4).",
        "Dropping val row 3: its 9 tokens exceed params.max_seq_length (4).",
    ]


def test_overlength_row_filter_rejects_a_dataset_with_no_row_short_enough():
    with pytest.raises(RuntimeError, match="All 2 instruction rows"):
        OverlengthRowFilter(4).apply(_encoded_rows(5, 9), "instruction")


def test_data_collator_pad_to_multiple_of():
    collator = DataCollatorForCausalLM(_StubTokenizer(pad_token_id=0), pad_to_multiple_of=4)
    features = [{"input_ids": [5, 6, 7], "labels": [-100, 6, 7], "attention_mask": [1, 1, 1]}]
    batch = collator(features)
    assert batch["input_ids"].shape[1] == 4
    assert batch["labels"].tolist() == [[-100, 6, 7, -100]]


class _StubLocalLLMConfig(LocalLLMConfig):
    """Skips Config.__init__, which would need a corpus, and supplies only what a prompt needs."""

    def __init__(self, model, data, _train_prompt_builder=None, _infer_prompt_builder=None) -> None:
        self.root = {"model": model, "data": data}
        self._train_prompt_builder = _train_prompt_builder
        self._infer_prompt_builder = _infer_prompt_builder


def _stub_config(model="google/gemma-2-2b-it", lang_codes=None, **prompt_overrides):
    builder = _prompt_builder(**prompt_overrides)
    return _StubLocalLLMConfig(
        model=model,
        data={"lang_codes": lang_codes if lang_codes is not None else {}},
        _train_prompt_builder=builder,
        _infer_prompt_builder=builder,
    )


def _prompt_builder(
    instruction_template="Translate from {src_lang} to {trg_lang}.\n\n{source}",
    system_message="",
    num_examples=0,
    pool=None,
    example_format="text",
):
    template = PromptTemplate(system_message, instruction_template, ExampleFormatterFactory.create(example_format))
    return PromptBuilder(PromptTemplateCollection([template]), num_examples, pool, LocalLLMPromptMessagesFactory())


class _FakePool:
    """Verifies delegation, not retrieval (see test_example_retrieval.py for that)."""

    def __init__(self, examples=()):
        self._examples = list(examples)
        self.calls = []

    def __len__(self):
        return len(self._examples)

    def covers_whole_pool(self, k):
        return False

    def select(self, query, k, pool_index=None):
        self.calls.append((query, k, pool_index))
        return self._examples


def test_language_resolves_configured_name_and_falls_back_to_iso():
    config = _stub_config(lang_codes={"en": "English"})
    assert config.language("en") == Language("en", "English")
    assert config.language("fr") == Language("fr", "fr")


def test_build_prompt_messages_translate_gemma_uses_structured_content():
    config = _stub_config(model="google/translategemma-4b-it")
    prompt = config.build_prompt_messages("hello", config.language("en"), config.language("fr"), target="bonjour")
    assert prompt == TranslateGemmaPromptMessages(
        source_language=Language("en", "en"), target_language=Language("fr", "fr"), text="hello", target="bonjour"
    )
    assert isinstance(prompt, TranslateGemmaPromptMessages)
    assert prompt.to_chat_messages() == [
        {
            "role": "user",
            "content": [{"type": "text", "source_lang_code": "en", "target_lang_code": "fr", "text": "hello"}],
        },
        {"role": "assistant", "content": "bonjour"},
    ]


def test_build_prompt_messages_generic_model_uses_instruction_template():
    config = _stub_config(lang_codes={"en": "English", "fr": "French"})
    prompt = config.build_prompt_messages("hello", config.language("en"), config.language("fr"))
    assert prompt == LocalLLMPromptMessages(
        system_message="", instruction="Translate from English to French.\n\nhello", target=None
    )


def test_build_prompt_messages_zero_examples_matches_legacy_output_exactly():
    # Pins the exact zero-shot text, since existing fine-tuned checkpoints depend on it.
    config = _stub_config(
        lang_codes={"en": "English", "fr": "French"},
        instruction_template=LocalLLMConfig.DEFAULT_INSTRUCTION_TEMPLATE,
    )
    prompt = config.build_prompt_messages("hello", config.language("en"), config.language("fr"))
    assert prompt.instruction == "Translate the following text from English to French.\n\nhello"


def test_build_prompt_messages_splices_rendered_examples_before_source():
    pool = _FakePool([Example("cat", "chat"), Example("dog", "chien")])
    config = _stub_config(
        lang_codes={"en": "English", "fr": "French"},
        instruction_template="Translate from {src_lang} to {trg_lang}.\n\n{examples}{source}",
        num_examples=2,
        pool=pool,
        example_format={"type": "text", "template": "Source: {source}\nTarget: {target}\n\n"},
    )
    prompt = config.build_prompt_messages("hello", config.language("en"), config.language("fr"))
    assert prompt.instruction == (
        "Translate from English to French.\n\n" "Source: cat\nTarget: chat\n\n" "Source: dog\nTarget: chien\n\n" "hello"
    )
    assert pool.calls == [("hello", 2, None)]


def test_build_prompt_messages_passes_pool_index_through_for_training():
    pool = _FakePool()
    config = _stub_config(instruction_template="{examples}{source}", num_examples=2, pool=pool)
    config.build_prompt_messages(
        "hello", config.language("en"), config.language("fr"), example_pool_index=3, training=True
    )
    assert pool.calls == [("hello", 2, 3)]


def test_build_prompt_messages_uses_the_infer_builder_outside_training():
    train_pool, infer_pool = _FakePool(), _FakePool()
    config = _StubLocalLLMConfig(
        model="google/gemma-2-2b-it",
        data={"lang_codes": {}},
        _train_prompt_builder=_prompt_builder("{examples}{source}", num_examples=1, pool=train_pool),
        _infer_prompt_builder=_prompt_builder("{examples}{source}", num_examples=5, pool=infer_pool),
    )
    config.build_prompt_messages("hello", config.language("en"), config.language("fr"))
    assert train_pool.calls == []
    assert infer_pool.calls == [("hello", 5, None)]


class _StubTranslateGemmaTokenizer:
    chat_template = "{# a real chat template would render this #}"
    bos_token = "<bos>"

    def apply_chat_template(self, messages, add_generation_prompt, tokenize, return_dict):
        # Mimics the real template's behavior for a language code outside its fixed lookup table.
        raise UndefinedError("'dict object' has no attribute 'tst'")

    def __call__(self, text, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": [ord(c) for c in text]}


def test_apply_prompt_template_translate_gemma_falls_back_for_unrecognized_language_code():
    config = _stub_config(
        model="google/translategemma-4b-it", lang_codes={"en": "English", "tst": "Test Language"}
    )
    tokenizer = _StubTranslateGemmaTokenizer()
    prompt = config.build_prompt_messages("hello", config.language("en"), config.language("tst"))

    text = prompt.apply_prompt_template(tokenizer, add_generation_prompt=True, tokenize=False)
    assert text == (
        "<bos><start_of_turn>user\n"
        "You are a professional English (en) to Test Language (tst) translator. Your goal is to accurately convey "
        "the meaning and nuances of the original English text while adhering to Test Language grammar, vocabulary, "
        "and cultural sensitivities.\n"
        "Produce only the Test Language translation, without any additional explanations or commentary. Please "
        "translate the following English text into Test Language:\n\n\nhello<end_of_turn>\n"
        "<start_of_turn>model\n"
    )

    token_ids = prompt.apply_prompt_template(tokenizer, add_generation_prompt=True, tokenize=True)
    assert token_ids == [ord(c) for c in text]


def _construct_llm_config(
    tmp_path: Path,
    prompt_overrides: dict,
    model: str = "google/gemma-2-2b-it",
    section: str = "train",
) -> LocalLLMConfig:
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path)
    return LocalLLMConfig(
        tmp_path,
        {"data": {"corpus_pairs": []}, "model": model, section: {"prompt": prompt_overrides}},
        environment,
    )


def test_llm_config_rejects_translate_gemma_with_num_examples(tmp_path):
    with pytest.raises(RuntimeError, match="TranslateGemma"):
        _construct_llm_config(tmp_path, {"num_examples": 2}, model="google/translategemma-4b-it")


def test_a_local_llm_experiment_has_no_dry_run(tmp_path):
    with pytest.raises(ValueError, match="remote_llm"):
        _construct_llm_config(tmp_path, {}).create_dry_run_model()


def test_llm_config_warns_when_num_examples_set_without_examples_placeholder(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        _construct_llm_config(
            tmp_path, {"num_examples": 2, "instruction_template": "Translate {src_lang} to {trg_lang}: {source}"}
        )
    assert any("{examples}" in record.message for record in caplog.records)


def _construct_llm_config_with_params(tmp_path: Path, params: dict) -> LocalLLMConfig:
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path)
    return LocalLLMConfig(tmp_path, {"data": {"corpus_pairs": []}, "params": params}, environment)


def test_llm_config_warns_about_params_prompt(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        _construct_llm_config_with_params(tmp_path, {"prompt": {"num_examples": 2}})
    assert any("params.prompt" in record.message for record in caplog.records)


def test_llm_config_does_not_warn_about_params_prompt_when_absent(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        _construct_llm_config_with_params(tmp_path, {"finetune_method": "lora"})
    assert not any("params.prompt" in record.message for record in caplog.records)


def test_llm_config_rejects_unknown_example_selection_method(tmp_path):
    with pytest.raises(ValueError, match="Unknown example_selection.method"):
        _construct_llm_config(
            tmp_path,
            {
                "num_examples": 2,
                "instruction_template": "Translate {src_lang} to {trg_lang}.\n\n{examples}{source}",
                "example_selection": {"method": "bogus"},
            },
        )


def test_build_adapter_config_plain_lora():
    peft_config = _ModelStub()._build_adapter_config(
        {"rank": 16, "alpha": 32, "dropout": 0.05, "target_modules": "all-linear"}, use_dora=False
    )
    assert peft_config.r == 16
    assert peft_config.lora_alpha == 32
    assert peft_config.modules_to_save is None
    assert peft_config.use_dora is False


def test_build_adapter_config_passes_through_modules_to_save():
    peft_config = _ModelStub()._build_adapter_config(
        {
            "rank": 64,
            "alpha": 256,
            "dropout": 0.05,
            "target_modules": "all-linear",
            "modules_to_save": ["embed_tokens", "lm_head"],
        },
        use_dora=False,
    )
    assert peft_config.r == 64
    assert peft_config.lora_alpha == 256
    assert peft_config.modules_to_save == ["embed_tokens", "lm_head"]


def test_build_adapter_config_dora():
    adapter = {"rank": 64, "alpha": 256, "dropout": 0.05, "target_modules": "all-linear"}
    peft_config = _ModelStub()._build_adapter_config(adapter, use_dora=True)
    assert peft_config.use_dora is True


class _MethodStub(LocalLLMConfig):
    def __init__(self, params: dict) -> None:
        self.root = {"params": params}


def test_finetune_method_axes():
    # (method, quantized, dora)
    cases = [
        ("full", False, False),
        ("lora", False, False),
        ("qlora", True, False),
        ("dora", False, True),
        ("qdora", True, True),
    ]
    for method, quantized, dora in cases:
        stub = _MethodStub(params={"finetune_method": method})
        assert stub.get_finetune_method() == method
        assert stub.uses_quantization() is quantized
        assert stub.uses_dora() is dora


def test_finetune_method_is_case_insensitive():
    assert _MethodStub(params={"finetune_method": "QDoRA"}).uses_dora() is True


def test_finetune_method_invalid_raises():
    with pytest.raises(ValueError, match="Unknown finetune_method"):
        _ = _MethodStub(params={"finetune_method": "bogus"}).get_finetune_method()


def test_normalize_deprecated_keys_renames_lora_to_adapter():
    config = {"params": {"finetune_method": "lora", "lora": {"rank": 8}}}
    _MethodStub(params={})._normalize_deprecated_keys(config)
    assert "lora" not in config["params"]
    assert config["params"]["adapter"] == {"rank": 8}


def test_normalize_deprecated_keys_prefers_explicit_adapter():
    config = {"params": {"lora": {"rank": 8}, "adapter": {"rank": 64}}}
    _MethodStub(params={})._normalize_deprecated_keys(config)
    # An explicit adapter wins; the deprecated lora key is left untouched rather than clobbering it.
    assert config["params"]["adapter"] == {"rank": 64}


class _InstructionDataStub(LocalLLMConfig):
    """Skips Config.__init__, which would need a corpus, and supplies only the instruction data."""

    def __init__(self, train: dict, _environment: SilNlpEnv, exp_dir: Path = Path(".")) -> None:
        self.root = {"train": train}
        self._environment = _environment
        self.exp_dir = exp_dir


def test_instruction_datasets_defaults_to_empty():
    stub = _InstructionDataStub(train={"instruction_data": {"datasets": [], "size": 100000}}, _environment=None)
    assert stub.get_instruction_datasets() == []
    assert stub.get_instruction_data_size() == 100000
    assert stub.instruction_data_paths() == []
    assert stub._write_instruction_data() == 0


def test_instruction_data_paths_resolved_under_mt_dir_instructions(tmp_path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path)
    stub = _InstructionDataStub(
        train={"instruction_data": {"datasets": ["dolly", "no_robots"], "size": 100000}},
        _environment=environment,
    )
    assert stub.instruction_data_paths() == [
        tmp_path / "instructions" / "dolly.jsonl",
        tmp_path / "instructions" / "no_robots.jsonl",
    ]


def test_instruction_data_size_rejects_negative():
    stub = _InstructionDataStub(train={"instruction_data": {"datasets": [], "size": -1}}, _environment=None)
    with pytest.raises(ValueError, match="non-negative"):
        stub.get_instruction_data_size()


def test_instruction_mix_ratio_default():
    stub = _InstructionDataStub(train={"instruction_data": {"mix_ratio": 0.1}}, _environment=None)
    assert stub.get_instruction_mix_ratio() == 0.1


def test_instruction_mix_ratio_rejects_negative():
    stub = _InstructionDataStub(train={"instruction_data": {"mix_ratio": -0.1}}, _environment=None)
    with pytest.raises(ValueError, match="non-negative"):
        stub.get_instruction_mix_ratio()


class _ModelStub(LocalLLMModel):
    """Skips the real __init__, which would load a model, to exercise one method."""

    def __init__(self) -> None:
        pass


class _StubRejectingSystemTokenizer:
    chat_template = "some template"

    def apply_chat_template(self, messages, add_generation_prompt, tokenize, return_dict):
        assert tokenize is True
        assert return_dict is False
        if any(m["role"] == "system" for m in messages):
            raise ValueError("this template does not support a separate system role")
        return [len(m["content"]) for m in messages]


def test_render_turns_happy_path():
    turns = [{"role": "user", "content": "hi"}]
    assert _ModelStub()._render_turns(_StubRejectingSystemTokenizer(), turns, add_generation_prompt=True) == [2]


def test_render_turns_folds_leading_system_turn_into_first_user_turn_on_failure():
    turns = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "yo"},
    ]
    result = _ModelStub()._render_turns(_StubRejectingSystemTokenizer(), turns, add_generation_prompt=True)
    # folded: [{"role": "user", "content": "sys\n\nhi"}, {"role": "assistant", "content": "yo"}]
    assert result == [len("sys\n\nhi"), len("yo")]


class _AlwaysFailingTokenizer:
    chat_template = "some template"

    def apply_chat_template(self, *args, **kwargs):
        raise RuntimeError("boom")


def test_render_turns_reraises_when_there_is_no_system_turn_to_fold():
    with pytest.raises(RuntimeError, match="boom"):
        _ModelStub()._render_turns(_AlwaysFailingTokenizer(), [{"role": "user", "content": "hi"}], add_generation_prompt=True)


def test_render_turns_reraises_when_system_turn_has_nothing_to_fold_into():
    with pytest.raises(RuntimeError, match="boom"):
        _ModelStub()._render_turns(
            _AlwaysFailingTokenizer(), [{"role": "system", "content": "sys"}], add_generation_prompt=True
        )


def _make_tagged_dataset(prefix: str, size: int) -> Dataset:
    return Dataset.from_dict({"input_ids": [[i] for i in range(size)], "tag": [f"{prefix}{i}" for i in range(size)]})


def test_interleaved_train_dataset_length_is_sum_of_both_counts():
    dataset = InterleavedTrainDataset(
        _make_tagged_dataset("t", 5), _make_tagged_dataset("i", 100), translation_count=12, instruction_count=7, seed=0
    )
    assert len(dataset) == 19


def test_interleaved_train_dataset_routes_indices_to_the_right_pool():
    dataset = InterleavedTrainDataset(
        _make_tagged_dataset("t", 5), _make_tagged_dataset("i", 100), translation_count=12, instruction_count=7, seed=0
    )
    tags = [dataset[i]["tag"] for i in range(len(dataset))]
    assert all(tag.startswith("t") for tag in tags[:12])
    assert all(tag.startswith("i") for tag in tags[12:])


def test_interleaved_train_dataset_does_not_repeat_within_a_lap():
    # 12 translation slots from a pool of 5 is 2 full laps (0-4, 5-9) plus a partial lap (10-11);
    # each full lap must be a permutation of all 5 rows -- no repeats until the pool is exhausted.
    dataset = InterleavedTrainDataset(
        _make_tagged_dataset("t", 5), _make_tagged_dataset("i", 100), translation_count=12, instruction_count=0, seed=0
    )
    tags = [dataset[i]["tag"] for i in range(12)]
    assert sorted(tags[0:5]) == sorted(f"t{i}" for i in range(5))
    assert sorted(tags[5:10]) == sorted(f"t{i}" for i in range(5))
    assert set(tags[10:12]).issubset({f"t{i}" for i in range(5)})


def test_interleaved_train_dataset_instruction_pool_does_not_repeat_when_it_fits():
    dataset = InterleavedTrainDataset(
        _make_tagged_dataset("t", 5), _make_tagged_dataset("i", 20), translation_count=0, instruction_count=20, seed=0
    )
    tags = [dataset[i]["tag"] for i in range(20)]
    assert sorted(tags) == sorted(f"i{i}" for i in range(20))


def test_interleaved_train_dataset_is_deterministic_across_repeated_access():
    dataset = InterleavedTrainDataset(
        _make_tagged_dataset("t", 5), _make_tagged_dataset("i", 20), translation_count=12, instruction_count=20, seed=0
    )
    first_pass = [dataset[i]["tag"] for i in range(len(dataset))]
    second_pass = [dataset[i]["tag"] for i in range(len(dataset))]
    assert first_pass == second_pass


def test_interleaved_train_dataset_raises_index_error_out_of_range():
    dataset = InterleavedTrainDataset(
        _make_tagged_dataset("t", 5), _make_tagged_dataset("i", 5), translation_count=5, instruction_count=5, seed=0
    )
    with pytest.raises(IndexError):
        dataset[10]


def test_interleaved_train_dataset_supports_getitem_based_fallback_iteration():
    # No __iter__ is defined; this exercises Python's __getitem__-based fallback iteration
    # protocol, the same path transformers' LengthGroupedSampler relies on to measure lengths.
    dataset = InterleavedTrainDataset(
        _make_tagged_dataset("t", 3), _make_tagged_dataset("i", 3), translation_count=3, instruction_count=3, seed=0
    )
    tags = [row["tag"] for row in dataset]
    assert len(tags) == 6


def _tags_for_epoch(dataset, epoch):
    dataset.start_epoch(epoch)
    # The sampler permutes the order but covers every index exactly once per epoch.
    return [dataset[i]["tag"] for i in range(len(dataset))]


def _interleaved(translation_count, instruction_count, pool=100):
    return InterleavedTrainDataset(
        _make_tagged_dataset("t", 10), _make_tagged_dataset("i", pool), translation_count, instruction_count, seed=0
    )


def test_each_epoch_is_a_full_pass_over_the_translation_pool():
    dataset = _interleaved(translation_count=10, instruction_count=5)
    for epoch in range(3):
        tags = _tags_for_epoch(dataset, epoch)
        assert sorted(tag for tag in tags if tag.startswith("t")) == sorted(f"t{i}" for i in range(10))


def test_later_epochs_draw_instruction_rows_the_earlier_ones_did_not():
    dataset = _interleaved(translation_count=10, instruction_count=5)
    seen = [{tag for tag in _tags_for_epoch(dataset, epoch) if tag.startswith("i")} for epoch in range(4)]

    assert all(len(epoch_tags) == 5 for epoch_tags in seen)
    # 4 epochs x 5 slots drawn from a pool of 100, so no row should come round twice.
    assert len(set().union(*seen)) == 20


def test_instruction_rows_only_repeat_once_the_pool_is_exhausted():
    dataset = _interleaved(translation_count=10, instruction_count=3, pool=6)
    first_two = set(_tags_for_epoch(dataset, 0)) | set(_tags_for_epoch(dataset, 1))
    assert {tag for tag in first_two if tag.startswith("i")} == {f"i{i}" for i in range(6)}


def test_epoch_callback_passes_the_trainer_epoch_to_the_dataset():
    # Verified against a real Trainer run: state.epoch is exactly the loop epoch here, and it is
    # restored from the checkpoint, so a resumed run carries on rather than replaying.
    recorded = []
    callback = InterleavedEpochCallback(SimpleNamespace(start_epoch=recorded.append))

    for epoch in (0.0, 1.0, 2.6):
        callback.on_epoch_begin(None, SimpleNamespace(epoch=epoch), None)

    assert recorded == [0, 1, 2]


@dataclass
class _DatasetLengthStub:
    _num_devices: int

    _interleaved_dataset_length = LocalLLMModel._interleaved_dataset_length


def _length(num_devices, max_steps, translation_size=1000, mix_ratio=0.1, num_train_epochs=3.0):
    training_args = SimpleNamespace(
        max_steps=max_steps,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        num_train_epochs=num_train_epochs,
    )
    return _DatasetLengthStub(_num_devices=num_devices)._interleaved_dataset_length(
        training_args, translation_size, mix_ratio
    )


def test_a_step_budget_sizes_the_dataset_for_the_whole_run():
    # The Trainer stops at max_steps, so the dataset covers exactly what the run consumes.
    assert _length(num_devices=2, max_steps=100) == 100 * 4 * 8 * 2


def test_an_epoch_budget_sizes_the_dataset_for_one_pass_plus_the_instruction_share():
    # The Trainer derives its step count from this length and then runs num_train_epochs of them,
    # so a whole-run length here would square the epoch count.
    length = _length(num_devices=1, max_steps=-1)
    assert length == 1100
    # And the caller's split hands a full pass back, so instructions never displace translations.
    assert round(length / 1.1) == 1000


def test_an_unset_step_budget_is_treated_as_an_epoch_budget():
    # Neither the epoch count nor the device count belongs here; the Trainer applies both itself.
    assert _length(num_devices=4, max_steps=0, num_train_epochs=10.0) == 1100


def _write_jsonl_fixture(path: Path, examples: list) -> None:
    with path.open("w", encoding="utf-8") as f:
        for turns, output in examples:
            f.write(json.dumps({"turns": turns, "output": output}) + "\n")


def test_write_instruction_data_mixes_evenly_and_uses_undersized_datasets_whole(tmp_path):
    mt_dir = tmp_path / "mt"
    instructions_dir = mt_dir / "instructions"
    instructions_dir.mkdir(parents=True)
    exp_dir = tmp_path / "exp"
    exp_dir.mkdir()

    _write_jsonl_fixture(
        instructions_dir / "a.jsonl",
        [([{"role": "user", "content": f"a-in-{i}"}], f"a-out-{i}") for i in range(10)],
    )
    # "b" has fewer lines than its even share of the requested size (4), so all of it is used.
    _write_jsonl_fixture(
        instructions_dir / "b.jsonl",
        [([{"role": "user", "content": f"b-in-{i}"}], f"b-out-{i}") for i in range(3)],
    )

    stub = _InstructionDataStub(
        train={"instruction_data": {"datasets": ["a", "b"], "size": 8}},
        _environment=SilNlpEnv.create_environment_with_mt_dir(mt_dir),
        exp_dir=exp_dir,
    )

    count = stub._write_instruction_data()
    assert count == 4 + 3

    lines = (exp_dir / "instruction.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == count
    examples = [json.loads(line) for line in lines]

    a_selected = {e["output"] for e in examples if e["output"].startswith("a-out-")}
    b_selected = {e["output"] for e in examples if e["output"].startswith("b-out-")}
    assert len(a_selected) == 4
    assert a_selected.issubset({f"a-out-{i}" for i in range(10)})
    assert b_selected == {f"b-out-{i}" for i in range(3)}

    # inputs and outputs stay aligned within each example
    for e in examples:
        assert e["turns"][0]["content"].split("-in-")[1] == e["output"].split("-out-")[1]


def _instruction_data_stub_with_sizes(tmp_path: Path, sizes: dict, size: int) -> _InstructionDataStub:
    mt_dir = tmp_path / "mt"
    instructions_dir = mt_dir / "instructions"
    instructions_dir.mkdir(parents=True)
    exp_dir = tmp_path / "exp"
    exp_dir.mkdir()
    for name, num_lines in sizes.items():
        _write_jsonl_fixture(
            instructions_dir / f"{name}.jsonl",
            [([{"role": "user", "content": f"{name}-in-{i}"}], f"{name}-out-{i}") for i in range(num_lines)],
        )
    return _InstructionDataStub(
        train={"instruction_data": {"datasets": list(sizes), "size": size}},
        _environment=SilNlpEnv.create_environment_with_mt_dir(mt_dir),
        exp_dir=exp_dir,
    )


def test_write_instruction_data_warns_about_a_dataset_smaller_than_its_share(tmp_path, caplog):
    stub = _instruction_data_stub_with_sizes(tmp_path, {"a": 10, "b": 3}, size=8)
    with caplog.at_level(logging.WARNING):
        stub._write_instruction_data()
    warnings = [record.message for record in caplog.records if "even share" in record.message]
    assert len(warnings) == 1
    assert "b has 3 examples" in warnings[0]
    assert "share of 4" in warnings[0]


def test_write_instruction_data_does_not_warn_when_a_dataset_exactly_fills_its_share(tmp_path, caplog):
    stub = _instruction_data_stub_with_sizes(tmp_path, {"a": 10, "b": 4}, size=8)
    with caplog.at_level(logging.WARNING):
        stub._write_instruction_data()
    assert not any("even share" in record.message for record in caplog.records)


def test_write_instruction_data_missing_file_raises(tmp_path):
    mt_dir = tmp_path / "mt"
    (mt_dir / "instructions").mkdir(parents=True)
    exp_dir = tmp_path / "exp"
    exp_dir.mkdir()
    stub = _InstructionDataStub(
        train={"instruction_data": {"datasets": ["missing"], "size": 10}},
        _environment=SilNlpEnv.create_environment_with_mt_dir(mt_dir),
        exp_dir=exp_dir,
    )
    with pytest.raises(RuntimeError, match="does not exist"):
        stub._write_instruction_data()


class _StubInferenceModel:
    def eval(self):
        return self

    def to(self, device):
        return self


class _StubInferenceProvider:
    def __init__(self):
        self.last_checkpoint_path = "unset"

    def create_model_for_inference(self, checkpoint_path):
        self.last_checkpoint_path = checkpoint_path
        return _StubInferenceModel()


@dataclass
class _InferenceModelStub:
    _config: SimpleNamespace
    _provider: _StubInferenceProvider

    _create_inference_model = LocalLLMModel._create_inference_model

    def get_checkpoint_path(self, ckpt):
        return (Path("/fake/checkpoint-999"), 999)


def test_create_inference_model_resolves_checkpoint_when_model_dir_exists(tmp_path):
    model_dir = tmp_path / "run"
    model_dir.mkdir()
    provider = _StubInferenceProvider()
    stub = _InferenceModelStub(_config=SimpleNamespace(model_dir=model_dir), _provider=provider)

    stub._create_inference_model(CheckpointType.LAST)

    assert provider.last_checkpoint_path == Path("/fake/checkpoint-999")


def test_create_inference_model_falls_back_to_base_model_with_no_checkpoints(tmp_path):
    # This is what lets the chat script load a bare model name (with no experiment directory,
    # so model_dir can never exist) as the pristine pretrained model.
    provider = _StubInferenceProvider()
    stub = _InferenceModelStub(_config=SimpleNamespace(model_dir=tmp_path / "run"), _provider=provider)

    stub._create_inference_model(CheckpointType.LAST)

    assert provider.last_checkpoint_path is None


# --- train.prompt ------------------------------------------------------------------------


def _train_instruction(config, source, rotation_index=None):
    return config.build_prompt_messages(
        source, config.language("en"), config.language("fr"), rotation_index=rotation_index, training=True
    ).instruction


def _infer_instruction(config, source):
    return config.build_prompt_messages(source, config.language("en"), config.language("fr")).instruction


def _write_templates(path: Path, entries) -> Path:
    # A template file line has to carry every field, so fill in the ones a case does not vary.
    complete = [{"system_message": "", "example_format": "text", **entry} for entry in entries]
    path.write_text("".join(json.dumps(entry) + "\n" for entry in complete), encoding="utf-8")
    return path


def test_train_prompt_defaults_to_a_fixed_zero_shot_prompt(tmp_path):
    # No corpus is written, so drawing examples would raise; the default asks for none.
    config = _construct_llm_config(tmp_path, {})
    instruction = _train_instruction(config, "hello")
    assert instruction == LocalLLMConfig.DEFAULT_INSTRUCTION_TEMPLATE.format(
        src_lang="en", trg_lang="fr", source="hello"
    )


def test_train_and_infer_prompts_are_configured_independently(tmp_path):
    (tmp_path / "train.src.txt").write_text("".join(f"source {i}\n" for i in range(6)), encoding="utf-8")
    (tmp_path / "train.trg.txt").write_text("".join(f"target {i}\n" for i in range(6)), encoding="utf-8")
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path)
    config = LocalLLMConfig(
        tmp_path,
        {
            "data": {"corpus_pairs": []},
            "model": "google/gemma-2-2b-it",
            "train": {"prompt": {"num_examples": 4}},
            "infer": {"prompt": {"num_examples": 1}},
        },
        environment,
    )
    assert _train_instruction(config, "one").count("Source (") == 4
    assert _infer_instruction(config, "one").count("Source (") == 1


def test_train_prompt_rejects_an_unknown_type(tmp_path):
    with pytest.raises(ValueError, match="Unknown train.prompt.type"):
        _construct_llm_config(tmp_path, {"type": "wobbling"})


def test_train_prompt_rejects_a_template_file_with_a_fixed_prompt(tmp_path):
    with pytest.raises(ValueError, match="only valid with train.prompt.type"):
        _construct_llm_config(tmp_path, {"type": "fixed", "template_file": "templates.jsonl"})


def test_rotating_train_prompt_requires_a_template_file(tmp_path):
    with pytest.raises(ValueError, match="requires train.prompt.template_file"):
        _construct_llm_config(tmp_path, {"type": "rotating"})


def test_rotating_train_prompt_rejects_a_system_message(tmp_path):
    _write_templates(tmp_path / "templates.jsonl", [{"instruction_template": "A: {source}"}])
    with pytest.raises(ValueError, match='only valid with train.prompt.type: "fixed"'):
        _construct_llm_config(
            tmp_path, {"type": "rotating", "template_file": "templates.jsonl", "system_message": "anything"}
        )


def test_rotating_train_prompt_rejects_an_instruction_template(tmp_path):
    _write_templates(tmp_path / "templates.jsonl", [{"instruction_template": "A: {source}"}])
    with pytest.raises(ValueError, match='only valid with train.prompt.type: "fixed"'):
        _construct_llm_config(
            tmp_path, {"type": "rotating", "template_file": "templates.jsonl", "instruction_template": "anything"}
        )


def test_rotating_train_prompt_rejects_an_example_format(tmp_path):
    _write_templates(tmp_path / "templates.jsonl", [{"instruction_template": "A: {source}"}])
    with pytest.raises(ValueError, match='only valid with train.prompt.type: "fixed"'):
        _construct_llm_config(
            tmp_path, {"type": "rotating", "template_file": "templates.jsonl", "example_format": "anything"}
        )


def test_rotating_train_prompt_reads_its_templates_from_the_file(tmp_path):
    _write_templates(
        tmp_path / "templates.jsonl",
        [{"instruction_template": "A: {source}"}, {"instruction_template": "B: {source}"}],
    )
    config = _construct_llm_config(tmp_path, {"type": "rotating", "template_file": "templates.jsonl"})
    assert [_train_instruction(config, "x", rotation_index=i) for i in range(2)] == ["A: x", "B: x"]


def test_rotating_train_prompt_rotates_across_training_rows(tmp_path):
    _write_templates(
        tmp_path / "templates.jsonl",
        [{"instruction_template": "A: {source}"}, {"instruction_template": "B: {source}"}],
    )
    config = _construct_llm_config(tmp_path, {"type": "rotating", "template_file": "templates.jsonl"})
    instructions = [
        config.build_prompt_messages(
            "hello", config.language("en"), config.language("fr"), example_pool_index=i, training=True
        ).instruction
        for i in range(3)
    ]
    assert instructions == ["A: hello", "B: hello", "A: hello"]


def test_rotating_train_prompt_resolves_the_template_file_under_the_mt_dir(tmp_path):
    mt_dir = tmp_path / "mt"
    (mt_dir).mkdir()
    _write_templates(mt_dir / "shared.jsonl", [{"instruction_template": "shared: {source}"}])
    exp_dir = tmp_path / "exp"
    exp_dir.mkdir()
    config = LocalLLMConfig(
        exp_dir,
        {
            "data": {"corpus_pairs": []},
            "model": "google/gemma-2-2b-it",
            "train": {"prompt": {"type": "rotating", "template_file": "shared.jsonl"}},
        },
        SilNlpEnv.create_environment_with_mt_dir(mt_dir),
    )
    assert _train_instruction(config, "x") == "shared: x"


def test_rotating_train_prompt_warns_when_a_file_template_disagrees_with_num_examples(tmp_path, caplog):
    _write_templates(
        tmp_path / "templates.jsonl",
        [{"instruction_template": "A: {examples}{source}"}, {"instruction_template": "B: {source}"}],
    )
    with caplog.at_level(logging.WARNING):
        _construct_llm_config(tmp_path, {"type": "rotating", "template_file": "templates.jsonl", "num_examples": 2})
    assert any("templates.jsonl instruction_template[1]" in record.message for record in caplog.records)


def test_rotating_train_prompt_warns_when_a_file_template_has_a_placeholder_but_examples_are_off(tmp_path, caplog):
    _write_templates(
        tmp_path / "templates.jsonl",
        [{"instruction_template": "A: {source}"}, {"instruction_template": "B: {examples}{source}"}],
    )
    with caplog.at_level(logging.WARNING):
        _construct_llm_config(tmp_path, {"type": "rotating", "template_file": "templates.jsonl", "num_examples": 0})
    assert any("always renders as nothing" in record.message for record in caplog.records)


def test_rotating_train_prompt_rejects_translate_gemma_with_examples(tmp_path):
    _write_templates(tmp_path / "templates.jsonl", [{"instruction_template": "A: {examples}{source}"}])
    with pytest.raises(RuntimeError, match="TranslateGemma"):
        _construct_llm_config(
            tmp_path,
            {"type": "rotating", "template_file": "templates.jsonl", "num_examples": 2},
            model="google/translategemma-4b-it",
        )


def test_infer_prompt_rejects_translate_gemma_with_examples(tmp_path):
    with pytest.raises(RuntimeError, match="TranslateGemma"):
        _construct_llm_config(
            tmp_path, {"num_examples": 2}, model="google/translategemma-4b-it", section="infer"
        )


def test_fixed_prompts_can_always_be_rendered_through_the_chat_template(tmp_path):
    # Every local prompt reaches tokenizer.apply_chat_template, so a plain PromptMessages here
    # would fail only once training started.
    config = _construct_llm_config(tmp_path, {"type": "fixed"})
    for training in (True, False):
        prompt = config.build_prompt_messages("hello", config.language("en"), config.language("fr"), training=training)
        assert isinstance(prompt, LocalLLMPromptMessages)


def test_rotating_prompts_can_always_be_rendered_through_the_chat_template(tmp_path):
    # Every local prompt reaches tokenizer.apply_chat_template, so a plain PromptMessages here
    # would fail only once training started.
    _write_templates(tmp_path / "templates.jsonl", [{"instruction_template": "A: {source}"}])
    config = _construct_llm_config(tmp_path, {"type": "rotating", "template_file": "templates.jsonl"})
    for training in (True, False):
        prompt = config.build_prompt_messages("hello", config.language("en"), config.language("fr"), training=training)
        assert isinstance(prompt, LocalLLMPromptMessages)


def test_the_local_model_reads_the_plain_training_corpus(tmp_path):
    # Local fine-tuning always preprocesses with tokenize: false, so the plain files are the
    # detokenized ones; a stale detok file from another model must not be picked up.
    (tmp_path / "train.src.txt").write_text("the cat sat\n", encoding="utf-8")
    (tmp_path / "train.trg.txt").write_text("le chat\n", encoding="utf-8")
    (tmp_path / "train.src.detok.txt").write_text("something else\n", encoding="utf-8")
    (tmp_path / "train.trg.detok.txt").write_text("autre chose\n", encoding="utf-8")

    config = _construct_llm_config(tmp_path, {"num_examples": 1})
    assert "le chat" in _train_instruction(config, "the cat sat too")


def test_rotating_train_prompt_rotates_eval_rows_too(tmp_path):
    _write_templates(
        tmp_path / "templates.jsonl",
        [{"instruction_template": "A: {source}"}, {"instruction_template": "B: {source}"}],
    )
    config = _construct_llm_config(tmp_path, {"type": "rotating", "template_file": "templates.jsonl"})
    instructions = [
        config.build_prompt_messages(
            "hello", config.language("en"), config.language("fr"), rotation_index=i, training=True
        ).instruction
        for i in range(3)
    ]
    assert instructions == ["A: hello", "B: hello", "A: hello"]


def test_check_example_corpora_rejects_a_missing_training_corpus(tmp_path):
    # A fine-tune whose examples silently vanished trains on the wrong prompt shape, so this
    # fails before the model is loaded rather than when the first row is encoded.
    config = _construct_llm_config(tmp_path, {"num_examples": 2})
    with pytest.raises(RuntimeError, match="Run preprocessing"):
        config.check_example_corpora()


def test_check_example_corpora_checks_the_infer_prompt_too(tmp_path):
    config = _construct_llm_config(tmp_path, {"num_examples": 2}, section="infer")
    with pytest.raises(RuntimeError, match="Run preprocessing"):
        config.check_example_corpora()


def test_check_example_corpora_passes_without_examples(tmp_path):
    _construct_llm_config(tmp_path, {"num_examples": 0}).check_example_corpora()


def test_check_example_corpora_passes_once_the_corpus_is_there(tmp_path):
    (tmp_path / "train.src.txt").write_text("the cat sat\n", encoding="utf-8")
    (tmp_path / "train.trg.txt").write_text("le chat\n", encoding="utf-8")
    _construct_llm_config(tmp_path, {"num_examples": 1}).check_example_corpora()


class _ChatTokenizer:
    chat_template = "some template"
    pad_token_id = 0

    def apply_chat_template(self, messages, add_generation_prompt, tokenize, return_dict):
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"

    def __call__(self, prompts, return_tensors, padding, add_special_tokens) -> BatchEncoding:
        return BatchEncoding({"input_ids": torch.zeros((len(prompts), 3), dtype=torch.long)})

    def decode(self, token_ids, skip_special_tokens) -> str:
        return f"translation {int(token_ids[0])}"


class _ChatTokenizerConfig(LocalLLMConfig):
    """Tokenizes without downloading the tokenizer of a real model."""

    def get_hf_tokenizer(self):
        return _ChatTokenizer()


class _NumberingModel:
    """Generates the sequences 1, 2, 3, ... in turn."""

    device = torch.device("cpu")

    def eval(self):
        return self

    def to(self, device):
        return self

    def generate(self, input_ids, num_return_sequences, **kwargs):
        prompts = input_ids.repeat_interleave(num_return_sequences, dim=0)
        new_tokens = torch.arange(1, len(prompts) + 1).unsqueeze(1)
        return SimpleNamespace(sequences=torch.cat([prompts, new_tokens], dim=1))


class _FailingModel(_NumberingModel):
    def generate(self, input_ids, num_return_sequences, **kwargs):
        raise RuntimeError("out of memory")


class _FixedModelProvider(CausalLMProvider):
    def __init__(self, model) -> None:
        self._model = model

    def create_model_for_training(self):
        return self._model

    def create_model_for_inference(self, checkpoint_path):
        return self._model


class _FixedModelProviderFactory(CausalLMProviderFactory):
    def __init__(self, model) -> None:
        self._model = model

    def create(self, config, mixed_precision):
        return _FixedModelProvider(self._model)


def _translate_saving_prompts(tmp_path: Path, sources: List[str], model=None, **infer) -> str:
    config = _ChatTokenizerConfig(
        tmp_path,
        {
            "data": {"corpus_pairs": [], "lang_codes": {"en": "English", "es": "Spanish"}},
            "model": "a-local-model",
            "infer": infer,
        },
        SilNlpEnv.create_environment_with_mt_dir(tmp_path),
    )
    factory = _FixedModelProviderFactory(model if model is not None else _NumberingModel())
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as request_log:
        local_model = config.create_model(pretrained_model_provider_factory=factory, request_log=request_log)
        list(local_model.translate(sources, "en", "es", produce_multiple_translations=infer.get("num_drafts", 1) > 1))
    return (tmp_path / "llm_prompts.txt").read_text(encoding="utf-8")


def test_a_local_prompt_is_saved_as_its_chat_template_renders_it(tmp_path):
    saved = _translate_saving_prompts(tmp_path, ["one"])

    [prompt] = re.findall(r"^----- prompt -+\n(.*?)\n\n----- response", saved, re.MULTILINE | re.DOTALL)
    assert "<user>" in prompt
    assert "one" in prompt
    assert prompt.endswith("<assistant>")


def test_each_local_prompt_of_a_batch_is_saved_with_its_own_response(tmp_path):
    saved = _translate_saving_prompts(tmp_path, ["one", "two"], infer_batch_size=2)

    assert re.findall(r"^----- response -+\n(.*)$", saved, re.MULTILINE) == ["translation 1", "translation 2"]


def test_a_local_prompt_is_saved_with_all_of_its_drafts(tmp_path):
    saved = _translate_saving_prompts(tmp_path, ["one"], num_drafts=2, num_beams=2)

    assert re.findall(r"^----- response \d of 2 -+\n(.*)$", saved, re.MULTILINE) == ["translation 1", "translation 2"]


def test_a_local_prompt_is_labelled_as_translation_by_the_configured_model(tmp_path):
    saved = _translate_saving_prompts(tmp_path, ["one"])

    assert re.search(r"^Request type: +translation$", saved, re.MULTILINE)
    assert re.search(r"^Model: +a-local-model$", saved, re.MULTILINE)


def test_each_local_prompt_of_a_batch_that_fails_is_saved_with_the_error(tmp_path):
    with pytest.raises(RuntimeError, match="out of memory"):
        _translate_saving_prompts(tmp_path, ["one", "two"], _FailingModel(), infer_batch_size=2)

    saved = (tmp_path / "llm_prompts.txt").read_text(encoding="utf-8")
    assert saved.count("RuntimeError: out of memory") == 2
