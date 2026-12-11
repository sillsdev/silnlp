from typing import Any, cast

from safetensors.torch import load_file
from transformers import AutoModelForSeq2SeqLM, PreTrainedModel

from silnlp.nmt.config_utils import load_config
from silnlp.nmt.seq2seq_config import (
    PreTrainedModelProvider,
    PreTrainedModelProviderFactory,
    Seq2SeqConfig,
    Seq2SeqNMTModel,
)
from tests.utils.nmt_test_utils import (
    TRAIN_OUTPUT_PATTERNS,
    create_model_with_mock_pretrained_model,
    delete_generated_paths,
    set_up_environment,
)

EXPERIMENT_NAME = "test_train_lora"
MAX_STEPS = 2


class TinyPretrainedModelProvider(PreTrainedModelProvider):
    def create_model_for_training(self, model_name: str, model_config: Any, device_map: Any) -> PreTrainedModel:
        return AutoModelForSeq2SeqLM.from_pretrained("hf-internal-testing/tiny-random-nllb", token=False)

    def create_model_for_inference(self, model_name: str) -> PreTrainedModel:
        return AutoModelForSeq2SeqLM.from_pretrained("hf-internal-testing/tiny-random-nllb", token=False)


class TinyPretrainedModelProviderFactory(PreTrainedModelProviderFactory):
    def create_pretrained_model_provider(
        self, config: Seq2SeqConfig, mixed_precision: bool = False
    ) -> PreTrainedModelProvider:
        return TinyPretrainedModelProvider()


def train_adapter() -> Seq2SeqNMTModel:
    config = load_config(EXPERIMENT_NAME, set_up_environment())
    model = create_model_with_mock_pretrained_model(config, TinyPretrainedModelProviderFactory())
    config.set_seed()
    model.train()
    return cast(Seq2SeqNMTModel, model)


def test_adapter_training_saves_only_the_adapter():
    exp_dir = set_up_environment().get_mt_exp_dir(EXPERIMENT_NAME)
    delete_generated_paths(exp_dir, TRAIN_OUTPUT_PATTERNS)

    train_adapter()

    checkpoint_dir = exp_dir / "run" / f"checkpoint-{MAX_STEPS}"
    assert (checkpoint_dir / "adapter_config.json").is_file()
    assert not (checkpoint_dir / "model.safetensors").exists()
    tensors = load_file(str(checkpoint_dir / "adapter_model.safetensors"))
    assert all("lora_" in name or "trainable_tokens_delta" in name for name in tensors)
    delete_generated_paths(exp_dir, TRAIN_OUTPUT_PATTERNS)


def test_adapter_checkpoint_translates():
    exp_dir = set_up_environment().get_mt_exp_dir(EXPERIMENT_NAME)
    delete_generated_paths(exp_dir, TRAIN_OUTPUT_PATTERNS)
    model = train_adapter()

    translations = list(model.translate(["In the beginning.", "Grace to you."], "en", "es"))

    assert len(translations) == 2
    delete_generated_paths(exp_dir, TRAIN_OUTPUT_PATTERNS)
