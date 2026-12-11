import logging
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

from transformers import PreTrainedModel

if TYPE_CHECKING:
    from peft import LoraConfig, PeftModel

LOGGER = logging.getLogger(__name__)


class FinetuneMethod:
    _FULL = "full"
    _LORA = "lora"
    _DORA = "dora"

    def __init__(self, name: str) -> None:
        self._name = name.lower()
        valid_names = (self._FULL, self._LORA, self._DORA)
        if self._name not in valid_names:
            raise ValueError(f"Unknown finetune_method '{name}'. Valid options: {', '.join(valid_names)}.")

    def create_adapter(self, settings: dict) -> Optional["LowRankAdapter"]:
        if self._name == self._FULL:
            return None
        return LowRankAdapter(settings, use_dora=self._name == self._DORA)


class LowRankAdapter:
    def __init__(self, settings: dict, use_dora: bool) -> None:
        self._settings = settings
        self._use_dora = use_dora

    def attach(self, model: PreTrainedModel, pretrained_vocab_size: int) -> "PeftModel":
        # Imported lazily so that only experiments that use an adapter pay the cost of importing peft.
        from peft import get_peft_model

        # Reentrant gradient checkpointing only backpropagates into layers whose inputs require gradients.
        model.enable_input_require_grads()
        added_rows = list(range(pretrained_vocab_size, model.get_input_embeddings().weight.shape[0]))
        peft_model = get_peft_model(model, self._create_lora_config(added_rows))
        trainable_count, total_count = peft_model.get_nb_trainable_parameters()
        LOGGER.info(
            f"Training a low-rank adapter: {trainable_count:,} of {total_count:,} parameters "
            f"({100 * trainable_count / total_count:.2f}%), including {len(added_rows)} added vocabulary rows"
        )
        return peft_model

    def _create_lora_config(self, added_rows: List[int]) -> "LoraConfig":
        from peft import LoraConfig, TaskType

        return LoraConfig(
            r=self._settings["rank"],
            lora_alpha=self._settings["alpha"],
            lora_dropout=self._settings["dropout"],
            target_modules=self._settings["target_modules"],
            modules_to_save=self._settings["modules_to_save"],
            # Rows added to the pretrained vocabulary start out untrained, and only the adapter is saved.
            trainable_token_indices=added_rows if len(added_rows) > 0 else None,
            use_dora=self._use_dora,
            bias="none",
            task_type=TaskType.SEQ_2_SEQ_LM,
        )


class AdapterCheckpoint:
    def __init__(self, path: Path) -> None:
        self._path = path

    def exists(self) -> bool:
        return (self._path / "adapter_config.json").is_file()

    def merge_into(self, base_model: PreTrainedModel) -> PreTrainedModel:
        from peft import PeftConfig, PeftModel

        added_rows: Optional[List[int]] = PeftConfig.from_pretrained(str(self._path)).trainable_token_indices
        if added_rows:
            # The adapter holds the trained values of the added rows, so their initial values don't matter.
            base_model.resize_token_embeddings(max(added_rows) + 1, mean_resizing=False)
        dtype = base_model.dtype
        merged_model = PeftModel.from_pretrained(base_model, str(self._path)).merge_and_unload()
        return merged_model.to(dtype)
