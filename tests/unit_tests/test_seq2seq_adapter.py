import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from transformers import M2M100Config, M2M100ForConditionalGeneration, PreTrainedModel

from silnlp.nmt.seq2seq_adapter import AdapterCheckpoint, FinetuneMethod, LowRankAdapter

PRETRAINED_VOCAB_SIZE = 300
RESIZED_VOCAB_SIZE = 312
ADDED_TOKEN_ID = 305
PRETRAINED_TOKEN_ID = 7


def adapter_settings() -> dict:
    return {"rank": 4, "alpha": 8, "dropout": 0.0, "target_modules": "all-linear", "modules_to_save": None}


def create_pretrained_model() -> M2M100ForConditionalGeneration:
    torch.manual_seed(0)
    config = M2M100Config(
        vocab_size=PRETRAINED_VOCAB_SIZE,
        d_model=32,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        max_position_embeddings=64,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
        decoder_start_token_id=2,
        dropout=0.0,
        attention_dropout=0.0,
    )
    model = M2M100ForConditionalGeneration(config)
    model.eval()
    return model


def create_resized_model() -> M2M100ForConditionalGeneration:
    model = create_pretrained_model()
    model.resize_token_embeddings(RESIZED_VOCAB_SIZE)
    return model


def compute_logits(model: torch.nn.Module) -> torch.Tensor:
    with torch.no_grad():
        return model(
            input_ids=torch.tensor([[5, ADDED_TOKEN_ID, PRETRAINED_TOKEN_ID, 2]]),
            decoder_input_ids=torch.tensor([[2, ADDED_TOKEN_ID, 9]]),
        ).logits


def embed(model: PreTrainedModel, token_id: int) -> torch.Tensor:
    with torch.no_grad():
        return model.get_input_embeddings()(torch.tensor([token_id])).clone()


def train_one_step(model: torch.nn.Module, token_id: int = ADDED_TOKEN_ID) -> None:
    model.train()
    optimizer = torch.optim.SGD([parameter for parameter in model.parameters() if parameter.requires_grad], lr=1.0)
    loss = model(
        input_ids=torch.tensor([[5, token_id, PRETRAINED_TOKEN_ID, 2]]),
        labels=torch.tensor([[token_id, PRETRAINED_TOKEN_ID, 2]]),
    ).loss
    loss.backward()
    optimizer.step()
    model.eval()


def save_trained_adapter(path: Path) -> torch.Tensor:
    adapter_model = LowRankAdapter(adapter_settings(), use_dora=False).attach(
        create_resized_model(), PRETRAINED_VOCAB_SIZE
    )
    train_one_step(adapter_model)
    adapter_model.save_pretrained(str(path), save_embedding_layers=False)
    return compute_logits(adapter_model)


def test_full_finetune_method_creates_no_adapter():
    assert FinetuneMethod("full").create_adapter(adapter_settings()) is None


def test_lora_finetune_method_creates_an_adapter():
    assert isinstance(FinetuneMethod("lora").create_adapter(adapter_settings()), LowRankAdapter)


def test_unknown_finetune_method_is_rejected():
    with pytest.raises(ValueError, match="qlora"):
        FinetuneMethod("qlora")


def test_attached_adapter_leaves_pretrained_weights_unchanged():
    pretrained_model = create_resized_model()
    pretrained_logits = compute_logits(pretrained_model)

    adapter_model = LowRankAdapter(adapter_settings(), use_dora=False).attach(pretrained_model, PRETRAINED_VOCAB_SIZE)
    train_one_step(adapter_model)

    with adapter_model.disable_adapter():
        assert torch.equal(compute_logits(adapter_model), pretrained_logits)
    assert not torch.allclose(compute_logits(adapter_model), pretrained_logits)


def test_attached_adapter_trains_rows_added_to_the_vocabulary():
    adapter_model = LowRankAdapter(adapter_settings(), use_dora=False).attach(
        create_resized_model(), PRETRAINED_VOCAB_SIZE
    )
    base_model = adapter_model.get_base_model()
    added_row = embed(base_model, ADDED_TOKEN_ID)
    pretrained_row = embed(base_model, PRETRAINED_TOKEN_ID)

    train_one_step(adapter_model)

    assert not torch.allclose(embed(base_model, ADDED_TOKEN_ID), added_row)
    assert torch.equal(embed(base_model, PRETRAINED_TOKEN_ID), pretrained_row)


def test_adapter_without_added_rows_trains_no_vocabulary_rows():
    adapter_model = LowRankAdapter(adapter_settings(), use_dora=False).attach(
        create_pretrained_model(), PRETRAINED_VOCAB_SIZE
    )
    base_model = adapter_model.get_base_model()
    rows = base_model.get_input_embeddings().weight.detach().clone()

    train_one_step(adapter_model, token_id=PRETRAINED_TOKEN_ID + 1)

    assert torch.equal(base_model.get_input_embeddings().weight, rows)


def test_dora_adapter_learns_weight_magnitudes():
    adapter_model = LowRankAdapter(adapter_settings(), use_dora=True).attach(
        create_pretrained_model(), PRETRAINED_VOCAB_SIZE
    )

    assert any("lora_magnitude_vector" in name for name, _ in adapter_model.named_parameters())


def test_saved_adapter_holds_no_embedding_matrix(tmp_path: Path):
    save_trained_adapter(tmp_path)

    with (tmp_path / "adapter_config.json").open("r", encoding="utf-8") as file:
        adapter_config = json.load(file)
    assert adapter_config["trainable_token_indices"] == list(range(PRETRAINED_VOCAB_SIZE, RESIZED_VOCAB_SIZE))
    tensors = load_file(str(tmp_path / "adapter_model.safetensors"))
    assert all("lora_" in name or "trainable_tokens_delta" in name for name in tensors)


def test_directory_with_adapter_config_is_an_adapter_checkpoint(tmp_path: Path):
    save_trained_adapter(tmp_path)

    assert AdapterCheckpoint(tmp_path).exists()


def test_directory_without_adapter_config_is_not_an_adapter_checkpoint(tmp_path: Path):
    create_pretrained_model().save_pretrained(str(tmp_path))

    assert not AdapterCheckpoint(tmp_path).exists()


def test_adapter_checkpoint_merged_into_pretrained_model_reproduces_trained_model(tmp_path: Path):
    trained_logits = save_trained_adapter(tmp_path)

    merged_model = AdapterCheckpoint(tmp_path).merge_into(create_pretrained_model())

    assert torch.allclose(compute_logits(merged_model), trained_logits, atol=1e-5)


def test_merged_model_has_no_adapter_layers(tmp_path: Path):
    save_trained_adapter(tmp_path)

    merged_model = AdapterCheckpoint(tmp_path).merge_into(create_pretrained_model())

    assert isinstance(merged_model, M2M100ForConditionalGeneration)
    assert not any("lora_" in name or "token_adapter" in name for name, _ in merged_model.named_parameters())


def test_merged_model_keeps_dtype_of_pretrained_model(tmp_path: Path):
    save_trained_adapter(tmp_path)

    merged_model = AdapterCheckpoint(tmp_path).merge_into(create_pretrained_model().to(torch.float16))

    assert merged_model.dtype == torch.float16
