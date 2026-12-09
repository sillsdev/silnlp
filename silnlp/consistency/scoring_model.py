from typing import Union

import torch

from ..nmt.config import CheckpointType, Config
from ..nmt.seq2seq_config import Seq2SeqConfig, Seq2SeqNMTModel
from .translation_scorer import TranslationScorer


class ScoringModel(Seq2SeqNMTModel):
    @classmethod
    def create(cls, config: Config) -> "ScoringModel":
        if not isinstance(config, Seq2SeqConfig):
            raise ValueError(f"The consistency check needs a seq2seq experiment, not {type(config).__name__}.")
        return cls(config, mixed_precision=True, num_devices=1)

    def create_translation_scorer(self, ckpt: Union[CheckpointType, str, int]) -> TranslationScorer:
        tokenizer = self._config.get_tokenizer()
        model = self._create_inference_model(ckpt, tokenizer, self._config.test_src_lang, self._config.test_trg_lang)
        device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        return TranslationScorer(model, tokenizer, self._config.infer["infer_batch_size"], device)
