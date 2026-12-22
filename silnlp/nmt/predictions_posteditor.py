import logging
from contextlib import ExitStack
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from machine.scripture import ORIGINAL_VERSIFICATION, VerseRef

from ..common.corpus import load_corpus, write_corpus
from ..common.context_verses import TrainingCorpus
from ..common.llm_request_log import LLMRequestLog
from ..common.posteditor import DraftPosteditor, OpenRouterClientFactory, PosteditConfig, PosteditorFactory
from .config import Config
from .postedit_experiment_data import PosteditExperimentData
from .tokenizer import Tokenizer

LOGGER = logging.getLogger(__name__)


class PredictionsPosteditor:
    def __init__(
        self,
        config: Config,
        tokenizer: Tokenizer,
        postedit_config: PosteditConfig,
        completion_client_factory: OpenRouterClientFactory,
        request_log: LLMRequestLog,
    ) -> None:
        self._config = config
        self._tokenizer = tokenizer
        self._postedit_config = postedit_config
        self._completion_client_factory = completion_client_factory
        self._request_log = request_log

    def postedited_file_name(self, predictions_file_name: str) -> str:
        # Inside the name rather than at its end, which holds the step and draft index
        suffix = self._postedit_config.get_postedit_suffix()
        return predictions_file_name.replace("trg-predictions", "trg-predictions" + suffix, 1)

    def options_label(self) -> str:
        return self._postedit_config.get_options_label()

    def postedit(
        self,
        predictions_file_names: Sequence[str],
        vref_file_names: Sequence[str],
        pair_isos: Sequence[Tuple[str, str]],
        books: Dict[int, List[int]],
        force: bool,
    ) -> None:
        unedited = [
            (predictions_file_name, vref_file_name, pair_iso)
            for predictions_file_name, vref_file_name, pair_iso in zip(
                predictions_file_names, vref_file_names, pair_isos
            )
            if force or not self._is_postedited(predictions_file_name)
        ]
        if len(unedited) == 0:
            return
        posteditor_factory = PosteditorFactory(
            self._config.infer.get("posteditor") or {}, self._completion_client_factory, self._request_log
        )
        experiment_data = PosteditExperimentData(self._config)
        training_corpus = TrainingCorpus(experiment_data.load_training_rows())
        # The whole source text rather than the split sets, which leave out verses such as those without a target
        source_verses = experiment_data.load_source_verses()
        posteditors: Dict[Tuple[str, str], DraftPosteditor] = {}
        with ExitStack() as stack:
            for predictions_file_name, vref_file_name, (src_iso, trg_iso) in unedited:
                if (src_iso, trg_iso) not in posteditors:
                    posteditors[(src_iso, trg_iso)] = stack.enter_context(
                        posteditor_factory.create_posteditor(src_iso, trg_iso, training_corpus, source_verses)
                    )
                LOGGER.info(f"Post-editing {predictions_file_name}")
                drafts = [self._tokenizer.detokenize(line) for line in self._read(predictions_file_name)]
                sources = self._read(self._config.test_src_detok_filename(src_iso, trg_iso))
                verse_refs = [self._verse_ref_to_postedit(vref, books) for vref in self._read(vref_file_name)]
                postedited = posteditors[(src_iso, trg_iso)].postedit(verse_refs, sources, drafts)
                write_corpus(self._path(self.postedited_file_name(predictions_file_name)), postedited)

    def _is_postedited(self, predictions_file_name: str) -> bool:
        postedited_path = self._path(self.postedited_file_name(predictions_file_name))
        # Predictions translated again since they were postedited need postediting again
        return (
            postedited_path.is_file()
            and postedited_path.stat().st_mtime >= self._path(predictions_file_name).stat().st_mtime
        )

    def _verse_ref_to_postedit(self, vref: str, books: Dict[int, List[int]]) -> Optional[VerseRef]:
        if vref == "":
            return None
        verse_ref = VerseRef.from_string(vref, ORIGINAL_VERSIFICATION)
        # Verses outside the books being scored aren't worth paying to postedit
        return verse_ref if len(books) == 0 or verse_ref.book_num in books else None

    def _read(self, file_name: str) -> List[str]:
        return list(load_corpus(self._path(file_name)))

    def _path(self, file_name: str) -> Path:
        return self._config.exp_dir / file_name
