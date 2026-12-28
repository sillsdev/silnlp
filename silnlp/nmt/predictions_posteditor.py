import logging
from abc import ABC, abstractmethod
from contextlib import ExitStack
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from machine.scripture import ORIGINAL_VERSIFICATION, VerseRef

from ..common.corpus import load_corpus, write_corpus
from ..common.context_verses import TrainingCorpus
from ..common.posteditor import DraftPosteditor, PosteditConfig, DraftPosteditorFactory, SegmentPosteditorFactory
from .config import Config
from .postedit_experiment_data import PosteditExperimentData
from .tokenizer import Tokenizer

LOGGER = logging.getLogger(__name__)


class DraftReader(ABC):
    @abstractmethod
    def read(self, predictions_path: Path, num_verses: int) -> List[str]:
        pass


class PredictionsFileReader(DraftReader):
    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tokenizer = tokenizer

    def read(self, predictions_path: Path, num_verses: int) -> List[str]:
        return [self._tokenizer.detokenize(line) for line in load_corpus(predictions_path)]


class PlaceholderDraftReader(DraftReader):
    """For a model whose drafts are placeholders it never writes, as in a dry run of a hosted LLM."""

    def read(self, predictions_path: Path, num_verses: int) -> List[str]:
        return [""] * num_verses


class PredictionsPosteditor:
    def __init__(
        self,
        config: Config,
        draft_reader: DraftReader,
        postedit_config: PosteditConfig,
        segment_posteditor_factory: SegmentPosteditorFactory,
    ) -> None:
        self._config = config
        self._draft_reader = draft_reader
        self._postedit_config = postedit_config
        self._segment_posteditor_factory = segment_posteditor_factory

    def postedited_file_name(self, predictions_file_name: str) -> str:
        # Inside the name rather than at its end, which holds the step and draft index
        suffix = self._postedit_config.get_postedit_suffix()
        return predictions_file_name.replace("trg-predictions", "trg-predictions" + suffix, 1)

    def options_label(self) -> str:
        return self._postedit_config.get_options_label()

    def is_already_postedited(self, predictions_file_name: str) -> bool:
        postedited_path = self._path(self.postedited_file_name(predictions_file_name))
        predictions_path = self._path(predictions_file_name)
        # Predictions translated again since they were postedited, or still to be translated, need postediting again
        return (
            postedited_path.is_file()
            and predictions_path.is_file()
            and postedited_path.stat().st_mtime >= predictions_path.stat().st_mtime
        )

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
            if force
            or self._segment_posteditor_factory.should_postedit(self.is_already_postedited(predictions_file_name))
        ]
        if len(unedited) == 0:
            return
        draft_posteditor_factory = DraftPosteditorFactory(
            self._config.infer.get("posteditor") or {}, self._segment_posteditor_factory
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
                        draft_posteditor_factory.create_posteditor(src_iso, trg_iso, training_corpus, source_verses)
                    )
                LOGGER.info(f"Post-editing {predictions_file_name}")
                sources = self._read(self._config.test_src_detok_filename(src_iso, trg_iso))
                drafts = self._draft_reader.read(self._path(predictions_file_name), len(sources))
                verse_refs = [self._verse_ref_to_postedit(vref, books) for vref in self._read(vref_file_name)]
                postedited = posteditors[(src_iso, trg_iso)].postedit(verse_refs, sources, drafts)
                if posteditors[(src_iso, trg_iso)].produces_postedits():
                    write_corpus(self._path(self.postedited_file_name(predictions_file_name)), postedited)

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
