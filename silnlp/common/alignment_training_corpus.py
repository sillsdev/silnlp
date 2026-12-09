import logging
from pathlib import Path
from typing import List, Optional, Tuple

from .corpus import load_corpus

LOGGER = logging.getLogger(__name__)


class AlignmentTrainingCorpus:
    """Parallel text that the aligner learns from alongside a draft, which is too small to align well on its own."""

    def __init__(self, src_path: Path, trg_path: Path) -> None:
        self._src_path = src_path
        self._trg_path = trg_path
        self._sentences: Optional[Tuple[List[str], List[str]]] = None

    def append_to(self, src_sentences: List[str], trg_sentences: List[str]) -> Tuple[List[str], List[str]]:
        training_src_sentences, training_trg_sentences = self._load()
        return src_sentences + training_src_sentences, trg_sentences + training_trg_sentences

    def _load(self) -> Tuple[List[str], List[str]]:
        if self._sentences is None:
            if self._src_path.is_file() and self._trg_path.is_file():
                self._sentences = (list(load_corpus(self._src_path)), list(load_corpus(self._trg_path)))
            else:
                # An experiment that translates with the base model has never been preprocessed.
                LOGGER.warning(
                    f"No training data found at {self._src_path} and {self._trg_path}. "
                    "Markers will be placed using alignments learned from the draft alone."
                )
                self._sentences = ([], [])
        return self._sentences
