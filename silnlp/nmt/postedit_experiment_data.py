import logging
from typing import List

from machine.scripture import ORIGINAL_VERSIFICATION, VerseRef

from ..common.context_verses import SourceVerse, VerseRow
from ..common.corpus import load_corpus
from .config import Config

LOGGER = logging.getLogger(__name__)


class PosteditExperimentData:
    def __init__(self, config: Config) -> None:
        self._config = config

    def load_training_rows(self) -> List[VerseRow]:
        self._check_supported()
        paths = [
            self._config.exp_dir / file_name
            for file_name in (
                self._config.train_vref_filename(),
                self._config.train_src_detok_filename(),
                self._config.train_trg_detok_filename(),
            )
        ]
        rows: List[VerseRow] = []
        if all(path.is_file() for path in paths):
            # Rows without a vref, such as terms, have no target to show, and examples are kept to verses. Terms come
            # last, with two vref lines for each line of the other files, so zip drops the extra vref lines.
            rows = [
                VerseRow(VerseRef.from_string(vref, ORIGINAL_VERSIFICATION), source, target)
                for vref, source, target in zip(*(load_corpus(path) for path in paths))
                if vref.strip()
            ]
        if len(rows) == 0:
            LOGGER.warning("There is no training data, so post-editing has no examples or training targets.")
        return rows

    def load_source_verses(self) -> List[SourceVerse]:
        self._check_supported()
        source_file = self._config.corpus_pairs[0].src_files[0]
        if not source_file.path.is_file():
            LOGGER.warning(f"{source_file.path} wasn't found, so only the text being post-edited can be context.")
            return []
        verses: List[SourceVerse] = []
        for vref, source in zip(
            load_corpus(source_file.environment.assets_dir / "vref.txt"), load_corpus(source_file.path)
        ):
            verse_ref = VerseRef.from_string(vref, ORIGINAL_VERSIFICATION)
            if source != "<range>":
                verses.append(SourceVerse(verse_ref, source))
            elif (
                len(verses) > 0
                and verses[-1].verse_ref.book_num == verse_ref.book_num
                and verses[-1].verse_ref.chapter_num == verse_ref.chapter_num
            ):
                # A range's text is on the line of its first verse, and the lines of its other verses are marked
                range_start = verses[-1].verse_ref.copy()
                range_start.simplify()
                verses[-1] = SourceVerse(VerseRef.from_range(range_start, verse_ref), verses[-1].text)
        return [verse for verse in verses if verse.text not in ("", "...")]

    def is_supported(self) -> bool:
        # Otherwise a verse can have several training rows, in different projects, languages or directions, and the
        # training files don't say which is which
        corpus_pairs = self._config.corpus_pairs
        return (
            len(corpus_pairs) == 1
            and corpus_pairs[0].is_scripture
            and len(corpus_pairs[0].src_files) == 1
            and len(corpus_pairs[0].trg_files) == 1
            and not self._config.mirror
        )

    def _check_supported(self) -> None:
        if not self.is_supported():
            raise ValueError(
                "Post-editing only supports experiments with one Scripture corpus pair, of one source project and "
                "one target project, and without mirror set, for now."
            )
