import logging
from pathlib import Path
from typing import FrozenSet, List, Set

import pandas as pd
from machine.scripture import ALL_BOOK_IDS, book_id_to_number, is_nt, is_ot

from .collect_verse_counts import collect_verse_counts
from .environment import SilNlpEnv


class VerseCountCollector:
    def __init__(self, scripture_dir: Path, environment: SilNlpEnv) -> None:
        self._scripture_dir = scripture_dir
        self._environment = environment

    def collect(self, stems: List[str], output_folder: Path) -> Path:
        # collect_verse_counts counts only the files missing from the shared verse_counts.csv.
        collect_verse_counts(
            self._scripture_dir, output_folder, ";".join(f"{stem}.txt" for stem in stems), environment=self._environment
        )
        return output_folder / "verse_counts.csv"


class VerseCounts:
    def __init__(self, verse_counts_file: Path) -> None:
        table = pd.read_csv(verse_counts_file, index_col="file")
        book_ids = [book for book in ALL_BOOK_IDS if is_ot(book_id_to_number(book)) or is_nt(book_id_to_number(book))]
        self._books = [book for book in book_ids if book in table.columns]
        self._counts = table[self._books].fillna(0)
        self._complete = self._counts.loc["complete"]
        self._counts = self._counts.drop(index="complete")
        self._complete_fraction = 0.98

    def has_verses(self, stem: str) -> bool:
        # collect_verse_counts gives files under 41 KB a row of zeros instead of counting them.
        return stem in self._counts.index and self.total(stem) > 0

    def complete_books(self, stem: str) -> FrozenSet[str]:
        row = self._counts.loc[stem]
        return frozenset(
            book
            for book in self._books
            if self._complete[book] > 0 and row[book] >= self._complete_fraction * self._complete[book]
        )

    def books_with_verses(self, stem: str) -> FrozenSet[str]:
        row = self._counts.loc[stem]
        return frozenset(book for book in self._books if row[book] > 0)

    def total(self, stem: str) -> int:
        return int(self._counts.loc[stem].sum())


class TargetCoverageFilter:
    def __init__(self, collector: VerseCountCollector, output_folder: Path, logger: logging.Logger) -> None:
        self._collector = collector
        self._output_folder = output_folder
        self._logger = logger
        self._few_verses = 3500

    def keep_useful(self, sources: List[str], targets: List[str]) -> List[str]:
        counts = VerseCounts(self._collector.collect(sorted(set(sources) | set(targets)), self._output_folder))
        counted_targets = [target for target in targets if counts.has_verses(target)]
        for target in sorted(set(targets) - set(counted_targets)):
            self._logger.warning(f"No verse counts for target {target}, so it does not limit the sources.")
        if not counted_targets:
            return sources

        target_books: Set[str] = set()
        needed_books: Set[str] = set()
        for target in counted_targets:
            target_books |= counts.complete_books(target)
            # Training verses are already scarce, so the source must not reduce them further.
            if counts.total(target) < self._few_verses:
                needed_books |= counts.books_with_verses(target)

        return [source for source in sources if self._is_useful(counts, source, target_books, needed_books)]

    def _is_useful(self, counts: VerseCounts, source: str, target_books: Set[str], needed_books: Set[str]) -> bool:
        if not counts.has_verses(source):
            return False
        complete = counts.complete_books(source)
        return needed_books <= complete and bool(complete - target_books)
