import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from machine.scripture import ALL_BOOK_IDS, book_id_to_number, is_nt, is_ot


class PartialScriptureStems:
    """Recognises extract files that are not a human translation of the Bible, such as single books or word lists."""

    def __init__(self) -> None:
        self._excluded_words = ("xri", "names", "term", "words", "test", "_ai", "600m", "1.3b", "3.3b")
        book_ids = [book for book in ALL_BOOK_IDS if is_ot(book_id_to_number(book)) or is_nt(book_id_to_number(book))]
        self._book_id = re.compile(r"(?<![A-Za-z])(" + "|".join(book_ids) + r")(?![A-Za-z])")

    def reason_to_exclude(self, stem: str) -> Optional[str]:
        lower_stem = stem.lower()
        for word in self._excluded_words:
            if word in lower_stem:
                return f"contains '{word}'"
        book_id = self._book_id_after_project_name(stem)
        if book_id:
            return f"contains book code {book_id}"
        return None

    def _book_id_after_project_name(self, stem: str) -> Optional[str]:
        project_part = stem.split("-", 1)[-1]
        # Ignore a code that starts the project name: some projects are named after a book, such as HEB or MAL.
        return next((match.group(1) for match in self._book_id.finditer(project_part) if match.start() > 0), None)


class LatestDatedStems:
    """Keeps only the newest of several extracts that differ only in their _YYYY_MM_DD date."""

    def __init__(self) -> None:
        self._date = re.compile(r"_(\d{4}_\d{2}_\d{2})(?=$|[-_.])")

    def superseded(self, stems: List[str]) -> Dict[str, str]:
        """Map each superseded stem to the newer stem that replaces it."""
        newest: Dict[str, Tuple[str, str]] = {}
        dated: List[Tuple[str, str, str]] = []
        for stem in stems:
            match = self._date.search(stem)
            if not match:
                continue
            undated = stem[: match.start()] + stem[match.end() :]
            date = match.group(1)
            dated.append((stem, undated, date))
            if undated not in newest or date > newest[undated][1]:
                newest[undated] = (stem, date)
        return {stem: newest[undated][0] for stem, undated, _ in dated if newest[undated][0] != stem}


class AlignmentSourceFilter:
    def __init__(self, partial_stems: PartialScriptureStems, latest_stems: LatestDatedStems, logger: logging.Logger):
        self._partial_stems = partial_stems
        self._latest_stems = latest_stems
        self._logger = logger

    def keep_useful(self, files: List[Path]) -> List[Path]:
        kept = []
        for file in sorted(files):
            reason = self._partial_stems.reason_to_exclude(file.stem)
            if reason:
                self._logger.info(f"Excluding {file.stem}: {reason}")
            else:
                kept.append(file)

        superseded = self._latest_stems.superseded([file.stem for file in kept])
        for stem, newer_stem in sorted(superseded.items()):
            self._logger.info(f"Excluding {stem}: superseded by {newer_stem}")
        return [file for file in kept if file.stem not in superseded]
