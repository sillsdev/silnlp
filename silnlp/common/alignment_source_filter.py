import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

from machine.scripture import ALL_BOOK_IDS, book_id_to_number, is_nt, is_ot


class PartialScriptureStems:
    """Recognises extract files that are not a human translation of the Bible, such as single books or word lists."""

    def __init__(self) -> None:
        self._excluded_words = ("xri", "names", "term", "words", "test", "_ai", "600m", "1.3b", "3.3b")
        book_ids = [book for book in ALL_BOOK_IDS if is_ot(book_id_to_number(book)) or is_nt(book_id_to_number(book))]
        self._book_id = re.compile(r"(?<![A-Za-z])(" + "|".join(book_ids) + r")(?![A-Za-z])")

    def is_partial(self, stem: str) -> bool:
        lower_stem = stem.lower()
        return any(word in lower_stem for word in self._excluded_words) or self._has_book_id_after_project_name(stem)

    def _has_book_id_after_project_name(self, stem: str) -> bool:
        project_part = stem.split("-", 1)[-1]
        # Ignore a code that starts the project name: some projects are named after a book, such as HEB or MAL.
        return any(match.start() > 0 for match in self._book_id.finditer(project_part))


class DatedCopies:
    """Finds extracts whose names hold a date, such as _2024_07_03, _2025-02-24, _20250708 or _9_1_2025."""

    def __init__(self, keep_latest: bool) -> None:
        self._keep_latest = keep_latest
        self._date = re.compile(
            r"(?<!\d)(?:"
            r"(?P<year>(?:19|20)\d{2})[-_.](?P<month>\d{1,2})[-_.](?P<day>\d{1,2})"
            r"|(?P<packed_year>20\d{2})(?P<packed_month>[01]\d)(?P<packed_day>[0-3]\d)"
            r"|(?P<first>\d{1,2})_(?P<second>\d{1,2})_(?P<short_year>(?:20)?\d{2})"
            r")(?!\d)"
        )

    def to_exclude(self, stems: List[str]) -> Set[str]:
        newest: Dict[str, Tuple[str, Tuple[int, int, int]]] = {}
        dated: List[Tuple[str, str]] = []
        for stem in stems:
            # Search after the ISO code so that a code such as "2024" never counts as part of a date.
            iso_end = stem.find("-") + 1
            match = self._date.search(stem, iso_end)
            if not match:
                continue
            undated = stem[: match.start()] + stem[match.end() :]
            date = self._sortable(match)
            dated.append((stem, undated))
            if undated not in newest or date > newest[undated][1]:
                newest[undated] = (stem, date)
        if not self._keep_latest:
            return {stem for stem, _ in dated}
        return {stem for stem, undated in dated if newest[undated][0] != stem}

    def _sortable(self, match: "re.Match[str]") -> Tuple[int, int, int]:
        if match.group("year"):
            return int(match.group("year")), int(match.group("month")), int(match.group("day"))
        if match.group("packed_year"):
            return int(match.group("packed_year")), int(match.group("packed_month")), int(match.group("packed_day"))
        year = int(match.group("short_year"))
        # The order of day and month is unknown in this form, so keep them as written.
        return year + 2000 if year < 100 else year, int(match.group("first")), int(match.group("second"))


class AlignmentSourceFilter:
    def __init__(self, partial_stems: PartialScriptureStems, dated_copies: DatedCopies):
        self._partial_stems = partial_stems
        self._dated_copies = dated_copies

    def keep_useful(self, files: List[Path]) -> List[Path]:
        kept = [file for file in sorted(files) if not self._partial_stems.is_partial(file.stem)]
        dated = self._dated_copies.to_exclude([file.stem for file in kept])
        return [file for file in kept if file.stem not in dated]
