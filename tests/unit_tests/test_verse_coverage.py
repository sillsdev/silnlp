import logging
from pathlib import Path
from typing import Dict, List

from silnlp.common.verse_coverage import TargetCoverageFilter, VerseCountCollector


class TableCollector(VerseCountCollector):
    def __init__(self, rows: Dict[str, Dict[str, int]]) -> None:
        self._books = ["GEN", "EXO", "MRK", "LUK", "JHN"]
        self._rows = {"complete": {"GEN": 1533, "EXO": 1213, "MRK": 678, "LUK": 1151, "JHN": 879}, **rows}

    def collect(self, stems: List[str], output_folder: Path) -> Path:
        path = output_folder / "verse_counts.csv"
        lines = ["file," + ",".join(self._books)]
        for stem in ["complete"] + stems:
            if stem in self._rows:
                lines.append(stem + "," + ",".join(str(self._rows[stem].get(book, 0)) for book in self._books))
        path.write_text("\n".join(lines) + "\n")
        return path


def kept(tmp_path: Path, rows: Dict[str, Dict[str, int]], sources: List[str], targets: List[str]) -> List[str]:
    coverage_filter = TargetCoverageFilter(TableCollector(rows), tmp_path, logging.getLogger(__name__))
    return coverage_filter.keep_useful(sources, targets)


def large_target() -> Dict[str, int]:
    return {"GEN": 1533, "LUK": 1151, "JHN": 879, "MRK": 100}


def test_source_with_a_complete_book_outside_the_target_is_kept(tmp_path: Path) -> None:
    rows = {"xyz-Target": large_target(), "xyz-Source": {"EXO": 1213, "MRK": 678}}

    assert kept(tmp_path, rows, ["xyz-Source"], ["xyz-Target"]) == ["xyz-Source"]


def test_source_whose_complete_books_are_all_in_the_target_is_excluded(tmp_path: Path) -> None:
    rows = {"xyz-Target": large_target(), "xyz-Source": {"GEN": 1533, "LUK": 1151}}

    assert kept(tmp_path, rows, ["xyz-Source"], ["xyz-Target"]) == []


def test_book_with_97_percent_of_verses_is_not_complete(tmp_path: Path) -> None:
    rows = {"xyz-Target": large_target(), "xyz-Source": {"EXO": 1176}}

    assert kept(tmp_path, rows, ["xyz-Source"], ["xyz-Target"]) == []


def test_book_with_98_percent_of_verses_is_complete(tmp_path: Path) -> None:
    rows = {"xyz-Target": large_target(), "xyz-Source": {"EXO": 1189}}

    assert kept(tmp_path, rows, ["xyz-Source"], ["xyz-Target"]) == ["xyz-Source"]


def test_small_target_excludes_a_source_that_lacks_one_of_its_books(tmp_path: Path) -> None:
    rows = {
        "xyz-Target": {"MRK": 300},
        "xyz-HasMark": {"GEN": 1533, "MRK": 678},
        "xyz-NoMark": {"GEN": 1533, "MRK": 400},
    }

    assert kept(tmp_path, rows, ["xyz-HasMark", "xyz-NoMark"], ["xyz-Target"]) == ["xyz-HasMark"]


def test_large_target_does_not_require_its_books_in_the_source(tmp_path: Path) -> None:
    rows = {"xyz-Target": large_target(), "xyz-Source": {"EXO": 1213}}

    assert kept(tmp_path, rows, ["xyz-Source"], ["xyz-Target"]) == ["xyz-Source"]


def test_source_with_no_counts_row_is_excluded(tmp_path: Path) -> None:
    rows = {"xyz-Target": large_target()}

    assert kept(tmp_path, rows, ["xyz-Source"], ["xyz-Target"]) == []


def test_source_with_a_row_of_zeros_is_excluded(tmp_path: Path) -> None:
    rows = {"xyz-Target": large_target(), "xyz-Source": {}}

    assert kept(tmp_path, rows, ["xyz-Source"], ["xyz-Target"]) == []


def test_target_with_no_counts_does_not_limit_the_sources(tmp_path: Path) -> None:
    rows = {"xyz-Source": {"GEN": 1533}}

    assert kept(tmp_path, rows, ["xyz-Source"], ["xyz-Target"]) == ["xyz-Source"]


def test_no_target_keeps_every_source(tmp_path: Path) -> None:
    rows = {"xyz-Source": {"GEN": 1533}}

    assert kept(tmp_path, rows, ["xyz-Source"], []) == ["xyz-Source"]
