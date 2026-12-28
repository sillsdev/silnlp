import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

from machine.corpora import ParatextTextCorpus, ScriptureRef, TextRow
from machine.scripture import ORIGINAL_VERSIFICATION, VerseRef


@dataclass(frozen=True)
class Pericope:
    start: str
    heading: str


class Pericopes:
    """Pericopes delimited by a project's section headings (\\s, \\s1, ...), keyed by original versification."""

    def __init__(self, rows: Iterable[TextRow]) -> None:
        section_heading_marker = re.compile(r"^s\d?$")
        self._pericope_by_verse: Dict[str, Pericope] = {}
        current: Optional[Pericope] = None
        current_book = ""
        pending_heading: Optional[str] = None
        for row in rows:
            ref: ScriptureRef = row.ref
            if len(ref.path) > 0:
                if section_heading_marker.match(ref.path[-1].name) and len(row.text.strip()) > 0:
                    pending_heading = row.text.strip()
                continue
            vref = ref.change_versification(ORIGINAL_VERSIFICATION).verse_ref
            if pending_heading is not None or current is None or vref.book != current_book:
                current = Pericope(str(vref), pending_heading or "")
                current_book = vref.book
                pending_heading = None
            self._pericope_by_verse.setdefault(str(vref), current)

    @staticmethod
    def from_paratext_project(project_dir: Path) -> "Pericopes":
        corpus = ParatextTextCorpus(str(project_dir), include_all_text=True)
        with corpus.get_rows() as rows:
            return Pericopes(rows)

    def find(self, vref: VerseRef) -> Optional[Pericope]:
        return self._pericope_by_verse.get(str(vref))
