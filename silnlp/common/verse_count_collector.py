from pathlib import Path
from typing import List

from .collect_verse_counts import collect_verse_counts
from .environment import SilNlpEnv
from .verse_coverage import VerseCountCollector


class ScriptureVerseCountCollector(VerseCountCollector):
    def __init__(self, scripture_dir: Path, environment: SilNlpEnv) -> None:
        self._scripture_dir = scripture_dir
        self._environment = environment

    def collect(self, stems: List[str], output_folder: Path) -> Path:
        # collect_verse_counts counts only the files missing from the shared verse_counts.csv.
        collect_verse_counts(
            self._scripture_dir, output_folder, ";".join(f"{stem}.txt" for stem in stems), environment=self._environment
        )
        return output_folder / "verse_counts.csv"
