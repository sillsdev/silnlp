import csv
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from machine.scripture import VerseRef

from .alignment import AlignmentIndicators, VerseAligner
from .key_terms import KeyTermConsistency, KeyTermResult, TermList
from .verse_segments import VerseSegment


class AlignmentResult:
    def __init__(self, indicators: List[Dict[str, Tuple[float, float]]], key_terms: Optional[KeyTermResult]) -> None:
        self._indicators = indicators
        self._key_terms = key_terms

    def indicators_for(self, index: int) -> Dict[str, Tuple[float, float]]:
        return self._indicators[index]

    def write(self, output_dir: Path) -> None:
        if self._key_terms is None:
            return
        output_dir.mkdir(parents=True, exist_ok=True)
        self._write_tsv(
            output_dir / "key_terms.tsv",
            ["term", "gloss", "category", "occurrences", "dominant", "consistent", "other", "unaligned"]
            + ["consistency", "approved", "other_renderings"],
            self._key_terms.term_rows(),
        )
        self._write_tsv(
            output_dir / "name_variants.tsv",
            ["name", "dominant", "consistent", "other_renderings"],
            self._key_terms.name_variant_rows(),
        )
        self._write_tsv(
            output_dir / "key_term_occurrences.tsv",
            ["reference", "term", "gloss", "category", "verdict", "rendering"],
            self._key_terms.occurrence_rows(),
        )

    def _write_tsv(self, path: Path, header: List[str], rows: List[List[str]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, delimiter="\t", lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)


class AlignmentAnalysis:
    """Alignment-based indicators for one target text: its verses are word-aligned with one source text, by default
    the source most verses have, so every translation is compared with the same text."""

    def __init__(self, aligner: VerseAligner, source_name: Optional[str] = None) -> None:
        self._aligner = aligner
        self._source_name = source_name

    def analyse(self, segments: Sequence[VerseSegment], terms: Optional[TermList]) -> AlignmentResult:
        source_name = self._source_name or self._most_common_source(segments)
        aligned_indices = [i for i, s in enumerate(segments) if source_name in s.sources]
        verses = self._aligner.align([(segments[i].sources[source_name], segments[i].target) for i in aligned_indices])
        alignment_indicators = AlignmentIndicators(verses)
        key_terms = None
        if terms is not None:
            vrefs = [self._verse_refs(segments[i]) for i in aligned_indices]
            key_terms = KeyTermConsistency(terms).analyse(vrefs, verses)
        indicators: List[Dict[str, Tuple[float, float]]] = [{} for _ in segments]
        for position, index in enumerate(aligned_indices):
            indicators[index] = alignment_indicators.for_verse(position)
            if key_terms is not None:
                key_term_value = key_terms.for_verse(position)
                if key_term_value is not None:
                    indicators[index]["key_terms"] = key_term_value
        return AlignmentResult(indicators, key_terms)

    def _most_common_source(self, segments: Sequence[VerseSegment]) -> str:
        counts = Counter(name for segment in segments for name in segment.sources)
        return counts.most_common(1)[0][0]

    def _verse_refs(self, segment: VerseSegment) -> List[VerseRef]:
        if segment.first_vref == segment.last_vref:
            return [segment.first_vref]
        return list(VerseRef.from_range(segment.first_vref, segment.last_vref).all_verses())
