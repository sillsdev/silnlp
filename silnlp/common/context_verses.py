from typing import Dict, List, NamedTuple, Sequence, Tuple

from machine.scripture import ORIGINAL_VERSIFICATION, VerseRef
from machine.translation.llm import ContextVerse, Example


class VerseRow(NamedTuple):
    verse_ref: VerseRef
    source: str
    target: str


class TrainingCorpus:
    def __init__(self, rows: Sequence[VerseRow]) -> None:
        self._rows = rows
        self._targets_by_vref: Dict[str, str] = {str(row.verse_ref): row.target for row in rows}

    def examples(self) -> List[Example]:
        return [Example(row.source, row.target) for row in self._rows if row.source and row.target]

    def target_of(self, verse_ref: VerseRef) -> str:
        # Training vrefs are in the original versification, which the text being post-edited may not be in
        original_ref = verse_ref.copy()
        original_ref.change_versification(ORIGINAL_VERSIFICATION)
        return self._targets_by_vref.get(str(original_ref), "")


class ContextVerseFinder:
    def __init__(
        self, training_corpus: TrainingCorpus, source_verses: Sequence[Tuple[VerseRef, str]], context_verses: int
    ) -> None:
        self._training_corpus = training_corpus
        self._source_verses = self._index(source_verses)
        self._context_verses = context_verses

    def find(self, verse_refs: Sequence[VerseRef], sources: Sequence[str]) -> List[Tuple[ContextVerse, ...]]:
        verses_by_number = self._index(list(zip(verse_refs, sources)))
        return [self._find(verse_ref, verses_by_number) for verse_ref in verse_refs]

    def are_consecutive(self, verse_refs: Sequence[VerseRef]) -> bool:
        return all(
            later.book_num == earlier.book_num and self._verse_numbers(later)[0] == self._verse_numbers(earlier)[-1] + 1
            for earlier, later in zip(verse_refs, verse_refs[1:])
        )

    def _find(
        self, verse_ref: VerseRef, verses_by_number: Dict[Tuple[int, int], Tuple[VerseRef, str]]
    ) -> Tuple[ContextVerse, ...]:
        book = verse_ref.book_num
        verse_numbers = self._verse_numbers(verse_ref)
        shown_verses = set()
        context_verses = []
        for distance in range(1, self._context_verses + 1):
            # A range is shown once, at the offset of its verse nearest the one being post-edited
            for offset, verse_number in (
                (-distance, verse_numbers[0] - distance),
                (distance, verse_numbers[-1] + distance),
            ):
                key = (book, verse_number)
                # The text being post-edited wins over the other source verses, whose text may differ from it
                neighbour = verses_by_number.get(key, self._source_verses.get(key))
                if neighbour is not None and id(neighbour) not in shown_verses:
                    shown_verses.add(id(neighbour))
                    neighbour_ref, neighbour_source = neighbour
                    target = self._training_corpus.target_of(neighbour_ref)
                    context_verses.append(ContextVerse(offset, neighbour_source, target))
        return tuple(context_verses)

    def _index(self, verses: Sequence[Tuple[VerseRef, str]]) -> Dict[Tuple[int, int], Tuple[VerseRef, str]]:
        verses_by_number: Dict[Tuple[int, int], Tuple[VerseRef, str]] = {}
        for verse in verses:
            for verse_number in self._verse_numbers(verse[0]):
                verses_by_number.setdefault((verse[0].book_num, verse_number), verse)
        return verses_by_number

    def _verse_numbers(self, verse_ref: VerseRef) -> List[int]:
        # Numbered through the book, so that the verse before a chapter's first is the previous chapter's last. The
        # text's own versification is used, as converting it could open gaps where it has no verse, like a psalm title.
        versification = verse_ref.versification
        return [
            sum(versification.get_last_verse(verse.book_num, chapter) for chapter in range(1, verse.chapter_num))
            + verse.verse_num
            for verse in verse_ref.all_verses()
        ]
