from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from machine.scripture import ORIGINAL_VERSIFICATION, VerseRef
from machine.translation.llm import ContextVerse, Example


class VerseRow(NamedTuple):
    verse_ref: VerseRef
    source: str
    target: str


class SourceVerse(NamedTuple):
    verse_ref: VerseRef
    text: str


class BookVerseNumber(NamedTuple):
    book_num: int
    verse_num_in_book: int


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


class VersePosition:
    def __init__(self, verse_ref: VerseRef) -> None:
        versification = verse_ref.versification
        self._numbers = [
            BookVerseNumber(
                verse.book_num,
                sum(versification.get_last_verse(verse.book_num, chapter) for chapter in range(1, verse.chapter_num))
                + verse.verse_num,
            )
            for verse in verse_ref.all_verses()
        ]

    def numbers(self) -> List[BookVerseNumber]:
        return list(self._numbers)

    def neighbour_number(self, offset: int) -> BookVerseNumber:
        # A range's neighbours are counted out from its first and last verses
        end = self._numbers[0] if offset < 0 else self._numbers[-1]
        return BookVerseNumber(end.book_num, end.verse_num_in_book + offset)

    def is_followed_by(self, later: "VersePosition") -> bool:
        return later._numbers[0] == self.neighbour_number(1)


class VerseIndex:
    def __init__(self, verses: Sequence[SourceVerse]) -> None:
        self._verses_by_book_verse_number: Dict[BookVerseNumber, SourceVerse] = {}
        for verse in verses:
            for number in VersePosition(verse.verse_ref).numbers():
                self._verses_by_book_verse_number.setdefault(number, verse)

    def at(self, number: BookVerseNumber) -> Optional[SourceVerse]:
        return self._verses_by_book_verse_number.get(number)


class ContextVerseFinder:
    def __init__(
        self, training_corpus: TrainingCorpus, source_verses: Sequence[SourceVerse], context_verses: int
    ) -> None:
        self._training_corpus = training_corpus
        self._source_verses = VerseIndex(source_verses)
        self._context_verses = context_verses

    def find(self, verse_refs: Sequence[VerseRef], sources: Sequence[str]) -> List[Tuple[ContextVerse, ...]]:
        verses_being_postedited = VerseIndex([SourceVerse(ref, source) for ref, source in zip(verse_refs, sources)])
        return [self._find(verse_ref, verses_being_postedited) for verse_ref in verse_refs]

    def are_consecutive(self, verse_refs: Sequence[VerseRef]) -> bool:
        return all(
            VersePosition(earlier).is_followed_by(VersePosition(later))
            for earlier, later in zip(verse_refs, verse_refs[1:])
        )

    def _find(self, verse_ref: VerseRef, verses_being_postedited: VerseIndex) -> Tuple[ContextVerse, ...]:
        position = VersePosition(verse_ref)
        shown_verses: List[SourceVerse] = []
        context_verses = []
        for distance in range(1, self._context_verses + 1):
            # A range is shown once, at the offset of its verse nearest the one being post-edited
            for offset in (-distance, distance):
                number = position.neighbour_number(offset)
                # The text being post-edited wins over the other source verses, whose text may differ from it
                neighbour = verses_being_postedited.at(number) or self._source_verses.at(number)
                if neighbour is not None and neighbour not in shown_verses:
                    shown_verses.append(neighbour)
                    target = self._training_corpus.target_of(neighbour.verse_ref)
                    context_verses.append(ContextVerse(offset, neighbour.text, target))
        return tuple(context_verses)
