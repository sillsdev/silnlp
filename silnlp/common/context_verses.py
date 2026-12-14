from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from machine.scripture import ORIGINAL_VERSIFICATION, VerseRef, Versification
from machine.translation.llm import ContextVerse, Example


class VerseRow(NamedTuple):
    verse_ref: VerseRef
    source: str
    target: str


class SourceVerse(NamedTuple):
    verse_ref: VerseRef
    text: str


class TrainingCorpus:
    def __init__(self, rows: Sequence[VerseRow]) -> None:
        self._rows = rows
        self._targets_by_vref: Dict[str, str] = {str(row.verse_ref): row.target for row in rows}

    def examples(self) -> List[Example]:
        return [Example(row.source, row.target) for row in self._rows if row.source and row.target]

    def target_of(self, verse_ref: VerseRef) -> str:
        # Training vrefs are in the original versification, which the text being post-edited may not be in
        try:
            original_ref = verse_ref.to_versification(ORIGINAL_VERSIFICATION)
        except ValueError:
            # A range whose ends fall in different chapters once converted can't match a training vref, which is
            # never a range spanning a chapter break
            return ""
        return self._targets_by_vref.get(str(original_ref), "")


def _pack_bbbcccvvv(book_num: int, chapter_num: int, verse_num: int) -> int:
    return book_num * 1_000_000 + chapter_num * 1_000 + verse_num


def _unpack_bbbcccvvv(bbbcccvvv: int) -> Tuple[int, int, int]:
    return bbbcccvvv // 1_000_000, (bbbcccvvv // 1_000) % 1_000, bbbcccvvv % 1_000


def _next_verse_bbbcccvvv(versification: Versification, bbbcccvvv: int) -> int:
    book_num, chapter_num, verse_num = _unpack_bbbcccvvv(bbbcccvvv)
    if verse_num < versification.get_last_verse(book_num, chapter_num):
        return _pack_bbbcccvvv(book_num, chapter_num, verse_num + 1)
    return _pack_bbbcccvvv(book_num, chapter_num + 1, 1)


def _previous_verse_bbbcccvvv(versification: Versification, bbbcccvvv: int) -> int:
    book_num, chapter_num, verse_num = _unpack_bbbcccvvv(bbbcccvvv)
    if verse_num > 1:
        return _pack_bbbcccvvv(book_num, chapter_num, verse_num - 1)
    return _pack_bbbcccvvv(book_num, chapter_num - 1, versification.get_last_verse(book_num, chapter_num - 1))


def _range_boundary_bbbcccvvv(verse_ref: VerseRef, offset: int) -> int:
    # A range's neighbours are counted out from its first verse (offset < 0) or its last verse (offset > 0)
    all_verses = list(verse_ref.all_verses())
    return (all_verses[0] if offset < 0 else all_verses[-1]).bbbcccvvv


def verse_number_at_offset(verse_ref: VerseRef, offset: int) -> int:
    bbbcccvvv = _range_boundary_bbbcccvvv(verse_ref, offset)
    step = _next_verse_bbbcccvvv if offset > 0 else _previous_verse_bbbcccvvv
    for _ in range(abs(offset)):
        bbbcccvvv = step(verse_ref.versification, bbbcccvvv)
    return bbbcccvvv


def is_followed_by(earlier: VerseRef, later: VerseRef) -> bool:
    return next(iter(later.all_verses())).bbbcccvvv == verse_number_at_offset(earlier, 1)


class VerseIndex:
    def __init__(self, verses: Sequence[SourceVerse]) -> None:
        self._verses_by_bbbcccvvv: Dict[int, SourceVerse] = {}
        for verse in verses:
            for number in verse.verse_ref.all_verses():
                self._verses_by_bbbcccvvv.setdefault(number.bbbcccvvv, verse)

    def verse_at(self, bbbcccvvv: int) -> Optional[SourceVerse]:
        return self._verses_by_bbbcccvvv.get(bbbcccvvv)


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
        return all(is_followed_by(earlier, later) for earlier, later in zip(verse_refs, verse_refs[1:]))

    def _find(self, verse_ref: VerseRef, verses_being_postedited: VerseIndex) -> Tuple[ContextVerse, ...]:
        shown_verses: List[SourceVerse] = []
        context_verses = []
        for distance in range(1, self._context_verses + 1):
            # A range is shown once, at the offset of its verse nearest the one being post-edited
            for offset in (-distance, distance):
                number = verse_number_at_offset(verse_ref, offset)
                # The text being post-edited wins over the other source verses, whose text may differ from it
                neighbour = verses_being_postedited.verse_at(number) or self._source_verses.verse_at(number)
                if neighbour is not None and neighbour not in shown_verses:
                    shown_verses.append(neighbour)
                    target = self._training_corpus.target_of(neighbour.verse_ref)
                    context_verses.append(ContextVerse(offset, neighbour.text, target))
        return tuple(context_verses)
