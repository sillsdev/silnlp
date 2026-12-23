from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

from machine.scripture import ORIGINAL_VERSIFICATION, VerseRef, Versification
from machine.translation.llm import ContextVerse, Example

from ..nmt import example_retrieval
from ..nmt.token_counter import TokenCounter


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

    def create_length_ratio(self, token_counter: TokenCounter) -> example_retrieval.LengthRatio:
        examples = [example_retrieval.Example(example.source, example.target) for example in self.examples()]
        return example_retrieval.LengthRatio(examples, token_counter)

    def target_of(self, verse_ref: VerseRef) -> str:
        # Training vrefs are in the original versification, which the text being post-edited may not be in
        try:
            original_ref = verse_ref.to_versification(ORIGINAL_VERSIFICATION)
        except ValueError:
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


def verse_at_offset(
    verse: SourceVerse, offset: int, verses_at: Callable[[int], List[SourceVerse]]
) -> Optional[SourceVerse]:
    # Each verse, verse segment and verse range is one position, as in machine.py's passage context
    bbbcccvvv = _range_boundary_bbbcccvvv(verse.verse_ref, offset)
    step = _next_verse_bbbcccvvv if offset > 0 else _previous_verse_bbbcccvvv
    direction = 1 if offset > 0 else -1
    current: Optional[SourceVerse] = verse
    for _ in range(abs(offset)):
        verses = verses_at(bbbcccvvv)
        index = verses.index(current) + direction if current in verses else -1
        if 0 <= index < len(verses):
            current = verses[index]
        else:
            bbbcccvvv = step(verse.verse_ref.versification, bbbcccvvv)
            verses = verses_at(bbbcccvvv)
            current = (verses[0] if offset > 0 else verses[-1]) if len(verses) > 0 else None
        if current is not None:
            bbbcccvvv = _range_boundary_bbbcccvvv(current.verse_ref, offset)
    return current


class VerseIndex:
    def __init__(self, verses: Sequence[SourceVerse]) -> None:
        self._verses_by_bbbcccvvv: Dict[int, List[SourceVerse]] = {}
        for verse in verses:
            for number in verse.verse_ref.all_verses():
                self._verses_by_bbbcccvvv.setdefault(number.bbbcccvvv, []).append(verse)

    def verses_at(self, bbbcccvvv: int) -> List[SourceVerse]:
        return self._verses_by_bbbcccvvv.get(bbbcccvvv, [])


class ContextVerseFinder:
    def __init__(
        self, training_corpus: TrainingCorpus, source_verses: Sequence[SourceVerse], context_verses: int
    ) -> None:
        self._training_corpus = training_corpus
        self._source_verses = VerseIndex(source_verses)
        self._context_verses = context_verses

    def find(self, verse_refs: Sequence[VerseRef], sources: Sequence[str]) -> List[Tuple[ContextVerse, ...]]:
        verses = [SourceVerse(ref, source) for ref, source in zip(verse_refs, sources)]
        verses_being_postedited = VerseIndex(verses)
        return [self._find(verse, verses_being_postedited) for verse in verses]

    def are_consecutive(self, verse_refs: Sequence[VerseRef]) -> bool:
        verses = [SourceVerse(ref, "") for ref in verse_refs]
        index = VerseIndex(verses)
        return all(verse_at_offset(earlier, 1, index.verses_at) == later for earlier, later in zip(verses, verses[1:]))

    def _find(self, verse: SourceVerse, verses_being_postedited: VerseIndex) -> Tuple[ContextVerse, ...]:
        context_verses = []
        for distance in range(1, self._context_verses + 1):
            for offset in (-distance, distance):
                neighbour = verse_at_offset(
                    verse,
                    offset,
                    # The text being post-edited wins over the other source verses, whose text may differ from it
                    lambda number: verses_being_postedited.verses_at(number) or self._source_verses.verses_at(number),
                )
                if neighbour is not None:
                    target = self._training_corpus.target_of(neighbour.verse_ref)
                    context_verses.append(ContextVerse(offset, neighbour.text, target))
        return tuple(context_verses)
