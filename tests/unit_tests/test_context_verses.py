from typing import Sequence

from machine.scripture import ORIGINAL_VERSIFICATION, VerseRef
from machine.translation.llm import ContextVerse

from silnlp.common.context_verses import ContextVerseFinder, SourceVerse, TrainingCorpus


def _verse_ref(vref: str) -> VerseRef:
    return VerseRef.from_string(vref, ORIGINAL_VERSIFICATION)


def _finder(source_verses: Sequence[SourceVerse] = ()) -> ContextVerseFinder:
    return ContextVerseFinder(TrainingCorpus([]), source_verses, context_verses=1)


def test_a_range_being_postedited_has_context_beyond_both_its_ends():
    source_verses = [
        SourceVerse(_verse_ref("MAT 1:1"), "The source of MAT 1:1"),
        SourceVerse(_verse_ref("MAT 1:4"), "The source of MAT 1:4"),
    ]

    context = _finder(source_verses).find([_verse_ref("MAT 1:2-3")], ["The source of MAT 1:2-3"])

    assert context == [(ContextVerse(-1, "The source of MAT 1:1"), ContextVerse(1, "The source of MAT 1:4"))]


def test_a_range_followed_by_the_next_verse_is_consecutive():
    assert _finder().are_consecutive([_verse_ref("MAT 1:1-2"), _verse_ref("MAT 1:3")])


def test_verses_either_side_of_a_chapter_break_are_consecutive():
    assert _finder().are_consecutive([_verse_ref("MAT 1:25"), _verse_ref("MAT 2:1")])
