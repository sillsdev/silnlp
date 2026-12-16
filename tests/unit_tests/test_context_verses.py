from typing import Dict, List, Sequence

from machine.scripture import ORIGINAL_VERSIFICATION, VerseRef
from machine.translation.llm import ContextVerse

from silnlp.common.context_verses import ContextVerseFinder, SourceVerse, TrainingCorpus


def _verse_ref(vref: str) -> VerseRef:
    return VerseRef.from_string(vref, ORIGINAL_VERSIFICATION)


def _source_of(vref: str) -> str:
    return f"The source of {vref}"


def _finder(source_verses: Sequence[SourceVerse] = (), context_verses: int = 1) -> ContextVerseFinder:
    return ContextVerseFinder(TrainingCorpus([]), source_verses, context_verses)


def _are_consecutive(vrefs: List[str]) -> bool:
    return _finder().are_consecutive([_verse_ref(vref) for vref in vrefs])


def _context_of_each(vrefs: List[str], context_verses: int) -> Dict[str, List[ContextVerse]]:
    context = _finder(context_verses=context_verses).find(
        [_verse_ref(vref) for vref in vrefs], [_source_of(vref) for vref in vrefs]
    )
    return {vref: sorted(verses, key=lambda verse: verse.offset_from_segment) for vref, verses in zip(vrefs, context)}


def test_a_range_being_postedited_has_context_beyond_both_its_ends():
    source_verses = [
        SourceVerse(_verse_ref("MAT 1:1"), "The source of MAT 1:1"),
        SourceVerse(_verse_ref("MAT 1:4"), "The source of MAT 1:4"),
    ]

    context = _finder(source_verses).find([_verse_ref("MAT 1:2-3")], ["The source of MAT 1:2-3"])

    assert context == [(ContextVerse(-1, "The source of MAT 1:1"), ContextVerse(1, "The source of MAT 1:4"))]


def test_a_range_takes_up_one_position_of_context():
    source_verses = [
        SourceVerse(_verse_ref("MAT 2:5"), "The source of MAT 2:5"),
        SourceVerse(_verse_ref("MAT 2:6-8"), "The source of MAT 2:6-8"),
    ]

    context = _finder(source_verses, context_verses=2).find([_verse_ref("MAT 2:9")], ["The source of MAT 2:9"])

    assert context == [(ContextVerse(-1, "The source of MAT 2:6-8"), ContextVerse(-2, "The source of MAT 2:5"))]


def test_the_other_segments_of_a_verse_are_context_for_one_of_its_segments():
    context = _context_of_each(["MAT 2:1a", "MAT 2:1b", "MAT 2:1c", "MAT 2:1d", "MAT 2:2", "MAT 2:3"], 2)

    assert context["MAT 2:1c"] == [
        ContextVerse(-2, "The source of MAT 2:1a"),
        ContextVerse(-1, "The source of MAT 2:1b"),
        ContextVerse(1, "The source of MAT 2:1d"),
        ContextVerse(2, "The source of MAT 2:2"),
    ]


def test_the_last_segments_of_a_verse_are_context_for_the_verse_after_it():
    context = _context_of_each(["MAT 2:1a", "MAT 2:1b", "MAT 2:1c", "MAT 2:1d", "MAT 2:2", "MAT 2:3"], 2)

    assert context["MAT 2:2"] == [
        ContextVerse(-2, "The source of MAT 2:1c"),
        ContextVerse(-1, "The source of MAT 2:1d"),
        ContextVerse(1, "The source of MAT 2:3"),
    ]


def test_a_range_followed_by_the_next_verse_is_consecutive():
    assert _are_consecutive(["MAT 1:1-2", "MAT 1:3"])


def test_verses_either_side_of_a_chapter_break_are_consecutive():
    assert _are_consecutive(["MAT 1:25", "MAT 2:1"])


def test_segments_of_a_verse_are_consecutive():
    assert _are_consecutive(["MAT 2:1a", "MAT 2:1b"])


def test_the_last_segment_of_a_verse_and_the_verse_after_it_are_consecutive():
    assert _are_consecutive(["MAT 2:1d", "MAT 2:2"])
