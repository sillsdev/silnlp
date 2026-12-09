from typing import List

from machine.scripture import ORIGINAL_VERSIFICATION, VerseRef

from silnlp.nmt.consistency.verse_segments import VerseSegment, VerseSegmenter


def create_segmenter(*vrefs: str) -> VerseSegmenter:
    return VerseSegmenter([VerseRef.from_string(vref, ORIGINAL_VERSIFICATION) for vref in vrefs])


def references(segments: List[VerseSegment]) -> List[str]:
    return [segment.reference() for segment in segments]


def test_each_translated_verse_becomes_a_segment() -> None:
    segmenter = create_segmenter("GEN 1:1", "GEN 1:2")

    segments = segmenter.segment(["t1", "t2"], {"en-A": ["s1", "s2"]})

    assert references(segments) == ["GEN 1:1", "GEN 1:2"]
    assert [(s.target, s.sources) for s in segments] == [("t1", {"en-A": "s1"}), ("t2", {"en-A": "s2"})]


def test_untranslated_verses_are_skipped() -> None:
    segmenter = create_segmenter("GEN 1:1", "GEN 1:2", "GEN 1:3")

    segments = segmenter.segment(["t1", "", "..."], {"en-A": ["s1", "s2", "s3"]})

    assert references(segments) == ["GEN 1:1"]


def test_a_verse_without_any_source_is_skipped() -> None:
    segmenter = create_segmenter("GEN 1:1", "GEN 1:2")

    segments = segmenter.segment(["t1", "t2"], {"en-A": ["s1", ""]})

    assert references(segments) == ["GEN 1:1"]


def test_only_sources_with_text_are_paired_with_a_verse() -> None:
    segmenter = create_segmenter("GEN 1:1")

    segments = segmenter.segment(["t1"], {"en-A": ["s1"], "en-B": [""]})

    assert segments[0].sources == {"en-A": "s1"}


def test_a_target_verse_range_joins_the_source_verses_it_covers() -> None:
    segmenter = create_segmenter("GEN 1:1", "GEN 1:2", "GEN 1:3")

    segments = segmenter.segment(["t1-2", "<range>", "t3"], {"en-A": ["s1", "s2", "s3"]})

    assert references(segments) == ["GEN 1:1-2", "GEN 1:3"]
    assert segments[0].sources == {"en-A": "s1 s2"}


def test_a_source_range_matching_the_target_range_is_paired() -> None:
    segmenter = create_segmenter("GEN 1:1", "GEN 1:2")

    segments = segmenter.segment(["t1-2", "<range>"], {"en-A": ["s1-2", "<range>"]})

    assert segments[0].sources == {"en-A": "s1-2"}


def test_a_source_range_straddling_a_target_verse_is_not_paired() -> None:
    segmenter = create_segmenter("GEN 1:1", "GEN 1:2", "GEN 1:3")

    segments = segmenter.segment(["t1", "t2", "t3"], {"en-A": ["s1-2", "<range>", "s3"], "en-B": ["b1", "b2", "b3"]})

    assert [s.sources for s in segments] == [{"en-B": "b1"}, {"en-B": "b2"}, {"en-A": "s3", "en-B": "b3"}]


def test_a_target_range_ending_inside_a_source_range_is_not_paired() -> None:
    segmenter = create_segmenter("GEN 1:1", "GEN 1:2", "GEN 1:3")

    segments = segmenter.segment(["t1-2", "<range>", "t3"], {"en-A": ["s1-3", "<range>", "<range>"]})

    assert segments == []


def test_lines_beyond_the_verse_references_are_ignored() -> None:
    segmenter = create_segmenter("GEN 1:1")

    segments = segmenter.segment(["t1", "t2"], {"en-A": ["s1", "s2"]})

    assert references(segments) == ["GEN 1:1"]
