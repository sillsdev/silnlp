from collections import Counter
from typing import List, Sequence, Tuple

import pytest
from machine.scripture import ORIGINAL_VERSIFICATION, VerseRef

from silnlp.common.corpus import Term
from silnlp.nmt.consistency.alignment import AlignedVerse, AlignmentIndicators, VerseAligner
from silnlp.nmt.consistency.key_terms import KeyTermConsistency, TermList
from silnlp.nmt.consistency.renderings import RenderingGroups, RenderingMatcher


def aligned(source: str, target: str, links: Sequence[Tuple[int, int]]) -> AlignedVerse:
    return AlignedVerse(tuple(source.split()), tuple(target.split()), tuple(links))


def diagonal(source: str, target: str) -> AlignedVerse:
    return aligned(source, target, [(i, i) for i in range(min(len(source.split()), len(target.split())))])


def vrefs(*references: str) -> List[List[VerseRef]]:
    return [[VerseRef.from_string(r, ORIGINAL_VERSIFICATION)] for r in references]


def term(gloss: str, *references: str, cat: str = "PN", renderings: Sequence[str] = ()) -> Term:
    return Term(
        f"Major:{gloss}",
        cat,
        "",
        [gloss],
        list(renderings),
        {VerseRef.from_string(r, ORIGINAL_VERSIFICATION) for r in references},
    )


def test_an_inflected_form_matches_its_rendering() -> None:
    assert RenderingMatcher([("kwang",)]).found(["the", "kwangi"]) == {("kwang",)}


def test_a_different_spelling_does_not_match() -> None:
    assert RenderingMatcher([("nebukatnezar",)]).found(["nebukadnezzar"]) == set()


def test_renderings_sharing_an_inflected_first_word_are_one_group() -> None:
    groups = RenderingGroups(Counter({"kwang i ham": 5, "kwang": 3, "kwangi": 2, "ɗammam": 1}))

    assert (groups.dominant(), groups.alternatives()) == ("kwang i ham", [("ɗammam", 1)])


def test_the_largest_group_is_dominant_even_if_split_across_forms() -> None:
    groups = RenderingGroups(Counter({"seyir": 4, "seer": 3, "seeri": 3}))

    assert groups.is_dominant("seeri") and not groups.is_dominant("seyir")


def test_coverage_is_the_share_of_words_aligned_on_each_side() -> None:
    verse = aligned("a b c d", "w x", [(0, 0), (1, 1)])

    indicators = AlignmentIndicators([verse]).for_verse(0)

    assert indicators["source_coverage"] == (0.5, 4.0)
    assert indicators["target_coverage"] == (1.0, 2.0)


def test_lexical_consistency_is_the_share_of_frequent_words_with_their_dominant_rendering() -> None:
    verses = [diagonal("shepherd", "makiyayi")] * 3 + [diagonal("shepherd", "fasto")]

    indicators = AlignmentIndicators(verses, min_occurrences=3)

    assert [indicators.for_verse(i)["lexical_consistency"] for i in (0, 3)] == [(1.0, 1.0), (0.0, 1.0)]


def test_stopwords_and_rare_words_do_not_count_for_lexical_consistency() -> None:
    verses = [diagonal("the shepherd", "x y")] * 2

    assert "lexical_consistency" not in AlignmentIndicators(verses, min_occurrences=3).for_verse(0)


def test_a_term_rendered_the_same_way_everywhere_is_consistent() -> None:
    verses = [diagonal("paul went", "pol tu")] * 3
    result = KeyTermConsistency(TermList([term("Paul", "ACT 13:9", "ACT 14:1", "ACT 15:1")])).analyse(
        vrefs("ACT 13:9", "ACT 14:1", "ACT 15:1"), verses
    )

    [row] = result.term_rows()
    assert (row[4], row[5], row[6], row[8]) == ("pol", "3", "0", "1.000")
    assert result.for_verse(0) == (1.0, 1.0)


def test_a_name_spelled_two_ways_is_reported_as_a_variant() -> None:
    verses = [diagonal("seir is", "seyir x")] * 3 + [diagonal("seir is", "seer x")] * 2
    references = ("GEN 32:3", "GEN 33:14", "GEN 33:16", "DEU 1:44", "DEU 2:1")
    result = KeyTermConsistency(TermList([term("Seir", *references)])).analyse(vrefs(*references), verses)

    [variant] = result.name_variant_rows()
    assert variant[:2] == ["Seir", "seyir"]
    assert "seer (2: DEU 1:44, DEU 2:1)" in variant[3]
    assert result.for_verse(3) == (0.0, 1.0)


def test_an_approved_rendering_makes_an_occurrence_consistent() -> None:
    verses = [diagonal("boat sailed", "kwang ka")] * 2 + [diagonal("boat sailed", "duni ka")]
    references = ("ACT 27:2", "ACT 27:6", "ACT 27:22")
    terms = TermList([term("boat", *references, cat="FL", renderings=["duni"])])

    result = KeyTermConsistency(terms).analyse(vrefs(*references), verses)

    assert result.for_verse(2) == (1.0, 1.0)
    assert result.term_rows()[0][9] == "1"


def test_an_occurrence_whose_term_is_not_aligned_is_not_judged() -> None:
    verses = [diagonal("paul went", "pol tu")] * 2 + [aligned("paul went", "x y", [(1, 1)])]
    references = ("ACT 13:9", "ACT 14:1", "ACT 15:1")

    result = KeyTermConsistency(TermList([term("Paul", *references)])).analyse(vrefs(*references), verses)

    assert result.for_verse(2) is None
    assert result.term_rows()[0][7] == "1"


def test_a_term_occurring_once_is_not_judged() -> None:
    result = KeyTermConsistency(TermList([term("Paul", "ACT 13:9")])).analyse(
        vrefs("ACT 13:9"), [diagonal("paul", "pol")]
    )

    assert result.term_rows() == []


def test_a_term_in_a_merged_verse_range_is_found() -> None:
    verses = [diagonal("paul went", "pol tu")] * 2
    references = [[VerseRef.from_string(r, ORIGINAL_VERSIFICATION) for r in ("ACT 13:9", "ACT 13:10")]]
    references += vrefs("ACT 14:1")

    result = KeyTermConsistency(TermList([term("Paul", "ACT 13:10", "ACT 14:1")])).analyse(references, verses)

    assert result.term_rows()[0][3] == "2"


def test_the_aligner_links_words_that_always_occur_together() -> None:
    pairs = [("the boat sank", "kwang ka nyim"), ("the boat sailed", "kwang ka tal"), ("a man sank", "mur nyim")] * 20

    verses = VerseAligner().align(pairs)

    # "sank" and "nyim" occur together at different positions: third and third, then third and second.
    assert (2, 2) in verses[0].links and (2, 1) in verses[2].links
    assert verses[0].source == ("the", "boat", "sank")


def test_alignment_keeps_the_verse_order() -> None:
    pairs = [("one two", "a b"), ("three four five", "c d e")] * 10

    verses = VerseAligner().align(pairs)

    assert [len(v.target) for v in verses[:2]] == [2, 3]
    assert all(0 <= i < len(v.source) and 0 <= j < len(v.target) for v in verses for i, j in v.links)


def test_a_target_phrase_spanning_too_far_is_not_a_rendering() -> None:
    verse = aligned("boat", "a b c d e f", [(0, 0), (0, 5)])

    assert verse.target_phrase([0]) is None


def test_coverage_of_a_verse_with_no_links_is_zero() -> None:
    assert AlignmentIndicators([aligned("a b", "c", [])]).for_verse(0)["source_coverage"] == pytest.approx((0.0, 2.0))
