import re
from pathlib import Path
from typing import List, Optional, Sequence

import pytest
from machine.corpora import ScriptureRef, TextRowFlags
from machine.scripture import ENGLISH_VERSIFICATION, ORIGINAL_VERSIFICATION, VerseRef

from silnlp.common.context_verses import SourceVerse, TrainingCorpus, VerseRow
from silnlp.common.llm_request_log import LLMRequestDescription, LLMRequestLog, NullLLMRequestLog
from silnlp.common.posteditor import (
    DraftPosteditor,
    MissingApiKeyError,
    OpenRouterClientFactory,
    PosteditorFactory,
    RecordingLlmCompletionClient,
)
from silnlp.common.translation_data_structures import (
    SentenceTranslation,
    SentenceTranslationGroup,
    TranslatedTextRow,
    TranslatedTextRowCollection,
)
from tests.smoke_tests.mock_llm_completion_client import MockLlmCompletionClient, MockOpenRouterClientFactory

VERSE_1 = "The book of the genealogy of Jesus Christ, the son of David, the son of Abraham."
VERSE_2 = (
    "Abraham was the father of Isaac, and Isaac the father of Jacob, and Jacob the father of Judah and his brothers,"
)
VERSE_3 = (
    "and Judah the father of Perez and Zerah by Tamar, and Perez the father of Hezron, and Hezron the father of Ram,"
)
SCRIPTURE_REFS = [ScriptureRef.parse("MAT 1:1"), ScriptureRef.parse("MAT 1:2"), ScriptureRef.parse("MAT 1:3")]
REFS = [ref.verse_ref for ref in SCRIPTURE_REFS]
SOURCES = [VERSE_1, VERSE_2, VERSE_3]
DRAFTS = [
    "Libro de la genealogía de Jesucristo, hijo de David, hijo de Abraham.",
    "Abraham engendró a Isaac, Isaac a Jacob, y Jacob a Judá y a sus hermanos.",
    "Judá engendró de Tamar a Fares y a Zara, Fares a Esrom, y Esrom a Aram.",
]


def _create_posteditor(
    client: MockLlmCompletionClient,
    settings: Optional[dict] = None,
    training_corpus: Optional[TrainingCorpus] = None,
    source_verses: Sequence[SourceVerse] = (),
    trg_iso: str = "es",
    request_log: LLMRequestLog = NullLLMRequestLog(),
) -> DraftPosteditor:
    posteditor_factory = PosteditorFactory(
        {"max_workers": 1, "context_verses": 1, "segments_per_request": 1, **(settings or {})},
        MockOpenRouterClientFactory(client),
        request_log,
    )
    return posteditor_factory.create_posteditor(
        "en",
        trg_iso,
        training_corpus or TrainingCorpus([]),
        source_verses,
    )


def _create_posteditor_from(client_factory: OpenRouterClientFactory, settings: dict) -> DraftPosteditor:
    return PosteditorFactory(settings, client_factory, NullLLMRequestLog()).create_posteditor(
        "en", "es", TrainingCorpus([]), []
    )


def _row(vref: str, source: str, target: str) -> VerseRow:
    return VerseRow(VerseRef.from_string(vref, ORIGINAL_VERSIFICATION), source, target)


def _source_verse(vref: str, source: str) -> SourceVerse:
    return SourceVerse(VerseRef.from_string(vref, ORIGINAL_VERSIFICATION), source)


def _text_rows(
    refs: List[ScriptureRef],
    sources: List[str],
    drafts_by_row: List[List[str]],
    flags_by_row: Optional[List[TextRowFlags]] = None,
) -> TranslatedTextRowCollection:
    return TranslatedTextRowCollection(
        [
            TranslatedTextRow(
                ref,
                source,
                flags,
                SentenceTranslationGroup([SentenceTranslation(draft, [], [], None) for draft in drafts]),
            )
            for ref, source, drafts, flags in zip(
                refs, sources, drafts_by_row, flags_by_row or [TextRowFlags.NONE] * len(refs)
            )
        ]
    )


def _verse_bridge_rows(
    bridged_source: str, num_bridged_verses: int, following_source: str
) -> TranslatedTextRowCollection:
    # Mirrors how machine.py parses a bridge: its text on the first verse's row, and empty rows for the rest
    refs = [ScriptureRef.parse(f"MAT 1:{verse}") for verse in range(1, num_bridged_verses + 2)]
    sources = [bridged_source] + [""] * (num_bridged_verses - 1) + [following_source]
    drafts_by_row = [[DRAFTS[0]]] + [[""]] * (num_bridged_verses - 1) + [[DRAFTS[2]]]
    flags_by_row = (
        [TextRowFlags.RANGE_START | TextRowFlags.IN_RANGE]
        + [TextRowFlags.IN_RANGE] * (num_bridged_verses - 1)
        + [TextRowFlags.NONE]
    )
    return _text_rows(refs, sources, drafts_by_row, flags_by_row)


def _drafts_of(text_rows: TranslatedTextRowCollection) -> List[List[str]]:
    return [draft.get_all_translations() for draft in text_rows.get_translated_drafts()]


def _passage_context_for(client: MockLlmCompletionClient, source: str) -> str:
    return _prompt_for(client, source).split("<passage_context>")[-1]


def _request_parameters_for(settings: dict) -> dict:
    client_factory = MockOpenRouterClientFactory(MockLlmCompletionClient())
    _create_posteditor_from(client_factory, settings)
    return client_factory.request_parameters[0]


def _prompt_for(client: MockLlmCompletionClient, source: str) -> str:
    return next(messages[-1]["content"] for messages in client.requests if messages[-1]["content"].endswith(source))


def test_verse_rows_are_replaced_by_the_postedit():
    client = MockLlmCompletionClient()

    postedited = _create_posteditor(client).postedit(REFS, SOURCES, DRAFTS)

    assert postedited == [client.postedit] * 3


def test_non_verse_rows_keep_their_draft_and_are_not_sent():
    client = MockLlmCompletionClient()
    rows = _text_rows(
        [ScriptureRef.parse("MAT 1:0/1:s1"), SCRIPTURE_REFS[0]],
        ["The Genealogy of Jesus Christ", VERSE_1],
        [["La genealogía de Jesucristo"], [DRAFTS[0]]],
    )

    postedited_rows = rows.postedit(_create_posteditor(client))

    assert _drafts_of(postedited_rows) == [["La genealogía de Jesucristo", client.postedit]]
    assert len(client.requests) == 1


def test_verses_with_empty_source_keep_their_draft_and_are_not_sent():
    client = MockLlmCompletionClient()

    postedited = _create_posteditor(client).postedit(REFS[:2], [VERSE_1, ""], [DRAFTS[0], ""])

    assert postedited == [client.postedit, ""]
    assert len(client.requests) == 1


def test_every_draft_is_postedited():
    client = MockLlmCompletionClient()
    rows = _text_rows(SCRIPTURE_REFS, SOURCES, [[draft, draft + "!"] for draft in DRAFTS])

    postedited_rows = rows.postedit(_create_posteditor(client))

    assert _drafts_of(postedited_rows) == [[client.postedit] * 3, [client.postedit] * 3]
    assert len(client.requests) == 6


def test_a_neighbour_in_the_training_data_shows_its_target_as_context():
    client = MockLlmCompletionClient()
    target = "Tabla genealógica de Jesucristo, hijo de David, hijo de Abraham:"
    training_corpus = TrainingCorpus([_row("MAT 1:1", VERSE_1, target)])

    _create_posteditor(client, training_corpus=training_corpus).postedit(REFS[:2], SOURCES[:2], DRAFTS[:2])

    assert f'<target lang="Spanish">{target}</target>' in _passage_context_for(client, VERSE_2)


def test_a_neighbour_outside_the_training_data_shows_only_its_source():
    client = MockLlmCompletionClient()

    _create_posteditor(client).postedit(REFS[:2], SOURCES[:2], DRAFTS[:2])

    passage_context = _passage_context_for(client, VERSE_2)
    assert f'<source lang="English">{VERSE_1}</source>\n    <target lang="Spanish" status="not_available"/>' in (
        passage_context
    )


def test_context_is_limited_to_the_configured_number_of_verses():
    client = MockLlmCompletionClient()

    _create_posteditor(client, {"context_verses": 1}).postedit(REFS, SOURCES, DRAFTS)

    prompt = _prompt_for(client, VERSE_1)
    assert VERSE_2 in prompt
    assert VERSE_3 not in prompt


def test_the_passage_source_is_shown_rather_than_the_training_source():
    client = MockLlmCompletionClient()
    training_source = "The book of the generation of Jesus Christ, the son of David, the son of Abraham."
    target = "Tabla genealógica de Jesucristo, hijo de David, hijo de Abraham:"
    training_corpus = TrainingCorpus([_row("MAT 1:1", training_source, target)])

    _create_posteditor(client, training_corpus=training_corpus).postedit(REFS[:2], SOURCES[:2], DRAFTS[:2])

    passage_context = _passage_context_for(client, VERSE_2)
    assert f'<source lang="English">{VERSE_1}</source>\n    <target lang="Spanish">{target}</target>' in (
        passage_context
    )
    assert training_source not in passage_context


def test_a_training_verse_that_is_not_a_source_verse_is_not_context():
    client = MockLlmCompletionClient()
    training_corpus = TrainingCorpus(
        [_row("MAT 1:1", VERSE_1, "Tabla genealógica de Jesucristo, hijo de David, hijo de Abraham:")]
    )

    _create_posteditor(client, training_corpus=training_corpus).postedit(REFS[1:2], SOURCES[1:2], DRAFTS[1:2])

    assert VERSE_1 not in _passage_context_for(client, VERSE_2)


def test_a_source_verse_in_the_training_data_shows_its_target():
    client = MockLlmCompletionClient()
    target = "Tabla genealógica de Jesucristo, hijo de David, hijo de Abraham:"
    training_corpus = TrainingCorpus([_row("MAT 1:1", VERSE_1, target)])

    _create_posteditor(
        client, training_corpus=training_corpus, source_verses=[_source_verse("MAT 1:1", VERSE_1)]
    ).postedit(REFS[1:2], SOURCES[1:2], DRAFTS[1:2])

    passage_context = _passage_context_for(client, VERSE_2)
    assert f'<source lang="English">{VERSE_1}</source>\n    <target lang="Spanish">{target}</target>' in (
        passage_context
    )


def test_a_source_verse_outside_the_training_data_shows_only_its_source():
    client = MockLlmCompletionClient()

    _create_posteditor(client, source_verses=[_source_verse("MAT 1:1", VERSE_1)]).postedit(
        REFS[1:2], SOURCES[1:2], DRAFTS[1:2]
    )

    passage_context = _passage_context_for(client, VERSE_2)
    assert f'<source lang="English">{VERSE_1}</source>\n    <target lang="Spanish" status="not_available"/>' in (
        passage_context
    )


def test_the_text_being_postedited_is_shown_rather_than_a_source_verse():
    client = MockLlmCompletionClient()
    other_source = "The book of the generation of Jesus Christ, the son of David, the son of Abraham."

    _create_posteditor(client, source_verses=[_source_verse("MAT 1:1", other_source)]).postedit(
        REFS[:2], SOURCES[:2], DRAFTS[:2]
    )

    passage_context = _passage_context_for(client, VERSE_2)
    assert VERSE_1 in passage_context
    assert other_source not in passage_context


def test_source_verses_are_placed_in_verse_order():
    client = MockLlmCompletionClient()
    source_verses = [_source_verse("MAT 1:3", VERSE_3), _source_verse("MAT 1:1", VERSE_1)]

    _create_posteditor(client, source_verses=source_verses).postedit(REFS[1:2], SOURCES[1:2], DRAFTS[1:2])

    passage_context = _passage_context_for(client, VERSE_2)
    assert f'<verse offset="-1">\n    <source lang="English">{VERSE_1}</source>' in passage_context
    assert f'<verse offset="1">\n    <source lang="English">{VERSE_3}</source>' in passage_context


def test_a_verse_in_another_book_is_not_context():
    client = MockLlmCompletionClient()
    last_verse_of_matthew = (
        "teaching them to observe all that I have commanded you. And behold, I am with you always, to the end of the "
        "age."
    )
    first_verse_of_mark = "The beginning of the gospel of Jesus Christ, the Son of God."
    refs = [
        VerseRef.from_string("MAT 28:20", ORIGINAL_VERSIFICATION),
        VerseRef.from_string("MRK 1:1", ORIGINAL_VERSIFICATION),
    ]
    drafts = [
        "enseñándoles que guarden todas las cosas que os he mandado; y he aquí yo estoy con vosotros todos los días.",
        "Principio del evangelio de Jesucristo, Hijo de Dios.",
    ]

    _create_posteditor(client).postedit(refs, [last_verse_of_matthew, first_verse_of_mark], drafts)

    assert last_verse_of_matthew not in _passage_context_for(client, first_verse_of_mark)


def test_a_verse_that_is_not_adjacent_is_not_context():
    client = MockLlmCompletionClient()

    _create_posteditor(client).postedit([REFS[0], REFS[2]], [VERSE_1, VERSE_3], [DRAFTS[0], DRAFTS[2]])

    assert VERSE_1 not in _passage_context_for(client, VERSE_3)


def test_a_missing_verse_between_context_verses_is_labelled_missing():
    client = MockLlmCompletionClient()

    _create_posteditor(client, {"context_verses": 2}).postedit(
        [REFS[0], REFS[2]], [VERSE_1, VERSE_3], [DRAFTS[0], DRAFTS[2]]
    )

    passage_context = _passage_context_for(client, VERSE_3)
    assert f'<verse offset="-2">\n    <source lang="English">{VERSE_1}</source>' in passage_context
    assert '<missing_verse offset="-1"/>' in passage_context


def test_a_range_is_context_at_the_offset_of_its_nearest_verse():
    client = MockLlmCompletionClient()
    range_source = VERSE_1 + " " + VERSE_2

    _create_posteditor(client, source_verses=[_source_verse("MAT 1:1-2", range_source)]).postedit(
        REFS[2:], SOURCES[2:], DRAFTS[2:]
    )

    assert f'<verse offset="-1">\n    <source lang="English">{range_source}</source>' in (
        _passage_context_for(client, VERSE_3)
    )


def test_a_verse_bridge_is_context_for_the_verse_after_it():
    client = MockLlmCompletionClient()
    bridged_source = VERSE_1 + " " + VERSE_2

    _verse_bridge_rows(bridged_source, 2, VERSE_3).postedit(_create_posteditor(client))

    assert f'<verse offset="-1">\n    <source lang="English">{bridged_source}</source>' in (
        _passage_context_for(client, VERSE_3)
    )


def test_a_bridge_of_three_verses_is_context_for_the_verse_after_it():
    client = MockLlmCompletionClient()
    bridged_source = VERSE_1 + " " + VERSE_2 + " " + VERSE_3
    following_source = "and Ram the father of Amminadab, and Amminadab the father of Nahshon, and Nahshon the father of"

    _verse_bridge_rows(bridged_source, 3, following_source).postedit(_create_posteditor(client))

    assert f'<verse offset="-1">\n    <source lang="English">{bridged_source}</source>' in (
        _passage_context_for(client, following_source)
    )


def test_an_empty_verse_outside_a_bridge_is_labelled_missing():
    client = MockLlmCompletionClient()
    rows = _text_rows(SCRIPTURE_REFS, [VERSE_1, "", VERSE_3], [[DRAFTS[0]], [""], [DRAFTS[2]]])

    rows.postedit(_create_posteditor(client, {"context_verses": 2}))

    assert '<missing_verse offset="-1"/>' in _passage_context_for(client, VERSE_3)


def test_context_continues_into_the_previous_chapter():
    client = MockLlmCompletionClient()
    last_verse_of_chapter_1 = "but knew her not until she had given birth to a son. And he called his name Jesus."
    first_verse_of_chapter_2 = (
        "Now after Jesus was born in Bethlehem of Judea in the days of Herod the king, behold, wise men from the east "
        "came to Jerusalem,"
    )
    refs = [
        VerseRef.from_string("MAT 1:25", ORIGINAL_VERSIFICATION),
        VerseRef.from_string("MAT 2:1", ORIGINAL_VERSIFICATION),
    ]
    drafts = [
        "Pero no la conoció hasta que dio a luz a su hijo primogénito; y le puso por nombre JESÚS.",
        "Cuando Jesús nació en Belén de Judea en días del rey Herodes, vinieron del oriente a Jerusalén unos magos,",
    ]

    _create_posteditor(client).postedit(refs, [last_verse_of_chapter_1, first_verse_of_chapter_2], drafts)

    assert last_verse_of_chapter_1 in _passage_context_for(client, first_verse_of_chapter_2)


def test_training_data_is_found_across_versifications():
    client = MockLlmCompletionClient()
    previous_verse = (
        "Have mercy on me, O God, according to your steadfast love; according to your abundant mercy blot out my "
        "transgressions."
    )
    previous_target = (
        "Ten piedad de mí, oh Dios, conforme a tu misericordia; conforme a la multitud de tus piedades borra mis "
        "rebeliones."
    )
    verse = "Wash me thoroughly from my iniquity, and cleanse me from my sin!"
    english_refs = [
        VerseRef.from_string("PSA 51:1", ENGLISH_VERSIFICATION),
        VerseRef.from_string("PSA 51:2", ENGLISH_VERSIFICATION),
    ]
    drafts = [
        "Ten misericordia de mí, oh Dios, según tu amor; según tu gran compasión borra mis transgresiones.",
        "Lávame más y más de mi maldad, y límpiame de mi pecado.",
    ]
    training_corpus = TrainingCorpus([_row("PSA 51:3", previous_verse, previous_target)])

    _create_posteditor(client, training_corpus=training_corpus).postedit(english_refs, [previous_verse, verse], drafts)

    assert previous_target in _passage_context_for(client, verse)


def test_neighbours_are_counted_in_the_versification_of_the_text():
    client = MockLlmCompletionClient()
    second_last_verse_of_psalm_50 = (
        "Mark this, then, you who forget God, lest I tear you apart, and there be none to deliver!"
    )
    last_verse_of_psalm_50 = (
        "The one who offers thanksgiving as his sacrifice glorifies me; to one who orders his way rightly I will show "
        "the salvation of God!"
    )
    first_verse_of_psalm_51 = (
        "Have mercy on me, O God, according to your steadfast love; according to your abundant mercy blot out my "
        "transgressions."
    )
    english_refs = [
        VerseRef.from_string("PSA 50:22", ENGLISH_VERSIFICATION),
        VerseRef.from_string("PSA 50:23", ENGLISH_VERSIFICATION),
        VerseRef.from_string("PSA 51:1", ENGLISH_VERSIFICATION),
    ]
    drafts = [
        "Entended ahora esto, los que os olvidáis de Dios, no sea que os despedace sin que haya quien os libre.",
        "El que ofrece sacrificio de acción de gracias me honra; al que ordena su camino, le mostraré la salvación.",
        "Ten piedad de mí, oh Dios, conforme a tu misericordia; borra mis rebeliones.",
    ]

    _create_posteditor(client, {"context_verses": 2}).postedit(
        english_refs, [second_last_verse_of_psalm_50, last_verse_of_psalm_50, first_verse_of_psalm_51], drafts
    )

    passage_context = _passage_context_for(client, first_verse_of_psalm_51)
    assert f'<verse offset="-1">\n    <source lang="English">{last_verse_of_psalm_50}</source>' in passage_context
    assert f'<verse offset="-2">\n    <source lang="English">{second_last_verse_of_psalm_50}</source>' in (
        passage_context
    )


def test_a_training_range_that_differs_from_the_passage_row_shows_no_target():
    client = MockLlmCompletionClient()
    target = (
        "Libro de la genealogía de Jesucristo, hijo de David, hijo de Abraham. Abraham engendró a Isaac, Isaac a "
        "Jacob, y Jacob a Judá y a sus hermanos."
    )
    training_corpus = TrainingCorpus([_row("MAT 1:1-2", VERSE_1 + " " + VERSE_2, target)])

    _create_posteditor(client, training_corpus=training_corpus).postedit(REFS, SOURCES, DRAFTS)

    passage_context = _passage_context_for(client, VERSE_3)
    assert f'<source lang="English">{VERSE_2}</source>\n    <target lang="Spanish" status="not_available"/>' in (
        passage_context
    )


def test_consecutive_verses_are_shown_as_one_passage():
    client = MockLlmCompletionClient()

    _create_posteditor(client, {"segments_per_request": 3}).postedit(REFS, SOURCES, DRAFTS)

    assert client.requests[0][-1]["content"].count("<passage_context>") == 1


def test_verses_that_are_not_consecutive_are_not_shown_as_one_passage():
    client = MockLlmCompletionClient()

    _create_posteditor(client, {"segments_per_request": 2}).postedit(
        [REFS[0], REFS[2]], [VERSE_1, VERSE_3], [DRAFTS[0], DRAFTS[2]]
    )

    assert client.requests[0][-1]["content"].count("<passage_context>") == 2


def test_a_verse_bridge_and_the_verse_after_it_are_shown_as_one_passage():
    client = MockLlmCompletionClient()
    rows = _verse_bridge_rows(VERSE_1 + " " + VERSE_2, 2, VERSE_3)

    rows.postedit(_create_posteditor(client, {"segments_per_request": 2}))

    assert client.requests[0][-1]["content"].count("<passage_context>") == 1


def test_the_segments_of_a_verse_and_the_verse_after_it_are_shown_as_one_passage():
    client = MockLlmCompletionClient()
    refs = [VerseRef.from_string(vref, ORIGINAL_VERSIFICATION) for vref in ["MAT 1:1a", "MAT 1:1b", "MAT 1:2"]]
    sources = ["The book of the genealogy of Jesus Christ,", "the son of David, the son of Abraham.", VERSE_2]

    _create_posteditor(client, {"segments_per_request": 3}).postedit(refs, sources, DRAFTS)

    assert client.requests[0][-1]["content"].count("<passage_context>") == 1


def test_progress_is_shown_as_verses_are_postedited(capsys: pytest.CaptureFixture[str]):
    client = MockLlmCompletionClient()

    _create_posteditor(client).postedit(REFS, SOURCES, DRAFTS)

    assert f"{len(REFS)}/{len(REFS)}" in capsys.readouterr().err


def test_a_verse_that_fails_keeps_its_draft():
    client = MockLlmCompletionClient(refused_sources=[VERSE_2])

    postedited = _create_posteditor(client).postedit(REFS, SOURCES, DRAFTS)

    assert postedited == [client.postedit, DRAFTS[1], client.postedit]


def test_translation_memory_examples_come_from_the_training_corpus():
    client = MockLlmCompletionClient()
    target = "Abraham fue el padre de Isaac; Isaac, padre de Jacob; Jacob, padre de Judá y de sus hermanos;"
    training_corpus = TrainingCorpus([_row("MAT 1:2", VERSE_2, target)])

    _create_posteditor(client, training_corpus=training_corpus).postedit(REFS[2:], SOURCES[2:], DRAFTS[2:])

    translation_memory = _prompt_for(client, VERSE_3).split("<passage_context>")[0]
    assert f'<target lang="Spanish">{target}</target>' in translation_memory


def test_language_names_are_looked_up_from_iso_codes():
    client = MockLlmCompletionClient()

    _create_posteditor(client).postedit(REFS[:1], SOURCES[:1], DRAFTS[:1])

    assert "from English to Spanish" in client.requests[0][0]["content"]


def test_configured_language_names_override_the_lookup():
    client = MockLlmCompletionClient()

    _create_posteditor(client, {"target_language": "Bana"}).postedit(REFS[:1], SOURCES[:1], DRAFTS[:1])

    assert "from English to Bana" in client.requests[0][0]["content"]


def test_an_unknown_iso_without_a_language_name_raises():
    with pytest.raises(ValueError, match="infer.posteditor.target_language"):
        _create_posteditor(MockLlmCompletionClient(), trg_iso="zzz")


def test_a_missing_api_key_raises():
    with pytest.raises(MissingApiKeyError, match="OPENROUTER_API_KEY"):
        _create_posteditor_from(OpenRouterClientFactory(api_key=None), {})


def test_the_configured_model_is_requested():
    client_factory = MockOpenRouterClientFactory(MockLlmCompletionClient())

    _create_posteditor_from(client_factory, {"model": "openai/gpt-5"})

    assert client_factory.models == ["openai/gpt-5"]


def test_requests_go_to_openai_flex_then_openai_by_default():
    assert _request_parameters_for({}) == {
        "provider": {
            "only": ["openai/flex", "openai"],
            "order": ["openai/flex", "openai"],
            "allow_fallbacks": False,
        }
    }


def test_requests_are_routed_freely_without_a_provider():
    assert _request_parameters_for({"provider": None}) == {}


def test_a_configured_provider_is_the_only_one_requested():
    assert _request_parameters_for({"provider": "google-vertex/global/flex"}) == {
        "provider": {
            "only": ["google-vertex/global/flex"],
            "order": ["google-vertex/global/flex"],
            "allow_fallbacks": False,
        }
    }


def test_openrouter_settings_are_sent_with_every_request():
    request_parameters = _request_parameters_for({"openrouter": {"reasoning": {"effort": "low"}, "temperature": 0.2}})

    assert (request_parameters["reasoning"], request_parameters["temperature"]) == ({"effort": "low"}, 0.2)


def test_openrouter_provider_settings_override_the_routing():
    request_parameters = _request_parameters_for(
        {"provider": "google-vertex/global", "openrouter": {"provider": {"allow_fallbacks": True}}}
    )

    assert request_parameters["provider"]["allow_fallbacks"] is True
    assert request_parameters["provider"]["only"] == ["google-vertex/global"]


def _saved_prompts(exp_dir: Path) -> str:
    return (exp_dir / "llm_prompts.txt").read_text(encoding="utf-8")


def test_a_postedit_request_is_saved_as_post_editing_with_its_model_and_settings(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as request_log:
        settings = {"model": "openai/gpt-5", "provider": None, "openrouter": {"temperature": 0.2}}
        _create_posteditor(MockLlmCompletionClient(), settings, request_log=request_log).postedit(
            REFS[:1], SOURCES[:1], DRAFTS[:1]
        )

    saved = _saved_prompts(tmp_path)
    assert re.search(r"^Request type: +post-editing$", saved, re.MULTILINE)
    assert re.search(r"^Model: +openai/gpt-5$", saved, re.MULTILINE)
    assert re.search(r"^Settings: +temperature=0.2$", saved, re.MULTILINE)


def test_a_postedit_request_is_saved_with_its_prompt_and_response(tmp_path: Path):
    client = MockLlmCompletionClient()
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as request_log:
        _create_posteditor(client, request_log=request_log).postedit(REFS[:1], SOURCES[:1], DRAFTS[:1])

    saved = _saved_prompts(tmp_path)
    assert client.requests[0][-1]["content"] in saved
    assert re.search(r'^----- response -+\n\{"translation": "Texto poseditado."\}$', saved, re.MULTILINE)


def test_a_refused_postedit_request_is_saved_with_its_error(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as request_log:
        _create_posteditor(MockLlmCompletionClient(refused_sources=[VERSE_1]), request_log=request_log).postedit(
            REFS[:1], SOURCES[:1], DRAFTS[:1]
        )

    assert re.search(
        r"^----- error -+\nRefusalError: The provider refused the request.$", _saved_prompts(tmp_path), re.MULTILINE
    )


def test_the_postedit_requests_of_a_text_are_in_the_file_once_it_is_postedited(tmp_path: Path):
    with LLMRequestLog.create(tmp_path, save_prompts=True, dry_run=False) as request_log:
        _create_posteditor(MockLlmCompletionClient(), request_log=request_log).postedit(REFS, SOURCES, DRAFTS)

        assert _saved_prompts(tmp_path).count("Request type:") == len(REFS)


def test_the_client_is_closed_with_the_posteditor():
    client = MockLlmCompletionClient()

    with _create_posteditor(client):
        pass

    assert client.closed


class WordCountingClient(MockLlmCompletionClient):
    def supports_logprobs(self) -> bool:
        return True

    def count_tokens(self, text: str) -> Optional[int]:
        return len(text.split())


def _recording(client: MockLlmCompletionClient) -> RecordingLlmCompletionClient:
    return RecordingLlmCompletionClient(
        client, NullLLMRequestLog(), LLMRequestDescription("post-editing", "openai/gpt-5", {})
    )


def test_the_recording_client_supports_logprobs_when_the_client_it_wraps_does():
    assert _recording(WordCountingClient()).supports_logprobs()


def test_the_recording_client_counts_tokens_as_the_client_it_wraps_does():
    assert _recording(WordCountingClient()).count_tokens("three short words") == 3
