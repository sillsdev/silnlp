from typing import List, Optional

import pytest
from machine.corpora import ScriptureRef

from silnlp.common.posteditor import (
    DraftPosteditor,
    OpenRouterClientFactory,
    PosteditorFactory,
    TrainingCorpus,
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
REFS = [ScriptureRef.parse("MAT 1:1"), ScriptureRef.parse("MAT 1:2"), ScriptureRef.parse("MAT 1:3")]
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
    trg_iso: str = "es",
) -> DraftPosteditor:
    posteditor_factory = PosteditorFactory({"max_workers": 1, "context_verses": 1, **(settings or {})})
    return posteditor_factory.create_posteditor(client, "en", trg_iso, training_corpus or TrainingCorpus([], [], []))


def _request_parameters_for(settings: dict) -> dict:
    client_factory = MockOpenRouterClientFactory(MockLlmCompletionClient())
    PosteditorFactory(settings).create_completion_client(client_factory)
    return client_factory.request_parameters[0]


def _prompt_for(client: MockLlmCompletionClient, source: str) -> str:
    return next(messages[-1]["content"] for messages in client.requests if messages[-1]["content"].endswith(source))


def test_verse_rows_are_replaced_by_the_postedit():
    client = MockLlmCompletionClient()

    postedited = _create_posteditor(client).postedit(REFS, SOURCES, DRAFTS)

    assert postedited == [client.postedit] * 3


def test_non_verse_rows_keep_their_draft_and_are_not_sent():
    client = MockLlmCompletionClient()
    refs = [ScriptureRef.parse("MAT 1:0/1:s1"), ScriptureRef.parse("MAT 1:1")]

    postedited = _create_posteditor(client).postedit(
        refs, ["The Genealogy of Jesus Christ", VERSE_1], ["La genealogía de Jesucristo", DRAFTS[0]]
    )

    assert postedited == ["La genealogía de Jesucristo", client.postedit]
    assert len(client.requests) == 1


def test_verses_with_empty_source_keep_their_draft_and_are_not_sent():
    client = MockLlmCompletionClient()

    postedited = _create_posteditor(client).postedit(REFS[:2], [VERSE_1, ""], [DRAFTS[0], ""])

    assert postedited == [client.postedit, ""]
    assert len(client.requests) == 1


def test_every_draft_is_postedited():
    client = MockLlmCompletionClient()
    rows = TranslatedTextRowCollection(
        [
            TranslatedTextRow(
                ref,
                source,
                SentenceTranslationGroup(
                    [SentenceTranslation(draft, [], [], None), SentenceTranslation(draft + "!", [], [], None)]
                ),
            )
            for ref, source, draft in zip(REFS, SOURCES, DRAFTS)
        ]
    )

    postedited_rows = rows.postedit(_create_posteditor(client))

    drafts: List[List[str]] = [draft.get_all_translations() for draft in postedited_rows.get_translated_drafts()]
    assert drafts == [[client.postedit] * 3, [client.postedit] * 3]
    assert len(client.requests) == 6


def test_a_neighbour_in_the_training_data_shows_its_target_as_context():
    client = MockLlmCompletionClient()
    target = "Tabla genealógica de Jesucristo, hijo de David, hijo de Abraham:"
    training_corpus = TrainingCorpus([VERSE_1], [target], ["MAT 1:1"])

    _create_posteditor(client, training_corpus=training_corpus).postedit(REFS[:2], SOURCES[:2], DRAFTS[:2])

    passage = _prompt_for(client, VERSE_2).split("<passage_context>")[-1]
    assert f'<target lang="Spanish">{target}</target>' in passage


def test_a_neighbour_outside_the_training_data_shows_only_its_source():
    client = MockLlmCompletionClient()

    _create_posteditor(client).postedit(REFS[:2], SOURCES[:2], DRAFTS[:2])

    passage = _prompt_for(client, VERSE_2).split("<passage_context>")[-1]
    assert f'<source lang="English">{VERSE_1}</source>\n    <target lang="Spanish" status="not_available"/>' in passage


def test_context_is_limited_to_the_configured_number_of_verses():
    client = MockLlmCompletionClient()

    _create_posteditor(client, {"context_verses": 1}).postedit(REFS, SOURCES, DRAFTS)

    prompt = _prompt_for(client, VERSE_1)
    assert VERSE_2 in prompt
    assert VERSE_3 not in prompt


def test_a_verse_that_fails_keeps_its_draft():
    client = MockLlmCompletionClient(refused_sources=[VERSE_2])

    postedited = _create_posteditor(client).postedit(REFS, SOURCES, DRAFTS)

    assert postedited == [client.postedit, DRAFTS[1], client.postedit]


def test_translation_memory_examples_come_from_the_training_corpus():
    client = MockLlmCompletionClient()
    target = "Abraham fue el padre de Isaac; Isaac, padre de Jacob; Jacob, padre de Judá y de sus hermanos;"
    training_corpus = TrainingCorpus([VERSE_2], [target], ["MAT 1:2"])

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
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        PosteditorFactory({}).create_completion_client(OpenRouterClientFactory(api_key=None))


def test_the_configured_model_is_requested():
    client_factory = MockOpenRouterClientFactory(MockLlmCompletionClient())

    PosteditorFactory({"model": "openai/gpt-5"}).create_completion_client(client_factory)

    assert client_factory.models == ["openai/gpt-5"]


def test_requests_require_every_parameter():
    assert _request_parameters_for({}) == {"provider": {"require_parameters": True}}


def test_a_configured_provider_is_the_only_one_requested():
    assert _request_parameters_for({"provider": "google-vertex/global/flex"}) == {
        "provider": {
            "require_parameters": True,
            "only": ["google-vertex/global/flex"],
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
