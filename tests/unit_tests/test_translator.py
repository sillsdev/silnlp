from pathlib import Path
from typing import Generator, Iterable

from silnlp.common.context_verses import TrainingCorpus
from silnlp.common.draft_options import DraftOptions
from silnlp.common.environment import SilNlpEnv
from silnlp.common.posteditor import (
    DraftPosteditorFactory,
    OpenRouterSegmentPosteditorFactory,
    SegmentPosteditorFactory,
)
from silnlp.common.translation_data_structures import SentenceTranslation, SentenceTranslationGroup
from silnlp.common.translator import Translator
from tests.smoke_tests.mock_llm_completion_client import (
    MockDryRunSegmentPosteditorFactory,
    MockLlmCompletionClient,
    MockOpenRouterClientFactory,
)


class PlaceholderTranslator(Translator):
    """Makes blank placeholder drafts, as a dry run of a hosted LLM does."""

    def translate(
        self,
        sentences: Iterable[str],
        src_iso: str,
        trg_iso: str,
        produce_multiple_translations: bool = False,
    ) -> Generator[SentenceTranslationGroup, None, None]:
        for _ in sentences:
            yield SentenceTranslationGroup([SentenceTranslation("", [], [], None)])

    def produces_translations(self) -> bool:
        return False


def translate_placeholders_with_postediting(
    tmp_path: Path, segment_posteditor_factory: SegmentPosteditorFactory
) -> None:
    environment = SilNlpEnv.create_environment_with_mt_experiments_dir(tmp_path)
    source_path = tmp_path / "source.SFM"
    source_path.write_text("\\id MAT\n\\c 1\n\\v 1 one\n\\v 2 two\n", encoding="utf-8")
    draft_posteditor_factory = DraftPosteditorFactory(
        {"max_workers": 1, "context_verses": 1}, segment_posteditor_factory
    )
    with draft_posteditor_factory.create_posteditor("en", "es", TrainingCorpus([]), []) as posteditor:
        PlaceholderTranslator(environment).translate_usfm(
            source_path,
            tmp_path / "out.SFM",
            "en",
            "es",
            [],
            [],
            draft_options=DraftOptions([{"passage_consistency": True}], environment),
            posteditor=posteditor,
        )


def test_an_estimating_posteditor_is_given_placeholder_drafts(tmp_path: Path, caplog):
    segment_posteditor_factory = MockDryRunSegmentPosteditorFactory()

    with caplog.at_level("INFO"):
        translate_placeholders_with_postediting(tmp_path, segment_posteditor_factory)
        segment_posteditor_factory.report_estimate()

    assert "Dry run: post-editing with" in caplog.text
    assert not (tmp_path / "out.SFM").exists()


def test_a_real_posteditor_is_never_sent_placeholder_drafts(tmp_path: Path):
    client = MockLlmCompletionClient()

    translate_placeholders_with_postediting(
        tmp_path, OpenRouterSegmentPosteditorFactory(MockOpenRouterClientFactory(client))
    )

    assert client.requests == []
    assert not (tmp_path / "out.SFM").exists()
