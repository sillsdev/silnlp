from typing import List, NoReturn, Optional, Tuple

import pytest

from silnlp.common.context_verses import TrainingCorpus
from silnlp.common.posteditor import DraftPosteditor, DraftPosteditorFactory, PosteditUsageEstimatorFactory
from silnlp.nmt.config import Config, DryRunModel, NMTModel
from silnlp.nmt.llm_usage import UsageTotal
from silnlp.nmt.run_mode import DryRun, RealRun, RunMode
from tests.smoke_tests.mock_llm_completion_client import (
    MockLlmCompletionClient,
    MockOpenRouterClientFactory,
    MockPosteditUsageEstimatorFactory,
)

TOTAL_TITLE = "Dry run: in total, translating and post-editing would take"
POSTEDITING_MODEL = "openrouter/some-model"


class FakeModel(NMTModel):
    """A model whose training and translating no test here reaches."""

    def __init__(self) -> None:
        pass

    def train(self) -> NoReturn:
        raise NotImplementedError

    def save_effective_config(self, path) -> NoReturn:
        raise NotImplementedError

    def translate_test_files(self, *args, **kwargs) -> NoReturn:
        raise NotImplementedError

    def translate(self, *args, **kwargs) -> NoReturn:
        raise NotImplementedError


class FakeDryRunModel(FakeModel, DryRunModel):
    def __init__(self, reports: List[str]) -> None:
        self._reports = reports

    def report_estimate(self) -> None:
        self._reports.append("translating")

    def add_usage_to(self, total: UsageTotal) -> None:
        pass


class FakeConfig(Config):
    """Builds the models it is given, and fails the test if asked for a drafting model it wasn't given."""

    def __init__(
        self, drafting_model: Optional[NMTModel] = None, dry_run_model: Optional[DryRunModel] = None
    ) -> None:
        self._drafting_model = drafting_model
        self._dry_run_model = dry_run_model
        self.model_arguments: Optional[Tuple[bool, int, Optional[str]]] = None

    def create_model(
        self, mixed_precision: bool = True, num_devices: int = 1, clearml_queue: Optional[str] = None
    ) -> NMTModel:
        if self._drafting_model is None:
            pytest.fail("the drafting model was built")
        self.model_arguments = (mixed_precision, num_devices, clearml_queue)
        return self._drafting_model

    def create_dry_run_model(self) -> Optional[DryRunModel]:
        return self._dry_run_model

    def create_tokenizer(self) -> NoReturn:
        raise NotImplementedError

    def _build_vocabs(self, stats: bool = False) -> NoReturn:
        raise NotImplementedError

    def _write_dictionary(self, *args, **kwargs) -> NoReturn:
        raise NotImplementedError


def create_posteditor(run_mode: RunMode) -> DraftPosteditor:
    return DraftPosteditorFactory(
        {"model": POSTEDITING_MODEL}, run_mode.segment_posteditor_factory()
    ).create_posteditor("en", "es", TrainingCorpus([]), [])


def test_a_dry_run_with_nothing_to_estimate_is_refused():
    dry_run = DryRun(PosteditUsageEstimatorFactory(), can_postedit=False)

    with pytest.raises(ValueError, match="model_type: remote_llm, or post-editing"):
        dry_run.create_model(FakeConfig(FakeModel()))


def test_a_dry_run_of_a_hosted_llm_uses_its_dry_run_model():
    dry_run_model = FakeDryRunModel([])
    dry_run = DryRun(PosteditUsageEstimatorFactory(), can_postedit=False)

    assert dry_run.create_model(FakeConfig(dry_run_model=dry_run_model)) is dry_run_model


def test_a_dry_run_of_postediting_builds_the_model_that_makes_the_drafts():
    drafting_model = FakeModel()
    config = FakeConfig(drafting_model)
    dry_run = DryRun(PosteditUsageEstimatorFactory(), can_postedit=True)

    assert dry_run.create_model(config, mixed_precision=False, num_devices=2, clearml_queue="queue") is drafting_model
    assert config.model_arguments == (False, 2, "queue")


def test_a_dry_run_produces_no_postedits():
    dry_run = DryRun(MockPosteditUsageEstimatorFactory(), can_postedit=True)

    with create_posteditor(dry_run) as posteditor:
        assert not posteditor.produces_postedits()


def test_finishing_a_dry_run_of_a_hosted_llm_reports_only_the_translation_estimate(caplog):
    reports: List[str] = []
    dry_run = DryRun(PosteditUsageEstimatorFactory(), can_postedit=False)
    dry_run.create_model(FakeConfig(dry_run_model=FakeDryRunModel(reports)))

    with caplog.at_level("INFO"):
        dry_run.finish()

    assert reports == ["translating"]
    assert TOTAL_TITLE not in caplog.text


def test_finishing_a_dry_run_of_postediting_reports_only_the_postediting_estimate(caplog):
    dry_run = DryRun(MockPosteditUsageEstimatorFactory(), can_postedit=True)
    dry_run.create_model(FakeConfig(FakeModel()))
    with create_posteditor(dry_run):
        pass

    with caplog.at_level("INFO"):
        dry_run.finish()

    assert f"Dry run: post-editing with {POSTEDITING_MODEL} would take" in caplog.text
    assert TOTAL_TITLE not in caplog.text


def test_finishing_a_dry_run_of_a_hosted_llm_that_postedits_reports_both_estimates_and_their_total(caplog):
    reports: List[str] = []
    dry_run = DryRun(MockPosteditUsageEstimatorFactory(), can_postedit=True)
    dry_run.create_model(FakeConfig(dry_run_model=FakeDryRunModel(reports)))
    with create_posteditor(dry_run):
        pass

    with caplog.at_level("INFO"):
        dry_run.finish()

    assert reports == ["translating"]
    assert f"Dry run: post-editing with {POSTEDITING_MODEL} would take" in caplog.text
    assert TOTAL_TITLE in caplog.text


def test_a_real_run_never_uses_the_dry_run_model():
    drafting_model = FakeModel()
    config = FakeConfig(drafting_model, FakeDryRunModel([]))
    real_run = RealRun(MockOpenRouterClientFactory(MockLlmCompletionClient()))

    assert real_run.create_model(config, mixed_precision=False, num_devices=2, clearml_queue="queue") is drafting_model
    assert config.model_arguments == (False, 2, "queue")


def test_a_real_run_produces_postedits():
    real_run = RealRun(MockOpenRouterClientFactory(MockLlmCompletionClient()))

    with create_posteditor(real_run) as posteditor:
        assert posteditor.produces_postedits()
