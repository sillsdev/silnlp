from abc import ABC, abstractmethod
from typing import List, Optional

from ..common.posteditor import (
    DryRunSegmentPosteditorFactory,
    OpenRouterClientFactory,
    OpenRouterSegmentPosteditorFactory,
    PosteditUsageEstimatorFactory,
    SegmentPosteditorFactory,
)
from .config import Config, DryRunModel, NMTModel
from .dry_run_report import DryRunEstimate, DryRunReport


class RunMode(ABC):
    """Whether a run sends its requests to hosted LLMs, or only estimates what they would cost."""

    @abstractmethod
    def create_model(
        self, config: Config, mixed_precision: bool = True, num_devices: int = 1, clearml_queue: Optional[str] = None
    ) -> NMTModel:
        pass

    @abstractmethod
    def segment_posteditor_factory(self) -> SegmentPosteditorFactory:
        pass

    @abstractmethod
    def finish(self) -> None:
        pass


class RealRun(RunMode):
    def __init__(self, client_factory: OpenRouterClientFactory) -> None:
        self._segment_posteditor_factory = OpenRouterSegmentPosteditorFactory(client_factory)

    def create_model(
        self, config: Config, mixed_precision: bool = True, num_devices: int = 1, clearml_queue: Optional[str] = None
    ) -> NMTModel:
        return config.create_model(mixed_precision, num_devices, clearml_queue)

    def segment_posteditor_factory(self) -> SegmentPosteditorFactory:
        return self._segment_posteditor_factory

    def finish(self) -> None:
        pass


class DryRun(RunMode):
    def __init__(self, estimator_factory: PosteditUsageEstimatorFactory, can_postedit: bool) -> None:
        # Every step shares one factory, so that its estimate covers all of the run's post-editing
        self._segment_posteditor_factory = DryRunSegmentPosteditorFactory(estimator_factory)
        self._can_postedit = can_postedit
        self._dry_run_model: Optional[DryRunModel] = None

    def create_model(
        self, config: Config, mixed_precision: bool = True, num_devices: int = 1, clearml_queue: Optional[str] = None
    ) -> NMTModel:
        dry_run_model = config.create_dry_run_model()
        if dry_run_model is not None:
            self._dry_run_model = dry_run_model
            return dry_run_model
        if not self._can_postedit:
            raise ValueError(
                "A dry run estimates what the requests to a hosted LLM would cost, so it needs an experiment "
                "with model_type: remote_llm, or post-editing."
            )
        # Post-editing would be sent the drafts this model makes, and making them sends nothing, so it runs as usual
        return config.create_model(mixed_precision, num_devices, clearml_queue)

    def segment_posteditor_factory(self) -> SegmentPosteditorFactory:
        # Even for a run not configured to post-edit, so that no step's post-editing is ever sent
        return self._segment_posteditor_factory

    def finish(self) -> None:
        estimates: List[DryRunEstimate] = [] if self._dry_run_model is None else [self._dry_run_model]
        if self._segment_posteditor_factory.would_postedit():
            estimates.append(self._segment_posteditor_factory)
        DryRunReport(estimates).log()
