import logging
from abc import ABC, abstractmethod
from typing import List, Sequence

from .llm_usage import UsageTotal
from .usage_summary_table import UsageSummaryTable

LOGGER = logging.getLogger(__name__)


class DryRunEstimate(ABC):
    @abstractmethod
    def report_estimate(self) -> None:
        """Called once a run has finished, so that the whole run's estimate is logged as a single message."""

    @abstractmethod
    def add_usage_to(self, total: UsageTotal) -> None:
        pass


class DryRunReport:
    def __init__(self, estimates: Sequence[DryRunEstimate]) -> None:
        self._estimates: List[DryRunEstimate] = list(estimates)

    def log(self) -> None:
        for estimate in self._estimates:
            estimate.report_estimate()
        if len(self._estimates) > 1:
            self._log_total()

    def _log_total(self) -> None:
        total = UsageTotal()
        for estimate in self._estimates:
            estimate.add_usage_to(total)
        table = UsageSummaryTable("Dry run: in total, translating and post-editing would take")
        total.add_rows_to(table)
        # One record, so that nothing logged alongside can come between the table's rows.
        LOGGER.info(table.render())
