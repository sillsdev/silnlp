from typing import List

from silnlp.nmt.dry_run_report import DryRunEstimate, DryRunReport
from silnlp.nmt.llm_usage import RequestUsage, UsageTotal

TOTAL_TITLE = "Dry run: in total, translating and post-editing would take"


class FakeEstimate(DryRunEstimate):
    def __init__(self, name: str, usage: RequestUsage, reports: List[str]) -> None:
        self._name = name
        self._usage = usage
        self._reports = reports

    def report_estimate(self) -> None:
        self._reports.append(self._name)

    def add_usage_to(self, total: UsageTotal) -> None:
        total.include(self._usage)


def test_a_report_of_one_estimate_logs_that_estimate_and_no_total(caplog):
    reports: List[str] = []
    report = DryRunReport([FakeEstimate("translating", RequestUsage.of_priced_request(100, 10, 1.25), reports)])

    with caplog.at_level("INFO"):
        report.log()

    assert reports == ["translating"]
    assert TOTAL_TITLE not in caplog.text


def test_a_report_of_two_estimates_logs_each_of_them_then_their_total(caplog):
    reports: List[str] = []
    translating = RequestUsage.of_priced_request(100, 10, 1.25)
    postediting = RequestUsage.of_priced_request(200, 20, 2.5)
    report = DryRunReport(
        [FakeEstimate("translating", translating, reports), FakeEstimate("post-editing", postediting, reports)]
    )

    with caplog.at_level("INFO"):
        report.log()

    assert reports == ["translating", "post-editing"]
    assert TOTAL_TITLE in caplog.text
    assert f"Cost {(translating + postediting).describe_cost()}" in " ".join(caplog.text.split())


def test_a_report_of_no_estimates_logs_nothing(caplog):
    with caplog.at_level("INFO"):
        DryRunReport([]).log()

    assert caplog.text == ""
