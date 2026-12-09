from typing import Callable, Dict, List

import numpy as np
import pytest
from machine.scripture import ORIGINAL_VERSIFICATION, VerseRef

from silnlp.nmt.consistency.baseline import BaselineScores, ExpectedScores, LevelCalibration, ToleranceCalibration
from silnlp.nmt.consistency.statistics import BandRule, BootstrapInterval


def baseline_row(reference: str, score: float, tokens: int = 10) -> Dict[str, str]:
    return {"reference": reference, "score": str(score), "tokens": str(tokens)}


def vref(text: str) -> VerseRef:
    return VerseRef.from_string(text, ORIGINAL_VERSIFICATION)


def test_the_interval_brackets_the_weighted_mean() -> None:
    weights = [10, 20, 30, 40]
    values = [-1.0, -0.5, -2.0, -0.2]

    low, high = BootstrapInterval(500, np.random.default_rng(0)).interval(weights, values)

    mean = sum(w * v for w, v in zip(weights, values)) / sum(weights)
    assert low <= mean <= high


def test_identical_verses_give_a_zero_width_interval() -> None:
    low, high = BootstrapInterval(100, np.random.default_rng(0)).interval([5, 7, 9], [-0.4, -0.4, -0.4])

    assert (low, high) == pytest.approx((-0.4, -0.4))


def test_more_verses_give_a_narrower_interval() -> None:
    rng = np.random.default_rng(1)
    values: List[float] = rng.normal(-1.0, 0.5, 400).tolist()

    few_low, few_high = BootstrapInterval(500, np.random.default_rng(0)).interval([1] * 20, values[:20])
    many_low, many_high = BootstrapInterval(500, np.random.default_rng(0)).interval([1] * 400, values)

    assert many_high - many_low < few_high - few_low


def test_a_significant_deviation_beyond_the_tolerance_is_below_expected() -> None:
    assert BandRule(0.1).label(-0.3, -0.4, -0.2, 10) == "below expected"


def test_a_significant_deviation_within_the_tolerance_is_slightly_below() -> None:
    assert BandRule(0.1).label(-0.05, -0.08, -0.02, 10) == "slightly below"


def test_an_interval_containing_zero_is_as_expected() -> None:
    assert BandRule(0.1).label(-0.3, -0.6, 0.01, 10) == "as expected"


def test_a_significantly_positive_deviation_is_above_expected() -> None:
    assert BandRule(0.1).label(0.2, 0.1, 0.3, 10) == "above expected"


def test_expected_scores_are_relative_to_each_baselines_mean() -> None:
    expected = ExpectedScores([BaselineScores([baseline_row("GEN 1:1", -1.0), baseline_row("GEN 1:2", -3.0)])])

    assert expected.expected_for(vref("GEN 1:1")) == pytest.approx(1.0)
    assert expected.expected_for(vref("GEN 1:2")) == pytest.approx(-1.0)


def test_baselines_that_score_higher_overall_do_not_dominate() -> None:
    low_scoring = [baseline_row("GEN 1:1", -3.0), baseline_row("GEN 1:2", -5.0)]
    high_scoring = [baseline_row("GEN 1:1", 0.0), baseline_row("GEN 1:2", 0.0)]

    expected = ExpectedScores([BaselineScores(low_scoring), BaselineScores(high_scoring)])

    assert expected.expected_for(vref("GEN 1:1")) == pytest.approx((1.0 + 0.0) / 2)


def test_a_baseline_verse_range_is_found_by_its_first_verse() -> None:
    expected = ExpectedScores([BaselineScores([baseline_row("GEN 1:1-2", -1.0), baseline_row("GEN 1:3", -3.0)])])

    assert expected.expected_for(vref("GEN 1:1")) == pytest.approx(1.0)


def test_a_verse_no_baseline_covers_has_no_expected_score() -> None:
    expected = ExpectedScores([BaselineScores([baseline_row("GEN 1:1", -1.0)])])

    assert expected.expected_for(vref("EXO 1:1")) is None


def calibrated_tolerance(calibration: ToleranceCalibration, unit_of: Callable[[VerseRef], str]) -> float:
    return float(calibration.calibrate(unit_of).tolerance_cell())


def baseline(*scores: float) -> BaselineScores:
    return BaselineScores([baseline_row(f"GEN 1:{v}", s) for v, s in enumerate(scores, start=1)])


def test_identical_baselines_calibrate_a_zero_tolerance() -> None:
    expected = ExpectedScores([baseline(-1.0, -2.0, -3.0), baseline(-1.0, -2.0, -3.0)])

    tolerance = calibrated_tolerance(ToleranceCalibration(expected, 0.1), lambda v: str(v))

    assert tolerance == pytest.approx(0.0, abs=1e-9)


def test_baselines_that_disagree_more_calibrate_a_larger_tolerance() -> None:
    close = ExpectedScores([baseline(-1.0, -2.0, -3.0, -4.0), baseline(-1.1, -1.9, -3.1, -3.9)])
    far = ExpectedScores([baseline(-1.0, -2.0, -3.0, -4.0), baseline(-2.0, -1.0, -4.0, -3.0)])

    close_tolerance = calibrated_tolerance(ToleranceCalibration(close, 0.1), lambda v: str(v))
    far_tolerance = calibrated_tolerance(ToleranceCalibration(far, 0.1), lambda v: str(v))

    assert 0 < close_tolerance < far_tolerance


def test_larger_units_average_away_verse_disagreement() -> None:
    expected = ExpectedScores([baseline(-1.0, -2.0, -3.0, -4.0), baseline(-2.0, -1.0, -4.0, -3.0)])
    calibration = ToleranceCalibration(expected, 0.1)

    by_verse = calibrated_tolerance(calibration, lambda v: str(v))
    by_pair = calibrated_tolerance(calibration, lambda v: str((v.verse_num + 1) // 2))

    assert by_pair < by_verse


def test_one_baseline_cannot_calibrate() -> None:
    assert not ExpectedScores([baseline(-1.0)]).can_calibrate()


def test_a_unit_with_too_few_verses_gets_no_band() -> None:
    assert BandRule(0.1).label(-0.6, -0.6, -0.6, 1) == "too few verses"


def test_a_spread_wider_than_every_reference_is_less_even_than_typical() -> None:
    assert LevelCalibration(0.1, [0.10, 0.12, 0.15], 0.1).evenness_cells(0.2)[-1] == "less even than typical"


def test_a_spread_narrower_than_every_reference_is_more_even_than_typical() -> None:
    assert LevelCalibration(0.1, [0.10, 0.12, 0.15], 0.1).evenness_cells(0.05)[-1] == "more even than typical"


def test_a_spread_within_the_references_is_typical() -> None:
    cells = LevelCalibration(0.1, [0.10, 0.12, 0.15], 0.1).evenness_cells(0.13)

    assert cells == ["0.1000", "0.1200", "0.1500", "typical"]


def test_far_more_units_below_expected_than_the_reference_share_is_flagged() -> None:
    cells = LevelCalibration(0.1, [0.1], 0.1).below_expected_cells(30, 100)

    assert cells == ["0.100", "more often below expected than typical"]


def test_a_below_expected_share_near_the_reference_share_is_typical() -> None:
    assert LevelCalibration(0.1, [0.1], 0.1).below_expected_cells(11, 100)[-1] == "typical"


def test_far_fewer_units_below_expected_than_the_reference_share_is_flagged() -> None:
    assert (
        LevelCalibration(0.1, [0.1], 0.1).below_expected_cells(0, 100)[-1] == "less often below expected than typical"
    )


def test_a_fixed_tolerance_has_no_reference_to_compare_with() -> None:
    calibration = LevelCalibration(0.1, None, None)

    assert (calibration.evenness_cells(0.2), calibration.below_expected_cells(3, 10)) == (["", "", "", ""], ["", ""])
