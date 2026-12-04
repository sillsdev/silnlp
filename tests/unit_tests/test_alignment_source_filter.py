import logging
from pathlib import Path
from typing import List

from silnlp.common.alignment_source_filter import AlignmentSourceFilter, LatestDatedStems, PartialScriptureStems


def kept_stems(stems: List[str]) -> List[str]:
    source_filter = AlignmentSourceFilter(PartialScriptureStems(), LatestDatedStems(), logging.getLogger(__name__))
    return [file.stem for file in source_filter.keep_useful([Path(f"{stem}.txt") for stem in stems])]


def test_only_the_latest_dated_extract_is_kept() -> None:
    stems = [
        "xyz-Alpha_2024_07_03",
        "xyz-Alpha_2024_07_04",
        "xyz-Alpha_2024_08_07",
        "xyz-Alpha_2026_06_11",
    ]

    assert kept_stems(stems) == ["xyz-Alpha_2026_06_11"]


def test_dated_extracts_with_different_suffixes_are_compared_separately() -> None:
    stems = ["xyz-Beta_2026_01_01", "xyz-Beta_2026_05_20", "xyz-Beta_2026_01_01_clean", "xyz-Beta_2026_05_20_clean"]

    assert kept_stems(stems) == ["xyz-Beta_2026_05_20", "xyz-Beta_2026_05_20_clean"]


def test_dated_extracts_of_different_languages_are_compared_separately() -> None:
    stems = ["xya-Gamma_2026_07_27", "xyb-Gamma_2026_07_28"]

    assert kept_stems(stems) == stems


def test_undated_extracts_are_kept() -> None:
    assert kept_stems(["xyz-Delta", "xyz-Epsilon"]) == ["xyz-Delta", "xyz-Epsilon"]


def test_xri_extracts_are_excluded_whatever_the_case() -> None:
    assert kept_stems(["xyz-XriZeta.100.all", "xyz-XRI-2024-08-14", "xyz-eta_xri_best", "xyz-Delta"]) == ["xyz-Delta"]


def test_names_extracts_are_excluded() -> None:
    assert kept_stems(["xyz-Theta_names", "xyz-Delta"]) == ["xyz-Delta"]


def test_book_code_between_separators_is_excluded() -> None:
    assert kept_stems(["xyz-Iota.GEN.text", "xyz-Kappa_1SA", "xyz-Delta"]) == ["xyz-Delta"]


def test_book_code_next_to_digits_is_excluded() -> None:
    assert kept_stems(["xyz-Lambda_MRK13to16", "xyz-Lambda_first500MRK", "xyz-Delta"]) == ["xyz-Delta"]


def test_book_code_joined_to_letters_is_kept() -> None:
    assert kept_stems(["xyz-muGEN", "xyz-BEST_Nu", "xyz-XIMAT"]) == ["xyz-BEST_Nu", "xyz-XIMAT", "xyz-muGEN"]


def test_project_named_after_a_book_is_kept() -> None:
    assert kept_stems(["xyz-HEB", "xyz-MAL_2025_11_21"]) == ["xyz-HEB", "xyz-MAL_2025_11_21"]


def test_lower_case_book_name_is_kept() -> None:
    assert kept_stems(["xyz-mat_asr"]) == ["xyz-mat_asr"]


def test_excluded_extract_does_not_supersede_an_older_full_extract() -> None:
    assert kept_stems(["xyz-Omicron_2025_01_01", "xyz-Omicron_LUK_2025_11_05"]) == ["xyz-Omicron_2025_01_01"]


def test_terms_extracts_are_excluded() -> None:
    assert kept_stems(["xyz-Pi_JER_terms", "xyz-RhoTerms", "xyz-Delta"]) == ["xyz-Delta"]


def test_words_extracts_are_excluded() -> None:
    assert kept_stems(["xyz-sigma.src_words", "xyz-Delta"]) == ["xyz-Delta"]


def test_test_extracts_are_excluded_whatever_the_case() -> None:
    assert kept_stems(["xyz-TEST_Tau", "xyz-test_upsilon", "xyz-phi.test", "xyz-Delta"]) == ["xyz-Delta"]


def test_ai_drafts_are_excluded_whatever_the_case() -> None:
    assert kept_stems(["xyz-Chi_AI", "xyz-psi_ai1", "xyz-Delta"]) == ["xyz-Delta"]


def test_nllb_model_size_drafts_are_excluded() -> None:
    assert kept_stems(["xyz-Omega_600M", "xyz-Omega_1.3B", "xyz-Omega_3.3B", "xyz-Delta"]) == ["xyz-Delta"]
