from pathlib import Path

import pytest

from silnlp.common.extract_corpora import extract_corpora
from tests.utils.extract_corpora_test_utils import ExtractCorporaTestEnvironment, ParatextProjectFixture


def test_extract_corpora_returns_empty_output_when_no_projects_are_given(tmp_path: Path):
    environment = ExtractCorporaTestEnvironment(tmp_path)

    result = extract_corpora(set(), environment=environment)

    assert result.check_versification_output is None
    assert result.corpus_filename is None
    assert result.terms_count == 0
    assert result.range_line_count == 0
    assert not environment.mt_scripture_dir.exists()
    assert not environment.mt_terms_dir.exists()


def test_extract_corpora_writes_complete_scripture_corpus(tmp_path: Path):
    environment = ExtractCorporaTestEnvironment(tmp_path)
    project = ParatextProjectFixture(tmp_path, "UNIT")
    project.write_genesis()

    result = extract_corpora({"UNIT"}, environment=environment)

    expected_verse_refs = (environment.assets_dir / "vref.txt").read_text(encoding="utf-8").splitlines()
    corpus_lines = result.corpus_filename.read_text(encoding="utf-8").splitlines()
    assert result.corpus_filename == environment.mt_scripture_dir / "en-UNIT.txt"
    assert len(corpus_lines) == len(expected_verse_refs)
    assert corpus_lines[0] == "In the beginning God created the heavens and the earth."
    assert result.check_versification_output.matching is False
    assert len(result.check_versification_output.detected_versification) == 1
    assert result.check_versification_output.versification_error_count == 0
    assert result.check_versification_output.number_of_affected_verses == 0
    assert result.terms_count == 0
    assert result.range_line_count == 0


def test_extract_corpora_writes_marked_corpus_and_project_verse_refs(tmp_path: Path):
    environment = ExtractCorporaTestEnvironment(tmp_path)
    project = ParatextProjectFixture(tmp_path, "UNIT")
    project.write_genesis()

    result = extract_corpora(
        {"UNIT"},
        include_markers=True,
        extract_project_vrefs=True,
        environment=environment,
    )

    assert result.corpus_filename == environment.mt_scripture_dir / "en-UNIT-m.txt"
    project_vrefs = environment.mt_scripture_dir / "en-UNIT-m.vref.txt"
    assert project_vrefs.is_file()
    assert project_vrefs.read_text(encoding="utf-8").splitlines()[0] == "GEN 1:1"


def test_extract_corpora_accepts_an_explicit_parent_project(tmp_path: Path):
    environment = ExtractCorporaTestEnvironment(tmp_path)
    parent = ParatextProjectFixture(tmp_path, "PARENT")
    project = ParatextProjectFixture(tmp_path, "UNIT")
    parent.write_genesis()
    project.write_genesis()

    result = extract_corpora(
        {"UNIT"},
        parent_project="PARENT",
        environment=environment,
    )

    assert result.corpus_filename == environment.mt_scripture_dir / "en-UNIT.txt"


def test_extract_corpora_falls_back_to_surface_text_when_lemmas_are_unavailable(tmp_path: Path):
    environment = ExtractCorporaTestEnvironment(tmp_path)
    project = ParatextProjectFixture(tmp_path, "UNIT")
    project.write_genesis()

    result = extract_corpora({"UNIT"}, extract_lemmas=True, environment=environment)

    assert result.corpus_filename == environment.mt_scripture_dir / "en-UNIT.txt"
    assert result.corpus_filename.read_text(encoding="utf-8").splitlines()[0] == (
        "In the beginning God created the heavens and the earth."
    )


def test_extract_corpora_rejects_a_corpus_whose_line_count_is_unexpected(tmp_path: Path):
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    (assets_dir / "vref.txt").write_text("GEN 1:1\n", encoding="utf-8")
    environment = ExtractCorporaTestEnvironment(tmp_path, assets_dir)
    project = ParatextProjectFixture(tmp_path, "UNIT")
    project.write_genesis()

    with pytest.raises(ValueError) as error:
        extract_corpora({"UNIT"}, environment=environment)
    assert "is not equal to the expected 1" in str(error.value)


def test_extract_corpora_counts_a_verse_range_line(tmp_path: Path):
    environment = ExtractCorporaTestEnvironment(tmp_path)
    project = ParatextProjectFixture(tmp_path, "UNIT")
    project.write_genesis_range()

    result = extract_corpora({"UNIT"}, environment=environment)

    assert result.corpus_filename == environment.mt_scripture_dir / "en-UNIT.txt"
    assert result.range_line_count == 1


def test_extract_corpora_extracts_surface_forms_without_term_renderings(tmp_path: Path):
    environment = ExtractCorporaTestEnvironment(tmp_path)
    project = ParatextProjectFixture(tmp_path, "UNIT")
    project.write_genesis()

    result = extract_corpora(
        {"UNIT"},
        extract_surface_forms=True,
        environment=environment,
    )

    assert result.terms_count == 0
    assert not (environment.mt_terms_dir / "en-UNIT-Major-renderings.txt").exists()


def test_extract_corpora_accepts_a_project_specific_lemma_corpus(tmp_path: Path):
    environment = ExtractCorporaTestEnvironment(tmp_path)
    project = ParatextProjectFixture(tmp_path, "UNIT")
    project.write_genesis()
    project.write_genesis_lemmas()

    result = extract_corpora({"UNIT"}, extract_lemmas=True, environment=environment)

    assert result.corpus_filename == environment.mt_scripture_dir / "en-UNIT-lemmas.txt"
    assert result.corpus_filename.is_file()


def test_extract_corpora_reports_fewer_completed_verses_than_reference_corpus(tmp_path: Path):
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    source_vref = (Path(__file__).parents[2] / "silnlp" / "assets" / "vref.txt")
    first_ref = source_vref.read_text(encoding="utf-8").splitlines()[0]
    reference_lines = source_vref.read_text(encoding="utf-8").splitlines()
    (assets_dir / "vref.txt").write_text((first_ref + "\n") * len(reference_lines), encoding="utf-8")
    environment = ExtractCorporaTestEnvironment(tmp_path, assets_dir)
    project = ParatextProjectFixture(tmp_path, "UNIT")
    project.write_genesis()

    result = extract_corpora({"UNIT"}, environment=environment)

    assert result.corpus_filename is not None
    assert len(result.corpus_filename.read_text(encoding="utf-8").splitlines()) == len(
        (assets_dir / "vref.txt").read_text(encoding="utf-8").splitlines()
    )
