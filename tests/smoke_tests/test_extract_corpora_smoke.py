import logging
from pathlib import Path

from silnlp.common.environment import SilNlpEnv
from silnlp.common.extract_corpora import extract_corpora

SOURCE_PROJECT = Path(__file__).parent / "data" / "onboarding_projects" / "ONBOARDING_TEST_DRAFT_SOURCE"
EXPECTED_RESULTS = Path(__file__).parent / "expected_outputs" / "test_extract_corpora"


class ExtractCorporaSmokeEnvironment(SilNlpEnv):
    def __init__(self, data_dir: Path, mt_dir: Path):
        self._test_data_dir = data_dir
        super().__init__(mt_dir=mt_dir)

    def _resolve_data_dir(self) -> Path:
        return self._test_data_dir


def test_extract_corpora_creates_expected_marked_corpus_and_project_verse_refs(tmp_path: Path, caplog) -> None:
    environment = ExtractCorporaSmokeEnvironment(tmp_path, tmp_path / "MT")

    with caplog.at_level(logging.INFO):
        result = extract_corpora(
            {str(SOURCE_PROJECT)},
            include_markers=True,
            extract_lemmas=True,
            extract_project_vrefs=True,
            environment=environment,
        )

    actual_corpus = result.corpus_filename
    assert actual_corpus is not None
    assert actual_corpus.read_text(encoding="utf-8") == (
        EXPECTED_RESULTS / "en-ONBOARDING_TEST_DRAFT_SOURCE-m.txt"
    ).read_text(encoding="utf-8")

    actual_vrefs = environment.mt_scripture_dir / "en-ONBOARDING_TEST_DRAFT_SOURCE-m.vref.txt"
    assert actual_vrefs.read_text(encoding="utf-8") == (
        EXPECTED_RESULTS / "en-ONBOARDING_TEST_DRAFT_SOURCE-m.vref.txt"
    ).read_text(encoding="utf-8")

    # Background threads started by earlier tests, such as transformers' safetensors check, can log here too
    actual_log_lines = [
        f"{record.name} - {record.levelname} - {record.getMessage()}".replace(f"{tmp_path}/", "").replace(
            f"{SOURCE_PROJECT.parent}/", ""
        )
        for record in caplog.records
        if record.name.startswith("silnlp.")
    ]
    expected_log_lines = (EXPECTED_RESULTS / "EXPECTED_EXTRACT_LOG.txt").read_text(encoding="utf-8").splitlines()
    assert actual_log_lines == expected_log_lines
