import os
import subprocess
import sys
from pathlib import Path

from tests.utils.extract_corpora_test_utils import ParatextProjectFixture


def test_extract_corpora_cli_creates_scripture_corpus(tmp_path: Path):
    parent_project = ParatextProjectFixture(tmp_path, "PARENT")
    project = ParatextProjectFixture(tmp_path, "SMOKE")
    parent_project.write_genesis()
    project.write_genesis()
    environment = os.environ.copy()
    environment["SIL_NLP_DATA_PATH"] = str(tmp_path)
    environment["SIL_NLP_MT_DIR"] = "MT"
    environment.pop("SIL_NLP_MT_SCRIPTURE_DIR", None)
    environment.pop("SIL_NLP_MT_TERMS_DIR", None)
    versification_error_output = tmp_path / "versification_errors.txt"

    subprocess.run(
        [
            sys.executable,
            "-m",
            "silnlp.common.extract_corpora",
            "SMOKE",
            "--parent-project",
            "PARENT",
            "--versification-error-output-path",
            str(versification_error_output),
            "--markers",
            "--lemmas",
            "--project-vrefs",
            "--surface-forms",
        ],
        check=True,
        cwd=Path(__file__).parents[2],
        env=environment,
        capture_output=True,
        text=True,
    )

    corpus_path = tmp_path / "MT" / "scripture" / "en-SMOKE-m.txt"
    project_vrefs_path = tmp_path / "MT" / "scripture" / "en-SMOKE-m.vref.txt"
    corpus_lines = corpus_path.read_text(encoding="utf-8").splitlines()
    expected_verse_count = len(
        (Path(__file__).parents[2] / "silnlp" / "assets" / "vref.txt").read_text(encoding="utf-8").splitlines()
    )
    assert len(corpus_lines) == expected_verse_count
    assert corpus_lines[0] == "In the beginning God created the heavens and the earth."
    assert project_vrefs_path.is_file()
    assert project_vrefs_path.read_text(encoding="utf-8").splitlines()[0] == "GEN 1:1"
