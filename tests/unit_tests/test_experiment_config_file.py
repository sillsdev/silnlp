from pathlib import Path

import pytest

from silnlp.nmt.experiment_config_file import ExperimentConfigFile


def read_error(exp_dir: Path) -> str:
    with pytest.raises(FileNotFoundError) as error:
        ExperimentConfigFile(exp_dir).read()
    return str(error.value)


def test_a_config_file_is_read(tmp_path: Path) -> None:
    (tmp_path / "config.yml").write_text("model: test-model\ndata:\n  seed: 111\n", encoding="utf-8")

    assert ExperimentConfigFile(tmp_path).read() == {"model": "test-model", "data": {"seed": 111}}


def test_a_folder_without_a_config_file_is_said_to_exist(tmp_path: Path) -> None:
    assert read_error(tmp_path) == f"The experiment folder {tmp_path} exists, but it has no config.yml file."


def test_a_missing_experiment_folder_is_named(tmp_path: Path) -> None:
    message = read_error(tmp_path / "en-swh-8")

    assert f"The experiment folder {tmp_path / 'en-swh-8'} does not exist" in message
    assert f"The folder {tmp_path} exists, but it has no folder named en-swh-8." in message


def test_the_first_missing_folder_of_a_longer_path_is_named(tmp_path: Path) -> None:
    (tmp_path / "BT-Swahili").mkdir()

    message = read_error(tmp_path / "BT-Swahili" / "parents" / "en-swh-8")

    assert f"The folder {tmp_path / 'BT-Swahili'} exists, but it has no folder named parents." in message


def test_an_empty_config_file_is_reported_with_its_path(tmp_path: Path) -> None:
    (tmp_path / "config.yml").touch()

    with pytest.raises(RuntimeError) as error:
        ExperimentConfigFile(tmp_path).read()

    assert str(error.value) == f"Config file has no contents. Config file path: {tmp_path / 'config.yml'}"
