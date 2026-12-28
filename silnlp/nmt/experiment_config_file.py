from pathlib import Path

import yaml


class ExperimentConfigFile:
    def __init__(self, exp_dir: Path) -> None:
        self._exp_dir = exp_dir
        self._path = exp_dir / "config.yml"

    def read(self) -> dict:
        if not self._path.is_file():
            raise FileNotFoundError(self._describe_what_is_missing())
        with self._path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
        if not config:
            raise RuntimeError(f"Config file has no contents. Config file path: {self._path}")
        return config

    def _describe_what_is_missing(self) -> str:
        if self._exp_dir.is_dir():
            return f"The experiment folder {self._exp_dir} exists, but it has no config.yml file."
        message = f"The experiment folder {self._exp_dir} does not exist, so its config.yml file cannot be read."
        existing = next((folder for folder in self._exp_dir.parents if folder.is_dir()), None)
        if existing is not None:
            missing = self._exp_dir.relative_to(existing).parts[0]
            message += f" The folder {existing} exists, but it has no folder named {missing}."
        return message + " Check the experiment name."
