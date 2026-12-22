from pathlib import Path

from silnlp.common.environment import SilNlpEnv


class LocalDataSilNlpEnv(SilNlpEnv):
    def __init__(self, mt_experiments_dir: Path, scripture_dir: Path, paratext_projects_dir: Path) -> None:
        super().__init__(mt_experiments_dir=mt_experiments_dir)
        self._scripture_dir = scripture_dir
        self._paratext_projects_dir = paratext_projects_dir

    @property
    def mt_scripture_dir(self) -> Path:
        return self._scripture_dir

    @property
    def pt_projects_dir(self) -> Path:
        return self._paratext_projects_dir
