from pathlib import Path

from machine.corpora import FileParatextProjectSettingsParser

from silnlp.common.environment import SilNlpEnv


class ExtractCorporaTestEnvironment(SilNlpEnv):
    def __init__(self, data_dir: Path, assets_dir: Path | None = None):
        self._test_data_dir = data_dir
        self._test_assets_dir = assets_dir
        super().__init__()

    def _resolve_data_dir(self) -> Path:
        return self._test_data_dir

    @property
    def assets_dir(self) -> Path:
        if self._test_assets_dir is not None:
            return self._test_assets_dir
        return super().assets_dir


class ParatextProjectFixture:
    def __init__(self, data_dir: Path, name: str):
        self.project_dir = data_dir / "Paratext" / "projects" / name
        self.project_dir.mkdir(parents=True)
        (self.project_dir / "Settings.xml").write_text(
            "<ScriptureText>\n"
            "  <Versification>4</Versification>\n"
            "  <LanguageIsoCode>en:::</LanguageIsoCode>\n"
            "  <Language>English</Language>\n"
            "  <Encoding>65001</Encoding>\n"
            f"  <Name>{name}</Name>\n"
            f'  <Naming PrePart="" BookNameForm="41MAT" PostPart="{name}.SFM" />\n'
            "</ScriptureText>\n",
            encoding="utf-8",
        )
        self._settings = FileParatextProjectSettingsParser(self.project_dir).parse()

    def write_genesis(self) -> None:
        (self.project_dir / self._settings.get_book_file_name("GEN")).write_text(
            "\\id GEN\n\\c 1\n\\v 1 In the beginning God created the heavens and the earth.\n",
            encoding="utf-8",
        )

    def write_genesis_range(self) -> None:
        (self.project_dir / self._settings.get_book_file_name("GEN")).write_text(
            "\\id GEN\n\\c 1\n\\v 1-2 In the beginning God created the heavens and the earth.\n",
            encoding="utf-8",
        )

    def write_genesis_lemmas(self) -> None:
        ltg_dir = self.project_dir / "LTG"
        ltg_dir.mkdir()
        (ltg_dir / "41GEN.LTG").write_text(
            "\\id GEN\n\\c 1\n\\v 1 in|beginning God created the heavens and the earth.\n",
            encoding="utf-8",
        )
