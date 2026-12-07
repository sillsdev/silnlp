import re
from pathlib import Path

from silnlp.common.environment import SilNlpEnv
from silnlp.common.onboard_project import OnboardingProject, OnboardingRequest, ProjectType


class MockOnboardingEnvironment(SilNlpEnv):
    def __init__(self, mt_dir: Path, pt_dir: Path):
        super().__init__(mt_dir=mt_dir)
        self._pt_dir = pt_dir


class MockOnboardingProject(OnboardingProject):
    def __init__(self, project_name: str, project_type: ProjectType, overwrite: bool, environment: SilNlpEnv):
        super().__init__(project_name, project_type, overwrite, environment)
        self.wildebeest_call = None
        self.stats_call = None
        self.alignment_call = None

    def wildebeest_analysis_wrapper(self, wildebeest_config: dict) -> None:
        self.wildebeest_call = wildebeest_config

    def calculate_tokenization_stats(
        self, stats_config: dict, ref_project_extract_file_names: list[str], ref_isos: list[str]
    ) -> None:
        self.stats_call = (stats_config, ref_project_extract_file_names, ref_isos)

    def align_wrapper(self, align_config: dict, ref_project_extract_file_names: list[str], iso_codes: set) -> None:
        self.alignment_call = (align_config, ref_project_extract_file_names, iso_codes)


class MockOnboardingRequest(OnboardingRequest):
    def __init__(self, config: dict, environment: SilNlpEnv):
        super().__init__(config, environment)
        self.main_project = MockOnboardingProject(
            self.main_project.project_name,
            ProjectType.MAIN,
            self.overwrite,
            environment,
        )
        self.reference_projects = [
            MockOnboardingProject(project.project_name, project.report.project_type, self.overwrite, environment)
            for project in self.reference_projects
        ]
        self.verse_counts_call = None

    def collect_verse_counts_wrapper(self, verse_counts_config: dict) -> None:
        self.verse_counts_call = verse_counts_config


def test_onboard_project_runs_a_request_with_launch_configuration_options(tmp_path: Path) -> None:
    (tmp_path / "MT").mkdir(parents=True, exist_ok=True)
    (tmp_path / "Paratext").mkdir(parents=True, exist_ok=True)
    (tmp_path / "Paratext" / "projects").mkdir(parents=True, exist_ok=True)
    environment = MockOnboardingEnvironment(mt_dir=tmp_path / "MT", pt_dir=tmp_path / "Paratext")
    config = {
        "onboarding": {
            "main_project": "ONBOARDING_TEST_MAIN",
            "draft_source": "ONBOARDING_TEST_DRAFT_SOURCE",
            "bt_project": "ONBOARDING_TEST_BT_Resource",
            "ref_projects": [],
            "copy_from": "/root/M/TEST_DIRECTORY",
            "datestamp": False,
            "overwrite": True,
            "extract_corpora": True,
            "collect_verse_counts": True,
            "wildebeest": True,
            "stats": True,
            "align": True,
            "planned_books": ["62"],
        }
    }
    request = MockOnboardingRequest(config, environment)

    request.prepare_and_upload_projects()
    request.process_onboarding_request()

    assert request.overwrite
    assert not request.datestamp
    assert request.extract_corpora
    assert request.collect_verse_counts
    assert request.wildebeest
    assert request.stats
    assert request.align
    assert request.planned_books == ["1JN"]
    assert request.config["onboarding"]["copy_from"] is None
    assert request.config["onboarding"]["datestamp"] is False
    assert request.main_project.get_extract_path().is_file()
    assert all(project.get_extract_path().is_file() for project in request.reference_projects)
    assert all(
        (environment.pt_projects_dir / project.project_name / "Settings.xml").is_file()
        for project in [request.main_project] + request.reference_projects
    )
    assert request.verse_counts_call == {}
    assert [project.wildebeest_call for project in [request.main_project] + request.reference_projects] == [
        {},
        {},
        {},
    ]
    ref_extract_names = [project.get_extract_path().stem for project in request.reference_projects]
    ref_isos = [project.get_extract_iso_code() for project in request.reference_projects]
    assert request.main_project.stats_call == (None, ref_extract_names, ref_isos)
    assert request.main_project.alignment_call == (
        None,
        ref_extract_names,
        {project.get_extract_iso_code() for project in [request.main_project] + request.reference_projects},
    )
    assert (request.output_folder / "onboarding_report.csv").is_file()
    assert (request.output_folder / "onboarding_config.yml").is_file()
    assert (request.output_folder / "onboarding.log").is_file()

    expected_results = Path("/root/M/TEST_DIRECTORY/ONBOARDING_TEST_RESULTS")
    file_names = ("onboarding.log", "onboarding_config.yml", "onboarding_report.csv")

    for file_name in file_names:
        actual = (request.output_folder / file_name).read_text()
        expected = (expected_results / file_name).read_text()
        if file_name == "onboarding.log":
            timestamp_pattern = r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} - "
            actual_log = re.sub(timestamp_pattern, "", actual, flags=re.MULTILINE)
            actual = actual_log.replace(f"{tmp_path}/", "")
            expected = re.sub(timestamp_pattern, "", expected, flags=re.MULTILINE)
        elif file_name == "onboarding_config.yml":
            actual = actual.replace(f"{tmp_path}/MT/experiments/", "")
        for actual_line, expected_line in zip(actual.splitlines(), expected.splitlines()):
            assert actual_line.strip() == expected_line.strip()

    bt_path = Path("/root/M/TEST_DIRECTORY/ONBOARDING_TEST_BT")
    if bt_path.is_file():
        bt_path.unlink()
    if tmp_path.is_dir():
        for file in tmp_path.rglob("*"):
            if file.is_file():
                file.unlink()
        tmp_path.rmdir()
