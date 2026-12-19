import re
import shutil
from pathlib import Path

from silnlp.common.environment import SilNlpEnv
from silnlp.common.onboard_project import OnboardingProject, OnboardingRequest, ProjectType


class MockOnboardingEnvironment(SilNlpEnv):
    def __init__(self, mt_dir: Path, pt_dir: Path):
        super().__init__(mt_dir=mt_dir)
        self._pt_dir = pt_dir


def test_onboard_project_runs_a_request_with_launch_configuration_options(tmp_path: Path) -> None:
    (tmp_path / "MT").mkdir(parents=True, exist_ok=True)
    (tmp_path / "Paratext").mkdir(parents=True, exist_ok=True)
    (tmp_path / "Paratext" / "projects").mkdir(parents=True, exist_ok=True)
    environment = MockOnboardingEnvironment(mt_dir=tmp_path / "MT", pt_dir=tmp_path / "Paratext")
    # Onboarding deletes files from the projects in copy_from, so it must not be given the originals
    incoming_projects_dir = tmp_path / "incoming"
    shutil.copytree(Path(__file__).parent / "data" / "onboarding_projects", incoming_projects_dir)
    config = {
        "onboarding": {
            "main_project": {"project_name": "ONBOARDING_TEST_MAIN"},
            "draft_source": {"project_name": "ONBOARDING_TEST_DRAFT_SOURCE", "overwrite": True},
            "bt_project": {"project_name": "ONBOARDING_TEST_BT_Resource", "overwrite": True},
            "ref_projects": [],
            "copy_from": str(incoming_projects_dir),
            "datestamp": False,
            "overwrite": False,
            "extract_corpora": True,
            "collect_verse_counts": True,
            "wildebeest": True,
            "stats": True,
            "align": True,
            "planned_books": ["62"],
        }
    }
    request = OnboardingRequest(config, environment, include_standard_align=False)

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
    assert (request.output_folder / "onboarding_report.csv").is_file()
    assert (request.output_folder / "onboarding_config.yml").is_file()
    assert (request.output_folder / "onboarding.log").is_file()

    expected_results = Path(__file__).parent / "expected_outputs" / "test_onboard_project"
    file_names = ("onboarding_config.yml", "onboarding_report.csv")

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
        assert [line.strip() for line in actual.splitlines()] == [line.strip() for line in expected.splitlines()]
