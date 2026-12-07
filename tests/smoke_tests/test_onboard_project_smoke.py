import csv
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from silnlp.common.environment import SilNlpEnv
from silnlp.common.onboard_project import OnboardingProject, OnboardingRequest, ProjectType


class MockOnboardingProject(OnboardingProject):
    def __init__(self, project_name: str, project_type: ProjectType, environment: SilNlpEnv):
        super().__init__(project_name, project_type, overwrite=True, environment=environment)
        self.settings = SimpleNamespace(
            full_name=f"Full {project_name}",
            name=project_name,
            language_code="eng",
            biblical_terms_list_type="Major",
            normalization_form="NFC",
            language="English",
        )
        self.stats_call = None
        self.alignment_call = None

    def extract_corpora_wrapper(self, extract_config: dict) -> None:
        self.extract_file = self.environment.mt_scripture_dir / f"eng-{self.project_name}.txt"
        self.extract_file.parent.mkdir(parents=True, exist_ok=True)
        self.extract_file.write_text("A smoke-test verse.\n", encoding="utf-8")
        self.extract_output = SimpleNamespace(
            check_versification_output=SimpleNamespace(
                detected_versification=[SimpleNamespace(value=1)],
                versification_error_count=0,
            ),
            terms_count=0,
            range_line_count=0,
        )

    def wildebeest_analysis_wrapper(self, wildebeest_config: dict) -> None:
        (self.output_folder / f"wildebeest_{self.project_name}.txt").write_text(
            "Mock Wildebeest analysis\n",
            encoding="utf-8",
        )

    def calculate_tokenization_stats(
        self, stats_config: dict, ref_project_extract_file_names: list[str], ref_isos: list[str]
    ) -> None:
        self.stats_call = (stats_config, ref_project_extract_file_names, ref_isos)

    def align_wrapper(self, align_config: dict, ref_project_extract_file_names: list[str], iso_codes: set) -> None:
        self.alignment_call = (align_config, ref_project_extract_file_names, iso_codes)
        with (self.output_folder / "corpus-stats.csv").open("w", encoding="utf-8", newline="") as output_file:
            writer = csv.writer(output_file)
            writer.writerow(["src_project", "trg_project", "align_score", "src_script", "trg_script"])
            for reference in ref_project_extract_file_names:
                writer.writerow([self.extract_file.stem, reference, 0.9, "Latn", "Latn"])


class MockOnboardingRequest(OnboardingRequest):
    def __init__(self, config: dict, environment: SilNlpEnv):
        super().__init__(config, environment)
        self.main_project = MockOnboardingProject(self.main_project.project_name, ProjectType.MAIN, environment)
        self.reference_projects = [
            MockOnboardingProject(project.project_name, project.report.project_type, environment)
            for project in self.reference_projects
        ]
        self.uploaded_project_names = []
        self.experiment_request = None

    def upload_project(self, onboarding_project: OnboardingProject) -> None:
        self.uploaded_project_names.append(onboarding_project.project_name)

    def collect_verse_counts_wrapper(self, verse_counts_config: dict) -> None:
        projects = [self.main_project] + self.reference_projects
        books = sorted(set(["GEN"] + self.planned_books))
        with (self.output_folder / "verse_counts.csv").open("w", encoding="utf-8", newline="") as output_file:
            writer = csv.writer(output_file)
            writer.writerow(["file", "Total"])
            writer.writerows([project.get_extract_path().stem, 100] for project in projects)
        with (self.output_folder / "verse_percentages.csv").open(
            "w", encoding="utf-8", newline=""
        ) as output_file:
            writer = csv.writer(output_file)
            writer.writerow(["file", *books, "NT", "OT", "Total"])
            for project in projects:
                writer.writerow([project.get_extract_path().stem, *([100] * len(books)), 100, 100, 100])

    def run_onboarding_experiments(self, clearml_tag: str) -> None:
        self.experiment_request = (str(self.output_folder), clearml_tag)


def test_onboard_project_runs_a_request_with_launch_configuration_options(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    config = {
        "onboarding": {
            "main_project": "SMOKE_MAIN",
            "draft_source": "SMOKE_DRAFT",
            "bt_project": "SMOKE_BT",
            "ref_projects": [],
            "copy_from": str(tmp_path / "OnboardingProjects"),
            "datestamp": True,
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
    request.process_onboarding_request(experiments=True, clearml_tag="dev")

    assert request.overwrite
    assert request.datestamp
    assert request.extract_corpora
    assert request.collect_verse_counts
    assert request.wildebeest
    assert request.stats
    assert request.align
    assert request.planned_books == ["1JN"]
    assert request.uploaded_project_names == ["SMOKE_MAIN", "SMOKE_DRAFT", "SMOKE_BT"]
    assert request.config["onboarding"]["copy_from"] is None
    assert request.config["onboarding"]["datestamp"] is False
    assert request.main_project.extract_file.is_file()
    assert (request.output_folder / "wildebeest_SMOKE_MAIN.txt").is_file()
    assert (request.output_folder / "wildebeest_SMOKE_DRAFT.txt").is_file()
    assert (request.output_folder / "wildebeest_SMOKE_BT.txt").is_file()
    assert (request.output_folder / "verse_counts.csv").is_file()
    assert request.main_project.stats_call[1] == [
        "eng-SMOKE_DRAFT",
        "eng-SMOKE_BT",
    ]
    assert request.main_project.stats_call[2] == ["eng", "eng"]
    assert request.main_project.alignment_call[1] == [
        "eng-SMOKE_DRAFT",
        "eng-SMOKE_BT",
    ]
    assert request.main_project.alignment_call[2] == {"eng"}
    assert (request.output_folder / "onboarding_report.csv").is_file()
    assert request.experiment_request == (str(request.output_folder), "dev")


def test_onboarding_cli_accepts_all_active_launch_arguments(tmp_path: Path):
    arguments = [
        "SMOKE_MAIN.zip",
        "--copy-from",
        str(tmp_path),
        "--draft-source",
        "SMOKE_DRAFT_Resource.zip",
        "--bt-project",
        "SMOKE_BT",
        "--extract-corpora",
        "--wildebeest",
        "--collect-verse-counts",
        "--datestamp",
        "--stats",
        "--align",
        "--planned-books",
        "62",
        "--experiments",
        "--overwrite",
        "--clearml-queue",
        "smoke-gpu",
        "--clearml-tag",
        "dev",
    ]
    result = subprocess.run(
        [sys.executable, "-m", "silnlp.common.onboard_project", *arguments],
        capture_output=True,
        cwd=Path(__file__).parents[2],
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Running this script on a GPU queue will not speed it up." in result.stderr
