import csv
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from silnlp.common.environment import SilNlpEnv
from silnlp.common.onboard_project import (
    OnboardingProject,
    OnboardingReportCreator,
    OnboardingRequest,
    ProjectType,
    copy_file,
    create_paratext_project_folder_if_not_exists,
    get_config,
)


class IsolatedProjectEnvironment(SilNlpEnv):
    def __init__(self, root: Path):
        super().__init__(mt_dir=root / "MT", mt_experiments_dir=root / "MT" / "experiments")
        self.projects_dir = root / "Paratext" / "projects"

    @property
    def pt_projects_dir(self) -> Path:
        return self.projects_dir


def test_onboarding_request_deduplicates_reference_projects_and_converts_book_ids(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    request = OnboardingRequest(
        {
            "onboarding": {
                "main_project": "MAIN",
                "draft_source": "DRAFT",
                "bt_project": "BT",
                "ref_projects": ["DRAFT", "REF", "BT", "REF"],
                "completed_books": ["1", "2"],
                "planned_books": ["3"],
            }
        },
        environment,
    )

    assert [(project.project_name, project.report.project_type) for project in request.reference_projects] == [
        ("DRAFT", ProjectType.DRAFT_SOURCE),
        ("BT", ProjectType.BT),
        ("REF", ProjectType.REFERENCE),
    ]
    assert request.completed_books == ["GEN", "EXO"]
    assert request.planned_books == ["LEV"]


def test_resource_project_name_removes_resource_suffix_without_datestamp(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    project = OnboardingProject("unused", ProjectType.MAIN, False, environment)

    assert project.rename_project("my-project_Resource", datestamp=True) == "my_project"
    assert project.is_resource()


def test_non_resource_project_name_normalizes_hyphens_and_adds_datestamp(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    project = OnboardingProject("unused", ProjectType.MAIN, False, environment)

    assert re.fullmatch(r"my_project_\d{4}_\d{2}_\d{2}", project.rename_project("my-project", datestamp=True))
    assert not project.is_resource()


def test_resource_hash_remains_stable_after_cache_write(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    resource_path = tmp_path / "resource"
    resource_path.mkdir()
    (resource_path / "Settings.xml").write_text("<Settings />", encoding="utf-8")
    project = OnboardingProject("RESOURCE", ProjectType.REFERENCE, False, environment)

    first_hash = project.generate_resource_hash(resource_path)

    assert (resource_path / ".resource_hash").read_text(encoding="utf-8") == f"relative-v1:{first_hash}"
    assert project.generate_resource_hash(resource_path) == first_hash


def test_extract_path_is_discovered_and_iso_code_is_cached(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    extract_path = environment.mt_scripture_dir / "qaa-SMOKE.txt"
    extract_path.parent.mkdir(parents=True)
    extract_path.write_text("text\n", encoding="utf-8")
    project = OnboardingProject("SMOKE", ProjectType.MAIN, False, environment)

    assert project.get_extract_path() == extract_path
    assert project.get_extract_iso_code() == "qaa"


def test_get_project_settings_raises_when_settings_file_is_missing(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    project = OnboardingProject("SMOKE", ProjectType.MAIN, False, environment)
    project.local_project_path = tmp_path / "missing"

    with pytest.raises(FileNotFoundError, match="Settings.xml"):
        project.get_project_settings(project.local_project_path)


def test_check_for_project_errors_rejects_a_missing_local_folder(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    project = OnboardingProject("SMOKE", ProjectType.MAIN, False, environment)
    project.local_project_path = tmp_path / "missing"

    with pytest.raises(FileNotFoundError, match="does not exist"):
        project.check_for_project_errors()


def test_check_for_project_errors_rejects_a_folder_without_settings(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    project = OnboardingProject("SMOKE", ProjectType.MAIN, False, environment)
    project.local_project_path = tmp_path / "project"
    project.local_project_path.mkdir()

    with pytest.raises(FileNotFoundError, match="Settings.xml"):
        project.check_for_project_errors()


def test_check_resource_hash_matches_identical_project_contents(tmp_path: Path):
    environment = IsolatedProjectEnvironment(tmp_path)
    local_project_path = tmp_path / "local"
    bucket_project_path = environment.pt_projects_dir / "RESOURCE"
    for path in (local_project_path, bucket_project_path):
        path.mkdir(parents=True)
        (path / "project.txt").write_text("same contents\n", encoding="utf-8")
    project = OnboardingProject("RESOURCE", ProjectType.REFERENCE, False, environment)
    project.local_project_path = local_project_path

    assert project.check_resource_hash()


def test_check_resource_hash_rejects_different_project_contents(tmp_path: Path):
    environment = IsolatedProjectEnvironment(tmp_path)
    local_project_path = tmp_path / "local"
    bucket_project_path = environment.pt_projects_dir / "RESOURCE"
    local_project_path.mkdir()
    bucket_project_path.mkdir(parents=True)
    (local_project_path / "project.txt").write_text("new\n", encoding="utf-8")
    (bucket_project_path / "project.txt").write_text("old\n", encoding="utf-8")
    project = OnboardingProject("RESOURCE", ProjectType.REFERENCE, False, environment)
    project.local_project_path = local_project_path

    assert not project.check_resource_hash()


def test_update_resource_renames_the_existing_resource(tmp_path: Path):
    environment = IsolatedProjectEnvironment(tmp_path)
    resource_path = environment.pt_projects_dir / "RESOURCE"
    resource_path.mkdir(parents=True)
    project = OnboardingProject("RESOURCE", ProjectType.REFERENCE, False, environment)

    project.update_resource()

    assert not resource_path.exists()
    renamed_paths = list(environment.pt_projects_dir.glob("RESOURCE_[0-9][0-9][0-9][0-9]_*"))
    assert len(renamed_paths) == 1
    assert renamed_paths[0].is_dir()


def test_update_resource_leaves_a_missing_resource_unchanged(tmp_path: Path, caplog):
    environment = IsolatedProjectEnvironment(tmp_path)
    project = OnboardingProject("RESOURCE", ProjectType.REFERENCE, False, environment)

    project.update_resource()

    assert not (environment.pt_projects_dir / "RESOURCE").exists()
    assert "Uploading new resource" in caplog.text


def test_report_dictionary_formats_optional_and_boolean_values(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    project = OnboardingProject("MAIN", ProjectType.MAIN, False, environment)
    report = project.report
    report.name_on_bucket = "MAIN"
    report.lang_in_nllb = True
    report.script_in_nllb = False
    report.versification = [1, 2]
    report.mean_tokens_per_verse = 3.141
    report.mean_char_per_token = 1.23456
    report.completed_books = ["GEN", "EXO"]

    report_dict = report.generate_dict()

    assert report_dict["Project Type"] == "Main"
    assert report_dict["Language in NLLB"] == "yes"
    assert report_dict["Script in NLLB"] == "no"
    assert report_dict["Versification"] == "1;2"
    assert report_dict["Mean Tokens Per Verse"] == "3.14"
    assert report_dict["Mean Char Per Token"] == "1.235"
    assert report_dict["Completed Books"] == "GEN;EXO"
    assert report_dict["Versification Error Count"] is None


def test_setup_output_assigns_the_shared_request_folder_to_projects(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    request = OnboardingRequest(
        {"onboarding": {"main_project": "MAIN", "ref_projects": ["REF"]}},
        environment,
    )

    request.setup_output()

    expected_output = environment.mt_experiments_dir / "_OnboardingRequests" / "MAIN_Request"
    assert request.output_folder == expected_output
    assert expected_output.is_dir()
    assert request.main_project.output_folder == expected_output
    assert request.reference_projects[0].output_folder == expected_output


def test_report_creator_adds_flags_for_mismatched_projects(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    main_project = OnboardingProject("MAIN", ProjectType.MAIN, False, environment)
    reference_project = OnboardingProject("REF", ProjectType.REFERENCE, False, environment)
    main_project.report.normalization = "NFD"
    main_project.report.versification = [1]
    main_project.report.completed_books = ["GEN"]
    reference_project.report.normalization = "NFC"
    reference_project.report.versification = [2]
    reference_project.report.completed_books = ["EXO"]
    creator = OnboardingReportCreator(
        tmp_path / "report.csv",
        planned_books=["LEV"],
        completed_books=["GEN"],
        main_project=main_project,
        reference_projects=[reference_project],
    )

    creator.add_flags()

    assert {flag.column_name for flag in creator.flags} == {
        "Normalization",
        "Versification",
        "Language in NLLB",
        "Script in NLLB",
        "Books for Training",
        "Books to Translate",
    }


def test_report_creator_does_not_flag_compatible_projects(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    main_project = OnboardingProject("MAIN", ProjectType.MAIN, False, environment)
    reference_project = OnboardingProject("REF", ProjectType.REFERENCE, False, environment)
    for project in (main_project, reference_project):
        project.report.normalization = "NFC"
        project.report.versification = [1]
        project.report.lang_in_nllb = True
        project.report.script_in_nllb = True
    main_project.report.completed_books = ["GEN"]
    reference_project.report.completed_books = ["GEN", "LEV"]
    creator = OnboardingReportCreator(
        tmp_path / "report.csv",
        planned_books=["LEV"],
        completed_books=["GEN"],
        main_project=main_project,
        reference_projects=[reference_project],
    )

    creator.add_flags()

    assert creator.flags == []


def test_report_creator_writes_project_counts_and_book_status(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    output_folder = tmp_path / "output"
    output_folder.mkdir()
    main_project = OnboardingProject("MAIN", ProjectType.MAIN, False, environment)
    reference_project = OnboardingProject("REF", ProjectType.REFERENCE, False, environment)
    for project in (main_project, reference_project):
        project.set_output_folder(output_folder)
        project.extract_file = Path(f"eng-{project.project_name}.txt")
        project.extract_output = SimpleNamespace(
            check_versification_output=SimpleNamespace(
                detected_versification=[SimpleNamespace(value=1)],
                versification_error_count=0,
            ),
            terms_count=0,
            range_line_count=0,
        )
        project.settings = SimpleNamespace(
            full_name=f"Full {project.project_name}",
            name=project.project_name,
            language_code="eng",
            biblical_terms_list_type="Major",
            normalization_form="NFC",
            language="English",
        )
    (output_folder / "verse_counts.csv").write_text(
        "file,Total\neng-MAIN,100\neng-REF,120\n",
        encoding="utf-8",
    )
    (output_folder / "verse_percentages.csv").write_text(
        "file,GEN,EXO,LEV,NT,OT,Total\neng-MAIN,100,100,0,50,100,75\neng-REF,100,0,100,50,100,75\n",
        encoding="utf-8",
    )
    (output_folder / "corpus-stats.csv").write_text(
        "src_project,trg_project,align_score,src_script,trg_script\n"
        "eng-MAIN,eng-REF,0.75,Latn,Latn\n"
        "eng-REF,eng-MAIN,0.85,Latn,Latn\n",
        encoding="utf-8",
    )
    creator = OnboardingReportCreator(
        tmp_path / "report.csv",
        planned_books=["LEV"],
        completed_books=["GEN"],
        main_project=main_project,
        reference_projects=[reference_project],
    )

    creator.create_report_csv()

    with (tmp_path / "report.csv").open("r", encoding="utf-8", newline="") as report_file:
        rows = {row["Project Type"]: row for row in csv.DictReader(report_file)}
    assert rows["Verse Count"]["Main"] == "100"
    assert rows["Verse Count"]["Reference"] == "120"
    assert rows["Completed Books"]["Main"] == "GEN;EXO"
    assert rows["Completed Books"]["Reference"] == "GEN;LEV"
    assert rows["Books for Training"]["Reference"] == "yes"
    assert rows["Books to Translate"]["Reference"] == "yes"
    assert rows["Extra Books"]["Main"] == "EXO"
    assert rows["Alignment with Main"]["Main"] == "0.75"


def test_copy_file_preserves_existing_content_unless_overwriting(tmp_path: Path):
    source_path = tmp_path / "source.txt"
    target_path = tmp_path / "target.txt"
    source_path.write_text("source\n", encoding="utf-8")
    target_path.write_text("target\n", encoding="utf-8")

    copy_file(source_path, target_path)
    assert target_path.read_text(encoding="utf-8") == "target\n"

    copy_file(source_path, target_path, overwrite=True)
    assert target_path.read_text(encoding="utf-8") == "source\n"


def test_get_config_reads_yaml_and_returns_empty_for_an_empty_path(tmp_path: Path):
    config_path = tmp_path / "config.yml"
    config_path.write_text("onboarding:\n  main_project: SMOKE\n", encoding="utf-8")

    assert get_config("") == {}
    assert get_config(str(config_path)) == {"onboarding": {"main_project": "SMOKE"}}


def test_create_paratext_project_folder_creates_and_reuses_the_project_directory(tmp_path: Path):
    environment = IsolatedProjectEnvironment(tmp_path)
    environment.pt_projects_dir.mkdir(parents=True)

    project_path = create_paratext_project_folder_if_not_exists("SMOKE", environment)
    existing_project_path = create_paratext_project_folder_if_not_exists("SMOKE", environment)

    assert existing_project_path == project_path
    assert project_path.is_dir()


def test_process_onboarding_request_stops_when_stats_have_no_main_extract(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    request = OnboardingRequest(
        {"onboarding": {"main_project": "SMOKE", "stats": True}},
        environment,
    )
    request.setup_output()

    request.process_onboarding_request()

    log_path = request.output_folder / "onboarding.log"
    assert "Skipping stats and alignments" in log_path.read_text(encoding="utf-8")
    assert not (request.output_folder / "onboarding_report.csv").exists()


def test_collect_verse_counts_skips_a_missing_input_folder(tmp_path: Path, caplog):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    request = OnboardingRequest({"onboarding": {"main_project": "SMOKE"}}, environment)
    request.setup_output()

    request.collect_verse_counts_wrapper({"input_folder": tmp_path / "missing"})

    assert "does not exist. Skipping verse counts collection." in caplog.text


def test_alignment_skips_when_the_project_has_no_extract(tmp_path: Path, caplog):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    project = OnboardingProject("SMOKE", ProjectType.MAIN, False, environment)
    project.set_output_folder(tmp_path / "output")

    project.align_wrapper(None, [], set())

    assert (tmp_path / "output" / "alignments").is_dir()
    assert "Skipping alignments" in caplog.text


def test_tokenization_stats_skip_when_the_project_has_no_extract(tmp_path: Path, caplog):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    project = OnboardingProject("SMOKE", ProjectType.MAIN, False, environment)
    project.set_output_folder(tmp_path / "output")

    project.calculate_tokenization_stats(None, [], [])

    assert (tmp_path / "output" / "stats").is_dir()
    assert "Skipping tokenization stats calculation" in caplog.text


def test_onboard_project_skips_analysis_when_no_extract_exists(tmp_path: Path, caplog):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    request = OnboardingRequest(
        {"onboarding": {"main_project": "SMOKE", "wildebeest": True}},
        environment,
    )
    request.setup_output()

    request.onboard_project(request.main_project)

    assert "No extracted corpus found for project 'SMOKE'" in caplog.text
    assert not (request.output_folder / "wildebeest_SMOKE.txt").exists()


def test_onboard_project_keeps_an_existing_extract_when_overwrite_is_disabled(tmp_path: Path, caplog):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    extract_path = environment.mt_scripture_dir / "qaa-SMOKE.txt"
    extract_path.parent.mkdir(parents=True)
    extract_path.write_text("existing extract\n", encoding="utf-8")
    request = OnboardingRequest(
        {"onboarding": {"main_project": "SMOKE", "extract_corpora": True}},
        environment,
    )

    request.onboard_project(request.main_project)

    assert extract_path.read_text(encoding="utf-8") == "existing extract\n"
    assert "already exists. Skipping corpus extraction." in caplog.text


def _reference_project_names(tmp_path: Path, ref_projects) -> list:
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    request = OnboardingRequest(
        {"onboarding": {"main_project": "MAIN", "ref_projects": ref_projects}},
        environment,
    )
    return [project.project_name for project in request.reference_projects]


def test_a_single_reference_project_name_is_read_as_one_project(tmp_path: Path):
    assert _reference_project_names(tmp_path, "REF") == ["REF"]


def test_a_null_reference_project_list_is_read_as_no_projects(tmp_path: Path):
    assert _reference_project_names(tmp_path, None) == []


def test_a_reference_project_list_is_read_in_order(tmp_path: Path):
    assert _reference_project_names(tmp_path, ["REF1", "REF2"]) == ["REF1", "REF2"]


def test_a_reference_project_name_read_as_a_boolean_is_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="Not project names: False"):
        _reference_project_names(tmp_path, False)


def test_a_boolean_inside_the_reference_project_list_is_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="Not project names: False"):
        _reference_project_names(tmp_path, ["REF", False])


def test_a_reference_project_name_read_as_a_number_is_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="Not project names: 83"):
        _reference_project_names(tmp_path, [83])


def test_a_blank_entry_in_the_reference_project_list_is_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="Not project names: None"):
        _reference_project_names(tmp_path, ["REF", None])


def test_a_reference_project_mapping_is_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="ref_projects must contain Paratext project names"):
        _reference_project_names(tmp_path, {"REF": None})


def test_an_empty_reference_project_name_is_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="Not project names: ''"):
        _reference_project_names(tmp_path, "")


def test_reference_project_names_written_on_one_line_with_a_comma_are_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="Not project names: 'REF1, REF2'"):
        _reference_project_names(tmp_path, "REF1, REF2")


def test_reference_project_names_written_on_one_line_with_a_space_are_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="Not project names: 'REF1 REF2'"):
        _reference_project_names(tmp_path, "REF1 REF2")
