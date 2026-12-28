import argparse
import csv
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from silnlp.common.environment import SilNlpEnv
from silnlp.common.onboard_project import (
    OnboardingArguments,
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


class UploadSkippingProject(OnboardingProject):
    def upload_project(self, copy_from: Path, no_clean: bool, datestamp: bool) -> None:
        pass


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


def test_prepare_and_upload_projects_normalizes_string_role_configs(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    request = OnboardingRequest(
        {
            "onboarding": {
                "main_project": "MAIN",
                "draft_source": "DRAFT",
                "bt_project": "BT",
                "copy_from": str(tmp_path / "source"),
            }
        },
        environment,
    )
    request.main_project = UploadSkippingProject("MAIN", ProjectType.MAIN, request.overwrite, environment)
    request.reference_projects = [
        UploadSkippingProject(project.project_name, project.report.project_type, project.overwrite, environment)
        for project in request.reference_projects
    ]

    request.prepare_and_upload_projects()

    assert request.config["onboarding"]["draft_source"] == {"project_name": "DRAFT", "overwrite": False}
    assert request.config["onboarding"]["bt_project"] == {"project_name": "BT", "overwrite": False}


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
            corpus_filename=project.extract_file,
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


def _write_report_without_extract_output(tmp_path: Path) -> dict:
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    output_folder = tmp_path / "output"
    output_folder.mkdir()
    main_project = OnboardingProject("MAIN", ProjectType.MAIN, False, environment)
    main_project.set_output_folder(output_folder)
    main_project.extract_file = Path("eng-MAIN.txt")
    main_project.settings = SimpleNamespace(
        full_name="Full MAIN",
        name="MAIN",
        language_code="eng",
        biblical_terms_list_type="Major",
        normalization_form="NFC",
        language="English",
    )
    creator = OnboardingReportCreator(
        tmp_path / "report.csv",
        planned_books=[],
        completed_books=[],
        main_project=main_project,
        reference_projects=[],
    )

    creator.create_report_csv()

    with (tmp_path / "report.csv").open("r", encoding="utf-8", newline="") as report_file:
        return {row["Project Type"]: row for row in csv.DictReader(report_file)}


def test_report_leaves_versification_blank_when_extraction_did_not_run(tmp_path: Path):
    rows = _write_report_without_extract_output(tmp_path)

    assert rows["Versification"]["Main"] == ""
    assert rows["Versification Error Count"]["Main"] == ""


def test_report_leaves_extract_counts_blank_when_extraction_did_not_run(tmp_path: Path):
    rows = _write_report_without_extract_output(tmp_path)

    assert rows["Key Terms Count"]["Main"] == ""
    assert rows["Range Line Count"]["Main"] == ""


def test_report_warns_when_extraction_did_not_run(tmp_path: Path, caplog):
    _write_report_without_extract_output(tmp_path)

    assert "No corpus extraction result for project 'MAIN'" in caplog.text


def _versification_flag_messages(tmp_path: Path, main_versification: list, reference_versifications: list) -> list:
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    main_project = OnboardingProject("MAIN", ProjectType.MAIN, False, environment)
    main_project.report.versification = main_versification
    reference_projects = []
    for index, versification in enumerate(reference_versifications):
        reference_project = OnboardingProject(f"REF{index}", ProjectType.REFERENCE, False, environment)
        reference_project.report.versification = versification
        reference_projects.append(reference_project)
    creator = OnboardingReportCreator(
        tmp_path / "report.csv",
        planned_books=[],
        completed_books=[],
        main_project=main_project,
        reference_projects=reference_projects,
    )

    creator.add_flags()

    return [flag.message for flag in creator.flags if flag.column_name == "Versification"]


def test_versification_is_flagged_as_unknown_when_a_reference_project_was_not_extracted(tmp_path: Path):
    messages = _versification_flag_messages(tmp_path, main_versification=[1], reference_versifications=[[]])

    assert messages == ["Versification not known for REF0"]


def test_versification_is_flagged_as_unknown_when_the_main_project_was_not_extracted(tmp_path: Path):
    messages = _versification_flag_messages(tmp_path, main_versification=[], reference_versifications=[[1]])

    assert messages == ["Versification not known for MAIN"]


def test_versification_mismatch_is_still_flagged_when_another_reference_was_not_extracted(tmp_path: Path):
    messages = _versification_flag_messages(tmp_path, main_versification=[1], reference_versifications=[[2], []])

    assert messages == ["Source Versification does not match Main Project; Versification not known for REF1"]


def test_report_keeps_counts_as_integers_when_another_project_was_not_extracted(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    output_folder = tmp_path / "output"
    output_folder.mkdir()
    main_project = OnboardingProject("MAIN", ProjectType.MAIN, False, environment)
    reference_project = OnboardingProject("REF", ProjectType.REFERENCE, False, environment)
    for project in (main_project, reference_project):
        project.set_output_folder(output_folder)
        project.extract_file = Path(f"eng-{project.project_name}.txt")
        project.settings = SimpleNamespace(
            full_name=f"Full {project.project_name}",
            name=project.project_name,
            language_code="eng",
            biblical_terms_list_type="Major",
            normalization_form="NFC",
            language="English",
        )
    reference_project.extract_output = SimpleNamespace(
        check_versification_output=SimpleNamespace(
            detected_versification=[SimpleNamespace(value=1)],
            versification_error_count=0,
        ),
        corpus_filename=reference_project.extract_file,
        terms_count=5000,
        range_line_count=3,
    )
    creator = OnboardingReportCreator(
        tmp_path / "report.csv",
        planned_books=[],
        completed_books=[],
        main_project=main_project,
        reference_projects=[reference_project],
    )

    creator.create_report_csv()

    with (tmp_path / "report.csv").open("r", encoding="utf-8", newline="") as report_file:
        rows = {row["Project Type"]: row for row in csv.DictReader(report_file)}
    assert rows["Key Terms Count"]["Reference"] == "5000"
    assert rows["Range Line Count"]["Reference"] == "3"


def test_report_dictionary_writes_zero_versification_errors_as_zero(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    report = OnboardingProject("MAIN", ProjectType.MAIN, False, environment).report
    report.versification_error_count = 0

    assert report.generate_dict()["Versification Error Count"] == 0


def _write_report_with_earlier_run_files(tmp_path: Path, extract_name: str | None) -> dict:
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    if extract_name is not None:
        environment.mt_scripture_dir.mkdir(parents=True)
        (environment.mt_scripture_dir / extract_name).write_text("", encoding="utf-8")
    output_folder = tmp_path / "output"
    output_folder.mkdir()
    (output_folder / "verse_counts.csv").write_text("file,Total\neng-OTHER,100\n", encoding="utf-8")
    (output_folder / "verse_percentages.csv").write_text("file,GEN,Total\neng-OTHER,100,100\n", encoding="utf-8")
    (output_folder / "corpus-stats.csv").write_text(
        "src_project,trg_project,align_score,src_script,trg_script\neng-OTHER,eng-OTHER,0.75,Latn,Latn\n",
        encoding="utf-8",
    )
    main_project = OnboardingProject("MAIN", ProjectType.MAIN, False, environment)
    main_project.set_output_folder(output_folder)
    main_project.settings = SimpleNamespace(
        full_name="Full MAIN",
        name="MAIN",
        language_code="eng",
        biblical_terms_list_type="Major",
        normalization_form="NFC",
        language="English",
    )
    creator = OnboardingReportCreator(
        tmp_path / "report.csv",
        planned_books=[],
        completed_books=[],
        main_project=main_project,
        reference_projects=[],
    )

    creator.create_report_csv()

    with (tmp_path / "report.csv").open("r", encoding="utf-8", newline="") as report_file:
        return {row["Project Type"]: row for row in csv.DictReader(report_file)}


def test_report_is_written_when_a_project_has_no_extract_file(tmp_path: Path):
    rows = _write_report_with_earlier_run_files(tmp_path, extract_name=None)

    assert rows["Verse Count"]["Main"] == ""
    assert rows["Alignment with Main"]["Main"] == ""


def test_report_is_written_when_earlier_run_files_do_not_include_the_project(tmp_path: Path):
    rows = _write_report_with_earlier_run_files(tmp_path, extract_name="eng-MAIN.txt")

    assert rows["Verse Count"]["Main"] == ""
    assert rows["Completed Books"]["Main"] == ""


def test_report_warns_when_a_project_has_no_extract_file(tmp_path: Path, caplog):
    _write_report_with_earlier_run_files(tmp_path, extract_name=None)

    assert "No extract file for project 'MAIN'" in caplog.text


def test_report_warns_when_earlier_run_files_do_not_include_the_project(tmp_path: Path, caplog):
    _write_report_with_earlier_run_files(tmp_path, extract_name="eng-MAIN.txt")

    assert "has no row for 'eng-MAIN'" in caplog.text


def _book_flags(tmp_path: Path, main_books, reference_books) -> dict:
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    main_project = OnboardingProject("MAIN", ProjectType.MAIN, False, environment)
    reference_project = OnboardingProject("REF", ProjectType.REFERENCE, False, environment)
    main_project.report.completed_books = main_books
    reference_project.report.completed_books = reference_books
    creator = OnboardingReportCreator(
        tmp_path / "report.csv",
        planned_books=["LEV"],
        completed_books=["GEN"],
        main_project=main_project,
        reference_projects=[reference_project],
    )

    creator.add_flags()

    return {flag.column_name: flag.message for flag in creator.flags}


def test_unknown_reference_books_are_flagged_as_not_known(tmp_path: Path):
    flags = _book_flags(tmp_path, main_books=["GEN"], reference_books=None)

    assert flags["Completed Books"] == "Completed books not known for REF"


def test_unknown_reference_books_do_not_raise_missing_book_flags(tmp_path: Path):
    flags = _book_flags(tmp_path, main_books=["GEN"], reference_books=None)

    assert "Books for Training" not in flags
    assert "Books to Translate" not in flags


def test_unknown_main_books_do_not_raise_the_training_books_flag(tmp_path: Path):
    flags = _book_flags(tmp_path, main_books=None, reference_books=["EXO"])

    assert "Books for Training" not in flags
    assert flags["Books to Translate"] == "No Reference project has all books needed for translation."


def test_book_columns_are_blank_for_a_reference_project_without_book_data(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    output_folder = tmp_path / "output"
    output_folder.mkdir()
    main_project = OnboardingProject("MAIN", ProjectType.MAIN, False, environment)
    reference_project = OnboardingProject("REF", ProjectType.REFERENCE, False, environment)
    for project in (main_project, reference_project):
        project.set_output_folder(output_folder)
        project.settings = SimpleNamespace(
            full_name=f"Full {project.project_name}",
            name=project.project_name,
            language_code="eng",
            biblical_terms_list_type="Major",
            normalization_form="NFC",
            language="English",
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
    assert rows["Books Missing/Incomplete"]["Reference"] == ""
    assert rows["Books for Training"]["Reference"] == ""
    assert rows["Books Missing/Incomplete"]["Main"] == ""


def test_an_older_extract_is_ignored_when_this_run_extracted_nothing(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    environment.mt_scripture_dir.mkdir(parents=True)
    (environment.mt_scripture_dir / "eng-MAIN.txt").write_text("", encoding="utf-8")
    project = OnboardingProject("MAIN", ProjectType.MAIN, False, environment)
    project.extract_output = SimpleNamespace(corpus_filename=None)

    assert project.get_extract_path() is None


def test_an_existing_extract_is_found_when_extraction_did_not_run(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    environment.mt_scripture_dir.mkdir(parents=True)
    extract_path = environment.mt_scripture_dir / "eng-MAIN.txt"
    extract_path.write_text("", encoding="utf-8")
    project = OnboardingProject("MAIN", ProjectType.MAIN, False, environment)

    assert project.get_extract_path() == extract_path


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


def test_reference_project_names_written_on_one_line_with_a_comma(tmp_path: Path):
    assert _reference_project_names(tmp_path, "REF1, REF2") == ["REF1", "REF2"]


def test_reference_project_names_written_on_one_line_with_a_space(tmp_path: Path):
    assert _reference_project_names(tmp_path, "REF1 REF2") == ["REF1", "REF2"]


def test_reference_project_names_written_on_one_line_with_a_semicolon(tmp_path: Path):
    assert _reference_project_names(tmp_path, "REF1; REF2") == ["REF1", "REF2"]


def _onboarding_arguments(**overrides) -> OnboardingArguments:
    parsed_args = {
        "draft_source": None,
        "bt_project": None,
        "ref_projects": None,
        "copy_from": None,
        "datestamp": False,
        "overwrite": False,
        "extract_corpora": False,
        "collect_verse_counts": False,
        "wildebeest": False,
        "stats": False,
        "align": False,
        "align_isos": None,
        "completed_books": None,
        "planned_books": None,
    }
    return OnboardingArguments(argparse.Namespace(**{**parsed_args, **overrides}))


def test_command_line_overwrite_applies_to_every_project_in_the_request(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    arguments = _onboarding_arguments(draft_source="DRAFT", bt_project="BT", ref_projects=["REF"], overwrite=True)

    request = OnboardingRequest({"onboarding": arguments.create_onboarding_config("MAIN")}, environment)

    assert request.main_project.overwrite
    assert [(project.project_name, project.overwrite) for project in request.reference_projects] == [
        ("DRAFT", True),
        ("BT", True),
        ("REF", True),
    ]


def test_a_command_line_request_without_reference_projects_has_no_reference_projects(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")

    request = OnboardingRequest({"onboarding": _onboarding_arguments().create_onboarding_config("MAIN")}, environment)

    assert request.reference_projects == []


def test_command_line_alignment_isos_turn_on_alignment():
    assert _onboarding_arguments(align_isos=["eng"]).create_onboarding_config("MAIN")["align"]


def _reference_project_overwrite(tmp_path: Path, onboarding_config: dict) -> bool:
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")
    request = OnboardingRequest({"onboarding": {"main_project": "MAIN", **onboarding_config}}, environment)
    return request.reference_projects[0].overwrite


def test_a_draft_source_entry_without_overwrite_is_not_overwritten(tmp_path: Path):
    assert not _reference_project_overwrite(tmp_path, {"draft_source": {"project_name": "DRAFT"}})


def test_a_back_translation_entry_without_overwrite_is_not_overwritten(tmp_path: Path):
    assert not _reference_project_overwrite(tmp_path, {"bt_project": {"project_name": "BT"}})


def test_a_reference_project_entry_without_overwrite_is_not_overwritten(tmp_path: Path):
    assert not _reference_project_overwrite(tmp_path, {"ref_projects": [{"project_name": "REF"}]})
