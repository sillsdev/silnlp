import argparse
import getpass
import hashlib
import logging
import os
import re
import shutil
import sys
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Iterator, List

import pandas as pd
import wildebeest.wb_analysis as wb_ana
import yaml
from machine.corpora import FileParatextProjectSettingsParser, ParatextProjectSettings
from machine.scripture.canon import book_id_to_number, book_number_to_id

from silnlp.common.analyze import analyze
from silnlp.common.clean_projects import process_single_project_for_cleaning
from silnlp.nmt.clearml_connection import TAGS_LIST, SILClearML
from silnlp.nmt.config import SUPPORTED_GLOSS_ISOS, Config

from ..nmt.config_utils import create_config
from .auto_onboarding_experiments import process_onboarding_experiments
from .collect_verse_counts import collect_verse_counts
from .environment import SilNlpEnv
from .extract_corpora import ExtractOutput, extract_corpora
from .iso_info import ALT_ISO, NLLB_ISO_SET, NLLB_SCRIPT_SET, NLLB_TAG_FROM_ISO

LOGGER = logging.getLogger(__package__ + ".onboard_project")


class ProjectType(Enum):
    MAIN = "Main"
    BT = "Back Translation"
    DRAFT_SOURCE = "Draft Source"
    REFERENCE = "Reference"


class OnboardingProject:
    def __init__(self, project_name: str, project_type: ProjectType, overwrite: bool, environment: SilNlpEnv) -> None:
        self.project_name: str = project_name
        self.local_project_path: Path | None = None
        self.output_folder: Path | None = None
        self.extract_file: Path | None = None
        self.extract_output: ExtractOutput | None = None
        self.settings: ParatextProjectSettings | None = None
        self.iso_code: str = ""
        self.resource: bool | None = None
        self.overwrite: bool = overwrite
        self.environment: SilNlpEnv = environment
        self.report: OnboardingReport = OnboardingReport(project=self, project_type=project_type)

    def get_extract_path(self) -> Path | None:
        if self.extract_file is not None:
            return self.extract_file
        # An extraction this run that wrote no file means any older extract in the folder is out of date.
        if self.extract_output is not None and self.extract_output.corpus_filename is None:
            return None
        extract_paths = list(self.environment.mt_scripture_dir.glob(f"*-{self.project_name}.txt"))
        if not extract_paths:
            return None
        self.extract_file = extract_paths[0]
        return self.extract_file

    def get_project_settings(self, project_path: Path = None) -> ParatextProjectSettings:
        if self.settings is not None:
            return self.settings
        if project_path is None:
            project_path = self.environment.pt_projects_dir / self.project_name
        settings_file = project_path / "Settings.xml"
        if settings_file.exists():
            settings = FileParatextProjectSettingsParser(project_path).parse()
            self.settings = settings
            return self.settings
        else:
            raise FileNotFoundError(
                f"The Settings.xml file was not found in the project folder '{project_path}'. Please ensure this is a valid Paratext project folder."
            )

    def extract_corpora_wrapper(self, extract_config: dict) -> None:
        extract_path = self.get_extract_path()
        if extract_path is not None and not self.overwrite:
            LOGGER.info(f"Extracted corpus '{extract_path}' already exists. Skipping corpus extraction.")
            return
        LOGGER.info(f"Extracting corpora for project '{self.project_name}'")

        versification_error_output_path = Path(self.output_folder / f"versification_errors_{self.project_name}.txt")
        extract_output: ExtractOutput = extract_corpora(
            projects={self.project_name},
            include_markers=extract_config.get("markers", False),
            extract_lemmas=extract_config.get("lemmas", False),
            extract_project_vrefs=extract_config.get("project-vrefs", False),
            extract_surface_forms=extract_config.get("surface-forms", False),
            parent_project=extract_config.get("parent_project", None),
            versification_error_output_path=versification_error_output_path,
            environment=self.environment,
        )
        self.extract_file = extract_output.corpus_filename
        self.extract_output = extract_output

    def wildebeest_analysis_wrapper(self, wildebeest_config: dict) -> None:
        extract_path = self.get_extract_path()
        wildebeest_path = self.environment.mt_experiments_dir / "wildebeest"
        wildebeest_path = wildebeest_path / f"{self.project_name}.txt"
        if wildebeest_path.exists() and not self.overwrite:
            LOGGER.info(f"Wildebeest analysis output '{wildebeest_path}' already exists. Reusing it.")
            shutil.copy(wildebeest_path, self.output_folder / f"wildebeest_{self.project_name}.txt")
            return

        if extract_path is None:
            LOGGER.error(f"No extracted corpus found for project '{self.project_name}'. Skipping Wildebeest analysis.")
            return
        LOGGER.info(f"Running Wildebeest analysis on {extract_path}.")
        old_argv = sys.argv
        try:
            sys.argv = [
                "wb_ana",
                "-i",
                str(extract_path),
                "-o",
                f"{self.output_folder}/wildebeest_{self.project_name}.txt",
                "-x",
                str(wildebeest_config.get("max_examples", 500)),
                "-n",
                str(wildebeest_config.get("max_cases", 500)),
                "-r",
                str(wildebeest_config.get("ref_id_file", "silnlp/assets/vref.txt")),
            ]
            wb_ana.main()
            wildebeest_path.mkdir(parents=True, exist_ok=True)
            shutil.copy(
                f"{self.output_folder}/wildebeest_{self.project_name}.txt", wildebeest_path / f"{self.project_name}.txt"
            )
        finally:
            sys.argv = old_argv

    def get_extract_iso_code(self) -> str:
        if self.iso_code:
            return self.iso_code
        extract_path = self.get_extract_path()
        if extract_path is None:
            LOGGER.error(f"No extracted corpus found for project '{self.project_name}'. Cannot determine ISO code.")
            return ""

        extract_file = extract_path.stem
        iso_code = extract_file.split("-")[0]
        if len(iso_code) == 2:
            iso_code = ALT_ISO.get_alternative(iso_code, iso_code)
        self.iso_code = iso_code
        return iso_code

    def calculate_tokenization_stats(
        self, stats_config: dict, ref_project_extract_file_names: List[str], ref_isos: List[str]
    ) -> None:
        stats_dir = Path(self.output_folder / "stats")

        if stats_dir.exists() and not self.overwrite:
            LOGGER.info(f"Stats directory '{str(stats_dir)}' already exists. Skipping stats calculation.")
            return
        if not stats_dir.exists():
            stats_dir.mkdir(parents=True, exist_ok=True)

        extract_path = self.get_extract_path()
        if extract_path is None:
            LOGGER.error(
                f"No extracted corpus found for project '{self.project_name}'. Skipping tokenization stats calculation."
            )
            return
        extract_file = extract_path.stem

        iso_codes = [self.get_extract_iso_code()] + ref_isos

        lang_codes = {}

        for iso in iso_codes:
            nllb_tag = NLLB_TAG_FROM_ISO.get(iso, None)
            if nllb_tag:
                lang_codes[iso] = nllb_tag

        if stats_config is None:
            stats_config = {
                "data": {
                    "corpus_pairs": [
                        {
                            "mapping": "many_to_many",
                            "src": ref_project_extract_file_names if ref_project_extract_file_names else [extract_file],
                            "trg": extract_file,
                            "type": "train",
                            "lang_codes": lang_codes,
                        }
                    ],
                },
            }

        LOGGER.info(f"Calculating tokenization stats for project '{self.project_name}'")
        with open(stats_dir / "config.yml", "w", encoding="utf-8") as f:
            yaml.dump(stats_config, f, allow_unicode=True)
        config = create_config(exp_dir=stats_dir, config=stats_config, environment=self.environment)

        config.set_seed()
        try:
            config.preprocess(stats=True, force_align=True)

            tokenization_stats_csv = stats_dir / "tokenization_stats.csv"
            tokenization_stats_xlsx = stats_dir / "tokenization_stats.xlsx"
            token_occurrence_log = stats_dir / "token_occurrence.log"
            if tokenization_stats_csv.exists():
                shutil.move(str(tokenization_stats_csv), str(self.output_folder / "tokenization_stats.csv"))
            if tokenization_stats_xlsx.exists():
                shutil.move(
                    str(tokenization_stats_xlsx),
                    str(self.output_folder / "tokenization_stats.xlsx"),
                )
            if token_occurrence_log.exists():
                shutil.move(
                    str(token_occurrence_log),
                    str(self.output_folder / "token_occurrence.log"),
                )
        except Exception as e:
            LOGGER.error(f"Error occurred while calculating tokenization stats for project '{self.project_name}': {e}")

    def align_wrapper(
        self,
        align_config: dict,
        ref_project_extract_file_names: List[str],
        iso_codes: set,
        include_standard_align: bool = False,
    ) -> None:
        align_output_dir = Path(self.output_folder / "alignments")
        if align_output_dir.exists() and not self.overwrite:
            LOGGER.info(f"Alignments output directory '{str(align_output_dir)}' already exists. Skipping alignments.")
            return
        if not align_output_dir.exists():
            align_output_dir.mkdir(parents=True, exist_ok=True)

        extract_path = self.get_extract_path()
        if extract_path is None:
            LOGGER.error(f"No extracted corpus found for project '{self.project_name}'. Skipping alignments.")
            return

        extract_file = extract_path.stem
        alignments = set()
        alignments.update(ref_project_extract_file_names)
        if include_standard_align:
            with open("silnlp/assets/standard_alignments.yml", "r", encoding="utf-8") as f:
                standard_alignments = yaml.safe_load(f)
                iso_codes.add("default")
                for iso_code in iso_codes:
                    iso_standard_alignments = standard_alignments.get(iso_code, None)
                    if iso_standard_alignments is not None:
                        iso_standard_alignments = [alignment.strip() for alignment in iso_standard_alignments]
                        alignments.update(iso_standard_alignments)
        LOGGER.info(f"Running alignments on {extract_path}.")

        if align_config is None:
            if alignments is None or len(alignments) == 0:
                LOGGER.error(f"No projects found to align with '{self.project_name}'. Skipping alignments.")
                return
            align_config = {
                "data": {
                    "aligner": "eflomal",
                    "corpus_pairs": [
                        {
                            "mapping": "many_to_many",
                            "src": list(alignments),
                            "trg": extract_file,
                            "type": "train",
                        }
                    ],
                    "tokenize": False,
                }
            }
        else:
            alignment_projects = set(align_config.get("data", {}).get("corpus_pairs", [])[0].get("src", []))
            alignment_projects.update(ref_project_extract_file_names)
            if include_standard_align and iso_standard_alignments:
                for standard_alignment in iso_standard_alignments:
                    if standard_alignment not in alignment_projects:
                        alignment_projects.add(standard_alignment)
            align_config["data"]["corpus_pairs"][0]["src"] = alignment_projects

        with open(align_output_dir / "config.yml", "w", encoding="utf-8") as f:
            yaml.dump(align_config, f, allow_unicode=True)
        align_config: Config = create_config(
            exp_dir=align_output_dir, config=align_config, environment=self.environment
        )
        exp_name = f"{self.output_folder.stem}/{self.project_name}/alignments"
        try:
            analyze(
                config=align_config,
                exp_name=exp_name,
                recalculate=self.overwrite,
                create_summaries=True,
                environment=self.environment,
            )
            corpus_stats_csv = align_output_dir / "corpus-stats.csv"
            if corpus_stats_csv.exists():
                shutil.move(
                    str(corpus_stats_csv),
                    str(self.output_folder / "corpus-stats.csv"),
                )
        except Exception as e:
            LOGGER.error(f"Error occurred while running alignments for project '{self.project_name}': {e}")

    def check_for_project_errors(self) -> None:
        if not self.local_project_path:
            raise ValueError("Local project path is not set. Cannot check for project errors.")
        if not self.local_project_path.exists():
            raise FileNotFoundError(f"The project folder '{self.local_project_path}' does not exist.")
        settings_file = self.local_project_path / "Settings.xml"
        if not settings_file.exists():
            raise FileNotFoundError(
                f"The Settings.xml file was not found in the project folder '{self.local_project_path}'. Please ensure this is a valid Paratext project folder."
            )

        settings = self.get_project_settings(self.local_project_path)

        if settings.translation_type != "Standard":
            LOGGER.warning(f"{self.project_name} is a non-Standard project. Type is '{settings.translation_type}'.")

        book_part = re.sub(r"\d", "[0-9]", settings.file_name_form)
        book_part = re.sub(r"([A-Z])", r"[A-Z]", book_part)
        pattern = f"{settings.file_name_prefix}.*{book_part}.*{settings.file_name_suffix}"
        if not any([re.match(pattern, file.name) for file in self.local_project_path.iterdir()]):
            raise ValueError(
                f"{self.local_project_path} does not contain any files using the naming convention, '{pattern}', found in the Settings.xml file."
            )

    def setup_local_project(self, project: str, copy_from: Path, datestamp: bool) -> None:
        if project.endswith(".zip") or project.endswith(".p8z"):
            with zipfile.ZipFile(copy_from / Path(project), "r") as zip_ref:
                self.project_name = Path(project).stem
                needs_password = any(zinfo.flag_bits & 0x1 for zinfo in zip_ref.infolist())
                if needs_password:
                    zip_password = os.getenv("PT_ZIP_PASSWORD", None)
                    if zip_password:
                        pwd = zip_password
                    if not pwd:
                        pwd = getpass.getpass(prompt=f"Enter password for {self.project_name}: ")
                    zip_ref.extractall(copy_from / Path(self.project_name), pwd=pwd.encode())
                else:
                    zip_ref.extractall(copy_from / Path(self.project_name))

        self.local_project_path = Path(copy_from) / Path(self.project_name) if copy_from else None

        self.check_for_project_errors()

        self.project_name = self.rename_project(project_name=self.project_name, datestamp=datestamp)

        self.local_project_path = copy_project(
            project_name=self.project_name, local_project_path=self.local_project_path
        )

    def is_resource(self) -> bool:
        if self.resource is not None:
            return self.resource
        resource_hash_path = Path(self.local_project_path / ".resource_hash")
        self.resource = resource_hash_path.exists()
        return self.resource

    def generate_resource_hash(self, resource_path: Path) -> str:
        resource_hash_path = resource_path / ".resource_hash"
        cache_prefix = "relative-v1:"
        if resource_hash_path.exists():
            with open(resource_hash_path, "r") as f:
                cached_hash = f.read().strip()
                if cached_hash.startswith(cache_prefix):
                    return cached_hash[len(cache_prefix) :]
        resource_hash = hashlib.sha256()
        for root, dirs, files in os.walk(resource_path):
            dirs.sort()
            files.sort()
            for file in files:
                if file == ".resource_hash":
                    continue
                file_path = os.path.join(root, file)
                relative_path = os.path.relpath(file_path, resource_path).replace(os.sep, "/")
                resource_hash.update(relative_path.encode("utf-8"))
                with open(file_path, "rb") as f:
                    for chunk in iter(lambda: f.read(8192), b""):
                        resource_hash.update(chunk)

        resource_hash = resource_hash.hexdigest()
        resource_hash_path.parent.mkdir(parents=True, exist_ok=True)
        with open(resource_hash_path, "w") as f:
            f.write(f"{cache_prefix}{resource_hash}")
        return resource_hash

    def check_resource_hash(self) -> bool:
        if self.local_project_path is None:
            return False
        new_resource_hash = self.generate_resource_hash(self.local_project_path)
        old_resource_path = self.environment.pt_projects_dir / self.project_name
        if not old_resource_path.exists():
            return False
        old_resource_hash = self.generate_resource_hash(old_resource_path)
        return new_resource_hash == old_resource_hash

    def update_resource(self) -> None:
        old_resource_path = self.environment.pt_projects_dir / self.project_name
        if not old_resource_path.exists():
            LOGGER.info(
                f"Resource '{self.project_name}' does not exist in the Paratext projects directory. Uploading new resource."
            )
            return
        datestamped_resource_name = append_datestamp(old_resource_path.name)
        new_resource_path = old_resource_path.parent / datestamped_resource_name
        LOGGER.info(
            f"Resource '{self.project_name}' is outdated, updating resource in the Paratext projects directory. The old version will be renamed to {datestamped_resource_name}."
        )
        old_resource_path.rename(new_resource_path)

    def set_output_folder(self, output_folder: Path) -> None:
        self.output_folder = output_folder

    def rename_project(self, project_name: str, datestamp: bool) -> str:
        self.resource = False
        if project_name.endswith("_Resource"):
            self.resource = True
            project_name = project_name.replace("_Resource", "")
        if "-" in project_name:
            project_name = project_name.replace("-", "_")
        if datestamp and not self.resource:
            project_name = append_datestamp(project_name)
        return project_name

    def upload_project(self, copy_from: Path, no_clean: bool, datestamp: bool) -> None:
        original_project_name = self.project_name
        if copy_from:
            self.setup_local_project(original_project_name, copy_from, datestamp)

        if not no_clean:
            LOGGER.info(f"Cleaning Paratext project: {self.project_name}.")
            process_single_project_for_cleaning(
                self.local_project_path,
            )

        if self.is_resource() and self.check_resource_hash():
            LOGGER.info(f"Resource '{self.project_name}' is up to date. Skipping uploading.")
            self.overwrite = False
            return
        elif self.is_resource():
            self.update_resource()
            self.overwrite = True

        if copy_from:
            LOGGER.info(
                f"Copying project: {self.project_name} from {copy_from} to {self.environment.pt_projects_dir}/{self.project_name}"
            )
            source_path = Path(copy_from)
            if source_path.name != self.project_name:
                source_path = Path(source_path / self.project_name)
            paratext_project_dir: Path = create_paratext_project_folder_if_not_exists(
                self.project_name, self.environment
            )
            copy_paratext_project_folder(
                source_path, paratext_project_dir, overwrite=self.overwrite, environment=self.environment
            )
            if self.project_name != original_project_name:
                shutil.rmtree(source_path)


class OnboardingReport:
    def __init__(self, project: OnboardingProject, project_type: ProjectType) -> None:
        self.project = project
        self.project_type: ProjectType = project_type
        self.name_on_bucket: str = ""
        self.short_name: str = ""
        self.name: str = ""
        self.iso_code: str = ""
        self.language: str = ""
        self.lang_in_nllb: bool = False
        self.script: str = ""
        self.script_in_nllb: bool = False
        self.normalization: str = ""
        self.versification: List[int] = []
        self.versification_error_count: int | None = None
        self.verse_count: int | None = None
        self.range_line_count: int | None = None
        self.alignment: str = ""
        self.key_terms_type: str = ""
        self.key_terms_count: int | None = None
        self.key_terms_glosses_exist: bool = False
        self.mean_tokens_per_verse: float = 0.0
        self.mean_char_per_token: float = 0.0
        self.num_added_tokens: int = None
        self.num_verses_truncated: int = None
        self.completed_books: List[str] | None = None

    def generate_dict(self) -> dict:
        return {
            "Project Type": self.project_type.value,
            "Name on Bucket": self.name_on_bucket,
            "Short Name": self.short_name,
            "Name": self.name,
            "ISO Code": self.iso_code,
            "Language": self.language,
            "Language in NLLB": "yes" if self.lang_in_nllb else "no",
            "Script": self.script,
            "Script in NLLB": "yes" if self.script_in_nllb else "no",
            "Normalization": self.normalization,
            "Versification": ";".join(str(v) for v in self.versification),
            "Versification Error Count": self.versification_error_count,
            "Verse Count": self.verse_count,
            "Range Line Count": self.range_line_count,
            "Alignment with Main": self.alignment,
            "Key Terms Type": self.key_terms_type,
            "Key Terms Count": self.key_terms_count,
            "Key Terms Glosses Exist": "yes" if self.key_terms_glosses_exist else "no",
            "Mean Tokens Per Verse": f"{self.mean_tokens_per_verse:.2f}" if self.mean_tokens_per_verse else None,
            "Mean Char Per Token": f"{self.mean_char_per_token:.3f}" if self.mean_char_per_token else None,
            "Number of Added Tokens": self.num_added_tokens if self.num_added_tokens is not None else None,
            "Number of Verses Truncated": self.num_verses_truncated if self.num_verses_truncated is not None else None,
            "Completed Books": ";".join(self.completed_books) if self.completed_books else None,
        }

    def has_book_data(self) -> bool:
        return self.completed_books is not None

    def generate_report(self) -> None:
        self.name_on_bucket = self.project.project_name

        stats_file = self.project.output_folder / "tokenization_stats.csv"
        if stats_file.exists():
            stats_df = pd.read_csv(stats_file, header=[0, 1])
            if self.project_type == ProjectType.MAIN:
                target_stats = stats_df[stats_df[(" ", "Translation Side")] == "Target"]

                self.mean_tokens_per_verse = target_stats[("Tokens/Verse", "Mean")].values[0]
                self.mean_char_per_token = target_stats[("Characters/Token", "Mean")].values[0]
                self.num_added_tokens = target_stats[(" ", "Num Tokens Added to Vocab")].values[0]
                self.num_verses_truncated = target_stats[("Tokens/Verse", "Num Verses >= 200 Tokens")].values[0]

        extract_output = self.project.extract_output
        if extract_output is None or extract_output.check_versification_output is None:
            LOGGER.warning(
                f"No corpus extraction result for project '{self.project.project_name}' in this run. "
                "The report will not include its versification, versification error count, key terms count "
                "or range line count."
            )
        else:
            versification = extract_output.check_versification_output.detected_versification
            self.versification = [v.value for v in versification]
            self.versification_error_count = extract_output.check_versification_output.versification_error_count
            self.key_terms_count = extract_output.terms_count
            self.range_line_count = extract_output.range_line_count

        extract_path = self.project.get_extract_path()
        extract_stem = extract_path.stem if extract_path is not None else None
        if extract_stem is None:
            LOGGER.warning(
                f"No extract file for project '{self.project.project_name}'. "
                "The report will not include its verse count, completed books or alignment."
            )

        verse_counts_file = self.project.output_folder / "verse_counts.csv"
        if extract_stem is not None and Path(verse_counts_file).exists():
            verse_counts_df = pd.read_csv(verse_counts_file)

            extract_verse_counts = verse_counts_df[verse_counts_df["file"] == extract_stem]

            # A verse counts file from an earlier run may not include this project.
            if extract_verse_counts.empty:
                LOGGER.warning(
                    f"{verse_counts_file} has no row for '{extract_stem}'. "
                    "The report will not include its verse count."
                )
            else:
                self.verse_count = extract_verse_counts["Total"].values[0]

        verse_percentages_file = self.project.output_folder / "verse_percentages.csv"
        if extract_stem is not None and Path(verse_percentages_file).exists():
            verse_percentages_df = pd.read_csv(verse_percentages_file)

            extract_verse_percentages = verse_percentages_df[verse_percentages_df["file"] == extract_stem]

            if extract_verse_percentages.empty:
                LOGGER.warning(
                    f"{verse_percentages_file} has no row for '{extract_stem}'. "
                    "The report will not include its completed books."
                )
            else:
                self.completed_books = sorted(
                    [
                        book
                        for book in extract_verse_percentages.columns
                        if extract_verse_percentages[book].iloc[0] == 100 and book not in ["NT", "OT", "Total"]
                    ],
                    key=book_id_to_number,
                )

        settings = self.project.get_project_settings()

        self.name = settings.full_name
        self.short_name = settings.name
        self.iso_code = settings.language_code
        self.key_terms_glosses_exist = (
            self.iso_code in SUPPORTED_GLOSS_ISOS or ALT_ISO.get_alternative(self.iso_code) in SUPPORTED_GLOSS_ISOS
        )
        self.key_terms_type = settings.biblical_terms_list_type

        self.normalization = settings.normalization_form
        self.language = settings.language

        corpus_stats_file = self.project.output_folder / "corpus-stats.csv"
        if extract_stem is not None and Path(corpus_stats_file).exists():
            corpus_stats_df = pd.read_csv(corpus_stats_file)
            alignment_row = corpus_stats_df[corpus_stats_df["src_project"] == extract_stem]
            if not alignment_row.empty:
                self.alignment = alignment_row["align_score"].values[0]
                self.script = alignment_row["src_script"].values[0]
            else:
                alignment_row = corpus_stats_df[corpus_stats_df["trg_project"] == extract_stem].head(1)
                if not alignment_row.empty:
                    self.script = alignment_row["trg_script"].values[0]

        self.lang_in_nllb = self.iso_code in NLLB_ISO_SET or ALT_ISO.get_alternative(self.iso_code) in NLLB_ISO_SET
        if self.lang_in_nllb and not hasattr(self, "script"):
            nllb_tag = NLLB_TAG_FROM_ISO.get(self.iso_code, None)
            if nllb_tag is None:
                nllb_tag = NLLB_TAG_FROM_ISO.get(ALT_ISO.get_alternative(self.iso_code), None)
            if nllb_tag is not None:
                self.script = nllb_tag.split("_")[1]
        self.script_in_nllb = self.script in NLLB_SCRIPT_SET


@dataclass
class OnboardingReportFlag:
    column_name: str
    message: str


class OnboardingReportCreator:
    def __init__(
        self,
        report_path: Path,
        planned_books: List[str],
        completed_books: List[str],
        main_project: OnboardingProject,
        reference_projects: List[OnboardingProject],
    ) -> None:
        self.report_path = report_path
        self.planned_books = planned_books
        self.completed_books = completed_books
        self.main_project = main_project
        self.reference_projects = reference_projects
        self.flags: List[OnboardingReportFlag] = []
        self.report_df: pd.DataFrame = pd.DataFrame()

    def _ref_projects_with_book_data(self) -> List[OnboardingProject]:
        return [p for p in self.reference_projects if p.report.has_book_data()]

    def _ref_project_has_all_completed_books(self) -> bool:
        return any(
            set(self.main_project.report.completed_books).issubset(set(p.report.completed_books))
            for p in self._ref_projects_with_book_data()
        )

    def _ref_project_has_all_planned_books(self) -> bool:
        return any(
            set(self.planned_books).issubset(set(p.report.completed_books)) for p in self._ref_projects_with_book_data()
        )

    def add_flags(self) -> None:
        projects = [self.main_project] + self.reference_projects
        if any(p.report.normalization != "NFC" for p in projects):
            self.flags.append(OnboardingReportFlag("Normalization", "Normalization is not NFC"))

        main_versification = self.main_project.report.versification
        versification_messages = []
        # An empty versification means there was no extraction result this run, so it can't be compared.
        if main_versification and any(
            p.report.versification and p.report.versification != main_versification for p in self.reference_projects
        ):
            versification_messages.append("Source Versification does not match Main Project")
        unknown_versification = [p.project_name for p in projects if not p.report.versification]
        if unknown_versification:
            versification_messages.append(f"Versification not known for {', '.join(unknown_versification)}")
        if versification_messages:
            self.flags.append(OnboardingReportFlag("Versification", "; ".join(versification_messages)))

        if all(p.report.lang_in_nllb is False for p in self.reference_projects):
            self.flags.append(
                OnboardingReportFlag("Language in NLLB", "Source Language is not in NLLB for all Reference Projects.")
            )

        if all(p.report.script_in_nllb is False for p in projects):
            self.flags.append(OnboardingReportFlag("Script in NLLB", "Script is not in NLLB for all Projects"))

        unknown_books = [p.project_name for p in projects if not p.report.has_book_data()]
        if unknown_books:
            self.flags.append(
                OnboardingReportFlag("Completed Books", f"Completed books not known for {', '.join(unknown_books)}")
            )
        # With no reference projects at all, every book is missing, but with only unknown ones nothing is known.
        books_can_be_compared = not self.reference_projects or self._ref_projects_with_book_data()
        some_references_unknown = len(self._ref_projects_with_book_data()) < len(self.reference_projects)
        reference_description = "Reference project with known books" if some_references_unknown else "Reference project"

        if (
            books_can_be_compared
            and self.main_project.report.has_book_data()
            and not self._ref_project_has_all_completed_books()
        ):
            self.flags.append(
                OnboardingReportFlag(
                    "Books for Training",
                    f"No {reference_description} has all books needed for training.",
                )
            )

        if books_can_be_compared and not self._ref_project_has_all_planned_books():
            self.flags.append(
                OnboardingReportFlag(
                    "Books to Translate",
                    f"No {reference_description} has all books needed for translation.",
                )
            )

    def create_report_csv(self) -> None:
        projects = [self.main_project] + self.reference_projects
        [p.report.generate_report() for p in projects]

        self.add_flags()

        formatted_reports = [p.report.generate_dict() for p in projects]
        # Object dtype keeps whole-number counts as integers when another project's count is missing.
        self.report_df: pd.DataFrame = pd.DataFrame(formatted_reports, dtype=object)
        for book_column in ["Books for Training", "Books to Translate", "Books Missing/Incomplete", "Extra Books"]:
            self.report_df[book_column] = None

        self.report_df.loc[self.report_df["Project Type"] == ProjectType.MAIN.value, "Books for Training"] = ";".join(
            self.completed_books
        )
        self.report_df.loc[self.report_df["Project Type"] == ProjectType.MAIN.value, "Books to Translate"] = ";".join(
            self.planned_books
        )
        main_completed_books = self.main_project.report.completed_books
        if main_completed_books is not None:
            self.report_df.loc[self.report_df["Project Type"] == ProjectType.MAIN.value, "Books Missing/Incomplete"] = (
                ";".join([book for book in self.completed_books if book not in main_completed_books])
            )
            self.report_df.loc[self.report_df["Project Type"] == ProjectType.MAIN.value, "Extra Books"] = ";".join(
                [book for book in main_completed_books if book not in self.completed_books]
            )

        for project in self._ref_projects_with_book_data():
            books_missing = [
                book for book in self.completed_books + self.planned_books if book not in project.report.completed_books
            ]
            extra_books = [
                book for book in project.report.completed_books if book not in self.completed_books + self.planned_books
            ]
            self.report_df.loc[self.report_df["Name on Bucket"] == project.project_name, "Books for Training"] = (
                "yes" if len(books_missing) == 0 else "no"
            )
            self.report_df.loc[self.report_df["Name on Bucket"] == project.project_name, "Books to Translate"] = (
                "yes" if len(books_missing) == 0 else "no"
            )
            self.report_df.loc[self.report_df["Name on Bucket"] == project.project_name, "Books Missing/Incomplete"] = (
                ";".join(books_missing)
            )
            self.report_df.loc[self.report_df["Name on Bucket"] == project.project_name, "Extra Books"] = ";".join(
                extra_books
            )

        self.report_df.loc[len(self.report_df)] = ["Notes and Flags"] + [""] * (len(self.report_df.columns) - 1)
        for flag in self.flags:
            self.report_df.loc[self.report_df["Project Type"] == "Notes and Flags", flag.column_name] = flag.message

        self.report_df = (
            self.report_df.set_index("Project Type").T.reset_index().rename(columns={"index": "Project Type"})
        ).to_csv(self.report_path, index=False)


class OnboardingRequest:
    def __init__(
        self,
        config: dict,
        environment: SilNlpEnv,
        include_standard_align: bool = True,
    ):
        self.config = config
        self.environment = environment
        self.include_standard_align = include_standard_align
        onboarding_config: dict = config.get("onboarding", {})
        self.reference_projects: List[OnboardingProject] = []

        draft_source_config: dict | str = onboarding_config.get("draft_source", None)
        if draft_source_config is not None:
            if isinstance(draft_source_config, str):
                draft_source_config = {"project_name": draft_source_config, "overwrite": False}
            self.reference_projects.append(
                OnboardingProject(
                    project_name=(draft_source_config["project_name"]),
                    project_type=ProjectType.DRAFT_SOURCE,
                    overwrite=draft_source_config["overwrite"],
                    environment=self.environment,
                )
            )

        bt_project_config: dict | str = onboarding_config.get("bt_project", None)
        if bt_project_config is not None:
            if isinstance(bt_project_config, str):
                bt_project_config = {"project_name": bt_project_config, "overwrite": False}
            self.reference_projects.append(
                OnboardingProject(
                    project_name=(bt_project_config["project_name"]),
                    project_type=ProjectType.BT,
                    overwrite=bt_project_config["overwrite"],
                    environment=self.environment,
                )
            )

        ref_projects_config: list[dict | str] | str = onboarding_config.get("ref_projects", None)
        if isinstance(ref_projects_config, str):
            ref_projects_config = re.split(r"[,\s;]+", ref_projects_config)
        if ref_projects_config is not None:
            for ref_project in ref_projects_config:
                if isinstance(ref_project, str):
                    ref_project = {"project_name": ref_project, "overwrite": False}
                ref_project_name = ref_project["project_name"]
                if ref_project_name in [p.project_name for p in self.reference_projects]:
                    continue
                reference_project = OnboardingProject(
                    project_name=ref_project_name,
                    project_type=ProjectType.REFERENCE,
                    overwrite=ref_project["overwrite"],
                    environment=self.environment,
                )
                self.reference_projects.append(reference_project)

        self.overwrite = any(p.overwrite for p in self.reference_projects) or onboarding_config.get("overwrite", False)
        main_project_config: dict | str = onboarding_config.get("main_project", None)
        if isinstance(main_project_config, str):
            main_project_config = {"project_name": main_project_config, "overwrite": False}
        self.main_project: OnboardingProject = OnboardingProject(
            project_name=main_project_config["project_name"],
            project_type=ProjectType.MAIN,
            overwrite=self.overwrite,
            environment=self.environment,
        )

        self.completed_books: List[str] = [
            book_number_to_id(int(book)) for book in sorted(onboarding_config.get("completed_books", []))
        ]
        self.planned_books: List[str] = [
            book_number_to_id(int(book)) for book in onboarding_config.get("planned_books", [])
        ]
        self.no_clean: bool = onboarding_config.get("no_clean", False)
        self.copy_from: Path | None = onboarding_config.get("copy_from", None)
        self.datestamp: bool = onboarding_config.get("datestamp", False)
        self.extract_corpora: bool = onboarding_config.get("extract_corpora", False)
        self.collect_verse_counts: bool = onboarding_config.get("collect_verse_counts", False)
        self.wildebeest: bool = onboarding_config.get("wildebeest", False)
        self.stats: bool = onboarding_config.get("stats", False)
        self.align: bool = onboarding_config.get("align", False)
        self.align_isos: List[str] = onboarding_config.get("align_isos", [])
        output_folder = onboarding_config.get("output_folder", None)
        self.output_folder: Path | None = Path(output_folder) if output_folder else None

    def process_onboarding_request(self, experiments: bool = False, clearml_tag: str = "") -> None:
        with self.create_log_file():
            LOGGER.info(f"Processing onboarding request for main project '{self.main_project.project_name}'")
            for project in [self.main_project] + self.reference_projects:
                if project == self.main_project:
                    LOGGER.info(f"Onboarding main project '{self.main_project.project_name}'")
                else:
                    LOGGER.info(f"Onboarding reference project '{project.project_name}'")
                self.onboard_project(project)

            if self.collect_verse_counts:
                self.collect_verse_counts_wrapper(self.config.get("verse_counts", {}))

            if self.main_project.get_extract_path() is None and (self.stats or self.align):
                LOGGER.error(
                    f"Main Project, {self.main_project.project_name}, has no extract file. Skipping stats and alignments."
                )
                return

            if self.stats:
                self.main_project.calculate_tokenization_stats(
                    self.config.get("stats", None),
                    [
                        ref_project.get_extract_path().stem
                        for ref_project in self.reference_projects
                        if ref_project.get_extract_path() is not None
                    ],
                    [ref_project.get_extract_iso_code() for ref_project in self.reference_projects],
                )

            if self.align:
                self.align_main_project()

            LOGGER.info("Creating onboarding report.")
            report_path = self.output_folder / "onboarding_report.csv"

            report_creator = OnboardingReportCreator(
                report_path=report_path,
                completed_books=self.completed_books,
                planned_books=self.planned_books,
                main_project=self.main_project,
                reference_projects=self.reference_projects,
            )

            report_creator.create_report_csv()

            if experiments:
                self.run_onboarding_experiments(clearml_tag)

    def run_onboarding_experiments(self, clearml_tag: str) -> None:
        process_onboarding_experiments(str(self.output_folder), tag=clearml_tag, auto_confirm=True)

    def align_main_project(self) -> None:
        iso_codes = set()
        if self.align_isos:
            iso_codes.update(self.align_isos)
        for project in [self.main_project] + self.reference_projects:
            iso_code = project.get_extract_iso_code()
            if iso_code:
                iso_codes.add(iso_code)
        self.main_project.align_wrapper(
            align_config=self.config.get("align", None),
            ref_project_extract_file_names=[
                ref_project.get_extract_path().stem
                for ref_project in self.reference_projects
                if ref_project.get_extract_path() is not None
            ],
            iso_codes=iso_codes,
            include_standard_align=self.include_standard_align,
        )

    def prepare_and_upload_projects(self) -> None:
        if not self.copy_from:
            self.setup_output()
            return
        reference_projects_to_remove = []
        for project in [self.main_project] + self.reference_projects:
            if project == self.main_project:
                LOGGER.info(f"Preparing and Uploading main project '{self.main_project.project_name}'")
            else:
                LOGGER.info(f"Preparing and Uploading reference project '{project.project_name}'")
            try:
                project.upload_project(self.copy_from, self.no_clean, self.datestamp)
            except Exception as e:
                if project != self.main_project:
                    LOGGER.error(f"Error occurred while uploading reference project '{project.project_name}': {e}")
                    LOGGER.error(f"Continuing with onboarding without reference project '{project.project_name}'.")
                    reference_projects_to_remove.append(project)
                else:
                    LOGGER.error(f"Error occurred while uploading main project '{project.project_name}': {e}")
                    LOGGER.error("Main project upload failed. Stopping onboarding process.")
                    raise e

        for project in reference_projects_to_remove:
            self.reference_projects.remove(project)

        self.setup_output()

        self.config["onboarding"]["main_project"] = self.main_project.project_name
        self.config["onboarding"]["copy_from"] = None
        self.config["onboarding"]["datestamp"] = False
        self.config["onboarding"]["no_clean"] = False
        self.config["onboarding"]["output_folder"] = str(self.output_folder)

        ref_projects_config = []
        for ref_project in self.reference_projects:
            if ref_project.report.project_type == ProjectType.DRAFT_SOURCE:
                self.config["onboarding"]["draft_source"] = {
                    "project_name": ref_project.project_name,
                    "overwrite": self.overwrite,
                }
                continue
            elif ref_project.report.project_type == ProjectType.BT:
                self.config["onboarding"]["bt_project"] = {
                    "project_name": ref_project.project_name,
                    "overwrite": self.overwrite,
                }
            else:
                ref_projects_config.append({"project_name": ref_project.project_name, "overwrite": self.overwrite})

        self.config["onboarding"]["ref_projects"] = ref_projects_config

        with open(self.get_config_path(), "w") as f:
            yaml.dump(self.config, f)

    def onboard_project(self, onboarding_project: OnboardingProject) -> None:
        if self.extract_corpora:
            onboarding_project.extract_corpora_wrapper(self.config.get("extract_corpora", {}))
            if onboarding_project.get_extract_path() is None:
                LOGGER.error(
                    f"No extract file was created for {onboarding_project.project_name}. Stopping onboarding of this project."
                )
                return

        if self.wildebeest:
            onboarding_project.wildebeest_analysis_wrapper(self.config.get("wildebeest", {}))

    def collect_verse_counts_wrapper(self, verse_counts_config: dict) -> None:
        input_folder = verse_counts_config.get("input_folder", self.environment.mt_scripture_dir)

        file_patterns: str | None = verse_counts_config.get("files", None)
        if file_patterns is None:
            file_patterns_list = [
                project.get_extract_path().name
                for project in [self.main_project] + self.reference_projects
                if project.get_extract_path() is not None
            ]
            file_patterns = ";".join(file_patterns_list) if file_patterns_list else None

        input_folder_path = Path(input_folder)
        if not input_folder_path.exists():
            LOGGER.error(f"Input folder '{input_folder_path}' does not exist. Skipping verse counts collection.")
            return

        project_names = ", ".join([project.project_name for project in [self.main_project] + self.reference_projects])
        LOGGER.info(f"Collecting verse counts for project(s) {project_names}")
        collect_verse_counts(
            input_folder=input_folder_path,
            output_folder=self.output_folder,
            file_patterns=file_patterns,
            deutero=verse_counts_config.get("deutero", False),
            recount=verse_counts_config.get("recount", False) or self.overwrite,
            environment=self.environment,
        )

    def get_config_path(self) -> Path:
        return self.output_folder / "onboarding_config.yml"

    def setup_output(self) -> None:
        self.output_folder = Path(
            self.environment.mt_experiments_dir / "_OnboardingRequests" / f"{self.main_project.project_name}_Request"
        )
        self.output_folder.mkdir(parents=True, exist_ok=True)
        for project in [self.main_project] + self.reference_projects:
            project.set_output_folder(self.output_folder)

    @contextmanager
    def create_log_file(self) -> Iterator[None]:
        log_file_path = self.output_folder / "onboarding.log"
        if not log_file_path.exists():
            log_file_path.touch()
        set_logger(log_file_path)
        try:
            yield
        finally:
            close_logger(log_file_path)


def create_paratext_project_folder_if_not_exists(project_name: str, environment: SilNlpEnv) -> Path:
    pt_project_path = environment.get_paratext_project_dir(project_name)
    if pt_project_path.exists():
        LOGGER.info(f"Paratext project folder '{pt_project_path}' already exists.")
    else:
        LOGGER.info(f"Creating new Paratext project folder: {pt_project_path}")
        pt_project_path.mkdir()
    return pt_project_path


def copy_paratext_project_folder(
    source_dir: Path,
    project_name: str,
    overwrite=False,
    environment: SilNlpEnv = SilNlpEnv.create_standard_environment(),
) -> None:
    pt_project_path = environment.get_paratext_project_dir(project_name)

    if not any(source_dir.iterdir()):
        LOGGER.warning(f"Source directory '{source_dir}' is empty.")
        return

    for source_item in source_dir.iterdir():
        target_item = pt_project_path / source_item.name
        if source_item.is_dir():
            copy_directory(source_item, target_item, overwrite=overwrite)
        else:
            copy_file(source_item, target_item, overwrite=overwrite)


def get_config(config_path: str) -> dict:
    if config_path:
        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"Config file '{config_file}' does not exist.")
        with config_file.open("r", encoding="utf-8") as file:
            return yaml.safe_load(file)
    else:
        return {}


def set_logger(log_file: Path) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file, mode="a", encoding="utf-8"),
        ],
        force=True,
    )


def close_logger(log_file: Path) -> None:
    logger = logging.getLogger()
    for handler in logger.handlers[:]:
        if isinstance(handler, logging.FileHandler) and handler.baseFilename == str(log_file.absolute()):
            handler.close()
            logger.removeHandler(handler)


def copy_project(project_name: str, local_project_path: Path) -> Path:
    if local_project_path and local_project_path.exists() and local_project_path.name != project_name:
        new_local_project_path = local_project_path.parent / project_name
        if not new_local_project_path.exists():
            new_local_project_path.mkdir(parents=True, exist_ok=True)
        copy_directory(local_project_path, new_local_project_path, overwrite=True)
        local_project_path = new_local_project_path

    return local_project_path


def copy_file(source_file: Path, target_file: Path, overwrite=False) -> None:
    if target_file.exists() and not overwrite:
        return
    target_file.write_bytes(source_file.read_bytes())


def copy_directory(source_dir: Path, target_dir: Path, overwrite=False) -> None:
    if not target_dir.exists():
        target_dir.mkdir()
    for sub_item in source_dir.iterdir():
        target_item = target_dir / sub_item.name
        if sub_item.is_dir():
            copy_directory(sub_item, target_item, overwrite)
        else:
            copy_file(sub_item, target_item, overwrite)


def append_datestamp(project_name: str) -> str:
    now = datetime.now(timezone.utc)
    datestamp = now.strftime("%Y_%m_%d")
    return f"{project_name}_{datestamp}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Performs several steps to onboard a new project before training a model.",
    )

    parser.add_argument(
        "main_projects",
        help="The Main Paratext project name(s) for onboarding. The project(s) will be stored on the bucket at Paratext/projects/<project>.",
        nargs="+",
        default=None,
    )
    parser.add_argument(
        "--draft-source",
        help="The Drafting Source Paratext project name for onboarding the Main Project(s). The project will be stored on the bucket at Paratext/projects/<project>.",
        default=None,
    )
    parser.add_argument(
        "--bt-project",
        help="The Back Translation Paratext project name for onboarding the Main Project(s). The project will be stored on the bucket at Paratext/projects/<project>.",
        default=None,
    )
    parser.add_argument(
        "--ref-projects",
        help="The Reference Paratext project name(s) for onboarding the Main Project(s). The project(s) will be stored on the bucket at Paratext/projects/<project>.",
        nargs="+",
        default=None,
    )
    parser.add_argument(
        "--copy-from",
        help="Path to a downloaded Paratext project folder. The local project will be copied to the bucket. If provided without a value, uses the user's Downloads directory.",
        nargs="?",
        const=Path.home() / "Downloads",
        default=None,
        type=Path,
    )
    parser.add_argument(
        "--config",
        help="Path(s) to a configuration file in YAML format. This is used to configure the onboarding process.",
        default=None,
        nargs="+",
        type=Path,
    )
    parser.add_argument(
        "--overwrite", help="Overwrite any existing files and folders", default=False, action="store_true"
    )

    parser.add_argument(
        "--extract-corpora",
        default=False,
        action="store_true",
        help="Extract text corpora from the Paratext project.",
    )

    parser.add_argument(
        "--collect-verse-counts",
        default=False,
        action="store_true",
        help="Collect various counts from the extracted Paratext project.",
    )
    parser.add_argument(
        "--no-clean",
        default=False,
        action="store_true",
        help="Skips cleaning the Paratext project folder.",
    )
    parser.add_argument(
        "--datestamp",
        default=False,
        action="store_true",
        help="Add a datestamp to the project folder name when creating a new Paratext project folder.",
    )
    parser.add_argument(
        "--wildebeest", default=False, action="store_true", help="Run Wildebeest analysis on the extracted corpora."
    )
    parser.add_argument(
        "--stats",
        default=False,
        action="store_true",
        help="Compute tokenization statistics on the Main Project and reference projects.",
    )
    parser.add_argument(
        "--align",
        default=False,
        action="store_true",
        help="Run alignments between the Main Project and reference projects.",
    )
    parser.add_argument(
        "--align-isos",
        default=None,
        nargs="+",
        help="List of ISO codes to use for determining standard alignment projects to include in the alignments step, along with the reference project isos.",
    )
    parser.add_argument("--completed-books", nargs="+", help="The ids of books that have been completed.")
    parser.add_argument("--planned-books", nargs="+", help="The ids of books planned for translation.")
    parser.add_argument(
        "--experiments", default=False, action="store_true", help="Run experiments for the onboarding request."
    )
    parser.add_argument(
        "--clearml-queue",
        default=None,
        type=str,
        help="Run remotely on ClearML queue.  Default: None - don't register with ClearML.  The queue 'local' will run "
        + "it locally and register it with ClearML.",
    )
    parser.add_argument(
        "--clearml-tag",
        metavar="tag",
        choices=TAGS_LIST,
        default=None,
        type=str,
        help=f"Tag to add to the ClearML Task - {TAGS_LIST}",
    )
    args = parser.parse_args()

    environment = SilNlpEnv.create_standard_environment()

    if args.clearml_queue is not None:
        if "cpu" not in args.clearml_queue:
            LOGGER.warning("Running this script on a GPU queue will not speed it up. Please only use CPU queues.")
            exit()
        if args.clearml_tag is None:
            parser.error("Missing ClearML tag. Add a tag using --clearml-tag. Possible tags: " + f"{TAGS_LIST}")

    if not args.extract_corpora:
        if args.collect_verse_counts or args.wildebeest or args.stats or args.align:
            args.extract_corpora = True
    if not args.collect_verse_counts and (args.align or args.wildebeest):
        args.collect_verse_counts = True

    if args.config and len(args.main_projects) != len(args.config):
        parser.error("Number of config paths does not match number of Main Projects.")

    project_configs = {}
    if args.config:
        for i, main_project in enumerate(args.main_projects):
            project_configs[main_project] = args.config[i]

    onboarding_requests: list[OnboardingRequest] = []
    for main_project in args.main_projects:
        if args.config:
            config_file = Path(project_configs[main_project])
            if not config_file.exists():
                raise FileNotFoundError(f"Config file '{config_file}' does not exist.")
            with config_file.open("r", encoding="utf-8") as file:
                config = yaml.safe_load(file)
        else:
            config = {}
        if config.get("onboarding", None) is None:
            if args.align_isos and not args.align:
                args.align = True
            draft_source_config = None
            if args.draft_source:
                draft_source_config = {"project_name": args.draft_source}
            bt_project_config = None
            if args.bt_project:
                bt_project_config = {"project_name": args.bt_project}
            ref_projects_config = [None]
            if args.ref_projects:
                ref_projects_config = [{"project_name": ref_project} for ref_project in args.ref_projects]
            config["onboarding"] = {
                "main_project": main_project,
                "draft_source": draft_source_config if args.draft_source else None,
                "bt_project": bt_project_config if args.bt_project else None,
                "ref_projects": ref_projects_config,
                "copy_from": str(args.copy_from) if args.copy_from else None,
                "datestamp": args.datestamp,
                "overwrite": args.overwrite,
                "extract_corpora": args.extract_corpora,
                "collect_verse_counts": args.collect_verse_counts,
                "wildebeest": args.wildebeest,
                "stats": args.stats,
                "align": args.align,
                "align_isos": args.align_isos if args.align_isos else [],
                "output_folder": None,
                "completed_books": args.completed_books if args.completed_books else [],
                "planned_books": args.planned_books if args.planned_books else [],
            }

        onboarding_request: OnboardingRequest = OnboardingRequest(config=config, environment=environment)
        onboarding_request.prepare_and_upload_projects()
        onboarding_requests.append(onboarding_request)

    if args.clearml_queue is not None:
        project_names = [onboarding_request.main_project.project_name for onboarding_request in onboarding_requests]
        config_paths = [str(onboarding_request.get_config_path()) for onboarding_request in onboarding_requests]
        sys.argv = [
            "",
            "--config",
            *config_paths,
            "--clearml-queue",
            args.clearml_queue,
            "--clearml-tag",
            args.clearml_tag,
            *project_names,
        ]
        task_name = f"Onboarding - {', '.join([req.main_project.project_name for req in onboarding_requests])}"
        clearml = SILClearML(
            task_name,
            args.clearml_queue,
            tag=args.clearml_tag,
            skip_config=True,
            environment=environment,
        )

    for onboarding_request in onboarding_requests:
        onboarding_request.process_onboarding_request(args.experiments, args.clearml_tag)


if __name__ == "__main__":
    main()
