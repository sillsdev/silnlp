import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

import yaml

from .alignment_source_filter import AlignmentSourceFilter, DatedCopies, PartialScriptureStems
from .environment import SilNlpEnv
from .iso_info import ALT_ISO, NLLB_ISO_SET
from .verse_count_collector import ScriptureVerseCountCollector
from .verse_coverage import TargetCoverageFilter

IsoCode = str
IsoCodeList = List[IsoCode]
IsoCodeSet = Set[IsoCode]


def is_file_pattern(input_str: str) -> bool:
    """Check if the input string contains a hyphen, indicating it's a filename pattern."""
    return "-" in input_str


def split_input_list(input_list: List[str]) -> Tuple[List[str], List[str]]:
    """Split input list into ISO codes and file patterns."""
    iso_codes = []
    files = []
    for item in input_list:
        if is_file_pattern(item):
            files.append(item)
        else:
            iso_codes.append(item)
    return iso_codes, files


def get_stem_name(file_path: Path) -> str:
    """Get the stem name without path or extension."""
    return file_path.stem


def load_language_data(file_path: Path) -> Tuple[Dict, Dict, Dict]:
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            raw_data = json.load(file)
    except FileNotFoundError:
        logging.error(f"File not found: {file_path}")
        return {}, {}, {}
    except json.JSONDecodeError:
        logging.error(f"Error decoding JSON from file: {file_path}")
        return {}, {}, {}

    language_data = {}
    country_data = {}
    family_data = {}

    for lang in raw_data:
        iso = lang["isoCode"]
        country = lang["langCountry"]
        family = lang["languageFamily"]

        language_data[iso] = {
            "Name": lang["language"],
            "Country": country,
            "Family": family,
        }

        country_data.setdefault(country, []).append(iso)
        family_data.setdefault(family, []).append(iso)

    return language_data, country_data, family_data


def find_related_isocodes(
    iso_codes: IsoCodeList, language_data: Dict, country_data: Dict, family_data: Dict
) -> IsoCodeList:
    iso_set = set(iso_codes)

    for iso_code in iso_codes:
        if iso_code in language_data:
            lang_info = language_data[iso_code]
            iso_set.update(country_data.get(lang_info["Country"], []))
            iso_set.update(family_data.get(lang_info["Family"], []))

    return sorted(iso_set)


def get_files_by_iso(isocodes: IsoCodeList, scripture_dir: Path) -> List[Path]:
    return [
        file for file in scripture_dir.glob("*.txt") if any(file.stem.startswith(isocode + "-") for isocode in isocodes)
    ]


def split_files_by_projects(files: List[Path], projects_dir: Path) -> Tuple[Dict[Path, Path], Dict[Path, Path]]:
    existing_projects = {}
    missing_projects = {}

    for file in files:
        project = projects_dir / file.stem.split("-")[1]
        if project.is_dir():
            existing_projects[file] = project
        else:
            missing_projects[file] = project

    return existing_projects, missing_projects


def get_equivalent_isocodes(iso_codes: List[str]) -> Set[str]:
    return {code for iso_code in iso_codes for code in (iso_code, ALT_ISO.get_alternative(iso_code)) if code}


def create_alignment_config(source_files: List[Path], target_files: List[str]) -> dict:
    """Create the alignment configuration dictionary."""
    config = {
        "data": {
            "aligner": "eflomal",
            "corpus_pairs": [
                {
                    "type": "train",
                    "src": source_files,
                    "trg": target_files,
                    "mapping": "many_to_many",
                    "test_size": 0,
                    "val_size": 0,
                }
            ],
            "tokenize": False,
        }
    }
    return config


def resolve_config_file(output_path: str, environment: SilNlpEnv) -> Path:
    "Resolve config folder/file path, creating the config folder if needed."
    path = Path(output_path)
    if path.suffix:
        config_file_name = path.name
        folder_part = path.parent
        if config_file_name != "config.yml":
            resp = input(
                f"Warning: filename '{config_file_name}' is not 'config.yml'. Use 'config.yml' instead? [Y/n] "
            )
            if resp.strip().lower() != "n":
                config_file_name = "config.yml"
    else:
        config_file_name = "config.yml"
        folder_part = path

    if folder_part.is_absolute():
        config_folder = folder_part
        if not config_folder.parent.is_dir():
            raise argparse.ArgumentTypeError(f"Parent directory does not exist: {config_folder.parent}")
        try:
            config_folder.mkdir(parents=True, exist_ok=True)
        except PermissionError:
            raise argparse.ArgumentTypeError(f"Permission denied creating directory: {config_folder}")
    else:
        if len(folder_part.parts) < 2:
            raise argparse.ArgumentTypeError(
                f"Relative path '{folder_part}' must include a subfolder inside Experiments (e.g. 'country/analyze')."
            )
        config_folder = (environment.mt_experiments_dir / folder_part).resolve()
        try:
            config_folder.mkdir(parents=True, exist_ok=True)
        except PermissionError:
            raise argparse.ArgumentTypeError(f"Permission denied creating directory: {config_folder}")

    return config_folder / config_file_name


def main():
    parser = argparse.ArgumentParser(description="Find related ISO language codes and create alignment config.")
    parser.add_argument("inputs", nargs="+", help="ISO codes or file patterns (e.g., 'fra' or 'en-NIV')")
    parser.add_argument(
        "--scripture-dir",
        type=str,
        default=None,
        help="Directory containing scripture files",
    )
    parser.add_argument(
        "--all-related",
        action="store_true",
        help="List all related scriptures without filtering to those that are part of NLLB",
    )
    parser.add_argument(
        "--no-related",
        action="store_true",
        help="Only list scriptures in the specified languages and not in related languages",
    )
    parser.add_argument("--targets", nargs="+", help="List of target files in format <iso_code>-<project_name>")
    parser.add_argument(
        "--include-projects",
        action="store_true",
        help="Include the latest copy of each project with a _YYYY_MM_DD date in its name, instead of none",
    )
    parser.add_argument(
        "--config-folder",
        type=str,
        help=f"Existing folder, or folder relative to the Experiments folder",
    )

    args = parser.parse_args()

    environment = SilNlpEnv.create_standard_environment()

    scripture_dir = Path(args.scripture_dir) if args.scripture_dir else environment.mt_scripture_dir

    resolved_config_file = resolve_config_file(args.config_folder, environment) if args.config_folder else None

    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(message)s")

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    iso_codes, file_patterns = split_input_list(args.inputs)

    target_files = args.targets if args.targets else file_patterns
    source_files = []
    if iso_codes:
        language_family_file = environment.assets_dir / "languageFamilies.json"
        language_data, country_data, family_data = load_language_data(language_family_file)
        if not language_data:
            logging.error("Failed to load language data.")
            return

        iso_codes = get_equivalent_isocodes(iso_codes)

        if args.no_related:
            codes_to_find = list(iso_codes)
            logger.info(f"\nConsidering only the specified iso codes and their equivalents: {codes_to_find}")
        else:
            codes_to_find = find_related_isocodes(list(iso_codes), language_data, country_data, family_data)
            logger.info(f"\nFound {len(codes_to_find)} related languages:\n{codes_to_find}.")

            if not args.all_related:
                codes_to_find = [iso for iso in codes_to_find if iso in NLLB_ISO_SET]
                logger.info(f"\nFound {len(codes_to_find)} specified or related languages in NLLB:\n{codes_to_find}")
            else:
                logger.info(f"\nFound {len(codes_to_find)} specified or related languages:\n{codes_to_find}")

        all_possible_codes = get_equivalent_isocodes(codes_to_find)
        source_filter = AlignmentSourceFilter(PartialScriptureStems(), DatedCopies(args.include_projects))
        iso_files = get_files_by_iso(all_possible_codes, scripture_dir)
        iso_files = source_filter.keep_useful([file for file in iso_files if file.stem not in target_files])
        if target_files:
            with tempfile.TemporaryDirectory() as temp_folder:
                counts_folder = resolved_config_file.parent if resolved_config_file else Path(temp_folder)
                coverage_filter = TargetCoverageFilter(
                    ScriptureVerseCountCollector(scripture_dir, environment), counts_folder, logger
                )
                kept_stems = coverage_filter.keep_useful([file.stem for file in iso_files], target_files)
            iso_files = [file for file in iso_files if file.stem in kept_stems]
        source_files.extend(iso_files)

    if file_patterns:
        pattern_files = [scripture_dir / f"{pattern}.txt" for pattern in file_patterns]
        existing_files = [f for f in pattern_files if f.exists()]
        source_files.extend(existing_files)
        if len(existing_files) < len(pattern_files):
            missing = set(file_patterns) - set(get_stem_name(f) for f in existing_files)
            logger.warning(f"Could not find these files: {missing}")

    if not source_files:
        logger.error("\nCouldn't find any Scripture files.")
        return

    targets = sorted([target_file for target_file in set(target_files)])
    sources = [get_stem_name(f) for f in source_files if get_stem_name(f) not in target_files]
    sources = sorted([source for source in set(sources)])
    config = create_alignment_config(sources, targets)

    if resolved_config_file:
        with open(resolved_config_file, "w") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        logger.info(f"\nCreated alignment configuration in: {resolved_config_file}")
    else:
        logger.info("\nAlignment configuration:")
        logger.info(yaml.dump(config, default_flow_style=False, sort_keys=False))


if __name__ == "__main__":
    main()
