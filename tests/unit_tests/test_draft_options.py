from pathlib import Path
from typing import List

import pytest

from silnlp.common.draft_options import DraftOptions, DraftVariant
from silnlp.common.environment import SilNlpEnv

PLACE = {"paragraph_behavior": "place"}
PASSAGE_CONSISTENCY = {"passage_consistency": True}


def _create_environment(tmp_path: Path) -> SilNlpEnv:
    return SilNlpEnv.create_environment_with_mt_dir(tmp_path / "MT")


def _draft_suffixes_by_group(draft_options: DraftOptions) -> List[List[str]]:
    return [
        [DraftVariant(postedit_config, config).get_draft_suffix() for config in postprocess_handler.configs]
        for postedit_config, postprocess_handler in draft_options.postedit_groups().items()
    ]


def _draft_suffixes(draft_options: DraftOptions) -> List[str]:
    return [suffix for group in _draft_suffixes_by_group(draft_options) for suffix in group]


def test_each_option_is_its_own_draft(tmp_path: Path):
    environment = _create_environment(tmp_path)

    draft_options = DraftOptions([PLACE, {**PLACE, **PASSAGE_CONSISTENCY}], environment)

    assert _draft_suffixes(draft_options) == ["", "_p", "-c_p"]


def test_an_option_with_no_postediting_or_postprocessing_is_the_base_draft(tmp_path: Path):
    environment = _create_environment(tmp_path)

    draft_options = DraftOptions([{}, PLACE], environment)

    assert _draft_suffixes(draft_options) == ["", "_p"]


def test_options_with_the_same_postediting_form_one_group(tmp_path: Path):
    environment = _create_environment(tmp_path)

    draft_options = DraftOptions([PASSAGE_CONSISTENCY, PLACE, {**PLACE, **PASSAGE_CONSISTENCY}], environment)

    assert _draft_suffixes_by_group(draft_options) == [["", "_p"], ["-c", "-c_p"]]


def test_the_postprocess_only_handler_skips_options_that_postedit(tmp_path: Path):
    environment = _create_environment(tmp_path)
    draft_options = DraftOptions([PLACE, {**PLACE, **PASSAGE_CONSISTENCY}], environment)

    handler = draft_options.create_handler_for_postprocess_only_variants()

    assert [config.get_postprocess_suffix() for config in handler.configs] == ["_p"]


def test_the_postprocess_only_handler_skips_options_that_change_nothing(tmp_path: Path):
    environment = _create_environment(tmp_path)
    draft_options = DraftOptions([{}, PLACE], environment)

    handler = draft_options.create_handler_for_postprocess_only_variants()

    assert [config.get_postprocess_suffix() for config in handler.configs] == ["_p"]


def test_options_are_read_from_the_translate_config(tmp_path: Path):
    environment = _create_environment(tmp_path)

    draft_options = DraftOptions.from_translate_config({"options": [PLACE]}, environment)

    assert _draft_suffixes(draft_options) == ["", "_p"]


def test_the_deprecated_postprocess_key_is_read_as_options(tmp_path: Path):
    environment = _create_environment(tmp_path)

    draft_options = DraftOptions.from_translate_config({"postprocess": [PLACE]}, environment)

    assert _draft_suffixes(draft_options) == ["", "_p"]


def test_a_translate_config_without_options_writes_only_the_base_draft(tmp_path: Path):
    environment = _create_environment(tmp_path)

    draft_options = DraftOptions.from_translate_config({}, environment)

    assert _draft_suffixes(draft_options) == [""]


def test_a_translate_config_with_both_options_and_postprocess_raises(tmp_path: Path):
    environment = _create_environment(tmp_path)

    with pytest.raises(ValueError, match="both 'options' and 'postprocess'"):
        DraftOptions.from_translate_config({"options": [PLACE], "postprocess": [PLACE]}, environment)
