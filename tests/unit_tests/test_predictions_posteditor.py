from pathlib import Path

import yaml

from silnlp.common.environment import SilNlpEnv
from silnlp.common.posteditor import PosteditConfig
from silnlp.nmt.config_utils import load_config
from silnlp.nmt.predictions_posteditor import PlaceholderDraftReader, PredictionsPosteditor
from tests.smoke_tests.mock_llm_completion_client import MockDryRunSegmentPosteditorFactory


def test_predictions_are_not_already_postedited_when_their_predictions_file_is_missing(tmp_path: Path):
    exp_dir = tmp_path / "exp"
    exp_dir.mkdir()
    (exp_dir / "config.yml").write_text(yaml.dump({"model_type": "remote_llm", "data": {"corpus_pairs": []}}))
    config = load_config("exp", SilNlpEnv.create_environment_with_mt_experiments_dir(tmp_path))
    posteditor = PredictionsPosteditor(
        config,
        PlaceholderDraftReader(),
        PosteditConfig({"passage_consistency": True}),
        MockDryRunSegmentPosteditorFactory(),
    )
    predictions_file_name = "test.trg-predictions.txt.1000"
    (exp_dir / posteditor.postedited_file_name(predictions_file_name)).write_text("postedit\n", encoding="utf-8")

    assert not posteditor.is_already_postedited(predictions_file_name)
