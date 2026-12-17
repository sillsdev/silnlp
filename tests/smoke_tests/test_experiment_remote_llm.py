import json
import re
from typing import Tuple

from silnlp.common.environment import SilNlpEnv
from silnlp.common.llm_request_log import LLMRequestLog
from silnlp.nmt.config_utils import load_config
from silnlp.nmt.experiment import SILExperiment
from silnlp.nmt.remote_llm_config import RemoteLLMConfig
from tests.smoke_tests.mock_completion_client import CompletionStats, MockCompletionClientFactory
from tests.utils.nmt_test_utils import (
    PIPELINE_OUTPUT_PATTERNS,
    count_lines,
    create_full_pipeline_experiment,
    delete_generated_paths,
    set_up_environment,
)

EXPERIMENT_NAME = "test_experiment_remote_llm"


def test_remote_llm_experiment_full_pipeline():
    # Like test_experiment.py, this runs the full pipeline. No LLM provider is contacted; the client is mocked.
    environment = set_up_environment()
    exp_dir = environment.get_mt_exp_dir(EXPERIMENT_NAME)
    delete_generated_paths(exp_dir, PIPELINE_OUTPUT_PATTERNS)

    experiment, stats = create_experiment_with_mock_client(environment)
    experiment.run()

    check_training_step(environment)
    check_test_step(environment)
    check_translate_step(environment)
    assert stats.num_requests > 0

    delete_generated_paths(exp_dir, PIPELINE_OUTPUT_PATTERNS)


def create_experiment_with_mock_client(environment: SilNlpEnv) -> Tuple[SILExperiment, CompletionStats]:
    factory = MockCompletionClientFactory()

    config = load_config(EXPERIMENT_NAME, environment)
    assert isinstance(config, RemoteLLMConfig)

    # A remote LLM model takes a completion client factory rather than a pretrained model provider, so
    # it cannot be created with create_model_with_mock_pretrained_model.
    model = config.create_model(completion_client_factory=factory)

    experiment = create_full_pipeline_experiment(EXPERIMENT_NAME, config, model, environment)
    return experiment, factory.stats


def check_training_step(environment: SilNlpEnv):
    # There is no fine-tuning; the train step builds the retrieval index and writes the
    # checkpoint that the test and translate steps resolve.
    checkpoint_dir = environment.get_mt_exp_dir(EXPERIMENT_NAME) / "run" / "checkpoint-1"
    assert checkpoint_dir.is_dir()
    info = json.loads((checkpoint_dir / "remote_llm_model.json").read_text(encoding="utf-8"))
    assert info["retrieval_method"] == "tfidf"


def check_test_step(environment: SilNlpEnv):
    exp_dir = environment.get_mt_exp_dir(EXPERIMENT_NAME)
    predictions_path = exp_dir / "test.trg-predictions.detok.txt.1"
    assert predictions_path.exists()

    # There should be exactly one prediction line per test source sentence.
    assert count_lines(predictions_path) == count_lines(exp_dir / "test.src.txt")


def check_translate_step(environment: SilNlpEnv):
    infer_dir = environment.get_mt_exp_dir(EXPERIMENT_NAME) / "infer"
    translated_files = list(infer_dir.glob("*/BSB/653JN.SFM"))
    assert len(translated_files) == 1


def test_a_dry_run_of_the_remote_llm_pipeline_sends_and_writes_nothing():
    environment = set_up_environment()
    exp_dir = environment.get_mt_exp_dir(EXPERIMENT_NAME)
    delete_generated_paths(exp_dir, PIPELINE_OUTPUT_PATTERNS)
    factory = MockCompletionClientFactory()
    config = load_config(EXPERIMENT_NAME, environment)
    assert isinstance(config, RemoteLLMConfig)

    experiment = create_full_pipeline_experiment(
        EXPERIMENT_NAME, config, config.create_dry_run_model(completion_client_factory=factory), environment
    )
    experiment.run()

    # Preprocessing and training send nothing, so a dry run still runs them.
    check_training_step(environment)
    assert factory.stats.num_requests == 0
    assert list(exp_dir.glob("test.trg-predictions*")) == []
    assert list(exp_dir.glob("scores-*")) == []
    assert list(exp_dir.glob("remote_llm_replies*")) == []
    assert not (exp_dir / "infer").exists()

    delete_generated_paths(exp_dir, PIPELINE_OUTPUT_PATTERNS)


def test_the_remote_llm_pipeline_saves_every_prompt_it_sends():
    environment = set_up_environment()
    exp_dir = environment.get_mt_exp_dir(EXPERIMENT_NAME)
    delete_generated_paths(exp_dir, PIPELINE_OUTPUT_PATTERNS)
    factory = MockCompletionClientFactory()
    config = load_config(EXPERIMENT_NAME, environment)
    assert isinstance(config, RemoteLLMConfig)

    with LLMRequestLog.create(exp_dir, save_prompts=True, dry_run=False) as request_log:
        model = config.create_model(completion_client_factory=factory, request_log=request_log)
        create_full_pipeline_experiment(EXPERIMENT_NAME, config, model, environment).run()

    saved = (exp_dir / "llm_prompts.txt").read_text(encoding="utf-8")
    assert len(re.findall(r"^Request type: +translation$", saved, re.MULTILINE)) == factory.stats.num_requests

    delete_generated_paths(exp_dir, PIPELINE_OUTPUT_PATTERNS)


def test_a_dry_run_of_the_remote_llm_pipeline_saves_its_prompts_without_sending_them():
    environment = set_up_environment()
    exp_dir = environment.get_mt_exp_dir(EXPERIMENT_NAME)
    delete_generated_paths(exp_dir, PIPELINE_OUTPUT_PATTERNS)
    factory = MockCompletionClientFactory()
    config = load_config(EXPERIMENT_NAME, environment)
    assert isinstance(config, RemoteLLMConfig)

    with LLMRequestLog.create(exp_dir, save_prompts=True, dry_run=True) as request_log:
        model = config.create_dry_run_model(completion_client_factory=factory, request_log=request_log)
        create_full_pipeline_experiment(EXPERIMENT_NAME, config, model, environment).run()

    saved = (exp_dir / "llm_prompts.txt").read_text(encoding="utf-8")
    assert factory.stats.num_requests == 0
    assert re.search(r"^Request type: +translation$", saved, re.MULTILINE)
    assert "----- response" not in saved

    delete_generated_paths(exp_dir, PIPELINE_OUTPUT_PATTERNS)
