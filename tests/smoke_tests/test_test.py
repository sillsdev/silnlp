import csv
import json
import math
import re
import shutil
from pathlib import Path
from typing import Callable, Dict, List

import pytest
import yaml

from silnlp.common.environment import SilNlpEnv
from silnlp.common.posteditor import OpenRouterSegmentPosteditorFactory, PosteditConfig
from silnlp.nmt import test as nmt_test
from silnlp.nmt.config import Config
from silnlp.nmt.config_utils import load_config
from silnlp.nmt.predictions_posteditor import PredictionsFileReader, PredictionsPosteditor
from silnlp.nmt.run_mode import DryRun, RealRun, RunMode
from tests.smoke_tests.mock_llm_completion_client import (
    MockLlmCompletionClient,
    MockOpenRouterClientFactory,
    MockPosteditUsageEstimatorFactory,
)
from tests.smoke_tests.mock_pretrained_model import (
    FixedTranslationPreTrainedModelProviderFactory,
    mock_sequence_log_prob,
)
from tests.utils.nmt_test_utils import (
    TEST_OUTPUT_PATTERNS,
    create_model_with_mock_pretrained_model,
    delete_generated_paths,
    read_lines,
    set_up_environment,
)

EXPERIMENT_NAME = "test_test"

# The number of test sentences in the test data that is stored in the experiment directory, and
# the step of the checkpoint directory that is stored there. The test step resolves the last
# checkpoint from the directory names under run/, so the step is also the suffix of every file
# that the test step creates.
TEST_SIZE = 8
CHECKPOINT_STEP = 2

PASSAGE_CONSISTENCY = {"passage_consistency": True}


def test_test_scores_the_last_checkpoint():
    environment = set_up_environment()
    exp_dir = environment.get_mt_exp_dir(EXPERIMENT_NAME)
    delete_generated_paths(exp_dir, TEST_OUTPUT_PATTERNS)

    # Inferencing is done by a mock model that "translates" every sentence to the same fixed
    # sentence.
    config = load_config(EXPERIMENT_NAME, environment)
    model_provider_factory = FixedTranslationPreTrainedModelProviderFactory()
    model = create_model_with_mock_pretrained_model(config, model_provider_factory)

    nmt_test.test(
        config=config,
        last=True,
        by_book=True,
        save_confidences=True,
        scorers={"bleu", "chrf3", "ter"},
        model=model,
    )

    check_last_checkpoint_was_used(model_provider_factory, exp_dir)
    check_predictions(exp_dir, model_provider_factory.translation)
    check_confidences(exp_dir)
    check_scores(exp_dir)
    check_verse_scores(exp_dir, model_provider_factory.translation)
    check_linear_regression(exp_dir)

    delete_generated_paths(exp_dir, TEST_OUTPUT_PATTERNS)


def test_test_scores_confidence_only_for_beam_search_drafts():
    environment = set_up_environment()
    exp_dir = environment.get_mt_exp_dir(EXPERIMENT_NAME)
    delete_generated_paths(exp_dir, TEST_OUTPUT_PATTERNS)

    # By default, multiple translations are made with the "hybrid" method, which translates the
    # first draft with beam search and samples the others, so only the first draft has confidences.
    config = load_config(EXPERIMENT_NAME, environment)
    model = create_model_with_mock_pretrained_model(config, FixedTranslationPreTrainedModelProviderFactory())
    num_drafts = config.infer["num_drafts"]

    nmt_test.test(
        config=config,
        last=True,
        by_book=True,
        produce_multiple_translations=True,
        save_confidences=True,
        scorers={"bleu", "chrf3"},
        model=model,
    )

    scores = read_scores(exp_dir / f"scores-{CHECKPOINT_STEP}.csv")
    overall_scores = [score for score in scores if score["book"] == "ALL"]
    assert [score["draft_index"] for score in overall_scores] == [str(i) for i in range(1, num_drafts + 1)]
    for score in scores:
        if score["draft_index"] == "1":
            assert float(score["Confidence"]) > 0
        else:
            assert score["Confidence"] == ""

    assert (exp_dir / f"linregress.{CHECKPOINT_STEP}.1.json").is_file()
    for draft_index in range(2, num_drafts + 1):
        assert not (exp_dir / f"linregress.{CHECKPOINT_STEP}.{draft_index}.json").exists()

    delete_generated_paths(exp_dir, TEST_OUTPUT_PATTERNS)


def test_test_scores_postedited_drafts_beside_the_raw_drafts():
    environment = set_up_environment()
    exp_dir = environment.get_mt_exp_dir(EXPERIMENT_NAME)
    delete_generated_paths(exp_dir, TEST_OUTPUT_PATTERNS)
    config = load_config(EXPERIMENT_NAME, environment)
    model = create_model_with_mock_pretrained_model(config, FixedTranslationPreTrainedModelProviderFactory())
    postedit_config = PosteditConfig(PASSAGE_CONSISTENCY)
    client = MockLlmCompletionClient()

    nmt_test.test(
        config=config,
        last=True,
        by_book=True,
        scorers={"bleu"},
        model=model,
        postedit_config=postedit_config,
        run_mode=RealRun(MockOpenRouterClientFactory(client)),
    )

    scores = read_scores(exp_dir / f"scores-{CHECKPOINT_STEP}.csv")
    overall_scores = [score for score in scores if score["book"] == "ALL"]
    assert [score["options"] for score in overall_scores] == ["", postedit_config.get_options_label()]
    postedited_predictions = read_lines(exp_dir / postedited_detok_predictions_file_name(postedit_config))
    assert postedited_predictions == [client.postedit] * TEST_SIZE
    assert client.closed

    delete_generated_paths(exp_dir, TEST_OUTPUT_PATTERNS)


def test_test_does_not_postedit_the_same_predictions_twice():
    environment = set_up_environment()
    exp_dir = environment.get_mt_exp_dir(EXPERIMENT_NAME)
    delete_generated_paths(exp_dir, TEST_OUTPUT_PATTERNS)
    config = load_config(EXPERIMENT_NAME, environment)
    model = create_model_with_mock_pretrained_model(config, FixedTranslationPreTrainedModelProviderFactory())
    postedit_config = PosteditConfig(PASSAGE_CONSISTENCY)
    nmt_test.test(
        config=config,
        last=True,
        model=model,
        postedit_config=postedit_config,
        run_mode=RealRun(MockOpenRouterClientFactory(MockLlmCompletionClient())),
    )
    client = MockLlmCompletionClient()

    nmt_test.test(
        config=config,
        last=True,
        model=model,
        postedit_config=postedit_config,
        run_mode=RealRun(MockOpenRouterClientFactory(client)),
    )

    assert client.requests == []

    delete_generated_paths(exp_dir, TEST_OUTPUT_PATTERNS)


def test_predictions_translated_again_after_postediting_are_postedited_again(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path)
    exp_dir = copy_experiment(environment, lambda config: None)
    run_test_step_with_passage_consistency(environment, MockLlmCompletionClient())
    for predictions_path in exp_dir.glob("test.trg-predictions.*"):
        predictions_path.unlink()
    client = MockLlmCompletionClient()

    run_test_step_with_passage_consistency(environment, client)

    assert client.requests != []


def test_forced_postediting_postedits_predictions_that_have_a_current_postedit(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path)
    copy_experiment(environment, lambda config: None)
    run_test_step_with_passage_consistency(environment, MockLlmCompletionClient())
    config = load_config(EXPERIMENT_NAME, environment)
    isos = (config.default_test_src_iso, config.default_test_trg_iso)
    client = MockLlmCompletionClient()
    posteditor = PredictionsPosteditor(
        config,
        PredictionsFileReader(config.create_tokenizer()),
        PosteditConfig(PASSAGE_CONSISTENCY),
        OpenRouterSegmentPosteditorFactory(MockOpenRouterClientFactory(client)),
    )

    posteditor.postedit(
        [f"test.trg-predictions.txt.{CHECKPOINT_STEP}"], [config.test_vref_filename(*isos)], [isos], {}, force=True
    )

    assert client.requests != []


def test_verses_outside_the_books_being_scored_are_not_postedited(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path)
    exp_dir = copy_experiment(environment, postedit_one_verse_per_request)
    config = load_config(EXPERIMENT_NAME, environment)
    isos = (config.default_test_src_iso, config.default_test_trg_iso)
    vrefs = read_lines(exp_dir / config.test_vref_filename(*isos))
    sources = read_lines(exp_dir / config.test_src_detok_filename(*isos))
    client = MockLlmCompletionClient()

    nmt_test.test(
        config=config,
        last=True,
        books=["1JN"],
        model=create_model_with_mock_pretrained_model(config, FixedTranslationPreTrainedModelProviderFactory()),
        postedit_config=PosteditConfig(PASSAGE_CONSISTENCY),
        run_mode=RealRun(MockOpenRouterClientFactory(client)),
    )

    postedited = [
        source for source in sources if any(messages[-1]["content"].endswith(source) for messages in client.requests)
    ]
    assert postedited == [source for vref, source in zip(vrefs, sources) if vref.startswith("1JN")]


def test_a_dry_run_of_postediting_writes_no_postedited_drafts_and_scores_the_raw_drafts(caplog):
    environment = set_up_environment()
    exp_dir = environment.get_mt_exp_dir(EXPERIMENT_NAME)
    delete_generated_paths(exp_dir, TEST_OUTPUT_PATTERNS)
    run_mode = DryRun(MockPosteditUsageEstimatorFactory(), can_postedit=True)

    with caplog.at_level("INFO"):
        run_scored_test_step_with_passage_consistency(environment, run_mode)
        run_mode.finish()

    assert not (exp_dir / postedited_detok_predictions_file_name(PosteditConfig(PASSAGE_CONSISTENCY))).exists()
    assert scored_options(exp_dir) == [""]
    assert "Dry run: post-editing with" in caplog.text

    delete_generated_paths(exp_dir, TEST_OUTPUT_PATTERNS)


def test_a_dry_run_estimates_and_scores_predictions_already_postedited(caplog):
    environment = set_up_environment()
    exp_dir = environment.get_mt_exp_dir(EXPERIMENT_NAME)
    delete_generated_paths(exp_dir, TEST_OUTPUT_PATTERNS)
    client = MockLlmCompletionClient()
    run_scored_test_step_with_passage_consistency(environment, RealRun(MockOpenRouterClientFactory(client)))
    run_mode = DryRun(MockPosteditUsageEstimatorFactory(), can_postedit=True)

    with caplog.at_level("INFO"):
        run_scored_test_step_with_passage_consistency(environment, run_mode)
        run_mode.finish()

    assert re.search(rf"Requests\s+{len(client.requests)}\n", caplog.text)
    assert scored_options(exp_dir) == ["", PosteditConfig(PASSAGE_CONSISTENCY).get_options_label()]

    delete_generated_paths(exp_dir, TEST_OUTPUT_PATTERNS)


def test_the_verses_around_a_test_verse_come_from_the_source_text(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path)
    exp_dir = copy_experiment(environment, postedit_one_verse_per_request)
    config = load_config(EXPERIMENT_NAME, environment)
    training_source = "We love, because He first loved us."
    training_target = "Nosotros amamos, porque Él nos amó primero."
    untrained_source = "And this commandment we have from Him: that the one who loves God must also love his brother."
    write_source_extract(config, {"1JN 4:19": training_source, "1JN 4:21": untrained_source})
    write_lines(exp_dir / config.train_vref_filename(), ["1JN 4:19"])
    write_lines(exp_dir / config.train_src_detok_filename(), [training_source])
    write_lines(exp_dir / config.train_trg_detok_filename(), [training_target])
    client = MockLlmCompletionClient()

    run_test_step_with_passage_consistency(environment, client)

    passage_context = prompt_for_test_verse(config, client, "1JN 4:20").split("<passage_context>")[-1]
    assert (
        f'<verse offset="-1">\n    <source lang="English">{training_source}</source>\n'
        f'    <target lang="Spanish">{training_target}</target>'
    ) in passage_context
    assert (
        f'<verse offset="1">\n    <source lang="English">{untrained_source}</source>\n'
        '    <target lang="Spanish" status="not_available"/>'
    ) in passage_context


def test_a_range_in_the_source_text_is_one_verse_of_context(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path)
    copy_experiment(environment, postedit_one_verse_per_request)
    config = load_config(EXPERIMENT_NAME, environment)
    range_source = (
        "for whenever our heart condemns us, God is greater than our heart, and he knows everything. Beloved, if our "
        "heart does not condemn us, we have confidence before God;"
    )
    write_source_extract(config, {"1JN 3:20": range_source, "1JN 3:21": "<range>"})
    client = MockLlmCompletionClient()

    run_test_step_with_passage_consistency(environment, client)

    passage_context = prompt_for_test_verse(config, client, "1JN 3:19").split("<passage_context>")[-1]
    assert f'<verse offset="1">\n    <source lang="English">{range_source}</source>' in passage_context
    assert passage_context.count(range_source) == 1


def test_training_terms_are_not_postediting_examples(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path)
    exp_dir = copy_experiment(environment, lambda config: None)
    config = load_config(EXPERIMENT_NAME, environment)
    verse_target = "Nosotros amamos, porque Él nos amó primero."
    term_target = "Belén"
    # Terms have no vref, and the vref file has two lines for each of them
    write_lines(exp_dir / config.train_vref_filename(), ["1JN 4:19", "", ""])
    write_lines(exp_dir / config.train_src_detok_filename(), ["We love, because He first loved us.", "Bethlehem"])
    write_lines(exp_dir / config.train_trg_detok_filename(), [verse_target, term_target])
    client = MockLlmCompletionClient()

    run_test_step_with_passage_consistency(environment, client)

    prompts = [messages[-1]["content"] for messages in client.requests]
    assert any(verse_target in prompt for prompt in prompts)
    assert not any(term_target in prompt for prompt in prompts)


def test_postediting_an_experiment_with_a_second_corpus_pair_is_skipped(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path)
    exp_dir = copy_experiment(
        environment,
        lambda config: config["data"]["corpus_pairs"].append(
            {"src": "en-WEB", "trg": "es-LBLA", "corpus_books": "1JN", "test_size": 0, "val_size": 0}
        ),
    )

    client = MockLlmCompletionClient()

    run_test_step_with_passage_consistency(environment, client)

    check_only_raw_drafts_were_scored(exp_dir, client)


def test_postediting_a_corpus_pair_with_two_source_projects_is_skipped(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path)
    exp_dir = copy_experiment(
        environment,
        lambda config: config["data"]["corpus_pairs"][0].update(
            {"src": ["en-BSB", "en-WEB"], "mapping": "many_to_many"}
        ),
    )

    client = MockLlmCompletionClient()

    run_test_step_with_passage_consistency(environment, client)

    check_only_raw_drafts_were_scored(exp_dir, client)


def test_postediting_an_experiment_with_mirror_set_is_skipped(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_dir(tmp_path)
    exp_dir = copy_experiment(environment, lambda config: config["data"].update({"mirror": True}))

    client = MockLlmCompletionClient()

    run_test_step_with_passage_consistency(environment, client)

    check_only_raw_drafts_were_scored(exp_dir, client)


def copy_experiment(environment: SilNlpEnv, change_config: Callable[[dict], None]) -> Path:
    exp_dir = environment.get_mt_exp_dir(EXPERIMENT_NAME)
    shutil.copytree(
        set_up_environment().get_mt_exp_dir(EXPERIMENT_NAME),
        exp_dir,
        ignore=shutil.ignore_patterns(*TEST_OUTPUT_PATTERNS),
    )
    config_path = exp_dir / "config.yml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    change_config(config)
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return exp_dir


def postedit_one_verse_per_request(config: dict) -> None:
    config["infer"]["posteditor"] = {"segments_per_request": 1}


def run_test_step_with_passage_consistency(environment: SilNlpEnv, client: MockLlmCompletionClient) -> None:
    config = load_config(EXPERIMENT_NAME, environment)
    nmt_test.test(
        config=config,
        last=True,
        model=create_model_with_mock_pretrained_model(config, FixedTranslationPreTrainedModelProviderFactory()),
        postedit_config=PosteditConfig(PASSAGE_CONSISTENCY),
        run_mode=RealRun(MockOpenRouterClientFactory(client)),
    )


def run_scored_test_step_with_passage_consistency(environment: SilNlpEnv, run_mode: RunMode) -> None:
    config = load_config(EXPERIMENT_NAME, environment)
    nmt_test.test(
        config=config,
        last=True,
        scorers={"bleu"},
        model=create_model_with_mock_pretrained_model(config, FixedTranslationPreTrainedModelProviderFactory()),
        postedit_config=PosteditConfig(PASSAGE_CONSISTENCY),
        run_mode=run_mode,
    )


def write_lines(path: Path, lines: List[str]) -> None:
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def write_source_extract(config: Config, verses: Dict[str, str]) -> None:
    source_file = config.corpus_pairs[0].src_files[0]
    vrefs = read_lines(source_file.environment.assets_dir / "vref.txt")
    source_file.path.parent.mkdir(parents=True, exist_ok=True)
    write_lines(source_file.path, [verses.get(vref, "") for vref in vrefs])


def prompt_for_test_verse(config: Config, client: MockLlmCompletionClient, vref: str) -> str:
    isos = (config.default_test_src_iso, config.default_test_trg_iso)
    vrefs = read_lines(config.exp_dir / config.test_vref_filename(*isos))
    source = read_lines(config.exp_dir / config.test_src_detok_filename(*isos))[vrefs.index(vref)]
    return next(messages[-1]["content"] for messages in client.requests if messages[-1]["content"].endswith(source))


def check_only_raw_drafts_were_scored(exp_dir: Path, client: MockLlmCompletionClient):
    scores = read_scores(exp_dir / f"scores-{CHECKPOINT_STEP}.csv")
    assert {score["options"] for score in scores} == {""}
    assert client.requests == []


def postedited_detok_predictions_file_name(postedit_config: PosteditConfig) -> str:
    return f"test.trg-predictions{postedit_config.get_postedit_suffix()}.detok.txt.{CHECKPOINT_STEP}"


def check_last_checkpoint_was_used(
    model_provider_factory: FixedTranslationPreTrainedModelProviderFactory, exp_dir: Path
):
    expected_checkpoint_dir = exp_dir / "run" / f"checkpoint-{CHECKPOINT_STEP}"
    assert model_provider_factory.inference_model_names == [str(expected_checkpoint_dir)]


def check_predictions(exp_dir: Path, expected_translation: str):
    tokenized_predictions = read_lines(exp_dir / f"test.trg-predictions.txt.{CHECKPOINT_STEP}")
    assert len(tokenized_predictions) == TEST_SIZE
    for prediction in tokenized_predictions:
        # The tokenized predictions keep the target language token and the end-of-sequence token
        assert prediction.startswith("spa_Latn ")
        assert prediction.endswith(" </s>")

    predictions = read_lines(exp_dir / f"test.trg-predictions.detok.txt.{CHECKPOINT_STEP}")
    assert predictions == [expected_translation] * TEST_SIZE


def check_confidences(exp_dir: Path):
    # The confidences file has two header rows, and then a row of tokens and a row of scores for
    # each translated sentence. The first score of a sentence is its sequence score.
    confidences_path = exp_dir / f"test.trg-predictions.txt.{CHECKPOINT_STEP}.confidences.tsv"
    rows = [line.split("\t") for line in read_lines(confidences_path)]
    assert len(rows) == 2 + 2 * TEST_SIZE
    assert rows[0][0] == "Sequence Number"
    assert rows[1][0] == "Sequence Score"

    for sentence_index in range(TEST_SIZE):
        token_row = rows[2 + 2 * sentence_index]
        score_row = rows[3 + 2 * sentence_index]
        assert token_row[0] == str(sentence_index + 1)
        assert float(score_row[0]) == expected_confidence(sentence_index)


def check_scores(exp_dir: Path):
    scores = read_scores(exp_dir / f"scores-{CHECKPOINT_STEP}.csv")

    # The first row scores all of the test sentences, and, because the test step was run with
    # the --by-book option, it is followed by a row for each book that they come from.
    overall_score = scores[0]
    assert overall_score["book"] == "ALL"
    assert overall_score["draft_index"] == "1"
    assert overall_score["src_iso"] == "en"
    assert overall_score["trg_iso"] == "es"
    assert int(overall_score["sent_len"]) == TEST_SIZE
    for scorer in ["BLEU", "chrF3"]:
        assert 0 <= float(overall_score[scorer]) <= 100
    assert float(overall_score["TER"]) >= 0

    # The overall confidence is the geometric mean of the sentence confidences
    expected_overall_confidence = math.exp(
        sum(mock_sequence_log_prob(sentence_index) for sentence_index in range(TEST_SIZE)) / TEST_SIZE
    )
    assert float(overall_score["Confidence"]) == pytest.approx(expected_overall_confidence, abs=1e-6)

    book_scores = scores[1:]
    assert len(book_scores) > 0
    assert all(book_score["book"] != "ALL" for book_score in book_scores)
    assert sum(int(book_score["sent_len"]) for book_score in book_scores) == TEST_SIZE


def check_verse_scores(exp_dir: Path, expected_translation: str):
    verse_scores = read_scores(exp_dir / f"test.trg-predictions.detok.txt.{CHECKPOINT_STEP}.scores.tsv", delimiter="\t")
    assert len(verse_scores) == TEST_SIZE

    for sentence_index, verse_score in enumerate(verse_scores):
        assert verse_score["Verse"] == str(sentence_index + 1)
        assert verse_score["Prediction"] == expected_translation
        assert verse_score["Reference"] != ""
        assert float(verse_score["Confidence"]) == expected_confidence(sentence_index)


def check_linear_regression(exp_dir: Path):
    # The confidence-to-chrF3 line of best fit is only calculated when both scorers are used
    with (exp_dir / f"linregress.{CHECKPOINT_STEP}.json").open("r", encoding="utf-8") as file:
        linear_regression = json.load(file)
    assert isinstance(linear_regression["slope"], float)
    assert isinstance(linear_regression["intercept"], float)


def expected_confidence(sentence_index: int):
    # The mock model's scores are float32 values, and the scores in the verse scores file are
    # rounded to eight decimal places, so the confidences are compared approximately.
    return pytest.approx(math.exp(mock_sequence_log_prob(sentence_index)), abs=1e-6)


def scored_options(exp_dir: Path) -> List[str]:
    scores = read_scores(exp_dir / f"scores-{CHECKPOINT_STEP}.csv")
    return [score["options"] for score in scores if score["book"] == "ALL"]


def read_scores(path: Path, delimiter: str = ",") -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file, delimiter=delimiter))
