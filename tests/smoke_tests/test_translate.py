import math
import re
import shutil
from pathlib import Path
from typing import Dict, List

import pytest
import yaml

from silnlp.common.alignment_training_corpus import AlignmentTrainingCorpus
from silnlp.common.draft_options import DraftOptions, DraftVariant
from silnlp.common.environment import SilNlpEnv
from silnlp.common.llm_request_log import LLMRequestLog, NullLLMRequestLog
from silnlp.common.posteditor import OpenRouterClientFactory
from silnlp.common.postprocessor import PostprocessConfig, PostprocessHandler
from silnlp.nmt.config_utils import load_config
from silnlp.nmt.postprocess import DraftMetadata, postprocess_draft
from silnlp.nmt.translate import TranslationTask
from tests.smoke_tests.mock_llm_completion_client import MockLlmCompletionClient, MockOpenRouterClientFactory
from tests.smoke_tests.mock_pretrained_model import (
    FixedTranslationPreTrainedModelProviderFactory,
    mock_sequence_log_prob,
)
from tests.utils.nmt_test_utils import (
    TRANSLATE_OUTPUT_PATTERNS,
    create_model_with_mock_pretrained_model,
    delete_generated_paths,
    read_lines,
    set_up_environment,
)

EXPERIMENT_NAME = "test_translate"

# The step of the checkpoint directory that is stored in the experiment directory. The translate
# step resolves the last checkpoint from the directory names under run/, so the step is also the
# name of the directory that the drafts are written to.
CHECKPOINT_STEP = 2

BOOK = "3JN"
BOOK_NUMBER = "65"
SOURCE_PROJECT = "BSB"
SOURCE_FILE_NAME = "input_sentences.txt"
SOURCE_USFM_FILE_NAME = "input_book.SFM"

PARAGRAPHS_MOVED_REMARK = "Paragraph break positions were moved to the end of the verse."
PARAGRAPHS_PLACED_REMARK = "Paragraph break positions were preserved."
POST_EDIT_REMARK = "The Passage Consistency option has been applied."


def test_translate_book():
    environment = set_up_environment()
    exp_dir = environment.get_mt_exp_dir(EXPERIMENT_NAME)
    delete_generated_paths(exp_dir, TRANSLATE_OUTPUT_PATTERNS)

    # Inferencing is done by a mock model that "translates" every sentence to the same fixed
    # sentence, so the content of the draft is known.
    model_provider_factory = FixedTranslationPreTrainedModelProviderFactory()
    translation_task = create_translation_task(EXPERIMENT_NAME, environment, model_provider_factory)

    translation_task.translate_books(
        books=BOOK,
        src_project=SOURCE_PROJECT,
        trg_project=None,
        trg_iso=None,
        save_confidences=True,
        draft_options=None,
        vref=True,
    )

    check_last_checkpoint_was_used(model_provider_factory, exp_dir)
    draft_path = get_book_draft_path(get_infer_dir(exp_dir))
    num_verses = check_book_draft(draft_path, model_provider_factory.translation)
    check_vref_export(draft_path, num_verses)
    check_usfm_confidences(draft_path, num_verses)

    delete_generated_paths(exp_dir, TRANSLATE_OUTPUT_PATTERNS)


def test_translate_text_file():
    environment = set_up_environment()
    exp_dir = environment.get_mt_exp_dir(EXPERIMENT_NAME)
    delete_generated_paths(exp_dir, TRANSLATE_OUTPUT_PATTERNS)
    num_sentences = len(read_lines(exp_dir / SOURCE_FILE_NAME))

    model_provider_factory = FixedTranslationPreTrainedModelProviderFactory()
    translation_task = create_translation_task(EXPERIMENT_NAME, environment, model_provider_factory)

    translation_task.translate_files(
        src=SOURCE_FILE_NAME,
        trg=None,
        src_iso=None,
        trg_iso=None,
        save_confidences=True,
        draft_options=None,
    )

    check_last_checkpoint_was_used(model_provider_factory, exp_dir)
    check_text_file_draft(exp_dir, num_sentences, model_provider_factory.translation)
    check_text_file_confidences(exp_dir, num_sentences)

    delete_generated_paths(exp_dir, TRANSLATE_OUTPUT_PATTERNS)


def test_translate_usfm_file():
    environment = set_up_environment()
    exp_dir = environment.get_mt_exp_dir(EXPERIMENT_NAME)
    delete_generated_paths(exp_dir, TRANSLATE_OUTPUT_PATTERNS)

    model_provider_factory = FixedTranslationPreTrainedModelProviderFactory()
    translation_task = create_translation_task(EXPERIMENT_NAME, environment, model_provider_factory)
    place = {"paragraph_behavior": "place"}

    # Placing the paragraph markers aligns the draft together with the experiment's training data
    translation_task.translate_files(
        src=SOURCE_USFM_FILE_NAME,
        trg=None,
        src_iso=None,
        trg_iso=None,
        save_confidences=True,
        draft_options=DraftOptions([place], environment),
    )

    check_last_checkpoint_was_used(model_provider_factory, exp_dir)
    draft_path = get_infer_dir(exp_dir) / SOURCE_USFM_FILE_NAME
    num_verses = check_usfm_file_draft(draft_path, PARAGRAPHS_MOVED_REMARK, model_provider_factory.translation)
    check_placed_usfm_file_draft(
        variant_draft_path(draft_path, place, environment),
        PARAGRAPHS_PLACED_REMARK,
        model_provider_factory.translation,
    )
    check_usfm_confidences(draft_path, num_verses)

    delete_generated_paths(exp_dir, TRANSLATE_OUTPUT_PATTERNS)


def test_each_option_is_written_as_its_own_draft():
    environment = set_up_environment()
    exp_dir = environment.get_mt_exp_dir(EXPERIMENT_NAME)
    delete_generated_paths(exp_dir, TRANSLATE_OUTPUT_PATTERNS)

    model_provider_factory = FixedTranslationPreTrainedModelProviderFactory()
    client = MockLlmCompletionClient()
    translation_task = create_translation_task(
        EXPERIMENT_NAME, environment, model_provider_factory, MockOpenRouterClientFactory(client)
    )
    place = {"paragraph_behavior": "place"}
    passage_consistency = {"passage_consistency": True}
    placed_passage_consistency = {**place, **passage_consistency}

    translation_task.translate_files(
        src=SOURCE_USFM_FILE_NAME,
        trg=None,
        src_iso=None,
        trg_iso=None,
        save_confidences=True,
        draft_options=DraftOptions([place, placed_passage_consistency, passage_consistency], environment),
    )

    draft_path = get_infer_dir(exp_dir) / SOURCE_USFM_FILE_NAME
    num_verses = check_usfm_file_draft(draft_path, PARAGRAPHS_MOVED_REMARK, model_provider_factory.translation)
    check_usfm_confidences(draft_path, num_verses)
    check_placed_usfm_file_draft(
        variant_draft_path(draft_path, place, environment), PARAGRAPHS_PLACED_REMARK, model_provider_factory.translation
    )
    postedited_path = variant_draft_path(draft_path, placed_passage_consistency, environment)
    num_postedited_verses = check_placed_usfm_file_draft(
        postedited_path, f"{POST_EDIT_REMARK} {PARAGRAPHS_PLACED_REMARK}", client.postedit
    )
    assert num_postedited_verses == num_verses
    assert not postedited_path.with_suffix(".SFM.confidences.tsv").exists()
    check_usfm_file_draft(
        variant_draft_path(draft_path, passage_consistency, environment),
        f"{POST_EDIT_REMARK} {PARAGRAPHS_MOVED_REMARK}",
        client.postedit,
    )
    assert sorted(path.name for path in draft_path.parent.glob("*.SFM")) == [
        "input_book-c.SFM",
        "input_book-c_p.SFM",
        "input_book.SFM",
        "input_book_p.SFM",
    ]

    # The -c and -c_p drafts share one postediting run
    assert len(client.requests) == num_verses
    # 3JN 1:2 is a training verse, so the verses next to it show its target as context
    passages = [messages[-1]["content"].split("<passage_context>")[-1] for messages in client.requests]
    assert any("Amado, yo deseo que tú seas prosperado" in passage for passage in passages)
    assert client.closed

    delete_generated_paths(exp_dir, TRANSLATE_OUTPUT_PATTERNS)


def test_posteditor_settings_are_read_from_the_infer_section(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_experiments_dir(tmp_path)
    # A copy, so that changing its config.yml leaves the shared experiment untouched
    exp_dir = copy_experiment(tmp_path)
    config_path = exp_dir / "config.yml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["infer"]["posteditor"] = {"target_language": "Bana"}
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    client = MockLlmCompletionClient()
    translation_task = create_translation_task(
        EXPERIMENT_NAME,
        environment,
        FixedTranslationPreTrainedModelProviderFactory(),
        MockOpenRouterClientFactory(client),
    )

    translation_task.translate_files(
        src=SOURCE_USFM_FILE_NAME,
        trg=None,
        src_iso=None,
        trg_iso=None,
        draft_options=DraftOptions([{"passage_consistency": True}], environment),
    )

    assert "from English to Bana" in client.requests[0][0]["content"]


def test_translate_book_with_base_model_and_no_training_data():
    environment = set_up_environment()
    experiment_name = "test_translate_base_model"
    exp_dir = environment.get_mt_exp_dir(experiment_name)
    delete_generated_paths(exp_dir, TRANSLATE_OUTPUT_PATTERNS)

    model_provider_factory = FixedTranslationPreTrainedModelProviderFactory()
    translation_task = create_translation_task(experiment_name, environment, model_provider_factory)

    translation_task.translate_books(books=BOOK, src_project=SOURCE_PROJECT, trg_project=None, trg_iso=None)

    check_base_model_was_used(model_provider_factory)
    check_book_draft(get_book_draft_path(get_base_model_infer_dir(exp_dir)), model_provider_factory.translation)

    delete_generated_paths(exp_dir, TRANSLATE_OUTPUT_PATTERNS)


def test_translate_usfm_file_places_markers_without_training_data():
    environment = set_up_environment()
    experiment_name = "test_translate_base_model"
    exp_dir = environment.get_mt_exp_dir(experiment_name)
    delete_generated_paths(exp_dir, TRANSLATE_OUTPUT_PATTERNS)

    model_provider_factory = FixedTranslationPreTrainedModelProviderFactory()
    translation_task = create_translation_task(experiment_name, environment, model_provider_factory)
    place = {"paragraph_behavior": "place"}

    translation_task.translate_files(
        src=SOURCE_USFM_FILE_NAME,
        trg=None,
        src_iso=None,
        trg_iso=None,
        draft_options=DraftOptions([place], environment),
    )

    check_base_model_was_used(model_provider_factory)
    draft_path = get_base_model_infer_dir(exp_dir) / SOURCE_USFM_FILE_NAME
    check_placed_markers_draft(variant_draft_path(draft_path, place, environment))

    delete_generated_paths(exp_dir, TRANSLATE_OUTPUT_PATTERNS)


def test_postprocess_draft_places_markers_without_training_data():
    environment = set_up_environment()
    experiment_name = "test_translate_base_model"
    exp_dir = environment.get_mt_exp_dir(experiment_name)
    delete_generated_paths(exp_dir, TRANSLATE_OUTPUT_PATTERNS)

    model_provider_factory = FixedTranslationPreTrainedModelProviderFactory()
    translation_task = create_translation_task(experiment_name, environment, model_provider_factory)
    translation_task.translate_files(src=SOURCE_USFM_FILE_NAME, trg=None, src_iso=None, trg_iso=None)
    draft_path = get_base_model_infer_dir(exp_dir) / SOURCE_USFM_FILE_NAME

    place_markers_config = PostprocessConfig({"paragraph_behavior": "place"}, environment)
    postprocess_draft(
        DraftMetadata(source_path=exp_dir / SOURCE_USFM_FILE_NAME, draft_path=draft_path, source_project=""),
        PostprocessHandler([place_markers_config], include_base=False, environment=environment),
        AlignmentTrainingCorpus(exp_dir / "train.src.detok.txt", exp_dir / "train.trg.detok.txt"),
        book=BOOK,
        environment=environment,
    )

    check_placed_markers_draft(draft_path.with_stem(draft_path.stem + place_markers_config.get_postprocess_suffix()))

    delete_generated_paths(exp_dir, TRANSLATE_OUTPUT_PATTERNS)


def test_translate_saves_the_postedit_prompts_in_the_log_of_the_run_it_belongs_to(tmp_path: Path):
    environment = SilNlpEnv.create_environment_with_mt_experiments_dir(tmp_path)
    exp_dir = copy_experiment(tmp_path)
    client = MockLlmCompletionClient()

    with LLMRequestLog.create(exp_dir, save_prompts=True, dry_run=False) as request_log:
        translation_task = create_translation_task(
            EXPERIMENT_NAME,
            environment,
            FixedTranslationPreTrainedModelProviderFactory(),
            MockOpenRouterClientFactory(client),
            request_log,
        )
        translation_task.translate_files(
            src=SOURCE_USFM_FILE_NAME,
            trg=None,
            src_iso=None,
            trg_iso=None,
            draft_options=DraftOptions([{"passage_consistency": True}], environment),
        )

    saved = (exp_dir / "llm_prompts.txt").read_text(encoding="utf-8")
    assert len(re.findall(r"^Request type: +post-editing$", saved, re.MULTILINE)) == len(client.requests)


def variant_draft_path(draft_path: Path, options: dict, environment: SilNlpEnv) -> Path:
    return draft_path.with_stem(draft_path.stem + DraftVariant.from_options(options, environment).get_draft_suffix())


def copy_experiment(mt_experiments_dir: Path) -> Path:
    exp_dir = mt_experiments_dir / EXPERIMENT_NAME
    shutil.copytree(
        set_up_environment().get_mt_exp_dir(EXPERIMENT_NAME),
        exp_dir,
        ignore=shutil.ignore_patterns(*TRANSLATE_OUTPUT_PATTERNS),
    )
    return exp_dir


def create_translation_task(
    experiment_name: str,
    environment: SilNlpEnv,
    model_provider_factory: FixedTranslationPreTrainedModelProviderFactory,
    completion_client_factory: OpenRouterClientFactory = OpenRouterClientFactory(api_key=None),
    request_log: LLMRequestLog = NullLLMRequestLog(),
) -> TranslationTask:
    # The translation task seeds the config and resolves the checkpoint itself
    config = load_config(experiment_name, environment)
    return TranslationTask(
        name=experiment_name,
        checkpoint="last",
        model=create_model_with_mock_pretrained_model(config, model_provider_factory),
        environment=environment,
        completion_client_factory=completion_client_factory,
        request_log=request_log,
    )


def check_last_checkpoint_was_used(
    model_provider_factory: FixedTranslationPreTrainedModelProviderFactory, exp_dir: Path
):
    expected_checkpoint_dir = exp_dir / "run" / f"checkpoint-{CHECKPOINT_STEP}"
    assert model_provider_factory.inference_model_names == [str(expected_checkpoint_dir)]


def check_base_model_was_used(model_provider_factory: FixedTranslationPreTrainedModelProviderFactory):
    assert model_provider_factory.inference_model_names == ["facebook/nllb-200-distilled-1.3B"]


def check_book_draft(draft_path: Path, expected_translation: str) -> int:
    lines = read_lines(draft_path)
    assert lines[0] == f"\\id {BOOK}"
    check_no_blank_lines(lines)
    check_draft_remark(lines, f"project {SOURCE_PROJECT}", PARAGRAPHS_MOVED_REMARK)
    return check_draft_verses(lines, expected_translation)


def check_usfm_file_draft(draft_path: Path, expected_paragraph_remark: str, expected_translation: str) -> int:
    lines = read_lines(draft_path)
    check_no_blank_lines(lines)
    check_draft_remark(lines, f"file {SOURCE_USFM_FILE_NAME}", expected_paragraph_remark)
    return check_draft_verses(lines, expected_translation)


def check_placed_usfm_file_draft(draft_path: Path, expected_paragraph_remark: str, expected_translation: str) -> int:
    lines = read_lines(draft_path)
    check_no_blank_lines(lines)
    check_draft_remark(lines, f"file {SOURCE_USFM_FILE_NAME}", expected_paragraph_remark)
    return check_placed_draft_verses(lines, expected_translation)


def check_placed_markers_draft(draft_path: Path):
    # The mock draft repeats one sentence, so where the aligner puts each paragraph break is arbitrary
    lines = read_lines(draft_path)
    check_no_blank_lines(lines)
    check_draft_remark(lines, f"file {SOURCE_USFM_FILE_NAME}", PARAGRAPHS_PLACED_REMARK)


def check_no_blank_lines(lines: List[str]):
    # A line ending written as \r\r\n reads back as a blank line after every line
    assert "" not in lines


def check_draft_remark(lines: List[str], expected_source: str, expected_paragraph_remark: str):
    # Every chapter of the draft is marked as machine generated
    remarks = [line for line in lines if line.startswith("\\rem ")]
    assert len(remarks) == 1
    assert remarks[0].startswith(f"\\rem This draft of {BOOK} 1 was generated by AI from {expected_source} on ")
    assert remarks[0].endswith(f"It should be reviewed carefully for errors before use. {expected_paragraph_remark}")


def check_draft_verses(lines: List[str], expected_translation: str) -> int:
    verses = [line for line in lines if line.startswith("\\v ")]
    assert len(verses) > 0
    for verse in verses:
        assert verse.endswith(expected_translation)
    return len(verses)


def check_placed_draft_verses(lines: List[str], expected_translation: str) -> int:
    # The aligner may place a paragraph break before a verse's text, which then follows the break's marker line
    verse_texts = " ".join(lines).split("\\v ")[1:]
    assert len(verse_texts) > 0
    for verse_text in verse_texts:
        assert verse_text.count(expected_translation) == 1
    return len(verse_texts)


def check_vref_export(draft_path: Path, num_verses: int):
    # The --vref option additionally exports the draft in the original versification, which has
    # one line for every verse of the Bible and is therefore mostly empty.
    vref_lines = read_lines(draft_path.with_suffix(".txt"))
    assert len(vref_lines) > num_verses
    assert len([line for line in vref_lines if line != ""]) == num_verses


def check_usfm_confidences(draft_path: Path, num_verses: int):
    confidences_path = draft_path.with_suffix(".SFM.confidences.tsv")

    sentence_confidences = read_verse_confidences(confidences_path)
    assert len(sentence_confidences) > num_verses
    for sentence_index, confidence in enumerate(sentence_confidences):
        assert confidence == pytest.approx(math.exp(mock_sequence_log_prob(sentence_index)), abs=1e-6)

    verse_confidences = read_confidences(confidences_path.with_suffix(".verses.tsv"), "VRef")
    assert len(verse_confidences) == num_verses
    assert all(key.startswith(f"{BOOK} 1:") for key in verse_confidences)
    assert set(verse_confidences.values()) <= set(sentence_confidences)

    chapter_confidences = read_confidences(confidences_path.with_suffix(".chapters.tsv"), "Chapter")
    assert list(chapter_confidences.keys()) == ["1"]

    book_confidences = read_confidences(confidences_path.parent / "confidences.books.tsv", "Book")
    assert list(book_confidences.keys()) == [BOOK]


def check_text_file_draft(exp_dir: Path, num_sentences: int, expected_translation: str):
    translations = read_lines(get_infer_dir(exp_dir) / SOURCE_FILE_NAME)
    assert translations == [expected_translation] * num_sentences


def check_text_file_confidences(exp_dir: Path, num_sentences: int):
    # Every line of a translated text file is translated as a single sentence, so the confidences
    # are the sequence scores that the mock model reported, in order.
    verse_confidences = read_confidences(
        get_infer_dir(exp_dir) / f"{SOURCE_FILE_NAME}.confidences.verses.tsv", "Sequence Number"
    )
    assert list(verse_confidences.keys()) == [str(index + 1) for index in range(num_sentences)]
    for index, confidence in enumerate(verse_confidences.values()):
        assert confidence == pytest.approx(math.exp(mock_sequence_log_prob(index)), abs=1e-6)

    file_confidences = read_confidences(get_infer_dir(exp_dir) / "confidences.files.tsv", "File")
    assert list(file_confidences.keys()) == [Path(SOURCE_FILE_NAME).stem]


def get_infer_dir(exp_dir: Path) -> Path:
    return exp_dir / "infer" / str(CHECKPOINT_STEP)


def get_base_model_infer_dir(exp_dir: Path) -> Path:
    return exp_dir / "infer" / "base"


def get_book_draft_path(infer_dir: Path) -> Path:
    # The digits in the file name are the Paratext book number of the book
    return infer_dir / SOURCE_PROJECT / f"{BOOK_NUMBER}{BOOK}.SFM"


def read_verse_confidences(path: Path) -> List[float]:
    rows: List[List[str]] = [line.split("\t") for line in read_lines(path)]
    assert rows[0][0] == "VRef"
    assert rows[1][0] == "Sequence Score"
    return [float(row[0]) for row in rows[3::2]]


def read_confidences(path: Path, expected_key_header: str) -> Dict[str, float]:
    rows: List[List[str]] = [line.split("\t") for line in read_lines(path)]
    assert rows[0] == [expected_key_header, "Confidence"]
    return {row[0]: float(row[1]) for row in rows[1:]}
