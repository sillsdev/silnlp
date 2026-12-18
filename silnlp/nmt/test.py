import argparse
import csv
import logging
import os
import random
from contextlib import ExitStack
from io import StringIO
from pathlib import Path
from typing import Dict, List, Optional, Set, TextIO, Tuple

import sacrebleu
from machine.scripture import ORIGINAL_VERSIFICATION, VerseRef, book_number_to_id, get_chapters
from sacrebleu.metrics import BLEUScore
from scipy.stats import gmean

from ..common.environment import SilNlpEnv
from ..common.linear_regression import perform_enhanced_linear_regression
from ..common.posteditor import MissingApiKeyError, OpenRouterClientFactory, PosteditConfig
from ..common.translator import CONFIDENCE_SUFFIX, TestConfidenceFile
from ..common.utils import get_git_revision_hash
from .clearml_connection import TAGS_LIST, SILClearML
from .config import CheckpointType, Config, NMTModel, find_all_checkpoints
from .config_utils import load_config
from .postedit_experiment_data import PosteditExperimentData
from .predictions_posteditor import PredictionsPosteditor
from .tokenizer import NullTokenizer, Tokenizer

LOGGER = logging.getLogger((__package__ or "") + ".test")

logging.getLogger("sacrebleu").setLevel(logging.ERROR)

SUPPORTED_SCORERS = [
    "bleu",
    "chrf3",
    "chrf3+",
    "chrf3++",
    "spbleu",
    "m-bleu",
    "m-chrf3",
    "m-chrf3+",
    "m-chrf3++",
    "ter",
    "confidence",
]

SUPPORTED_SENTENCE_SCORERS = [
    "bleu",
    "chrf3",
    "chrf3+",
    "chrf3++",
    "spbleu",
    "ter",
    "confidence",
]

TEST_TRG_PREDICTIONS_PREFIX = "test.trg-predictions"
VERSE_SCORES_SUFFIX = ".scores.tsv"
LINREGRESS_PREFIX = "linregress"


class PairScore:
    def __init__(
        self,
        book: str,
        src_iso: str,
        trg_iso: str,
        bleu: Optional[BLEUScore],
        sent_len: int,
        projects: Set[str],
        other_scores: Dict[str, Optional[float]] = {},
        draft_index: int = 1,
        options: str = "",
    ) -> None:
        self.src_iso = src_iso
        self.trg_iso = trg_iso
        self.bleu = bleu
        self.sent_len = sent_len
        self.num_refs = len(projects)
        self.refs = "_".join(sorted(projects))
        self.other_scores = other_scores
        self.book = book
        self.draft_index = draft_index
        self.options = options

    def writeHeader(self, file: TextIO) -> None:
        header = (
            "book,draft_index,options,src_iso,trg_iso,num_refs,references,sent_len"
            + (
                ",BLEU,BLEU_1gram_prec,BLEU_2gram_prec,BLEU_3gram_prec,BLEU_4gram_prec,BLEU_brevity_penalty,BLEU_total_sys_len,BLEU_total_ref_len"
                if self.bleu is not None
                else ""
            )
            + ("," if len(self.other_scores) > 0 else "")
            + ",".join(self.other_scores.keys())
            + "\n"
        )
        file.write(header)

    def write(self, file: TextIO) -> None:
        file.write(
            f"{self.book},{self.draft_index},{self.options},{self.src_iso},{self.trg_iso},"
            f"{self.num_refs},{self.refs},{self.sent_len:d}"
        )
        if self.bleu is not None:
            file.write(
                f",{self.bleu.score:.2f},{self.bleu.precisions[0]:.2f},{self.bleu.precisions[1]:.2f}"
                f",{self.bleu.precisions[2]:.2f},{self.bleu.precisions[3]:.2f},{self.bleu.bp:.3f}"
                f",{self.bleu.sys_len:d},{self.bleu.ref_len:d}"
            )
        for scorer, val in self.other_scores.items():
            if val is None:
                file.write(",")
            elif scorer.lower() == "confidence":
                file.write(f",{val:.8f}")
            else:
                file.write(f",{val:.2f}")
        file.write("\n")


def score_pair(
    pair_sys: List[str],
    pair_refs: List[List[str]],
    book: str,
    src_iso: str,
    trg_iso: str,
    predictions_detok_file_name: str,
    pair_confs: Optional[List[float]],
    scorers: Set[str],
    config: Config,
    ref_projects: Set[str],
    draft_index: int = 1,
    linregress_file_name: Optional[str] = None,
    options: str = "",
) -> PairScore:
    bleu_score = None
    if "bleu" in scorers:
        bleu_score = sacrebleu.corpus_bleu(
            pair_sys,
            pair_refs,
            lowercase=True,
            tokenize=config.data.get("sacrebleu_tokenize", "13a"),
        )

    other_scores: Dict[str, Optional[float]] = {}
    if "chrf3" in scorers:
        chrf3_score = sacrebleu.corpus_chrf(pair_sys, pair_refs, char_order=6, beta=3, remove_whitespace=True)
        other_scores["chrF3"] = chrf3_score.score

    if "chrf3+" in scorers:
        chrfp_score = sacrebleu.corpus_chrf(
            pair_sys, pair_refs, char_order=6, beta=3, word_order=1, remove_whitespace=True, eps_smoothing=True
        )
        other_scores["chrF3+"] = chrfp_score.score

    if "chrf3++" in scorers:
        chrfpp_score = sacrebleu.corpus_chrf(
            pair_sys, pair_refs, char_order=6, beta=3, word_order=2, remove_whitespace=True, eps_smoothing=True
        )
        other_scores["chrF3++"] = chrfpp_score.score

    if "spbleu" in scorers:
        spbleu_score = sacrebleu.corpus_bleu(
            pair_sys,
            pair_refs,
            lowercase=True,
            tokenize="flores200",
        )
        other_scores["spBLEU"] = spbleu_score.score

    # m-bleu, m-chrf3, m-chrf3+, and m-chrf3++ are from the paper https://arxiv.org/pdf/2407.12832
    # These metrics are implemented at the verse-level, rather than the sentence-level
    if "m-bleu" in scorers:
        sentence_bleu_scores: List[float] = []
        for sentence_i, sentence in enumerate(pair_sys):
            references = [reference[sentence_i] for reference in pair_refs]
            sentence_bleu_score = sacrebleu.sentence_bleu(
                sentence,
                references,
                lowercase=True,
                tokenize=config.data.get("sacrebleu_tokenize", "13a"),
            )
            sentence_bleu_scores.append(sentence_bleu_score.score)
        if len(sentence_bleu_scores) == 0:
            other_scores["m-BLEU"] = 0
        else:
            other_scores["m-BLEU"] = sum(sentence_bleu_scores) / len(sentence_bleu_scores)

    if "m-chrf3" in scorers:
        sentence_chrf3_scores: List[float] = []
        for sentence_i, sentence in enumerate(pair_sys):
            references = [reference[sentence_i] for reference in pair_refs]
            sentence_chrf3_score = sacrebleu.sentence_chrf(
                sentence, references, char_order=6, beta=3, remove_whitespace=True
            )
            sentence_chrf3_scores.append(sentence_chrf3_score.score)
        if len(sentence_chrf3_scores) == 0:
            other_scores["m-chrf3"] = 0
        else:
            other_scores["m-chrf3"] = sum(sentence_chrf3_scores) / len(sentence_chrf3_scores)

    if "m-chrf3+" in scorers:
        sentence_chrfp_scores: List[float] = []
        for sentence_i, sentence in enumerate(pair_sys):
            references = [reference[sentence_i] for reference in pair_refs]
            sentence_chrfp_score = sacrebleu.sentence_chrf(
                sentence, references, char_order=6, beta=3, word_order=1, remove_whitespace=True, eps_smoothing=True
            )
            sentence_chrfp_scores.append(sentence_chrfp_score.score)
        if len(sentence_chrfp_scores) == 0:
            other_scores["m-chrf3+"] = 0
        else:
            other_scores["m-chrf3+"] = sum(sentence_chrfp_scores) / len(sentence_chrfp_scores)

    if "m-chrf3++" in scorers:
        sentence_chrfpp_scores: List[float] = []
        for sentence_i, sentence in enumerate(pair_sys):
            references = [reference[sentence_i] for reference in pair_refs]
            sentence_chrfpp_score = sacrebleu.sentence_chrf(
                sentence, references, char_order=6, beta=3, word_order=2, remove_whitespace=True, eps_smoothing=True
            )
            sentence_chrfpp_scores.append(sentence_chrfpp_score.score)
        if len(sentence_chrfpp_scores) == 0:
            other_scores["m-chrf3++"] = 0
        else:
            other_scores["m-chrf3++"] = sum(sentence_chrfpp_scores) / len(sentence_chrfpp_scores)

    if "ter" in scorers:
        ter_score = sacrebleu.corpus_ter(pair_sys, pair_refs)
        if ter_score.score >= 0:
            other_scores["TER"] = ter_score.score

    if "confidence" in scorers:
        other_scores["Confidence"] = None if pair_confs is None else gmean(pair_confs)

    if book == "ALL":
        write_pair_verse_scores(
            pair_sys,
            pair_refs,
            trg_iso,
            predictions_detok_file_name,
            scorers,
            other_scores,
            config,
            pair_confs if "confidence" in scorers else None,
            linregress_file_name,
        )

    return PairScore(
        book, src_iso, trg_iso, bleu_score, len(pair_sys), ref_projects, other_scores, draft_index, options
    )


def write_pair_verse_scores(
    pair_sys: List[str],
    pair_refs: List[List[str]],
    trg_iso: str,
    predictions_detok_file_name: str,
    scorers: Set[str],
    other_scores: Dict[str, Optional[float]],
    config: Config,
    confidences: Optional[List[float]],
    linregress_file_name: Optional[str] = None,
) -> None:
    scorers = scorers.intersection(SUPPORTED_SENTENCE_SCORERS)
    other_scores = {k: v for k, v in other_scores.items() if k.lower() in scorers and v is not None}

    with open(
        config.exp_dir / (predictions_detok_file_name + VERSE_SCORES_SUFFIX), "w", encoding="utf-8", newline=""
    ) as scores_file:
        writer = csv.writer(scores_file, delimiter="\t")
        header = ["Verse"]
        if "bleu" in scorers:
            header += [
                "BLEU",
                "BLEU_1gram_prec",
                "BLEU_2gram_prec",
                "BLEU_3gram_prec",
                "BLEU_4gram_prec",
                "BLEU_brevity_penalty",
            ]
        header += list(other_scores.keys())
        header.append("Prediction")
        for _ in pair_refs:
            header.append("Reference")
        writer.writerow(header)
        spbleu_metric = sacrebleu.metrics.BLEU(tokenize="flores200", lowercase=True) if "spbleu" in scorers else None
        compute_linregress = "chrf3" in scorers and "confidence" in scorers and confidences is not None
        linregress_chrf3_scores: List[float] = []
        linregress_confidence_scores: List[float] = []
        for index, pred in enumerate(pair_sys):
            sentences: List[str] = []
            for ref in pair_refs:
                sentences.append(ref[index])
            if "bleu" in scorers:
                bleu_verse_score = sacrebleu.sentence_bleu(
                    pred,
                    sentences,
                    lowercase=True,
                    tokenize=config.data.get("sacrebleu_tokenize", "13a"),
                )
            other_verse_scores: Dict[str, float] = {}
            if "chrf3" in scorers:
                chrf3_verse_score = sacrebleu.sentence_chrf(
                    pred, sentences, char_order=6, beta=3, remove_whitespace=True
                )
                other_verse_scores["chrF3"] = chrf3_verse_score.score

            if "chrf3+" in scorers:
                chrfp_verse_score = sacrebleu.sentence_chrf(
                    pred, sentences, char_order=6, beta=3, word_order=1, remove_whitespace=True, eps_smoothing=True
                )
                other_verse_scores["chrF3+"] = chrfp_verse_score.score

            if "chrf3++" in scorers:
                chrfpp_verse_score = sacrebleu.sentence_chrf(
                    pred, sentences, char_order=6, beta=3, word_order=2, remove_whitespace=True, eps_smoothing=True
                )
                other_verse_scores["chrF3++"] = chrfpp_verse_score.score

            if "spbleu" in scorers and spbleu_metric is not None:
                spbleu_verse_score = spbleu_metric.sentence_score(pred, sentences)
                other_verse_scores["spBLEU"] = spbleu_verse_score.score

            if "ter" in scorers:
                ter_verse_score = sacrebleu.sentence_ter(pred, sentences)
                if ter_verse_score.score >= 0:
                    other_verse_scores["TER"] = ter_verse_score.score

            if "confidence" in scorers and confidences is not None:
                other_verse_scores["Confidence"] = confidences[index]

            if compute_linregress:
                linregress_chrf3_scores.append(other_verse_scores["chrF3"])
                linregress_confidence_scores.append(other_verse_scores["Confidence"])

            row: List[str] = [f"{index + 1}"]

            if "bleu" in scorers:
                row += [
                    f"{bleu_verse_score.score:.2f}",
                    f"{bleu_verse_score.precisions[0]:.2f}",
                    f"{bleu_verse_score.precisions[1]:.2f}",
                    f"{bleu_verse_score.precisions[2]:.2f}",
                    f"{bleu_verse_score.precisions[3]:.2f}",
                    f"{bleu_verse_score.bp:.3f}",
                ]
            for scorer, val in other_verse_scores.items():
                if scorer.lower() == "confidence":
                    row.append(f"{val:.8f}")
                else:
                    row.append(f"{val:.2f}")

            row.append(pred.rstrip("\n"))
            for sentence in sentences:
                row.append(sentence.rstrip("\n"))
            writer.writerow(row)

    if compute_linregress and linregress_file_name is not None:
        write_linregress(
            linregress_chrf3_scores,
            linregress_confidence_scores,
            config.exp_dir / linregress_file_name,
        )


def write_linregress(chrf3_scores: List[float], confidence_scores: List[float], output_path: Path) -> None:
    linear_regression_result = perform_enhanced_linear_regression(confidence_scores, chrf3_scores)
    LOGGER.info(f"Linear regression data:\n{linear_regression_result.toJSON()}")
    LOGGER.info(f"Saving linear regression data to {output_path}")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(linear_regression_result.toJSON())


def get_linregress_file_name(
    step_token: str,
    split_by_pair: bool,
    src_iso: str,
    trg_iso: str,
    produce_multiple_translations: bool,
    draft_index: int,
) -> str:
    parts = [LINREGRESS_PREFIX]
    if split_by_pair:
        parts.extend([src_iso, trg_iso])
    parts.append(step_token)
    if produce_multiple_translations:
        parts.append(str(draft_index))
    return ".".join(parts) + ".json"


def score_individual_books(
    book_dict: Dict[str, Tuple[List[str], List[List[str]], Optional[List[float]]]],
    src_iso: str,
    trg_iso: str,
    predictions_detok_file_name: str,
    scorers: Set[str],
    config: Config,
    ref_projects: Set[str],
    draft_index: int,
    options: str,
):
    overall_sys: List[str] = []
    book_scores: List[PairScore] = []

    for book, book_tuple in book_dict.items():
        pair_sys = book_tuple[0]
        pair_refs = book_tuple[1]
        pair_confs = book_tuple[2]
        overall_sys.extend(pair_sys)
        book_scores.append(
            score_pair(
                pair_sys,
                pair_refs,
                book,
                src_iso,
                trg_iso,
                predictions_detok_file_name,
                pair_confs,
                scorers,
                config,
                ref_projects,
                draft_index,
                options=options,
            )
        )
    return book_scores


def process_individual_books(
    tokenizer: Tokenizer,
    pred_file_path: Path,
    ref_file_paths: List[Path],
    vref_file_path: Path,
    confidences: Optional[List[float]],
    select_rand_ref_line: bool,
    books: Dict[int, List[int]],
) -> Dict[str, Tuple[List[str], List[List[str]], Optional[List[float]]]]:
    # Output data structure
    book_dict: Dict[str, Tuple[List[str], List[List[str]], Optional[List[float]]]] = {}
    with ExitStack() as stack:
        # Get all references
        ref_files: List[TextIO] = []
        for ref_file_path in ref_file_paths:
            ref_files.append(stack.enter_context(ref_file_path.open("r", encoding="utf-8")))

        vref_file = stack.enter_context(vref_file_path.open("r", encoding="utf-8"))
        pred_file = stack.enter_context(pred_file_path.open("r", encoding="utf-8"))

        for line_index, lines in enumerate(zip(pred_file, vref_file, *ref_files)):
            # Get file lines
            pred_line = lines[0].strip()
            detok_pred = tokenizer.detokenize(pred_line)
            vref = lines[1].strip()
            # Get book
            if vref == "":
                continue
            vref = VerseRef.from_string(vref, ORIGINAL_VERSIFICATION)
            # Check if book in books
            if len(books) > 0 and vref.book_num not in books:
                continue
            # If book not in dictionary add the book
            if vref.book not in book_dict:
                book_dict[vref.book] = ([], [], None if confidences is None else [])
            book_pred, book_refs, book_conf = book_dict[vref.book]

            # Add detokenized prediction and confidence to nested dictionary
            book_pred.append(detok_pred)
            if confidences is not None and book_conf is not None:
                book_conf.append(confidences[line_index])
            # Check if random ref line selected or not
            if select_rand_ref_line:
                ref_lines: List[str] = [line.strip() for line in lines[2:] if len(line.strip()) > 0]
                ref_index = random.randint(0, len(ref_lines) - 1)
                ref_line = ref_lines[ref_index]
                if len(book_refs) == 0:
                    book_refs.append([])
                book_refs[0].append(ref_line)
            else:
                # For each reference text, add to book_refs
                for ref_index in range(len(ref_files)):
                    ref_line = lines[ref_index + 2].strip()
                    if len(book_refs) == ref_index:
                        book_refs.append([])
                    book_refs[ref_index].append(ref_line)
    return book_dict


def load_test_data(
    tokenizer: Tokenizer,
    vref_file_name: str,
    pred_file_name: str,
    confidence_file: Optional[TestConfidenceFile],
    ref_pattern: str,
    output_file_name: str,
    ref_projects: Set[str],
    config: Config,
    books: Dict[int, List[int]],
    by_book: bool,
) -> Tuple[
    List[str],
    List[List[str]],
    Optional[List[float]],
    Dict[str, Tuple[List[str], List[List[str]], Optional[List[float]]]],
]:
    sys: List[str] = []
    refs: List[List[str]] = []
    book_dict: Dict[str, Tuple[List[str], List[List[str]], Optional[List[float]]]] = {}
    pred_file_path = config.exp_dir / pred_file_name
    kept_line_indices: List[int] = []
    with ExitStack() as stack:
        pred_file = stack.enter_context(pred_file_path.open("r", encoding="utf-8"))
        out_file = stack.enter_context((config.exp_dir / output_file_name).open("w", encoding="utf-8"))

        ref_file_paths = list(config.exp_dir.glob(ref_pattern))
        select_rand_ref_line = False
        if len(ref_file_paths) > 1:
            if len(ref_projects) == 0:
                # no refs specified, so randomly select verses from all available train refs to build one ref
                select_rand_ref_line = True
                ref_file_paths = [p for p in ref_file_paths if config.is_train_project(p)]
            else:
                # use specified refs only
                ref_file_paths = [p for p in ref_file_paths if config.is_ref_project(ref_projects, p)]
        ref_files: List[TextIO] = []
        vref_file: Optional[TextIO] = None
        vref_file_path = config.exp_dir / vref_file_name
        if len(books) > 0 and vref_file_path.is_file():
            vref_file = stack.enter_context(vref_file_path.open("r", encoding="utf-8"))
        for ref_file_path in ref_file_paths:
            ref_files.append(stack.enter_context(ref_file_path.open("r", encoding="utf-8")))
        for line_index, lines in enumerate(zip(pred_file, *ref_files)):
            if vref_file is not None:
                vref_line = vref_file.readline().strip()
                if vref_line != "":
                    vref = VerseRef.from_string(vref_line, ORIGINAL_VERSIFICATION)
                    if vref.book_num not in books:
                        continue
            pred_line = lines[0].strip()
            detok_pred_line = tokenizer.detokenize(pred_line)
            sys.append(detok_pred_line)
            kept_line_indices.append(line_index)
            if select_rand_ref_line:
                ref_lines: List[str] = [line.strip() for line in lines[1:] if len(line.strip()) > 0]
                ref_index = random.randint(0, len(ref_lines) - 1)
                ref_line = ref_lines[ref_index]
                if len(refs) == 0:
                    refs.append([])
                refs[0].append(ref_line)
            else:
                for ref_index in range(len(ref_files)):
                    ref_line = lines[ref_index + 1].strip()
                    if len(refs) == ref_index:
                        refs.append([])
                    refs[ref_index].append(ref_line)
            out_file.write(detok_pred_line + "\n")
        all_confidences = None if confidence_file is None else confidence_file.get_sequence_confidences()
        if by_book:
            book_dict = process_individual_books(
                tokenizer,
                pred_file_path,
                ref_file_paths,
                vref_file_path,
                all_confidences,
                select_rand_ref_line,
                books,
            )
    confidences = None if all_confidences is None else [all_confidences[i] for i in kept_line_indices]
    return sys, refs, confidences, book_dict


def test_checkpoint(
    config: Config,
    model: NMTModel,
    tokenizer: Tokenizer,
    force_infer: bool,
    by_book: bool,
    ref_projects: Set[str],
    checkpoint_type: CheckpointType,
    step: int,
    scorers: Set[str],
    books: Dict[int, List[int]],
    produce_multiple_translations: bool = False,
    save_confidences: bool = False,
    predictions_posteditor: Optional[PredictionsPosteditor] = None,
) -> List[PairScore]:
    config.set_seed()
    vref_file_names: List[str] = []
    source_file_names: List[str] = []
    translation_file_names: List[str] = []
    refs_patterns: List[str] = []
    translation_detok_file_names: List[str] = []
    translation_conf_file_names: List[str] = []
    step_token = "avg" if step == -1 else str(step)
    suffix_str = "_".join(map(lambda n: book_number_to_id(n), sorted(books.keys())))
    if len(suffix_str) > 0:
        suffix_str += "-"
    suffix_str += step_token

    features_file_name = "test.src.txt"
    if (config.exp_dir / features_file_name).is_file():
        # all test data is stored in a single file
        vref_file_names.append("test.vref.txt")
        source_file_names.append(features_file_name)
        translation_file_names.append(f"{TEST_TRG_PREDICTIONS_PREFIX}.txt.{suffix_str}")
        refs_patterns.append("test.trg.detok*.txt")
        translation_detok_file_names.append(f"{TEST_TRG_PREDICTIONS_PREFIX}.detok.txt.{suffix_str}")
        translation_conf_file_names.append(f"{TEST_TRG_PREDICTIONS_PREFIX}.txt.{suffix_str}{CONFIDENCE_SUFFIX}")
    else:
        # test data is split into separate files
        for src_iso in sorted(config.test_src_isos):
            for trg_iso in sorted(config.test_trg_isos):
                if src_iso == trg_iso:
                    continue
                prefix = f"test.{src_iso}.{trg_iso}"
                features_file_name = f"{prefix}.src.txt"
                if (config.exp_dir / features_file_name).is_file():
                    vref_file_names.append(f"{prefix}.vref.txt")
                    source_file_names.append(features_file_name)
                    translation_file_names.append(f"{prefix}.trg-predictions.txt.{suffix_str}")
                    refs_patterns.append(f"{prefix}.trg.detok*.txt")
                    translation_detok_file_names.append(f"{prefix}.trg-predictions.detok.txt.{suffix_str}")
                    translation_conf_file_names.append(f"{prefix}.trg-predictions.txt.{suffix_str}{CONFIDENCE_SUFFIX}")

    checkpoint_name = "averaged checkpoint" if step == -1 else f"checkpoint {step}"

    source_paths: List[Path] = []
    translation_paths: List[Path] = []
    for i in range(len(translation_file_names)):
        predictions_path = config.exp_dir / translation_file_names[i]
        if force_infer or not model.has_completed_translation(config.exp_dir / source_file_names[i], predictions_path):
            source_paths.append(config.exp_dir / source_file_names[i])
            translation_paths.append(predictions_path)
    if len(translation_paths) > 0:
        LOGGER.info(f"Inferencing {checkpoint_name}")
        model.translate_test_files(
            source_paths,
            translation_paths,
            produce_multiple_translations,
            save_confidences,
            step if checkpoint_type is CheckpointType.OTHER else checkpoint_type,
        )
    if not model.produces_translations():
        return []

    if produce_multiple_translations:
        num_drafts = model.get_num_drafts()
        vref_file_names = num_drafts * vref_file_names
        source_file_names = num_drafts * source_file_names
        translation_file_names = [
            str(Path(file_name).with_suffix(f".{draft_index}{Path(file_name).suffix}"))
            for draft_index in range(1, num_drafts + 1)
            for file_name in translation_file_names
        ]
        translation_conf_file_names = [
            str(Path(file_name).with_suffix(f"{Path(file_name).suffix}{CONFIDENCE_SUFFIX}"))
            for file_name in translation_file_names
        ]
        refs_patterns = num_drafts * refs_patterns
        translation_detok_file_names = [
            str(Path(file_name).with_suffix(f".{draft_index}{Path(file_name).suffix}"))
            for draft_index in range(1, num_drafts + 1)
            for file_name in translation_detok_file_names
        ]
        draft_indices = num_drafts * list(range(1, num_drafts + 1))
    else:
        draft_indices = len(source_file_names) * [1]

    confidence_files: List[Optional[TestConfidenceFile]] = [None] * len(translation_conf_file_names)
    if "confidence" in scorers:
        confidence_files = [TestConfidenceFile(config.exp_dir / name) for name in translation_conf_file_names]
        if not any(confidence_file.exists() for confidence_file in confidence_files):
            raise FileNotFoundError(
                f"Cannot use confidence as a scorer because no confidences files were found for {checkpoint_name}. "
                "Include the --save-confidences option, and --force-infer if the predictions already exist. "
                "Confidences are only calculated for drafts that are translated with beam search."
            )
        for i, confidence_file in enumerate(confidence_files):
            if not confidence_file.exists():
                LOGGER.warning(
                    f"Not scoring confidence for {translation_file_names[i]}, because it has no confidences file. "
                    "This is expected for drafts that were not translated with beam search."
                )
                confidence_files[i] = None

    pair_isos: List[Tuple[str, str]] = []
    for features_file_name in source_file_names:
        if features_file_name == "test.src.txt":
            pair_isos.append((config.default_test_src_iso, config.default_test_trg_iso))
        else:
            parts = features_file_name.split(".")
            pair_isos.append((parts[1], parts[2]))

    num_raw_files = len(translation_file_names)
    options_labels = [""] * num_raw_files
    scoring_tokenizers: List[Tokenizer] = [tokenizer] * num_raw_files
    if predictions_posteditor is not None:
        LOGGER.info(f"Post-editing {checkpoint_name}")
        random_state = random.getstate()
        try:
            predictions_posteditor.postedit(translation_file_names, vref_file_names, pair_isos, books, force_infer)
        except MissingApiKeyError as error:
            LOGGER.warning(f"Skipping post-editing: {error}")
        else:
            # The raw drafts must be scored against the same randomly chosen references with or without postediting
            random.setstate(random_state)
            vref_file_names *= 2
            source_file_names *= 2
            refs_patterns *= 2
            draft_indices *= 2
            pair_isos *= 2
            translation_file_names += [predictions_posteditor.postedited_file_name(n) for n in translation_file_names]
            translation_detok_file_names += [
                predictions_posteditor.postedited_file_name(n) for n in translation_detok_file_names
            ]
            confidence_files += [None] * num_raw_files
            options_labels += [predictions_posteditor.options_label()] * num_raw_files
            # Postedited predictions are plain text, where raw predictions can be tokenized
            scoring_tokenizers += [NullTokenizer()] * num_raw_files

    LOGGER.info(f"Scoring {checkpoint_name}")
    scores: List[PairScore] = []
    overall_sys_by_options: Dict[str, List[str]] = {}
    overall_refs_by_options: Dict[str, List[List[str]]] = {}
    random_states: List[tuple] = []
    for file_index, (
        vref_file_name,
        features_file_name,
        predictions_file_name,
        refs_pattern,
        predictions_detok_file_name,
        confidence_file,
        draft_index,
        (src_iso, trg_iso),
        options,
        scoring_tokenizer,
    ) in enumerate(
        zip(
            vref_file_names,
            source_file_names,
            translation_file_names,
            refs_patterns,
            translation_detok_file_names,
            confidence_files,
            draft_indices,
            pair_isos,
            options_labels,
            scoring_tokenizers,
        )
    ):
        # A postedited draft must be scored against the same randomly chosen references as its raw draft
        if file_index < num_raw_files:
            random_states.append(random.getstate())
        else:
            random.setstate(random_states[file_index - num_raw_files])
        split_by_pair = features_file_name != "test.src.txt"

        linregress_file_name = get_linregress_file_name(
            step_token, split_by_pair, src_iso, trg_iso, produce_multiple_translations, draft_index
        )

        pair_sys, pair_refs, pair_confs, book_dict = load_test_data(
            scoring_tokenizer,
            vref_file_name,
            predictions_file_name,
            confidence_file,
            refs_pattern,
            predictions_detok_file_name,
            ref_projects,
            config,
            books,
            by_book,
        )

        overall_sys = overall_sys_by_options.setdefault(options, [])
        overall_refs = overall_refs_by_options.setdefault(options, [])
        start_index = len(overall_sys)
        overall_sys.extend(pair_sys)
        for i, ref in enumerate(pair_refs):
            if i == len(overall_refs):
                overall_refs.append([""] * start_index)
            overall_refs[i].extend(ref)
        # ensure that all refs are the same length as the sys
        for overall_ref in filter(lambda r: len(r) < len(overall_sys), overall_refs):
            overall_ref.extend([""] * (len(overall_sys) - len(overall_ref)))

        scores.append(
            score_pair(
                pair_sys,
                pair_refs,
                "ALL",
                src_iso,
                trg_iso,
                predictions_detok_file_name,
                pair_confs,
                scorers,
                config,
                ref_projects,
                draft_index,
                linregress_file_name=linregress_file_name,
                options=options,
            )
        )

        if by_book:
            if len(book_dict) != 0:
                book_scores = score_individual_books(
                    book_dict,
                    src_iso,
                    trg_iso,
                    predictions_detok_file_name,
                    scorers,
                    config,
                    ref_projects,
                    draft_index,
                    options,
                )
                scores.extend(book_scores)
            else:
                LOGGER.error("Error: book_dict did not load correctly. Not scoring individual books.")
    if len(config.test_src_isos) > 1 or len(config.test_trg_isos) > 1:
        for options, overall_sys in overall_sys_by_options.items():
            bleu = sacrebleu.corpus_bleu(overall_sys, overall_refs_by_options[options], lowercase=True)
            scores.append(PairScore("ALL", "ALL", "ALL", bleu, len(overall_sys), ref_projects, options=options))

    scores_file_root = f"scores-{suffix_str}"
    if len(ref_projects) > 0:
        ref_projects_suffix = "_".join(sorted(ref_projects))
        scores_file_root += f"-{ref_projects_suffix}"
    with (config.exp_dir / f"{scores_file_root}.csv").open("w", encoding="utf-8") as scores_file:
        if len(scores) > 0:
            scores[0].writeHeader(scores_file)
        for results in scores:
            results.write(scores_file)
    return scores


def test(
    config: Config,
    checkpoint: Optional[str] = None,
    last: bool = False,
    avg: bool = False,
    best: bool = False,
    all_checkpoints: bool = False,
    force_infer: bool = False,
    scorers: Set[str] = set(),
    ref_projects: Set[str] = set(),
    books: List[str] = [],
    by_book: bool = False,
    produce_multiple_translations: bool = False,
    save_confidences: bool = False,
    clearml_queue: Optional[str] = None,
    model: Optional[NMTModel] = None,
    postedit_config: PosteditConfig = PosteditConfig({}),
    completion_client_factory: OpenRouterClientFactory = OpenRouterClientFactory(None),
):
    if not any(config.exp_dir.glob("test*.src.txt")):
        LOGGER.info("No test dataset.")
        return

    books_nums = get_chapters(books)

    if save_confidences and "confidence" not in scorers:
        scorers.add("confidence")
    elif not save_confidences and "confidence" in scorers:
        save_confidences = True
    if len(scorers) == 0:
        scorers.add("bleu")
    scorers.intersection_update(set(SUPPORTED_SCORERS))

    tokenizer = config.create_tokenizer()
    if model is None:
        model = config.create_model(clearml_queue=clearml_queue)
    if force_infer:
        model.discard_saved_inference()
    predictions_posteditor: Optional[PredictionsPosteditor] = None
    if postedit_config.is_posteditor_required():
        if PosteditExperimentData(config).is_supported():
            predictions_posteditor = PredictionsPosteditor(
                config, tokenizer, postedit_config, completion_client_factory
            )
        else:
            LOGGER.warning(
                "Skipping post-editing, which only supports experiments with one Scripture corpus pair, of one source "
                "project and one target project, and without mirror set, for now."
            )
    results: Dict[int, List[PairScore]] = {}
    step: int
    if checkpoint is not None:
        step = int(checkpoint)
        results[step] = test_checkpoint(
            config,
            model,
            tokenizer,
            force_infer,
            by_book,
            ref_projects,
            CheckpointType.OTHER,
            step,
            scorers,
            books_nums,
            produce_multiple_translations,
            save_confidences,
            predictions_posteditor,
        )

    if all_checkpoints:
        all_steps = find_all_checkpoints(config.model_dir)
        if len(all_steps) == 0:
            LOGGER.warning("No checkpoints found to test.")
        for step in all_steps:
            if step not in results:
                results[step] = test_checkpoint(
                    config,
                    model,
                    tokenizer,
                    force_infer,
                    by_book,
                    ref_projects,
                    CheckpointType.OTHER,
                    step,
                    scorers,
                    books_nums,
                    produce_multiple_translations,
                    save_confidences,
                    predictions_posteditor,
                )

    if avg:
        try:
            step = -1
            results[step] = test_checkpoint(
                config,
                model,
                tokenizer,
                force_infer,
                by_book,
                ref_projects,
                CheckpointType.AVERAGE,
                step,
                scorers,
                books_nums,
                produce_multiple_translations,
                save_confidences,
                predictions_posteditor,
            )
        except ValueError:
            LOGGER.warning("No average checkpoint available.")

    best_step = 0
    if best and config.has_best_checkpoint:
        _, best_step = model.get_checkpoint_path(CheckpointType.BEST)
        step = best_step
        if step not in results:
            results[step] = test_checkpoint(
                config,
                model,
                tokenizer,
                force_infer,
                by_book,
                ref_projects,
                CheckpointType.BEST,
                step,
                scorers,
                books_nums,
                produce_multiple_translations,
                save_confidences,
                predictions_posteditor,
            )

    if last or (not best and checkpoint is None and not avg and config.model_dir.exists()):
        _, step = model.get_checkpoint_path(CheckpointType.LAST)
        if step not in results:
            results[step] = test_checkpoint(
                config,
                model,
                tokenizer,
                force_infer,
                by_book,
                ref_projects,
                CheckpointType.LAST,
                step,
                scorers,
                books_nums,
                produce_multiple_translations,
                save_confidences,
                predictions_posteditor,
            )

    if not config.model_dir.exists():
        results[0] = test_checkpoint(
            config,
            model,
            tokenizer,
            force_infer,
            by_book,
            ref_projects,
            CheckpointType.OTHER,
            0,
            scorers,
            books_nums,
            produce_multiple_translations,
            save_confidences,
            predictions_posteditor,
        )

    if not model.produces_translations():
        return

    for step in sorted(results.keys()):
        num_refs = results[step][0].num_refs
        if num_refs == 0:
            num_refs = 1
        checkpoint_name: str
        if step == -1:
            checkpoint_name = "averaged checkpoint"
        elif step == best_step:
            checkpoint_name = f"best checkpoint {step}"
        else:
            checkpoint_name = f"checkpoint {step}"
        books_str = "ALL" if len(books_nums) == 0 else ", ".join(sorted(str(num) for num in books_nums.keys()))
        LOGGER.info(f"Test results for {checkpoint_name} ({num_refs} reference(s), books: {books_str})")
        header = "book,draft_index,options,src_iso,trg_iso,num_refs,references,sent_len"
        if len(results[step]) > 0:
            pair_score = results[step][0]
            header += (
                (
                    ",BLEU,BLEU_1gram_prec,BLEU_2gram_prec,BLEU_3gram_prec,BLEU_4gram_prec,BLEU_brevity_penalty,BLEU_total_sys_len,BLEU_total_ref_len"
                    if pair_score.bleu is not None
                    else ""
                )
                + ("," if len(pair_score.other_scores) > 0 else "")
                + ",".join(pair_score.other_scores.keys())
            )
        LOGGER.info(header)
        for score in results[step]:
            output = StringIO()
            score.write(output)
            output.seek(0)
            for line in output:
                LOGGER.info(line.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Tests an NMT model")
    parser.add_argument("experiment", help="Experiment name")
    parser.add_argument("--checkpoint", type=str, help="Test checkpoint")
    parser.add_argument("--last", default=False, action="store_true", help="Test last checkpoint")
    parser.add_argument("--best", default=False, action="store_true", help="Test best evaluated checkpoint")
    parser.add_argument("--avg", default=False, action="store_true", help="Test averaged checkpoint")
    parser.add_argument("--all-checkpoints", default=False, action="store_true", help="Test all saved checkpoints")
    parser.add_argument("--ref-projects", nargs="*", metavar="project", default=[], help="Reference projects")
    parser.add_argument(
        "--force-infer",
        default=False,
        action="store_true",
        help="Infer again even where predictions exist, without reusing any saved responses from previous runs",
    )
    parser.add_argument(
        "--scorers",
        nargs="*",
        metavar="scorer",
        choices=SUPPORTED_SCORERS,
        default=[],
        help=f"List of scorers - {SUPPORTED_SCORERS}",
    )
    parser.add_argument("--books", nargs="*", metavar="book", default=[], help="Books")
    parser.add_argument("--by-book", default=False, action="store_true", help="Score individual books")
    parser.add_argument(
        "--multiple-translations",
        default=False,
        action="store_true",
        help="Produce multiple translations of each verse.",
    )
    parser.add_argument(
        "--save-confidences",
        default=False,
        action="store_true",
        help="Generate file with verse confidences.",
    )
    parser.add_argument(
        "--passage-consistency",
        default=False,
        action="store_true",
        help="Also post-edit each draft with an LLM for consistency with neighbouring verses, and score it in the "
        + "same scores file. LLM settings are read from infer.posteditor in config.yml.",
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
    parser.add_argument(
        "--dry-run",
        default=False,
        action="store_true",
        help="For a remote LLM experiment, build every request and log the tokens and cost it would take, "
        + "without sending it, writing predictions or scoring.",
    )
    args = parser.parse_args()
    experiment = args.experiment
    environment = SilNlpEnv.create_standard_environment()

    if args.clearml_queue is not None:
        clearml = SILClearML(experiment, args.clearml_queue, tag=args.clearml_tag, environment=environment)
        experiment = clearml.name
    else:
        experiment = experiment.replace("\\", "/")

    get_git_revision_hash()

    if len(args.books) == 1:
        books = args.books[0].split(";")
    else:
        books = args.books

    config = load_config(experiment, environment)
    dry_run_model = config.create_dry_run_model() if args.dry_run else None

    test(
        config=config,
        checkpoint=args.checkpoint,
        last=args.last,
        best=args.best,
        avg=args.avg,
        all_checkpoints=args.all_checkpoints,
        ref_projects=set(args.ref_projects),
        force_infer=args.force_infer,
        scorers=set(s.lower() for s in args.scorers),
        books=books,
        by_book=args.by_book,
        produce_multiple_translations=args.multiple_translations,
        save_confidences=args.save_confidences,
        clearml_queue=args.clearml_queue,
        model=dry_run_model,
        postedit_config=PosteditConfig({"passage_consistency": args.passage_consistency}),
        completion_client_factory=OpenRouterClientFactory(os.environ.get("OPENROUTER_API_KEY")),
    )
    if dry_run_model is not None:
        dry_run_model.report_estimate()


if __name__ == "__main__":
    main()
