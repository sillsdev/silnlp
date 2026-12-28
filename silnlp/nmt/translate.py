import argparse
import logging
import os
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Generator, Iterable, List, Optional, Tuple, Union

from machine.corpora import UsfmFileTextCorpus, create_versification_ref_corpus, extract_scripture_corpus
from machine.scripture import book_number_to_id, get_chapters

from ..common.alignment_training_corpus import AlignmentTrainingCorpus
from ..common.draft_options import DraftOptions
from ..common.environment import SilNlpEnv
from ..common.llm_request_log import LLMRequestLog, NullLLMRequestLog
from ..common.paratext import book_file_name_digits, get_iso
from ..common.context_verses import TrainingCorpus
from ..common.posteditor import DraftPosteditor, MissingApiKeyError, OpenRouterClientFactory, PosteditorFactory
from ..common.translation_data_structures import SentenceTranslationGroup
from ..common.translator import CONFIDENCE_SUFFIX, Translator
from ..common.utils import get_git_revision_hash, show_attrs
from .clearml_connection import TAGS_LIST, SILClearML
from .config import CheckpointType, Config, DryRunModel, NMTModel
from .postedit_experiment_data import PosteditExperimentData
from .quality_estimation import estimate_quality

LOGGER = logging.getLogger((__package__ or "") + ".translate")


def export_vref_for_output(output_path: Path, produce_multiple_translations: bool, num_drafts: int = 1) -> None:
    if produce_multiple_translations:
        for i in range(1, num_drafts + 1):
            draft_path = output_path.with_suffix(f".{i}{output_path.suffix}")
            if draft_path.exists():
                vref_path = draft_path.with_suffix(".txt")
                convert_usfm_to_vref(draft_path, vref_path)
    elif output_path.exists():
        vref_path = output_path.with_suffix(".txt")
        convert_usfm_to_vref(output_path, vref_path)


def convert_usfm_to_vref(usfm_path: Path, vref_path: Path) -> None:
    corpus = UsfmFileTextCorpus(usfm_path.parent, file_pattern=usfm_path.name)
    ref_corpus = create_versification_ref_corpus()

    tmp_vref_path = vref_path.with_suffix(vref_path.suffix + ".tmp")
    try:
        with (
            tmp_vref_path.open("w", encoding="utf-8", newline="\n") as output_stream,
            extract_scripture_corpus(corpus, ref_corpus) as output,
        ):
            for line, _, _ in output:
                output_stream.write(line + "\n")
        os.replace(tmp_vref_path, vref_path)
    except Exception:
        try:
            tmp_vref_path.unlink()
        except FileNotFoundError:
            pass
        raise


class NMTTranslator(Translator):
    def __init__(
        self,
        model: NMTModel,
        checkpoint: Union[CheckpointType, str, int],
        environment: SilNlpEnv,
        request_log: Optional[LLMRequestLog] = None,
    ) -> None:
        """`request_log` is closed with the translator, so the log of a larger run is not passed here."""
        self._model: NMTModel = model
        self._checkpoint = checkpoint
        self._request_log = request_log if request_log is not None else NullLLMRequestLog()
        super().__init__(environment)

    def translate(
        self,
        sentences: Iterable[str],
        src_iso: str,
        trg_iso: str,
        produce_multiple_translations: bool = False,
    ) -> Generator[SentenceTranslationGroup, None, None]:
        yield from self._model.translate(sentences, src_iso, trg_iso, produce_multiple_translations, self._checkpoint)

    def produces_translations(self) -> bool:
        return self._model.produces_translations()

    def __exit__(
        self, exc_type, exc_value, traceback  # pyright: ignore[reportUnknownParameterType, reportMissingParameterType]
    ) -> None:
        self._model.clear_cache()
        self._request_log.__exit__(exc_type, exc_value, traceback)


class DryRunTranslator(NMTTranslator):
    """Logs the estimate once its translating is done, for a task that ran its own dry run."""

    def __init__(
        self,
        model: DryRunModel,
        checkpoint: Union[CheckpointType, str, int],
        environment: SilNlpEnv,
        request_log: Optional[LLMRequestLog] = None,
    ) -> None:
        super().__init__(model, checkpoint, environment, request_log)
        self._dry_run_model = model

    def __exit__(
        self, exc_type, exc_value, traceback  # pyright: ignore[reportUnknownParameterType, reportMissingParameterType]
    ) -> None:
        super().__exit__(exc_type, exc_value, traceback)
        # A failed run's partial estimate would understate what the whole run would take.
        if exc_type is None:
            self._dry_run_model.report_estimate()


@dataclass
class TranslationTask:
    name: str
    checkpoint: Union[str, int] = "last"
    clearml_queue: Optional[str] = None
    commit: Optional[str] = None
    clearml_tag: Optional[str] = None
    model: Optional[NMTModel] = None
    environment: SilNlpEnv = SilNlpEnv.create_standard_environment()
    dry_run: bool = False
    completion_client_factory: OpenRouterClientFactory = OpenRouterClientFactory(None)
    save_prompts: bool = False
    # The log of the larger run that a model passed in belongs to
    request_log: LLMRequestLog = NullLLMRequestLog()

    def translate_books(
        self,
        books: str,
        src_project: Optional[str],
        trg_project: Optional[str],
        trg_iso: Optional[str],
        produce_multiple_translations: bool = False,
        save_confidences: bool = False,
        linregress_path: Optional[Path] = None,
        draft_options: Optional[DraftOptions] = None,
        tags: Optional[List[str]] = None,
        vref: bool = False,
    ) -> None:
        book_nums = get_chapters(books)
        translator, config, step_str, request_log = self._init_translation_task(
            experiment_suffix=f"_{self.checkpoint}_{[book_number_to_id(book) for book in book_nums.keys()]}"
        )
        confidence_files: List[Path] = []
        with translator, ExitStack() as stack:
            if src_project is None:
                if len(config.src_projects) != 1:
                    raise RuntimeError("A source project must be specified.")
                src_project = next(iter(config.src_projects))

            src_project_dir = self.environment.get_paratext_project_dir(src_project)
            if not src_project_dir.is_dir():
                raise FileNotFoundError(f"Source project {src_project} not found in projects folder {src_project_dir}")

            if any(len(book_nums[book]) > 0 for book in book_nums) and trg_project is not None:

                trg_project_dir = self.environment.get_paratext_project_dir(trg_project)
                if not trg_project_dir.is_dir():
                    raise FileNotFoundError(
                        f"Target project {trg_project} not found in projects folder {trg_project_dir}"
                    )
            else:
                trg_project = None

            if trg_iso is None:
                trg_iso = config.default_test_trg_iso
                if trg_iso == "" and len(config.trg_isos) > 0:
                    trg_iso = next(iter(config.trg_isos))
            if trg_iso == "":
                LOGGER.warning("No language code was set for the target language")

            output_dir = config.exp_dir / "infer" / step_str / src_project
            if not config.model_dir.exists():
                output_dir = config.exp_dir / "infer" / "base" / src_project
            if trg_project is not None:
                output_dir = output_dir / trg_project
            if translator.produces_translations():
                output_dir.mkdir(exist_ok=True, parents=True)

            alignment_training_corpus = AlignmentTrainingCorpus(
                config.exp_dir / config.train_src_detok_filename(), config.exp_dir / config.train_trg_detok_filename()
            )
            posteditor = self._create_posteditor(
                stack,
                config,
                translator,
                request_log,
                draft_options,
                get_iso(src_project_dir),
                trg_iso,
            )

            translation_failed: List[str] = []
            for book_num, chapters in book_nums.items():
                book = book_number_to_id(book_num)
                try:
                    LOGGER.info(f"Translating {book} ...")
                    output_path = output_dir / f"{book_file_name_digits(book_num)}{book}.SFM"
                    translator.translate_book(
                        src_project,
                        book,
                        output_path,
                        trg_iso,
                        alignment_training_corpus,
                        produce_multiple_translations,
                        save_confidences,
                        chapters if chapters else None,
                        trg_project,
                        draft_options,
                        config.corpus_pairs,
                        tags,
                        posteditor,
                    )
                    if vref and translator.produces_translations():
                        num_drafts = config.infer.get("num_drafts", 1)
                        export_vref_for_output(output_path, produce_multiple_translations, num_drafts)
                    if save_confidences:
                        confidence_files.extend(output_path.parent.glob(f"{output_path.stem}*{CONFIDENCE_SUFFIX}"))
                except Exception:
                    translation_failed.append(book)
                    LOGGER.exception(f"Was not able to translate {book}.")

            if len(translation_failed) > 0:
                raise RuntimeError(f"Some books failed to translate: {' '.join(translation_failed)}")

        if linregress_path is not None and translator.produces_translations():
            LOGGER.info("Running quality estimation...")
            estimate_quality(linregress_path, confidence_files)
            LOGGER.info("Quality estimation completed.")

    def translate_files(
        self,
        src: str,
        trg: Optional[str],
        src_iso: Optional[str],
        trg_iso: Optional[str],
        produce_multiple_translations: bool = False,
        save_confidences: bool = False,
        linregress_path: Optional[Path] = None,
        draft_options: Optional[DraftOptions] = None,
        tags: Optional[List[str]] = None,
        vref: bool = False,
    ) -> None:
        translator, config, step_str, request_log = self._init_translation_task(
            experiment_suffix=f"_{self.checkpoint}_{os.path.basename(src)}"
        )
        confidence_files: List[Path] = []
        with translator, ExitStack() as stack:
            if src_iso is None:
                src_iso = config.default_test_src_iso
                if src_iso == "" and len(config.src_isos) > 0:
                    src_iso = next(iter(config.src_isos))
            if src_iso == "":
                LOGGER.warning("No language code was set for the source language")
            if trg_iso is None:
                trg_iso = config.default_test_trg_iso
                if trg_iso == "" and len(config.trg_isos) > 0:
                    trg_iso = next(iter(config.trg_isos))
            if trg_iso == "":
                LOGGER.warning("No language code was set for the target language")

            src_path = Path(self.environment.mt_experiments_dir / self.name / src)
            if not src_path.exists():
                raise FileNotFoundError(f"Cannot find source: {src} in {self.name}")

            if trg is not None:
                trg_path = Path(self.environment.mt_experiments_dir / self.name / trg)
            else:
                trg_path = config.exp_dir / "infer" / step_str
                if not config.model_dir.exists():
                    trg_path = config.exp_dir / "infer" / "base"
                if translator.produces_translations():
                    trg_path.mkdir(exist_ok=True, parents=True)

            if src_path.is_file():
                src_file_paths = [src_path]
            else:
                src_file_paths = list(p for p in src_path.rglob("*.*") if p.is_file())

            alignment_training_corpus = AlignmentTrainingCorpus(
                config.exp_dir / config.train_src_detok_filename(), config.exp_dir / config.train_trg_detok_filename()
            )
            posteditor: Optional[DraftPosteditor] = None
            is_posteditor_created = False
            for src_file_path in src_file_paths:
                if trg_path.is_dir():
                    if src_path.is_file():
                        trg_file_path = trg_path / src_file_path.name
                        src_name = src_file_path.name
                    else:
                        relative_path = src_file_path.relative_to(src_path)
                        trg_file_path = trg_path / relative_path
                        if translator.produces_translations():
                            trg_file_path.parent.mkdir(exist_ok=True, parents=True)
                        src_name = str(relative_path)
                else:
                    if translator.produces_translations():
                        trg_path.parent.mkdir(parents=True, exist_ok=True)
                    trg_file_path = trg_path
                    src_name = src_file_path.name

                ext = src_file_path.suffix.lower()
                LOGGER.info(f"Translating {src_name}")
                if ext == ".txt":
                    translator.translate_text(
                        src_file_path,
                        trg_file_path,
                        src_iso,
                        trg_iso,
                        produce_multiple_translations,
                        save_confidences,
                        tags=tags,
                    )
                elif ext == ".docx":
                    translator.translate_docx(
                        src_file_path, trg_file_path, src_iso, trg_iso, produce_multiple_translations, tags
                    )
                elif ext == ".usfm" or ext == ".sfm":
                    # Only USFM files are post-edited, so no posteditor is created unless one is translated
                    if not is_posteditor_created:
                        posteditor = self._create_posteditor(
                            stack,
                            config,
                            translator,
                            request_log,
                            draft_options,
                            src_iso,
                            trg_iso,
                        )
                        is_posteditor_created = True
                    translator.translate_usfm(
                        src_file_path,
                        trg_file_path,
                        src_iso,
                        trg_iso,
                        alignment_training_corpus=alignment_training_corpus,
                        produce_multiple_translations=produce_multiple_translations,
                        save_confidences=save_confidences,
                        draft_options=draft_options,
                        training_corpus_pairs=config.corpus_pairs,
                        tags=tags,
                        posteditor=posteditor,
                    )
                    if vref and translator.produces_translations():
                        num_drafts = config.infer.get("num_drafts", 1)
                        export_vref_for_output(trg_file_path, produce_multiple_translations, num_drafts)

                if save_confidences:
                    confidence_files.extend(trg_file_path.parent.glob(f"{trg_file_path.stem}*{CONFIDENCE_SUFFIX}"))

        if linregress_path is not None and translator.produces_translations():
            LOGGER.info("Running quality estimation...")
            estimate_quality(linregress_path, confidence_files)
            LOGGER.info("Quality estimation completed.")

    def _create_posteditor(
        self,
        stack: ExitStack,
        config: Config,
        translator: Translator,
        request_log: LLMRequestLog,
        draft_options: Optional[DraftOptions],
        src_iso: str,
        trg_iso: str,
    ) -> Optional[DraftPosteditor]:
        if (
            draft_options is None
            or not draft_options.is_posteditor_required()
            or not translator.produces_translations()
        ):
            return None
        posteditor_factory = PosteditorFactory(
            config.infer.get("posteditor") or {}, self.completion_client_factory, request_log
        )
        training_corpus = TrainingCorpus(PosteditExperimentData(config).load_training_rows())
        try:
            # Only the text being translated supplies the verses around a verse, as other source text may differ
            return stack.enter_context(posteditor_factory.create_posteditor(src_iso, trg_iso, training_corpus, []))
        except MissingApiKeyError as error:
            LOGGER.warning(f"Skipping post-editing: {error}")
            return None

    def _init_translation_task(self, experiment_suffix: str) -> Tuple[Translator, Config, str, LLMRequestLog]:
        clearml = SILClearML(
            self.name,
            self.clearml_queue,
            project_suffix="_infer",
            experiment_suffix=experiment_suffix,
            commit=self.commit,
            tag=self.clearml_tag,
            environment=self.environment,
        )
        self.name = clearml.name

        clearml.config.set_seed()

        # A model passed in belongs to a larger run, which reports any estimate and closes its log itself.
        if self.model is not None:
            model = self.model
            request_log = self.request_log
            translator = NMTTranslator(model, self.checkpoint, self.environment)
        elif self.dry_run:
            request_log = LLMRequestLog.create(clearml.config.exp_dir, self.save_prompts, self.dry_run)
            dry_run_model = clearml.config.create_dry_run_model(request_log=request_log)
            model = dry_run_model
            translator = DryRunTranslator(dry_run_model, self.checkpoint, self.environment, request_log)
        else:
            request_log = LLMRequestLog.create(clearml.config.exp_dir, self.save_prompts, self.dry_run)
            model = clearml.config.create_model(request_log=request_log)
            translator = NMTTranslator(model, self.checkpoint, self.environment, request_log)
        if clearml.config.model_dir.exists():
            _, step = model.get_checkpoint_path(self.checkpoint)
            step_str = "avg" if step == -1 else str(step)
        else:
            step_str = "last"
        return translator, clearml.config, step_str, request_log


def main() -> None:
    parser = argparse.ArgumentParser(description="Translates text using an NMT model")
    parser.add_argument("experiment", help="Experiment name")
    parser.add_argument("--checkpoint", type=str, help="Checkpoint to use (last, best, avg, or checkpoint #)")
    parser.add_argument(
        "--src",
        default=None,
        type=str,
        help="Source file name, must be in the experiment directory",
    )
    parser.add_argument(
        "--trg",
        default=None,
        type=str,
        help="Target file name, must relative to the experiment directory",
    )
    parser.add_argument("--src-project", default=None, type=str, help="The source project to translate")
    parser.add_argument(
        "--trg-project",
        default=None,
        type=str,
        help="The target project to use as the output for chapters that aren't translated",
    )
    parser.add_argument(
        "--books",
        metavar="books",
        nargs="+",
        default=[],
        help="The books to translate; e.g., 'NT', 'OT', 'GEN,EXO', can also select chapters; e.g., 'MAT-REV;-LUK10-30', 'MAT1,2,3,5-11'",
    )
    parser.add_argument("--src-iso", default=None, type=str, help="The source language (iso code) to translate from")
    parser.add_argument("--trg-iso", default=None, type=str, help="The target language (iso code) to translate to")
    parser.add_argument(
        "--multiple-translations",
        default=False,
        action="store_true",
        help='Produce multiple translations of each verse. These will be saved in separate files with suffixes like ".1.txt", ".2.txt", etc.',
    )
    parser.add_argument(
        "--save-confidences",
        default=False,
        action="store_true",
        help="Generate files for verse, chapter, and book confidences if translating from .usfm or .sfm files.",
    )
    parser.add_argument(
        "--paragraph-behavior",
        default="end",
        help="Behavior of paragraph markers for files in USFM format, possible values are 'end', 'place', and 'strip'",
    )
    parser.add_argument(
        "--include-style-markers",
        default=False,
        action="store_true",
        help="For files in USFM format, attempt to place style markers in translated verses based on the source project's markers",
    )
    parser.add_argument(
        "--include-embeds",
        default=False,
        action="store_true",
        help="For files in USFM format, carry over embeds from the source project to the output without translating them",
    )
    parser.add_argument(
        "--include-inline-elements",
        default=False,
        action="store_true",
        help="Deprecated argument, equivalent to --include-embeds",
    )
    parser.add_argument(
        "--preserve-usfm-markers",
        default=False,
        action="store_true",
        help="Deprecated argument, equivalent to --include-paragraph-markers AND --include-style-markers",
    )
    parser.add_argument(
        "--include-paragraph-markers",
        default=False,
        action="store_true",
        help="For files in USFM format, attempt to place paragraph markers in translated verses based on the source project's markers",
    )
    parser.add_argument(
        "--denormalize-quotation-marks",
        default=False,
        action="store_true",
        help="For files in USFM format, attempt to change the draft's quotation marks to match the target project's quote convention",
    )
    parser.add_argument(
        "--target-quote-convention",
        default="detect",
        type=str,
        help="The quote convention for the target project. If not specified, it will be detected automatically.",
    )
    parser.add_argument(
        "--passage-consistency",
        default=False,
        action="store_true",
        help="For files in USFM format, post-edit the draft with an LLM for consistency with neighbouring verses "
        + "('-c' in the file name). LLM settings are read from infer.posteditor in config.yml.",
    )
    parser.add_argument(
        "--vref",
        default=False,
        action="store_true",
        help="Export the translated document in VREF format (original versification) in addition to USFM.",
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
        "--commit", type=str, default=None, help="The silnlp git commit id with which to run a remote job"
    )
    parser.add_argument(
        "--quality-estimation",
        default=False,
        action="store_true",
        help="Run quality estimation after translation completes. Requires --save-confidences.",
    )
    parser.add_argument(
        "--linregress-file",
        type=str,
        default=None,
        help="A linregress.*.json file relative to MT/experiments containing the confidence-to-chrF3 line of best "
        + "fit coefficients produced by the test step, e.g., `project_folder/exp_folder/linregress.5000.json` (or "
        + "`linregress.eng.fra.5000.json` for an experiment with multiple language pairs). "
        + "If not provided, the experiment directory will be searched for a linregress.*.json file.",
    )
    parser.add_argument(
        "--dry-run",
        default=False,
        action="store_true",
        help="For a remote LLM experiment, build every request and log the tokens and cost it would take, "
        + "without sending it or writing any translations.",
    )
    parser.add_argument(
        "--save-prompts",
        default=False,
        action="store_true",
        help="Save every prompt sent to an LLM, with its response, in llm_prompts.txt in the experiment directory, "
        + "replacing those of an earlier run. With --dry-run, save the prompts without sending them.",
    )
    parser.add_argument(
        "--debug",
        default=False,
        action="store_true",
        help="Show information about the environment variables and arguments.",
    )

    args = parser.parse_args()
    environment = SilNlpEnv.create_standard_environment()

    if args.clearml_queue is not None and args.clearml_tag is None:
        parser.error("Missing ClearML tag. Add a tag using --clearml-tag. Possible tags: " + f"{TAGS_LIST}")

    if args.quality_estimation:
        if not args.save_confidences:
            args.save_confidences = True

        if args.linregress_file is None:
            linregress_path = environment.get_mt_exp_dir(args.experiment)
        else:
            linregress_path = environment.get_mt_exp_dir(args.linregress_file)
            if not linregress_path.exists():
                parser.error(f"The linear regression path {linregress_path} does not exist.")
    else:
        linregress_path = None

    get_git_revision_hash()

    checkpoint: str = args.checkpoint or "last"
    translator = TranslationTask(
        name=args.experiment,
        checkpoint=checkpoint,
        clearml_queue=args.clearml_queue,
        commit=args.commit,
        clearml_tag=args.clearml_tag,
        environment=environment,
        dry_run=args.dry_run,
        completion_client_factory=OpenRouterClientFactory(os.environ.get("OPENROUTER_API_KEY")),
        save_prompts=args.save_prompts,
    )

    draft_options = DraftOptions([vars(args)], environment)

    if len(args.books) > 0:
        if args.debug:
            show_attrs(
                cli_args=args,
                envs=environment,
                actions=[f"Will attempt to translate books {args.books} into {args.trg_iso}"],
            )
            exit()
        translator.translate_books(
            ";".join(args.books),
            args.src_project,
            args.trg_project,
            args.trg_iso,
            args.multiple_translations,
            args.save_confidences,
            linregress_path,
            draft_options,
            vref=args.vref,
        )
    elif args.src is not None:
        if args.debug:
            show_attrs(
                cli_args=args,
                envs=environment,
                actions=[f"Will attempt to translate {args.src} from {args.src_iso} into {args.trg_iso}."],
            )
            exit()
        translator.translate_files(
            args.src,
            args.trg,
            args.src_iso,
            args.trg_iso,
            args.multiple_translations,
            args.save_confidences,
            linregress_path,
            draft_options,
            vref=args.vref,
        )
    else:
        raise RuntimeError("A Scripture book or file must be specified.")


if __name__ == "__main__":
    main()
