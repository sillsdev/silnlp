import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Set, Union

import yaml

from ..common.draft_options import DraftOptions
from ..common.environment import SilNlpEnv
from ..common.llm_request_log import LLMRequestLog, NullLLMRequestLog
from ..common.posteditor import OpenRouterClientFactory, PosteditConfig
from ..common.utils import get_git_revision_hash, show_attrs
from .clearml_connection import TAGS_LIST, SILClearML
from .config import Config, DryRunModel, NMTModel
from .test import SUPPORTED_SCORERS, test
from .translate import TranslationTask


@dataclass
class SILExperiment:
    name: str
    config: Config
    model: NMTModel
    environment: SilNlpEnv
    make_stats: bool = False
    force_align: bool = False
    mixed_precision: bool = True
    num_devices: int = 1
    clearml_queue: Optional[str] = None
    run_prep: bool = False
    run_train: bool = False
    run_test: bool = False
    run_translate: bool = False
    produce_multiple_translations: bool = False
    save_confidences: bool = False
    scorers: Optional[Set[str]] = None
    score_by_book: bool = False
    commit: Optional[str] = None
    clearml_tag: Optional[str] = None
    force_infer: bool = False
    test_all_checkpoints: bool = False
    test_passage_consistency: bool = False
    completion_client_factory: OpenRouterClientFactory = OpenRouterClientFactory(None)
    request_log: LLMRequestLog = NullLLMRequestLog()

    def __post_init__(self):
        self.rev_hash = get_git_revision_hash()
        self.config.set_seed()

        if self.scorers is None:
            self.scorers = set()

    def run(self):
        if self.run_prep:
            self.preprocess()
        if self.run_train:
            self.train()
        if self.run_test:
            self.test()
        if self.run_translate:
            self.translate()

    def preprocess(self):
        # Do some basic checks before starting the experiment
        exp_dir = Path(self.environment.get_mt_exp_dir(self.name))
        if not exp_dir.exists():
            raise RuntimeError(f"ERROR: Experiment folder {exp_dir} does not exist.")
        config_file = Path(exp_dir, "config.yml")
        if not config_file.exists():
            raise RuntimeError(f"ERROR: Config file does not exist in experiment folder {exp_dir}.")
        self.config.preprocess(self.make_stats, self.force_align)

    def train(self):
        self.model.save_effective_config(self.config.exp_dir / f"effective-config-{self.rev_hash}.yml")
        print(f"=== Training ({self.name}) ===")
        self.model.train()
        print("Training completed")

    def test(self):
        assert self.scorers is not None
        test(
            config=self.config,
            last=self.config.model_dir.exists(),
            best=self.config.model_dir.exists(),
            all_checkpoints=self.test_all_checkpoints,
            by_book=self.score_by_book,
            scorers=self.scorers,
            produce_multiple_translations=self.produce_multiple_translations,
            save_confidences=self.save_confidences,
            model=self.model,
            clearml_queue=self.clearml_queue,
            force_infer=self.force_infer,
            postedit_config=PosteditConfig({"passage_consistency": self.test_passage_consistency}),
            completion_client_factory=self.completion_client_factory,
            request_log=self.request_log,
        )

    def translate(self):
        with (self.config.exp_dir / "translate_config.yml").open("r", encoding="utf-8") as file:
            translate_configs = yaml.safe_load(file)

        if self.force_infer:
            self.model.discard_saved_inference()

        draft_options = DraftOptions.from_translate_config(translate_configs, self.environment)

        quality_estimation = translate_configs.get("quality_estimation", False)

        if quality_estimation:
            linregress_path = self.environment.get_mt_exp_dir(
                str(quality_estimation.get("linregress_file"))
                if isinstance(quality_estimation, dict) and quality_estimation.get("linregress_file")
                else str(self.config.exp_dir)
            )
        else:
            linregress_path = None
        if quality_estimation and not self.save_confidences:
            self.save_confidences = True

        for translate_config in translate_configs.get("translate", []):
            checkpoint: Union[str, int] = translate_config.get("checkpoint", "last") or "last"
            translator = TranslationTask(
                name=self.name,
                checkpoint=checkpoint,
                commit=self.commit,
                model=self.model,
                environment=self.environment,
                completion_client_factory=self.completion_client_factory,
                request_log=self.request_log,
            )

            if "tags" in translate_config and isinstance(translate_config["tags"], list):
                translate_config["tags"] = ",".join(translate_config["tags"])

            if len(translate_config.get("books", [])) > 0:
                if isinstance(translate_config["books"], list):
                    translate_config["books"] = ";".join(translate_config["books"])
                translator.translate_books(
                    translate_config["books"],
                    translate_config.get("src_project"),
                    translate_config.get("trg_project"),
                    translate_config.get("trg_iso"),
                    self.produce_multiple_translations,
                    self.save_confidences,
                    linregress_path,
                    draft_options,
                    translate_config.get("tags"),
                )
            elif translate_config.get("src"):
                translator.translate_files(
                    translate_config.get("src"),
                    translate_config.get("trg"),
                    translate_config.get("src_iso"),
                    translate_config.get("trg_iso"),
                    self.produce_multiple_translations,
                    self.save_confidences,
                    linregress_path,
                    draft_options,
                    translate_config.get("tags"),
                )
            else:
                raise RuntimeError("A Scripture book or file must be specified for translation.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run experiment - preprocess, train, and test")
    parser.add_argument("experiment", help="Experiment name")
    parser.add_argument("--stats", default=False, action="store_true", help="Compute tokenization statistics")
    parser.add_argument(
        "--force-align", default=False, action="store_true", help="Force recalculation of all alignment scores"
    )
    parser.add_argument("--disable-mixed-precision", default=False, action="store_true", help="Disable mixed precision")
    parser.add_argument("--num-devices", type=int, default=1, help="Number of devices to train on")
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
        "--save-checkpoints",
        default=False,
        action="store_true",
        help="Save checkpoints to bucket. Only used if running the train step.",
    )
    parser.add_argument("--preprocess", default=False, action="store_true", help="Run the preprocess step.")
    parser.add_argument("--train", default=False, action="store_true", help="Run the train step.")
    parser.add_argument("--test", default=False, action="store_true", help="Run the test step.")
    parser.add_argument(
        "--test-all-checkpoints",
        default=False,
        action="store_true",
        help="When running the test step, test all saved checkpoints instead of just the last/best checkpoint.",
    )
    parser.add_argument(
        "--test-passage-consistency",
        default=False,
        action="store_true",
        help="When running the test step, also post-edit each draft with an LLM for consistency with neighbouring "
        + "verses, and score it in the same scores file. LLM settings are read from infer.posteditor in config.yml.",
    )
    parser.add_argument("--translate", default=False, action="store_true", help="Create drafts.")
    parser.add_argument(
        "--multiple-translations",
        default=False,
        action="store_true",
        help="Produce multiple translations of each verse. "
        + 'These will be saved in separate files with suffixes like ".1.txt", ".2.txt", etc.',
    )
    parser.add_argument(
        "--save-confidences",
        default=False,
        action="store_true",
        help="Generate confidence files for test and/or translate step.",
    )
    parser.add_argument("--score-by-book", default=False, action="store_true", help="Score individual books")
    parser.add_argument(
        "--force-infer",
        default=False,
        action="store_true",
        help="Infer again even where test predictions exist, without reusing replies an earlier run saved",
    )
    parser.add_argument(
        "--dry-run",
        default=False,
        action="store_true",
        help="Only for remote LLM: run every step but instead of sending queries, "
        "estimate the number of tokens and cost",
    )
    parser.add_argument(
        "--save-prompts",
        default=False,
        action="store_true",
        help="Save every prompt sent to an LLM, with its response, in llm_prompts.txt in the experiment directory, "
        "replacing those of an earlier run. With --dry-run, save the prompts without sending them.",
    )
    parser.add_argument("--mt-dir", default=None, type=str, help="The machine translation directory.")
    parser.add_argument(
        "--debug",
        default=False,
        action="store_true",
        help="Show information about the environment variables and arguments.",
    )
    parser.add_argument(
        "--scorers",
        nargs="*",
        metavar="scorer",
        choices=SUPPORTED_SCORERS,
        default=[
            "bleu",
            "chrf3",
            "chrf3+",
            "chrf3++",
            "m-bleu",
            "m-chrf3",
            "m-chrf3+",
            "m-chrf3++",
        ],
        help=f"List of scorers - {SUPPORTED_SCORERS}",
    )

    args = parser.parse_args()

    if args.clearml_queue is not None and args.clearml_tag is None:
        parser.error("Missing ClearML tag. Add a tag using --clearml-tag. Possible tags: " + f"{TAGS_LIST}")

    if args.mt_dir is not None:
        environment = SilNlpEnv.create_environment_with_mt_dir(Path(args.mt_dir))
    else:
        environment = SilNlpEnv.create_standard_environment()

    if args.debug:
        show_attrs(cli_args=args, envs=environment)
        exit()

    if not (args.preprocess or args.train or args.test or args.translate):
        args.preprocess = True
        args.train = True
        args.test = True

    clearml = SILClearML(
        args.experiment,
        args.clearml_queue,
        commit=args.commit,
        tag=args.clearml_tag,
        environment=environment,
    )
    request_log = LLMRequestLog.create(clearml.config.exp_dir, args.save_prompts, args.dry_run)
    dry_run_model: Optional[DryRunModel] = None
    if args.dry_run:
        dry_run_model = clearml.config.create_dry_run_model(request_log=request_log)
        model: NMTModel = dry_run_model
    else:
        model = clearml.config.create_model(
            mixed_precision=not args.disable_mixed_precision,
            num_devices=args.num_devices,
            clearml_queue=args.clearml_queue,
            request_log=request_log,
        )

    exp = SILExperiment(
        name=clearml.name,
        config=clearml.config,
        model=model,
        environment=environment,
        make_stats=args.stats,
        force_align=args.force_align,
        mixed_precision=not args.disable_mixed_precision,
        num_devices=args.num_devices,
        clearml_queue=args.clearml_queue,
        clearml_tag=args.clearml_tag,
        commit=args.commit,
        run_prep=args.preprocess,
        run_train=args.train,
        run_test=args.test,
        run_translate=args.translate,
        produce_multiple_translations=args.multiple_translations,
        save_confidences=args.save_confidences,
        scorers=set(s.lower() for s in args.scorers),
        score_by_book=args.score_by_book,
        force_infer=args.force_infer,
        test_all_checkpoints=args.test_all_checkpoints,
        test_passage_consistency=args.test_passage_consistency,
        completion_client_factory=OpenRouterClientFactory(os.environ.get("OPENROUTER_API_KEY")),
        request_log=request_log,
    )

    if args.train and not args.save_checkpoints:
        environment.delete_path_on_exit(environment.get_mt_exp_dir(args.experiment) / "run")
    with request_log:
        exp.run()
    if dry_run_model is not None:
        dry_run_model.report_estimate()


if __name__ == "__main__":
    main()
