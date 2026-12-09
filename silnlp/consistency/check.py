import argparse
import logging
from dataclasses import dataclass
from itertools import product, repeat
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

from machine.scripture import ORIGINAL_VERSIFICATION, VerseRef, get_chapters
from tqdm import tqdm

from ..common.corpus import load_corpus
from ..common.environment import SilNlpEnv
from ..common.utils import Side
from ..nmt.clearml_connection import TAGS_LIST, SILClearML
from ..nmt.config import Config
from ..nmt.config_utils import load_config
from ..nmt.corpora import DataFile, DataFileMapping
from ..nmt.tokenizer import Tokenizer
from .translation_scorer import PriorAdjustedScorer, ScoringRequest, TokenScorer
from .alignment import VerseAligner
from .alignment_analysis import AlignmentAnalysis
from .baseline import IndicatorBaselineLoader
from .key_terms import TermList
from .pericopes import Pericopes
from .report import BaselineComparison, ConsistencyReportFactory
from .reverse import ReverseScoring
from .scored_verse import ScoredVerse
from .scoring_model import ScoringModel
from .verse_segments import VerseSegment, VerseSegmenter

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SupplementaryAnalyses:
    reverse_scoring: Optional[ReverseScoring] = None
    alignment: Optional[AlignmentAnalysis] = None


class ConsistencyCheck:
    """Scores each target text of an experiment's training data against all of the sources it was trained with."""

    def __init__(
        self,
        config: Config,
        scorer: TokenScorer,
        environment: SilNlpEnv,
        chapters: Dict[int, List[int]],
        report_factory: ConsistencyReportFactory,
        replacement_target: Optional[DataFile] = None,
        analyses: SupplementaryAnalyses = SupplementaryAnalyses(),
    ) -> None:
        self._config = config
        self._scorer = scorer
        self._environment = environment
        self._chapters = chapters
        self._report_factory = report_factory
        self._replacement_target = replacement_target
        self._analyses = analyses

    def run(self) -> None:
        tokenizer = self._config.create_tokenizer()
        vref_path = self._environment.assets_dir / "vref.txt"
        vrefs = [VerseRef.from_string(line, ORIGINAL_VERSIFICATION) for line in self._read_lines(vref_path)]
        for target_file, source_files in self._parallel_texts():
            LOGGER.info(f"Checking the consistency of {target_file.path.stem}")
            segments = VerseSegmenter(vrefs).segment(
                self._read_lines(target_file.path),
                {source.path.stem: self._read_lines(source.path) for source in source_files},
            )
            segments = [segment for segment in segments if self._is_included(segment)]
            source_isos = {source.path.stem: source.iso for source in source_files}
            requests = (self._create_request(tokenizer, segment, source_isos, target_file.iso) for segment in segments)
            reverse_scoring = self._analyses.reverse_scoring
            reverse_scores = (
                reverse_scoring.score(segments, source_isos, target_file.iso)
                if reverse_scoring is not None
                else repeat(None)
            )
            alignment = None
            if self._analyses.alignment is not None:
                LOGGER.info("Aligning the verses for the alignment indicators")
                terms = TermList.load(self._environment, target_file.iso, target_file.project)
                alignment = self._analyses.alignment.analyse(segments, terms)
            verses = [
                ScoredVerse(
                    segment,
                    token_scores,
                    next(reverse_scores),
                    alignment.indicators_for(index) if alignment is not None else None,
                )
                for index, (segment, token_scores) in enumerate(
                    tqdm(zip(segments, self._scorer.score(requests)), total=len(segments), unit="verse")
                )
            ]
            output_dir = self._config.exp_dir / "consistency" / target_file.path.stem
            self._report_factory.create(verses, self._load_pericopes(target_file)).write(output_dir)
            if alignment is not None:
                alignment.write(output_dir)
            LOGGER.info(f"Wrote the consistency report to {output_dir}")

    def _parallel_texts(self) -> Iterator[Tuple[DataFile, List[DataFile]]]:
        sources_by_target: Dict[Path, Tuple[DataFile, Dict[Path, DataFile]]] = {}
        for pair in self._config.corpus_pairs:
            if not pair.is_train or not pair.is_scripture:
                continue
            if pair.mapping == DataFileMapping.ONE_TO_ONE:
                file_pairs: Iterable[Tuple[DataFile, DataFile]] = zip(pair.src_files, pair.trg_files)
            else:
                file_pairs = product(pair.src_files, pair.trg_files)
            for source_file, target_file in file_pairs:
                _, sources = sources_by_target.setdefault(target_file.path, (target_file, {}))
                sources.setdefault(source_file.path, source_file)
        for target_file, sources in sources_by_target.values():
            if self._replacement_target is not None:
                if target_file.iso != self._replacement_target.iso:
                    continue
                target_file = self._replacement_target
            yield target_file, list(sources.values())

    def _is_included(self, segment: VerseSegment) -> bool:
        if len(self._chapters) == 0:
            return True
        chapters = self._chapters.get(segment.first_vref.book_num)
        return chapters is not None and (len(chapters) == 0 or segment.first_vref.chapter_num in chapters)

    def _create_request(
        self, tokenizer: Tokenizer, segment: VerseSegment, source_isos: Dict[str, str], target_iso: str
    ) -> ScoringRequest:
        sources: List[List[str]] = []
        for name, text in segment.sources.items():
            tokenizer.set_src_lang(source_isos[name])
            sources.append(tokenizer.tokenize(Side.SOURCE, text).split())
        # The target-only prior is scored with an empty source in the first source's language.
        tokenizer.set_src_lang(source_isos[next(iter(segment.sources))])
        prior_source = tokenizer.tokenize(Side.SOURCE, "").split()
        tokenizer.set_trg_lang(target_iso)
        return ScoringRequest(sources, tokenizer.tokenize(Side.TARGET, segment.target).split(), prior_source)

    def _load_pericopes(self, target_file: DataFile) -> Optional[Pericopes]:
        project_dir = self._environment.get_paratext_project_dir(target_file.project)
        if not project_dir.is_dir():
            LOGGER.warning(f"No pericopes are reported, because the project {project_dir} was not found.")
            return None
        return Pericopes.from_paratext_project(project_dir)

    def _read_lines(self, path: Path) -> List[str]:
        return list(load_corpus(path))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score how consistently each verse of a trained experiment's target text is translated, "
        "by force decoding it with the experiment's model"
    )
    parser.add_argument("experiment", help="Experiment name")
    parser.add_argument("--checkpoint", default="last", help="Checkpoint to use: last, best, or a step number")
    parser.add_argument(
        "--books", default="", help='Books/chapters to check, e.g. "MAT;ACT1-5". Default: all translated books'
    )
    parser.add_argument(
        "--target",
        default=None,
        help="A corpus to check in place of the training target in the same language, e.g. a newer draft",
    )
    parser.add_argument(
        "--flag-percentile",
        type=float,
        default=2.0,
        help="Flag the words whose score is in this lowest percentile of all checked words",
    )
    parser.add_argument(
        "--prior-weight",
        type=float,
        default=0.5,
        help="Share of the target-only prior to subtract from each token's log probability (0 scores plain log probs)",
    )
    parser.add_argument(
        "--baseline",
        nargs="*",
        default=[],
        help="Consistency reports of other translations, relative to the experiments folder, giving the score each "
        "verse is expected to have; adds deviations and bands",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help="How far below expected, in mean score per token, a significantly low unit must be to be banded "
        '"below expected". Default: calibrated per unit level from the baselines, when there are two or more',
    )
    parser.add_argument(
        "--calibration-share",
        type=float,
        default=0.1,
        help="When calibrating, the share of baseline units allowed to fall below the tolerance",
    )
    parser.add_argument(
        "--reverse-experiment",
        default=None,
        help="A trained target-to-source experiment, to flag verses whose source content the target may leave out",
    )
    parser.add_argument(
        "--missing-content-percentile",
        type=float,
        default=5.0,
        help="Flag possibly missing content in the verses whose reverse score is in this lowest percentile",
    )
    parser.add_argument(
        "--alignment",
        default=False,
        action="store_true",
        help="Add alignment-based indicators: key-term consistency, source and target coverage, lexical consistency",
    )
    parser.add_argument(
        "--alignment-source",
        default=None,
        help="The source to align with the target. Default: the source most verses have",
    )
    parser.add_argument(
        "--clearml-queue",
        default=None,
        type=str,
        help="Run remotely on ClearML queue. Default: None - don't register with ClearML. The queue 'local' will run "
        "it locally and register it with ClearML.",
    )
    parser.add_argument(
        "--clearml-tag", metavar="tag", choices=TAGS_LIST, default=None, type=str, help="Tag to add to the ClearML Task"
    )
    parser.add_argument(
        "--commit", type=str, default=None, help="The silnlp git commit id with which to run a remote job"
    )
    args = parser.parse_args()

    if args.clearml_queue is not None and args.clearml_tag is None:
        parser.error(f"Missing ClearML tag. Add a tag using --clearml-tag. Possible tags: {TAGS_LIST}")

    environment = SilNlpEnv.create_standard_environment()
    clearml = SILClearML(
        args.experiment,
        args.clearml_queue,
        project_suffix="_consistency",
        experiment_suffix=f"_{args.checkpoint}",
        commit=args.commit,
        tag=args.clearml_tag,
        environment=environment,
    )
    replacement_target = (
        None if args.target is None else DataFile(environment.get_mt_corpus_path(args.target), environment=environment)
    )
    scorer: TokenScorer = ScoringModel.create(clearml.config).create_translation_scorer(args.checkpoint)
    if args.prior_weight != 0:
        scorer = PriorAdjustedScorer(scorer, args.prior_weight)
    baseline = None
    if len(args.baseline) > 0:
        loader = IndicatorBaselineLoader(
            [environment.mt_experiments_dir / b for b in args.baseline], args.tolerance, args.calibration_share
        )
        indicators = {"score": loader.load("score", "tokens")}
        if args.alignment:
            for name in ("key_terms", "source_coverage", "target_coverage", "lexical_consistency"):
                indicators[name] = loader.load(name, f"{name}_weight")
        baseline = BaselineComparison({name: b for name, b in indicators.items() if b is not None})
    report_factory = ConsistencyReportFactory(
        args.flag_percentile, baseline=baseline, missing_content_percentile=args.missing_content_percentile
    )
    reverse_scoring = None
    if args.reverse_experiment is not None:
        reverse_config = load_config(args.reverse_experiment, environment)
        reverse_scorer: TokenScorer = ScoringModel.create(reverse_config).create_translation_scorer("last")
        if args.prior_weight != 0:
            reverse_scorer = PriorAdjustedScorer(reverse_scorer, args.prior_weight)
        reverse_scoring = ReverseScoring(reverse_config.create_tokenizer(), reverse_scorer)
    alignment = AlignmentAnalysis(VerseAligner(), args.alignment_source) if args.alignment else None
    ConsistencyCheck(
        clearml.config,
        scorer,
        environment,
        get_chapters(args.books),
        report_factory,
        replacement_target,
        SupplementaryAnalyses(reverse_scoring, alignment),
    ).run()


if __name__ == "__main__":
    main()
