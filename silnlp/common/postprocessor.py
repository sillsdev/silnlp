import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, List, Optional, Sequence, Tuple

from machine.corpora import (
    AlignedWordPair,
    PlaceMarkersAlignmentInfo,
    PlaceMarkersUsfmUpdateBlockHandler,
    ScriptureRef,
    UpdateUsfmMarkerBehavior,
    UpdateUsfmParserHandler,
    UpdateUsfmRow,
    UpdateUsfmTextBehavior,
    UsfmStylesheet,
    UsfmToken,
    UsfmTokenizer,
    UsfmTokenType,
    UsfmUpdateBlockHandler,
    parse_usfm,
)
from machine.punctuation_analysis import (
    STANDARD_QUOTE_CONVENTIONS,
    FileParatextProjectQuoteConventionDetector,
    QuotationMarkDenormalizationFirstPass,
    QuotationMarkDenormalizationUsfmUpdateBlockHandler,
    QuotationMarkUpdateSettings,
    QuotationMarkUpdateStrategy,
    QuoteConvention,
    QuoteConventionDetector,
)
from machine.tokenization import LatinWordTokenizer
from machine.translation import WordAlignmentMatrix

from ..alignment.utils import compute_alignment_scores
from ..nmt.corpora import CorpusPair
from .alignment_training_corpus import AlignmentTrainingCorpus
from .corpus import load_corpus, write_corpus
from .environment import SilNlpEnv

LOGGER = logging.getLogger((__package__ or "") + ".translate")

POSTPROCESS_DEFAULTS = {
    "paragraph_behavior": "end",  # Possible values: end, place, strip
    "include_style_markers": False,
    "include_embeds": False,
    "denormalize_quotation_marks": False,
    "target_quote_convention": "detect",
}
POSTPROCESS_SUFFIX_CHARS = {
    "paragraph_behavior": {"place": "p", "strip": "x"},
    "include_style_markers": "s",
    "include_embeds": "e",
    "denormalize_quotation_marks": "q",
}


class PlaceMarkersPostprocessor:
    _PARAGRAPH_MARKER_REMARKS = {
        "end": "Paragraph break positions were moved to the end of the verse.",
        "place": "Paragraph break positions were preserved.",
        "strip": "Paragraph breaks were removed.",
    }

    def __init__(
        self,
        paragraph_behavior: str,
        embed_behavior: UpdateUsfmMarkerBehavior,
        style_behavior: UpdateUsfmMarkerBehavior,
    ):
        self._paragraph_behavior = paragraph_behavior
        self._paragraph_marker_behavior = (
            UpdateUsfmMarkerBehavior.STRIP if paragraph_behavior == "strip" else UpdateUsfmMarkerBehavior.PRESERVE
        )
        self._embed_behavior = embed_behavior
        self._style_behavior = style_behavior
        self._update_block_handlers = [PlaceMarkersUsfmUpdateBlockHandler()]

    def get_update_block_handlers(self) -> Sequence[UsfmUpdateBlockHandler]:
        return self._update_block_handlers

    def get_paragraph_marker_remark(self) -> Optional[str]:
        return self._PARAGRAPH_MARKER_REMARKS.get(self._paragraph_behavior)

    def replace_paragraph_marker_remark(self, remark: str) -> str:
        if not any(sentence in remark for sentence in self._PARAGRAPH_MARKER_REMARKS.values()):
            return remark
        for sentence in self._PARAGRAPH_MARKER_REMARKS.values():
            remark = remark.replace(f" {sentence}", "").replace(sentence, "")
        remark = remark.strip()
        paragraph_remark = self.get_paragraph_marker_remark()
        return f"{remark} {paragraph_remark}".strip() if paragraph_remark else remark

    def postprocess_usfm(
        self,
        usfm: str,
        rows: List[UpdateUsfmRow],
        remarks: Optional[List[Tuple[int, str]]] = None,
        stylesheet: str | UsfmStylesheet = "usfm.sty",
    ) -> str:
        handler = UpdateUsfmParserHandler(
            rows=rows,
            text_behavior=UpdateUsfmTextBehavior.STRIP_EXISTING,
            paragraph_behavior=self._paragraph_marker_behavior,
            embed_behavior=self._embed_behavior,
            style_behavior=self._style_behavior,
            update_block_handlers=self._update_block_handlers,
            remarks=remarks or [],
        )
        parse_usfm(usfm, handler, stylesheet)
        return handler.get_usfm(stylesheet)


class UnknownQuoteConventionException(Exception):
    def __init__(self, convention_name: str):
        super().__init__(f'"{convention_name}" is not a known quote convention.')
        self.convention_name = convention_name


class NoDetectedQuoteConventionException(Exception):
    def __init__(self, project_names: List[str]):
        if len(project_names) == 1:
            super().__init__(f'Could not detect quote convention for project "{project_names[0]}".')
        else:
            super().__init__(
                f'Could not detect quote convention for any of the following projects "{",".join(project_names)}".'
            )
        self.project_names = project_names


class DenormalizeQuotationMarksPostprocessor:
    _DENORMALIZED_CHAPTER_REMARK_SENTENCE = (
        "Quotation marks have been adjusted automatically to match the rest of the project."
    )
    _project_convention_cache: Dict[str, QuoteConvention] = {}

    def __init__(
        self,
        target_quote_convention_name: str | None,
        target_project_name: str | None = None,
        include_chapters: Optional[Dict[int, List[int]]] = None,
        environment: SilNlpEnv = SilNlpEnv.create_standard_environment(),
    ):
        self._environment = environment
        self._target_quote_convention = self._get_target_quote_convention(
            target_quote_convention_name, target_project_name, include_chapters
        )

    def _get_target_quote_convention(
        self,
        convention_name: str | None,
        project_name: str | None,
        include_chapters: Optional[Dict[int, List[int]]] = None,
    ) -> QuoteConvention:
        if convention_name is None or convention_name == "detect":
            if project_name is None:
                raise ValueError(
                    "The experiment's config.yml must exist and specify a target project name, "
                    "since an explicit target quote convention name was not provided."
                )
            return self._detect_quote_convention(project_name, include_chapters)
        return self._get_named_quote_convention(convention_name)

    def _get_named_quote_convention(self, convention_name: str) -> QuoteConvention:
        convention = STANDARD_QUOTE_CONVENTIONS.get_quote_convention_by_name(convention_name)

        if convention is None:
            raise UnknownQuoteConventionException(convention_name)
        return convention

    def _detect_quote_convention(
        self, project_name: str, include_chapters: Optional[Dict[int, List[int]]] = None
    ) -> QuoteConvention:
        if project_name in self._project_convention_cache:
            return self._project_convention_cache[project_name]

        quote_convention_detector = QuoteConventionDetector()

        try:
            quote_convention_detector = FileParatextProjectQuoteConventionDetector(
                self._environment.get_paratext_project_dir(project_name)
            )
            quote_convention_analysis = quote_convention_detector.get_quote_convention_analysis(
                include_chapters=include_chapters
            )
        except ValueError as verr:
            raise NoDetectedQuoteConventionException([project_name]) from verr

        if quote_convention_analysis is None or quote_convention_analysis.best_quote_convention is None:
            raise NoDetectedQuoteConventionException([project_name])
        LOGGER.info(
            f'Detected quote convention for project "{project_name}" is '
            + f'"{quote_convention_analysis.best_quote_convention.name}" with score '
            + f"{quote_convention_analysis.best_quote_convention_score:.2f}."
        )
        self._project_convention_cache[project_name] = quote_convention_analysis.best_quote_convention

        return quote_convention_analysis.best_quote_convention

    def _create_update_block_handlers(
        self, chapter_strategies: List[QuotationMarkUpdateStrategy]
    ) -> List[UsfmUpdateBlockHandler]:
        return [
            QuotationMarkDenormalizationUsfmUpdateBlockHandler(
                self._target_quote_convention,
                QuotationMarkUpdateSettings(chapter_strategies=chapter_strategies),
            )
        ]

    def _get_best_chapter_strategies(self, usfm: str, stylesheet: UsfmStylesheet) -> List[QuotationMarkUpdateStrategy]:
        quotation_mark_update_first_pass = QuotationMarkDenormalizationFirstPass(self._target_quote_convention)
        parse_usfm(usfm, quotation_mark_update_first_pass, stylesheet)

        chapter_strategies = quotation_mark_update_first_pass.find_best_chapter_strategies()
        max_chapter = max((n for n, _ in chapter_strategies), default=0)
        padded_chapter_strategies = [QuotationMarkUpdateStrategy.APPLY_FULL] * max_chapter
        for chapter_num, strategy in chapter_strategies:
            padded_chapter_strategies[chapter_num - 1] = strategy
        return padded_chapter_strategies

    def _create_chapter_remarks(self, chapter_strategies: List[QuotationMarkUpdateStrategy]) -> Dict[int, str]:
        return {
            chapter_num: self._DENORMALIZED_CHAPTER_REMARK_SENTENCE
            for chapter_num, strategy in enumerate(chapter_strategies, 1)
            if strategy != QuotationMarkUpdateStrategy.SKIP
        }

    @staticmethod
    def _append_sentences_to_last_rem(tokens: List[UsfmToken], chapter_quotation_remarks: Dict[int, str]) -> None:
        last_rem_index_by_chapter: Dict[int, int] = {}
        current_chapter = 0
        for index, token in enumerate(tokens):
            if token.type == UsfmTokenType.CHAPTER:
                data = str(token.data).strip() if token.data is not None else ""
                if data.isdigit():
                    current_chapter = int(data)
            elif token.type == UsfmTokenType.PARAGRAPH and token.marker == "rem":
                last_rem_index_by_chapter[current_chapter] = index

        for chapter_num in sorted(last_rem_index_by_chapter, reverse=True):
            if chapter_num == 0:
                continue
            quotation_remark = chapter_quotation_remarks.get(chapter_num)
            if not quotation_remark:
                continue
            next_index = last_rem_index_by_chapter[chapter_num] + 1
            if next_index < len(tokens) and tokens[next_index].type == UsfmTokenType.TEXT:
                existing_text = tokens[next_index].text or ""
                separator = "" if existing_text == "" or existing_text.endswith(" ") else " "
                tokens[next_index].text = existing_text + separator + quotation_remark
            else:
                tokens.insert(next_index, UsfmToken(UsfmTokenType.TEXT, text=quotation_remark))

    def postprocess_usfm(self, usfm: str, stylesheet: str | UsfmStylesheet = "usfm.sty") -> str:
        if isinstance(stylesheet, str):
            stylesheet = UsfmStylesheet(stylesheet)

        best_chapter_strategies = self._get_best_chapter_strategies(usfm, stylesheet)
        chapter_quotation_remarks = self._create_chapter_remarks(best_chapter_strategies)

        handler = UpdateUsfmParserHandler(
            update_block_handlers=self._create_update_block_handlers(best_chapter_strategies),
        )
        parse_usfm(usfm, handler, stylesheet)

        tokenizer = UsfmTokenizer(stylesheet)
        out_tokens = tokenizer.tokenize(handler.get_usfm(stylesheet))
        self._append_sentences_to_last_rem(out_tokens, chapter_quotation_remarks)
        return tokenizer.detokenize(out_tokens)


class PostprocessConfig:
    def __init__(self, config: dict = {}, environment: SilNlpEnv = SilNlpEnv.create_standard_environment()) -> None:
        self._config = {}
        self._environment = environment
        for option, default in POSTPROCESS_DEFAULTS.items():
            self._config[option] = config.get(option, default)

        # Backwards compatibility
        if config.get("include_paragraph_markers") or config.get("preserve_usfm_markers"):
            self._config["paragraph_behavior"] = "place"
        if config.get("preserve_usfm_markers"):
            self._config["include_style_markers"] = True
        if config.get("include_inline_elements"):
            self._config["include_embeds"] = True

        self.update_block_handlers: List[UsfmUpdateBlockHandler] = []
        self.rows: List[UpdateUsfmRow] = []

    def _get_usfm_marker_behavior(self, preserve: bool) -> UpdateUsfmMarkerBehavior:
        return UpdateUsfmMarkerBehavior.PRESERVE if preserve else UpdateUsfmMarkerBehavior.STRIP

    def get_paragraph_behavior(self) -> UpdateUsfmMarkerBehavior:
        return self._get_usfm_marker_behavior(self._config["paragraph_behavior"] != "strip")

    def get_style_behavior(self) -> UpdateUsfmMarkerBehavior:
        return self._get_usfm_marker_behavior(self._config["include_style_markers"])

    def get_embed_behavior(self) -> UpdateUsfmMarkerBehavior:
        return self._get_usfm_marker_behavior(self._config["include_embeds"])

    # NOTE: Each postprocessing configuration needs to have a unique suffix so files don't overwrite each other
    def get_postprocess_suffix(self) -> str:
        suffix = "_"
        for option, default in POSTPROCESS_DEFAULTS.items():
            if option in POSTPROCESS_SUFFIX_CHARS and self._config[option] != default:
                if isinstance(default, str):
                    suffix += POSTPROCESS_SUFFIX_CHARS[option][self._config[option]]
                else:
                    suffix += POSTPROCESS_SUFFIX_CHARS[option]

        return suffix if len(suffix) > 1 else ""

    def get_paragraph_marker_remark(self) -> Optional[str]:
        return self.create_place_markers_postprocessor().get_paragraph_marker_remark()

    def is_base_config(self) -> bool:
        return self._config == POSTPROCESS_DEFAULTS

    def is_marker_placement_required(self) -> bool:
        return self._config["paragraph_behavior"] == "place" or self._config["include_style_markers"]

    def is_marker_processing_required(self) -> bool:
        return (
            self._config["paragraph_behavior"] != "end"
            or self._config["include_style_markers"]
            or self._config["include_embeds"]
        )

    def is_quotation_mark_denormalization_required(self) -> bool:
        return self._config["denormalize_quotation_marks"]

    def is_quote_convention_detection_required(self) -> bool:
        return self.is_quotation_mark_denormalization_required() and (
            self._config["target_quote_convention"] is None or self._config["target_quote_convention"] == "detect"
        )

    def create_place_markers_postprocessor(self) -> PlaceMarkersPostprocessor:
        return PlaceMarkersPostprocessor(
            paragraph_behavior=self._config["paragraph_behavior"],
            embed_behavior=self.get_embed_behavior(),
            style_behavior=self.get_style_behavior(),
        )

    def create_denormalize_quotation_marks_postprocessor(
        self, training_corpus_pairs: List[CorpusPair]
    ) -> DenormalizeQuotationMarksPostprocessor:
        training_project_info = self._get_training_project_info(
            training_corpus_pairs,
        )
        for training_target_project_name, include_chapters in training_project_info:

            try:
                return DenormalizeQuotationMarksPostprocessor(
                    self._config["target_quote_convention"],
                    training_target_project_name,
                    include_chapters,
                    self._environment,
                )
            except NoDetectedQuoteConventionException:
                LOGGER.warning("No quote convention was detected for project %s" % training_target_project_name)

        raise NoDetectedQuoteConventionException(
            [project_name for project_name, _ in training_project_info if project_name is not None]
        )

    def _get_training_project_info(
        self,
        training_corpus_pairs: List[CorpusPair],
    ) -> List[Tuple[Optional[str], Optional[Dict[int, List[int]]]]]:
        # Target project info is only needed for quote convention detection
        if self.is_quote_convention_detection_required():
            # Conventions are detected from a pair's Paratext project, which basic corpora don't come from.
            scripture_pairs = [corpus_pair for corpus_pair in training_corpus_pairs if corpus_pair.is_scripture]
            if len(scripture_pairs) > 1:
                LOGGER.warning(
                    "The experiment has multiple corpus pairs. "
                    "Quotation mark denormalization is unlikely to work correctly in this scenario."
                )
            if len(scripture_pairs) > 0 and len(scripture_pairs[0].src_files) > 1:
                LOGGER.warning(
                    "The experiment has multiple source projects. "
                    "Quotation mark denormalization is unlikely to work correctly in this scenario."
                )
            if len(scripture_pairs) > 0 and len(scripture_pairs[0].trg_files) > 1:
                LOGGER.warning(
                    "The experiment has multiple target projects. "
                    "Quotation mark denormalization is unlikely to work correctly in this scenario."
                )

            if len(scripture_pairs) > 0 and len(scripture_pairs[0].trg_files) > 0:
                return [(corpus_pair.trg_files[0].project, corpus_pair.corpus_books) for corpus_pair in scripture_pairs]

        return [(None, None)]

    def __getitem__(self, key):
        return self._config[key]


class PostprocessHandler:
    def __init__(
        self,
        configs: Optional[List[PostprocessConfig]] = None,
        include_base: bool = True,
        environment: SilNlpEnv = SilNlpEnv.create_standard_environment(),
    ) -> None:
        if configs is None:
            configs = []
        self.configs = ([PostprocessConfig({}, environment)] if include_base else []) + configs

    # NOTE: Row metadata may need to be created/recreated at different times
    # For example, the marker placement metadata needs to be recreated for each new draft
    # because it uses text alignment, but other metadata may only need to be created once overall,
    # or once per source project. This may change what part of the process we want this function to be called at
    def construct_rows(
        self,
        refs: List[ScriptureRef],
        source: List[str],
        translation: List[str],
        alignment_training_corpus: AlignmentTrainingCorpus,
    ) -> None:
        for config in self.configs:
            config.rows = [UpdateUsfmRow([ref], t, {}) for ref, t in zip(refs, translation)]

        self._construct_place_markers_metadata(source, translation, alignment_training_corpus)

    def _construct_place_markers_metadata(
        self,
        source: List[str],
        translation: List[str],
        alignment_training_corpus: AlignmentTrainingCorpus,
        aligner: str = "eflomal",
    ) -> None:
        pm_configs = [
            config
            for config in self.configs
            if config["paragraph_behavior"] == "place" or config["include_style_markers"]
        ]
        if len(pm_configs) == 0:
            return

        tokenizer = LatinWordTokenizer()
        aligner_src_sentences, aligner_trg_sentences = alignment_training_corpus.append_to(source, translation)
        alignments = self._get_alignment_matrices(
            aligner_src_sentences, aligner_trg_sentences, aligner, only_fetch_alignments_for_first_n=len(source)
        )
        for i, (s, t, alignment) in enumerate(zip(source, translation, alignments)):
            source_tokens = list(tokenizer.tokenize(s))
            translation_tokens = list(tokenizer.tokenize(t))

            for config in pm_configs:
                row_metadata = config.rows[i].metadata
                if row_metadata is not None:
                    row_metadata["alignment_info"] = PlaceMarkersAlignmentInfo(
                        source_tokens=source_tokens,
                        translation_tokens=translation_tokens,
                        alignment=alignment,
                        paragraph_behavior=(
                            UpdateUsfmMarkerBehavior.PRESERVE
                            if config["paragraph_behavior"] == "place"
                            else UpdateUsfmMarkerBehavior.STRIP
                        ),
                        style_behavior=config.get_style_behavior(),
                    )

    def _get_alignment_matrices(
        self, src_sents: List[str], trg_sents: List[str], aligner: str = "eflomal", only_fetch_alignments_for_first_n: int | None = None 
    ) -> List[WordAlignmentMatrix]:
        with TemporaryDirectory() as td:
            align_path = Path(td, "sym-align.txt")
            write_corpus(Path(td, "src_align.txt"), src_sents)
            write_corpus(Path(td, "trg_align.txt"), trg_sents)
            compute_alignment_scores(Path(td, "src_align.txt"), Path(td, "trg_align.txt"), aligner, align_path)

            return [_to_word_alignment_matrix(line) for line in list(load_corpus(align_path))[:only_fetch_alignments_for_first_n]]

def _to_word_alignment_matrix(alignment_str: str) -> WordAlignmentMatrix:
    word_pairs = AlignedWordPair.from_string(alignment_str)
    row_count = 0
    column_count = 0
    for pair in word_pairs:
        if pair.source_index + 1 > row_count:
            row_count = pair.source_index + 1
        if pair.target_index + 1 > column_count:
            column_count = pair.target_index + 1
    return WordAlignmentMatrix.from_word_pairs(row_count, column_count, word_pairs)
