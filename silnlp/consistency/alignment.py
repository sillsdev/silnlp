import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from machine.corpora import TextFileTextCorpus
from machine.tokenization import LatinWordTokenizer, WhitespaceTokenizer
from machine.translation import SymmetrizationHeuristic
from machine.translation.thot import ThotEflomalWordAlignmentModel, ThotSymmetrizedWordAlignmentModel

from .renderings import RenderingGroups


@dataclass(frozen=True)
class AlignedVerse:
    source: Tuple[str, ...]
    target: Tuple[str, ...]
    links: Tuple[Tuple[int, int], ...]

    def target_phrase(self, source_positions: Sequence[int], max_span: int = 4) -> Optional[str]:
        wanted = set(source_positions)
        indices = sorted({j for i, j in self.links if i in wanted})
        # A long target span means the alignment wandered, so it says little about the rendering.
        if not indices or indices[-1] - indices[0] >= max_span:
            return None
        return " ".join(self.target[indices[0] : indices[-1] + 1])


class VerseAligner:
    """Word-aligns source and target verses with a symmetrized eflomal model trained on those verses, as silnlp's
    eflomal aligner does. Tokens are lowercased words."""

    def __init__(self) -> None:
        self._tokenizer = LatinWordTokenizer()

    def align(self, pairs: Sequence[Tuple[str, str]]) -> List[AlignedVerse]:
        sources = [self._tokenize(source) for source, _ in pairs]
        targets = [self._tokenize(target) for _, target in pairs]
        with tempfile.TemporaryDirectory() as work:
            source_path, target_path = Path(work) / "source.txt", Path(work) / "target.txt"
            source_path.write_text("\n".join(" ".join(t) for t in sources) + "\n", encoding="utf-8")
            target_path.write_text("\n".join(" ".join(t) for t in targets) + "\n", encoding="utf-8")
            corpus = TextFileTextCorpus(source_path).align_rows(TextFileTextCorpus(target_path))
            model = ThotSymmetrizedWordAlignmentModel(ThotEflomalWordAlignmentModel(), ThotEflomalWordAlignmentModel())
            with model.create_trainer(corpus.tokenize(WhitespaceTokenizer())) as trainer:
                trainer.train()
                trainer.save()
            model.heuristic = SymmetrizationHeuristic.GROW_DIAG_FINAL_AND
            matrices = model.align_batch(list(zip(sources, targets)))
        return [
            AlignedVerse(
                tuple(source),
                tuple(target),
                tuple(sorted((p.source_index, p.target_index) for p in matrix.to_aligned_word_pairs())),
            )
            for source, target, matrix in zip(sources, targets, matrices)
        ]

    def _tokenize(self, text: str) -> List[str]:
        return [token.lower() for token in self._tokenizer.tokenize(text)]


class AlignmentIndicators:
    """Per-verse indicators from source-target alignments, each a (value, weight) pair:

    - source_coverage: share of source words aligned to some target word (low: content possibly missing)
    - target_coverage: share of target words aligned to some source word (low: content possibly added)
    - lexical_consistency: share of frequent source content words whose aligned rendering is the word's dominant
      rendering in the whole translation
    """

    def __init__(self, verses: Sequence[AlignedVerse], min_occurrences: int = 20) -> None:
        self._verses = verses
        stopwords = self._stopwords()
        occurrences: List[List[Tuple[str, str]]] = []
        renderings: Dict[str, Counter] = defaultdict(Counter)
        for verse in verses:
            by_source: Dict[int, List[int]] = defaultdict(list)
            for i, j in verse.links:
                by_source[i].append(j)
            verse_occurrences = []
            for i, word in enumerate(verse.source):
                if word.isalpha() and word not in stopwords and i in by_source:
                    rendering = verse.target[min(by_source[i])]
                    renderings[word][rendering] += 1
                    verse_occurrences.append((word, rendering))
            occurrences.append(verse_occurrences)
        groups = {w: RenderingGroups(c) for w, c in renderings.items() if sum(c.values()) >= min_occurrences}
        self._lexical = [
            [groups[word].is_dominant(rendering) for word, rendering in verse_occurrences if word in groups]
            for verse_occurrences in occurrences
        ]

    def for_verse(self, index: int) -> Dict[str, Tuple[float, float]]:
        verse = self._verses[index]
        indicators: Dict[str, Tuple[float, float]] = {}
        if len(verse.source) > 0:
            aligned = len({i for i, _ in verse.links})
            indicators["source_coverage"] = (aligned / len(verse.source), float(len(verse.source)))
        if len(verse.target) > 0:
            aligned = len({j for _, j in verse.links})
            indicators["target_coverage"] = (aligned / len(verse.target), float(len(verse.target)))
        lexical = self._lexical[index]
        if len(lexical) > 0:
            indicators["lexical_consistency"] = (sum(lexical) / len(lexical), float(len(lexical)))
        return indicators

    def _stopwords(self) -> Set[str]:
        return set(
            """a an the and or but if then so of to in on at by for with from into onto upon as is are was were be been
            being am do does did have has had i you he she it we they me him her us them my your his its our their
            this that these those who whom whose which what when where why how not no nor all any some each every
            there here than too very shall will would should may might can could must o oh lord said says say let
            also even unto out up down over one two s t""".split()
        )
