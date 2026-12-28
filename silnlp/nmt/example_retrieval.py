"""Few-shot examples for LLM translation prompts: the example corpus (ExamplePool), retrieval
(ExampleRetriever) and formatting (ExampleFormatter)."""

import json
import logging
import random
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Protocol, Sequence, Set, Tuple, Union
from xml.sax.saxutils import escape as xml_escape

import numpy as np
from machine.tokenization import LatinWordTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .corpora import read_parallel_text_pairs
from .token_counter import TokenCounter

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Example:
    source: str
    target: str


class _EmbeddingModel(Protocol):
    """SentenceTransformer's interface, narrowed to what's used here; also the test injection point."""

    def encode(
        self, texts: Sequence[str], convert_to_numpy: bool, normalize_embeddings: bool, show_progress_bar: bool
    ) -> np.ndarray: ...


class ExampleRetriever(ABC):

    method: str = ""

    def __init__(self) -> None:
        self._source_count = 0

    def _top_indices(self, scores: np.ndarray, k: int, exclude: Optional[int] = None) -> List[int]:
        """Indices of the top-k highest scores, most-similar first, optionally excluding one index."""
        n = scores.shape[0]
        # Reduces k, not just the excluded index's score, so the excluded index (-inf below) can
        # never be picked even when k would otherwise cover the whole pool.
        available = n - 1 if exclude is not None else n
        k = min(k, available)
        if k <= 0:
            return []
        if exclude is not None:
            scores = scores.copy()
            scores[exclude] = -np.inf
        top = np.argpartition(-scores, k - 1)[:k] if k < n else np.arange(n)
        return top[np.argsort(-scores[top])].tolist()

    def fit(self, examples: Sequence[Example]) -> None:
        self._source_count = len(examples)
        self._fit_index(list(examples))

    def rank(self, query: str, k: int) -> List[int]:
        """Positions of the k best-matching examples, most relevant first."""
        if k <= 0 or self._source_count == 0:
            return []
        return self._top_indices_for_query(query, k)

    def rank_excluding(self, source: str, index: int, k: int) -> List[int]:
        """Ranks `source`, which is the entry at `index`, against every entry but itself."""
        if k <= 0 or self._source_count == 0:
            return []
        return self._top_indices_excluding(source, index, k)

    @abstractmethod
    def _fit_index(self, examples: List[Example]) -> None: ...

    @abstractmethod
    def _top_indices_for_query(self, query: str, k: int) -> List[int]: ...

    def _top_indices_excluding(self, source: str, index: int, k: int) -> List[int]:
        # Asks for k + 1 so that dropping the entry itself still leaves k results.
        return [i for i in self._top_indices_for_query(source, k + 1) if i != index][:k]

    def save(self, directory: Path) -> None:
        pass

    def load(self, directory: Path, corpus_size: int) -> bool:
        return False


class RetrievalTokenizer:
    """Splits text into the words a lexical index scores against."""

    def __init__(self) -> None:
        self._tokenizer = LatinWordTokenizer()

    def tokenize(self, text: str) -> List[str]:
        return self._keep_words(self._tokenizer.tokenize(text.lower()))

    def _keep_words(self, tokens: Iterable[str]) -> List[str]:
        # Punctuation tokens carry no retrieval signal and skew BM25, which scores against length.
        return [token for token in tokens if any(c.isalnum() for c in token)]


class LexicalExampleRetriever(ExampleRetriever):
    def __init__(self) -> None:
        super().__init__()
        self._tokenizer = RetrievalTokenizer()

    # Lexical indices can be rebuilt in seconds, so they do not implement save/load.


class TfidfExampleRetriever(LexicalExampleRetriever):
    method = "tfidf"

    def __init__(self) -> None:
        super().__init__()
        self._vectorizer: Optional[Any] = None
        self._matrix: Optional[Any] = None

    def _fit_index(self, examples: List[Example]) -> None:
        sources = [example.source for example in examples]
        # TfidfVectorizer rejects a corpus with nothing to put in its vocabulary.
        if not any(self._tokenizer.tokenize(source) for source in sources):
            self._vectorizer = None
            self._matrix = None
            return
        self._vectorizer = TfidfVectorizer(lowercase=False, tokenizer=self._tokenizer.tokenize, token_pattern=None)
        self._matrix = self._vectorizer.fit_transform(sources)

    def _scores_for_vector(self, vector) -> np.ndarray:
        return (self._matrix @ vector.T).toarray().ravel()

    def _top_indices_for_query(self, query: str, k: int) -> List[int]:
        if self._vectorizer is None or self._matrix is None:
            return []
        return self._top_indices(self._scores_for_vector(self._vectorizer.transform([query])), k)

    def _top_indices_excluding(self, source: str, index: int, k: int) -> List[int]:
        if self._matrix is None:
            return []
        return self._top_indices(self._scores_for_vector(self._matrix[index]), k, exclude=index)


class BM25ExampleRetriever(LexicalExampleRetriever):
    method = "bm25"

    def __init__(self) -> None:
        super().__init__()
        self._index: Optional[Any] = None

    def _fit_index(self, examples: List[Example]) -> None:
        from rank_bm25 import BM25Okapi

        tokenized = [self._tokenizer.tokenize(example.source) for example in examples]
        # BM25Okapi rejects an empty corpus and divides by zero on all-empty documents.
        if sum(len(tokens) for tokens in tokenized) == 0:
            self._index = None
            return
        self._index = BM25Okapi(tokenized)

    def _top_indices_for_query(self, query: str, k: int) -> List[int]:
        if self._index is None:
            return []
        return self._top_indices(self._index.get_scores(self._tokenizer.tokenize(query)), k)


class EmbeddingExampleRetriever(ExampleRetriever):
    method = "embedding"

    _DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    _EMBEDDINGS_FILENAME = "example_retrieval_embeddings.npy"
    _META_FILENAME = "example_retrieval_meta.json"

    def __init__(self, model_name: Optional[str] = None, model: Optional[_EmbeddingModel] = None) -> None:
        """`model` is the test injection seam; production passes only `model_name`."""
        super().__init__()
        self._name = model_name or self._DEFAULT_MODEL
        self._model = model
        self._model_lock = threading.Lock()
        self._embeddings: np.ndarray = np.zeros((0, 0), dtype=np.float32)

    def _get_model(self) -> _EmbeddingModel:
        # Inference ranks on a thread pool, so without this every worker would load its own copy.
        with self._model_lock:
            if self._model is None:
                self._model = self._create_model()
            return self._model

    def _create_model(self) -> _EmbeddingModel:
        # Imported here so that a config using no embedding retrieval never pays for the import.
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self._name)

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        return self._get_model().encode(
            texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        )

    def _fit_index(self, examples: List[Example]) -> None:
        sources = [example.source for example in examples]
        self._embeddings = self._encode(sources) if sources else np.zeros((0, 0), dtype=np.float32)

    def _top_indices_for_query(self, query: str, k: int) -> List[int]:
        if self._embeddings.shape[0] == 0:
            return []
        return self._top_indices(self._embeddings @ self._encode([query])[0], k)

    def _top_indices_excluding(self, source: str, index: int, k: int) -> List[int]:
        return self._top_indices(self._embeddings @ self._embeddings[index], k, exclude=index)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / self._EMBEDDINGS_FILENAME, self._embeddings)
        meta = {"method": self.method, "model_name": self._name, "num_sources": self._source_count}
        with (directory / self._META_FILENAME).open("w", encoding="utf-8") as file:
            json.dump(meta, file, indent=2)

    def load(self, directory: Path, corpus_size: int) -> bool:
        try:
            with (directory / self._META_FILENAME).open("r", encoding="utf-8") as file:
                meta = json.load(file)
            embeddings = np.load(directory / self._EMBEDDINGS_FILENAME, allow_pickle=False)
        except FileNotFoundError:
            return False
        except Exception:
            LOGGER.warning("Could not read the retrieval index in %s; it will be rebuilt.", directory, exc_info=True)
            return False

        reason = self._reason_to_rebuild(meta, len(embeddings), corpus_size)
        if reason is not None:
            LOGGER.info("%s; rebuilding it.", reason)
            return False

        self._embeddings = embeddings
        self._source_count = len(embeddings)
        return True

    def _reason_to_rebuild(self, meta: dict, saved_count: int, corpus_size: int) -> Optional[str]:
        """Why a saved index cannot stand in for this one over a corpus of `corpus_size`."""
        if meta.get("method") != self.method or meta.get("model_name") != self._name:
            return (
                f"The saved retrieval index uses '{meta.get('method')}' with model "
                f"'{meta.get('model_name')}' but the config asks for '{self.method}' with '{self._name}'"
            )
        if saved_count != corpus_size:
            return f"The saved retrieval index covers {saved_count} examples but the corpus has {corpus_size}"
        return None


class CoverageExampleRetriever(ExampleRetriever):
    """Chooses examples that between them demonstrate each part of the query, not only the closest few."""

    method = "coverage"

    # Benchmarked as a set; the measured gain says nothing about other values.
    _ANCHORS = 20
    _CANDIDATE_MULTIPLE = 4
    _MIN_CANDIDATES = 100
    _RELEVANCE_WEIGHT = 0.7

    def __init__(self) -> None:
        super().__init__()
        self._examples: List[Example] = []
        self._vectorizer: Optional[Any] = None
        self._matrix: Optional[Any] = None

    def _fit_index(self, examples: List[Example]) -> None:
        self._examples = examples
        # TfidfVectorizer rejects a corpus with nothing to put in its vocabulary.
        if not any(example.source.strip() for example in examples):
            self._vectorizer = None
            self._matrix = None
            return
        # Character n-grams need no tokenizer, so they work for scripts written without spaces.
        self._vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))
        self._matrix = self._vectorizer.fit_transform([example.source for example in examples])

    def _top_indices_for_query(self, query: str, k: int) -> List[int]:
        return self._select(query, k, exclude=None)

    def _top_indices_excluding(self, source: str, index: int, k: int) -> List[int]:
        return self._select(source, k, exclude=index)

    def _select(self, query: str, k: int, exclude: Optional[int]) -> List[int]:
        if self._vectorizer is None or self._matrix is None:
            return []
        vector = self._vectorizer.transform([query])
        similarities = linear_kernel(vector, self._matrix).ravel()
        ranked = similarities.argsort()[::-1]
        if exclude is not None:
            ranked = ranked[ranked != exclude]
        k = min(k, len(ranked))
        if k == 0:
            return []
        if vector.nnz == 0:
            return ranked[:k].tolist()
        candidates = self._distinct_candidates(ranked, k, None if exclude is None else self._examples[exclude])
        if len(candidates) == 0:
            return []
        chosen = self._choose_for_coverage(vector, self._matrix[candidates], similarities[candidates], k)
        # Ties are broken by position so that the same corpus always yields the same prompt.
        return sorted((int(candidates[i]) for i in chosen), key=lambda i: (similarities[i], i), reverse=True)

    def _distinct_candidates(self, ranked: np.ndarray, k: int, excluded: Optional[Example]) -> np.ndarray:
        limit = max(self._CANDIDATE_MULTIPLE * k, self._MIN_CANDIDATES)
        candidates: List[int] = []
        # A copy of the excluded example would show the answer to the row it is excluded for.
        seen = set() if excluded is None else {excluded}
        for index in ranked:
            example = self._examples[index]
            if example not in seen:
                candidates.append(int(index))
                seen.add(example)
            if len(candidates) >= limit:
                break
        return np.asarray(candidates)

    def _choose_for_coverage(self, vector, candidate_matrix, similarities: np.ndarray, k: int) -> List[int]:
        features = candidate_matrix[:, vector.indices].toarray() > 0
        weights = vector.data / vector.data.sum()
        relevance = similarities / max(float(similarities.max()), 1e-12)
        # The closest few are kept outright, so that strong whole-sentence analogues survive the balancing.
        anchor_count = min(self._ANCHORS, max(1, k // 2), len(features))
        chosen = list(range(anchor_count))
        available = np.ones(len(features), dtype=bool)
        available[chosen] = False
        counts = features[chosen].sum(axis=0).astype(float)
        while len(chosen) < min(k, len(features)):
            # Each n-gram counts for less the more of the chosen examples already demonstrate it.
            gain = features @ (weights / (1.0 + counts))
            gain /= max(float(gain[available].max()), 1e-12)
            utility = self._RELEVANCE_WEIGHT * relevance + (1 - self._RELEVANCE_WEIGHT) * gain
            utility[~available] = -np.inf
            best = int(np.argmax(utility))
            chosen.append(best)
            available[best] = False
            counts += features[best]
        return chosen


class ExampleRetrieverFactory:
    """Creates the retriever named by a config's example_selection.method."""

    DEFAULT_METHOD = TfidfExampleRetriever.method

    @classmethod
    def create(cls, method: str, model_name: Optional[str] = None) -> ExampleRetriever:
        """Creates it unfitted; ExamplePool fits it with its own examples."""
        normalized = method.lower()
        if normalized == TfidfExampleRetriever.method:
            return TfidfExampleRetriever()
        if normalized == BM25ExampleRetriever.method:
            return BM25ExampleRetriever()
        if normalized == EmbeddingExampleRetriever.method:
            return EmbeddingExampleRetriever(model_name)
        if normalized == CoverageExampleRetriever.method:
            return CoverageExampleRetriever()
        raise ValueError(f"Unknown example_selection.method '{method}'. Valid options: {cls._method_names()}.")

    @classmethod
    def _method_names(cls) -> str:
        return ", ".join(
            (
                TfidfExampleRetriever.method,
                BM25ExampleRetriever.method,
                EmbeddingExampleRetriever.method,
                CoverageExampleRetriever.method,
            )
        )


class ExampleFormatter(ABC):
    """Renders retrieved examples and the source into the text that fills instruction_template."""

    @abstractmethod
    def format(self, examples: Sequence[Example], src_lang_name: str, trg_lang_name: str) -> str: ...

    def format_source(self, source: str) -> str:
        return source


class TextExampleFormatter(ExampleFormatter):
    """Unlike JsonExampleFormatter/XmlExampleFormatter, escapes nothing unless asked to."""

    DEFAULT_TEMPLATE = "Source ({src_lang}): {source}\nTranslation ({trg_lang}): {target}\n\n"

    def __init__(self, template: str = DEFAULT_TEMPLATE, separator: str = "", escape: bool = False) -> None:
        self._template = template
        self._separator = separator
        self._escape = escape

    def format(self, examples: Sequence[Example], src_lang_name: str, trg_lang_name: str) -> str:
        return self._separator.join(
            self._template.format(
                src_lang=src_lang_name,
                trg_lang=trg_lang_name,
                source=self._escaped(ex.source),
                target=self._escaped(ex.target),
            )
            for ex in examples
        )

    def format_source(self, source: str) -> str:
        return self._escaped(source)

    def _escaped(self, text: str) -> str:
        # Quotes are left alone because an apostrophe is a letter in some target orthographies.
        return xml_escape(text) if self._escape else text


class JsonExampleFormatter(ExampleFormatter):
    def format(self, examples: Sequence[Example], src_lang_name: str, trg_lang_name: str) -> str:
        if not examples:
            return ""
        payload = [{"source": ex.source, "target": ex.target} for ex in examples]
        return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


class XmlExampleFormatter(ExampleFormatter):
    def format(self, examples: Sequence[Example], src_lang_name: str, trg_lang_name: str) -> str:
        return "".join(
            f"<example>\n<source>{xml_escape(ex.source)}</source>\n<target>{xml_escape(ex.target)}</target>\n"
            "</example>\n"
            for ex in examples
        )


class ExampleFormatterFactory:
    @classmethod
    def create(cls, format_params: Union[str, dict]) -> ExampleFormatter:
        # A bare string is shorthand for {"type": <string>}
        if isinstance(format_params, str):
            format_params = {"type": format_params}
        format_type = str(format_params.get("type", "text")).lower()
        if format_type == "text":
            return TextExampleFormatter(
                format_params.get("template", TextExampleFormatter.DEFAULT_TEMPLATE),
                format_params.get("separator", ""),
                bool(format_params.get("escape", False)),
            )
        if format_type == "json":
            return JsonExampleFormatter()
        if format_type == "xml":
            return XmlExampleFormatter()
        raise ValueError(f"Unknown example_format.type '{format_type}'. Valid options: text, json, xml.")


@dataclass(frozen=True)
class ExamplePoolSummary:
    corpus_size: int
    selection_method: str


class TargetLanguageProfile:
    """The character trigrams a target corpus attests, which tell its text from an aside in the same script."""

    def __init__(self, target_lines: Iterable[str]) -> None:
        self._target_lines = target_lines
        self._attested_trigrams: Optional[Set[str]] = None
        # Replies are read on a thread pool.
        self._lock = threading.Lock()

    def resemblance(self, line: str) -> float:
        """The fraction of the line's trigrams that the corpus attests."""
        trigrams = self._trigrams_of(line.strip())
        if len(trigrams) == 0:
            return 0.0
        attested_trigrams = self._find_attested_trigrams()
        return sum(1 for trigram in trigrams if trigram in attested_trigrams) / len(trigrams)

    def _find_attested_trigrams(self) -> Set[str]:
        """Not called until a line is compared, since reading a large corpus is slow and most runs compare none."""
        with self._lock:
            if self._attested_trigrams is None:
                self._attested_trigrams = {
                    trigram for line in self._target_lines for trigram in self._trigrams_of(line.strip())
                }
            return self._attested_trigrams

    def _trigrams_of(self, text: str) -> List[str]:
        return [text[i : i + 3] for i in range(len(text) - 2)]


class TranslationMemory:
    """A record of existing team translations, used to avoid queries for already-translated text"""

    def __init__(self, examples: Iterable[Example], rng: random.Random) -> None:
        targets: Dict[str, List[str]] = {}
        for example in examples:
            if example.source.strip() != "" and example.target.strip() != "":
                targets.setdefault(example.source.strip(), []).append(example.target.strip())
        # Drawn from every occurrence, so that a more common translation is likelier to be picked.
        self._translations = {source: rng.choice(found) for source, found in targets.items()}

    def translate(self, source: str) -> Optional[str]:
        return self._translations.get(source.strip())


class LengthRatio:
    """How many target tokens a corpus has per source token, which estimates a translation's length before it exists."""

    def __init__(self, examples: Sequence[Example], token_counter: TokenCounter) -> None:
        self._ratio: Optional[float] = None
        self._has_training_corpus = False
        if len(examples) == 0:
            return
        source_tokens = token_counter.count_tokens("\n".join(example.source for example in examples))
        target_tokens = token_counter.count_tokens("\n".join(example.target for example in examples))
        if source_tokens is not None:
            self._has_training_corpus = True
            if target_tokens is not None:
                self._ratio = target_tokens / source_tokens

    def scale(self, source_tokens: int) -> int:
        return round(source_tokens * (1.0 if self._ratio is None else self._ratio))

    def describe(self) -> str:
        if not self._has_training_corpus:
            return "1 target token per source token, as there is no training corpus to measure"
        return f"{self._ratio:.2f} target tokens per source token, as in the training corpus"


@dataclass(frozen=True)
class CorpusPair:
    """The source and target files of one parallel corpus."""

    src_path: Path
    trg_path: Path

    def exists(self) -> bool:
        return self.src_path.is_file() and self.trg_path.is_file()

    def read(self) -> Optional[Tuple[List[str], List[str]]]:
        return read_parallel_text_pairs(self.src_path, self.trg_path)

    def describe(self) -> str:
        return f"{self.src_path} and {self.trg_path}"


class CorpusPairProvider(ABC):
    """Names the corpus to draw examples from, when asked rather than up front, since the files
    are written by a preprocess step that runs after the config is built."""

    @abstractmethod
    def get_corpus_pair(self) -> CorpusPair: ...


class FixedCorpusPairProvider(CorpusPairProvider):
    def __init__(self, corpus_pair: CorpusPair) -> None:
        self._corpus_pair = corpus_pair

    def get_corpus_pair(self) -> CorpusPair:
        return self._corpus_pair


class PreferredCorpusPairProvider(CorpusPairProvider):
    def __init__(self, preferred: CorpusPair, fallback: CorpusPair) -> None:
        self._preferred = preferred
        self._fallback = fallback

    def get_corpus_pair(self) -> CorpusPair:
        return self._preferred if self._preferred.exists() else self._fallback


class ExamplePool:
    """The parallel corpus that few-shot examples are drawn from, and its retrieval index."""

    def __init__(self, corpus_provider: CorpusPairProvider, retriever: ExampleRetriever) -> None:
        self._corpus_provider = corpus_provider
        self._retriever = retriever
        self._examples: Optional[List[Example]] = None
        self._fitted = False
        # Reentrant because fitting the index reads the corpus through the same lock.
        self._lock = threading.RLock()

    def __len__(self) -> int:
        return len(self.all_examples())

    def all_examples(self) -> List[Example]:
        # Read on first use rather than in __init__, so num_examples: 0 never touches the corpus.
        with self._lock:
            if self._examples is None:
                corpus_pair = self._corpus_provider.get_corpus_pair()
                lines = corpus_pair.read()
                if lines is None:
                    raise RuntimeError(
                        f"num_examples > 0 requires the training corpus at {corpus_pair.describe()}. "
                        "Run preprocessing (--preprocess) first."
                    )
                self._examples = [Example(source=s, target=t) for s, t in zip(*lines)]
            return self._examples

    def summarize(self) -> "ExamplePoolSummary":
        return ExamplePoolSummary(len(self), self._retriever.method)

    def ensure_available(self) -> None:
        """Read the corpus now, so a missing one is reported before an expensive step starts."""
        self.all_examples()

    def covers_whole_pool(self, k: int) -> bool:
        return k > 0 and k >= len(self)

    def select(self, query: str, k: int, pool_index: Optional[int] = None) -> List[Example]:
        """Selects the k most relevant examples for `query`, optionally excluding the example at `pool_index`.
        If k < pool size, the examples are returned in order of relevance; otherwise, corpus order."""

        if k <= 0 or len(self) == 0:
            return []
        if self.covers_whole_pool(k):
            # Every example fits, so keep them in corpus order and never build an index.
            return [ex for i, ex in enumerate(self.all_examples()) if i != pool_index]
        retriever = self.get_retriever()
        if pool_index is None:
            ranked = retriever.rank(query, k)
        else:
            ranked = retriever.rank_excluding(self.all_examples()[pool_index].source, pool_index, k)
        return [self.all_examples()[i] for i in reversed(ranked)]

    def create_target_language_profile(self) -> "TargetLanguageProfile":
        return TargetLanguageProfile(example.target for example in self.all_examples())

    def create_translation_memory(self, rng: random.Random) -> "TranslationMemory":
        return TranslationMemory(self.all_examples(), rng)

    def create_length_ratio(self, token_counter: TokenCounter) -> "LengthRatio":
        return LengthRatio(self.all_examples(), token_counter)

    def get_retriever(self) -> ExampleRetriever:
        with self._lock:
            if not self._fitted:
                self._retriever.fit(self.all_examples())
                self._fitted = True
            return self._retriever

    def save_index(self, directory: Path) -> None:
        self.get_retriever().save(directory)

    def load_index(self, directory: Path) -> bool:
        """Adopt a previously saved index, or report that one has to be built."""
        with self._lock:
            if not self._retriever.load(directory, len(self)):
                return False
            self._fitted = True
            return True
