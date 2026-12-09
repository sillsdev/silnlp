import itertools
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

from machine.scripture import ORIGINAL_VERSIFICATION, VerseRef

from ...common.corpus import (
    Term,
    get_terms,
    get_terms_glosses_path,
    get_terms_metadata_path,
    get_terms_renderings_path,
    get_terms_vrefs_path,
    load_corpus,
)
from ...common.environment import SilNlpEnv
from .alignment import AlignedVerse
from .renderings import RenderingGroups, RenderingMatcher


class TermList:
    """The Major Biblical Terms with English glosses, and a project's curated renderings when it has them."""

    def __init__(self, terms: Sequence[Term]) -> None:
        self._terms = terms

    @staticmethod
    def load(environment: SilNlpEnv, iso: str, project: str) -> "TermList":
        renderings_path = get_terms_renderings_path(iso, project, environment)
        if renderings_path is not None and "-Major-" in renderings_path.name:
            return TermList(list(get_terms(renderings_path, "en", environment).values()))
        metadata = load_corpus(get_terms_metadata_path("Major", environment=environment))
        glosses = load_corpus(get_terms_glosses_path("Major", "en", environment))
        vrefs = load_corpus(get_terms_vrefs_path("Major", environment))
        terms = []
        for metadata_line, glosses_line, vrefs_line in itertools.zip_longest(metadata, glosses, vrefs):
            if not metadata_line:
                continue
            term_id, cat, domain = metadata_line.split("\t", maxsplit=3)
            terms.append(
                Term(
                    f"Major:{term_id}",
                    cat,
                    domain,
                    glosses_line.split("\t") if glosses_line else [],
                    [],
                    (
                        {VerseRef.from_string(v, ORIGINAL_VERSIFICATION) for v in vrefs_line.split("\t")}
                        if vrefs_line
                        else set()
                    ),
                )
            )
        return TermList(terms)

    def __iter__(self):
        return iter(self._terms)


class GlossMatcher:
    """Finds a gloss in tokenized English, allowing inflectional endings ("apostle" matches "apostles")."""

    def positions(self, tokens: Sequence[str], glosses: Sequence[str]) -> List[int]:
        for gloss in glosses:
            gloss_tokens = gloss.lower().split()
            for start in range(len(tokens) - len(gloss_tokens) + 1):
                if all(self._matches(tokens[start + i], g) for i, g in enumerate(gloss_tokens)):
                    return list(range(start, start + len(gloss_tokens)))
        return []

    def _matches(self, token: str, gloss_token: str) -> bool:
        if token == gloss_token:
            return True
        return len(gloss_token) >= 3 and token.startswith(gloss_token) and len(token) - len(gloss_token) <= 3


class KeyTermResult:
    def __init__(self) -> None:
        self._per_verse: Dict[int, List[int]] = defaultdict(lambda: [0, 0])
        self._term_rows: List[List[str]] = []
        self._name_variant_rows: List[List[str]] = []
        self._occurrence_rows: List[List[str]] = []

    def add_term(
        self,
        term: Term,
        occurrences: List[Tuple[int, str, Optional[str], str]],
        groups: RenderingGroups,
        approved_count: Optional[int],
    ) -> None:
        verdicts = Counter(verdict for _, _, _, verdict in occurrences)
        for index, reference, rendering, verdict in occurrences:
            self._occurrence_rows.append([reference, term.id, term.glosses[0], term.cat, verdict, rendering or ""])
            if verdict != "unaligned":
                self._per_verse[index][0] += int(verdict == "consistent")
                self._per_verse[index][1] += 1
        judged = verdicts["consistent"] + verdicts["other"]
        alternatives = groups.alternatives()
        examples = {
            alternative: ", ".join(
                r for _, r, rendering, verdict in occurrences if verdict == "other" and rendering == alternative
            )
            for alternative, _ in alternatives[:3]
        }
        alternatives_cell = "; ".join(f"{a} ({n}: {examples.get(a, '')})" for a, n in alternatives[:3])
        consistency = f"{verdicts['consistent'] / judged:.3f}" if judged else ""
        self._term_rows.append(
            [
                term.id,
                term.glosses[0],
                term.cat,
                str(len(occurrences)),
                groups.dominant(),
                str(verdicts["consistent"]),
                str(verdicts["other"]),
                str(verdicts["unaligned"]),
                consistency,
                "" if approved_count is None else str(approved_count),
                alternatives_cell,
            ]
        )
        # Proper names should be spelled one way, so a second spelling used more than once is worth checking.
        if term.cat == "PN" and any(n >= 2 for _, n in alternatives):
            self._name_variant_rows.append(
                [term.glosses[0], groups.dominant(), str(verdicts["consistent"]), alternatives_cell]
            )

    def for_verse(self, index: int) -> Optional[Tuple[float, float]]:
        consistent, judged = self._per_verse.get(index, (0, 0))
        return (consistent / judged, float(judged)) if judged > 0 else None

    def term_rows(self) -> List[List[str]]:
        return self._term_rows

    def name_variant_rows(self) -> List[List[str]]:
        return self._name_variant_rows

    def occurrence_rows(self) -> List[List[str]]:
        return self._occurrence_rows


class KeyTermConsistency:
    """How uniformly each Major Biblical Term is rendered across its occurrences. Each term is located in the aligned
    source through its glosses; the target words aligned to it are its rendering there. An occurrence is consistent
    when it uses the term's dominant rendering or a curated (approved) one."""

    def __init__(self, terms: TermList, min_occurrences: int = 2) -> None:
        self._terms = terms
        self._min_occurrences = min_occurrences
        self._gloss_matcher = GlossMatcher()

    def analyse(self, vrefs: Sequence[Sequence[VerseRef]], verses: Sequence[AlignedVerse]) -> KeyTermResult:
        index_by_verse: Dict[str, int] = {}
        for index, verse_refs in enumerate(vrefs):
            for vref in verse_refs:
                index_by_verse[str(vref)] = index
        result = KeyTermResult()
        for term in self._terms:
            if len(term.glosses) == 0:
                continue
            found: List[Tuple[int, str, Optional[str]]] = []
            for index in sorted({index_by_verse[str(v)] for v in term.vrefs if str(v) in index_by_verse}):
                positions = self._gloss_matcher.positions(verses[index].source, term.glosses)
                if positions:
                    found.append((index, str(vrefs[index][0]), verses[index].target_phrase(positions)))
            counts = Counter(rendering for _, _, rendering in found if rendering)
            if len(found) < self._min_occurrences or len(counts) == 0:
                continue
            groups = RenderingGroups(counts)
            approved = [
                tuple(r.replace("*", "").lower().split()) for r in term.renderings if r.replace("*", "").strip()
            ]
            approved_matcher = RenderingMatcher(approved) if approved else None
            dominant_matcher = RenderingMatcher([(groups.dominant_first_word(),)])
            occurrences = []
            approved_count = 0
            for index, reference, rendering in found:
                tokens = verses[index].target
                has_approved = approved_matcher is not None and len(approved_matcher.found(tokens)) > 0
                approved_count += int(has_approved)
                if (
                    has_approved
                    or len(dominant_matcher.found(tokens)) > 0
                    or (rendering and groups.is_dominant(rendering))
                ):
                    verdict = "consistent"
                elif rendering:
                    verdict = "other"
                else:
                    verdict = "unaligned"
                occurrences.append((index, reference, rendering, verdict))
            result.add_term(term, occurrences, groups, approved_count if approved_matcher is not None else None)
        return result
