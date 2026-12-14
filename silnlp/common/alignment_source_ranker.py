"""Rank candidate source scriptures for a target by eflomal alignment quality.

Unlike `TargetCoverageFilter`, which keeps sources that *extend* a target's book
coverage, this ranks sources by how well they *align* to the target, which is
what matters when choosing the source language to draft from.
"""

import argparse
import json
import logging
import tempfile
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Tuple

import pandas as pd

from ..alignment.utils import compute_alignment_scores
from .alignment_source_filter import AlignmentSourceFilter, DatedCopies, PartialScriptureStems
from .environment import SilNlpEnv

LOGGER = logging.getLogger(__name__)

_RESULT_COLUMNS = ["target", "source", "mean_align_score"]


def iso_of(stem: str) -> str:
    return stem.split("-", 1)[0]


class DominantScript:
    """Names, as an ISO 15924 code, the script most characters of a text belong to."""

    def __init__(self) -> None:
        # Unicode block starts mapped to an ISO 15924 script code; the last start at or
        # below a character's code point names its script.
        self._starts: List[Tuple[int, str]] = sorted(
            {
                0x0000: "Latn",
                0x0370: "Grek",
                0x0400: "Cyrl",
                0x0590: "Hebr",
                0x0600: "Arab",
                0x0700: "Syrc",
                0x0900: "Deva",
                0x0980: "Beng",
                0x0A00: "Guru",
                0x0A80: "Gujr",
                0x0B00: "Orya",
                0x0B80: "Taml",
                0x0C00: "Telu",
                0x0C80: "Knda",
                0x0D00: "Mlym",
                0x0D80: "Sinh",
                0x0E00: "Thai",
                0x0E80: "Laoo",
                0x0F00: "Tibt",
                0x1000: "Mymr",
                0x10A0: "Geor",
                0x1200: "Ethi",
                0x1400: "Cans",
                0x1780: "Khmr",
                0x1800: "Mong",
                0x1A20: "Lana",
                0x3040: "Jpan",
                0x30A0: "Jpan",
                0x3400: "Hani",
                0x4E00: "Hani",
                0xA900: "Kali",
                0xAC00: "Kore",
            }.items()
        )

    def of(self, text: str) -> str:
        counts: Dict[str, int] = {}
        for char in text:
            if char.isspace() or not char.isalpha():
                continue
            script = self._script_of(ord(char))
            counts[script] = counts.get(script, 0) + 1
        return max(counts, key=counts.get) if counts else "Latn"

    def _script_of(self, code: int) -> str:
        name = "Latn"
        for start, script in self._starts:
            if code < start:
                break
            name = script
        return name


class IsoCanonicalizer:
    """Maps any ISO 639 code (2- or 3-letter, or a tag) to its ISO 639-3 code, from langtags.json."""

    def __init__(self, langtags_file: Path) -> None:
        self._to_iso3: Dict[str, str] = {}
        if not langtags_file.is_file():
            return
        for record in json.loads(langtags_file.read_text(encoding="utf-8")):
            if not isinstance(record, dict) or not record.get("iso639_3"):
                continue
            iso3 = record["iso639_3"]
            for tag in [record.get("tag", "")] + record.get("tags", []):
                self._to_iso3.setdefault(tag, iso3)
                self._to_iso3.setdefault(tag.split("-")[0], iso3)

    def iso3(self, code: str) -> str:
        return self._to_iso3.get(code, code)


class Pivots:
    """High-resource languages kept in every pool, so a strong cross-script source is never dropped.

    Unspaced-script languages (Chinese, Japanese) are deliberately excluded: word alignment can't
    tokenize them, and character-segmenting only them yields scores not comparable with word-level ones.
    """

    def __init__(self) -> None:
        self._isos = frozenset(
            {"en", "eng", "es", "spa", "fr", "fra", "pt", "por", "ru", "rus", "hi", "hin",
             "ar", "arb", "id", "ind", "sw", "swh", "ne", "npi"}
        )

    def includes(self, iso: str) -> bool:
        return iso in self._isos


class LanguageRegions:
    """Answers whether two ISO codes share a country/macro-region or a language family."""

    def __init__(self, families_file: Path, canonicalizer: IsoCanonicalizer) -> None:
        data = json.loads(families_file.read_text(encoding="utf-8"))
        self._canon = canonicalizer
        self._country: Dict[str, str] = {row["isoCode"]: row.get("langCountry", "") for row in data}
        self._family: Dict[str, str] = {row["isoCode"]: row.get("languageFamily", "") for row in data}
        self._regions = [
            {"India", "Nepal", "Bangladesh", "Pakistan", "Sri Lanka", "Bhutan", "Maldives"},
            {"Thailand", "Cambodia", "Laos", "Myanmar", "Viet Nam", "Vietnam"},
            {"China", "Korea, Republic of", "Korea, Democratic People's Republic of", "Japan", "Taiwan"},
        ]

    def same_region(self, a: str, b: str) -> bool:
        country_a, country_b = self._country_of(a), self._country_of(b)
        if country_a and country_a == country_b:
            return True
        return any(country_a in countries and country_b in countries for countries in self._regions)

    def same_family(self, a: str, b: str) -> bool:
        family_a = self._family.get(self._canon.iso3(a), "")
        return bool(family_a) and family_a == self._family.get(self._canon.iso3(b), "")

    def _country_of(self, code: str) -> str:
        return self._country.get(self._canon.iso3(code), "")


class LangtagsScripts:
    """Default ISO 15924 script per ISO code, resolved from langtags.json."""

    def __init__(self, langtags_file: Path) -> None:
        self._exact_tag: Dict[str, str] = {}
        self._tags_member: Dict[str, str] = {}
        self._iso_scriptless: Dict[str, str] = {}
        self._loaded = False
        if not langtags_file.is_file():
            LOGGER.warning(f"langtags file not found at {langtags_file}; script prefilter disabled.")
            return
        for record in json.loads(langtags_file.read_text(encoding="utf-8")):
            if not isinstance(record, dict) or record.get("tag", "").startswith("_"):
                continue
            script, tag, iso = record.get("script"), record.get("tag", ""), record.get("iso639_3", "")
            self._exact_tag.setdefault(tag, script)
            for alias in record.get("tags", []):
                self._tags_member.setdefault(alias, script)
            if iso:
                parts = tag.split("-")
                if len(parts) == 1 or (len(parts) == 2 and len(parts[1]) != 4):
                    self._iso_scriptless.setdefault(iso, script)
        self._loaded = True

    def matches(self, iso: str, script: str) -> bool:
        resolved = self._script(iso)
        return resolved is not None and resolved == script

    def in_scripts(self, iso: str, scripts: FrozenSet[str]) -> bool:
        resolved = self._script(iso)
        return resolved is not None and resolved in scripts

    def _script(self, iso: str) -> Optional[str]:
        if not self._loaded:
            return None
        return self._exact_tag.get(iso) or self._tags_member.get(iso) or self._iso_scriptless.get(iso)


class VerseStats:
    """Per-extract book verse counts and the canonical completeness they are measured against."""

    def __init__(self, counts_file: Path, complete_file: Path) -> None:
        counts = pd.read_csv(counts_file, index_col="file")
        counts = counts[~counts.index.duplicated(keep="first")]
        complete_rows = pd.read_csv(complete_file, index_col="book")
        self._books = [b for b in complete_rows.index if b in counts.columns]
        self._counts = counts[self._books].fillna(0).astype(int)
        self._complete = complete_rows.loc[self._books].sum(axis=1).astype(int)
        self._complete_fraction = 0.98

    def known(self, stem: str) -> bool:
        return stem in self._counts.index

    def has_book_complete(self, stem: str, book: str) -> bool:
        return book in self._books and self._counts.loc[stem, book] >= self._complete_fraction * self._complete[book]

    def complete_book_count(self, stem: str) -> int:
        row = self._counts.loc[stem]
        return int(sum(row[b] >= self._complete_fraction * self._complete[b] for b in self._books))

    def total(self, stem: str) -> int:
        return int(self._counts.loc[stem].sum())

    def overlap(self, a: str, b: str) -> int:
        return int(pd.concat([self._counts.loc[a], self._counts.loc[b]], axis=1).min(axis=1).sum())


class CandidateGate:
    """Selects extracts usable as a draft source for one target, one best extract per language."""

    def __init__(
        self, stats: VerseStats, canonicalizer: IsoCanonicalizer, min_overlap: int, min_complete_books: int
    ) -> None:
        self._stats = stats
        self._canon = canonicalizer
        self._min_overlap = min_overlap
        self._min_complete_books = min_complete_books

    def sources_for(self, target: str, candidates: List[str]) -> List[str]:
        if not self._stats.known(target):
            LOGGER.warning(f"{target} is not in the verse-count cache; cannot select sources for it.")
            return []
        target_language = self._canon.iso3(iso_of(target))
        best_per_language: Dict[str, str] = {}
        for c in candidates:
            language = self._canon.iso3(iso_of(c))
            if (
                language == target_language
                or not self._stats.known(c)
                or not self._stats.has_book_complete(c, "RUT")
                or self._stats.complete_book_count(c) < self._min_complete_books
                or self._stats.overlap(target, c) < self._min_overlap
            ):
                continue
            current = best_per_language.get(language)
            if current is None or self._stats.complete_book_count(c) > self._stats.complete_book_count(current):
                best_per_language[language] = c
        return list(best_per_language.values())


class TargetGate:
    """Accepts an extract as a draft target when it has enough verses and a complete Ruth."""

    def __init__(self, stats: VerseStats, min_verses: int) -> None:
        self._stats = stats
        self._min_verses = min_verses

    def is_target(self, stem: str) -> bool:
        return (
            self._stats.known(stem)
            and self._stats.total(stem) >= self._min_verses
            and self._stats.has_book_complete(stem, "RUT")
        )


class CandidatePrioritizer:
    """Caps the pool to the most promising sources before the costly alignment step."""

    def __init__(self, regions: LanguageRegions, scripts: LangtagsScripts, pivots: Pivots, cap: int) -> None:
        self._regions = regions
        self._scripts = scripts
        self._pivots = pivots
        self._cap = cap

    def top(self, target_iso: str, target_script: str, sources: List[str]) -> List[str]:
        if len(sources) <= self._cap:
            return sources
        ranked = sorted(sources, key=lambda s: self._score(target_iso, target_script, s), reverse=True)
        return ranked[: self._cap]

    def _score(self, target_iso: str, target_script: str, source: str) -> float:
        source_iso = iso_of(source)
        score = 0.0
        if self._scripts.matches(source_iso, target_script):
            score += 2.0
        if self._regions.same_region(target_iso, source_iso):
            score += 3.0
        if self._regions.same_family(target_iso, source_iso):
            score += 1.0
        if self._pivots.includes(source_iso):
            score += 2.5
        return score


class Segmenter:
    """Splits text into characters when its verses hold too few whitespace tokens for word alignment."""

    def __init__(self, min_tokens_per_verse: float = 8.0) -> None:
        self._min = min_tokens_per_verse

    def needs_segmenting(self, lines: List[str]) -> bool:
        nonblank = [line for line in lines if line.strip()]
        if not nonblank:
            return False
        return sum(len(line.split()) for line in nonblank) / len(nonblank) < self._min

    def apply(self, lines: List[str]) -> List[str]:
        return [" ".join(line.replace(" ", "")) for line in lines]


class EflomalRanker:
    """Scores each candidate source by its mean eflomal alignment to the target's shared verses."""

    def __init__(self, scripture_dir: Path, segmenter: Segmenter, sample_size: int = 6000) -> None:
        self._scripture_dir = scripture_dir
        self._segmenter = segmenter
        self._sample_size = sample_size

    def score_all(self, target_lines: List[str], sources: List[str]) -> Dict[str, float]:
        # One segmentation decision per target, applied to both sides, so scores stay comparable
        # across candidates. An unspaced source against a spaced target then stays unsegmented and
        # scores near zero, rather than being character-split into a spuriously high score.
        segment = self._segmenter.needs_segmenting([t for t in target_lines if t.strip()][: self._sample_size])
        scores: Dict[str, float] = {}
        for source in sources:
            source_lines = (self._scripture_dir / f"{source}.txt").read_text(encoding="utf-8").splitlines()
            scores[source] = self._score(target_lines, source_lines, segment)
            LOGGER.info(f"  {source}: {scores[source]:.4f}")
        return scores

    def _score(self, target_lines: List[str], source_lines: List[str], segment: bool) -> float:
        shared = [(s, t) for s, t in zip(source_lines, target_lines) if s.strip() and t.strip()][: self._sample_size]
        if not shared:
            return 0.0
        src = [s for s, _ in shared]
        trg = [t for _, t in shared]
        if segment:
            src = self._segmenter.apply(src)
            trg = self._segmenter.apply(trg)
        with tempfile.TemporaryDirectory() as td:
            src_path, trg_path = Path(td) / "src.txt", Path(td) / "trg.txt"
            src_path.write_text("\n".join(src) + "\n", encoding="utf-8")
            trg_path.write_text("\n".join(trg) + "\n", encoding="utf-8")
            scores = compute_alignment_scores(src_path, trg_path, aligner_id="eflomal")
        return sum(scores) / len(scores) if scores else 0.0


class SourceRanker:
    """Finds, caps and alignment-ranks the candidate sources for a target."""

    def __init__(
        self,
        scripture_dir: Path,
        source_filter: AlignmentSourceFilter,
        gate: CandidateGate,
        prioritizer: CandidatePrioritizer,
        ranker: EflomalRanker,
        dominant_script: DominantScript,
    ) -> None:
        self._scripture_dir = scripture_dir
        self._filter = source_filter
        self._gate = gate
        self._prioritizer = prioritizer
        self._ranker = ranker
        self._dominant = dominant_script

    def rank(self, target: str) -> pd.DataFrame:
        target_path = self._scripture_dir / f"{target}.txt"
        if not target_path.is_file():
            LOGGER.warning(f"{target}.txt not found in {self._scripture_dir}; skipping.")
            return pd.DataFrame(columns=_RESULT_COLUMNS)
        target_lines = target_path.read_text(encoding="utf-8").splitlines()
        target_script = self._dominant.of("".join(line for line in target_lines if line.strip())[:30000])

        files = self._filter.keep_useful([f for f in self._scripture_dir.glob("*.txt") if f.stem != target])
        gated = self._gate.sources_for(target, [f.stem for f in files])
        capped = self._prioritizer.top(iso_of(target), target_script, gated)
        LOGGER.info(f"{target} ({target_script}): {len(gated)} gated candidates, aligning {len(capped)} after cap")
        if not capped:
            return pd.DataFrame(columns=_RESULT_COLUMNS)

        scores = self._ranker.score_all(target_lines, capped)
        rows = [{"target": target, "source": s, "mean_align_score": score} for s, score in scores.items()]
        return pd.DataFrame(rows, columns=_RESULT_COLUMNS).sort_values("mean_align_score", ascending=False).reset_index(
            drop=True
        )


def build_ranker(environment: SilNlpEnv, langtags_file: Path, cap: int, min_overlap: int) -> SourceRanker:
    counts_dir = environment.mt_experiments_dir / "verse_counts"
    stats = VerseStats(counts_dir / "verse_counts.csv", counts_dir / "complete_counts.csv")
    canonicalizer = IsoCanonicalizer(langtags_file)
    regions = LanguageRegions(environment.assets_dir / "languageFamilies.json", canonicalizer)
    prioritizer = CandidatePrioritizer(regions, LangtagsScripts(langtags_file), Pivots(), cap=cap)
    gate = CandidateGate(stats, canonicalizer, min_overlap=min_overlap, min_complete_books=59)
    ranker = EflomalRanker(environment.mt_scripture_dir, Segmenter())
    source_filter = AlignmentSourceFilter(PartialScriptureStems(), DatedCopies(keep_latest=True))
    return SourceRanker(environment.mt_scripture_dir, source_filter, gate, prioritizer, ranker, DominantScript())


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank candidate source scriptures for a target by eflomal alignment.")
    parser.add_argument("targets", nargs="+", help="Target extracts, named <iso>-<project>")
    parser.add_argument("--cap", type=int, default=32, help="Max candidates to align per target")
    parser.add_argument("--min-overlap", type=int, default=6000, help="Minimum shared verses with the target")
    parser.add_argument("--langtags", type=str, default=None, help="langtags.json path (defaults to the shipped asset)")
    parser.add_argument("--out", type=str, default=None, help="CSV path for the ranked results")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    environment = SilNlpEnv.create_standard_environment()
    langtags_file = Path(args.langtags) if args.langtags else environment.assets_dir / "langtags.json"
    ranker = build_ranker(environment, langtags_file, args.cap, args.min_overlap)

    results = pd.concat([ranker.rank(target) for target in args.targets], ignore_index=True)
    for target in args.targets:
        best = results[results["target"] == target].head(1)
        if not best.empty:
            LOGGER.info(f"BEST {target} <- {best.iloc[0]['source']} ({best.iloc[0]['mean_align_score']:.4f})")
        else:
            LOGGER.info(f"BEST {target} <- (no qualifying source)")
    if args.out:
        results.to_csv(args.out, index=False)
        LOGGER.info(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
