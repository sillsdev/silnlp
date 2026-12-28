from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from machine.scripture import VerseRef


@dataclass(frozen=True)
class VerseSegment:
    first_vref: VerseRef
    last_vref: VerseRef
    target: str
    sources: Dict[str, str]

    def reference(self) -> str:
        if self.first_vref == self.last_vref:
            return str(self.first_vref)
        return str(VerseRef.from_range(self.first_vref, self.last_vref))


class _LineSpans:
    """The verse spans of one extracted corpus file, where a "<range>" line extends the span above it."""

    def __init__(self, lines: Sequence[str]) -> None:
        range_marker = "<range>"
        self._spans: List[Tuple[int, int, str]] = []
        for index, line in enumerate(lines):
            line = line.strip()
            if line == range_marker and len(self._spans) > 0:
                start, _, text = self._spans[-1]
                self._spans[-1] = (start, index, text)
            else:
                self._spans.append((index, index, "" if line in ("...", range_marker) else line))
        self._span_index_by_start = {start: i for i, (start, _, _) in enumerate(self._spans)}

    def __iter__(self):
        return iter(self._spans)

    def text_covering(self, start: int, end: int) -> Optional[str]:
        # A source can only be paired with a target span made up of whole source spans; a source range that
        # straddles the target span's boundary has no text that corresponds to the target alone.
        span_index = self._span_index_by_start.get(start)
        if span_index is None:
            return None
        texts: List[str] = []
        while span_index < len(self._spans):
            _, span_end, text = self._spans[span_index]
            if span_end > end:
                return None
            if len(text) > 0:
                texts.append(text)
            if span_end == end:
                return " ".join(texts) if len(texts) > 0 else None
            span_index += 1
        return None


class VerseSegmenter:
    def __init__(self, vrefs: Sequence[VerseRef]) -> None:
        self._vrefs = vrefs

    def segment(self, target_lines: Sequence[str], source_lines: Dict[str, Sequence[str]]) -> List[VerseSegment]:
        source_spans = {name: _LineSpans(lines) for name, lines in source_lines.items()}
        segments: List[VerseSegment] = []
        for start, end, target in _LineSpans(target_lines):
            if len(target) == 0 or end >= len(self._vrefs):
                continue
            sources: Dict[str, str] = {}
            for name, spans in source_spans.items():
                source = spans.text_covering(start, end)
                if source is not None:
                    sources[name] = source
            if len(sources) > 0:
                segments.append(VerseSegment(self._vrefs[start], self._vrefs[end], target, sources))
        return segments
