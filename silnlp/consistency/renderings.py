from collections import Counter
from typing import Dict, Iterable, List, Sequence, Set, Tuple


class RenderingMatcher:
    """Finds renderings in tokenized text, tolerating inflectional suffixes on each token."""

    def __init__(self, renderings: Iterable[Tuple[str, ...]]) -> None:
        # Indexed by a fixed-length prefix, which an inflected form shares with its rendering whatever the suffix.
        self._by_prefix: Dict[str, List[Tuple[str, ...]]] = {}
        for rendering in renderings:
            if len(rendering) > 0:
                self._by_prefix.setdefault(rendering[0][:3], []).append(rendering)

    def found(self, tokens: Sequence[str]) -> Set[Tuple[str, ...]]:
        found = set()
        for start, token in enumerate(tokens):
            for rendering in self._by_prefix.get(token[:3], ()):
                window = tokens[start : start + len(rendering)]
                if len(window) == len(rendering) and all(self.matches(t, r) for t, r in zip(window, rendering)):
                    found.add(rendering)
        return found

    # Short renderings must match whole with few extra letters, since their letters are often an inflectional prefix
    # shared by many words; longer ones may lose two final letters and add three.
    def matches(self, token: str, rendering_token: str) -> bool:
        length = len(rendering_token)
        stem = rendering_token if length <= 5 else rendering_token[:-2]
        extra = 0 if length <= 3 else 2 if length <= 5 else 3
        return token.startswith(stem) and len(token) - length <= extra


class RenderingGroups:
    """Groups the renderings of one word or term that share an inflected first word, largest group first: within
    one term, "kwang", "kwangi" and "kwang i ham" are one rendering in shorter or longer forms, while spelling
    variants differ in that word's stem."""

    def __init__(self, counts: Counter) -> None:
        self._groups: List[Tuple[str, Counter]] = []
        for rendering, count in counts.most_common():
            first = rendering.split()[0]
            for head, members in self._groups:
                if self._same_word(first, head):
                    members[rendering] += count
                    break
            else:
                self._groups.append((first, Counter({rendering: count})))
        self._groups.sort(key=lambda group: -sum(group[1].values()))

    def is_dominant(self, rendering: str) -> bool:
        return len(self._groups) > 0 and self._same_word(rendering.split()[0], self._groups[0][0])

    def dominant(self) -> str:
        return self._groups[0][1].most_common(1)[0][0] if self._groups else ""

    def dominant_first_word(self) -> str:
        return self._groups[0][0] if self._groups else ""

    def alternatives(self) -> List[Tuple[str, int]]:
        return [(members.most_common(1)[0][0], sum(members.values())) for _, members in self._groups[1:]]

    def _same_word(self, a: str, b: str) -> bool:
        shorter, longer = sorted((a, b), key=len)
        return RenderingMatcher([(shorter,)]).matches(longer, shorter)
