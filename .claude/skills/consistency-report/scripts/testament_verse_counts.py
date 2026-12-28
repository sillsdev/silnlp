"""Counts drafted verses per testament in a Paratext Mercurial repo at each given date, to date the project's phases.

Run with a Python that has Mercurial installed. Drafting ends when a testament's count stops growing; edits after
that are revision.
"""

import argparse
import calendar
import re
import time

from mercurial import hg
from mercurial import ui as uimod

# Paratext book file numbers: 01-39 OT, 41-67 NT (40 is unused).
TESTAMENTS = {
    "OT": re.compile(r"^(0[1-9]|[1-3][0-9])[A-Z0-9]{3}"),
    "NT": re.compile(r"^(4[1-9]|5[0-9]|6[0-7])[A-Z0-9]{3}"),
}
# A verse counts as drafted when it has more than a few characters of text.
VERSE = re.compile(r"\\v [0-9]+\S* ([^\r\n]*)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="Local clone of the project's Mercurial repo")
    parser.add_argument("dates", nargs="+", help="YYYY-MM-DD; counts the last revision by commit date before each")
    args = parser.parse_args()

    repo = hg.repository(uimod.ui.load(), args.repo.encode())
    # Revision numbers follow arrival order, and send/receive pulls in old offline commits late, so pick by date.
    dated = sorted((repo[r].date()[0], r) for r in repo)
    print("date\trevision\tOT\tNT")
    for d in args.dates:
        limit = calendar.timegm(time.strptime(d, "%Y-%m-%d"))
        earlier = [(t, r) for t, r in dated if t < limit]
        if not earlier:
            print(f"{d}\t-\t0\t0")
            continue
        ctx = repo[max(earlier)[1]]
        counts = {"OT": 0, "NT": 0}
        for name in ctx.manifest():
            for testament, pattern in TESTAMENTS.items():
                if pattern.match(name.decode()):
                    text = ctx[name].data().decode("utf-8", "replace")
                    counts[testament] += sum(1 for m in VERSE.finditer(text) if len(m.group(1).strip()) > 3)
        print(f"{d}\t{ctx.rev()}\t{counts['OT']}\t{counts['NT']}")


if __name__ == "__main__":
    main()
