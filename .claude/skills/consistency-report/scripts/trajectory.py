"""Compiles a project's consistency trajectory from snapshot experiments, each scored against the same baselines."""

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import numpy as np


def read(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trajectory_dir", type=Path)
    parser.add_argument("project")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    snapshots = sorted(p for p in args.trajectory_dir.glob(f"{args.project}.*") if (p / "consistency").is_dir())
    summary_rows = []
    book_series: Dict[str, Dict[str, float]] = {}
    for snapshot in snapshots:
        date = snapshot.name.split(".", 1)[1]
        [report] = [p for p in (snapshot / "consistency").iterdir() if p.is_dir()]
        verses = len(read(report / "verses.tsv"))
        project = {(row["indicator"], row["level"]): row for row in read(report / "project.tsv")}
        row = {"snapshot": date, "verses": verses}
        for indicator in ("score", "key_terms"):
            for level in ("book", "chapter"):
                p = project.get((indicator, level), {})
                prefix = f"{indicator}_{level}"
                row[f"{prefix}_sd"] = p.get("deviation_sd", "")
                row[f"{prefix}_evenness"] = p.get("evenness", "")
                row[f"{prefix}_below_share"] = p.get("below_expected_share", "")
        summary_rows.append(row)
        for book in read(report / "books.tsv"):
            if book["deviation"]:
                book_series.setdefault(book["book"], {})[date] = float(book["deviation"])

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f"{args.project}_trajectory.tsv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary_rows)
    dates = [r["snapshot"] for r in summary_rows]
    with (args.output / f"{args.project}_book_trajectories.tsv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t", lineterminator="\n")
        writer.writerow(["book"] + dates)
        for book, series in book_series.items():
            writer.writerow([book] + [f"{series[d]:.3f}" if d in series else "" for d in dates])

    for indicator in ("score", "key_terms"):
        print(
            f"\n[{indicator}] snapshot  verses  book sd (evenness)            chapter sd (evenness)          "
            "books below / chapters below"
        )
        for r in summary_rows:
            b, c = f"{indicator}_book", f"{indicator}_chapter"
            print(
                f"  {r['snapshot']}  {r['verses']:>6}  {r[b + '_sd']} ({r[b + '_evenness']:<22}) {r[c + '_sd']} "
                f"({r[c + '_evenness']:<22}) {r[b + '_below_share']} / {r[c + '_below_share']}"
            )
    # Books present in the first and last snapshot show whether revision made them more or less consistent.
    first, last = dates[0], dates[-1]
    changes = {b: s[last] - s[first] for b, s in book_series.items() if first in s and last in s}
    if changes:
        values = np.array(list(changes.values()))
        print(
            f"\n{len(changes)} books in both {first} and {last}: deviation change mean {values.mean():+.3f}, "
            f"{(values > 0).sum()} rose, {(values < 0).sum()} fell"
        )
        ordered = sorted(changes.items(), key=lambda kv: kv[1])
        print("  fell most:", ", ".join(f"{b} {d:+.3f}" for b, d in ordered[:5]))
        print("  rose most:", ", ".join(f"{b} {d:+.3f}" for b, d in ordered[-5:]))


if __name__ == "__main__":
    main()
