"""Reconstructs a Paratext project as it stood at past dates and extracts each snapshot as a corpus file.

Run with the silnlp environment; Mercurial runs through the separate Python given as hg_python. The repo must be a
local clone, because each snapshot updates its working copy.
"""

import argparse
import shutil
import subprocess
from pathlib import Path

from machine.scripture import book_id_to_number

from silnlp.common.paratext import extract_project


# Some old revisions have an \id line without a book code; the code is also in the file name (e.g. 531THUTR.SFM).
def repair_book_ids(repo: Path) -> None:
    for path in repo.glob("*.SFM"):
        text = path.read_text(encoding="utf-8-sig")
        first, _, rest = text.partition("\n")
        parts = first.split()
        if len(parts) >= 1 and parts[0] == "\\id" and (len(parts) < 2 or book_id_to_number(parts[1]) == 0):
            code = path.name[2:5].upper()
            path.write_text("\\id " + code + " " + " ".join(parts[1:]) + "\n" + rest, encoding="utf-8")
            print(f"  repaired the id line of {path.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path, help="Local copy of the project, with its .hg folder")
    parser.add_argument("hg_python", type=Path, help="Python with Mercurial installed")
    parser.add_argument("scripture_dir", type=Path)
    parser.add_argument("current_project", type=Path, help="The live project, for settings files older revisions lack")
    parser.add_argument("dates", nargs="+", help="YYYY-MM-DD; each snapshot is the last revision before the date")
    args = parser.parse_args()

    for date in args.dates:
        # Revision numbers follow arrival order, and send/receive pulls in old offline commits late, so sort by date.
        hg = [
            str(args.hg_python),
            "-c",
            "import sys; from mercurial import dispatch; sys.argv=['hg']+sys.argv[1:]; dispatch.run()",
        ]
        subprocess.run(
            hg + ["update", "-R", str(args.repo), "--clean", "-r", f"last(sort(date('<{date}'), date))"], check=True
        )
        revision_date = subprocess.run(
            hg + ["log", "-R", str(args.repo), "-r", ".", "--template", "{date|shortdate}"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        # Settings weren't versioned in early revisions; they only define naming, language and versification.
        for name in ("Settings.xml", "custom.vrs"):
            if not (args.repo / name).exists() and (args.current_project / name).exists():
                shutil.copyfile(args.current_project / name, args.repo / name)
        repair_book_ids(args.repo)
        out_dir = args.repo.parent / f"extract_{args.repo.name}_{date}"
        out_dir.mkdir(exist_ok=True)
        corpus, verses, lines, _ = extract_project(args.repo, out_dir)
        target = args.scripture_dir / f"{corpus.stem}_snap{date[:7]}.txt"
        shutil.copyfile(corpus, target)
        print(f"{date}: revision of {revision_date}, {verses} verses -> {target.name}")


if __name__ == "__main__":
    main()
