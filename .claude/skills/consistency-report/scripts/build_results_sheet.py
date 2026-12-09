"""Builds the report's results spreadsheet (.xlsx) from a consistency check's output folder."""

import argparse
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

BAND_NAMES = {
    "below expected": "Below expected",
    "slightly below": "Slightly below expected",
    "as expected": "As expected",
    "above expected": "Above expected",
    "too few verses": "Too few verses to judge",
}
WIDE_COLUMNS = ("Text", "Other renderings (count: examples)", "Other forms (count: examples)", "Section heading")


def read(results_dir: Path, name: str) -> pd.DataFrame:
    path = results_dir / f"{name}.tsv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, quoting=3)


def number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def band(series: pd.Series) -> pd.Series:
    return series.map(lambda value: BAND_NAMES.get(value, value))


def level_table(frame: pd.DataFrame, unit_columns) -> pd.DataFrame:
    table = pd.DataFrame({label: frame[column] for column, label in unit_columns})
    table["Verses"] = number(frame["verses"])
    table["Words"] = number(frame["words"])
    table["Flagged words"] = number(frame["flagged_words"])
    table["Flagged words per 100"] = number(frame["flagged_per_100"])
    table["Consistency compared with published Bibles"] = band(frame["band"])
    table["Difference from expected score"] = number(frame["deviation"])
    table["Difference: 95% interval low"] = number(frame["deviation_ci_low"])
    table["Difference: 95% interval high"] = number(frame["deviation_ci_high"])
    if "key_terms_band" in frame:
        table["Key-term consistency compared with published Bibles"] = band(frame["key_terms_band"])
    if "missing_content_verses" in frame:
        table["Verses with possibly missing content"] = number(frame["missing_content_verses"])
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path, help="The check's output folder, <experiment>/consistency/<corpus>")
    parser.add_argument("project_name", help='Title for the About tab, e.g. "Alis i Ron (CLA1)"')
    parser.add_argument("output", type=Path, help="The .xlsx to write")
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="CORPUS=NAME",
        help='Reader-facing name of a source, e.g. "en-ESVUS16=ESV"; repeat per source',
    )
    parser.add_argument("--baselines", type=int, default=5, help="How many published Bibles the bands compare with")
    parser.add_argument(
        "--banner",
        default="Draft for review. Not for distribution to the translation team until "
        "the requester has approved it.",
        help="Distribution notice under the title, as in the report",
    )
    args = parser.parse_args()
    source_names = dict(s.split("=", 1) for s in args.source)
    results_dir = args.results_dir

    def source_words(value: str) -> str:
        for code, name in source_names.items():
            value = value.replace(f"{code}:", f"{name}:")
        return value.replace(" | ", "; ")

    tabs = [
        ("Books", level_table(read(results_dir, "books"), [("book", "Book")])),
        ("Chapters", level_table(read(results_dir, "chapters"), [("chapter", "Chapter")])),
    ]
    pericopes = read(results_dir, "pericopes")
    if len(pericopes):
        tabs.append(("Sections", level_table(pericopes, [("passage", "Passage"), ("heading", "Section heading")])))

    verses_raw = read(results_dir, "verses")
    verses = pd.DataFrame(
        {
            "Reference": verses_raw["reference"],
            "Text": verses_raw["text"],
            "Words": number(verses_raw["words"]),
            "Flagged words": number(verses_raw["flagged_words"]),
            "Flagged words (in text order)": verses_raw["flagged_phrases"],
            "Difference from expected score": number(verses_raw["deviation"]),
        }
    )
    has_reverse = "missing_content" in verses_raw
    if has_reverse:
        verses["Possibly missing content"] = verses_raw["missing_content"].map({"1": "Yes", "0": ""})
        verses["Source words least accounted for"] = verses_raw["unexplained_source_words"].map(source_words)
    tabs.append(("Verses", verses))

    words_raw = read(results_dir, "words")
    flagged = words_raw[words_raw["flagged"] == "1"]
    tabs.append(
        (
            "Flagged words",
            pd.DataFrame(
                {
                    "Reference": flagged["reference"],
                    "Word position in verse": number(flagged["word_index"]),
                    "Word": flagged["word"],
                    "Word the model expected": flagged["predicted"],
                }
            ),
        )
    )
    if has_reverse:
        tabs.append(
            (
                "Missing content",
                verses[verses["Possibly missing content"] == "Yes"][
                    ["Reference", "Text", "Source words least accounted for"]
                ],
            )
        )

    terms_raw = read(results_dir, "key_terms")
    if len(terms_raw):
        tabs.append(
            (
                "Key terms",
                pd.DataFrame(
                    {
                        "Term": terms_raw["gloss"],
                        "Biblical Terms ID": terms_raw["term"],
                        "Category": terms_raw["category"],
                        "Occurrences": number(terms_raw["occurrences"]),
                        "Most common rendering": terms_raw["dominant"],
                        "Occurrences with the most common rendering": number(terms_raw["consistent"]),
                        "Occurrences with another rendering": number(terms_raw["other"]),
                        "Occurrences where no rendering was found": number(terms_raw["unaligned"]),
                        "Share with the most common rendering": number(terms_raw["consistency"]),
                        "Occurrences using a rendering approved in Paratext": number(terms_raw["approved"]),
                        "Other renderings (count: examples)": terms_raw["other_renderings"],
                    }
                ).sort_values(["Share with the most common rendering", "Occurrences"], ascending=[True, False]),
            )
        )
        names_raw = read(results_dir, "name_variants")
        tabs.append(
            (
                "Name spellings",
                pd.DataFrame(
                    {
                        "Name": names_raw["name"],
                        "Most common form": names_raw["dominant"],
                        "Occurrences with the most common form": number(names_raw["consistent"]),
                        "Other forms (count: examples)": names_raw["other_renderings"],
                    }
                ),
            )
        )
        occurrences_raw = read(results_dir, "key_term_occurrences")
        verdicts = {
            "consistent": "Most common rendering",
            "other": "Other rendering",
            "unaligned": "No rendering found",
        }
        tabs.append(
            (
                "Key term occurrences",
                pd.DataFrame(
                    {
                        "Reference": occurrences_raw["reference"],
                        "Term": occurrences_raw["gloss"],
                        "Biblical Terms ID": occurrences_raw["term"],
                        "Category": occurrences_raw["category"],
                        "Result": occurrences_raw["verdict"].map(verdicts),
                        "Rendering found": occurrences_raw["rendering"],
                    }
                ),
            )
        )

    sources = ", ".join(source_names.values()) or "the source texts"
    descriptions = {
        "Books": "One row per book, chapter or section (by the project's section headings). \"Consistency compared "
        f'with published Bibles" compares the unit with what {args.baselines} published Bibles show for the '
        'same verses. "Difference from expected score" is negative when the unit is less consistent than '
        "expected; the 95% interval shows how certain the difference is.",
        "Verses": "One row per verse (or verse range) with its flagged words and its difference from the expected "
        "score" + (", and whether some source content may be missing." if has_reverse else "."),
        "Flagged words": "Every word the model found unusual compared with the rest of the translation, with the "
        'word it expected instead. A "+" in the expected word means it continues the previous word.',
        "Missing content": f"Verses where some words of the source texts ({sources}) do not seem to be reflected in "
        "the translation. Often the content is present but expressed differently.",
        "Key terms": "Each Biblical key term found in the translation, its most common rendering and the other "
        "renderings used, sorted from least to most consistent. Some variation is intended or grammatical.",
        "Name spellings": "Proper names that are spelled in more than one way, with the most common form first.",
        "Key term occurrences": "Each occurrence of each key term, with the rendering found in that verse.",
    }
    tab_names = [name for name, _ in tabs]
    about = [
        [f"{args.project_name}: full translation consistency results"],
        [args.banner],
        [""],
        ["Tab", "What it contains"],
    ]
    levels = [n for n in ("Books", "Chapters", "Sections") if n in tab_names]
    about.append([", ".join(levels), descriptions["Books"]])
    about += [[name, descriptions[name]] for name in tab_names if name in descriptions and name != "Books"]
    about += [
        [""],
        [
            "Every item is something worth checking, not a confirmed problem. The analysis measures "
            "consistency only, not accuracy, clarity or naturalness."
        ],
    ]

    with pd.ExcelWriter(args.output, engine="openpyxl") as writer:
        pd.DataFrame([row + [""] * (2 - len(row)) for row in about]).to_excel(
            writer, sheet_name="About", header=False, index=False
        )
        sheet = writer.sheets["About"]
        sheet["A1"].font = Font(bold=True, size=14)
        sheet["A2"].font = Font(italic=True)
        for cell in sheet[4]:
            cell.font = Font(bold=True)
        sheet.column_dimensions["A"].width = 26
        sheet.column_dimensions["B"].width = 110
        for row in sheet.iter_rows(min_row=5, max_row=len(about)):
            row[0].alignment = Alignment(vertical="top")
            row[1].alignment = Alignment(wrap_text=True, vertical="top")
        for name, frame in tabs:
            frame.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = "A2"
            for cell in sheet[1]:
                cell.font = Font(bold=True)
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            for i, column in enumerate(frame.columns, start=1):
                longest = frame[column].astype(str).str.len().quantile(0.9) if len(frame) else 10
                width = 60 if column in WIDE_COLUMNS else max(10, min(60, int(max(longest, len(column) / 2)) + 2))
                sheet.column_dimensions[get_column_letter(i)].width = width

    for name, frame in tabs:
        print(f"{name}: {len(frame)} rows x {len(frame.columns)} columns")


if __name__ == "__main__":
    main()
