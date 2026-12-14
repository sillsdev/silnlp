import statistics
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import tiktoken
from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet


class Canon:
    """Books and verse counts of the Protestant canon, in vref.txt order."""

    def __init__(self, vref_path: Path) -> None:
        refs = vref_path.read_text(encoding="utf-8").splitlines()
        self._verses: Dict[str, int] = {}
        self._testament: Dict[str, str] = {}
        for index, ref in enumerate(refs[:31170]):
            book = ref.split(" ")[0]
            self._verses[book] = self._verses.get(book, 0) + 1
            self._testament[book] = "OT" if index < 23213 else "NT"
        self._order = list(self._verses)

    def testament_of(self, scope: str) -> Optional[str]:
        return self._testament.get(scope)

    def count(self, testament: str) -> int:
        return sum(1 for book in self._order if self._testament[book] == testament)

    def bible_verses(self) -> int:
        return sum(self._verses.values())

    def ordered_books(self) -> List[str]:
        return list(self._order)

    def sort_key(self, scope: str) -> Tuple[int, str]:
        book = scope.split(" ")[0]
        whole_book = 1 if " " not in scope else 0
        return (whole_book, f"{self._order.index(book) if book in self._order else 999:03d} {scope}")


class TrainingCorpus:
    """Measures an experiment's training corpus with the tokenizer the dry runs counted with."""

    def __init__(self, experiments_dir: Path, encoding_name: str) -> None:
        self._experiments_dir = experiments_dir
        self._encoding = tiktoken.get_encoding(encoding_name)
        self._cache: Dict[str, Tuple[int, float, float]] = {}

    def measure(self, experiment: str) -> Optional[Tuple[int, float, float]]:
        """Training verses, and source and target tokens per verse."""
        if experiment not in self._cache:
            exp_dir = self._experiments_dir / experiment
            src, trg = exp_dir / "train.src.detok.txt", exp_dir / "train.trg.detok.txt"
            if not (src.is_file() and trg.is_file()):
                return None
            src_lines = src.read_text(encoding="utf-8").splitlines()
            trg_lines = trg.read_text(encoding="utf-8").splitlines()
            verses = len(src_lines)
            self._cache[experiment] = (
                verses,
                len(self._encoding.encode("\n".join(src_lines))) / verses,
                len(self._encoding.encode("\n".join(trg_lines))) / verses,
            )
        return self._cache[experiment]


class CostWorkbook:
    _DIRECTION_ABBR = {"forward": "FT", "back-translation": "BT"}
    _VARIABILITY_SCOPES = (("JHN 1", "John 1"), ("JHN 1-5", "John 1-5"), ("RUT", "Ruth"))
    _COST_SCOPES = (("JHN 1", "John 1"), ("JHN 1-5", "John 1-5"), ("RUT", "Ruth"), ("MRK", "Mark"))
    _COMPARISON_GROUPS = ("sources", "targets", "scripts", "settings", "headings", "uncovered_scripts")
    _BOOKS_COLUMNS = (
        ("experiment", "experiment"),
        ("scope", "scope"),
        ("verses", "verses"),
        ("requests", "requests"),
        ("prompt tokens", "prompt_tokens"),
        ("completion tokens", "completion_tokens"),
        ("reasoning tokens", "reasoning_tokens"),
        ("draft cost", "cost_usd"),
        ("cached cost", "cost_if_cached_usd"),
        ("cost per 1,000 verses", "cost_per_1000_verses_usd"),
    )
    _MONEY_COLUMNS = (
        "John 1",
        "John 1-5",
        "Ruth",
        "Mark",
        "cost per 1,000 verses",
        "draft cost",
        "cached cost",
        "minimum",
        "median",
        "maximum",
    )
    _COUNT_COLUMNS = (
        "verses",
        "requests",
        "prompt tokens",
        "completion tokens",
        "reasoning tokens",
        "training verses",
        "examples",
        "batch size",
        "experiments",
    )
    _RATIO_COLUMNS = (
        "source tokens per verse",
        "target tokens per verse",
        "target tokens per source token",
    )
    _SHEET_NOTES = (
        (
            "Costs",
            "One row for each experiment. It gives the languages, the comparison groups, the settings, the"
            " cost to draft John 1, John 1-5, Ruth and Mark, and the token factors.",
        ),
        (
            "Cost variability",
            "The range of the cost for each passage across the main language set, for John 1, John 1-5 and Ruth.",
        ),
        (
            "Books",
            "One row for each dry run, with its token counts and cost. Use the experiment column to join to Costs.",
        ),
    )

    def _abbr(self, direction: str) -> str:
        return self._DIRECTION_ABBR.get(direction, direction)

    def __init__(
        self,
        records: List[dict],
        groups: Dict[str, List[str]],
        canon: Canon,
        corpus: TrainingCorpus,
        plan: dict,
        notes: List[Tuple[str, str]],
    ) -> None:
        drafts = [r for r in records if r["kind"] == "draft" and r["ok"]]
        for record in drafts:
            record["cost_per_1000_verses_usd"] = 1000 * record["cost_usd"] / record["verses"]
        self._drafts = sorted(drafts, key=lambda r: (r["experiment"], canon.sort_key(r["scope"])))
        self._failed = [r for r in records if not r["ok"]]
        self._setups = [r for r in records if r["kind"] == "setup"]
        self._groups = groups
        self._canon = canon
        self._corpus = corpus
        self._plan = plan
        self._notes = notes

    def save(self, path: Path) -> None:
        book = Workbook()
        self._write_about(book.active)
        self._write_costs(book.create_sheet("Costs"))
        self._write_cost_variability(book.create_sheet("Cost variability"))
        self._write_books(book.create_sheet("Books"))
        if self._failed:
            self._write_failed(book.create_sheet("Failed runs"))
        for sheet in book.worksheets:
            self._fit_columns(sheet)
        book.save(path)

    def _write_costs(self, sheet: Worksheet) -> None:
        # Keep direction and language visible while scrolling to the cost and factor columns.
        sheet.freeze_panes = "C2"
        header = (
            ["direction", "language", "family", "script", "src", "trg", "source format"]
            + [group.replace("_", " ") for group in self._COMPARISON_GROUPS]
            + ["examples", "batch size", "reasoning effort"]
            + [label for _, label in self._COST_SCOPES]
            + [
                "cost per 1,000 verses",
                "training verses",
                "whole corpus as examples",
                "source tokens per verse",
                "target tokens per verse",
                "target tokens per source token",
                "experiment",
            ]
        )
        self._append_header(sheet, header)
        for experiment in self._experiments():
            sheet.append(self._costs_row(experiment))
        self._apply_formats(sheet)
        sheet.auto_filter.ref = sheet.dimensions

    def _experiments(self) -> List[str]:
        ordered: Dict[str, None] = {}
        for record in self._drafts:
            ordered.setdefault(record["experiment"], None)
        return list(ordered)

    def _costs_row(self, experiment: str) -> list:
        drafts = [r for r in self._drafts if r["experiment"] == experiment]
        first = drafts[0]
        by_scope = {r["scope"]: r for r in drafts}
        experiment_groups = self._groups.get(experiment, [])
        row = [
            self._abbr(first["direction"]),
            first["language"],
            first.get("family", ""),
            first["script"],
            first["src"],
            first["trg"],
            first["source_format"],
        ]
        row += [group in experiment_groups for group in self._COMPARISON_GROUPS]
        row += [first["num_examples"], first["infer_batch_size"], first["reasoning_effort"]]
        row += [self._cost_of(by_scope.get(scope)) for scope, _ in self._COST_SCOPES]
        row.append(1000 * sum(r["cost_usd"] for r in drafts) / sum(r["verses"] for r in drafts))
        measured = self._corpus.measure(experiment)
        if measured is None:
            row += [None, None, None, None, None]
        else:
            verses, source_tokens, target_tokens = measured
            row += [
                verses,
                verses <= first["num_examples"],
                source_tokens,
                target_tokens,
                target_tokens / source_tokens,
            ]
        row.append(experiment)
        return row

    def _write_cost_variability(self, sheet: Worksheet) -> None:
        self._append_header(sheet, ["direction", "scope", "minimum", "median", "maximum", "experiments"])
        main = set(self._experiments_in("languages"))
        for direction in ("forward", "back-translation"):
            for scope_name, label in self._VARIABILITY_SCOPES:
                costs = [
                    r["cost_usd"]
                    for r in self._drafts
                    if r["experiment"] in main and r["direction"] == direction and r["scope"] == scope_name
                ]
                if costs:
                    sheet.append(
                        [self._abbr(direction), label, min(costs), statistics.median(costs), max(costs), len(costs)]
                    )
        self._apply_formats(sheet)

    def _write_books(self, sheet: Worksheet) -> None:
        self._append_header(sheet, [header for header, _ in self._BOOKS_COLUMNS])
        for record in self._drafts:
            sheet.append([record.get(key) for _, key in self._BOOKS_COLUMNS])
        self._apply_formats(sheet)
        sheet.auto_filter.ref = sheet.dimensions

    def _apply_formats(self, sheet: Worksheet) -> None:
        for column in sheet.iter_cols(min_row=1):
            number_format = self._format_for(column[0].value)
            if number_format is not None:
                for cell in column[1:]:
                    cell.number_format = number_format

    def _format_for(self, header: object) -> Optional[str]:
        if header in self._MONEY_COLUMNS:
            return "$#,##0.00"
        if header in self._COUNT_COLUMNS:
            return "#,##0"
        if header in self._RATIO_COLUMNS:
            return "0.00"
        return None

    def _write_failed(self, sheet: Worksheet) -> None:
        self._append_header(sheet, ["experiment", "scope", "command"])
        for record in self._failed:
            sheet.append([record["experiment"], record["scope"], record["command"]])

    def _write_about(self, sheet: Worksheet) -> None:
        sheet.title = "About"
        sheet.append(["Cost to draft text with GPT 6.1 Sol. Dry-run estimates in US dollars."])
        sheet["A1"].font = Font(bold=True, size=14)
        self._about_section(sheet, "Findings", [[finding] for finding in self._plan.get("findings", [])])
        self._about_section(sheet, "Sheets", [list(note) for note in self._SHEET_NOTES])
        self._about_section(sheet, "Terms", self._terms())
        self._about_section(sheet, "Fixed for every run", self._fixed_settings())
        self._about_section(sheet, "Run details", [list(note) for note in self._notes])

    def _terms(self) -> List[list]:
        return [
            ["FT", "Forward translation. The model reads the source text and writes the target text."],
            ["BT", "Back-translation. The model drafts in the opposite direction to a forward translation."],
            [
                "source",
                "The language that the model reads (the src column). For a BT row this is the studied language.",
            ],
            ["target", "The language that the model writes (the trg column). For a BT row this is the paired Bible."],
            ["token", "The unit of text that the tokenizer counts. The model is billed for each token."],
            ["o200k_base", "The tokenizer that OpenRouter uses to bill gpt-6.1-sol."],
            [
                "target tokens per source token",
                "The target tokens divided by the source tokens, measured on the training corpus. It shows how"
                " many tokens the model writes for each token that it reads.",
            ],
            ["cost per 1,000 verses", "The cost divided by the verses, then multiplied by 1,000."],
            ["whole corpus as examples", "TRUE if the training corpus is small enough to send as the examples."],
            [
                "comparison groups",
                "sources, targets, scripts, settings, headings and uncovered scripts. A row with no group set"
                " is a baseline run.",
            ],
        ]

    def _fixed_settings(self) -> List[list]:
        rows = [
            ["model", self._plan["defaults"]["model"]],
            ["drafts for each verse", self._plan["defaults"]["num_drafts"]],
            ["exact-match copying", "off"],
            ["saved-reply reuse", "off"],
            ["setups completed", sum(1 for record in self._setups if record["ok"])],
            ["setups failed", sum(1 for record in self._setups if not record["ok"])],
        ]
        if self._drafts:
            rows.append(["example dry-run command", self._drafts[0]["command"]])
        return rows

    def _about_section(self, sheet: Worksheet, heading: str, rows: List[list]) -> None:
        sheet.append([])
        sheet.append([heading])
        sheet.cell(sheet.max_row, 1).font = Font(bold=True)
        for row in rows:
            sheet.append(row)

    def _experiments_in(self, group: str) -> List[str]:
        with_drafts = {r["experiment"] for r in self._drafts}
        return [name for name, groups in self._groups.items() if group in groups and name in with_drafts]

    def _cost_of(self, record: Optional[dict]) -> Optional[float]:
        return record["cost_usd"] if record else None

    def _append_header(self, sheet: Worksheet, header: List[str]) -> None:
        sheet.append(header)
        for cell in sheet[sheet.max_row]:
            cell.font = Font(bold=True)

    def _fit_columns(self, sheet: Worksheet) -> None:
        if sheet.title == "About":
            sheet.column_dimensions["A"].width = 30
            sheet.column_dimensions["B"].width = 90
            return
        numeric = set(self._MONEY_COLUMNS) | set(self._COUNT_COLUMNS) | set(self._RATIO_COLUMNS)
        for index, column in enumerate(sheet.columns, start=1):
            if column[0].value in numeric:
                # The format decides how a number reads, so size numeric columns by the header alone.
                width = len(str(column[0].value)) + 2
            else:
                values = [len(str(cell.value or "")) for cell in column if len(str(cell.value or "")) < 70]
                width = max(values, default=8) + 2
            sheet.column_dimensions[get_column_letter(index)].width = min(60, width)
        if sheet.title in ("Cost variability", "Books", "Failed runs"):
            sheet.freeze_panes = "A2"
