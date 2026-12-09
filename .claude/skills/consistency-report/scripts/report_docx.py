"""Build the report as a .docx from a small Markdown subset, styled to convert cleanly into a Google Doc.

Supported: "# " to "### " headings, paragraphs, "1. " numbered and "- " bulleted items, pipe tables (the first
row is the header; a "|---|" separator row is skipped), images on their own line as ![](path), *italic* and
**bold**, and [text](url) links. A table may be preceded by <!-- widths: 90,80,298 --> to set column widths in pt.
Run with: uv run --no-project --with python-docx python report_docx.py report.md report.docx
"""

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_LINE_SPACING
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor


class ReportDocument:
    _INLINE = re.compile(r"\*\*(.+?)\*\*|\*(.+?)\*|\[(.+?)\]\((.+?)\)")
    _WIDTHS = re.compile(r"<!--\s*widths:\s*([\d.,\s]+)-->")
    _TEXT_WIDTH = 468
    # Per cell, because Google Docs ignores table-level margins when it converts a .docx.
    _CELL_PADDING_TWIPS = "60"

    def __init__(self, markdown_dir: Path) -> None:
        self._markdown_dir = markdown_dir
        self._doc = Document()
        self._style()

    def build(self, lines: list[str]) -> None:
        widths = None
        i = 0
        while i < len(lines):
            line = lines[i].rstrip()
            if match := self._WIDTHS.fullmatch(line.strip()):
                widths = [float(w) for w in match.group(1).split(",")]
            elif line.startswith("|"):
                rows = []
                while i < len(lines) and lines[i].startswith("|"):
                    cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                    if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                        rows.append(cells)
                    i += 1
                self._table(rows, widths)
                widths = None
                continue
            elif match := re.fullmatch(r"(#{1,3}) (.+)", line):
                self._doc.add_heading(match.group(2), level=len(match.group(1)))
            elif match := re.fullmatch(r"!\[[^\]]*\]\((.+)\)", line.strip()):
                self._doc.add_picture(str(self._markdown_dir / match.group(1)), width=Pt(self._TEXT_WIDTH))
            elif match := re.fullmatch(r"(\d+\.|-) (.+)", line):
                style = "List Bullet" if match.group(1) == "-" else "List Number"
                item = self._doc.add_paragraph(style=style)
                self._inline(item, match.group(2))
                # Items sit tight together, with body spacing after the list as a whole.
                if i + 1 == len(lines) or not re.match(r"(\d+\.|-) ", lines[i + 1]):
                    item.paragraph_format.space_after = Pt(11.25)
            elif line.strip():
                self._inline(self._doc.add_paragraph(), line)
            i += 1

    def save(self, path: Path) -> None:
        self._doc.save(str(path))

    def _style(self) -> None:
        normal = self._doc.styles["Normal"]
        normal.font.name = "Arial"
        normal.font.size = Pt(11)
        normal.paragraph_format.space_before = Pt(0)
        normal.paragraph_format.space_after = Pt(11.25)
        normal.paragraph_format.line_spacing = 1.0
        for name in ("List Number", "List Bullet"):
            self._doc.styles[name].paragraph_format.space_after = Pt(0)
        for section in self._doc.sections:
            section.left_margin = section.right_margin = section.top_margin = section.bottom_margin = Pt(72)
        for name, size, spacing in (("Heading 1", 24, 12), ("Heading 2", 18, 11.25), ("Heading 3", 14, 12)):
            style = self._doc.styles[name]
            style.paragraph_format.space_before = style.paragraph_format.space_after = Pt(spacing)
            style.font.bold = False
            style.font.name = "Arial"
            style.font.size = Pt(size)
            style.font.color.rgb = RGBColor(0, 0, 0)

    def _inline(self, paragraph, text: str, bold: bool = False) -> None:
        position = 0
        for match in self._INLINE.finditer(text):
            if match.start() > position:
                paragraph.add_run(text[position : match.start()]).bold = bold
            if match.group(1):
                paragraph.add_run(match.group(1)).bold = True
            elif match.group(2):
                run = paragraph.add_run(match.group(2))
                run.italic = True
                run.bold = bold
            else:
                self._link(paragraph, match.group(3), match.group(4))
            position = match.end()
        if position < len(text):
            paragraph.add_run(text[position:]).bold = bold

    def _link(self, paragraph, text: str, url: str) -> None:
        relationship = paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
        link = OxmlElement("w:hyperlink")
        link.set(qn("r:id"), relationship)
        run = paragraph.add_run(text)
        run.font.underline = True
        run.font.color.rgb = RGBColor(0x11, 0x55, 0xCC)
        link.append(run._r)
        paragraph._p.append(link)

    def _table(self, rows: list[list[str]], widths: list[float] | None) -> None:
        columns = len(rows[0])
        widths = widths or [self._TEXT_WIDTH / columns] * columns
        table = self._doc.add_table(rows=len(rows), cols=columns)
        table.style = "Table Grid"
        for gridcol, width in zip(table._tbl.tblGrid.findall(qn("w:gridCol")), widths):
            gridcol.set(qn("w:w"), str(round(width * 20)))
        for r, values in enumerate(rows):
            for c, value in enumerate(values):
                cell = table.cell(r, c)
                cell.width = Pt(widths[c])
                self._pad(cell)
                paragraph = cell.paragraphs[0]
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
                self._inline(paragraph, value, bold=r == 0)
        self._doc.add_paragraph()

    def _pad(self, cell) -> None:
        margins = OxmlElement("w:tcMar")
        for side in ("top", "start", "bottom", "end", "left", "right"):
            margin = OxmlElement(f"w:{side}")
            margin.set(qn("w:w"), self._CELL_PADDING_TWIPS)
            margin.set(qn("w:type"), "dxa")
            margins.append(margin)
        cell._tc.get_or_add_tcPr().append(margins)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("markdown", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = ReportDocument(args.markdown.parent)
    report.build(args.markdown.read_text(encoding="utf-8").splitlines())
    report.save(args.output)


if __name__ == "__main__":
    main()
