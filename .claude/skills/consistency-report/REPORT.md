# Writing the report

The report is a Google Doc for a translation team, read first by the requester. Write for translators and consultants: plain language, book names spelled out, no statistics vocabulary (no ρ, confidence intervals or deviations; say "less consistent than expected"). Every sentence must trace to the results files or the project history.

## Build route

1. Write the report as simple HTML (`<h1>`, `<h2>`, `<p>`, `<ol>`, `<ul>`, `<table>` with a `<th>` header row, `<i>` for renderings) and upload it with Drive `create_file` as a Google Doc, so the tables arrive whole.
2. Fix the styles the conversion leaves behind, in one guarded `update_doc` batch (read the `google-workspace` skill first):
   - Heading 2 text not bold;
   - 11.25 pt space below each body paragraph and each heading's following paragraph, none inside table cells;
   - table cells padded 3 pt, header row bold, single line spacing in cells;
   - one empty paragraph after each table.
3. Insert the chart (history section only) at 468 × 223.4 pt with `insertInlineImage`, using the share, insert, trash route from the guardrails.
4. Link "accompanying spreadsheet" to the results Sheet.

Format the renderings in italics everywhere outside tables.

## Sections, in order

### Title and notice

Title (Heading 1): `<Language> (<PROJ>): Translation Consistency Report`. Under it, in italics, the distribution notice from step 1, then "Prepared by SIL Language Technology, <Month Year>."

### Summary

Two or three paragraphs:

1. The overall picture: which parts are consistent, and which books stand out as less consistent than expected (name them, worst first). If none does, say so plainly.
2. The likely reasons, worded as likely ("One likely factor is…"), each backed by a pattern in the results: names spelled differently between books, a key term with competing renderings, books drafted in parallel by several translators.
3. The recommendation in one sentence, and the outlook (for example, what revision did for the New Testament, when the history shows it).

### What this report measures

Use these four paragraphs, filling in the sources and the number of baselines:

> We trained a computer translation model on your translation, using the <sources, e.g. ESV, NIV (1984) and Hausa Common Language Bible> as source texts. The model learns how your translation usually renders the source texts. We then asked it to score every verse of your translation. Words and passages that the model finds unusual, compared with the rest of your own translation, are flagged.

> Some books are naturally harder to translate consistently than others (poetry and prophecy more than narrative, for example). To allow for this, we ran the same analysis on <five> published, well-checked Bibles in other languages and compared each of your books and chapters with what those Bibles show for the same verses. A book is marked "below expected" only when it is clearly less consistent than published Bibles typically are for that book.

> We also used word alignment between your text and the English Bible to check how consistently each Biblical key term and proper name is rendered, and a second model to find verses where some of the source content may not be reflected in your text.

> Please keep in mind what this does not measure. It looks only at consistency, not at accuracy, clarity, naturalness or how well the translation communicates. A rendering that is used consistently will score well even if it should be revised, and some flagged variation will be intentional (for example, different renderings of one Greek or Hebrew word in different contexts). Every item in this report is something worth checking, not a confirmed problem.

### How consistency has changed over time

Only with the history section; `HISTORY.md` supplies the chart and the numbers. In order:

1. "We reconstructed your translation as it stood at several points in the project's history and analysed each version separately."
2. The chart.
3. How to read it: "The line shows the share of chapters that were less consistent than expected at each point in the project's history. The bars underneath show what the team was working on at the time, taken from the project's edit history. The dashed line marks about 10%, the share for published, well-checked Bibles." If two snapshots come from almost identical texts, add that their difference shows how much the figures vary between analyses.
4. The story per testament, with dates and percentages: drafting, revision, what changed. Name translators only as Translator A, B, ….
5. Any within-genre pattern that holds up (compare books of one genre only, since genres differ in difficulty), and the before-and-after result for revised chapters if it was measured.

### Books less consistent than expected

Only when at least one book is below expected. A paragraph, then a three-column table:

> <Number> books are less consistent than expected. They are listed below, starting with the one furthest from expected, with the number of their chapters that are below expected and the renderings that differ most from the rest of the translation in that book. The renderings come from word alignment with the English Bible, so a few may be alignment errors rather than real differences. The full lists are in the spreadsheet.

| Book | Chapters below expected | What to check |
|---|---|---|
| Zephaniah | 2 of 3 | Divine name (deembai); spellings of Judah (juda) and Jerusalem (yerusalem, yerushalaim) |

Order the rows by book deviation, worst first. "What to check" names the term in English and the alternative rendering in brackets, at most four or five per book; when a book's key terms are as expected, say the differences are in general wording.

### Recommendations

A numbered list. Each item starts with a bold action ("**Agree on spellings for frequently used names**") followed by one or two plain sentences and the appendix it draws on ("See Appendix A."). Order them by expected effect on consistency, the flagged passages and revision ahead of spelling alone. Include, when the results support them:

- agreeing on name spellings;
- deciding the rendering of a key term with competing renderings, the divine name especially;
- checking the passages flagged as least consistent;
- checking the verses where source content may be missing;
- telling the requester which reference translations the team uses, when source coverage suggests a different source than assumed;
- planning a consistency pass once drafting is complete.

### Further detail

> The full results are in the accompanying spreadsheet. Its first tab explains the others. It includes every flagged word with the word the model expected instead, scores for every verse, chapter and section, all key terms with their renderings and example verses, and all verses flagged for possibly missing content.

### Appendices

Letter them A, B, … in this order, including only those with content, and update the recommendations' "See Appendix" references to match:

- **Name spellings.** Intro: "These are the most frequent names that are spelled in more than one way. The most common form is listed first; the other forms are listed with how often they occur and some of the books where they are used." Table: Name | Most common form | Other forms (count; example books). About 10–12 names, most frequent first. If names differ between Testaments, add a paragraph noting it may follow a deliberate decision to base New Testament forms on the Greek. If names are consistent, say so in the key-terms appendix instead.
- **Key terms with competing renderings.** Intro noting that some variation is intended, "so please treat this list as a set of questions for the team." A bulleted list: bold term, occurrence count, the usual rendering and the others with where they occur.
- **Passages flagged as least consistent.** Intro: "These sections (by your section headings) differ most from what the published Bibles lead us to expect for the same verses. The number of flagged words shows how many individual words in the section stood out." Table: Passage | Section heading | Flagged words, the ten lowest sections.
- **Verses where some source content may be missing.** Intro: "In these verses, some words of the source texts do not seem to be reflected in your translation. The words shown are the ones the analysis could least account for. Often the content is present but expressed differently, so please check each verse against the source." A bulleted list of ten verses with their quoted source words and source name.
