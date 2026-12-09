# History section

Rebuild the project as it stood at several past dates from its Paratext Mercurial history, score each snapshot with its own model against the same baselines, and chart the share of chapters below expected over the project's phases. Budget one training run (one to two hours) per snapshot.

## 1. Clone the history

Mercurial needs its own Python, because silnlp's environment doesn't carry it:

```
uv venv <work>/hgenv && uv pip install --python <work>/hgenv mercurial
<work>/hgenv/Scripts/python -c "import sys; from mercurial import dispatch; sys.argv=['hg']+sys.argv[1:]; dispatch.run()" clone M:/Paratext/projects/<PROJ> <work>/hg/<PROJ>
```

Work on the local clone only: making snapshots updates its working copy.

Revision numbers follow arrival order, and send/receive pulls old offline commits in late, so the highest revision before a date can be years stale. Always pick a snapshot by commit date (`last(sort(date('<D'), date))`), as the scripts do.

## 2. Date the phases

Run `scripts/testament_verse_counts.py <work>/hg/<PROJ> <dates…>` with the hgenv Python over a grid of dates (every six months, then monthly around the changes). For each testament:

- **Drafting** runs from the first commits until the verse count stops growing (call it done at about 98–99% of its final count);
- **Revision** is later editing without new verses; tell revision from spelling passes by reading a few commits' diffs;
- **Drafting and revision** covers periods where both happen (typical of an Old Testament drafted book by book).

If the history starts with much of a testament already drafted, start its drafting bar at the first commit and say so in the report. Done when each phase has a start and an end date for every testament.

## 3. Choose the snapshots

Pick 8 or 9 dates: near the end of each drafting phase, after each revision phase, inside long phases, and today. A pair of snapshots with almost identical text measures retraining noise for free; keep one if the history offers it. Done when each phase boundary has a snapshot on each side.

## 4. Make, train and score the snapshots

```
python <skill>/scripts/make_snapshots.py <work>/hg/<PROJ> <work>/hgenv/Scripts/python M:/MT/scripture M:/Paratext/projects/<PROJ> <dates…>
```

It writes `M:/MT/scripture/<iso>-<PROJ>_snapYYYY-MM.txt` and prints each snapshot's real revision date. Plot each point at that date, not at the requested one.

For each snapshot, create `<root>/trajectory/<PROJ>.<YYYY-MM>/config.yml` as the forward config with `trg: <iso>-<PROJ>_snapYYYY-MM`, its own step count (same formula), and

```yaml
data:
  terms:
    train: false
```

because the project's key-term renderings are today's and would leak the final text into the older snapshots. Then train and check each snapshot, with the same baselines as the main run (no reverse model needed), locally or on ClearML as in step 4 of `SKILL.md`:

```
python -m silnlp.nmt.experiment <root>/trajectory/<PROJ>.<YYYY-MM> --preprocess --train --save-checkpoints
python -m silnlp.nmt.consistency.check <root>/trajectory/<PROJ>.<YYYY-MM> --baseline <baselines…> --alignment --alignment-source en-ESVUS16
```

Delete each snapshot's `run/` folder once its check succeeds; the checkpoints are large and the results don't need them. Done when every snapshot has `consistency/<corpus>/project.tsv`.

## 5. Summarise and chart

```
python <skill>/scripts/trajectory.py M:/MT/experiments/<root>/trajectory <PROJ> M:/MT/experiments/<root>/trajectory/summary
```

`score_chapter_below_share` × 100 is the chart's y value per snapshot. Write the chart spec (format in the `scripts/history_chart.py` docstring): one point per snapshot at its revision date, one bar row per testament from step 2, label sides chosen so no two labels collide, then

```
python <skill>/scripts/history_chart.py <spec>.json <PROJ>_history.png
```

Look at the PNG before using it: labels clear of the line and of each other, and the Drafting, Drafting and revision, and Revision bars clearly distinct.

## 6. What the numbers support

- The chart shows the share of chapters below expected; published Bibles sit near 10%.
- A change smaller than the gap between two near-identical snapshots is noise.
- Compare books across time or within one genre. Across genres, drafting date mixes with difficulty: in the first run, prophets drafted early were still among the least consistent.
- Translator and genre often overlap (one translator takes a block of books), so a translator effect usually can't be separated. Keep any translator analysis internal.
