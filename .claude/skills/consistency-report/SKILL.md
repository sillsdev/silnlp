---
name: consistency-report
description: Generate a translation consistency report (Google Doc plus results spreadsheet) for a Paratext project with the NLLB forced-decoding consistency check.
disable-model-invocation: true
---

# Consistency report

Produce a consistency report for one Paratext project: train an NLLB model on the project, run `silnlp.nmt.consistency.check` against published-Bible baselines, then write a Google Doc for the requester with a results spreadsheet beside it. The method and its validation are in `silnlp/nmt/consistency/` and the experiment folder's `RESULTS.md`; this skill is the production recipe.

Commands assume `SIL_NLP_DATA_PATH=M:/`. `<root>` is the experiment folder's name under `M:/MT/experiments/` (the first run used `3D-Kraken`); experiment and baseline arguments are relative to `M:/MT/experiments/`. `<skill>` is this skill's folder.

## Guardrails

These hold on every run:

- **Audience.** The report goes to whoever requested it, never straight to the translation team. Put the distribution notice under the title (for example "Draft for review by <requester>. Not for distribution to the translation team until <condition>.") and title the Doc "… (DRAFT)". Ask the requester for the condition; for a project in a 3D Review study it is "until the team has completed the 3D Review".
- **Anonymised translators.** Refer to people as Translator A, B, … by order of first work. Committer names from the Mercurial log stay out of the report, the spreadsheet and any file shared outside the experiment folder. Tie books to translators only in internal notes, marked internal.
- **Consistency, framed as process.** The check measures how evenly the translation renders its sources compared with itself, not accuracy, clarity or naturalness. Every flagged item is something worth checking, not a confirmed problem. Describe change over time as process (drafting, revision, harmonisation), never as a quality grade of the team.
- **Private files.** Create Docs and Sheets private to the user. Inserting the chart needs a public image URL: share the uploaded PNG with "anyone with the link", insert it, then trash the PNG, and only after the user has approved that step in this conversation.
- **One remote job at a time.** Training and scoring can run on a local GPU or on a ClearML queue. Before each remote submission, follow the one-remote-job rule in `AGENTS.md`: run `python scripts/check_clearml_jobs.py` and submit only when it reports no active remote job, so the runs below go to the queue one after another.

## Steps

### 1. Confirm the inputs

Settle with the user, and write down in `M:/MT/experiments/<root>/RESULTS.md`:

- the project id (`<iso>-<PROJ>`, as its extract is named in `M:/MT/scripture/`) and its language's NLLB code;
- the source texts the team translates from, with a reader-facing name for each (default: `en-ESVUS16` ESV, `en-NIV84` NIV, `ha-HCL` Hausa; ask the team's consultant when unsure, because the wrong source pair inflates "missing content" flags);
- the requester, the distribution condition, and whether the report needs the history section (`HISTORY.md`).

Done when every item has a value and the extract is current (compare its verse count with the live project).

### 2. Configure the experiments

Create two experiments, each with a `config.yml` like this one (forward shown):

```yaml
data:
  corpus_pairs:
  - type: train
    src: [en-ESVUS16, en-NIV84, ha-HCL]
    trg: <iso>-<PROJ>
    mapping: many_to_many
    val_size: 0
  lang_codes: {en: eng_Latn, ha: hau_Latn, <iso>: <nllb code>}
  seed: 111
  tokenizer: {src_vocab_size: 2000, trg_vocab_size: 2000}
model: facebook/nllb-200-distilled-600M
train:
  per_device_train_batch_size: 8
  gradient_accumulation_steps: 8
  max_steps: <steps>
  save_steps: <steps>
```

- **Forward** `<root>/NLLB.600M.<iso>-<PROJ>`: sources → target, as above.
- **Reverse** `<root>/NLLB.600M.<iso>-<PROJ>.reverse`: the same with `src` and `trg` swapped (target → the sources). It flags verses whose source content the translation may leave out, the forward model's blind spot.
- **Steps:** about 3.4 epochs, `steps = 3.4 × verses × sources ÷ 64`, rounded to 50. Train on all the project's data, with no held-out folds: validation showed folds don't detect more.

Done when `python -m silnlp.nmt.experiment <exp> --preprocess` succeeds for both.

### 3. Check the baselines

Bands compare each book and chapter with the same verses in published, well-checked Bibles, so the baselines must use the same sources and settings. The 3D-Kraken baselines use ESV, NIV84 and Hausa:

```
3D-Kraken/NLLB.600M.ha-HCL.baseline/consistency/ha-HCL
3D-Kraken/NLLB.600M.gwr-GWR.baseline/consistency/gwr-GWR_2025_01_24
3D-Kraken/NLLB.600M.sba-SBA.baseline/consistency/sba-sbanb_2026_10_28
3D-Kraken/NLLB.600M.nnh-NNH.baseline/consistency/nnh-nnh_2025_04_10
3D-Kraken/NLLB.600M.mzw-MZW.baseline/consistency/mzw-mzwDBLb
```

With different sources, build new baselines first: the same forward pipeline with a published Bible as the target, at least three of them (five calibrate the tolerance well). Done when every baseline path has `verses.tsv`.

### 4. Train and run the check

```
python -m silnlp.nmt.experiment <root>/NLLB.600M.<iso>-<PROJ>.reverse --train --save-checkpoints
python -m silnlp.nmt.experiment <root>/NLLB.600M.<iso>-<PROJ> --train --save-checkpoints
python -m silnlp.nmt.consistency.check <root>/NLLB.600M.<iso>-<PROJ> --baseline <baselines…> \
    --alignment --alignment-source en-ESVUS16 --reverse-experiment <root>/NLLB.600M.<iso>-<PROJ>.reverse
```

Each training run takes one to two hours on one GPU. To run on ClearML instead, add `--clearml-queue <queue>` to each command, with `--commit <commit>` naming a pushed silnlp commit that has `silnlp/nmt/consistency/`; locally, run them in the background. Done when `<exp>/consistency/<corpus>/` holds `books`, `chapters`, `pericopes`, `verses`, `words`, `key_terms`, `key_term_occurrences`, `name_variants` and `project` `.tsv` files and the log ends without errors.

### 5. Read the results

Work out what the report will say, from the `.tsv` files:

- books and chapters whose `band` is `below expected`, ordered by `deviation`; what share of chapters is below expected (published Bibles: about 10%);
- for each low book, its most frequent alternative renderings (`key_term_occurrences.tsv`, verdict `other`), and whether its `key_terms_band` is also low;
- name spellings (`name_variants.tsv`) and key terms with competing renderings (`key_terms.tsv`);
- the least consistent sections (`pericopes.tsv`) and the verses flagged for missing content (`verses.tsv`, `missing_content`);
- the source the team follows most closely, from source coverage by alignment source, if it bears on the findings.

Alignment produces noise renderings (function words such as particles or pronouns, a neighbouring word, a name for a different person or place). Treat a rendering as real only after reading a verse or two that uses it, and check that two "spellings" are the same name before calling them variants. Done when every claim planned for the report traces to a file and a verse you have read.

### 6. Build the results spreadsheet

```
python <skill>/scripts/build_results_sheet.py <exp>/consistency/<corpus> "<Language> (<PROJ>)" <out>.xlsx \
    --source en-ESVUS16=ESV --source en-NIV84=NIV --source ha-HCL=Hausa --banner "<distribution notice>"
```

Upload it to Drive as a Google Sheet (`create_file`, converting the .xlsx), private. Done when the Sheet opens with an About tab followed by the data tabs.

### 7. Add the history section (optional)

Follow `HISTORY.md` when step 1 asked for the history section. Done when its chart PNG and per-snapshot table exist.

### 8. Write the report

Follow `REPORT.md`. Done when the Doc has every section it lists, its tables and chart are in place, and the spreadsheet link works.

### 9. Verify

- Read the Doc back with Drive `read_file_content` (`includeComments: true`) and check each number against the `.tsv` files.
- Export it as PDF and look at every page (render with PyMuPDF: `fitz.open(pdf)[i].get_pixmap(dpi=80).save(...)`): spacing around tables, heading styles, the chart.
- Search the Doc and the Sheet for every committer name in the project's history; none may appear.

Done when all three pass. Then add a short entry to `M:/MT/experiments/<root>/RESULTS.md` (what was run, where the Doc and Sheet are, the headline result) and give the user the links.
