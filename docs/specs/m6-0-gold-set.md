# Spec: M6.0 — Building the grading gold set

**Status:** Not started
**Parent:** `docs/specs/m6-0-society-registry.md` §4.2 (file format), §4.3a (design summary)
**Sources of truth:** `corpus/societies.csv`, survey workbook
`/mnt/data1/klug/datasets/evidence_extraction/society_grading_systems_summary.xlsx` (`Societies` sheet),
`corpus/grading/society_grading_survey.csv`, `evident/grading_data/scales.csv`.

## 1. Goal

For each in-scope society (347), record the grading system its surveyed guideline actually uses, with the passage
that proves it. This is the answer key M6.2's detector is scored against (target ≥0.90 accuracy). It costs the
human reviewer about 2 hours: machines settle what they can, and a person judges the rest.

## 2. What counts as correct

A row's label is its **scale pair**: `strength_scale` + `evidence_scale` (keys of `scales.csv`, e.g.
`S_ESC_CLASS` + `E_ESC`), plus `family` (`GradingFamily`). Two labels agree when the scale pair is equal. Family
alone is too coarse: the survey's "ESC / ACC-AHA class + level" covers two families.

`consensus_only` (no strength, no evidence grading) is a label like any other. It needs a passage saying how
recommendations were made (e.g. "Delphi consensus") and no grading definitions in the text.

## 3. Pipeline

```
societies.csv (in scope) + workbook Societies sheet
   │  1 inputs: one row per society, guideline_id, survey label, hints
   ▼
corpus/gold_set/inputs.csv
   │  2 fetch: missing full texts (fetch_pdfs chain, then the guideline page's PDF link)
   │  3 text: PDF → text (pymupdf); Europe PMC XML when no PDF
   │  4 quote check: survey quote in the text?                      (string match, no LLM)
   │  5 blind label: Claude reads the text, not the survey label  → corpus/gold_set/labels.jsonl
   │  6 tier: truth table §3.6                                     → tier A / tier B
   ▼
   7 review page (local): audit 29 tier A rows blind, judge every tier B row → corpus/gold_set/review.csv
   │  8 assemble + report
   ▼
corpus/guideline_grading.csv + corpus/gold_set/report.md
```

One script, `scripts/gold_set.py`, one subcommand per step (`inputs`, `fetch`, `text`, `check-quotes`, `label`,
`tier`, `review`, `assemble`). Each step reads the previous step's file and is rerunnable; none overwrites
`review.csv` (human work, written only by the review page).

### 3.1 Inputs

- One row per in-scope society from the `Societies` sheet: `society`, `title`, `year`, survey label (scale pair,
  family, levels, quote), `flagged` (`needs_review` or `confidence = low`), hints (`regex_family`, `auto_family`).
- `guideline_id`: DOI from `guideline_url` or `evidence_url`; else resolved from the PMC ID (Europe PMC search);
  else the guideline's URL (website-only, allowed by the parent spec).
- `text_path`: the survey's `local_pdf` when present (215 of 347).
- SSC is merged into SCCM in the registry: SCCM keeps its own survey row.

### 3.2 Fetch

- DOI rows (≈74): `scripts/fetch_pdfs.py` chain (Europe PMC, Semantic Scholar, landing page; Unpaywall only if the
  user supplies a contact email). Run inside the institutional VPN.
- Web-only rows (≈55): download the PDF the guideline page links, when it links one; else none.
- PDFs go to `/mnt/data1/klug/datasets/evidence_extraction/gold_set_pdfs/` (not in git); `inputs.csv` records
  path, SHA-256, and `fetch_status` (`present`, `downloaded`, `paywalled`, `blocked`, `not_found`).
- No bot-protection workarounds; a blocked source is a status, not a task.

### 3.3 Text

pymupdf text per page, page numbers kept. Europe PMC full-text XML when there is no PDF (the survey used it for
some rows; it has no page numbers, so `page` is empty). Scanned PDFs without a text layer: `fetch_status =
no_text`, tier B.

### 3.4 Quote check

Normalise both sides (NFKC, casefold, join hyphenated line breaks, collapse whitespace). Found = exact substring,
or a window of the text with `difflib` ratio ≥ 0.90 (stdlib, no new dependency). Records `survey_quote_found`
and the matched page.

### 3.5 Blind label

- Labeller: Claude Code subagents (§7), model ID recorded per row; not qwen and not regex, which are M6.2's
  own methods.
- Input: the guideline text and the closed vocabularies (`GradingFamily`, `scales.csv` keys with descriptions).
  Never the survey label or the hints.
- Output (JSON): family, scale pair, system name, strength and evidence levels, notation example, the passage
  defining the grading (verbatim, ≤600 chars), page, `consensus_only` evidence passage when applicable.
- The passage must pass the §3.4 check against the text; otherwise the label is kept but marked
  `passage_found = false`.
- Long texts: the full text when it fits the context window; else methods sections, grading tables, and the first
  recommendations (pages listed in `labels.jsonl`).

### 3.6 Tiers

| Condition (checked in order) | Tier |
|---|---|
| No usable text | B (reviewer finds the text or marks `unverified`) |
| `flagged` | B |
| Survey quote not found, or Claude passage not found | B |
| Claude scale pair ≠ survey scale pair | B |
| Either label is `consensus_only` | B (absence of grading needs a person) |
| Otherwise | A |

Expected from the workbook: 120–170 tier B rows. Tier assignment is a pure function, tested by its truth table.

### 3.7 Audit

- 29 tier A rows drawn at random (seed recorded in `report.md`) after tiering, before any review.
- Blind: the page shows the passage and PDF, not the proposed label; the reviewer picks the scale pair.
- An error is a different scale pair. 0 errors → tier A accepted (`label_source = agreement`; 95% upper bound on
  its error rate below 10%). Any error → every tier A row goes to review.

### 3.8 Review page

Local, standard library only, like the duplicate review page; `scripts/gold_set.py review --port 8791`.

- Queue: audit rows first (blind), then tier B grouped by proposed family.
- Per row: guideline title, year, society, link to the PDF at the page; the survey's and Claude's labels side by
  side with their passages, grade labels highlighted; regex and qwen hints in a collapsed panel.
- Actions: accept survey, accept Claude, enter a scale pair, or `unverified` with a reason (`no_full_text`,
  `paywalled`, `methods_elsewhere`, `unclear`). Optional note. Keys for each action.
- "Confirm group": accepts the same label for several selected rows of a group at once.
- Writes `review.csv` atomically after every action (`society`, `decision`, scale pair, family, `reason`, `note`,
  `reviewer`, `reviewed_at`); back it up off-repo after each session.

### 3.9 Assemble and report

- `guideline_grading.csv` (columns as the parent spec §4.2): tier A rows after a passed audit, every reviewed row,
  the rest `unverified`. `load_guideline_grading()` must accept it.
- `report.md`: counts by tier and fetch status; audit result with its confidence interval; survey vs Claude
  agreement (raw and Cohen's κ on families); unverified reasons; family counts replacing the survey's in the
  roadmap's M6.3 ordering.

## 4. Independence and leakage

- No gold row is accepted on regex or qwen labels; they are hints on the review page.
- The labeller never sees the survey label; the audit reviewer never sees either label.
- M6.2 is developed on part of the gold set and scored on the rest: `split` column (`dev` / `test`), stratified by
  family, seeded, assigned at `assemble`. M6.2 code reads `test` rows only through its evaluation command.

## 5. Tests

- `inputs`: DOI from URL, PMC ID → DOI (recorded response), URL fallback, SSC not duplicated.
- Quote check: hyphenated line break, ligature, near miss above and below the ratio.
- Tier truth table: one case per row of §3.6.
- Audit: seeded draw reproducible; pass / fail rule.
- Review server: label POST rewrites only that row; unknown society rejected; PDF route serves only listed files.
- `assemble`: tier A excluded after a failed audit; `split` stratified and stable under the same seed.

## 6. Exit

- `guideline_grading.csv` in git and loaded by `load_guideline_grading()`; `review.csv`, `labels.jsonl` and
  `report.md` in git.
- At most 10% of in-scope societies `unverified`; audit passed or tier A fully reviewed.
- Family counts in `docs/roadmap.md` M6.3 replaced by the report's.

## 7. Decisions (2026-12-04)

- Labeller: Claude Code subagents, one guideline each, same prompt; model ID and prompt hash recorded. Less
  reproducible than an API call at temperature 0; the audit measures the result instead.
- Unpaywall: used, with the user's contact email passed on the command line (never committed).
- M6.2 split: 50/50 dev/test.
- No second reviewer for now.
