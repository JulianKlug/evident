# Spec: M6.0 — Society registry and grading gold set

**Status:** In progress (registry and `load_societies` done; gold set next)
**Sources of truth:** `docs/roadmap.md` (M6), survey workbook
`/mnt/data1/klug/datasets/evidence_extraction/society_grading_systems_summary.xlsx`, society list
`/mnt/data1/klug/datasets/evidence_extraction/societies_by_discipline.xlsx`.

## 1. Goal

Turn the October 2026 society survey into two versioned inputs for the rest of M6:

1. a **society registry**: which bodies M6 covers, with names, acronyms and name variants;
2. a **gold set**: the grading system of each society's surveyed guideline, verified (decided 2026-12-04: per
   guideline, not per society, as detection (M6.2) and harmonization (D10) work per document).

The registry drives discovery (M6.1). The gold set tests grading detection (M6.2) and orders the mapping work (M6.3).

## 2. Starting point

- The society list exists only as a workbook. Its Legend says it is generated from `societies.csv`, but no
  such file exists on disk or in the repo. The `Detail` sheet (389 unique societies, CPIC and ERAS cross-listed)
  is the de facto source.
- The survey (2026-10-27) assigned one guideline and one grading family per society:

  | Outcome | Societies |
  |---|---|
  | Explicit grading identified | 280 |
  | Consensus only / not stated | 85 |
  | Not found | 24 |
  | Marked `needs_review` | 112 |
  | Confidence high / medium / low | 74 / 209 / 105 |

- Two sources fed it: Europe PMC + qwen3:14b (141 rows) and Claude web research (247 rows). Web-research quotes
  are sometimes paraphrased; some low-confidence rows were filled without opening the guideline.
- 12 of 87 societies with a prior `grading_system` value disagree with the survey.
- Scripts and raw results: `.../society_survey/scripts/`, `.../society_survey/web_research/`.

## 3. Scope and non-goals

**In scope:** registry file, review of flagged rows, gold-set file, loader + validation, per-society grading notes.

**Out of scope:** fetching more guidelines (M6.1), automatic detection (M6.2), harmonization (M6.3).

## 4. Deliverables

### 4.1 `corpus/societies.csv`

One row per society, generated once from the `Detail` sheet, then maintained in git (the workbook becomes a
derived view, not the source).

| Column | Notes |
|---|---|
| `society` | Unique code, e.g. `ESC`, `ASA-Stroke` |
| `name`, `name_variants` | `|`-separated variants, used by discovery |
| `discipline`, `subdiscipline`, `region` | As in the workbook |
| `guidelines_url` | Society's guideline index |
| `in_scope` | `yes` / `no` / `pending`: whether M6.1 discovery searches the society. Graded-analysis eligibility stays per guideline (D10, D11) |
| `scope_reason` | Required exactly when `in_scope=no`, see §4.3 |
| `scope_note` | Source of the decision (e.g. `D12 (2026-11-19): consensus only`); required unless `yes` |

Cross-listed societies keep one row; `discipline` takes the first listing, the second goes to a
`also_in` column.

### 4.2 `corpus/guideline_grading.csv` (gold set)

One row per guideline: the survey's guideline for each in-scope society (347). M6.2 adds its within-society
contrasts (§5 there). A society's family is a derived view (its guidelines' family; several → `mixed`), not stored.

| Column | Notes |
|---|---|
| `guideline_id` | DOI; a stable URL when the guideline has none |
| `society` | FK to `societies.csv` |
| `family` | Closed list, M6.3's `GradingFamily` (includes `consensus_only`) |
| `strength_scale`, `evidence_scale` | Native scales (M6.3 `scales.csv` keys), e.g. `S_ESC_CLASS`, `E_ESC` |
| `system_name` | As the guideline names it |
| `strength_levels`, `evidence_levels` | `;`-separated, verbatim labels |
| `notation_example` | e.g. `Class I, Level A` |
| `quote`, `page` | Passage defining the grading, verbatim from the full text |
| `label_source` | `agreement` (tier A, §4.3a) / `human` (tier B or audit) / `unverified` |
| `verified_by`, `verified_on` | Reviewer initials (`audit` for accepted tier A), ISO date |
| `notes` | e.g. reason for `unverified` (no full text, paywalled), variation inside the society |

### 4.3a Labelling: machines check, a human judges what they cannot settle

Build procedure: `docs/specs/m6-0-gold-set.md`.

```
survey guideline per in-scope society
   │  full text: local PDF (214), else open-access fetch
   ├─▶ quote check: the survey quote is in the text (fuzzy string match, no LLM)
   ├─▶ blind label: Claude reads the text without the survey label → family, scales, verbatim passage, page;
   │               the passage must be found in the text, else the label is dropped
   └─▶ hints only: workbook regex_family, auto_family
           │
           ├─ tier A: Claude = survey family, both passages found, not flagged ─▶ accepted after the audit
           └─ tier B: everything else (disagreement, no text, flagged, consensus only) ─▶ human review page
```

- **Independence.** M6.2's detector is a regex label census plus a qwen methods reader. Neither may accept a gold
  row: regex and qwen labels are shown as hints only. Tier A needs agreement between Claude (blind) and the
  survey, each backed by a passage found in the text.
- **Audit.** A human reviews 29 random tier A rows. 0 errors → tier A accepted (95% upper bound on its error
  rate below 10%), reported with the gold set; 1 or more → all of tier A goes to review.
- **Review page.** Local, as the duplicate review: rows grouped by proposed family, the passage with its grade
  labels highlighted, PDF one click away. Per row: confirm, correct, or `unverified` with a reason; a group of
  identical clear rows can be confirmed at once.
- **Estimated load** (from the workbook: 77 flagged, 75 detector disagreements): about 120–170 tier B rows plus
  29 audit rows, roughly 2 hours.

### 4.3 Registry scope rules

Scope starts from earlier decisions, never silently changes them (registry PR review, 2026-12-04):

- survey `Included` → `yes`; survey `Excluded (D12, 2026-11-19)` → `no` (`no_guidelines` or `not_graded`);
- M6.0 decisions override the survey, each with its note: AGREE, Cochrane, GRADE Working Group, WSS → `no`;
  roadmap exceptions NICE, NCCN, WHO and AWMF (English only) → `yes`. A grading system never removes a society
  from discovery: NICE (strength from wording, D9) and NCCN (categories, D7) are assessed per document;
- one owner per name: an alias row merges into its owner (SSC → SCCM, as the manifest attributes SSC guidelines:
  SCCM lead, ESICM joint); a variant that is another society's code is dropped (CHEST "ACCP", ESPRad "ESPR").
  The loader rejects a code, name or variant naming two societies.

Result: 388 societies, 347 `yes`, 41 `no`. The survey is the migration source, not the authority: later changes
are reviewed edits to the CSV, each with a `scope_note` (including reversing a D12 exclusion); no society is deleted.

Set `in_scope = no` with a reason for:

| Reason | Examples from the survey |
|---|---|
| `no_guidelines` | GIN, AGREE (methods bodies), FMH-GL (portal) |
| `endorses_only` | Societies that only endorse other bodies' guidelines (e.g. WSS → AASM) |
| `not_clinical` | Research or standards bodies without clinical recommendations |
| `not_graded` | Consensus only (D12, an earlier decision kept as is) |

### 4.4 Loader

`evident/corpus.py` gains `load_societies()` (done) and `load_guideline_grading()` with the same error style as
`load_manifest` (`ManifestError` with line-numbered problems): unique `guideline_id`, FK integrity, closed family
and scale values, a quote and page on every verified row, a reason on every `unverified` row.

## 5. Tests

- Loader tests: duplicate code or guideline, unknown FK, unknown family, missing reason for out-of-scope or
  `unverified`.
- Labelling: quote check on recorded snippets; tier assignment truth table; Claude passage dropped when not in the
  text.
- Parity tests: every manifest `society` and `joint_with` exists in `societies.csv`; registry codes equal the survey's minus merged aliases; D12 exclusions stay out.

## 6. Exit

- `societies.csv` and `guideline_grading.csv` in git, loaders tested.
- Every in-scope society's surveyed guideline is `agreement` (audit passed) or `human`, or `unverified` with the
  reason. Target: at most 10% unverified. The audit result is reported with the gold set.
- Family counts from the gold set replace the survey's in `docs/roadmap.md` M6.3 ordering.

## 7. Open decisions

- Whether a second reviewer samples 10% of tier B for agreement.
- M6.2 must not be tuned on its test set: split the gold set (e.g. half for development, half sealed), decided in
  M6.2.
- Whether `consensus_only` societies stay in the registry for M6.1 discovery (needed if ungraded extraction
  returns in a later version) or are marked out of scope now.
