# Audit: whole-project review (2026-11-21)

Scope: roadmap, design and specs; `evident/`, legacy `extraction/` and `evaluation/`; published snapshot 8
(85 guidelines, 1827 stored recommendations, extractor `39ac17093b65`).
Code at `d2f658f`. Read-only: nothing was changed.

Status column: **verified** = re-checked against the code or `out/evident.sqlite` after the audit;
**reported** = found by a delegated audit, not re-checked.

Tests: `pytest tests -m "not slow"` → 1235 passed, 8 deselected. None of the bugs below is covered.

## Status (2026-12-03, branch `audit-fixes`)

| Item | Status | Commit / note |
|---|---|---|
| I1 parser fragments | fixed (v3 `wrap: join`) | `5dfd60f`, `0125db1`; replay: 17 short-text rows → 0 |
| I2 semantic dedup | fixed (v3 `dedup_grades: aware`) | `a48af26`; trade-off accepted: 6 misgraded restatements survive |
| I3 grade by length | fixed, conflicts flagged | `a48af26`; rule: complete grade, then earliest page |
| I4 template echo | fixed (prompt v2 + parser blanks echoes) | `7d1f50f` |
| I5 weak gate | fixed (fail if a guideline loses >2 TPs) | `deadda5` |
| I6 gate overwritten | fixed; live DB re-validated (pass vs 5) | `4c238a4`; backup `artifacts/backups/evident-2026-12-01-0907.sqlite` |
| I7 circular human check | fixed; 30 pairs labelled: 2/30 disagree (95% CI 0.8–22.1%) | `ac79eea`, `10ec036`; `score-final`; see I7 result |
| I8 version hash | fixed (v3 `code_hash: on`) | `e400008` |
| I9 draft wording | fixed in draft; gate/report mismatch disclosed in Methods | `docs/paper1/draft.md.j2` is gitignored, so the fix is not versioned |
| I10 minor | closed: 5 fixed, 2 won't fix | `21ed12f`, `4c238a4`; see I10 table |
| R1–R5 | decided, roadmap updated | `bcf6b83` |
| Replay tool | added | `52ccea0`; `snapshot --replay-from` |

v3 results vs snapshot 8 (F1 0.939, combined 0.935), scratchpad DB, not published:

| Snapshot | Config | F1 | P | Combined | Rows | Slash grades | Ungraded rows |
|---|---|---|---|---|---|---|---|
| 11 replay | `v3_replay` (prompt v0) | 0.929 | — | 0.913 | 1815 | 47 | 49 |
| 13 GPU | `v3` (prompt v2) | 0.885 | 0.793 | 0.935 | 1839 | 1 | 0 |

Snapshot 13 gate: pass (not proven worse), diff F1 −0.054 [−0.129, 0.000]. Its 6 new false positives
are all restatements, in 2 guidelines: abstract copies ("ESICM suggests" vs "We suggest", similarity
< 0.97) in `10.1007/s00134-025-08058-x`, and bullet stems joined onto bullets also extracted bare in
`10.7326/m22-2056`. Prompt v2 also stops the model from emitting ungraded statements (32 → 0).

Decision (2026-12-01): next version is `v3_replay` (prompt v0). Built on the live DB as snapshot 9,
replayed from snapshot 8; backup `artifacts/backups/evident-2026-12-01-1227.sqlite`.
Gate vs 8: pass (not proven worse), F1 0.929 (P 0.868), combined 0.913, diff F1 −0.009 [−0.030, 0.000].
Published 2026-12-01 after judging 256 new candidate pairs (47 duplicates): release `19ea1035c9fa`,
144 duplicates removed; `status --published --check` clean (22 recommendations without a theme, warning).

## Summary

No show-stopper in the plumbing. Confirmed data-quality bugs in the published snapshot (I1–I4), a weak
regression gate (I5), and two roadmap gaps that undermine the all-specialty paper (R1, R2).

All extraction fixes change output: ship them as one new ExtractorVersion and one re-snapshot. Raw LLM
responses are stored, so parser and dedup fixes can be replayed without the GPU.

## Implementation

### I1. Parser stores fragments as recommendations — verified
`extraction/response_parser.py:104` parses line by line. When the model wraps a recommendation, only the
last line carries pipes; earlier lines are dropped and the tail keeps the grade.

- 35 fragment rows reported; examples seen in the DB:
  - `10.1007/s00134-019-05884-8` ordinal 2: text `tion`
  - `10.1007/s00134-021-06531-x` ordinal 0: empty text
  - `10.1097/ccm.0000000000002255` ordinal 6: text `Strong For`, strength `Moderate`, certainty empty
- Fragments cannot dedup against the full copy, so double counting is likely (not quantified).

**Fix**
- Join pipe-less lines onto the next line that carries pipes.
- Reject records failing a sanity check: empty text, text that is a grade label, text starting in lower
  case or mid-word.
- Store the rejected count on the run; show it in `status`.

### I2. Semantic dedup merges opposite recommendations — verified
`extraction/deduplication.py:91`, threshold 0.97, ignores grades.

- `10.1007/s00134-021-06368-4`: "suggest avoiding hyperoxaemia" (Weak/Low) absorbed into "recommend
  avoiding hypoxaemia" (Strong/Very low). Only the latter is stored; the LLM did extract the former.
- Reported: 97 rows removed by this pass, 11 with a different harmonized grade from the kept row; same
  pair lost in `10.1007/s00134-025-08117-3`; shockable vs non-shockable TTM merged.

**Fix**
- Merge only when harmonized grades are equal or one side is missing (the rule the cross-check dedup uses).
- Record every merge (kept row, dropped row, similarity) in a table.
- Regression test: the hyperoxaemia/hypoxaemia pair.

### I3. Exact dedup picks the grade by text length — verified (code), counts reported
`extraction/deduplication.py:66`: the longest text wins; conflicts are not recorded.

- Reported: 53 stored recommendations had conflicting grades across pages, e.g. `10.7326/m16-1785`
  (Strong/High vs Weak/Low).

**Fix**
- Explicit rule on conflict: prefer a parseable grade over an echoed template, then the earliest page.
- Store a `grade_conflict` flag; count flagged rows in captions.

### I4. Prompt template echoed as a grade — verified
21 rows carry `strong/conditional [for/against]` or `high/moderate/low/very low`. Known and left unmapped,
but via I3 an echoed row displaced a real `Strong For | High` in `10.1097/ccm.0000000000002255`.

**Fix**
- Replace the placeholder in the prompt with a concrete example row.
- Parser: a grade containing `/` and all template words is a parse failure.

### I5. Gate cannot fail a regression confined to ≤3 of 12 guidelines — verified (code), simulation reported
`evident/validation.py:275` fails only if the whole 95% CI of the paired difference is below −0.02.
With 12 clusters, (9/12)^12 = 3.2% of draws miss all affected guidelines, so the upper bound stays at 0.
Simulated: nothing extracted for the 3 largest guidelines → PASS.

**Fix**
- Add a per-guideline check: fail if any labelled guideline loses more than a set number of true
  positives or drops to zero.
- Word the result as "not proven worse".

### I6. Re-running `validate` overwrites the gate record — verified
`evident/pipeline.py:519` sets the baseline to none when the target is the published snapshot.
`out/release.json` says `gate: no_baseline` for snapshot 8, which passed against snapshot 5.

**Fix**
- For a published target, compare against the previous published snapshot, or keep the stored gate.
- Restore snapshot 8's record from validation 9.

### I7. Duplicate-removal human check is circular — verified (scoring), timeline reported
- `evident/dedup.py:345` defines a duplicate as reviewer "same" **and** equal grades, so differing-grade
  pairs agree by construction.
- Reported: the 15 pairs were sampled under the three-judge rule (`22add2f`); the rule changed to
  "both judges agree and equal grade" when the labels were committed (`1efd769`, `f2db70c`). 3 of 5
  "merged, grade differs" pairs were labelled different.

**Fix**
- Fresh sample under the final rule, stratified by merged / not merged, labelled blind.
- Score against the reviewer's "same" alone; report grade agreement separately.

**Result (2026-12-03, `score-final`)**

| Stratum | Disagree |
|---|---|
| judged distinct | 0/10 |
| judged duplicate, grades differ, kept | 0/10 |
| merged | 2/10 |

- #28: wrong merge. "Give vitamin K after VKA-associated ICH" vs "urgently reverse VKA in ICH".
- #12: both texts are fragments of one platelet-threshold sentence; an extraction error, not a dedup one.
- New finding: fragments persist (#4, #12 noted by the reviewer as partial recommendations).
- Labelling rule: same meaning with one copy more detailed counts as "same".
- Most pairs were easy, but an LLM labeller would make the check circular again; the human label stays.
- Snapshot 9 package (final groups vs reviewer): 18/29; all 10 sampled grade-blocked pairs are one
  recommendation. Decision: keep the equal-grade rule, report the double counting as a limitation.

### I8. Version hash covers neither code nor prompt text — verified (code)
`evident/extraction.py:173` hashes config and artifacts; `prompt_version` is a label. Snapshot 8 mixes
4 code SHAs; reported harmless today (no extraction code changed between them).

**Fix**
- Add to the identity the SHA-256 of the rendered prompt template and of `prompts.py`,
  `response_parser.py`, `deduplication.py`, `extractor.py`.
- `status` flags a snapshot whose runs differ in those files.

### I9. M4 draft overstates held-out performance — reported
- Recall 1.000 and F1 0.967 are graded-only; 0 of 17 ungraded statements recovered.
- Dedup screen and judge prompt were developed after the held-out set was first scored
  (F1 0.951 → 0.967); the draft says "not used for tuning".
- Gate scores pre-dedup rows (`pipeline.py:523`); the paper reports post-dedup rows (`pipeline.py:1251`).
- `focused_update_overlap_max: 25` in `configs/paper1.json` is hard-coded into the text.

**Fix**
- Write "graded recommendations" wherever recall or F1 is quoted; state the ungraded result.
- Say "held out from extractor selection" and disclose the dedup timeline, or label 3 fresh guidelines
  and keep them sealed.
- Gate and report on the same rows.

### I10. Minor
| Issue | Status | Fix |
|---|---|---|
| Bare `pytest` fails at collection on `similarity_evaluation/angle_test.py` | fixed `21ed12f` | `testpaths = tests` in `pytest.ini` |
| "Latest published" ordered by id, not `published_at` (`store.py:426`) | fixed `4c238a4` | order by `published_at` |
| `"no recommendations found"` anywhere in a response drops the chunk (`response_parser.py:55`); 0 cases in snapshot 8 | won't fix: v3 join mode matches the whole response only; legacy mode kept for replay of v1/v2 | match only when it is the whole response |
| Stale validation numbers after `add --force` when no duplicates are removed (`pipeline.py:1042`) | fixed `21ed12f` | always rescore |
| Match threshold 0.65 does not separate sibling recommendations (`validation.py:46`); no current impact | won't fix now: revisit with the sealed validation set (R4) | require grade agreement or a margin over the second-best match |
| Trend figure draws lines through cells of n=2, no uncertainty (`publishing.py:514`) | fixed before the audit (`152758e`): marker area ∝ n graded | suppress or mark small cells |
| Legacy confusion matrix transposed (`evaluation/metrics.py:50`); not in the paper path | fixed `21ed12f` | fix or delete with the legacy benchmark |

## Roadmap

### R1. Denominator is not comparable across grading systems — verified (crosswalk)
Expert-opinion statements are dropped as ungraded in GRADE guidelines (`S_GRADE2 GPS → UNGRADED`) but
counted as very low certainty elsewhere (ESC C, ACC/AHA C-EO, Oxford 5 → `VERY_LOW`). The M3 spot check
found 42% of ICU statements ungraded, so "% high/moderate" is inflated for GRADE societies relative to
cardiology and to Fanaroff. The ungraded pass is only in `TODOS.md`; M6.4 lists it as out of scope.

**Fix**
- Promote the ungraded pass to a milestone before M6.5.
- M7 reports two denominators: graded only, and all actionable statements with ungraded as
  "no evidence grade". Compare with Fanaroff on the second.

### R2. PDF acquisition is unsolved and gates nothing
M3 needed 46 of 74 PDFs by hand; M6 expects thousands. `TODOS.md` says "needed before M6"; M6.1 leaves it
open. Gaps follow publisher, so missing guidelines are not random.

**Fix**
- M6.1 exit criterion: per publisher, a working source or a documented exclusion.
- Start now: TDM keys (Elsevier, Wiley, Springer), library request for Wolters Kluwer.
- Report coverage by publisher and society; test whether missing guidelines differ by year and specialty.

### R3. "All medical guidelines" overstates the corpus
Actual frame: English, PubMed-indexed, society-authored, obtainable PDF. AWMF is mostly German; NICE,
NCCN and WHO publish outside journals.

**Fix**
- State the frame in the roadmap and Methods.
- Decide NICE, NCCN, WHO, AWMF explicitly in or out, with reasons.
- Word the claim to match.

### R4. Validation too thin for the claim
All labels are GRADE: 12 in-sample guidelines plus 3 held-out SCCM. M6.4 plans 3 guidelines for each of
two new families. Out-of-sample precision is already 0.80 (restatements).

**Fix**
- Label a stratified random sample across families (~30 guidelines), drawn after the corpus is fixed,
  sealed until the extractor is frozen.
- Two annotators on a subset; report agreement.
- Reverses design Decision 3, which is already marked for revisit at specialty expansion.

### R5. Manual steps do not scale
`topic_id` and supersession are set by hand, deferred without a milestone. One LLM call per page with no
overlap splits recommendations and tables that cross pages.

**Fix**
- Suggest supersession links by society + title similarity; a human confirms (as M6.2 does for grading).
- One-page overlap or page pairs; measure the restatement cost on the labelled set first.

## Checked and sound
- No context truncation (max prompt 4379 tokens in a 65536 window); no dropped pages.
- No few-shot leakage: 0 of 12 labelled runs contain their own ground truth.
- Snapshot state machine, coverage gate, `FAILED_EMPTY` handling, SQLite integrity.
- Denominators graded and axis-mapped only; joint guidelines counted once; superseded editions in trends only.
- `out/tables/headline.csv` matches the paper's Table 1.

## Order of work
1. I1–I4 and I8, test-first; replay snapshot 8's stored responses to measure the change; then re-snapshot.
2. I5–I7, I9, I10: independent, small.
3. R1–R5: decisions. R3 and R4 change the paper most.
