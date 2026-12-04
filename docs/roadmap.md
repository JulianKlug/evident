# Implementation Roadmap: Living Evidence Map

Source of truth for decisions: `docs/designs/living-evidence-map.md`.
Task IDs (T1–T11) refer to that doc. Deferred items: `TODOS.md`.

## Overview

```
 M0 Foundations ──▶ M1 Pipeline ──▶ M2 Extractor v1 ──▶ M3 MVP snapshot ──▶ M4 PoP draft
   (T1 T2 T3 T6)     (T4 T7 T11)     (T5 T9 T10)          (T8, corpus)        (ICU+ACP)
                                                                 │
                                                                 ▼
                                   M5 Maintenance mode ──▶ M6 All societies ──▶ M7 Paper
                                     (add one guideline)     (all specialties)   (cross-specialty)
```

Each milestone has an exit criterion. A milestone is done only when its criterion passes.

---

## M0 — Foundations
Four lanes that can run in parallel.

| Lane | Task | Output |
|------|------|--------|
| A | T1 store | SQLite schema, repository API, migrations, snapshot state machine |
| B | T2 harmonization | raw → {strength, direction, certainty, category}; table tests from real ACP/ESICM phrasing |
| C | T3 legacy extractor changes | `category` in prompt/parser, page/chunk tagging, optional seed, few-shot DOI exclusion + seed |
| A | T6 corpus | manifest schema + validation, `topic_id` supersession, ICU multi-xlsx loader fix |

Regression tests for T3 are mandatory (parser, extractor columns, llm_client options, ICU loader).

**Exit:** the full test suite passes. The legacy golden replay (`tests/test_legacy_golden.py`) is unchanged with the new options off. It replaces the ±0.01 F1 benchmark check, which isn't reproducible (unseeded few-shot).

**Status:** DONE 2026-10-01. See the outcome in `docs/specs/m0-foundations.md` §13.

## M1 — Pipeline end to end
- T4 `ExtractorConfig`:
  - modes SINGLE_PASS / SELF_CONSISTENCY / TABLE_FIRST;
  - hash covers the config, strategy and examples, model digest, classifier SHA-256 and embedding revision.
- T7 pipeline + CLI:
  - `add <pdf>` (duplicate-safe);
  - `snapshot` (`--resume`, `--exclude`, manifest re-scan);
  - `validate` (stored runs, DOI-join hard check, paired cluster bootstrap);
  - `status` (ETA, slow and low-recall outliers, coverage);
  - `publish` (gate).
- T11 `scripts/fetch_pdfs.py`: built and tested against mocked HTTP. Not run yet.
- T8a: `publish` writes a headline CSV (% strong, % against, % high/moderate certainty, ungraded share, by society).
- Minimum testable product: a real v0 snapshot of the 12 labelled guidelines (GPU, one night), validated and published; results and runtime recorded.

Spec: `docs/specs/m1-pipeline.md`.

**Status:** DONE 2026-10-01. v0 published (graded F1 0.503, R 1.000, P 0.336; 26 s median per guideline). See `docs/progress.md`.

**Exit:**
- With a fake strategy, `snapshot` → `validate` → `publish` → `add` runs end to end in an E2E test (no GPU). `status` shows a resumed snapshot correctly.
- The real v0 snapshot of the 12 labelled guidelines is published, with validation, headline CSV and runtime recorded.

## M2 — Choose ExtractorVersion v1
- T5 table-first strategy (Docling/Marker), with fixture tests on ESICM and ACP PDFs.
- T9 FT v3 leave-one-guideline-out re-evaluation (GPU, 1–2 nights).
- T10: a candidate snapshot over the 12 labelled guidelines (9 ACP + 3 ESICM), qwen3 thinking off. Candidates:

  | Candidate | Note |
  |-----------|------|
  | v0 legacy few-shot + norm | baseline |
  | SC adaptive + ML filter | best F1 so far, in-sample |
  | table-first | new |
  | FT v3 | only if its LOGO result is competitive |

  Record F1, grade/certainty accuracy, ungraded P/R and hours per guideline.

**Status:** DONE 2026-10-04. v1 = snapshot 5: qwen38-64k, thinking off, dedup 0.97 (design doc Decision 7). T5 dropped (no table misses), T9 deferred, SC + ML filter rejected (F1 −0.047). Evidence: `docs/progress.md`.

**Exit:**
- v1 chosen.
- Its gate passes against v0.
- Projected full-corpus snapshot ≤ ~3 nights.
- Decision logged in the design doc.

## M3 — MVP snapshot (ESICM + SCCM + ACP, 2016–2026)
1. Build the manifest: every ESICM, SCCM and ACP guideline 2016–2026, with `topic_id` and `supersedes`.
2. Get the PDFs:
   - ESICM/ACP: open access, fetch directly.
   - SCCM: run T11 inside the VPN, then copy the PDFs to the PDF dir.
   - Resolve every "paywalled / not found" line in the fetch report.
3. Run `snapshot` with v1 → `validate` → `publish`.
4. T8 analytics + publishing: headline tables, trends by year and society, captions with counts, SCCM flagged "accuracy unvalidated", static dashboard served on this machine.
   - Run `/plan-design-review` when T8 starts.
   - Decide local-only vs LAN access.

**Exit:**
- Snapshot published with zero manifest guidelines missing an active run.
- Every figure is regenerated from the DB by `publish`.
- Dashboard reachable.

**Status:** DONE 2026-10-12. Snapshot 8 published: 73 guidelines (17 ESICM, 36 SCCM, 20 ACP), ExtractorVersion v2 (design Decision 8), labelled F1 0.939; spot check on 10 unlabelled guidelines F1 0.881 (P 0.803, R 0.977). Design review deferred to M4. Evidence: `docs/progress.md`, `docs/specs/m3-mvp-snapshot.md` §16.

## M4 — Proof-of-principle draft (ICU + ACP)
Not for publication: tests the method end to end. The paper to publish (M7) covers all specialties.

- Fanaroff-style tables:
  - % by certainty;
  - % strong;
  - against-recommendations;
  - graded recommendations only (design Decision 9; ungraded share waits for v3);
  - trends by year;
  - ESICM vs SCCM vs ACP.
  - supplement: per-guideline-mean sensitivity table, written by `publish` (design Decision 10).
- Methods:
  - corpus and inclusion rule;
  - harmonization table;
  - denominator rule;
  - extractor version and hash;
  - validation on 12 labelled guidelines with cluster-bootstrap CIs;
  - held-out SCCM validation (3 hand-labelled guidelines, reported separately from the gate);
  - SCCM limitation;
  - reproducibility: exact recompute from stored runs.
- Supplement: manifest, exclusions with reasons, raw-to-harmonized mapping, code SHA.
- Optional, after the snapshot: discordance analytics (TODOS.md).

**Exit:** a draft where every number comes from `publish` output of one published snapshot.

## M5 — Maintenance mode
- Routine add:
  ```
  fetch_pdfs.py (VPN if paywalled) → manifest row → evident add <pdf> → evident publish
  ```
  `add` extracts only the new guideline with the published version. `publish` recomputes stats and the dashboard.
- New edition: set `supersedes` in the manifest. The current map switches to the latest edition; trends keep both.
- Extractor upgrade: new ExtractorVersion → `snapshot` (full re-extraction) → `validate` gate → `publish`. Never mix versions.
- Runbook: add `docs/runbook.md` with these three procedures and the `status` checks.

**Exit:** a guideline published after the MVP snapshot is added in one command sequence. The dashboard updates, and `status` is clean.

**Status:** code done 2026-10-26 (`docs/specs/m5-maintenance-spec.md`, `docs/runbook.md`); live release 2026-10-27 (`0c1c6f4868a4`); exit waits for a real post-cutoff guideline (spec §7).

## M6 — Expansion to all medical societies
Infrastructure first (M6.0–M6.4), then the specialty rollout (M6.5). Input: the 2026-10-27 society survey
(389 societies, one guideline each, grading system per society).

**Corpus frame (2026-12-01, audit R3):** English-language guidelines authored or co-led by a listed society,
published in an indexed journal or on the society's own site, first online 2016 or later. NICE, NCCN and WHO are
named exceptions, each decided in or out with a reason in M6.0; non-English guidelines (e.g. most AWMF) are
excluded (`NON_ENGLISH`). The paper claims this frame, not "all guidelines".

```
M6.0 Society registry ──▶ M6.2 Grading detection ──┐
                                                   ├──▶ M6.4 Scheme-aware extraction ──▶ M6.5 Specialty rollout
M6.3 Harmonization ────────────────────────────────┘                                          ▲
M6.1 Discovery + PDF fetch ───────────────────────────────────────────────────────────────────┘
```

M6.0, M6.1 and M6.3 can run in parallel.

| Sub | Spec | Exit |
|-----|------|------|
| M6.0 Society registry + gold set | `docs/specs/m6-0-society-registry.md` | `corpus/societies.csv`, and a verified grading system for each in-scope society's surveyed guideline |
| M6.1 Discovery + PDF fetch | `docs/specs/m6-1-discovery-and-fetch.md` | All guidelines per society searched; every publisher with an included guideline has a working source or a documented exclusion; coverage reported by publisher and society; supersession links suggested, human-confirmed |
| M6.2 Grading detection | `docs/specs/m6-2-grading-detection.md` | Per-guideline family suggestion meets accuracy threshold on the gold set |
| M6.3 Harmonization | `docs/specs/m6-3-harmonization.md` | Families covering ≥73% of graded societies mapped, tested, published; follow-up: expert-opinion flag (below) |
| M6.4 Scheme-aware extraction | `docs/specs/m6-4-scheme-aware-extraction.md` | Non-GRADE F1 within 0.05 of the GRADE baseline on the sealed validation set (below); no GRADE regression |

**Expert opinion (2026-12-01, audit R1):** GRADE drops expert-opinion statements as ungraded; ESC C, ACC/AHA
C-EO, Oxford 5, SIGN 4 and similar count them as very low certainty, so "% high/moderate" is not comparable
across systems. M7 stays graded-only (as Fanaroff) and states this as a limitation. M6.3 follow-up: an
`expert_opinion` flag per crosswalk code and an analysis variant that drops flagged rows from every denominator,
published as a sensitivity table. Built when the first non-GRADE guideline is extracted.

**Validation set (2026-12-01, audit R4; reverses design Decision 3):** after the M6 corpus is fixed, sample
~30 guidelines at random, stratified by grading family, capped at ~350 recommendations in total to bound
labelling. Sealed until the extractor version for M7 is frozen; 20% double-annotated, agreement reported.
Replaces the per-family labels of M6.4 §5 as the accuracy claim; existing labels stay for development.

### M6.5 — Specialty rollout
Order by label availability and scheme difficulty:

| Step | Specialty / societies | Scheme work | Validation |
|------|-----------------------|-------------|------------|
| 6a | Pneumology (ERS, ATS) | ABCD_123, ESC_ERS, GRADE (already detected) | 3 ERS labelled |
| 6b | Internal medicine (ACP already in; others) | GRADE | ACP labels |
| 6c | Cardiology (ESC, ACC/AHA) | COR I–III × LOE A/B/C → harmonized scale | new labels needed |
| 6d | Anesthesia (ESAIC, ASA) | mixed | new labels needed |
| 6e | Hematology (ASH, BSH) | GRADE | new labels needed |
| 6f | Remaining specialties, surgical included | per society | per society |
| 6g | Other critical care bodies (CCCS-SSAI, ESPNIC, BTF, British and Canadian societies) | GRADE (check per body) | none: unvalidated |

6g: start from the 10 `other_society` rows in `corpus/candidates.csv`, then search each body's
own output (M3 excluded them because only those printed in ICM/CCM/PCCM were found).
Includes guidelines from independent expert panels without a society (e.g. positioning and
early mobilisation 2024, `10.1007/s00134-024-07532-2`), once the corpus covers all guidelines.

Per specialty:
1. Confirm the scheme mapping exists (M6.3); add it if missing, with a table test.
2. Add manifest rows (M6.1 triage), with `grading_family` confirmed from M6.2 suggestions.
3. Fetch PDFs (M6.1).
4. Opaque-table PDFs: use auto-vision or table-first (known case: NI9RV3E7).
5. Run a snapshot, then validate on whatever labels exist.
6. Mark specialties without labels "accuracy unvalidated".

Validation: the sealed set above (decided 2026-12-01); specialties not yet covered by it stay "accuracy unvalidated".

**Exit (per specialty):** mapping tested, snapshot published, and validation reported or flagged.

## M7 — Paper (all specialties, for publication)
- Evidence quality across medicine, surgery included, within the M6 corpus frame; comparison with Fanaroff 2008–2018 cardiology.
- Graded recommendations only; expert-opinion sensitivity table (M6.3 follow-up); limitation: GRADE and
  non-GRADE systems treat expert opinion differently.
- Accuracy from the sealed validation set; PDF coverage by publisher and society, with a check that missing
  guidelines do not differ by year or specialty.
- Discordance map: strong recommendations on low certainty, by specialty.
- The living dashboard is cited as the maintained resource.

---

## Risks
| Risk | Effect | Mitigation |
|------|--------|------------|
| Thin ICU validation (17 recs) | weak accuracy claim | ACP labels; flag SCCM; revisit at M6 |
| Snapshot runtime > 3 nights | slow upgrades | thinking off; table-first; timing in `status` |
| Paywalled PDFs | corpus gaps, biased by publisher | T11 + VPN; TDM keys; per-publisher exit criterion (M6.1); coverage by publisher reported |
| Layout variance across a decade | missed recommendations | low-recall outlier flag; table-first + LLM fallback |
| Model re-pull changes weights | silent drift | digest check (`ModelDigestMismatch`) |
| Harmonization disputes (ACP insufficient, best practice) | reviewer pushback | raw grade stored; mapping table published |

## Open questions
- ~~ACP coding of "insufficient evidence" and best-practice statements~~ Resolved 2026-10-13: neither is graded. Every statement without a direction ("no suggestion for or against", "unable to issue a recommendation") counts as no recommendation.
- Dashboard access: local only or LAN (decide at T8).
- ~~Supersession matching beyond a manual `topic_id`~~ Decided 2026-12-01: M6.1 suggests links (same society, title similarity, later year), a human confirms.
