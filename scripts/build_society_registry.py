"""Generate corpus/societies.csv once from the society workbook and the survey's scope (M6.0 spec §4.1).

    societies_by_discipline.xlsx (Detail, 391 rows) ──┐
    corpus/grading/society_grading_survey.csv ────────┴─▶ one row per society, scope from earlier decisions
                                                          ──▶ corpus/societies.csv (refuses to overwrite)

After this run the CSV is the source, maintained in git; the workbook becomes a derived view.
- Cross-listed societies (ERAS, CPIC) keep their first listing; the second discipline goes to also_in.
- Scope: survey Included → yes, D12 excluded → no; _DECISIONS overrides both, each with its source.

Usage:
    python scripts/build_society_registry.py \
        --workbook /mnt/data1/klug/datasets/evidence_extraction/societies_by_discipline.xlsx
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import openpyxl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evident.corpus import Scope, ScopeReason, load_societies  # noqa: E402

_OUT = "corpus/societies.csv"
_SURVEY = "corpus/grading/society_grading_survey.csv"
_SHEET = "Detail"
_COLUMNS = ["society", "name", "name_variants", "discipline", "subdiscipline", "region", "guidelines_url",
            "in_scope", "scope_reason", "scope_note", "also_in"]
_VARIANT_SEPARATOR = "|"

# Survey exclusion (D12) by the survey's family column → reason and note
_D12_PREFIX = "Excluded (D12"
_D12_NOTE = "D12 (2026-11-19): "
_D12_REASONS = {
    "No own guidelines found": (ScopeReason.NO_GUIDELINES, "no own guidelines found"),
    "Unclear (to search)": (ScopeReason.NO_GUIDELINES, "no guidelines located"),
    "Consensus only (no grading)": (ScopeReason.NOT_GRADED, "consensus only"),
}

# A row naming the same body as another: merged into it (one owner per guideline, as the manifest)
_ALIASES = {"SSC": "SCCM"}  # Surviving Sepsis Campaign: SCCM lead, ESICM joint

# Variants that are another society's code: ambiguous for discovery
_DROPPED_VARIANTS = {("CHEST", "ACCP"), ("ESPRad", "ESPR")}

# M6.0 review decisions (2026-12-04) overriding the survey: (scope, reason, note)
_DECISIONS = {
    "AGREE": (Scope.NO, ScopeReason.NO_GUIDELINES, "M6.0 review: appraisal instrument, spec §4.3"),
    "Cochrane": (Scope.NO, ScopeReason.NO_GUIDELINES, "M6.0 review: systematic reviews, no recommendations"),
    "GRADE": (Scope.NO, ScopeReason.NO_GUIDELINES, "M6.0 review: GRADE Working Group, methods only"),
    "WSS": (Scope.NO, ScopeReason.ENDORSES_ONLY, "M6.0 review: endorses AASM guidelines"),
    "NICE": (Scope.YES, None, "M6.0 review, roadmap exception: strength from wording, not graded (D9); eligibility per document"),
    "NCCN": (Scope.YES, None, "M6.0 review, roadmap exception: categories, evidence axis only (D7); eligibility per document"),
    "WHO": (Scope.YES, None, "M6.0 review, roadmap exception: GRADE; mostly website-only, no DOI (M6.1)"),
    "AWMF": (Scope.YES, None, "M6.0 review, roadmap exception: English-language guidelines only (NON_ENGLISH)"),
}


def registry_rows(detail: list[dict], survey: list[dict]) -> list[dict]:
    """One registry row per society code, in workbook order; a repeated code or alias adds also_in and variants."""
    by_code: dict[str, dict] = {}
    for d in detail:
        listed = d["society"].strip()
        code = _ALIASES.get(listed, listed)
        variants = [v.strip() for v in (d.get("name_variants") or "").split(_VARIANT_SEPARATOR)
                    if v.strip() and (code, v.strip()) not in _DROPPED_VARIANTS]

        row = by_code.get(code)
        if row is not None:
            if listed == code:
                row["also_in"] = d["discipline"]
            row["_variants"] += [v for v in variants if v not in row["_variants"]]
            continue

        by_code[code] = {
            "society": code, "name": d["name"].strip(), "_variants": variants,
            "discipline": d["discipline"], "subdiscipline": d.get("subdiscipline") or "", "region": d["region"],
            "guidelines_url": d["guidelines_url"].strip(), "also_in": "",
        }

    scope = {s["society"]: _scope(s) for s in survey}
    rows = []
    for code, r in by_code.items():
        decided, reason, note = scope[code]
        variants = _VARIANT_SEPARATOR.join(r.pop("_variants"))
        rows.append({**r, "name_variants": variants, "in_scope": decided.value,
                     "scope_reason": reason.value if reason else "", "scope_note": note})
    return rows


def write_registry(path: str, rows: list[dict]) -> None:
    """Write once: the registry is reviewed by hand from now on, so an existing file is never replaced."""
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _scope(survey_row: dict) -> tuple[Scope, ScopeReason | None, str]:
    code = survey_row["society"]
    if code in _DECISIONS:
        return _DECISIONS[code]
    if not survey_row["inclusion"].startswith(_D12_PREFIX):
        return Scope.YES, None, ""
    reason, why = _D12_REASONS[survey_row["family"]]
    return Scope.NO, reason, _D12_NOTE + why


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", required=True)
    parser.add_argument("--survey", default=_SURVEY)
    parser.add_argument("--out", default=_OUT)
    args = parser.parse_args()

    sheet = openpyxl.load_workbook(args.workbook, read_only=True)[_SHEET]
    header, *data = sheet.iter_rows(values_only=True)
    detail = [dict(zip(header, r)) for r in data if any(r)]
    with open(args.survey, newline="", encoding="utf-8") as f:
        survey = list(csv.DictReader(f))

    try:
        write_registry(args.out, registry_rows(detail, survey))
    except FileExistsError:
        sys.exit(f"{args.out} exists and is maintained by hand; edit it, or delete it to regenerate")

    societies = load_societies(args.out)  # fails on any invalid row
    counts = {s: sum(x.scope == s for x in societies) for s in Scope}
    print(f"{len(detail)} Detail rows → {len(societies)} societies "
          f"({', '.join(f'{n} {s.value}' for s, n in counts.items())}) → {args.out}")


if __name__ == "__main__":
    main()
