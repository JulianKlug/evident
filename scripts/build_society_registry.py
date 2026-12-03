"""Generate corpus/societies.csv once from the society workbook's Detail sheet (M6.0 spec §4.1).

    societies_by_discipline.xlsx (Detail, 391 rows) ──▶ one row per society code ──▶ corpus/societies.csv

After this run the CSV is the source, maintained in git; the workbook becomes a derived view.
Cross-listed societies (ERAS, CPIC) keep their first listing; the second discipline goes to also_in.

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

from evident.corpus import ScopeReason, load_societies  # noqa: E402

_OUT = "corpus/societies.csv"
_SHEET = "Detail"
_COLUMNS = ["society", "name", "name_variants", "discipline", "subdiscipline", "region", "guidelines_url",
            "in_scope", "scope_reason", "also_in"]
_VARIANT_SEPARATOR = "|"

# Bodies the spec (§4.3) already places out of scope; the gold-set review decides the rest
_OUT_OF_SCOPE = {
    "AGREE": ScopeReason.NO_GUIDELINES,     # appraisal instrument
    "Cochrane": ScopeReason.NO_GUIDELINES,  # systematic reviews, no recommendations
    "GIN": ScopeReason.NO_GUIDELINES,
    "GRADE": ScopeReason.NO_GUIDELINES,     # GRADE Working Group: methods
    "FMH-GL": ScopeReason.NO_GUIDELINES,    # portal of other bodies' guidelines
    "WSS": ScopeReason.ENDORSES_ONLY,       # endorses AASM guidelines
}


def registry_rows(detail: list[dict]) -> list[dict]:
    """One registry row per society code, in workbook order; a repeated code adds also_in and its variants."""
    by_code: dict[str, dict] = {}
    for d in detail:
        code = d["society"].strip()
        variants = [v.strip() for v in (d.get("name_variants") or "").split(_VARIANT_SEPARATOR) if v.strip()]

        row = by_code.get(code)
        if row is not None:
            row["also_in"] = d["discipline"]
            row["_variants"] += [v for v in variants if v not in row["_variants"]]
            continue

        reason = _OUT_OF_SCOPE.get(code)
        by_code[code] = {
            "society": code, "name": d["name"].strip(), "_variants": variants,
            "discipline": d["discipline"], "subdiscipline": d.get("subdiscipline") or "", "region": d["region"],
            "guidelines_url": d["guidelines_url"].strip(),
            "in_scope": "no" if reason else "yes", "scope_reason": reason.value if reason else "", "also_in": "",
        }

    return [{**{k: v for k, v in r.items() if k != "_variants"}, "name_variants": _VARIANT_SEPARATOR.join(r["_variants"])}
            for r in by_code.values()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", required=True)
    parser.add_argument("--out", default=_OUT)
    args = parser.parse_args()

    sheet = openpyxl.load_workbook(args.workbook, read_only=True)[_SHEET]
    header, *data = sheet.iter_rows(values_only=True)
    detail = [dict(zip(header, r)) for r in data if any(r)]

    rows = registry_rows(detail)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    societies = load_societies(args.out)  # fails on any invalid row
    print(f"{len(detail)} Detail rows → {len(societies)} societies "
          f"({sum(not s.in_scope for s in societies)} out of scope) → {args.out}")


if __name__ == "__main__":
    main()
