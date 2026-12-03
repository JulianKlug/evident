"""Draw the 15-pair human check of the duplicate verdicts, and score it once labelled.

A check, not an accuracy estimate: 0 errors in 15 still allows up to 22% (95% Clopper–Pearson).
Table S2 (no duplicate removal) bounds the effect of wrong merges; this sample looks where errors matter:

    out/paper_drafts/paper1_v2/duplicates.csv ─┬─ 5 removed copies whose grade differs from the kept copy  (grade enters tables)
                                               └─ 5 removed copies with the same grade
    judges/disagreements.csv ─────────────────── 5 pairs the first two judges split (the third decided)
                                               ▼ fixed seed, shuffled, verdicts hidden
    corpus/dedup/audit/human_sample.csv  (label: same / different)  +  human_key.csv

draw-final (audit I7): the first sample was drawn under the three-judge rule, then the rule changed to "both
judges agree and equal grade". This draws a new blind sample from the final clusters:

    live ledger + duplicates.csv ─┬─ merged (removed copy beside the copy kept)
                                  ├─ judged duplicate by both judges, kept apart because grades differ
                                  └─ judged distinct
                                  ▼ seed 1, n per stratum, pairs of the first sample left out, shuffled
    corpus/dedup/audit/human_final_sample.csv  (label: same / different)  +  human_final_key.csv

Usage:
    python scripts/paper1_dedup_human_sample.py draw  [--duplicates out/paper_drafts/paper1_v2/duplicates.csv]
    python scripts/paper1_dedup_human_sample.py score
    python scripts/paper1_dedup_human_sample.py draw-final [--duplicates …] [--n-per-stratum 10]
    python scripts/paper1_dedup_human_sample.py score-final
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys

from scipy.stats import beta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evident.dedup import Verdict, load_adjudications  # noqa: E402

_SEED = 0
_N_GRADE_CONFLICT = 5
_N_SAME_GRADE = 5
_N_SPLIT = 5
_CONFIDENCE = 0.95
_DUPLICATES = "out/paper_drafts/paper1_v2/duplicates.csv"
_DISAGREEMENTS = "corpus/dedup/judges/disagreements.csv"
_VERDICTS = "corpus/dedup/paper1_verdicts.csv"
_SAMPLE = "corpus/dedup/audit/human_sample.csv"
_KEY = "corpus/dedup/audit/human_key.csv"

_LEDGER = "corpus/dedup/live_verdicts.csv"
_FINAL_SEED = 1
_N_PER_STRATUM = 10
_FINAL_SAMPLE = "corpus/dedup/audit/human_final_sample.csv"
_FINAL_KEY = "corpus/dedup/audit/human_final_key.csv"
MERGED = "merged"
KEPT_GRADE_DIFFERS = "judged duplicate, grades differ, kept"
JUDGED_DISTINCT = "judged distinct"

_SAME, _DIFFERENT = "same", "different"  # human labels
_TRUE = "True"  # duplicates.csv same_grade cell


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["draw", "score", "draw-final", "score-final"])
    parser.add_argument("--duplicates", default=_DUPLICATES)
    parser.add_argument("--n-per-stratum", type=int, default=_N_PER_STRATUM)
    args = parser.parse_args()
    if args.command == "draw":
        _draw(args.duplicates)
        return
    if args.command == "draw-final":
        _draw_final(args.duplicates, args.n_per_stratum)
        return
    if args.command == "score-final":
        _score(_FINAL_SAMPLE, _FINAL_KEY)
        return
    _score(_SAMPLE, _KEY)


def final_strata(ledger_path: str, duplicates_path: str) -> dict[str, list[dict]]:
    """Ledger pairs by what the final rule did with them: merged, kept apart for grade, or judged distinct."""
    kept_by = {(r["doi"], r["removed_ordinal"]): r["kept_ordinal"] for r in _read(duplicates_path)}

    def root(doi: str, ordinal: str) -> str:
        while (doi, ordinal) in kept_by:
            ordinal = kept_by[(doi, ordinal)]
        return ordinal

    strata: dict[str, list[dict]] = {MERGED: [], KEPT_GRADE_DIFFERS: [], JUDGED_DISTINCT: []}
    for r in _read(ledger_path):
        if r["verdict"] == Verdict.DISTINCT.value:
            strata[JUDGED_DISTINCT].append(r)
            continue
        merged = root(r["doi"], r["ordinal_a"]) == root(r["doi"], r["ordinal_b"])
        strata[MERGED if merged else KEPT_GRADE_DIFFERS].append(r)
    return strata


def _draw_final(duplicates_path: str, n_per_stratum: int) -> None:
    rng = random.Random(_FINAL_SEED)
    first = {(r["doi"], r["ordinal_a"], r["ordinal_b"]) for r in _read(_KEY)}
    items = []
    for stratum, pairs in final_strata(_LEDGER, duplicates_path).items():
        fresh = [p for p in pairs if (p["doi"], p["ordinal_a"], p["ordinal_b"]) not in first]
        for p in rng.sample(fresh, min(n_per_stratum, len(fresh))):
            items.append((stratum, p["doi"], p["ordinal_a"], p["ordinal_b"], p["text_a"], p["text_b"], p["verdict"]))
    rng.shuffle(items)

    with open(_FINAL_SAMPLE, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "doi", "text_a", "text_b", "label", "note"])
        for i, (_, doi, _, _, a, b, _) in enumerate(items, start=1):
            w.writerow([i, doi, a, b, "", ""])
    with open(_FINAL_KEY, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "stratum", "doi", "ordinal_a", "ordinal_b", "verdict"])
        for i, (stratum, doi, oa, ob, _, _, verdict) in enumerate(items, start=1):
            w.writerow([i, stratum, doi, oa, ob, verdict])
    print(f"{len(items)} pairs → {_FINAL_SAMPLE} (label each '{_SAME}' or '{_DIFFERENT}'); key → {_FINAL_KEY}")


def _draw(duplicates_path: str) -> None:
    rng = random.Random(_SEED)
    removed = _read(duplicates_path)
    conflict = [r for r in removed if r["same_grade"] != _TRUE]
    same = [r for r in removed if r["same_grade"] == _TRUE]

    # Merges: the kept and the removed copy, as the tables see them
    items = [("merged, grade differs", r["doi"], r["kept_ordinal"], r["removed_ordinal"], r["kept_text"],
              r["removed_text"], Verdict.DUPLICATE.value) for r in rng.sample(conflict, _N_GRADE_CONFLICT)]
    items += [("merged, same grade", r["doi"], r["kept_ordinal"], r["removed_ordinal"], r["kept_text"],
               r["removed_text"], Verdict.DUPLICATE.value) for r in rng.sample(same, _N_SAME_GRADE)]

    # Split pairs: the consensus verdict the third judge decided
    final = {(a.doi, a.ordinal_a, a.ordinal_b): a.verdict.value for a in load_adjudications(_VERDICTS)}
    for r in rng.sample(_read(_DISAGREEMENTS), _N_SPLIT):
        key = (r["doi"], int(r["ordinal_a"]), int(r["ordinal_b"]))
        items.append(("judges split", r["doi"], r["ordinal_a"], r["ordinal_b"], r["text_a"], r["text_b"], final[key]))
    rng.shuffle(items)

    with open(_SAMPLE, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "doi", "text_a", "text_b", "label", "note"])
        for i, (_, doi, _, _, a, b, _) in enumerate(items, start=1):
            w.writerow([i, doi, a, b, "", ""])
    with open(_KEY, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "stratum", "doi", "ordinal_a", "ordinal_b", "verdict"])
        for i, (stratum, doi, oa, ob, _, _, verdict) in enumerate(items, start=1):
            w.writerow([i, stratum, doi, oa, ob, verdict])
    print(f"{len(items)} pairs → {_SAMPLE} (label each '{_SAME}' or '{_DIFFERENT}'); key → {_KEY}")


def stratum_errors(sample_path: str, key_path: str) -> dict[str, list[int]]:
    """Per stratum, 1 per pair whose reviewer label disagrees with the judges' verdict, else 0."""
    labels = {r["id"]: r["label"].strip().lower() for r in _read(sample_path)}
    missing = [i for i, label in labels.items() if label not in (_SAME, _DIFFERENT)]
    if missing:
        raise ValueError(f"unlabelled or invalid: ids {', '.join(missing)} (use '{_SAME}' or '{_DIFFERENT}')")

    errors_by_stratum: dict[str, list[int]] = {}
    for r in _read(key_path):
        human = Verdict.DUPLICATE.value if labels[r["id"]] == _SAME else Verdict.DISTINCT.value
        errors_by_stratum.setdefault(r["stratum"], []).append(int(human != r["verdict"]))
    return errors_by_stratum


def _score(sample_path: str, key_path: str) -> None:
    try:
        errors_by_stratum = stratum_errors(sample_path, key_path)
    except ValueError as e:
        sys.exit(str(e))

    for stratum, errors in sorted(errors_by_stratum.items()):
        print(f"{stratum}: {sum(errors)}/{len(errors)} errors")
    n = sum(len(e) for e in errors_by_stratum.values())
    k = sum(sum(e) for e in errors_by_stratum.values())
    low, high = _clopper_pearson(k, n)
    print(f"all: {k}/{n} errors, {_CONFIDENCE:.0%} CI {low:.1%}–{high:.1%} (stratified sample, not a corpus rate)")


def _clopper_pearson(k: int, n: int) -> tuple[float, float]:
    alpha = 1 - _CONFIDENCE
    low = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    high = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(low), float(high)


def _read(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    main()
