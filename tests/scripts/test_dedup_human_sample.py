"""Tests for scripts/paper1_dedup_human_sample.py draw-final: a blind sample under the final merge rule (audit I7)."""

import csv

import scripts.paper1_dedup_human_sample as sample_script

_LEDGER_HEADER = ["doi", "ordinal_a", "ordinal_b", "biolord", "lexical", "verdict", "reason", "model", "model_digest",
                  "text_a", "text_b"]


def _ledger(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(_LEDGER_HEADER)
        for doi, a, b, verdict in rows:
            w.writerow([doi, a, b, 0.9, 0.9, verdict, "r", "m", "d", f"text {a}", f"text {b}"])


def _duplicates(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["doi", "society", "kept_ordinal", "removed_ordinal", "same_grade", "kept_text", "removed_text"])
        for doi, kept, removed in rows:
            w.writerow([doi, "S", kept, removed, "True", f"text {kept}", f"text {removed}"])


def test_strata_follow_the_final_clusters(tmp_path):
    ledger, dups = tmp_path / "ledger.csv", tmp_path / "dups.csv"
    _ledger(ledger, [("d", 0, 1, "duplicate"),   # merged: 1 removed into 0
                     ("d", 0, 2, "duplicate"),   # judged duplicate, kept apart (grades differed)
                     ("d", 3, 4, "distinct")])
    _duplicates(dups, [("d", 0, 1)])

    pairs = sample_script.final_strata(str(ledger), str(dups))

    assert {s: [(p["doi"], p["ordinal_a"], p["ordinal_b"]) for p in ps] for s, ps in pairs.items()} == {
        sample_script.MERGED: [("d", "0", "1")],
        sample_script.KEPT_GRADE_DIFFERS: [("d", "0", "2")],
        sample_script.JUDGED_DISTINCT: [("d", "3", "4")],
    }


def test_merge_through_a_chain_counts_as_merged(tmp_path):
    # 2 removed into 1, 1 removed into 0: the pair (0, 2) is one cluster
    ledger, dups = tmp_path / "ledger.csv", tmp_path / "dups.csv"
    _ledger(ledger, [("d", 0, 2, "duplicate")])
    _duplicates(dups, [("d", 0, 1), ("d", 1, 2)])
    assert [p["ordinal_b"] for p in sample_script.final_strata(str(ledger), str(dups))[sample_script.MERGED]] == ["2"]
