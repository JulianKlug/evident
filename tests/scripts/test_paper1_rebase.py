"""Tests for scripts/paper1_rebase.py: move the M4 duplicate inputs from one snapshot to another by exact text."""

import pytest

import scripts.paper1_rebase as rebase
from evident.dedup import CandidatePair, Verdict


def _pair(a, b, text_a, text_b, doi="d"):
    return CandidatePair(doi, a, b, 0.9, 0.8, text_a, text_b)


def test_verdict_needs_ordinals_and_texts_as_live_publish():
    # "X"/"Y" judged at rows 3, 5 (old snapshot) and again at 2, 4 (new): only the 2, 4 verdict applies
    ledger = [(_pair(3, 5, "X", "Y"), Verdict.DUPLICATE, "old", "m", "dg"),
              (_pair(2, 4, "X", "Y"), Verdict.DISTINCT, "new", "m", "dg"),
              (_pair(2, 4, "old", "older"), Verdict.DUPLICATE, "stale", "m", "dg")]
    screened = [_pair(2, 4, "X", "Y")]

    rows = rebase.frozen_verdicts(screened, ledger)

    assert [(p.ordinal_a, p.ordinal_b, v, reason) for p, v, reason, *_ in rows] == [(2, 4, Verdict.DISTINCT, "new")]


def test_screened_pair_without_verdict_fails():
    with pytest.raises(ValueError, match="d rows 0, 1"):
        rebase.frozen_verdicts([_pair(0, 1, "A", "B")], [])


def test_conflicting_verdicts_for_the_same_texts_fail():
    ledger = [(_pair(0, 1, "X", "Y"), Verdict.DUPLICATE, "", "m", "dg"),
              (_pair(0, 1, "X", "Y"), Verdict.DISTINCT, "", "m", "dg")]
    with pytest.raises(ValueError, match="2 verdicts"):
        rebase.frozen_verdicts([_pair(0, 1, "X", "Y")], ledger)


def test_key_rows_move_to_the_new_ordinals_and_missing_texts_drop():
    key = [{"id": "1", "stratum": "merged", "doi": "d", "ordinal_a": "4", "ordinal_b": "6", "verdict": "duplicate"},
           {"id": "2", "stratum": "merged", "doi": "d", "ordinal_a": "0", "ordinal_b": "1", "verdict": "duplicate"}]
    sample = {"1": {"text_a": "X", "text_b": "Y"}, "2": {"text_a": "fragment", "text_b": "Y"}}
    screened = [_pair(2, 5, "Y", "X")]  # order swapped: X is now after Y; "fragment" is gone

    rows, dropped = rebase.rebased_key(key, sample, screened)

    assert [(r["id"], r["ordinal_a"], r["ordinal_b"]) for r in rows] == [("1", 2, 5)]
    assert dropped == ["2"]


def test_texts_screened_twice_drop_the_pair():
    key = [{"id": "1", "stratum": "s", "doi": "d", "ordinal_a": "0", "ordinal_b": "1", "verdict": "distinct"}]
    screened = [_pair(0, 1, "X", "Y"), _pair(1, 3, "Y", "X")]
    rows, dropped = rebase.rebased_key(key, {"1": {"text_a": "X", "text_b": "Y"}}, screened)
    assert rows == [] and dropped == ["1"]
