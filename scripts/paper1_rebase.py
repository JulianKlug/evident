"""Move the M4 duplicate inputs to another snapshot: frozen verdicts and the human-check key, matched by exact text.

Row ordinals shift between snapshots (parser fixes join or drop rows); texts identify a statement.

    frozen DB + snapshot ─▶ screened pairs (BioLORD on CPU, as publish --package)
    live ledger ──────────┴─▶ one verdict per screened pair, by doi + ordinals + texts ─▶ --verdicts-out
    human sample + key ───┴─▶ each reviewed pair at its new ordinals; texts no longer screened → dropped ─▶ --key-out

Usage:
    python scripts/paper1_rebase.py --db <data root>/frozen/paper1_snapshot9_2026-12-03.sqlite --snapshot 9 \
        --ledger corpus/dedup/live_verdicts.csv --verdicts-out corpus/dedup/paper1_s9_verdicts.csv \
        --sample corpus/dedup/audit/human_final_sample.csv --key corpus/dedup/audit/human_final_key.csv \
        --key-out corpus/dedup/audit/human_final_key_s9.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter
from collections.abc import Sequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evident.dedup import CandidatePair, VerdictRow, read_verdict_rows, write_adjudications  # noqa: E402
from evident.extraction import load_similarity_model  # noqa: E402
from evident.pipeline import duplicate_candidates  # noqa: E402
from evident.store import AccessMode, Store  # noqa: E402

_MANIFEST = "corpus/manifest.csv"
_DEVICE = "cpu"  # same similarities as publish --package
_KEY_COLUMNS = ["id", "stratum", "doi", "ordinal_a", "ordinal_b", "verdict"]


def frozen_verdicts(screened: Sequence[CandidatePair], ledger: Sequence[VerdictRow]) -> list[VerdictRow]:
    """The ledger verdict of each screened pair, matched on doi, ordinals and both texts, as live publish (resolve).

    Example: "X"/"Y" judged at rows 3, 5 (old snapshot) and at 2, 4 (new) → the 2, 4 verdict.
    Raises ValueError when a pair has no verdict or several.
    """
    by_key: dict[tuple[str, int, int, str, str], list[VerdictRow]] = {}
    for row in ledger:
        p = row[0]
        by_key.setdefault((p.doi, p.ordinal_a, p.ordinal_b, p.text_a, p.text_b), []).append(row)

    rows, problems = [], []
    for p in screened:
        found = by_key.get((p.doi, p.ordinal_a, p.ordinal_b, p.text_a, p.text_b), [])
        if len(found) != 1:
            problems.append(f"{p.doi} rows {p.ordinal_a}, {p.ordinal_b}: {len(found)} verdicts")
            continue
        _, verdict, reason, model, digest = found[0]
        rows.append((p, verdict, reason, model, digest))

    if problems:
        raise ValueError("; ".join(problems))
    return rows


def rebased_key(key: Sequence[dict], sample: dict[str, dict], screened: Sequence[CandidatePair]
                ) -> tuple[list[dict], list[str]]:
    """(key rows at the screened pair holding the same two texts, ids with no single such pair)."""
    by_texts = Counter((p.doi, frozenset((p.text_a, p.text_b))) for p in screened)
    pair_of = {(p.doi, frozenset((p.text_a, p.text_b))): p for p in screened}

    rows, dropped = [], []
    for k in key:
        texts = (k["doi"], frozenset((sample[k["id"]]["text_a"], sample[k["id"]]["text_b"])))
        if by_texts[texts] != 1:
            dropped.append(k["id"])
            continue
        p = pair_of[texts]
        rows.append({**k, "ordinal_a": p.ordinal_a, "ordinal_b": p.ordinal_b})
    return rows, dropped


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True)
    parser.add_argument("--snapshot", type=int, required=True)
    parser.add_argument("--manifest", default=_MANIFEST)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--verdicts-out", required=True)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--key-out", required=True)
    args = parser.parse_args()

    # Screen the snapshot exactly as publish --package does
    with Store.open(args.db, AccessMode.READ_ONLY) as store:
        revision = store.get_extractor_version(store.get_snapshot(args.snapshot).extractor_version_id).embedding_revision
        screened = duplicate_candidates(store, args.snapshot, args.manifest, load_similarity_model(_DEVICE, revision))

    try:
        verdicts = frozen_verdicts(screened, read_verdict_rows(args.ledger))
    except ValueError as e:
        sys.exit(str(e))
    write_adjudications(args.verdicts_out, verdicts)
    print(f"{len(verdicts)} verdicts for {len(screened)} screened pairs → {args.verdicts_out}")

    # Reviewed pairs at their new ordinals
    sample = {r["id"]: r for r in _read(args.sample)}
    rows, dropped = rebased_key(_read(args.key), sample, screened)
    with open(args.key_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_KEY_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} reviewed pairs → {args.key_out}; dropped (texts not screened): {', '.join(dropped) or 'none'}")


def _read(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    main()
