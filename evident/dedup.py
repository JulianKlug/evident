"""Within-guideline duplicate recommendations: screen, frozen LLM verdicts, clusters (spec §5 amendment).

    rows of one guideline ─┬─ BioLORD cosine ≥ 0.75 ─┐
                           └─ lexical ratio ≥ 0.70 ──┴─▶ screen ─▶ [CandidatePair]
                                                                     │ scripts/paper1_dedup_adjudicate.py (LLM, offline)
                                                                     ▼  two judges per pair
                                                                     │ scripts/paper1_dedup_consensus.py (both must say duplicate)
                                                                     ▼
    corpus/dedup/paper1_verdicts.csv ─▶ load_adjudications ─▶ check_complete (every screened pair, nothing else)
                                                          └─▶ deduplicate ─▶ kept rows (one per cluster;
                                                                 copies with different mapped grades never merge)

    Live map (M5): corpus/dedup/live_verdicts.csv, a ledger that only grows (merge_rows)
        screen ─▶ resolve: verdict applies only when doi, ordinals AND both texts match ─▶ unresolved pairs block publish

Pure apart from the CSV read/write. publish never calls an LLM: it recomputes the screen and
fails closed when a screened pair lacks a verdict (DedupVerdictError).
"""

from __future__ import annotations

import csv
import difflib
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, replace
from enum import Enum
from typing import Sequence

import numpy as np
from scipy.stats import beta

from evident.analytics import HarmonizedRow
from evident.domain import AxisStatus, Category

SCREEN_BIOLORD = 0.75  # cosine; abbreviation copies ("NMBA" vs "neuromuscular-blocking agent") score 0.6–0.8
SCREEN_LEXICAL = 0.70  # character ratio of the normalized texts

# "(strong recommendation; high-certainty evidence)." at the end of a recommendation
_GRADE_TAIL = re.compile(r"\((?:[^()]*?\b(?:recommendation|evidence)\b[^()]*)\)\s*\.?\s*$", re.IGNORECASE)
_NON_ALPHANUMERIC = re.compile(r"[^0-9a-z]")

_COLUMNS = ("doi", "ordinal_a", "ordinal_b", "biolord", "lexical", "verdict", "reason", "model", "model_digest",
            "text_a", "text_b")
_FLOAT_DIGITS = 4
MODEL_SEPARATOR = "+"  # consensus verdicts name both judges
JUDGE_MODELS = ("qwen38-64k:latest", "gemma3:27b")  # the M4 judge pair; live verdicts use the same two
SPLIT_REASON = "judges disagree; both copies kept"  # in doubt, nothing is removed
_HUMAN_SAME, _HUMAN_DIFFERENT = "same", "different"  # labels in the human check sample
_CI_LEVEL = 0.95

# Each judge's prompt (scripts/paper1_dedup_adjudicate.py); the package exports it for the supplement
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"duplicate": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["duplicate", "reason"],
}

JUDGE_PROMPT = """Two statements were extracted from the same clinical practice guideline: {title}
Decide whether they are the SAME recommendation written twice (for example once in a summary list and
once in the body or a table), or two DIFFERENT recommendations.

SAME recommendation, even when:
- one omits population words that only restate the guideline's scope (e.g. "in critically ill adults")
  or a list header the other spells out;
- abbreviations differ (e.g. NMBA = neuromuscular-blocking agent, CRRT = continuous renal replacement therapy);
- one is cut off mid-sentence, has OCR or line-break noise, or lacks "We suggest" / "We recommend";
- one appends remarks, rationale, examples, evidence-gap text or the grade, without a further recommendation;
- the strength wording differs (recommend vs suggest).

DIFFERENT recommendations when they differ in patient subgroup (e.g. sepsis vs kidney injury, ARDS vs
acute hypoxemic respiratory failure, adults vs children), intervention, comparator, purpose or outcome
(e.g. "to reduce opioid use" vs "to improve analgesia"), direction (for vs against), setting or timing,
or when one covers only part of the other.

Statement A: {a}
Statement B: {b}

Answer in JSON: {{"duplicate": true or false, "reason": "at most 12 words"}}"""



class Verdict(str, Enum):
    DUPLICATE = "duplicate"  # same population, intervention, comparator and direction, restated
    DISTINCT = "distinct"


class DedupVerdictError(ValueError):
    """The frozen verdicts do not cover exactly the screened pairs; the package refuses to render."""

    def __init__(self, problems: list[str]):
        super().__init__("Duplicate verdicts out of step with the screen:\n" + "\n".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class CandidatePair:
    doi: str
    ordinal_a: int  # ordinal_a < ordinal_b
    ordinal_b: int
    biolord: float
    lexical: float
    text_a: str
    text_b: str


@dataclass(frozen=True)
class Adjudication:
    doi: str
    ordinal_a: int
    ordinal_b: int
    verdict: Verdict
    reason: str
    model: str = ""
    text_a: str = ""  # the statements judged; a verdict applies to these texts only
    text_b: str = ""


# (pair, verdict, reason, model, model digest): one verdict file row, as write_adjudications takes it
VerdictRow = tuple[CandidatePair, Verdict, str, str, str]


@dataclass(frozen=True)
class RemovedRow:
    """One row dropped as a copy; duplicates.csv in the package."""
    doi: str
    society: str
    kept_ordinal: int
    removed_ordinal: int
    same_grade: bool
    kept_text: str
    removed_text: str


@dataclass(frozen=True)
class DedupResult:
    kept: list[HarmonizedRow]               # input order, one row per duplicate cluster
    removed: dict[tuple[str, int], int]     # (doi, removed ordinal) → kept ordinal
    n_grade_conflicts: int                  # clusters whose copies differ in harmonized grade (a missing axis)
    removed_by_society: dict[str, int]
    n_blocked_by_grade: int = 0             # duplicate verdicts not merged: mapped grades differ


# ── screen ──────────────────────────────────────────────────────

def lexical_ratio(a: str, b: str) -> float:
    """Character similarity of the normalized texts; PDF noise ("inhi- bitor", "ﬁ", trailing grade) → 1.0."""
    return difflib.SequenceMatcher(None, _normalize(a), _normalize(b), autojunk=False).ratio()


def screen(doi: str, ordinals: Sequence[int], texts: Sequence[str], sim: np.ndarray) -> list[CandidatePair]:
    """Pairs of one guideline's rows at or above either screen threshold; sim is the BioLORD cosine matrix."""
    pairs = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            biolord = float(sim[i, j])
            lexical = lexical_ratio(texts[i], texts[j])
            if biolord < SCREEN_BIOLORD and lexical < SCREEN_LEXICAL:
                continue

            (oa, ta), (ob, tb) = sorted([(ordinals[i], texts[i]), (ordinals[j], texts[j])])
            pairs.append(CandidatePair(doi, oa, ob, round(biolord, _FLOAT_DIGITS), round(lexical, _FLOAT_DIGITS),
                                       ta, tb))
    return sorted(pairs, key=lambda p: (p.ordinal_a, p.ordinal_b))


def _normalize(text: str) -> str:
    text = _GRADE_TAIL.sub("", unicodedata.normalize("NFKC", text))
    return _NON_ALPHANUMERIC.sub("", text.lower())


# ── verdict file ────────────────────────────────────────────────

def write_adjudications(path: str, rows: Sequence[tuple[CandidatePair, Verdict, str, str, str]]) -> None:
    """rows: (pair, verdict, reason, model, model digest), sorted by doi then ordinals."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(_COLUMNS)
        for p, verdict, reason, model, digest in sorted(rows, key=lambda r: (r[0].doi, r[0].ordinal_a,
                                                                           r[0].ordinal_b)):
            w.writerow([p.doi, p.ordinal_a, p.ordinal_b, p.biolord, p.lexical, verdict.value, reason, model, digest,
                        p.text_a, p.text_b])


def load_adjudications(path: str) -> list[Adjudication]:
    with open(path, newline="", encoding="utf-8") as f:
        return [Adjudication(r["doi"], int(r["ordinal_a"]), int(r["ordinal_b"]), Verdict(r["verdict"]), r["reason"],
                             r["model"], r["text_a"], r["text_b"])
                for r in csv.DictReader(f)]


def read_verdict_rows(path: str) -> list[VerdictRow]:
    """Every row of a verdict file, scores and digests included, for rewriting it (merge_rows)."""
    with open(path, newline="", encoding="utf-8") as f:
        return [(CandidatePair(r["doi"], int(r["ordinal_a"]), int(r["ordinal_b"]), float(r["biolord"]),
                               float(r["lexical"]), r["text_a"], r["text_b"]),
                 Verdict(r["verdict"]), r["reason"], r["model"], r["model_digest"])
                for r in csv.DictReader(f)]


def merge_rows(ledger: Sequence[VerdictRow], new: Sequence[VerdictRow]) -> list[VerdictRow]:
    """The live ledger plus new verdicts; nothing is dropped, so verdicts of replaced texts stay as history.

    A pair judged again with the same texts must get the same verdict (else DedupVerdictError); it is kept once.
    """
    merged = {_text_key_of_pair(row[0]): row for row in ledger}
    problems = []
    for row in new:
        key = _text_key_of_pair(row[0])
        old = merged.get(key)
        if old is not None and old[1] != row[1]:
            problems.append(f"{key[0]} rows {key[1]}, {key[2]}: ledger says {old[1].value}, new verdict {row[1].value}")
            continue
        merged.setdefault(key, row)
    if problems:
        raise DedupVerdictError(problems)
    return list(merged.values())


def check_complete(pairs: Sequence[CandidatePair], adjudications: Sequence[Adjudication]) -> None:
    """Exactly one verdict per screened pair; a verdict for an unscreened pair means another run or screen."""
    screened = {(p.doi, p.ordinal_a, p.ordinal_b) for p in pairs}
    judged = Counter((a.doi, a.ordinal_a, a.ordinal_b) for a in adjudications)
    problems = [f"{d} rows {a}, {b}: no verdict" for d, a, b in sorted(screened - set(judged))]
    problems += [f"{d} rows {a}, {b}: not screened" for d, a, b in sorted(set(judged) - screened)]
    problems += [f"{d} rows {a}, {b}: {n} verdicts" for (d, a, b), n in sorted(judged.items()) if n > 1]
    if problems:
        raise DedupVerdictError(problems)


def resolve(pairs: Sequence[CandidatePair],
            ledger: Sequence[Adjudication]) -> tuple[list[Adjudication], list[CandidatePair]]:
    """Live publish: (the verdict of each screened pair, the pairs without one).

    A verdict applies only when doi, ordinals and both texts match exactly (no normalization): after
    `add --force` ordinal 3 may be another statement, e.g. "We suggest X" → "We recommend Y".
    Verdicts of texts no longer screened stay in the ledger unused. Two verdicts for one pair and its
    texts: DedupVerdictError. A missing verdict is never read as distinct; the caller blocks on it.
    """
    counts = Counter(_text_key(a) for a in ledger)
    problems = [f"{d} rows {oa}, {ob}: {n} verdicts for the same texts"
                for (d, oa, ob, _, _), n in sorted(counts.items()) if n > 1]
    if problems:
        raise DedupVerdictError(problems)

    by_key = {_text_key(a): a for a in ledger}
    applicable, unresolved = [], []
    for p in pairs:
        verdict = by_key.get(_text_key_of_pair(p))
        if verdict is None:
            unresolved.append(p)
            continue
        applicable.append(verdict)
    return applicable, unresolved


# ── judges ──────────────────────────────────────────────────────

def disagreements(a: Sequence[Adjudication], b: Sequence[Adjudication]) -> list[tuple[str, int, int]]:
    """Pairs two judges decided differently, e.g. for a third judge; sorted (doi, ordinal_a, ordinal_b)."""
    verdicts_b = {_key(x): x.verdict for x in b}
    return sorted(_key(x) for x in a if _key(x) in verdicts_b and verdicts_b[_key(x)] != x.verdict)


def consensus(a: Sequence[Adjudication], b: Sequence[Adjudication]) -> list[Adjudication]:
    """Duplicate only when both judges say so; a split pair is distinct (in doubt, keep both copies).

    The model field names both judges, e.g. "qwen+gemma".
    """
    by_b = {_key(x): x for x in b}
    one_judge = sorted({_key(x) for x in a} ^ set(by_b))
    problems = [f"{d} rows {oa}, {ob}: judged by one model only" for d, oa, ob in one_judge]

    # A stale judge file (before add --force) holds other texts under the same ordinals
    problems += [f"{x.doi} rows {x.ordinal_a}, {x.ordinal_b}: judged different texts"
                 for x in a if _key(x) in by_b and _text_key(x) != _text_key(by_b[_key(x)])]

    out = []
    for first in a:
        second = by_b.get(_key(first))
        if second is None:
            continue
        models = MODEL_SEPARATOR.join((first.model, second.model))
        if first.verdict == second.verdict:
            out.append(replace(first, model=models))
            continue
        out.append(replace(first, verdict=Verdict.DISTINCT, reason=SPLIT_REASON, model=models))

    if problems:
        raise DedupVerdictError(problems)
    return sorted(out, key=_key)


def _key(a: Adjudication) -> tuple[str, int, int]:
    return a.doi, a.ordinal_a, a.ordinal_b


def _text_key(a: Adjudication) -> tuple[str, int, int, str, str]:
    return a.doi, a.ordinal_a, a.ordinal_b, a.text_a, a.text_b


def _text_key_of_pair(p: CandidatePair) -> tuple[str, int, int, str, str]:
    return p.doi, p.ordinal_a, p.ordinal_b, p.text_a, p.text_b


# ── human check ─────────────────────────────────────────────────

@dataclass(frozen=True)
class HumanLabel:
    doi: str
    ordinal_a: int
    ordinal_b: int
    stratum: str   # how the pair was drawn, e.g. "judges split"
    same: bool     # the reviewer read the two texts as one recommendation


@dataclass(frozen=True)
class HumanCheck:
    """The reviewer's labels against the final clusters; exact (Clopper–Pearson) interval on agreement."""
    n: int
    n_agree: int
    n_false_merge: int  # merged, reviewer: different
    n_missed: int       # kept apart, reviewer: same
    agree_ci_low: float
    agree_ci_high: float
    by_stratum: dict[str, dict[str, int]]
    n_missed_grade_differs: int = 0  # of n_missed: kept apart by the equal-grade rule


def load_human_check(sample_path: str, key_path: str) -> list[HumanLabel]:
    """Join the labelled sample (texts, label) with its key (pair, stratum) by id; every pair must be labelled."""
    with open(sample_path, newline="", encoding="utf-8") as f:
        labels = {r["id"]: r["label"].strip().lower() for r in csv.DictReader(f)}
    with open(key_path, newline="", encoding="utf-8") as f:
        key = list(csv.DictReader(f))

    problems = [f"human check id {r['id']}: label {labels.get(r['id'])!r}, expected {_HUMAN_SAME!r} or "
                f"{_HUMAN_DIFFERENT!r}" for r in key if labels.get(r["id"]) not in (_HUMAN_SAME, _HUMAN_DIFFERENT)]
    if problems:
        raise DedupVerdictError(problems)
    return [HumanLabel(r["doi"], int(r["ordinal_a"]), int(r["ordinal_b"]), r["stratum"], labels[r["id"]] == _HUMAN_SAME)
            for r in key]


def score_human_check(labels: Sequence[HumanLabel], rows: Sequence[HarmonizedRow],
                      removed: dict[tuple[str, int], int]) -> HumanCheck:
    """Was each pair merged? Reference: the reviewer's "same" alone.

    Grades are not part of the reference (audit I7): a pair the reviewer reads as one recommendation but the
    equal-grade rule keeps apart is a miss, counted again in n_missed_grade_differs.
    """
    by_key = {(r.doi, r.ordinal): r for r in rows}
    agree, false_merge, missed, missed_grade = [], 0, 0, 0
    by_stratum: dict[str, dict[str, int]] = {}
    for h in labels:
        merged = removed.get((h.doi, h.ordinal_a), h.ordinal_a) == removed.get((h.doi, h.ordinal_b), h.ordinal_b)
        compatible = _merge_axes(_axes(by_key[(h.doi, h.ordinal_a)]), _axes(by_key[(h.doi, h.ordinal_b)])) is not None
        false_merge += merged and not h.same
        missed += h.same and not merged
        missed_grade += h.same and not merged and not compatible
        agree.append(merged == h.same)

        counts = by_stratum.setdefault(h.stratum, {"n": 0, "n_agree": 0})
        counts["n"] += 1
        counts["n_agree"] += merged == h.same

    low, high = _clopper_pearson(sum(agree), len(agree))
    return HumanCheck(len(agree), sum(agree), false_merge, missed, low, high, dict(sorted(by_stratum.items())),
                      missed_grade)


def _clopper_pearson(k: int, n: int) -> tuple[float, float]:
    alpha = 1 - _CI_LEVEL
    low = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return low, high


# ── clusters ────────────────────────────────────────────────────

def deduplicate(rows: Sequence[HarmonizedRow], adjudications: Sequence[Adjudication]) -> DedupResult:
    """Duplicate verdicts → clusters (connected components) per guideline; one kept row each.

    Copies are equivalent only with the same strength, direction and certainty; an axis missing in one
    copy does not block (an extraction gap, not another grade). A merge that would put two different
    mapped grades in one cluster is skipped, e.g. low ~ (no certainty) ~ high keeps low and high apart.
    Kept: both strength and certainty mapped first, then the lowest ordinal (e.g. the summary list).
    """
    by_key = {(r.doi, r.ordinal): r for r in rows}
    parent = {key: key for key in by_key}
    profile = {key: _axes(r) for key, r in by_key.items()}  # per cluster root: the mapped axes so far

    # Union-find over duplicate pairs, e.g. 0–1 and 1–2 → one cluster {0, 1, 2}
    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    n_blocked = 0
    for a in adjudications:
        if a.verdict != Verdict.DUPLICATE:
            continue
        root_a, root_b = find((a.doi, a.ordinal_a)), find((a.doi, a.ordinal_b))
        if root_a == root_b:
            continue
        merged = _merge_axes(profile[root_a], profile[root_b])
        if merged is None:
            n_blocked += 1
            continue
        parent[root_b] = root_a
        profile[root_a] = merged

    clusters: dict[tuple, list[HarmonizedRow]] = {}
    for key, row in by_key.items():
        clusters.setdefault(find(key), []).append(row)

    removed = {}
    n_conflicts = 0
    removed_by_society = Counter()
    for members in clusters.values():
        if len(members) == 1:
            continue

        keep = min(members, key=lambda r: (not _fully_mapped(r), r.ordinal))
        n_conflicts += len({r.grade for r in members}) > 1
        for r in members:
            if r is keep:
                continue
            removed[(r.doi, r.ordinal)] = keep.ordinal
            removed_by_society[r.society] += 1

    kept = [r for r in rows if (r.doi, r.ordinal) not in removed]
    return DedupResult(kept, dict(sorted(removed.items())), n_conflicts, dict(sorted(removed_by_society.items())),
                       n_blocked)


def _axes(row: HarmonizedRow) -> tuple:
    """(strength, direction, certainty); None where the axis is not mapped."""
    return row.grade.strength, row.grade.direction, row.grade.certainty


def _merge_axes(x: tuple, y: tuple):
    """Combined axes of two clusters, or None when a mapped axis differs."""
    if any(a is not None and b is not None and a != b for a, b in zip(x, y)):
        return None
    return tuple(a if a is not None else b for a, b in zip(x, y))


def removed_rows(rows: Sequence[HarmonizedRow], result: DedupResult) -> list[RemovedRow]:
    """Each removed row beside the copy kept in its place, sorted by doi and removed ordinal."""
    by_key = {(r.doi, r.ordinal): r for r in rows}
    out = []
    for (doi, ordinal), kept_ordinal in result.removed.items():
        removed, kept = by_key[(doi, ordinal)], by_key[(doi, kept_ordinal)]
        out.append(RemovedRow(doi, removed.society, kept_ordinal, ordinal, removed.grade == kept.grade,
                              kept.text, removed.text))
    return out


def remap_ordinals(doi: str, ordinals: Sequence[int], removed: dict[tuple[str, int], int]) -> tuple[int, ...]:
    """Ordinals that point to a removed copy point to the kept one instead, e.g. (3, 1) with 3 → 0 gives (0, 1)."""
    return tuple(sorted({removed.get((doi, o), o) for o in ordinals}))


def _fully_mapped(r: HarmonizedRow) -> bool:
    g = r.grade
    return g.category == Category.GRADED and g.strength_status == g.certainty_status == AxisStatus.MAPPED
