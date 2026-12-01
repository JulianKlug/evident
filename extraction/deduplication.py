"""Cross-page deduplication of extracted recommendations."""

from __future__ import annotations

import re
import unicodedata
from enum import Enum
from typing import TYPE_CHECKING, Callable, Optional

import pandas as pd

if TYPE_CHECKING:
    from similarity_evaluation.similarity_models import SimilarityModel


class DedupKey(str, Enum):
    """How pass 1 decides two rows are the same recommendation."""
    WHITESPACE = "whitespace"      # lowercase, collapsed whitespace (legacy)
    ALPHANUMERIC = "alphanumeric"  # trailing grade stripped from the text, then letters and digits only


# "(strong recommendation; high-certainty evidence)." at the end of a recommendation
_GRADE_TAIL = re.compile(r"\((?:[^()]*?\b(?:recommendation|evidence)\b[^()]*)\)\s*\.?\s*$", re.IGNORECASE)
_NON_ALPHANUMERIC = re.compile(r"[^0-9a-z]")

# Reads a row's grade as (strength, direction, certainty), None where an axis does not map.
# Injected by the caller, which owns harmonization; None keeps the legacy, grade-blind dedup.
GradeAxes = Callable[[pd.Series], tuple]
_STRENGTH, _CERTAINTY = 0, 2
_MIN_CONTAINED_CHARS = 40  # letters and digits; shorter texts sit inside many different recommendations


def deduplicate_recommendations(
    df: pd.DataFrame,
    similarity_threshold: float = 0.9,
    similarity_model: SimilarityModel | None = None,
    key: DedupKey = DedupKey.WHITESPACE,
    grade_axes: Optional[GradeAxes] = None,
) -> pd.DataFrame:
    """Remove duplicate recommendations from a DataFrame.

    Pass 1: Exact text match on `key` (default: case-insensitive, whitespace-normalized).
    Pass 2: Semantic similarity dedup (optional, requires similarity_model).

    DedupKey.ALPHANUMERIC merges copies that differ only in PDF text noise, e.g.
    "…lifestyle modification" and "…life- style modiﬁcation (strong recommendation; high-certainty evidence)."

    When deduplicating, keeps the longer text variant.

    Args:
        df: DataFrame with columns [recommendation, class, LOE].
        similarity_threshold: Threshold for semantic similarity dedup.
        similarity_model: Optional model for semantic dedup.
        grade_axes: When given, copies merge only when their grades agree (a missing axis agrees with any);
            exact copies with conflicting grades keep one row, flagged in a `grade_conflict` column.

    Returns:
        Deduplicated DataFrame.
    """
    if df.empty:
        return df.copy()

    # Pass 1: Exact dedup (case-insensitive, stripped)
    df = df.copy()
    if key == DedupKey.ALPHANUMERIC:
        # The grade has its own columns; in the text it only hides duplicates and lowers GT similarity
        df["recommendation"] = df["recommendation"].map(_strip_grade_tail)
        df["_norm"] = df["recommendation"].map(_alphanumeric_key)
    else:
        df["_norm"] = df["recommendation"].str.strip().str.lower().str.replace(r"\s+", " ", regex=True)

    # Group by normalized text, keep the row with the longest original recommendation
    has_page = "page" in df.columns
    if grade_axes is not None:
        df["grade_conflict"] = False
    keep_indices = []
    for _, group in df.groupby("_norm"):
        if grade_axes is None:
            kept_idx = group["recommendation"].str.len().idxmax()
        else:
            kept_idx, conflict = _pick_graded_copy(group, grade_axes)
            df.loc[kept_idx, "grade_conflict"] = conflict
        keep_indices.append(kept_idx)
        # Provenance: the kept row points to the earliest page it appeared on
        if has_page:
            df.loc[kept_idx, "page"] = group["page"].min()

    df = df.loc[keep_indices].drop(columns=["_norm"]).reset_index(drop=True)

    # Pass 1b (grade-aware only): a copy whose text lies inside another's is a restatement, e.g. cut off at a
    # page break; it merges even when its grade conflicts, under the exact-copy rule
    if grade_axes is not None and len(df) > 1:
        df = _merge_contained(df, grade_axes)

    # Pass 2: Semantic dedup (optional)
    if similarity_model is not None and len(df) > 1:
        df = _semantic_dedup(df, similarity_threshold, similarity_model, grade_axes)

    return df


def _pick_graded_copy(group: pd.DataFrame, grade_axes: GradeAxes) -> tuple:
    """(index to keep, grades conflict?) for copies of one text.

    Agreeing grades: the copy with most mapped axes, then the longest (legacy rule).
    Conflicting grades: a copy with strength and certainty mapped, then the earliest page
    (summary tables come first), e.g. p.9 Weak/Low vs p.4 Strong/High → p.4.
    """
    axes = {i: grade_axes(row) for i, row in group.iterrows()}
    conflict = any(not _compatible(a, b) for a in axes.values() for b in axes.values())

    def mapped(i):
        return sum(v is not None for v in axes[i])

    if not conflict:
        return max(group.index, key=lambda i: (mapped(i), len(str(group.loc[i, "recommendation"])), -i)), False

    def complete(i):
        return axes[i][_STRENGTH] is not None and axes[i][_CERTAINTY] is not None

    page = (lambda i: group.loc[i, "page"]) if "page" in group.columns else (lambda i: 0)
    return min(group.index, key=lambda i: (not complete(i), page(i), i)), True


def _merge_contained(df: pd.DataFrame, grade_axes: GradeAxes) -> pd.DataFrame:
    """Group rows whose letters-and-digits text contains another's (≥ _MIN_CONTAINED_CHARS); keep one per group."""
    keys = [_alphanumeric_key(str(t)) for t in df["recommendation"]]
    parent = list(range(len(df)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(df)):
        for j in range(i + 1, len(df)):
            short, long_ = sorted((keys[i], keys[j]), key=len)
            if len(short) >= _MIN_CONTAINED_CHARS and short in long_:
                parent[find(j)] = find(i)

    groups: dict[int, list[int]] = {}
    for i in range(len(df)):
        groups.setdefault(find(i), []).append(i)

    keep = []
    for members in groups.values():
        if len(members) == 1:
            keep.append(members[0])
            continue
        group = df.iloc[members]
        kept_idx, conflict = _pick_graded_copy(group, grade_axes)
        df.loc[kept_idx, "grade_conflict"] = bool(conflict or group["grade_conflict"].any())
        if "page" in df.columns:
            df.loc[kept_idx, "page"] = group["page"].min()
        keep.append(kept_idx)
    return df.loc[sorted(keep)].reset_index(drop=True)


def _compatible(x: tuple, y: tuple) -> bool:
    """Grades agree when no axis is mapped on both sides with different values."""
    return not any(a is not None and b is not None and a != b for a, b in zip(x, y))


def _strip_grade_tail(text: str) -> str:
    return _GRADE_TAIL.sub("", str(text).strip()).strip()


def _alphanumeric_key(text: str) -> str:
    """NFKC (ligatures → letters), lowercase, letters and digits only: "modi ﬁca- tion" → "modification"."""
    return _NON_ALPHANUMERIC.sub("", unicodedata.normalize("NFKC", text).lower())


def _semantic_dedup(
    df: pd.DataFrame,
    threshold: float,
    similarity_model: SimilarityModel,
    grade_axes: Optional[GradeAxes] = None,
) -> pd.DataFrame:
    """Remove semantically similar recommendations, keeping the longer one.

    With grade_axes: only pairs whose grades agree merge ("avoid hypoxaemia" Strong vs "avoid hyperoxaemia"
    Weak stay apart), and the copy with more mapped axes is kept.
    """
    texts = df["recommendation"].tolist()
    pages = df["page"].tolist() if "page" in df.columns else None
    axes = [grade_axes(row) for _, row in df.iterrows()] if grade_axes is not None else None
    n = len(texts)
    to_remove = set()

    for i in range(n):
        if i in to_remove:
            continue
        for j in range(i + 1, n):
            if j in to_remove:
                continue
            if axes is not None and not _compatible(axes[i], axes[j]):
                continue
            sim = similarity_model.compute_similarity(texts[i], texts[j])
            if sim >= threshold:
                # Kept row inherits the earliest page of the pair
                if pages is not None:
                    pages[i] = pages[j] = min(pages[i], pages[j])
                # Keep the better-graded, then the longer recommendation
                rank_i = (sum(v is not None for v in axes[i]) if axes else 0, len(texts[i]))
                rank_j = (sum(v is not None for v in axes[j]) if axes else 0, len(texts[j]))
                if rank_i >= rank_j:
                    to_remove.add(j)
                else:
                    to_remove.add(i)
                    break  # i is removed, stop comparing

    keep_indices = [i for i in range(n) if i not in to_remove]
    if pages is not None:
        df = df.assign(page=pages)
    return df.iloc[keep_indices].reset_index(drop=True)
