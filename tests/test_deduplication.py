"""Tests for extraction.deduplication."""

import pandas as pd
import pytest

from extraction.deduplication import DedupKey, deduplicate_recommendations


def _make_df(recs, classes=None, loes=None):
    n = len(recs)
    return pd.DataFrame({
        "recommendation": recs,
        "class": classes or ["A"] * n,
        "LOE": loes or ["1"] * n,
    })


class TestExactDedup:
    def test_removes_exact_duplicates(self):
        df = _make_df(["Use drug X", "Use drug X", "Use drug Y"])
        result = deduplicate_recommendations(df)
        assert len(result) == 2

    def test_case_insensitive(self):
        df = _make_df(["Use drug X", "use drug x", "Use Drug Y"])
        result = deduplicate_recommendations(df)
        assert len(result) == 2

    def test_whitespace_normalized(self):
        df = _make_df(["Use drug X", "  Use  drug  X  ", "Use drug Y"])
        result = deduplicate_recommendations(df)
        assert len(result) == 2

    def test_keeps_longer_variant(self):
        df = _make_df(["Use drug X for condition", "Use drug X for condition Y"])
        # These are different after normalization, so both should be kept
        result = deduplicate_recommendations(df)
        assert len(result) == 2

    def test_exact_match_keeps_longer(self):
        # Same content after case normalization, different length
        df = _make_df(["Use Drug X", "use drug x"])
        result = deduplicate_recommendations(df)
        assert len(result) == 1
        assert result.iloc[0]["recommendation"] == "Use Drug X"  # Longer variant

    def test_no_false_dedup(self):
        df = _make_df(["Use drug X for condition A", "Use drug X for condition B"])
        result = deduplicate_recommendations(df)
        assert len(result) == 2

    def test_empty_df(self):
        df = pd.DataFrame(columns=["recommendation", "class", "LOE"])
        result = deduplicate_recommendations(df)
        assert result.empty


class TestSemanticDedup:
    def test_with_mock_model(self):
        """Semantic dedup with a model that always returns high similarity."""
        class AlwaysSimilar:
            def compute_similarity(self, t1, t2):
                return 0.95

        df = _make_df(["Use drug X for HF", "Prescribe drug X for heart failure"])
        result = deduplicate_recommendations(df, similarity_threshold=0.9, similarity_model=AlwaysSimilar())
        assert len(result) == 1

    def test_no_semantic_dedup_without_model(self):
        df = _make_df(["Use drug X for HF", "Prescribe drug X for heart failure"])
        result = deduplicate_recommendations(df, similarity_threshold=0.9, similarity_model=None)
        # Without a model, only exact dedup applies; these are different
        assert len(result) == 2


class TestPageProvenance:
    def test_exact_dedup_keeps_min_page(self):
        df = _make_df(["Use drug X for longer", "use drug x for longer", "Use drug Y"])
        df["page"] = [5, 2, 1]

        out = deduplicate_recommendations(df)

        assert dict(zip(out["recommendation"].str.lower(), out["page"])) == {
            "use drug x for longer": 2, "use drug y": 1,
        }

    def test_semantic_dedup_keeps_min_page(self, fake_similarity_model):
        df = _make_df(["Use drug X in adults with sepsis", "Use drug X in adults with sepsis now"])
        df["page"] = [3, 7]

        out = deduplicate_recommendations(df, similarity_threshold=0.8, similarity_model=fake_similarity_model)

        assert out["recommendation"].tolist() == ["Use drug X in adults with sepsis now"]
        assert out["page"].tolist() == [3]


class TestAlphanumericKey:
    """DedupKey.ALPHANUMERIC: copies of one recommendation that differ in PDF text noise merge."""

    def test_default_key_keeps_noisy_copies_apart(self):
        df = _make_df(["Use drug X in adults", "Use drug X in adults (strong recommendation; high-certainty evidence)."])
        assert len(deduplicate_recommendations(df)) == 2

    def test_trailing_grade_is_stripped_and_copies_merge(self):
        df = _make_df(["Use drug X in adults", "Use drug X in adults (strong recommendation; high-certainty evidence)."])
        result = deduplicate_recommendations(df, key=DedupKey.ALPHANUMERIC)
        assert result["recommendation"].tolist() == ["Use drug X in adults"]

    def test_hyphenation_dashes_and_ligatures_ignored(self):
        df = _make_df(["Add a sodium–glucose cotransporter-2 inhibitor to lifestyle modification",
                       "Add a sodium –glucose cotrans- porter-2 inhibitor to life- style modiﬁcation"])
        assert len(deduplicate_recommendations(df, key=DedupKey.ALPHANUMERIC)) == 1

    def test_parenthetical_without_grade_words_kept(self):
        df = _make_df(["Switch therapy (see Clinical Considerations)", "Switch therapy"])
        result = deduplicate_recommendations(df, key=DedupKey.ALPHANUMERIC)
        assert sorted(result["recommendation"]) == ["Switch therapy", "Switch therapy (see Clinical Considerations)"]

    def test_different_recommendations_stay_apart(self):
        df = _make_df(["Use drug X in males", "Use drug X in females"])
        assert len(deduplicate_recommendations(df, key=DedupKey.ALPHANUMERIC)) == 2

    def test_earliest_page_kept(self):
        df = _make_df(["Use drug X", "Use drug X (conditional recommendation, low certainty of evidence)"])
        df["page"] = [4, 1]
        assert deduplicate_recommendations(df, key=DedupKey.ALPHANUMERIC)["page"].tolist() == [1]


def _axes(row):
    """Toy grade reader for tests: (strength, direction, certainty), None where unmapped."""
    strength, _, direction = str(row["class"]).lower().partition(" ")
    certainty = str(row["LOE"]).lower() or None
    return (strength or None, direction or None, certainty)


class _AlwaysSimilar:
    def compute_similarity(self, t1, t2):
        return 0.99


class TestGradeAwareSemanticDedup:
    """Audit I2: dedup 0.97 merged opposite recommendations whose grades differ."""

    def test_different_grades_not_merged(self):
        # Snapshot 8, 10.1007/s00134-021-06368-4: hyperoxaemia was lost inside hypoxaemia
        df = _make_df(["We recommend avoiding hypoxaemia in adults with ROSC after cardiac arrest in any setting",
                       "We suggest avoiding hyperoxaemia in adults with ROSC after cardiac arrest"],
                      classes=["Strong For", "Weak For"], loes=["Very Low", "Low"])
        out = deduplicate_recommendations(df, similarity_threshold=0.97, similarity_model=_AlwaysSimilar(),
                                          grade_axes=_axes)
        assert len(out) == 2

    def test_equal_grades_still_merged(self):
        df = _make_df(["Use drug X in adults with sepsis", "Use drug X in adults with sepsis now"],
                      classes=["Strong For"] * 2, loes=["High"] * 2)
        out = deduplicate_recommendations(df, similarity_threshold=0.97, similarity_model=_AlwaysSimilar(),
                                          grade_axes=_axes)
        assert len(out) == 1

    def test_missing_axis_merges_and_keeps_the_graded_copy(self):
        df = _make_df(["Use drug X in adults with sepsis now", "Use drug X in adults with sepsis"],
                      classes=["", "Strong For"], loes=["", "High"])
        out = deduplicate_recommendations(df, similarity_threshold=0.97, similarity_model=_AlwaysSimilar(),
                                          grade_axes=_axes)
        assert (out.iloc[0]["class"], out.iloc[0]["LOE"]) == ("Strong For", "High")


class TestExactDedupGradeConflict:
    """Audit I3: copies with one text and different grades kept the longest text's grade, silently."""

    def test_conflict_prefers_complete_then_earliest_page_and_is_flagged(self):
        df = _make_df(["Use drug X.", "Use drug X.", "Use drug X."],
                      classes=["Weak For", "Strong For", ""], loes=["Low", "High", "High"])
        df["page"] = [9, 4, 2]
        out = deduplicate_recommendations(df, grade_axes=_axes)
        assert len(out) == 1
        row = out.iloc[0]
        assert (row["class"], row["LOE"], row["page"]) == ("Strong For", "High", 2)
        assert bool(row["grade_conflict"]) is True

    def test_compatible_copies_not_flagged(self):
        df = _make_df(["Use drug X.", "Use drug X."], classes=["Strong For", ""], loes=["High", ""])
        df["page"] = [3, 1]
        out = deduplicate_recommendations(df, grade_axes=_axes)
        assert (out.iloc[0]["class"], bool(out.iloc[0]["grade_conflict"])) == ("Strong For", False)

    def test_without_grade_axes_legacy_output(self):
        df = _make_df(["Use drug X.", "Use drug X."], classes=["Weak For", "Strong For"])
        out = deduplicate_recommendations(df)
        assert "grade_conflict" not in out.columns and out.iloc[0]["class"] == "Weak For"


class TestContainedCopies:
    """Replay of snapshot 8 with v3: a truncated copy with a misgraded certainty survived grade-aware dedup."""

    _FULL = ("ACP suggests combination therapy with cognitive behavioral therapy and a second-generation "
             "antidepressant as initial treatment in patients in the acute phase of moderate to severe major "
             "depressive disorder")

    def test_truncated_copy_merges_despite_grade_conflict(self):
        df = _make_df([self._FULL, self._FULL[:-len(" disorder")]],
                      classes=["Conditional For"] * 2, loes=["Low", "Moderate"])
        df["page"] = [1, 6]
        out = deduplicate_recommendations(df, key=DedupKey.ALPHANUMERIC, grade_axes=_axes)
        assert len(out) == 1
        row = out.iloc[0]
        assert (row["LOE"], row["page"], bool(row["grade_conflict"])) == ("Low", 1, True)

    def test_opposite_recommendations_stay_apart(self):
        df = _make_df(["We recommend avoiding hypoxaemia in adults with ROSC after cardiac arrest in any setting",
                       "We suggest avoiding hyperoxaemia in adults with ROSC after cardiac arrest"],
                      classes=["Strong For", "Weak For"], loes=["Very Low", "Low"])
        assert len(deduplicate_recommendations(df, key=DedupKey.ALPHANUMERIC, grade_axes=_axes)) == 2

    def test_short_contained_text_not_merged(self):
        # "Use drug X" is inside many recommendations; only long copies count as restatements
        df = _make_df(["Use drug X", "Use drug X in adults with septic shock after fluids"],
                      classes=["Strong For", "Weak For"], loes=["High", "Low"])
        assert len(deduplicate_recommendations(df, key=DedupKey.ALPHANUMERIC, grade_axes=_axes)) == 2
