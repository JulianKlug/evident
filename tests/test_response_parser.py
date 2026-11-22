"""Tests for extraction.response_parser."""

import pandas as pd
import pytest

from extraction.response_parser import (
    parse_llm_response,
    parse_json_response,
    _strip_thinking_tags,
    _remove_boilerplate,
    _parse_pipe_delimited,
    _fallback_csv_parse,
    NO_RECOMMENDATIONS_SENTINEL,
)


class TestStripThinkingTags:
    def test_removes_think_block(self):
        text = "<think>Let me analyze this page...</think>rec1 | strong | high"
        assert "<think>" not in _strip_thinking_tags(text)
        assert "rec1" in _strip_thinking_tags(text)

    def test_removes_multiline_think(self):
        text = "<think>\nThis is a complex page.\nI need to think.\n</think>\nrec1 | A | 1"
        result = _strip_thinking_tags(text)
        assert "<think>" not in result
        assert "rec1 | A | 1" in result

    def test_no_think_tags(self):
        text = "rec1 | strong | high"
        assert _strip_thinking_tags(text) == text

    def test_multiple_think_blocks(self):
        text = "<think>first</think>rec1 | A | 1\n<think>second</think>rec2 | B | 2"
        result = _strip_thinking_tags(text)
        assert "rec1" in result
        assert "rec2" in result
        assert "<think>" not in result


class TestRemoveBoilerplate:
    def test_strips_preamble(self):
        text = "Here are the recommendations I found:\n\nrec1 | strong | high\nrec2 | weak | low"
        result = _remove_boilerplate(text)
        assert "rec1 | strong | high" in result
        assert "rec2 | weak | low" in result

    def test_keeps_pipe_lines(self):
        text = "rec1 | A | 1\nrec2 | B | 2"
        result = _remove_boilerplate(text)
        assert "rec1 | A | 1" in result

    def test_single_pipe_triggers_table(self):
        """Even a single pipe triggers table mode (kept for backwards compat)."""
        text = "Class I or IIa | see guidelines\nrec1 | A | 1\nrec2 | B | 2"
        result = _remove_boilerplate(text)
        assert "rec1 | A | 1" in result
        assert "rec2 | B | 2" in result


class TestParsePipeDelimited:
    def test_basic_pipe_parsing(self):
        text = "Use beta-blockers for HF | strong | high\nUse ACE for HTN | weak | moderate"
        records = _parse_pipe_delimited(text)
        assert len(records) == 2
        assert records[0]["recommendation"] == "Use beta-blockers for HF"
        assert records[0]["class"] == "strong"
        assert records[0]["LOE"] == "high"

    def test_skips_header_line(self):
        text = "Recommendation | Class | LOE\nrec1 | A | 1"
        records = _parse_pipe_delimited(text)
        assert len(records) == 1
        assert records[0]["recommendation"] == "rec1"

    def test_skips_separator_line(self):
        text = "rec1 | A | 1\n---|---|---\nrec2 | B | 2"
        records = _parse_pipe_delimited(text)
        assert len(records) == 2

    def test_strips_row_numbers(self):
        text = "1. rec1 | A | 1\n2. rec2 | B | 2"
        records = _parse_pipe_delimited(text)
        assert len(records) == 2
        assert records[0]["recommendation"] == "rec1"

    def test_handles_markdown_table_format(self):
        text = "| rec1 | A | 1 |\n| rec2 | B | 2 |"
        records = _parse_pipe_delimited(text)
        assert len(records) == 2
        assert records[0]["recommendation"] == "rec1"

    def test_empty_input(self):
        assert _parse_pipe_delimited("") == []
        assert _parse_pipe_delimited("   \n  \n") == []

    def test_two_field_recovery(self):
        """2-field lines are recovered with empty LOE instead of dropped."""
        text = "only two fields | here\nrec1 | A | 1"
        records = _parse_pipe_delimited(text)
        assert len(records) == 2
        assert records[0]["recommendation"] == "only two fields"
        assert records[0]["class"] == "here"
        assert records[0]["LOE"] == ""
        assert records[1]["recommendation"] == "rec1"

    def test_pipe_in_recommendation_text(self):
        """Pipes in recommendation text don't break parsing — last 2 fields are grade/LOE."""
        text = "Use A or B | Strong | High"
        records = _parse_pipe_delimited(text)
        assert len(records) == 1
        assert records[0]["recommendation"] == "Use A or B"
        assert records[0]["class"] == "Strong"
        assert records[0]["LOE"] == "High"

    def test_markdown_bold_stripped(self):
        text = "**Use ACE inhibitors** | Strong | High"
        records = _parse_pipe_delimited(text)
        assert len(records) == 1
        assert records[0]["recommendation"] == "Use ACE inhibitors"

    def test_markdown_bullet_stripped(self):
        text = "- Use beta-blockers | A | 1\n* Use ACE inhibitors | B | 2"
        records = _parse_pipe_delimited(text)
        assert len(records) == 2
        assert records[0]["recommendation"] == "Use beta-blockers"
        assert records[1]["recommendation"] == "Use ACE inhibitors"

    def test_markdown_table_4_columns(self):
        """Markdown table with row number column parses correctly."""
        text = "| 1 | Rec text | A | 1 |\n| 2 | Another rec | B | 2 |"
        records = _parse_pipe_delimited(text)
        assert len(records) == 2
        # After stripping leading/trailing pipes and row numbers: "1 | Rec text | A | 1"
        # Last two fields: grade=A, LOE=1, rec = rest joined
        assert records[0]["class"] == "A"
        assert records[0]["LOE"] == "1"


class TestFallbackCSVParse:
    def test_basic_csv(self):
        text = '"Use beta-blockers for HF",strong,high\n"Use ACE for HTN",weak,moderate'
        records = _fallback_csv_parse(text)
        assert len(records) == 2
        assert records[0]["class"] == "strong"

    def test_csv_with_row_numbers(self):
        text = '1,"rec1",A,1\n2,"rec2",B,2'
        records = _fallback_csv_parse(text)
        assert len(records) == 2
        assert records[0]["recommendation"] == "rec1"

    def test_csv_with_commas_in_text(self):
        text = '"First, use beta-blockers",strong,high'
        records = _fallback_csv_parse(text)
        assert len(records) == 1
        assert "beta-blockers" in records[0]["recommendation"]


class TestParseLLMResponse:
    def test_full_pipeline_pipe(self):
        text = "rec1 | strong for | high\nrec2 | weak for | low"
        df = parse_llm_response(text)
        assert len(df) == 2
        assert list(df.columns) == ["recommendation", "class", "LOE", "category"]

    def test_with_thinking(self):
        text = "<think>Analyzing the page...</think>\nrec1 | A | 1"
        df = parse_llm_response(text, has_thinking=True)
        assert len(df) == 1

    def test_no_recommendations_sentinel(self):
        text = "NO_RECOMMENDATIONS_FOUND"
        df = parse_llm_response(text)
        assert df.empty

    def test_no_recommendations_sentinel_lowercase(self):
        df = parse_llm_response("no_recommendations_found")
        assert df.empty

    def test_no_recommendations_sentinel_natural(self):
        df = parse_llm_response("No recommendations found")
        assert df.empty

    def test_no_recommendations_sentinel_in_sentence(self):
        df = parse_llm_response("After reviewing, no recommendations found in this section.")
        assert df.empty

    def test_empty_input(self):
        assert parse_llm_response("").empty
        assert parse_llm_response("   ").empty
        assert parse_llm_response(None).empty

    def test_preamble_stripped(self):
        text = "I found the following recommendations:\n\nrec1 | A | 1\nrec2 | B | 2\n\nThese are all the recommendations."
        df = parse_llm_response(text)
        assert len(df) == 2


class TestCategory:
    """Sentinel grade tokens (prompt V1) map to a category; the 3 original columns are unchanged."""

    @pytest.mark.parametrize("text, expected", [
        ("Give X | Strong For | High", ["graded"]),
        ("Reassess often | BEST_PRACTICE | NA", ["best_practice"]),
        ("No advice on Y | NO_RECOMMENDATION | NA", ["no_recommendation"]),
        ("Give X | Weak For | Low\nReassess | best_practice | NA\nNo advice | NO_RECOMMENDATION | NA",
         ["graded", "best_practice", "no_recommendation"]),
        ("this line is malformed\nGive X | Strong For | High", ["graded"]),
    ])
    def test_category_from_grade_token(self, text, expected):
        df = parse_llm_response(text)
        assert df["category"].tolist() == expected

    def test_sentinel_kept_in_class_column(self):
        df = parse_llm_response("Reassess often | BEST_PRACTICE | NA")
        assert df.iloc[0][["recommendation", "class", "LOE"]].tolist() == ["Reassess often", "BEST_PRACTICE", "NA"]

    @pytest.mark.parametrize("text", ["", "NO_RECOMMENDATIONS_FOUND", "no table here"])
    def test_empty_frames_carry_all_columns(self, text):
        assert list(parse_llm_response(text).columns) == ["recommendation", "class", "LOE", "category"]

    def test_json_parser_has_category(self):
        df = parse_json_response('{"recommendations": [{"text": "t", "grade": "NO_RECOMMENDATION", "level": "NA"}]}')
        assert df["category"].tolist() == ["no_recommendation"]
        assert list(parse_json_response("").columns) == ["recommendation", "class", "LOE", "category"]


class TestWrappedLines:
    """Audit I1: the model copies PDF line breaks; only the last line of a record carries the pipes.

    Examples are verbatim from snapshot 8's stored responses.
    """

    def _parse(self, raw):
        from extraction.response_parser import WrapMode
        return parse_llm_response(raw, wrap=WrapMode.JOIN)

    def test_first_record_wrapped_keeps_its_start(self):
        # Legacy stored "tion": boilerplate removal dropped the line above the first pipe
        raw = ("We suggest a restrictive transfusion threshold (7  g/dL) in critically ill adults with prolonged "
               "weaning from mechanical ventila-\n"
               "tion (conditional recommendation, low certainty). | conditional for | low")
        df = self._parse(raw)
        assert len(df) == 1
        assert df.iloc[0]["recommendation"].startswith("We suggest a restrictive transfusion threshold")
        assert "ventilation (conditional" in df.iloc[0]["recommendation"]
        assert (df.iloc[0]["class"], df.iloc[0]["LOE"]) == ("conditional for", "low")

    def test_wrapped_record_after_another(self):
        raw = ("We suggest against the use of IV immunoglobulins in patients with sepsis | Weak Against | Low\n"
               "We recommend using a target tidal volume of 6 mL/kg predicted body weight in adult patients with \n"
               "sepsis-induced acute respiratory distress syndrome (ARDS) | Strong For | High")
        df = self._parse(raw)
        assert len(df) == 2
        assert df.iloc[1]["recommendation"].startswith("We recommend using a target tidal volume")
        assert df.iloc[1]["recommendation"].endswith("(ARDS)")

    def test_bulleted_list_joins_onto_its_stem(self):
        raw = ("To optimize resource use, we suggest guiding ICU admissions on the basis of a combination of\n"
               "• Available clinical expertise\n"
               "• Diagnosis\n"
               "• Prognosis | Conditional For | Low")
        df = self._parse(raw)
        assert len(df) == 1
        rec = df.iloc[0]["recommendation"]
        assert rec.startswith("To optimize resource use") and "Diagnosis" in rec and rec.endswith("Prognosis")

    def test_hyphenated_word_rejoined(self):
        raw = ("We recommend that short-term treatment with a neuro-\n"
               "muscular blocker may be considered in ventilated patients | Strong For | Very low")
        assert "neuromuscular blocker" in self._parse(raw).iloc[0]["recommendation"]

    def test_preamble_after_blank_line_not_joined(self):
        raw = ("Based on the provided text, here are the extracted recommendations:\n\n"
               "We recommend early enteral nutrition in critically ill adults | Strong For | Moderate")
        assert self._parse(raw).iloc[0]["recommendation"] == (
            "We recommend early enteral nutrition in critically ill adults")

    def test_preamble_directly_above_not_joined(self):
        raw = ("**Extracted Recommendations:**\n"
               "We recommend early enteral nutrition in critically ill adults | Strong For | Moderate")
        assert self._parse(raw).iloc[0]["recommendation"] == (
            "We recommend early enteral nutrition in critically ill adults")

    def test_recommendation_starting_like_a_preamble_kept(self):
        # Replay of snapshot 8: SCCM/ASPEN pediatric nutrition rows start with "Based on a single RCT, …"
        raw = ("Based on a single RCT, we do not recommend the initiation of PN within 24 hours of PICU admission "
               "| Strong Against | Moderate\n"
               "Based on expert consensus, we suggest PN supplementation in children who are unable to receive any "
               "EN | Weak For | Low")
        assert len(self._parse(raw)) == 2

    def test_wrapped_recommendation_starting_like_a_preamble_kept(self):
        raw = ("Based on observational studies, we suggest the gastric route be the preferred site\n"
               "for EN in patients in the PICU | Weak For | Low")
        assert self._parse(raw).iloc[0]["recommendation"].startswith("Based on observational studies")

    def test_empty_and_grade_only_text_rejected_and_counted(self):
        raw = ("(Conditional recommendation, moderate certainty evidence). | Conditional For | Moderate\n"
               "Strong For | Moderate\n"
               "| Strong For | High\n"
               "We recommend early enteral nutrition in critically ill adults | Strong For | Moderate")
        df = self._parse(raw)
        assert df["recommendation"].tolist() == ["We recommend early enteral nutrition in critically ill adults"]
        assert df.attrs["n_rejected"] == 3

    def test_short_fragment_rejected(self):
        raw = "ness | Strong For | Low\nratio < 150 | Weak For | Moderate"
        df = self._parse(raw)
        assert df.empty and df.attrs["n_rejected"] == 2

    def test_legacy_mode_unchanged(self):
        # v0–v2 replay must parse exactly as before
        raw = "We suggest a restrictive threshold in adults with prolonged ventila-\ntion. | conditional for | low"
        assert parse_llm_response(raw)["recommendation"].tolist() == ["tion."]

    def test_sentinel_line_neither_joined_nor_drops_the_chunk(self):
        # Legacy: the sentinel anywhere in the response dropped every record of the chunk (audit I10)
        raw = "NO_RECOMMENDATIONS_FOUND\nWe recommend early enteral nutrition in critically ill adults | Strong For | Moderate"
        assert self._parse(raw)["recommendation"].tolist() == [
            "We recommend early enteral nutrition in critically ill adults"]


class TestTemplateEcho:
    """Audit I4: a grade copied from the prompt template is no grade; the record stays, the axis is blanked."""

    def test_echoed_axes_blanked(self):
        from extraction.response_parser import WrapMode
        raw = ("We recommend integrating principles of palliative care into the care plan | "
               "strong/conditional [for/against] | high/moderate/low/very low\n"
               "We suggest against routine use of procalcitonin in adults with sepsis | strong/conditional against | low")
        df = parse_llm_response(raw, wrap=WrapMode.JOIN)
        assert df["class"].tolist() == ["", ""]
        assert df["LOE"].tolist() == ["", "low"]

    def test_real_grades_kept(self):
        from extraction.response_parser import WrapMode
        raw = "We recommend early enteral nutrition in critically ill adults | Conditional For | Very Low"
        df = parse_llm_response(raw, wrap=WrapMode.JOIN)
        assert (df.iloc[0]["class"], df.iloc[0]["LOE"]) == ("Conditional For", "Very Low")
