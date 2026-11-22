"""Parse LLM output into structured recommendation DataFrames."""

from __future__ import annotations

import csv
import io
import json
import re
from enum import Enum

import pandas as pd

from extraction.prompts import BEST_PRACTICE_TOKEN, NO_RECOMMENDATION_TOKEN


_THINKING_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL)
_ROW_NUMBER_PATTERN = re.compile(r"^\s*\d+[\.\)]\s*")
_HEADER_PATTERN = re.compile(
    r"^\s*(recommendation|#|no\.?|number)\s*\|",
    re.IGNORECASE,
)
NO_RECOMMENDATIONS_SENTINEL = "NO_RECOMMENDATIONS_FOUND"

# Category values; sentinel grade tokens mark ungraded statements, anything else is graded
CATEGORY_GRADED = "graded"
CATEGORY_BEST_PRACTICE = "best_practice"
CATEGORY_NO_RECOMMENDATION = "no_recommendation"
_CATEGORY_BY_TOKEN = {
    BEST_PRACTICE_TOKEN: CATEGORY_BEST_PRACTICE,
    NO_RECOMMENDATION_TOKEN: CATEGORY_NO_RECOMMENDATION,
}
_COLUMNS = ["recommendation", "class", "LOE", "category"]


class WrapMode(str, Enum):
    """How lines without pipes are treated."""
    LEGACY = "legacy"  # v0–v2: dropped (a wrapped record keeps only its last line)
    JOIN = "join"      # v3: joined onto the record they precede, fragments rejected


# Model commentary directly above a record: "**Extracted Recommendations:**", "Based on the provided text, …"
# Only "the provided text": "Based on a single RCT, we suggest …" is a recommendation
_PREAMBLE = re.compile(r"^\s*(\*\*.*\*\*:?|based on the (provided|given|above)\b.*|here (is|are)\b.*|note:.*)$",
                       re.IGNORECASE)
_BULLET = re.compile(r"^\s*[-*\u2022]\s*")
# A grade printed in the text: "(conditional recommendation, low certainty)." (opening paren may be on the previous page)
_TEXT_GRADE_TAIL = re.compile(r"\(?[^()]*\b(?:recommendation|evidence|certainty)\b[^()]*\)\W*$", re.IGNORECASE)
_WORD = re.compile(r"[A-Za-z]{2,}")
_MIN_WORDS = 3  # "tion", "Prognosis", "ratio < 150", "Strong For": fragments, not recommendations
# Grade copied from the V0 prompt template: "strong/conditional [for/against]", "high/moderate/low/very low"
_TEMPLATE_ECHO = re.compile(r"\bstrong\s*/\s*conditional\b|\bhigh\s*/\s*moderate\b|\blow\s*/\s*very low\b",
                            re.IGNORECASE)


def _to_frame(records: list[dict]) -> pd.DataFrame:
    """Build the parser output; `category` derives from the grade token."""
    df = pd.DataFrame(records, columns=["recommendation", "class", "LOE"])
    df["category"] = df["class"].map(lambda g: _CATEGORY_BY_TOKEN.get(str(g).strip().upper(), CATEGORY_GRADED))
    return df[_COLUMNS]


def parse_llm_response(raw_text: str, has_thinking: bool = False, wrap: WrapMode = WrapMode.LEGACY) -> pd.DataFrame:
    """Parse raw LLM text into a DataFrame with columns [recommendation, class, LOE, category].

    Pipeline: strip thinking → remove boilerplate → pipe-delimited parse → CSV fallback.
    """
    if not raw_text or not raw_text.strip():
        return pd.DataFrame(columns=_COLUMNS)

    text = raw_text
    text = _strip_thinking_tags(text)

    if wrap == WrapMode.JOIN:
        return _parse_joined(text)

    text = _remove_boilerplate(text)

    text_lower = text.lower().strip()
    if "no_recommendations_found" in text_lower or "no recommendations found" in text_lower:
        return pd.DataFrame(columns=_COLUMNS)

    # Try pipe-delimited first
    records = _parse_pipe_delimited(text)
    if not records:
        records = _fallback_csv_parse(text)

    if not records:
        return pd.DataFrame(columns=_COLUMNS)

    return _to_frame(records)


def _strip_thinking_tags(text: str) -> str:
    """Remove <think>...</think> blocks produced by deepseek-r1."""
    return _THINKING_PATTERN.sub("", text).strip()


def _remove_boilerplate(text: str) -> str:
    """Strip preamble/postamble LLM commentary, keeping only the table data."""
    lines = text.strip().split("\n")
    cleaned = []
    in_table = False
    for line in lines:
        stripped = line.strip()
        # Detect table start: line with pipes or starts with a number
        if "|" in stripped or _ROW_NUMBER_PATTERN.match(stripped):
            in_table = True
        if in_table:
            cleaned.append(line)
        # Also keep lines that look like CSV data (quoted or comma-separated with 3+ fields)
        elif not in_table and stripped.count(",") >= 2:
            cleaned.append(line)
            in_table = True

    if not cleaned:
        # If no table detected, return original (might be a single-line response)
        return text.strip()
    return "\n".join(cleaned)


def _strip_markdown(text: str) -> str:
    """Remove common markdown formatting artifacts from text."""
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)  # **bold** -> bold
    text = re.sub(r'^\s*[-*\u2022]\s*', '', text)  # bullet points
    return text.strip()


def _parse_pipe_delimited(text: str) -> list[dict]:
    """Parse lines in format: recommendation | class | LOE."""
    records = []
    n_candidate_lines = 0
    for line in text.strip().split("\n"):
        stripped = line.strip()
        if not stripped:
            continue

        # Skip header lines
        if _HEADER_PATTERN.match(stripped):
            continue
        # Skip separator lines (e.g., ---|---|---)
        if re.match(r"^[\s\-\|:]+$", stripped):
            continue

        # Strip leading row numbers
        stripped = _ROW_NUMBER_PATTERN.sub("", stripped)

        # Strip leading/trailing pipes (markdown table format)
        if stripped.startswith("|"):
            stripped = stripped[1:]
        if stripped.endswith("|"):
            stripped = stripped[:-1]

        parts = stripped.split("|")
        if len(parts) >= 3:
            n_candidate_lines += 1
            loe = parts[-1].strip()
            grade = parts[-2].strip()
            rec = _strip_markdown("|".join(parts[:-2]).strip())
            if rec and grade and loe:
                records.append({
                    "recommendation": rec,
                    "class": grade,
                    "LOE": loe,
                })
        elif len(parts) == 2:
            n_candidate_lines += 1
            rec = _strip_markdown(parts[0].strip())
            grade = parts[1].strip()
            if rec and grade:
                records.append({
                    "recommendation": rec,
                    "class": grade,
                    "LOE": "",
                })

    n_dropped = n_candidate_lines - len(records)
    if n_dropped > 0:
        print(f"  [Parser] Parsed {len(records)} recs, dropped {n_dropped} malformed lines", flush=True)
    return records


def _parse_joined(text: str) -> pd.DataFrame:
    """v3 parse: wrapped records joined, fragments rejected; df.attrs["n_rejected"] counts the rejects.

    Example: "We suggest … ventila-" + "tion (…). | conditional for | low" → one record "We suggest … ventilation (…).".
    """
    if text.strip().upper() == NO_RECOMMENDATIONS_SENTINEL:
        return _with_rejected(pd.DataFrame(columns=_COLUMNS), 0)

    records = _parse_pipe_delimited(_join_wrapped(text))
    if not records:
        records = _fallback_csv_parse(_remove_boilerplate(text))

    kept = [_blank_template_echo(r) for r in records if not _is_fragment(r["recommendation"])]
    df = _to_frame(kept) if kept else pd.DataFrame(columns=_COLUMNS)
    return _with_rejected(df, len(records) - len(kept))


def _join_wrapped(text: str) -> str:
    """Prepend each block of pipe-less lines to the piped line right below it; a blank line ends a block."""
    out = []
    pending: list[str] = []
    for line in text.strip().split("\n"):
        stripped = line.strip()
        if "|" not in stripped and (not stripped or _PREAMBLE.match(stripped)
                                    or stripped.upper() == NO_RECOMMENDATIONS_SENTINEL):
            pending = []
            continue
        if "|" not in stripped:
            pending.append(stripped)
            continue

        out.append(_join_lines(pending + [stripped]) if pending else stripped)
        pending = []
    return "\n".join(out)


def _join_lines(lines: list[str]) -> str:
    """Rejoin wrapped lines: "neuro-" + "muscular" → "neuromuscular"; bullets become "; " items."""
    joined = lines[0]
    for line in lines[1:]:
        if _BULLET.match(line):
            joined = f"{joined.rstrip(';:, ')}; {_BULLET.sub('', line)}"
        elif joined.endswith("-") and line[:1].islower():
            joined = joined[:-1].rstrip() + line
        else:
            joined = f"{joined} {line}"
    return _BULLET.sub("", joined)


def _is_fragment(rec: str) -> bool:
    """Too few words once a printed grade is removed: a line split off its record, not a recommendation."""
    return len(_WORD.findall(_TEXT_GRADE_TAIL.sub("", rec))) < _MIN_WORDS


def _blank_template_echo(record: dict) -> dict:
    """An axis copied from the prompt template carries no grade: blank it, so it maps as unmapped."""
    return {k: ("" if k in ("class", "LOE") and _TEMPLATE_ECHO.search(v) else v) for k, v in record.items()}


def _with_rejected(df: pd.DataFrame, n_rejected: int) -> pd.DataFrame:
    df.attrs["n_rejected"] = n_rejected
    return df


def _fallback_csv_parse(text: str) -> list[dict]:
    """CSV fallback parser for when the model ignores pipe formatting instructions."""
    records = []
    try:
        reader = csv.reader(io.StringIO(text.strip()))
        for row in reader:
            if len(row) < 3:
                continue
            # Skip header rows
            if row[0].strip().lower() in ("recommendation", "#", "no", "number", "no."):
                continue
            # Strip leading row number if first field is numeric
            start_idx = 0
            if row[0].strip().isdigit():
                start_idx = 1
            remaining = row[start_idx:]
            if len(remaining) < 3:
                continue
            # Last two fields are class and LOE; everything before is the recommendation
            loe = remaining[-1].strip()
            grade = remaining[-2].strip()
            rec = ", ".join(f.strip() for f in remaining[:-2])
            if rec and grade and loe:
                records.append({
                    "recommendation": rec,
                    "class": grade,
                    "LOE": loe,
                })
    except csv.Error:
        pass
    return records


def parse_json_response(raw_text: str) -> pd.DataFrame:
    """Parse JSON-structured LLM output into a DataFrame with columns [recommendation, class, LOE, category].

    Expected format: {"recommendations": [{"text": str, "grade": str, "level": str}, ...]}
    """
    if not raw_text or not raw_text.strip():
        return pd.DataFrame(columns=_COLUMNS)

    try:
        data = json.loads(raw_text.strip())
    except json.JSONDecodeError:
        return pd.DataFrame(columns=_COLUMNS)

    recs = data.get("recommendations", [])
    if not recs:
        return pd.DataFrame(columns=_COLUMNS)

    records = []
    for rec in recs:
        text = rec.get("text", "").strip()
        grade = rec.get("grade", "").strip()
        level = rec.get("level", "").strip()
        if text and grade and level:
            records.append({
                "recommendation": text,
                "class": grade,
                "LOE": level,
            })

    if not records:
        return pd.DataFrame(columns=_COLUMNS)

    return _to_frame(records)
