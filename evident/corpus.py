"""Corpus manifest: load + validate, resolve current editions, sync to the store.

    corpus/manifest.csv ──load_manifest──▶ [ManifestEntry] ──sync_to_store──▶ Store
                                               │
                                       current_editions → {doi}

    corpus/candidates.csv ──load_candidates──▶ [Candidate] ──check_candidates(manifest)
    (every search hit, with an include/exclude decision; curation record for the supplement)

    corpus/themes/assignments.csv ──load_theme_assignments──▶ {rec key: theme} (frozen, for the theme figure)

    corpus/search.json ──load_search_window──▶ SearchWindow (start, cutoff), written by scripts/search_guidelines.py

    corpus/societies.csv ──load_societies──▶ [Society] (M6 registry: who discovery covers, names to search)
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Optional
from urllib.parse import urlparse

from evident.domain import GradingFamily, Guideline, ScalePair
from evident.grading_tables import GradingTableError, match, resolve_scales
from evident.store import Store
from utils.doi import doi_to_filename, normalize_doi, strip_doi_prefix

_KNOWN_SOCIETIES = {"ESICM", "SCCM", "ACP"}
_MIN_YEAR = 1990
_DOI_PATTERN = re.compile(r"^10\.\d{4,9}/\S+$")
_TOPIC_PATTERN = re.compile(r"^[a-z0-9-]+$")
_HASH_CHUNK_BYTES = 1 << 20
_FIRST_DATA_LINE = 2  # line 1 is the header

_REQUIRED_COLUMNS = ("doi", "society", "year", "title", "topic_id", "grading_family")
_OPTIONAL_COLUMNS = ("supersedes_doi", "pdf_filename")
_JOINT_COLUMN = "joint_with"  # may be absent from the header
# Native scales overriding the family default (M6.3, D10); may be absent from the header, both or neither set
_STRENGTH_SCALE_COLUMN, _EVIDENCE_SCALE_COLUMN = "strength_scale", "evidence_scale"
_JOINT_SEPARATOR = ";"

_SEARCH_KEYS = ("start", "cutoff")  # corpus/search.json, ISO dates

_THEME_COLUMNS = ("key", "doi", "society", "method", "phrase", "theme")
_SOCIETY_COLUMNS = ("society", "name", "name_variants", "discipline", "subdiscipline", "region", "guidelines_url",
                    "in_scope", "scope_reason", "scope_note", "also_in")
_SOCIETY_CODE_PATTERN = re.compile(r"^[A-Za-z0-9-]+$")  # e.g. ESC, ASA-Stroke
_VARIANT_SEPARATOR = "|"
_REGIONS = ("Europe", "International", "USA")
_URL_SCHEMES = ("http", "https")

_CANDIDATE_COLUMNS = ("doi", "society", "year", "title", "journal", "pmid", "source", "decision", "reason",
                      "duplicate_of")


class CandidateDecision(str, Enum):
    INCLUDE = "include"
    EXCLUDE = "exclude"


class ExclusionReason(str, Enum):
    NOT_GUIDELINE = "not_guideline"                  # review, research agenda, methods paper
    NOT_GRADED = "not_graded"                        # consensus, Delphi, best practice advice
    OTHER_SOCIETY = "other_society"                  # led by a body outside the MVP societies
    ENDORSEMENT = "endorsement"                      # endorses another body's guideline
    DERIVATIVE = "derivative"                        # patient summary, executive summary
    DUPLICATE_PUBLICATION = "duplicate_publication"  # second journal copy; duplicate_of names the kept one
    OUT_OF_RANGE = "out_of_range"                    # first online before 2016
    PDF_UNAVAILABLE = "pdf_unavailable"              # no PDF after fetch and a manual attempt


class Scope(str, Enum):
    """Whether M6 discovery searches the society; graded-analysis eligibility is decided per guideline."""
    YES = "yes"
    NO = "no"
    PENDING = "pending"  # not decided; never searched as if included


class ScopeReason(str, Enum):
    NO_GUIDELINES = "no_guidelines"  # methods body or portal, e.g. GIN, AGREE
    NOT_GRADED = "not_graded"        # consensus only, or no graded strength (e.g. NICE)
    ENDORSES_ONLY = "endorses_only"  # only endorses other bodies' guidelines, e.g. WSS → AASM
    NOT_CLINICAL = "not_clinical"    # research or standards body without clinical recommendations


class ManifestError(ValueError):
    """All problems found in a manifest, each prefixed with its line number."""

    def __init__(self, problems: list[str]):
        super().__init__("Invalid manifest:\n" + "\n".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class ManifestEntry:
    doi: str
    society: str
    year: int
    title: str
    topic_id: str
    grading_family: GradingFamily
    pdf_filename: str
    supersedes: tuple[str, ...] = ()  # older editions it wholly replaces, e.g. ("10.1007/a", "10.1007/b")
    joint_with: tuple[str, ...] = ()  # other MVP societies co-leading it, e.g. ("ESICM",)
    line: int = 0  # source line, for error messages
    scales: Optional[ScalePair] = None  # e.g. ScalePair("S_GRADE_NUM", "E_GRADE_LETTER3"); None = family default


@dataclass(frozen=True)
class Candidate:
    doi: str
    society: str
    year: Optional[int]
    title: str
    decision: CandidateDecision
    reason: Optional[ExclusionReason]
    duplicate_of: Optional[str]
    source: str = ""  # search query that found it first, e.g. "pubmed_broad"
    line: int = 0


@dataclass(frozen=True)
class Society:
    code: str  # e.g. "ASA-Stroke"
    name: str
    name_variants: tuple[str, ...]  # other names discovery searches for
    discipline: str
    subdiscipline: str
    region: str
    guidelines_url: str
    scope: Scope
    scope_reason: Optional[ScopeReason]  # set exactly when Scope.NO
    scope_note: str  # source of the decision, e.g. "D12 (2026-11-19): consensus only"; required unless Scope.YES
    also_in: str  # second discipline of a cross-listed society, e.g. ERAS: Surgery
    line: int = 0


@dataclass(frozen=True)
class SearchWindow:
    """First and last publication date the literature search covered; the cutoff is not the publication date."""
    start: date
    cutoff: date


@dataclass
class SyncReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    missing_pdf: list[str] = field(default_factory=list)
    changed_pdf: list[str] = field(default_factory=list)  # PDF bytes differ from the last sync


def load_manifest(path: str) -> list[ManifestEntry]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in _REQUIRED_COLUMNS + _OPTIONAL_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ManifestError([f"line 1: missing column(s) {', '.join(missing)}"])
        rows = list(reader)

    problems: list[str] = []
    entries = []
    for line, row in enumerate(rows, start=_FIRST_DATA_LINE):
        entry = _parse_row(row, line, problems)
        if entry:
            entries.append(entry)

    problems.extend(_cross_row_problems(entries))
    if problems:
        raise ManifestError(problems)
    return entries


def load_candidates(path: str) -> list[Candidate]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in _CANDIDATE_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ManifestError([f"line 1: missing column(s) {', '.join(missing)}"])
        rows = list(reader)

    problems: list[str] = []
    candidates = []
    for line, row in enumerate(rows, start=_FIRST_DATA_LINE):
        candidate = _parse_candidate(row, line, problems)
        if candidate:
            candidates.append(candidate)

    # A duplicate publication points at a kept (included) copy
    included = {c.doi for c in candidates if c.decision == CandidateDecision.INCLUDE}
    for c in candidates:
        if c.reason == ExclusionReason.DUPLICATE_PUBLICATION and c.duplicate_of not in included:
            problems.append(f"line {c.line}: duplicate_of '{c.duplicate_of or ''}' is not an included doi")

    if problems:
        raise ManifestError(problems)
    return candidates


def load_theme_assignments(path: str) -> dict[str, str]:
    """rec key → theme, from the frozen file scripts/assign_themes.py writes; a key twice is an error."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in _THEME_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ManifestError([f"{path} line 1: missing column(s) {', '.join(missing)}"])
        rows = list(reader)

    problems: list[str] = []
    out: dict[str, str] = {}
    for line, row in enumerate(rows, start=_FIRST_DATA_LINE):
        key, theme = row["key"].strip(), row["theme"].strip()
        if not key or not theme:
            problems.append(f"{path} line {line}: empty key or theme")
            continue
        if key in out:
            problems.append(f"{path} line {line}: duplicate key {key}")
            continue
        out[key] = theme

    if problems:
        raise ManifestError(problems)
    return out


def load_societies(path: str) -> list[Society]:
    """The M6 society registry: unique codes, one owner per name, a reason exactly when out of scope."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in _SOCIETY_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ManifestError([f"line 1: missing column(s) {', '.join(missing)}"])
        rows = list(reader)

    problems: list[str] = []
    societies: list[Society] = []
    first_line: dict[str, int] = {}
    for line, row in enumerate(rows, start=_FIRST_DATA_LINE):
        society = _parse_society(row, line, problems)
        if society is None:
            continue
        if society.code in first_line:
            problems.append(f"line {line}: duplicate society {society.code} (first on line {first_line[society.code]})")
            continue
        first_line[society.code] = line
        societies.append(society)

    problems.extend(_shared_name_problems(societies))
    if problems:
        raise ManifestError(problems)
    return societies


def load_search_window(path: str) -> SearchWindow:
    """corpus/search.json, e.g. {"start": "2016-01-01", "cutoff": "2026-10-04"}; a cutoff after today is an error."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        window = SearchWindow(*(date.fromisoformat(data[k]) for k in _SEARCH_KEYS))
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ManifestError([f"{path}: no valid search window ({type(e).__name__}: {e})"])

    if window.cutoff > date.today() or window.start > window.cutoff:
        raise ManifestError([f"{path}: search window {window.start}..{window.cutoff} is not in the past"])
    return window


def write_search_window(path: str, window: SearchWindow) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump({k: getattr(window, k).isoformat() for k in _SEARCH_KEYS}, f, indent=2)
        f.write("\n")


def check_candidates(candidates: list[Candidate], entries: list[ManifestEntry]) -> None:
    """Included candidates and manifest rows must be the same set of DOIs."""
    included = {c.doi for c in candidates if c.decision == CandidateDecision.INCLUDE}
    in_manifest = {e.doi for e in entries}
    problems = [f"included candidate {d} has no manifest row" for d in sorted(included - in_manifest)]
    problems += [f"manifest row {d} is not an included candidate" for d in sorted(in_manifest - included)]
    if problems:
        raise ManifestError(problems)


def current_editions(entries: list[ManifestEntry]) -> set[str]:
    superseded = {doi for e in entries for doi in e.supersedes}

    # Latest non-superseded edition per topic; a tie is ambiguous
    by_topic: dict[str, list[ManifestEntry]] = {}
    for e in entries:
        if e.doi not in superseded:
            by_topic.setdefault(e.topic_id, []).append(e)

    current = set()
    problems = []
    for topic, candidates in by_topic.items():
        latest_year = max(e.year for e in candidates)
        latest = [e for e in candidates if e.year == latest_year]
        if len(latest) > 1:
            lines = ", ".join(str(e.line) for e in latest)
            problems.append(f"lines {lines}: ambiguous current edition for topic '{topic}' ({latest_year})")
            continue
        current.add(latest[0].doi)

        # An older edition leaves the map only through an explicit, reviewed link
        problems += [f"line {e.line}: {e.doi} ({e.year}) is an older edition of topic '{topic}' but no row "
                     f"supersedes it: add it to supersedes_doi of {latest[0].doi}, or give it its own topic_id"
                     for e in candidates if e.year < latest_year]

    if problems:
        raise ManifestError(problems)
    return current


def sync_to_store(entries: list[ManifestEntry], store: Store, pdf_dir: str) -> SyncReport:
    report = SyncReport()
    for e in entries:
        pdf_path = os.path.join(pdf_dir, e.pdf_filename)
        pdf_present = os.path.isfile(pdf_path)
        if not pdf_present:
            report.missing_pdf.append(e.doi)

        existing = store.get_guideline(e.doi)
        sha = file_sha256(pdf_path) if pdf_present else None
        if existing and existing.pdf_sha256 and sha and sha != existing.pdf_sha256:
            report.changed_pdf.append(e.doi)

        store.upsert_guideline(Guideline(
            doi=e.doi, society=e.society, year=e.year, title=e.title, topic_id=e.topic_id,
            grading_family=e.grading_family, supersedes_doi=_JOINT_SEPARATOR.join(e.supersedes) or None,
            pdf_path=pdf_path if pdf_present else None,
            pdf_sha256=sha,
            strength_scale=e.scales.strength if e.scales else None,
            evidence_scale=e.scales.evidence if e.scales else None,
        ))
        (report.updated if existing else report.added).append(e.doi)
    return report


def _parse_row(row: dict, line: int, problems: list[str]) -> Optional[ManifestEntry]:
    """Validate one row; append every problem found; None if any."""
    n_before = len(problems)

    def problem(msg: str) -> None:
        problems.append(f"line {line}: {msg}")

    def value(column: str) -> str:
        return (row.get(column) or "").strip()

    raw_doi = strip_doi_prefix(value("doi"))
    doi = normalize_doi(raw_doi)
    if not _DOI_PATTERN.match(doi):
        problem(f"invalid doi '{value('doi')}'")

    society = value("society")
    if society not in _KNOWN_SOCIETIES:
        problem(f"unknown society '{society}'")

    year = _parse_year(value("year"))
    if year is None:
        problem(f"year '{value('year')}' not an integer in {_MIN_YEAR}..{date.today().year}")

    title = value("title")
    if not title:
        problem("empty title")

    topic_id = value("topic_id")
    if not _TOPIC_PATTERN.match(topic_id):
        problem(f"topic_id '{topic_id}' is not a slug")

    family = _parse_family(value("grading_family"))
    if family is None:
        problem(f"unknown grading_family '{value('grading_family')}'")

    joint_with = tuple(j.strip() for j in value(_JOINT_COLUMN).split(_JOINT_SEPARATOR) if j.strip())
    for joint in joint_with:
        if joint not in _KNOWN_SOCIETIES or joint == society:
            problem(f"joint_with '{joint}' is not another known society")

    scales = _parse_scales(value(_STRENGTH_SCALE_COLUMN), value(_EVIDENCE_SCALE_COLUMN), family, problem)

    if len(problems) > n_before:
        return None

    supersedes = tuple(normalize_doi(d.strip()) for d in value("supersedes_doi").split(_JOINT_SEPARATOR)
                       if d.strip())
    return ManifestEntry(
        doi=doi, society=society, year=year, title=title, topic_id=topic_id,
        grading_family=family, supersedes=supersedes, joint_with=joint_with, line=line, scales=scales,
        # Filename keeps the DOI's original case, matching existing PDF names
        pdf_filename=value("pdf_filename") or doi_to_filename(raw_doi),
    )


def _parse_candidate(row: dict, line: int, problems: list[str]) -> Optional[Candidate]:
    """Validate one candidate row; append every problem found; None if any."""
    n_before = len(problems)

    def problem(msg: str) -> None:
        problems.append(f"line {line}: {msg}")

    def value(column: str) -> str:
        return (row.get(column) or "").strip()

    doi = normalize_doi(strip_doi_prefix(value("doi")))
    if not _DOI_PATTERN.match(doi):
        problem(f"invalid doi '{value('doi')}'")

    decision = _parse_enum(CandidateDecision, value("decision"))
    if decision is None:
        problem(f"decision '{value('decision')}' is not include/exclude")

    reason = _parse_enum(ExclusionReason, value("reason"))
    if decision == CandidateDecision.EXCLUDE and reason is None:
        problem(f"exclude needs a reason, got '{value('reason')}'")
    if decision == CandidateDecision.INCLUDE and value("reason"):
        problem("include must not have a reason")

    if len(problems) > n_before:
        return None

    duplicate_of = normalize_doi(strip_doi_prefix(value("duplicate_of"))) or None
    return Candidate(doi=doi, society=value("society"), year=_parse_year(value("year")), title=value("title"),
                     decision=decision, reason=reason, duplicate_of=duplicate_of, source=value("source"),
                     line=line)


def _parse_society(row: dict, line: int, problems: list[str]) -> Optional[Society]:
    def value(column: str) -> str:
        return (row.get(column) or "").strip()

    n_before = len(problems)
    code, url, reason_raw = value("society"), value("guidelines_url"), value("scope_reason")
    if not _SOCIETY_CODE_PATTERN.match(code):
        problems.append(f"line {line}: invalid society code '{code}'")
    for column in ("name", "discipline"):
        if not value(column):
            problems.append(f"line {line}: empty {column}")
    if value("region") not in _REGIONS:
        problems.append(f"line {line}: region must be one of {', '.join(_REGIONS)}")
    parsed = urlparse(url)
    if parsed.scheme not in _URL_SCHEMES or not parsed.netloc:
        problems.append(f"line {line}: invalid guidelines_url '{url}'")

    # Out of scope needs a known reason; every decision other than yes names its source
    scope = _parse_enum(Scope, value("in_scope"))
    reason = _parse_enum(ScopeReason, reason_raw) if reason_raw else None
    if scope is None:
        problems.append(f"line {line}: in_scope must be one of {', '.join(s.value for s in Scope)}")
    elif reason_raw and reason is None:
        problems.append(f"line {line}: unknown scope_reason '{reason_raw}'")
    elif scope == Scope.NO and not reason_raw:
        problems.append(f"line {line}: in_scope=no needs scope_reason")
    elif scope != Scope.NO and reason_raw:
        problems.append(f"line {line}: scope_reason only with in_scope=no")
    elif scope != Scope.YES and not value("scope_note"):
        problems.append(f"line {line}: in_scope={scope.value} needs scope_note")

    if len(problems) > n_before:
        return None
    variants = tuple(v.strip() for v in value("name_variants").split(_VARIANT_SEPARATOR) if v.strip())
    return Society(code=code, name=value("name"), name_variants=variants, discipline=value("discipline"),
                   subdiscipline=value("subdiscipline"), region=value("region"), guidelines_url=url, scope=scope,
                   scope_reason=reason, scope_note=value("scope_note"), also_in=value("also_in"), line=line)


def _shared_name_problems(societies: list[Society]) -> list[str]:
    """A code, name or variant naming two societies would make discovery attribute a guideline to either."""
    problems = []
    owner: dict[str, Society] = {}
    for s in societies:
        for name in dict.fromkeys(n.casefold() for n in (s.code, s.name, *s.name_variants)):
            first = owner.setdefault(name, s)
            if first is not s:
                shown = next(n for n in (s.code, s.name, *s.name_variants) if n.casefold() == name)
                problems.append(f"line {s.line}: name '{shown}' also names {first.code} (line {first.line})")
    return problems


def _parse_enum(enum, raw: str):
    try:
        return enum(raw.lower())
    except ValueError:
        return None


def _cross_row_problems(entries: list[ManifestEntry]) -> list[str]:
    problems = []
    by_doi: dict[str, ManifestEntry] = {}
    for e in entries:
        if e.doi in by_doi:
            problems.append(f"line {e.line}: duplicate doi {e.doi} (first on line {by_doi[e.doi].line})")
            continue
        by_doi[e.doi] = e

    # supersedes_doi: each in manifest, same topic, earlier year
    for e in entries:
        for doi in e.supersedes:
            old = by_doi.get(doi)
            if old is None:
                problems.append(f"line {e.line}: supersedes unknown doi {doi}")
                continue
            if old.topic_id != e.topic_id:
                problems.append(f"line {e.line}: supersedes {old.doi} from another topic '{old.topic_id}'")
            if old.year >= e.year:
                problems.append(f"line {e.line}: supersedes {old.doi} which is not earlier ({old.year})")

    problems.extend(_cycle_problems(entries, by_doi))
    return problems


def _cycle_problems(entries: list[ManifestEntry], by_doi: dict[str, ManifestEntry]) -> list[str]:
    """Walk every supersession path; reaching a DOI already on the path means a cycle."""
    problems = []
    reported: set[str] = set()

    def walk(start: ManifestEntry, current: ManifestEntry, path: list[str]) -> None:
        for doi in current.supersedes:
            if doi in path:
                cycle = path[path.index(doi):]
                if not set(cycle) & reported:
                    problems.append(f"line {start.line}: supersession cycle {' -> '.join(cycle + [doi])}")
                    reported.update(cycle)
                continue
            if doi in by_doi:
                walk(start, by_doi[doi], path + [doi])

    for e in entries:
        walk(e, e, [e.doi])
    return problems


def _parse_year(raw: str) -> Optional[int]:
    try:
        year = int(raw)
    except ValueError:
        return None
    return year if _MIN_YEAR <= year <= date.today().year else None


def _parse_scales(strength: str, evidence: str, family: Optional[GradingFamily], problem) -> Optional[ScalePair]:
    """Both scale columns or neither; known keys on the right axis; GradingFamily.OTHER needs them."""
    if not strength and not evidence:
        if family is not None and family != GradingFamily.GRADE and resolve_scales(family, None) is None:
            problem(f"grading_family '{family.value}' needs strength_scale and evidence_scale")
        return None
    if not strength or not evidence:
        problem("strength_scale and evidence_scale must be set together")
        return None
    if family == GradingFamily.GRADE:
        problem("grading_family 'grade' uses its own rules: leave strength_scale and evidence_scale empty")
        return None

    pair = ScalePair(strength, evidence)
    try:
        match(pair, "", "")
    except GradingTableError as e:
        problem(str(e))
        return None
    return pair


def _parse_family(raw: str) -> Optional[GradingFamily]:
    try:
        return GradingFamily(raw.lower())
    except ValueError:
        return None


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_HASH_CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()
