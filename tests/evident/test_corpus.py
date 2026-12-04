"""Tests for evident.corpus: manifest validation, current editions, store sync."""

import csv
import os
from datetime import date

import pytest

from evident.corpus import (
    CandidateDecision,
    ExclusionReason,
    ManifestError,
    Scope,
    ScopeReason,
    check_candidates,
    current_editions,
    load_candidates,
    load_manifest,
    load_search_window,
    load_societies,
    load_theme_assignments,
    sync_to_store,
)
from evident.domain import ScalePair
from evident.store import DuplicatePdfError, Store

_REPO_MANIFEST = os.path.join(os.path.dirname(__file__), "..", "..", "corpus", "manifest.csv")
_REPO_CANDIDATES = os.path.join(os.path.dirname(__file__), "..", "..", "corpus", "candidates.csv")
_REPO_THEMES = os.path.join(os.path.dirname(__file__), "..", "..", "corpus", "themes", "assignments.csv")
_REPO_SEARCH = os.path.join(os.path.dirname(__file__), "..", "..", "corpus", "search.json")
_REPO_SOCIETIES = os.path.join(os.path.dirname(__file__), "..", "..", "corpus", "societies.csv")
_N_REPO_GUIDELINES = 85
_HEADER = "doi,society,year,title,topic_id,supersedes_doi,grading_family,pdf_filename"
_SCALES_HEADER = _HEADER + ",strength_scale,evidence_scale"
_A = "10.1007/a,ESICM,2016,Fluids v1,fluids,,grade,"
_B = "10.1007/b,ESICM,2020,Fluids v2,fluids,10.1007/a,grade,"
_C = "10.1007/c,ESICM,2024,Fluids v3,fluids,10.1007/b,grade,"
_ACP = "https://doi.org/10.7326/M22-2056,ACP,2023,Depression,depression,,GRADE,"


def _manifest(tmp_path, *rows, header=_HEADER):
    path = tmp_path / "manifest.csv"
    path.write_text("\n".join([header, *rows]) + "\n")
    return str(path)


def _problems(path):
    with pytest.raises(ManifestError) as err:
        load_manifest(path)
    return err.value.problems


class TestLoadManifest:
    def test_repo_manifest_is_valid(self):
        entries = load_manifest(_REPO_MANIFEST)
        assert len(entries) == _N_REPO_GUIDELINES
        assert {e.society for e in entries} == {"ACP", "ESICM", "SCCM"}

        # Current = latest edition of its topic; every older one is linked by supersedes_doi
        # (ERC-ESICM post-resuscitation 2025 supersedes 2021 and temperature control 2022)
        latest = {}
        for e in entries:
            latest[e.topic_id] = max(latest.get(e.topic_id, e.year), e.year)
        assert current_editions(entries) == {e.doi for e in entries if e.year == latest[e.topic_id]}

    def test_repo_candidates_match_manifest(self):
        check_candidates(load_candidates(_REPO_CANDIDATES), load_manifest(_REPO_MANIFEST))

    def test_round_trip(self, tmp_path):
        entries = load_manifest(_manifest(tmp_path, _A, _B, _ACP))

        acp = entries[2]
        assert (acp.doi, acp.year, acp.grading_family.value) == ("10.7326/m22-2056", 2023, "grade")
        assert acp.pdf_filename == "10_7326_M22-2056.pdf"  # original case, as on disk
        assert entries[1].supersedes == ("10.1007/a",)
        assert entries[0].supersedes == ()

    def test_missing_column(self, tmp_path):
        assert "line 1" in _problems(_manifest(tmp_path, header=_HEADER.replace(",topic_id", "")))[0]

    @pytest.mark.parametrize("row, fragment", [
        ("nodoi,ESICM,2016,T,t,,grade,", "invalid doi"),
        ("10.1007/a,ESC,2016,T,t,,grade,", "unknown society"),
        ("10.1007/a,ESICM,1989,T,t,,grade,", "year"),
        ("10.1007/a,ESICM,2999,T,t,,grade,", "year"),
        ("10.1007/a,ESICM,abc,T,t,,grade,", "year"),
        ("10.1007/a,ESICM,2016,,t,,grade,", "empty title"),
        ("10.1007/a,ESICM,2016,T,Not A Slug,,grade,", "slug"),
        ("10.1007/a,ESICM,2016,T,t,,esc_ers,", "grading_family"),
        ("10.1007/a,ESICM,2016,T,t,10.1007/zz,grade,", "unknown doi"),
    ])
    def test_rule_fails_with_line_number(self, tmp_path, row, fragment):
        problems = _problems(_manifest(tmp_path, row))
        assert len(problems) == 1
        assert problems[0].startswith("line 2:") and fragment in problems[0]

    def test_joint_with(self, tmp_path):
        path = _manifest(tmp_path, _A + ",ACP; SCCM", header=_HEADER + ",joint_with")
        assert load_manifest(path)[0].joint_with == ("ACP", "SCCM")
        assert load_manifest(_manifest(tmp_path, _A))[0].joint_with == ()

    @pytest.mark.parametrize("joint", ["ESC", "ESICM"])
    def test_joint_with_must_be_another_known_society(self, tmp_path, joint):
        problems = _problems(_manifest(tmp_path, f"{_A},{joint}", header=_HEADER + ",joint_with"))
        assert "joint_with" in problems[0]

    def test_scales_override_family_default(self, tmp_path):
        row = "10.1007/a,ESICM,2016,T,t,,grade_numeric,,S_GRADE_NUM,E_GRADE_LETTER3"
        entry = load_manifest(_manifest(tmp_path, row, header=_SCALES_HEADER))[0]
        assert entry.scales == ScalePair("S_GRADE_NUM", "E_GRADE_LETTER3")
        assert load_manifest(_manifest(tmp_path, _A))[0].scales is None

    @pytest.mark.parametrize("family, strength, evidence, fragment", [
        ("grade_numeric", "S_GRADE_NUM", "", "set together"),
        ("grade_numeric", "S_NOPE", "E_GRADE_LETTER", "Unknown grading scale"),
        ("grade_numeric", "E_GRADE_LETTER", "S_GRADE_NUM", "expected strength"),
        ("grade", "S_GRADE_NUM", "E_GRADE_LETTER", "own rules"),
        ("other", "", "", "needs strength_scale"),
    ])
    def test_scale_rules(self, tmp_path, family, strength, evidence, fragment):
        row = f"10.1007/a,ESICM,2016,T,t,,{family},,{strength},{evidence}"
        problems = _problems(_manifest(tmp_path, row, header=_SCALES_HEADER))
        assert len(problems) == 1 and fragment in problems[0]

    def test_all_problems_reported_together(self, tmp_path):
        problems = _problems(_manifest(tmp_path, "bad,ESC,1,,X,,nope,", _A, _A))
        assert sum(p.startswith("line 2:") for p in problems) == 6
        assert any(p.startswith("line 4:") and "duplicate" in p for p in problems)

    def test_cross_topic_supersede(self, tmp_path):
        other = "10.1007/b,ESICM,2020,Other,sepsis,10.1007/a,grade,"
        assert "another topic" in " ".join(_problems(_manifest(tmp_path, _A, other)))

    def test_supersede_must_be_earlier(self, tmp_path):
        same_year = "10.1007/b,ESICM,2016,Fluids v2,fluids,10.1007/a,grade,"
        assert "not earlier" in " ".join(_problems(_manifest(tmp_path, _A, same_year)))

    def test_supersedes_several(self, tmp_path):
        c = "10.1007/c,ESICM,2024,Fluids v3,fluids,10.1007/a; https://doi.org/10.1007/B,grade,"
        b = "10.1007/b,ESICM,2020,Fluids focused,fluids,,grade,"
        assert load_manifest(_manifest(tmp_path, _A, b, c))[2].supersedes == ("10.1007/a", "10.1007/b")

    def test_each_superseded_doi_checked(self, tmp_path):
        c = "10.1007/c,ESICM,2024,Fluids v3,fluids,10.1007/a;10.1007/zz,grade,"
        assert "unknown doi 10.1007/zz" in " ".join(_problems(_manifest(tmp_path, _A, c)))

    def test_cycle(self, tmp_path):
        a = "10.1007/a,ESICM,2016,Fluids v1,fluids,10.1007/b,grade,"
        assert "cycle" in " ".join(_problems(_manifest(tmp_path, a, _B)))


class TestCurrentEditions:
    def test_chain(self, tmp_path):
        assert current_editions(load_manifest(_manifest(tmp_path, _A, _B, _C, _ACP))) == {"10.1007/c", "10.7326/m22-2056"}

    def test_older_edition_without_link_is_refused(self, tmp_path):
        # A newer row in the same topic never hides an older one implicitly (PR #4 review)
        b = "10.1007/b,ESICM,2020,Fluids v2,fluids,,grade,"
        with pytest.raises(ManifestError, match="line 2: 10.1007/a .*no row supersedes it"):
            current_editions(load_manifest(_manifest(tmp_path, _A, b)))

    def test_one_edition_supersedes_two(self, tmp_path):
        b = "10.1007/b,ESICM,2020,Fluids focused,fluids,,grade,"
        c = "10.1007/c,ESICM,2024,Fluids v3,fluids,10.1007/a;10.1007/b,grade,"
        assert current_editions(load_manifest(_manifest(tmp_path, _A, b, c))) == {"10.1007/c"}

    def test_same_year_tie(self, tmp_path):
        b = "10.1007/b,ESICM,2016,Fluids alt,fluids,,grade,"
        with pytest.raises(ManifestError, match="ambiguous"):
            current_editions(load_manifest(_manifest(tmp_path, _A, b)))


class TestSyncToStore:
    def test_added_then_updated_and_missing_pdf(self, tmp_path):
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        (pdf_dir / "10_1007_a.pdf").write_bytes(b"%PDF a")
        entries = load_manifest(_manifest(tmp_path, _A, _B))

        with Store.open(str(tmp_path / "db.sqlite")) as store:
            first = sync_to_store(entries, store, str(pdf_dir))
            second = sync_to_store(entries, store, str(pdf_dir))

            assert first.added == ["10.1007/a", "10.1007/b"] and first.updated == []
            assert second.updated == ["10.1007/a", "10.1007/b"] and second.added == []
            assert first.missing_pdf == ["10.1007/b"]
            assert store.get_guideline("10.1007/a").pdf_sha256
            assert store.get_guideline("10.1007/b").pdf_sha256 is None

    def test_changed_pdf_reported(self, tmp_path):
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        (pdf_dir / "10_1007_a.pdf").write_bytes(b"%PDF a")
        entries = load_manifest(_manifest(tmp_path, _A, _B))

        with Store.open(str(tmp_path / "db.sqlite")) as store:
            assert sync_to_store(entries, store, str(pdf_dir)).changed_pdf == []
            (pdf_dir / "10_1007_b.pdf").write_bytes(b"%PDF b")       # newly present: not a change
            assert sync_to_store(entries, store, str(pdf_dir)).changed_pdf == []
            (pdf_dir / "10_1007_a.pdf").write_bytes(b"%PDF a, new download")
            assert sync_to_store(entries, store, str(pdf_dir)).changed_pdf == ["10.1007/a"]

    def test_duplicate_pdf_raises(self, tmp_path):
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        for name in ("10_1007_a.pdf", "10_1007_b.pdf"):
            (pdf_dir / name).write_bytes(b"%PDF same bytes")
        b = "10.1007/b,ESICM,2020,Fluids v2,fluids,,grade,"

        with Store.open(str(tmp_path / "db.sqlite")) as store:
            with pytest.raises(DuplicatePdfError):
                sync_to_store(load_manifest(_manifest(tmp_path, _A, b)), store, str(pdf_dir))


_CANDIDATE_HEADER = "doi,society,year,title,journal,pmid,source,decision,reason,duplicate_of"
_INCLUDE_A = "10.1007/a,ESICM,2016,Fluids v1,Intensive Care Med,1,pubmed,include,,"
_INCLUDE_B = "10.1007/b,ESICM,2020,Fluids v2,Intensive Care Med,2,pubmed,include,,"


def _candidates(tmp_path, *rows):
    path = tmp_path / "candidates.csv"
    path.write_text("\n".join([_CANDIDATE_HEADER, *rows]) + "\n")
    return str(path)


def _candidate_problems(path):
    with pytest.raises(ManifestError) as err:
        load_candidates(path)
    return err.value.problems


class TestCandidates:
    def test_round_trip(self, tmp_path):
        dup = "10.1097/x,SCCM,2021,Copy,Crit Care Med,3,pubmed,exclude,duplicate_publication,10.1007/A"
        a, b, c = load_candidates(_candidates(tmp_path, _INCLUDE_A, _INCLUDE_B, dup))
        assert (a.decision, a.reason) == (CandidateDecision.INCLUDE, None)
        assert (c.reason, c.duplicate_of) == (ExclusionReason.DUPLICATE_PUBLICATION, "10.1007/a")

    @pytest.mark.parametrize("row, fragment", [
        ("10.1007/x,ESICM,2016,T,J,1,pubmed,maybe,,", "decision"),
        ("10.1007/x,ESICM,2016,T,J,1,pubmed,exclude,,", "needs a reason"),
        ("10.1007/x,ESICM,2016,T,J,1,pubmed,exclude,dislike,", "needs a reason"),
        ("10.1007/x,ESICM,2016,T,J,1,pubmed,include,not_graded,", "must not have a reason"),
        ("10.1007/x,ESICM,2016,T,J,1,pubmed,exclude,duplicate_publication,10.1007/zz", "duplicate_of"),
        ("bad,ESICM,2016,T,J,1,pubmed,include,,", "invalid doi"),
    ])
    def test_rule_fails_with_line_number(self, tmp_path, row, fragment):
        problems = _candidate_problems(_candidates(tmp_path, row))
        assert len(problems) == 1
        assert problems[0].startswith("line 2:") and fragment in problems[0]

    def test_check_against_manifest(self, tmp_path):
        manifest = load_manifest(_manifest(tmp_path, _A, _B))
        check_candidates(load_candidates(_candidates(tmp_path, _INCLUDE_A, _INCLUDE_B)), manifest)

        excluded_b = _INCLUDE_B.replace("include,", "exclude,not_graded")
        with pytest.raises(ManifestError) as err:
            check_candidates(load_candidates(_candidates(tmp_path, _INCLUDE_A, excluded_b)), manifest)
        assert err.value.problems == ["manifest row 10.1007/b is not an included candidate"]

        with pytest.raises(ManifestError) as err:
            check_candidates(load_candidates(_candidates(tmp_path, _INCLUDE_A, _INCLUDE_B)), manifest[:1])
        assert err.value.problems == ["included candidate 10.1007/b has no manifest row"]


_THEME_HEADER = "key,doi,society,method,phrase,theme"


def test_theme_assignments_load(tmp_path):
    path = tmp_path / "assignments.csv"
    path.write_text(f"{_THEME_HEADER}\nk1,10.1/a,SCCM,llm,fluid resuscitation,Fluids\nk2,10.1/b,ACP,topic,,Gout\n")

    assert load_theme_assignments(str(path)) == {"k1": "Fluids", "k2": "Gout"}


@pytest.mark.parametrize("body, problem", [
    ("k1,10.1/a,SCCM,llm,x,Fluids\nk1,10.1/a,SCCM,llm,x,Fluids\n", "duplicate key k1"),
    ("k1,10.1/a,SCCM,llm,x,\n", "empty key or theme"),
])
def test_theme_assignments_problems(tmp_path, body, problem):
    path = tmp_path / "assignments.csv"
    path.write_text(f"{_THEME_HEADER}\n{body}")

    with pytest.raises(ManifestError, match=problem):
        load_theme_assignments(str(path))


def test_theme_assignments_need_every_column(tmp_path):
    path = tmp_path / "assignments.csv"
    path.write_text("key,theme\nk1,Fluids\n")

    with pytest.raises(ManifestError, match="missing column"):
        load_theme_assignments(str(path))


def test_repo_theme_assignments_load():
    assert load_theme_assignments(_REPO_THEMES)


class TestSearchWindow:
    def test_repo_window_is_the_m4_search(self):
        window = load_search_window(_REPO_SEARCH)
        assert (window.start, window.cutoff) == (date(2016, 1, 1), date(2026, 10, 4))

    @pytest.mark.parametrize("body", [
        None,                                                # missing file
        '{"start": "2016-01-01"}',                           # no cutoff
        '{"start": "2016-01-01", "cutoff": "04.10.2026"}',   # not ISO
        '{"start": "2016-01-01", "cutoff": "2999-01-01"}',   # in the future
        '{"start": "2026-10-05", "cutoff": "2026-10-04"}',   # start after cutoff
    ])
    def test_invalid_window(self, tmp_path, body):
        path = tmp_path / "search.json"
        if body is not None:
            path.write_text(body)
        with pytest.raises(ManifestError, match="search window"):
            load_search_window(str(path))


_REPO_SURVEY = os.path.join(os.path.dirname(__file__), "..", "..", "corpus", "grading", "society_grading_survey.csv")
_SURVEY_ALIASES = {"SSC"}  # survey row merged into SCCM in the registry (one owner per guideline)
_D12_EXCLUDED = "Excluded"  # survey inclusion value, e.g. "Excluded (D12, 2026-11-19)"
_SOCIETY_HEADER = ("society,name,name_variants,discipline,subdiscipline,region,guidelines_url,in_scope,scope_reason,"
                   "scope_note,also_in")
_ESC = "ESC,European Society of Cardiology,,Cardiology,,Europe,https://www.escardio.org,yes,,,"


def _societies(tmp_path, *rows, header=_SOCIETY_HEADER):
    path = tmp_path / "societies.csv"
    path.write_text("\n".join([header, *rows]) + "\n")
    return str(path)


class TestLoadSocieties:
    def test_fields_parse(self, tmp_path):
        path = _societies(tmp_path, _ESC,
                          "GIN,Guidelines International Network,G-I-N|GIN network,Guideline methodology,,"
                          "International,https://g-i-n.net,no,no_guidelines,D12,Surgery",
                          "NICE,National Institute for Health and Care Excellence,,National guideline bodies,,"
                          "Europe,https://www.nice.org.uk,pending,,roadmap exception")

        esc, gin, nice = load_societies(path)

        assert (esc.code, esc.scope, esc.scope_reason, esc.name_variants) == ("ESC", Scope.YES, None, ())
        assert (gin.scope, gin.scope_reason, gin.scope_note) == (Scope.NO, ScopeReason.NO_GUIDELINES, "D12")
        assert (gin.name_variants, gin.also_in) == (("G-I-N", "GIN network"), "Surgery")
        assert (nice.scope, nice.scope_reason) == (Scope.PENDING, None)

    @pytest.mark.parametrize("row, problem", [
        (_ESC, "line 3: duplicate society ESC (first on line 2)"),
        (_ESC.replace("ESC,", "E SC,", 1), "line 3: invalid society code 'E SC'"),
        (_ESC.replace(",yes,", ",maybe,"), "line 3: in_scope must be one of yes, no, pending"),
        (_ESC.replace(",yes,,", ",no,,x"), "line 3: in_scope=no needs scope_reason"),
        (_ESC.replace(",yes,,,", ",no,busy,x,"), "line 3: unknown scope_reason 'busy'"),
        (_ESC.replace(",yes,,,", ",yes,no_guidelines,x,"), "line 3: scope_reason only with in_scope=no"),
        (_ESC.replace(",yes,,,", ",no,no_guidelines,,"), "line 3: in_scope=no needs scope_note"),
        (_ESC.replace(",yes,,,", ",pending,,,"), "line 3: in_scope=pending needs scope_note"),
        (_ESC.replace("https://www.escardio.org", "escardio.org"), "line 3: invalid guidelines_url 'escardio.org'"),
        (_ESC.replace("https://www.escardio.org", "https://"), "line 3: invalid guidelines_url 'https://'"),
        (_ESC.replace("European Society of Cardiology", ""), "line 3: empty name"),
        (_ESC.replace(",Cardiology,,", ",,,"), "line 3: empty discipline"),
        (_ESC.replace("Europe", "Mars"), "line 3: region must be one of Europe, International, USA"),
    ])
    def test_problems(self, tmp_path, row, problem):
        with pytest.raises(ManifestError) as err:
            load_societies(_societies(tmp_path, _ESC, row))
        assert problem in err.value.problems

    def test_a_name_belongs_to_one_society(self, tmp_path):
        # "ACCP": American College of Clinical Pharmacology, and a variant of CHEST (American College of Chest Physicians)
        accp = "ACCP,American College of Clinical Pharmacology,,Clinical pharmacology,,USA,https://accp1.org,yes,,,"
        chest = "CHEST,American College of Chest Physicians,ACCP,Pneumology,,USA,https://chestnet.org,yes,,,"

        with pytest.raises(ManifestError) as err:
            load_societies(_societies(tmp_path, accp, chest))

        assert err.value.problems == ["line 3: name 'ACCP' also names ACCP (line 2)"]

    def test_needs_every_column(self, tmp_path):
        with pytest.raises(ManifestError, match="missing column"):
            load_societies(_societies(tmp_path, "ESC,x", header="society,name"))

    def test_repo_registry_covers_the_manifest(self):
        codes = {s.code for s in load_societies(_REPO_SOCIETIES)}
        entries = load_manifest(_REPO_MANIFEST)
        assert {e.society for e in entries} | {j for e in entries for j in e.joint_with} <= codes

    def test_repo_registry_departs_from_the_survey_only_with_a_note(self):
        # The survey is the migration source, not the authority: no survey society disappears, and an added
        # society or a reversed D12 exclusion carries a scope_note
        with open(_REPO_SURVEY, newline="", encoding="utf-8") as f:
            survey = {r["society"]: r["inclusion"] for r in csv.DictReader(f)}
        societies = load_societies(_REPO_SOCIETIES)

        assert set(survey) - _SURVEY_ALIASES <= {s.code for s in societies}
        undocumented = [s.code for s in societies
                        if (s.code not in survey or survey[s.code].startswith(_D12_EXCLUDED) and s.scope != Scope.NO)
                        and not s.scope_note]
        assert undocumented == []
