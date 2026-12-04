"""Tests for scripts/build_society_registry.py: workbook Detail rows + survey scope → corpus/societies.csv rows."""

import pytest

import scripts.build_society_registry as build

_INCLUDED, _D12 = "Included", "Excluded (D12, 2026-11-19)"


def _detail(code, discipline, variants=None, subdiscipline=None):
    return {"society": code, "name": f"{code} name", "name_variants": variants, "discipline": discipline,
            "subdiscipline": subdiscipline, "region": "International", "guidelines_url": f"https://{code}.org"}


def _survey(code, inclusion=_INCLUDED, family="GRADE"):
    return {"society": code, "inclusion": inclusion, "family": family}


def test_cross_listed_society_keeps_first_discipline_and_all_variants():
    rows = build.registry_rows([_detail("ERAS", "Anaesthesiology", "ERAS Society"),
                                _detail("ESC", "Cardiology"),
                                _detail("ERAS", "Surgery", "Enhanced Recovery|ERAS Society")],
                               [_survey("ERAS"), _survey("ESC")])

    assert [(r["society"], r["discipline"], r["also_in"]) for r in rows] == [
        ("ERAS", "Anaesthesiology", "Surgery"), ("ESC", "Cardiology", "")]
    assert rows[0]["name_variants"] == "ERAS Society|Enhanced Recovery"


def test_alias_row_merges_into_its_owner():
    rows = build.registry_rows([_detail("SCCM", "Critical care", "Surviving Sepsis Campaign"),
                                _detail("SSC", "Critical care")],
                               [_survey("SCCM"), _survey("SSC")])

    assert [(r["society"], r["name_variants"]) for r in rows] == [("SCCM", "Surviving Sepsis Campaign")]


@pytest.mark.parametrize("code, inclusion, family, expected", [
    ("ESC", _INCLUDED, "GRADE", ("yes", "", "")),
    ("UICC", _D12, "No own guidelines found", ("no", "no_guidelines", "D12 (2026-11-19): no own guidelines found")),
    ("RCGP", _D12, "Consensus only (no grading)", ("no", "not_graded", "D12 (2026-11-19): consensus only")),
    ("GIN", _D12, "No own guidelines found", ("no", "no_guidelines", "D12 (2026-11-19): no own guidelines found")),
    ("WSS", _INCLUDED, "GRADE", ("no", "endorses_only", "M6.0 review: endorses AASM guidelines")),
])
def test_scope_follows_the_survey_and_named_decisions(code, inclusion, family, expected):
    (row,) = build.registry_rows([_detail(code, "X")], [_survey(code, inclusion, family)])
    assert (row["in_scope"], row["scope_reason"], row["scope_note"]) == expected


def test_refuses_to_overwrite_the_registry(tmp_path):
    out = tmp_path / "societies.csv"
    out.write_text("reviewed\n")

    with pytest.raises(FileExistsError):
        build.write_registry(str(out), [])
    assert out.read_text() == "reviewed\n"
