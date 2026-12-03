"""Tests for scripts/build_society_registry.py: workbook Detail rows → corpus/societies.csv rows."""

import scripts.build_society_registry as build


def _detail(code, discipline, variants=None, subdiscipline=None):
    return {"society": code, "name": f"{code} name", "name_variants": variants, "discipline": discipline,
            "subdiscipline": subdiscipline, "region": "International", "guidelines_url": f"https://{code}.org"}


def test_cross_listed_society_keeps_first_discipline_and_all_variants():
    rows = build.registry_rows([_detail("ERAS", "Anaesthesiology", "ERAS Society"),
                                _detail("ESC", "Cardiology"),
                                _detail("ERAS", "Surgery", "Enhanced Recovery|ERAS Society")])

    assert [(r["society"], r["discipline"], r["also_in"]) for r in rows] == [
        ("ERAS", "Anaesthesiology", "Surgery"), ("ESC", "Cardiology", "")]
    assert rows[0]["name_variants"] == "ERAS Society|Enhanced Recovery"


def test_known_non_producers_are_out_of_scope():
    gin, esc = build.registry_rows([_detail("GIN", "Guideline methodology"), _detail("ESC", "Cardiology")])

    assert (gin["in_scope"], gin["scope_reason"]) == ("no", "no_guidelines")
    assert (esc["in_scope"], esc["scope_reason"]) == ("yes", "")
