"""Tests for evident.extraction: config identity, artifact checks, run() over the legacy extractor."""

import dataclasses
import json
from enum import Enum

import pandas as pd
import pytest

import evident.extraction as ex
import extraction.extractor as extractor_mod
import extraction.self_consistency as sc_mod
from evident.domain import Category, Certainty, Direction, Strength, ThinkingMode
from evident.extraction import (
    ArtifactMismatchError,
    Artifacts,
    CodeHashMode,
    DedupGrades,
    ConsensusMode,
    ExtractionMode,
    ExtractorConfig,
    FewShotMode,
    Models,
    PdfMissingError,
    check_artifacts,
    version_for,
)
from extraction.deduplication import DedupKey
from extraction.response_parser import WrapMode
from extraction.llm_client import LLMResponse, ThinkMode
from extraction.pdf_loader import PDFPage
from tests.legacy_golden import FakeEncoder, expected_path, load_fixture

_CFG = ExtractorConfig(mode=ExtractionMode.SINGLE_PASS, model="qwen3:14b", thinking=ThinkingMode.OFF,
                       prompt_version="v0", few_shot=FewShotMode.FEW_SHOT)
_ARTIFACTS = Artifacts(model_digest="d", classifier_sha256=None, embedding_revision="r",
                       few_shot_pool_sha256="p")
_EXAMPLES = [{"recommendation": "Use X", "class": "Strong For", "LOE": "High"}]
_DOI = "10.7326/M22-2056"


def _changed(value):
    """A different value of the same type, for every config field type."""
    if isinstance(value, Enum):
        return next(m for m in type(value) if m != value)
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value + 1
    if value == "v0":
        return "v1"
    return value + "x"


class TestConfig:
    def test_json_round_trip(self):
        assert ExtractorConfig.from_json(_CFG.to_json()) == _CFG

    def test_default_dedup_key_left_out_of_canonical_json(self):
        # v1 was hashed before dedup_key existed: its canonical JSON (and version id) must not change
        assert "dedup_key" not in json.loads(_CFG.to_json())
        v2 = dataclasses.replace(_CFG, dedup_key=DedupKey.ALPHANUMERIC)
        assert json.loads(v2.to_json())["dedup_key"] == "alphanumeric"
        assert ExtractorConfig.from_json(v2.to_json()) == v2

    def test_repo_v1_config_json_unchanged(self):
        with open("configs/v0_qwen38-64k_dedup097.json") as f:
            stored = f.read()
        assert "dedup_key" not in ExtractorConfig.from_json(stored).to_json()

    def test_default_wrap_left_out_of_canonical_json(self):
        assert "wrap" not in json.loads(_CFG.to_json())
        with pytest.raises(ValueError, match="wrap"):
            dataclasses.replace(_CFG, mode=ExtractionMode.SELF_CONSISTENCY, wrap=WrapMode.JOIN)

    def test_alphanumeric_dedup_refused_with_self_consistency(self):
        with pytest.raises(ValueError, match="dedup_key"):
            dataclasses.replace(_CFG, mode=ExtractionMode.SELF_CONSISTENCY, dedup_key=DedupKey.ALPHANUMERIC)

    def test_canonical_form(self):
        data = json.loads(_CFG.to_json())
        shuffled = json.dumps(dict(reversed(list(data.items()))), indent=2)

        assert ExtractorConfig.from_json(shuffled).to_json() == _CFG.to_json()
        assert " " not in _CFG.to_json()
        assert data["mode"] == "single_pass" and data["thinking"] == "off"

    def test_unknown_field_and_prompt_refused(self):
        with pytest.raises(ValueError):
            ExtractorConfig.from_json(json.dumps({**json.loads(_CFG.to_json()), "normalize": True}))
        with pytest.raises(ValueError):
            dataclasses.replace(_CFG, prompt_version="v9")
        with pytest.raises(ValueError):
            dataclasses.replace(_CFG, embedding_model="other/model")


class TestVersion:
    @pytest.mark.parametrize("name", [f.name for f in dataclasses.fields(ExtractorConfig)
                                      if f.name != "embedding_model"])  # single allowed value
    def test_id_changes_with_each_config_field(self, name):
        other = dataclasses.replace(_CFG, **{name: _changed(getattr(_CFG, name))})
        assert version_for(other, _ARTIFACTS).id != version_for(_CFG, _ARTIFACTS).id

    @pytest.mark.parametrize("name", [f.name for f in dataclasses.fields(Artifacts)])
    def test_id_changes_with_each_artifact(self, name):
        other = dataclasses.replace(_ARTIFACTS, **{name: "changed"})
        assert version_for(_CFG, other).id != version_for(_CFG, _ARTIFACTS).id

    def test_version_fields(self):
        v = version_for(_CFG, _ARTIFACTS)
        assert (v.config_json, v.model_name, v.model_digest, v.embedding_revision) == (
            _CFG.to_json(), "qwen3:14b", "d", "r")

    @pytest.mark.parametrize("name", [f.name for f in dataclasses.fields(Artifacts)])
    def test_check_artifacts_names_the_field(self, name):
        version = version_for(_CFG, _ARTIFACTS)
        with pytest.raises(ArtifactMismatchError) as err:
            check_artifacts(version, dataclasses.replace(_ARTIFACTS, **{name: "changed"}))
        assert err.value.field == name

    def test_check_artifacts_ok(self):
        check_artifacts(version_for(_CFG, _ARTIFACTS), _ARTIFACTS)


class TestCodeHash:
    """Audit I8: a parser, dedup or prompt edit must not run under an existing version id."""

    def test_off_by_default_keeps_v2_identity(self):
        # v2 (snapshot 8) was hashed without code: its config JSON and id must not change
        assert "code_hash" not in json.loads(_CFG.to_json())
        assert version_for(_CFG, _ARTIFACTS).id == version_for(_CFG, dataclasses.replace(_ARTIFACTS)).id

    def test_repo_v2_version_id_unchanged(self):
        with open("configs/v2_qwen38-64k_alnum.json") as f:
            assert "code_hash" not in ExtractorConfig.from_json(f.read()).to_json()

    def test_code_change_changes_id(self):
        cfg = dataclasses.replace(_CFG, code_hash=CodeHashMode.ON)
        a = dataclasses.replace(_ARTIFACTS, code_sha256="c1")
        b = dataclasses.replace(_ARTIFACTS, code_sha256="c2")
        assert version_for(cfg, a).id != version_for(cfg, b).id

    def test_code_drift_named(self):
        cfg = dataclasses.replace(_CFG, code_hash=CodeHashMode.ON)
        version = version_for(cfg, dataclasses.replace(_ARTIFACTS, code_sha256="c1"))
        with pytest.raises(ArtifactMismatchError) as err:
            check_artifacts(version, dataclasses.replace(_ARTIFACTS, code_sha256="c2"))
        assert err.value.field == "code_sha256"

    def test_code_sha256_covers_parser_source(self, tmp_path, monkeypatch):
        parser = tmp_path / "response_parser.py"
        parser.write_text("a = 1\n")
        monkeypatch.setattr(ex, "_HASHED_SOURCES", (str(parser),))
        before = ex._code_sha256()
        parser.write_text("a = 2\n")
        assert ex._code_sha256() != before


class _Client:
    """Canned responses; records every kwarg so seed/think forwarding is visible."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.model = "mock"
        self.model_info = {"context_window": 4096, "has_thinking": False}
        self.has_thinking = False
        self.kwargs = []

    def generate(self, prompt, num_ctx=None, temperature=0, **kwargs):
        self.kwargs.append({"temperature": temperature, **kwargs})
        text = self._responses[len(self.kwargs) - 1]
        return LLMResponse(raw_text=text, model="mock", prompt_tokens=3, eval_tokens=5, total_duration_ms=7.0)


@pytest.fixture
def acp(monkeypatch, tmp_path):
    """ACP golden fixture wired in: pages, canned client, spied few-shot sampler, a real PDF path."""
    fx = load_fixture("acp")
    pages = [PDFPage(page_number=i + 1, text=t) for i, t in enumerate(fx["pages"])]
    monkeypatch.setattr(extractor_mod, "load_pdf_pages", lambda source: pages)
    monkeypatch.setattr(sc_mod, "load_pdf_pages", lambda source: pages)

    few_shot_calls = []

    def fake_examples(scheme, n_examples, exclude_doi=None, seed=None):
        few_shot_calls.append({"n": n_examples, "exclude_doi": exclude_doi, "seed": seed})
        return _EXAMPLES
    monkeypatch.setattr(ex, "get_few_shot_examples", fake_examples)

    responses = fx["responses"] + [r for sample in fx["sc_responses"] for r in sample]
    client = _Client(responses)
    monkeypatch.setattr(ex, "OllamaClient", lambda model: client)

    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF")
    cfg = dataclasses.replace(_CFG, pages_per_chunk=fx["pages_per_chunk"])
    return {"cfg": cfg, "pdf": str(pdf), "client": client, "few_shot_calls": few_shot_calls}


class TestRun:
    def test_missing_pdf_never_reaches_legacy(self, monkeypatch, tmp_path):
        def spy(source):
            raise AssertionError("load_pdf_pages called")
        monkeypatch.setattr(extractor_mod, "load_pdf_pages", spy)

        with pytest.raises(PdfMissingError):
            ex.run(_CFG, str(tmp_path / "missing.pdf"), _DOI, Models(similarity=None))

    def test_single_pass_raw_output(self, acp):
        out = ex.run(acp["cfg"], acp["pdf"], _DOI, Models(similarity=None))

        # Same rows as the un-normalized legacy golden: raw class/LOE kept
        expected = pd.read_csv(expected_path("acp_fewshot"), dtype=str, keep_default_na=False)
        assert [(r.text, r.raw_strength, r.raw_certainty) for r in out.recs] == list(
            expected.itertuples(index=False, name=None))
        assert [r.ordinal for r in out.recs] == list(range(len(out.recs)))
        assert all(r.raw_category == Category.GRADED and r.page and r.chunk_id is not None for r in out.recs)

    def test_calls_and_few_shot_recorded(self, acp):
        out = ex.run(acp["cfg"], acp["pdf"], _DOI, Models(similarity=None))

        assert len(out.calls) == len(acp["client"].kwargs)
        assert [c.chunk_id for c in out.calls] == list(range(len(out.calls)))
        assert out.calls[0].eval_tokens == 5 and out.calls[0].duration_ms == 7.0
        assert out.few_shot == _EXAMPLES
        assert acp["few_shot_calls"] == [{"n": 3, "exclude_doi": _DOI, "seed": 0}]

    def test_single_pass_forwards_seed_and_think(self, acp):
        ex.run(acp["cfg"], acp["pdf"], _DOI, Models(similarity=None))
        assert acp["client"].kwargs[0] == {"temperature": 0, "seed": 0, "think": ThinkMode.OFF}

    def test_dedup_key_forwarded(self, acp, monkeypatch):
        seen = {}

        def fake_extract(source, **kwargs):
            seen.update(kwargs)
            return extractor_mod.ExtractionResult(pd.DataFrame(columns=["recommendation"]), 0, 0, 0, 0)
        monkeypatch.setattr(ex, "extract_guideline", fake_extract)

        ex.run(dataclasses.replace(acp["cfg"], dedup_key=DedupKey.ALPHANUMERIC), acp["pdf"], _DOI,
               Models(similarity=None))

        assert seen["dedup_key"] == DedupKey.ALPHANUMERIC

    def test_wrap_forwarded_and_rejects_reported(self, acp, monkeypatch):
        # Audit I1: v3 joins wrapped lines; the run reports how many fragments the parser rejected
        seen = {}

        def fake_extract(source, **kwargs):
            seen.update(kwargs)
            return extractor_mod.ExtractionResult(pd.DataFrame(columns=["recommendation"]), 0, 0, 0, 0,
                                                  n_rejected=2)
        monkeypatch.setattr(ex, "extract_guideline", fake_extract)

        out = ex.run(dataclasses.replace(acp["cfg"], wrap=WrapMode.JOIN), acp["pdf"], _DOI, Models(similarity=None))

        assert seen["wrap"] == WrapMode.JOIN and out.n_rejected == 2

    def test_grade_aware_dedup_forwarded_and_conflicts_stored(self, acp, monkeypatch):
        # Audit I2/I3: v3 dedup reads harmonized grades; a conflict flag reaches the stored recommendation
        seen = {}

        def fake_extract(source, **kwargs):
            seen.update(kwargs)
            df = pd.DataFrame({"recommendation": ["Use X"], "class": ["Strong For"], "LOE": ["High"],
                               "category": ["graded"], "page": [1], "chunk_id": [0], "grade_conflict": [True]})
            return extractor_mod.ExtractionResult(df, 1, 1, 1, 1)
        monkeypatch.setattr(ex, "extract_guideline", fake_extract)

        out = ex.run(dataclasses.replace(acp["cfg"], dedup_grades=DedupGrades.AWARE), acp["pdf"], _DOI,
                     Models(similarity=None))

        axes = seen["grade_axes"](pd.Series({"recommendation": "We suggest X", "class": "Conditional For",
                                             "LOE": "Very low", "category": "graded"}))
        assert axes == (Strength.WEAK, Direction.FOR, Certainty.VERY_LOW)
        assert out.recs[0].grade_conflict is True

    def test_grade_blind_dedup_by_default(self, acp, monkeypatch):
        seen = {}

        def fake_extract(source, **kwargs):
            seen.update(kwargs)
            return extractor_mod.ExtractionResult(pd.DataFrame(columns=["recommendation"]), 0, 0, 0, 0)
        monkeypatch.setattr(ex, "extract_guideline", fake_extract)
        ex.run(acp["cfg"], acp["pdf"], _DOI, Models(similarity=None))
        assert seen["grade_axes"] is None

    def test_replay_reproduces_run_without_the_model(self, acp):
        # Rebuild a run from its stored responses: same rows, no model call
        out = ex.run(acp["cfg"], acp["pdf"], _DOI, Models(similarity=None))
        n_calls = len(acp["client"].kwargs)

        replayed = ex.replay(acp["cfg"], acp["pdf"], _DOI, out.calls, Models(similarity=None))

        assert replayed.recs == out.recs and replayed.calls == out.calls
        assert len(acp["client"].kwargs) == n_calls

    def test_replay_refuses_other_prompts(self, acp):
        out = ex.run(acp["cfg"], acp["pdf"], _DOI, Models(similarity=None))
        tampered = [dataclasses.replace(out.calls[0], prompt_sha256="other")] + out.calls[1:]
        with pytest.raises(ex.ReplayPromptMismatchError):
            ex.replay(acp["cfg"], acp["pdf"], _DOI, tampered, Models(similarity=None))

    def test_zero_shot_skips_examples(self, acp):
        cfg = dataclasses.replace(acp["cfg"], few_shot=FewShotMode.ZERO_SHOT)
        out = ex.run(cfg, acp["pdf"], _DOI, Models(similarity=None))
        assert out.few_shot == [] and acp["few_shot_calls"] == []

    def test_sc_dispatch(self, acp, monkeypatch):
        seen = {}

        def fake_sc(source, **kwargs):
            seen.update(kwargs)
            return sc_mod.ExtractionResult(pd.DataFrame(columns=["recommendation"]), 0, 0, 0, 0)
        monkeypatch.setattr(ex, "self_consistency_extract", fake_sc)
        cfg = dataclasses.replace(acp["cfg"], mode=ExtractionMode.SELF_CONSISTENCY, seed=4,
                                  thinking=ThinkingMode.ON, sc_consensus=ConsensusMode.FIXED)
        encoder = FakeEncoder()

        ex.run(cfg, acp["pdf"], _DOI, Models(similarity=encoder))

        assert (seen["seed"], seen["think"], seen["adaptive_threshold"], seen["normalize"]) == (
            4, ThinkMode.ON, False, False)
        assert seen["similarity_model"] is encoder and seen["n_samples"] == 3


class TestPromptHashes:
    """rebind-pdf rebuilds the prompts run() sends, without a model (M5 spec §4.2.6)."""

    def _no_model(self, monkeypatch):
        def refuse(model):
            raise AssertionError("model client created")
        monkeypatch.setattr(ex, "OllamaClient", refuse)

    def test_single_pass_matches_the_run(self, acp, monkeypatch):
        out = ex.run(acp["cfg"], acp["pdf"], _DOI, Models(similarity=None))
        self._no_model(monkeypatch)

        assert ex.prompt_hashes(acp["cfg"], acp["pdf"], _DOI) == {c.chunk_id: c.prompt_sha256 for c in out.calls}

    def test_self_consistency_matches_every_sample(self, acp, monkeypatch):
        cfg = dataclasses.replace(acp["cfg"], mode=ExtractionMode.SELF_CONSISTENCY)
        out = ex.run(cfg, acp["pdf"], _DOI, Models(similarity=FakeEncoder()))
        self._no_model(monkeypatch)

        rebuilt = ex.prompt_hashes(cfg, acp["pdf"], _DOI)
        assert {c.sample_idx for c in out.calls} == {0, 1, 2}
        assert all(rebuilt[c.chunk_id] == c.prompt_sha256 for c in out.calls)

    def test_missing_pdf(self, tmp_path):
        with pytest.raises(PdfMissingError):
            ex.prompt_hashes(_CFG, str(tmp_path / "missing.pdf"), _DOI)
