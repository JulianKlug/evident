"""Command line front end: python -m evident <command>.

    evident [--db PATH] [--manifest PATH] [--pdf-dir PATH] <command>
      snapshot --config CONFIG.json [--exclude DOI --reason TEXT]...
      snapshot --resume             [--exclude DOI --reason TEXT]...
      snapshot --config CONFIG.json --replay-from ID   # rebuild from stored responses, no LLM
      validate [--snapshot ID]
      publish  [--snapshot ID] [--accept-regression REASON]
      publish  --snapshot ID --package DIR --analysis-config FILE --heldout-labels DIR   # read-only DB
      reject   --snapshot ID --reason TEXT      # retire a candidate for good
      add PDF  [--force] [--no-publish]        # then re-publish, unless duplicate pairs need review
      rebind-pdf PDF                           # new bytes, same prompts: no re-extraction
      status   [--published] [--check]         # --check: every publication gate, nonzero on a blocker

Maps flags to enums, builds the real PipelineDeps, prints reports.
Exit codes: 0 ok, 1 known error or failed gate (message only), 2 usage error,
3 needs review (screened duplicate pairs without a verdict; public outputs unchanged).
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from datetime import date
from typing import Optional

import scripts.search_guidelines as search
from evident import pipeline
from evident.corpus import ManifestError
from evident.dedup import JUDGE_MODELS, DedupVerdictError
from evident.extraction import (
    ExtractionError,
    ExtractorConfig,
    Models,
    load_similarity_model,
    probe_artifacts,
    prompt_hashes,
    replay,
    run,
)
from evident.domain import GateResult
from evident.harmonization import UnsupportedGradingFamilyError
from evident.paper import AnalysisConfig
from evident.publishing import DraftFieldError
from evident.store import AccessMode, Store, StoreError
from evident.validation import HeldoutLabelError, ValidationJoinError, load_labelled
from extraction.llm_client import ModelNotFoundError

_DEFAULT_DB = "out/evident.sqlite"
_DEFAULT_MANIFEST = "corpus/manifest.csv"
_DEFAULT_THEMES = "corpus/themes/assignments.csv"  # frozen; scripts/assign_themes.py writes it
_DEFAULT_DEDUP_VERDICTS = "corpus/dedup/live_verdicts.csv"  # ledger; scripts/paper1_dedup_consensus.py merges into it
_DEFAULT_CANDIDATES = "corpus/candidates.csv"
_DEFAULT_SEARCH = "corpus/search.json"  # scripts/search_guidelines.py writes it
_DEFAULT_PDF_DIR = "/mnt/data1/klug/datasets/evidence_extraction/pdfs"
_PUBLISH_DIR = "out"  # tables/, figures/, dashboard/, release.json
_RELEASE_ARCHIVE = "artifacts/releases"  # <release id>/release.json + evident.db
_REBIND_LOG = "corpus/pdf_rebinds.csv"
_JUDGE_DIR = "corpus/dedup/judges"
_SHA_PREFIX = 12  # same length as `ollama list` IDs
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_PACKAGE_DEVICE = "cpu"  # held-out scoring embeddings: same numbers on any machine

_EXIT_OK = 0
_EXIT_ERROR = 1
_EXIT_NEEDS_REVIEW = 3

_KNOWN_ERRORS = (pipeline.PipelineError, StoreError, ManifestError, ExtractionError, ValidationJoinError,
                 ModelNotFoundError, UnsupportedGradingFamilyError, HeldoutLabelError, DraftFieldError,
                 DedupVerdictError)


class _LazySimilarity:
    """BioLORD loaded on first use, once per process; status and publish never load it."""

    def __init__(self):
        self._model = None

    def __getattr__(self, name):
        if self._model is None:
            self._model = load_similarity_model()
        return getattr(self._model, name)


def main(argv: Optional[list[str]] = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "snapshot" and len(args.exclude) != len(args.reason):
        parser.error("each --exclude DOI needs one --reason TEXT")  # exits 2
    if _is_package(args) and not (args.snapshot and args.analysis_config and args.heldout_labels):
        parser.error("--package needs --snapshot ID, --analysis-config FILE and --heldout-labels DIR")
    if _is_package(args) and args.accept_regression:
        parser.error("--package reads a published snapshot; --accept-regression does not apply")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    # A package reads a frozen copy: never created, migrated or written
    mode = AccessMode.READ_ONLY if _is_package(args) else AccessMode.READ_WRITE
    if mode == AccessMode.READ_WRITE:
        os.makedirs(os.path.dirname(args.db) or ".", exist_ok=True)
    try:
        with Store.open(args.db, mode) as store:
            return _COMMANDS[args.command](args, _deps(args, store))
    except pipeline.UnresolvedDuplicatesError as e:
        _print_review(e, args)
        return _EXIT_NEEDS_REVIEW
    except _KNOWN_ERRORS as e:
        print(f"error: {e}", file=sys.stderr)
        return _EXIT_ERROR


# ── commands ────────────────────────────────────────────────────

def _snapshot(args, deps) -> int:
    start = pipeline.SnapshotStart.RESUME if args.resume else pipeline.SnapshotStart.NEW
    config = _read_config(args.config) if args.config else None
    replay = {} if args.replay_from is None else {"replay_from": args.replay_from}
    report = pipeline.snapshot(deps, start, config, list(zip(args.exclude, args.reason)), **replay)

    print(f"snapshot {report.snapshot_id} [{report.model}]: {report.state.value}")
    print(f"  succeeded {report.n_succeeded}, failed {report.n_failed}, empty {report.n_failed_empty}")
    for doi, error in report.failures:
        print(f"  failed {doi}: {error}")
    if report.pending:
        print(f"  pending {', '.join(report.pending)}  (fix, then: snapshot --resume [--exclude DOI --reason TEXT])")
    return _EXIT_OK


# 12 labelled guidelines cannot show non-inferiority; a pass only means no regression was detected
_GATE_WORDING = {GateResult.PASS: "pass (not proven worse)"}


def _validate(args, deps) -> int:
    report = pipeline.validate(deps, args.snapshot)
    gate = report.gate
    baseline = f"{report.baseline_snapshot_id} [{report.baseline_model}]" if report.baseline_snapshot_id else "none"
    print(f"snapshot {report.snapshot_id} [{report.model}] vs baseline {baseline}: "
          f"{_GATE_WORDING.get(gate.result, gate.result.value)}")
    _print_metrics(f"candidate {report.model}", gate.candidate)
    if gate.baseline:
        _print_metrics(f"baseline {report.baseline_model}", gate.baseline)
        print(f"  diff F1 {_fmt(gate.f1_diff)} {_fmt_ci(gate.f1_diff_ci)}, "
              f"combined {_fmt(gate.combined_diff)} {_fmt_ci(gate.combined_diff_ci)}")
    for doi, before, after in gate.lost_tp:
        print(f"  lost matches {doi}: {before} → {after}")
    return _EXIT_OK


def _publish(args, deps) -> int:
    if _is_package(args):
        return _publish_package(args, deps)

    report = pipeline.publish(deps, args.accept_regression, args.snapshot)
    verb = "re-published" if report.republished else "published"
    print(f"snapshot {report.snapshot_id} [{report.model}] {verb}: {len(report.paths)} files in {report.publish_dir} "
          f"({report.n_headline_guidelines} guidelines; skipped {report.n_skipped_excluded} excluded, "
          f"{report.n_skipped_superseded} superseded; {report.n_duplicates_removed} duplicates removed)")
    print(f"release {report.release_id} ({report.release_outcome.value})")
    return _EXIT_OK


def _publish_package(args, deps) -> int:
    with open(args.analysis_config, encoding="utf-8") as f:
        config = AnalysisConfig.from_json(f.read())

    # Exact PubMed terms, with the date window of the frozen search, for the Methods
    cutoff = date.fromisoformat(config.search_cutoff)
    queries = tuple((q.society, q.source.value, search.query_for(q, cutoff)) for q in search.QUERIES)
    inputs = pipeline.PackageInputs(args.db, args.package, config, args.analysis_config, args.heldout_labels,
                                    queries, _tree_state(),
                                    lambda revision: load_similarity_model(_PACKAGE_DEVICE, revision),
                                    args.draft_template)
    report = pipeline.publish_package(deps, args.snapshot, inputs)

    h = report.heldout
    print(f"snapshot {report.snapshot_id} [{report.model}] package: {len(report.package_paths)} files in "
          f"{report.package_dir}, {len(report.paths)} in {report.publish_dir}")
    print(f"  held-out ({h.n_guidelines} guidelines, not gated): F1 {_fmt(h.f1)}  P {_fmt(h.precision)}  "
          f"R {_fmt(h.recall)}  grade {_fmt(h.combined_accuracy)}")
    return _EXIT_OK


def _add(args, deps) -> int:
    mode = pipeline.IngestMode.FORCE if args.force else pipeline.IngestMode.NORMAL
    report = pipeline.add(deps, args.pdf, mode)
    print(f"{report.doi}: {report.status.value} (snapshot {report.snapshot_id})")
    if report.status == pipeline.AddStatus.FAILED:
        print(f"error: {report.error}", file=sys.stderr)
        return _EXIT_ERROR
    if args.no_publish:
        print(f"staged; publish with: publish --snapshot {report.snapshot_id}")
        return _EXIT_OK

    # add = ingest, then re-publish that snapshot (never a pending candidate)
    return _publish(argparse.Namespace(command="publish", accept_regression=None, snapshot=report.snapshot_id,
                                       package=None), deps)


def _reject(args, deps) -> int:
    report = pipeline.reject(deps, args.snapshot, args.reason)
    print(f"snapshot {report.snapshot_id} [{report.model}] rejected: {report.reason}")
    return _EXIT_OK


def _rebind_pdf(args, deps) -> int:
    report = pipeline.rebind_pdf(deps, args.pdf)
    print(f"{report.doi}: {report.status.value} (snapshot {report.snapshot_id}) "
          f"{(report.old_sha256 or 'none')[:_SHA_PREFIX]} → {report.new_sha256[:_SHA_PREFIX]}")
    return _EXIT_OK


def _status(args, deps) -> int:
    target = pipeline.StatusTarget.PUBLISHED if args.published else pipeline.StatusTarget.LATEST
    check = pipeline.StatusCheck.ON if args.check else pipeline.StatusCheck.OFF
    r = pipeline.status(deps, target, check)
    if r.snapshot_id is None:
        print("no published snapshot" if args.published else "no snapshot")
        return _EXIT_ERROR if args.check else _EXIT_OK

    print(f"snapshot {r.snapshot_id}: {r.state.value}  model {r.model}  version {r.extractor_version_id[:12]}")
    print(f"  members {r.n_members}, excluded {len(r.excluded)}, pending {len(r.pending)}")
    print(f"  runs: succeeded {r.n_succeeded}, failed {r.n_failed}, empty {r.n_failed_empty}, "
          f"interrupted {r.n_interrupted}")
    if r.eta_s is not None and r.pending:
        print(f"  ETA {r.eta_s / 3600:.1f} h")
    print(f"  gate: {r.gate.value if r.gate else 'not validated'}")
    _print_list("excluded", [f"{d}: {reason}" for d, reason in r.excluded])
    _print_list("pending", r.pending)
    _print_list("failed runs", [f"{d}: {e}" for d, e in r.failures])
    _print_list("slow", [f"{d}: {s / 60:.0f} min" for d, s in r.slow])
    _print_list("outliers", [f"{d}: {why}" for d, why in r.outliers])
    _print_list("parser rejects", [f"{d}: {n} fragments" for d, n in r.rejected])
    _print_list("grade conflicts", [f"{d}: {n} recommendations" for d, n in r.grade_conflicts])
    _print_list("coverage gaps", r.coverage_gaps)
    _print_list("PDF changed since its run (restore it, rebind-pdf, or add --force)", r.pdf_changed)
    print(f"  editions: current {r.n_current}, superseded {r.n_superseded}")
    print(f"  release: {r.release_id or 'none'}")
    if not args.check:
        return _EXIT_OK

    print(f"  unresolved duplicate pairs: {_count_or_na(r.n_unresolved_pairs)}")
    print(f"  not yet assigned to a theme (warning): {_count_or_na(r.n_unassigned)}")
    _print_list("BLOCKERS", r.blockers)
    print("check: " + ("failed" if r.blockers else "clean"))
    return _EXIT_ERROR if r.blockers else _EXIT_OK


_COMMANDS = {"snapshot": _snapshot, "validate": _validate, "publish": _publish, "reject": _reject,
             "add": _add, "rebind-pdf": _rebind_pdf, "status": _status}


# ── wiring ──────────────────────────────────────────────────────

def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evident", description="Living evidence map pipeline.")
    parser.add_argument("--db", default=_DEFAULT_DB)
    parser.add_argument("--manifest", default=_DEFAULT_MANIFEST)
    parser.add_argument("--pdf-dir", default=_DEFAULT_PDF_DIR)
    parser.add_argument("--themes", default=_DEFAULT_THEMES, help="theme assignments for the theme figure")
    parser.add_argument("--dedup-verdicts", default=_DEFAULT_DEDUP_VERDICTS,
                        help="verdict ledger applied by publish; a screened pair without a verdict blocks it")
    parser.add_argument("--candidates", default=_DEFAULT_CANDIDATES, help="must include exactly the manifest DOIs")
    parser.add_argument("--search", default=_DEFAULT_SEARCH, help="search window recorded in the release")
    commands = parser.add_subparsers(dest="command", required=True)

    snap = commands.add_parser("snapshot", help="extract every manifest guideline with one version")
    start = snap.add_mutually_exclusive_group(required=True)
    start.add_argument("--config", help="ExtractorConfig JSON for a new snapshot")
    start.add_argument("--resume", action="store_true", help="continue the building snapshot")
    snap.add_argument("--exclude", action="append", default=[], metavar="DOI")
    snap.add_argument("--reason", action="append", default=[], metavar="TEXT")
    snap.add_argument("--replay-from", type=int, metavar="ID",
                      help="parse and dedup that snapshot's stored responses again; no model call")

    val = commands.add_parser("validate", help="score against the labelled guidelines and gate")
    val.add_argument("--snapshot", type=int, help="snapshot id (default: latest complete)")

    pub = commands.add_parser("publish", help="publish the validated snapshot, write outputs")
    pub.add_argument("--snapshot", type=int, help="snapshot id (needed when several are complete)")
    pub.add_argument("--accept-regression", metavar="REASON", help="publish despite a failed gate")
    pub.add_argument("--package", metavar="DIR", help="also write an analysis package from a frozen, read-only DB")
    pub.add_argument("--analysis-config", metavar="FILE", help="package: what to compute and check, e.g. "
                                                              "configs/paper1.json")
    pub.add_argument("--heldout-labels", metavar="DIR", help="package: held-out label files, scored, never gated")
    pub.add_argument("--draft-template", metavar="FILE", help="package: also render a manuscript draft, e.g. "
                                                             "docs/paper1/draft.md.j2")

    rej = commands.add_parser("reject", help="retire a building or complete snapshot, with a reason")
    rej.add_argument("--snapshot", type=int, required=True)
    rej.add_argument("--reason", required=True)

    add = commands.add_parser("add", help="extract one new guideline with the published version, then publish")
    add.add_argument("pdf")
    add.add_argument("--force", action="store_true", help="extract again even if already present")
    add.add_argument("--no-publish", action="store_true", help="ingest only; publish later with publish --snapshot")

    rebind = commands.add_parser("rebind-pdf", help="accept new PDF bytes that give the model the same prompts")
    rebind.add_argument("pdf")

    stat = commands.add_parser("status", help="progress, ETA, failures, outliers, coverage")
    stat.add_argument("--published", action="store_true", help="the published snapshot, even while one builds")
    stat.add_argument("--check", action="store_true", help="run every publication gate; exit 1 on a blocker")
    return parser


def _deps(args, store: Store) -> pipeline.PipelineDeps:
    similarity = _LazySimilarity()
    return pipeline.PipelineDeps(
        store=store,
        manifest_path=args.manifest,
        pdf_dir=args.pdf_dir,
        runner=lambda cfg, pdf, doi: run(cfg, pdf, doi, Models(similarity=similarity)),
        probe=probe_artifacts,
        labelled=load_labelled,
        similarity_model=similarity,
        code_sha=_git_head,
        publish_dir=_PUBLISH_DIR,
        themes_path=args.themes,
        dedup_verdicts_path=args.dedup_verdicts,
        candidates_path=args.candidates,
        search_path=args.search,
        release_archive_dir=_RELEASE_ARCHIVE,
        prompt_hashes=prompt_hashes,
        rebind_log_path=_REBIND_LOG,
        replayer=lambda cfg, pdf, doi, calls: replay(cfg, pdf, doi, calls, Models(similarity=similarity)),
    )


def _is_package(args) -> bool:
    return args.command == "publish" and bool(args.package)


def _read_config(path: str) -> ExtractorConfig:
    with open(path, encoding="utf-8") as f:
        return ExtractorConfig.from_json(f.read())


def _tree_state() -> pipeline.TreeState:
    """DIRTY on any change git sees (tracked or untracked), or when git cannot tell."""
    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=_REPO_ROOT, capture_output=True, text=True,
                             check=True)
    except (OSError, subprocess.CalledProcessError):
        return pipeline.TreeState.DIRTY
    return pipeline.TreeState.DIRTY if out.stdout.strip() else pipeline.TreeState.CLEAN


def _git_head() -> Optional[str]:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def _fmt(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _fmt_ci(ci) -> str:
    return "" if not ci else f"[{_fmt(ci[0])}, {_fmt(ci[1])}]"


def _print_metrics(label: str, m) -> None:
    print(f"  {label}: F1 {_fmt(m.f1)} {_fmt_ci(m.f1_ci)}  P {_fmt(m.precision)}  R {_fmt(m.recall)}")
    print(f"    strength {_fmt(m.strength_accuracy)}  certainty {_fmt(m.certainty_accuracy)}  "
          f"combined {_fmt(m.combined_accuracy)} {_fmt_ci(m.combined_ci)}")
    print(f"    ungraded P {_fmt(m.ungraded_precision)}  R {_fmt(m.ungraded_recall)}")


def _count_or_na(n: Optional[int]) -> str:
    return "n/a" if n is None else str(n)


def _print_review(e: pipeline.UnresolvedDuplicatesError, args) -> None:
    """The pairs to judge and the exact follow-up commands; the public outputs were not touched."""
    print(f"needs review: {e}", file=sys.stderr)
    _print_list("pairs (doi rows a, b)", [f"{p.doi} rows {p.ordinal_a}, {p.ordinal_b}" for p in e.pairs])
    dois = " ".join(sorted({p.doi for p in e.pairs}))
    judge_files = [os.path.join(_JUDGE_DIR, f"live-{m.replace(':', '-')}.csv") for m in JUDGE_MODELS]
    print("  next:")
    for model, out in zip(JUDGE_MODELS, judge_files):
        print(f"    uv run python scripts/paper1_dedup_adjudicate.py --db {args.db} --manifest {args.manifest} "
              f"--snapshot {e.snapshot_id} --ledger {args.dedup_verdicts} --dois {dois} --model {model} --out {out}")
    print(f"    uv run python scripts/paper1_dedup_consensus.py --first {judge_files[0]} --second {judge_files[1]} "
          f"--out {args.dedup_verdicts}")
    print(f"    uv run python -m evident publish --snapshot {e.snapshot_id}")


def _print_list(title: str, items: list[str]) -> None:
    if not items:
        return
    print(f"  {title}:")
    for item in items:
        print(f"    {item}")
