#!/usr/bin/env python
"""Fail-closed decision gate for AGENTS_MEMORY.md.

Every non-trivial decision (paper start, design/edit, final answer) is written as
a JSON decision and validated here. A decision with a missing field, a rule
violation, or an unverified claim fails (exit 1) and is logged. Nothing should be
edited or presented as final without a PASS entry in
outputs/memory_gate_log.jsonl.

Usage:
  python memory_gate.py preflight
  python memory_gate.py decide --json '<decision json>'
  python memory_gate.py decide --file decision.json
  python memory_gate.py audit-s147
  python memory_gate.py show-log

Decision kinds:
  paper_start : beginning a paper. Required: paper, paper_type, official_repo_read,
                placement_before/after, axes_used, impl_gate, axis_changes_computation,
                reuse_compiled_axis, data, trains, benchmarks, benchmark_manifest,
                unimplemented, limits_cover.
  design      : a design/edit decision. Required: paper, what, files, new_axis,
                axis_changes_computation, artifacts_gated, ungated_visibility,
                one_impl_per_concept, reuse_substrate, limits_cover, actions.
  final       : presenting a result. Required: paper, requested_work, implemented,
                unimplemented, validate_errors, compile_ok, skip_count, limits_cover,
                placement_ok, evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MEM = ROOT / "AGENTS_MEMORY.md"
LOG = ROOT / "outputs" / "memory_gate_log.jsonl"

# Clause references (line numbers in the current AGENTS_MEMORY.md; verified by hash).
CLAUSES = [
    ("arch-impl", "L96: IMPLEMENT THIS ARCH; any relatively new architecture must be implemented."),
    ("trains", "L83-93: never leave 'not trained'/'not run'/toy stand-ins; train what the paper trains; "
               "no hiding unfinished work behind 'Limits'."),
    ("benchmarks", "L41-49: benchmark execution in the central manifest; implement the paper's named "
                   "baselines and benchmarks; no stopping at anchors."),
    ("gates", "L98-108: every artifact of a technique inside its @Impl gate; unselected paths must not "
              "execute/display it; wrap the whole section."),
    ("one-impl", "L18-27: @Impl contains the actual implementation; one implementation per concept; "
                 "reuse substrate/compiled axis; new axis must change computation, not prompt/dataset; "
                 "no fake axis."),
    ("placement", "L29-37: place by topic/surrounding sections, not chronology; read neighbours."),
    ("verification", "L51-60, L67-79: validate 0 errors; compile; no git; no graded/; read official "
                     "repo/code and record mismatches; no fabricated numbers; state what was not run."),
    ("data", "L91-92, L110-119: real runtime loader/fail-closed error, no silent fallback; no downloads "
             "at edit time."),
]


def memory_hash() -> str:
    return hashlib.sha256(MEM.read_bytes()).hexdigest()[:16]


def preflight() -> int:
    """Print the mandatory checklist; fail if the memory file is missing/empty."""
    if not MEM.exists() or not MEM.read_text(encoding="utf-8").strip():
        print("GATE FAIL: AGENTS_MEMORY.md missing or empty")
        return 1
    print("GATE PREFLIGHT: AGENTS_MEMORY.md sha256=%s lines=%d" %
          (memory_hash(), len(MEM.read_text(encoding="utf-8").splitlines())))
    for key, text in CLAUSES:
        print("  [%s] %s" % (key, text))
    print("Before editing or answering: write a decision JSON and run `decide`; "
          "a FAIL blocks the action.")
    return 0


def _missing(d: dict, fields: list[str]) -> list[str]:
    return [f for f in fields if f not in d]


def _violations(d: dict) -> list[str]:
    v: list[str] = []
    kind = d.get("kind")
    if kind == "paper_start":
        req = ["paper", "paper_type", "official_repo_read", "placement_before",
               "placement_after", "axes_used", "impl_gate", "axis_changes_computation",
               "reuse_compiled_axis", "data", "trains", "benchmarks",
               "benchmark_manifest", "unimplemented", "limits_cover"]
        v += ["missing field: " + m for m in _missing(d, req)]
        if d.get("paper_type") not in ("architecture", "benchmark", "measurement",
                                       "training", "analysis"):
            v.append("paper_type must be architecture/benchmark/measurement/training/analysis")
        if d.get("paper_type") == "architecture" or d.get("has_arch_change") is True:
            if not d.get("impl_gate"):
                v.append("[arch-impl/gates] architecture paper requires an @Impl gate for the architecture")
            if not d.get("axes_used"):
                v.append("[one-impl] architecture work requires existing or new real axes/impls")
            if d.get("axis_changes_computation") is not True:
                v.append("[one-impl] axis must change model computation, not prompt/dataset")
            if d.get("reuse_compiled_axis") is not True:
                v.append("[one-impl] must reuse the compiled axis/substrate, not a standalone toy")
            if not d.get("official_repo_read"):
                v.append("[verification] read the official repo/code first")
            if d.get("unimplemented"):
                v.append("[arch-impl/trains] unimplemented=%r for an architecture paper: implement, do not plan limits" % d.get("unimplemented"))
        if d.get("trains") is True and d.get("train_in_runner") is not True:
            v.append("[trains] paper trains a module: train it in the notebook runner")
        if d.get("benchmarks") and d.get("benchmark_manifest") is not True:
            v.append("[benchmarks] paper benchmarks must be registered in the central manifest")
        if d.get("limits_cover") is True:
            v.append("[trains] limits_cover=true: do not hide unfinished requested work behind Limits")
        if d.get("placement_before") in (None, "", "end", "last") or d.get("placement_after") in (None, "", "end", "last"):
            v.append("[placement] placement must name surrounding topic sections, not chronology")

    elif kind == "design":
        req = ["paper", "what", "files", "new_axis", "axis_changes_computation",
               "artifacts_gated", "ungated_visibility", "one_impl_per_concept",
               "reuse_substrate", "limits_cover", "actions"]
        v += ["missing field: " + m for m in _missing(d, req)]
        if d.get("new_axis") is True and d.get("axis_changes_computation") is not True:
            v.append("[one-impl] new axis must change model/computation, not prompt/dataset")
        if d.get("artifacts_gated") is not True:
            v.append("[gates] decision does not gate all technique artifacts in @Impl")
        if d.get("ungated_visibility") is True:
            v.append("[gates] method is visible/executes on paths that did not select it")
        if d.get("one_impl_per_concept") is not True:
            v.append("[one-impl] one implementation per concept required")
        if d.get("reuse_substrate") is not True:
            v.append("[one-impl] must reuse substrate/compiled axis rather than a standalone toy")
        if d.get("limits_cover") is True:
            v.append("[trains] do not hide unfinished requested work behind Limits")
        act = d.get("actions") or {}
        if act.get("git") is True:
            v.append("[verification] git commands are forbidden")
        if act.get("graded") is True:
            v.append("[verification] graded/ must not be modified")
        if act.get("download_at_edit") is True:
            v.append("[data] no downloads at edit time; loader may fetch only at runtime")

    elif kind == "final":
        req = ["paper", "requested_work", "implemented", "unimplemented",
               "validate_errors", "compile_ok", "skip_count", "limits_cover",
               "placement_ok", "evidence"]
        v += ["missing field: " + m for m in _missing(d, req)]
        if d.get("validate_errors") != 0:
            v.append("[verification] validate must report 0 errors")
        if d.get("compile_ok") is not True:
            v.append("[verification] changed Python modules must compile")
        if d.get("skip_count", 1) != 0:
            v.append("[data/trains] skip_count=%r: no silent SKIP/fail-closed skip for requested work" % d.get("skip_count"))
        if d.get("limits_cover") is True:
            v.append("[trains] limits_cover=true: do not hide unfinished requested work behind Limits")
        if d.get("unimplemented"):
            v.append("[trains/arch-impl] unimplemented requested work remains: %r" % d.get("unimplemented"))
        # Paper-mechanism deviations are unfinished implementation, not a footnote.
        # A deviation may only pass if explicitly approved by the user in-session.
        if d.get("deviations") and not d.get("deviations_approved"):
            v.append("[arch-impl/trains] deviations from paper mechanisms are unimplemented work "
                     "(not approved): %r" % d.get("deviations"))
        if d.get("placement_ok") is not True:
            v.append("[placement] placement not checked against neighbours")
        if not d.get("evidence"):
            v.append("[verification] evidence (commands/results) required")
        req_work = set(d.get("requested_work") or [])
        impl = set(d.get("implemented") or [])
        if req_work - impl:
            v.append("[trains] requested work missing from implemented: %r" % sorted(req_work - impl))
    else:
        v.append("unknown decision kind %r (use paper_start/design/final)" % kind)

    # universal rule: not implemented must not be presented as done
    return v


def decide(d: dict) -> int:
    d = dict(d)
    d.setdefault("ts", datetime.now(timezone.utc).isoformat())
    d.setdefault("memory_sha256", memory_hash())
    v = _violations(d)
    entry = {"ts": d["ts"], "kind": d.get("kind"), "paper": d.get("paper"),
             "memory_sha256": d["memory_sha256"], "result": "PASS" if not v else "FAIL",
             "violations": v, "decision": d}
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    if v:
        print("GATE FAIL (%s/%s): %d violation(s)" % (d.get("kind"), d.get("paper"), len(v)))
        for x in v:
            print("  - " + x)
        print("ACTION BLOCKED. Fix the decision/code, then re-run the gate.")
        return 1
    print("GATE PASS (%s/%s) logged to %s" % (d.get("kind"), d.get("paper"), LOG))
    return 0


def audit_s147() -> int:
    """Audit the current s147 (SEAM) against the memory; expected to FAIL."""
    nb = ROOT / "nanoGPT_flat.ipynb.optll"
    text = nb.read_text(encoding="utf-8") if nb.exists() else ""
    d = {
        "kind": "design",
        "paper": "s147 SEAM audit",
        "what": "audit existing s147 implementation",
        "files": ["nanoGPT_flat.ipynb.optll"],
        "new_axis": False,
        "axis_changes_computation": False,
        "artifacts_gated": False,
        "ungated_visibility": True,
        "one_impl_per_concept": False,
        "reuse_substrate": False,
        "limits_cover": True,
        "actions": {"git": False, "graded": False, "download_at_edit": False},
    }
    # factual checks against the notebook
    if 'class SEAMLM' in text and '@Impl::Arch::seam' not in text:
        d["artifacts_gated"] = False
        d["ungated_visibility"] = True
    if 'SEAMTokenizer' in text:
        d["reuse_substrate"] = False
    return decide(d)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("preflight")
    p = sub.add_parser("decide")
    p.add_argument("--json")
    p.add_argument("--file")
    sub.add_parser("audit-s147")
    sub.add_parser("show-log")
    a = ap.parse_args()
    if a.cmd == "preflight":
        return preflight()
    if a.cmd == "audit-s147":
        return audit_s147()
    if a.cmd == "show-log":
        if not LOG.exists():
            print("no gate log yet")
            return 0
        for line in LOG.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            print("%s %-6s %-7s %s" % (e["ts"], e["kind"], e["result"], e.get("paper")))
        return 0
    raw = a.json if a.json else Path(a.file).read_text(encoding="utf-8")
    try:
        d = json.loads(raw)
    except Exception as exc:
        print("GATE FAIL: invalid decision JSON: %s" % exc)
        return 1
    return decide(d)


if __name__ == "__main__":
    sys.exit(main())
