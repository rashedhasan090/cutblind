"""Command line entry for cutblind."""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .core import SEVERITY_ORDER, analyze, load_trace, max_severity


def render_text(path, truncs, findings):
    out = ["cutblind %s: %d cut tool result(s), %d blind claim(s)" % (path, len(truncs), len(findings))]
    for t in truncs:
        out.append("  CUT  #%d %s [%s] visible~%d%s" % (t.index, t.tool, ", ".join(t.reasons), t.visible_items,
                   " total=%d" % t.stated_total if t.stated_total is not None else ""))
    for f in findings:
        out.append("  %-6s %s msg #%d (cut at #%d): %s" % (f.severity.upper(), f.kind, f.claim_index, f.truncation_index, f.detail))
        out.append("         > %s" % f.claim)
    return "\n".join(out)


def render_md(path, truncs, findings):
    out = ["# cutblind report for %s" % path, "", "%d cut tool result(s), %d blind claim(s)." % (len(truncs), len(findings)), ""]
    if findings:
        out += ["| severity | kind | claim msg | cut msg | detail |", "|---|---|---|---|---|"]
        for f in findings:
            out.append("| %s | %s | %d | %d | %s |" % (f.severity, f.kind, f.claim_index, f.truncation_index, f.detail.replace("|", "/")))
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cutblind", description="Flag agent claims made from truncated tool output.")
    ap.add_argument("traces", nargs="+", help="trace files (JSON list, {messages: [...]}, or JSONL); - for stdin")
    ap.add_argument("--cap", type=int, default=None, help="treat tool results at or above this many characters as cut")
    ap.add_argument("--window", type=int, default=6, help="messages after a cut that are checked (default 6)")
    ap.add_argument("--format", choices=["text", "json", "md"], default="text")
    ap.add_argument("--fail-on", choices=["low", "medium", "high"], default=None)
    ap.add_argument("--version", action="version", version="cutblind " + __version__)
    a = ap.parse_args(argv)
    worst = 0
    reports = []
    for path in a.traces:
        text = sys.stdin.read() if path == "-" else open(path, encoding="utf-8").read()
        truncs, findings = analyze(load_trace(text), cap=a.cap, window=a.window)
        worst = max(worst, max_severity(findings))
        reports.append((path, truncs, findings))
    if a.format == "json":
        print(json.dumps([{"trace": p, "cuts": [t.__dict__ for t in ts], "findings": [f.to_dict() for f in fs]}
                          for p, ts, fs in reports], indent=2))
    else:
        r = render_md if a.format == "md" else render_text
        print("\n\n".join(r(p, ts, fs) for p, ts, fs in reports))
    if a.fail_on and worst >= SEVERITY_ORDER[a.fail_on]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
