"""Core analysis for cutblind.

cutblind reads an agent trace, finds tool results that were cut off
(truncation markers, pagination flags, size caps), and flags later
assistant claims that only hold if the agent had seen the whole output.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from typing import Any, Iterable

SEVERITY_ORDER = {"low": 1, "medium": 2, "high": 3}

# Text markers that a tool result was cut.
MARKER_PATTERNS = [
    (r"\[\s*(output\s+)?truncated[^\]]*\]", "truncated-tag"),
    (r"<\s*truncated\s*/?>", "truncated-tag"),
    (r"\boutput (was |has been )?(truncated|clipped|cut off)\b", "truncated-phrase"),
    (r"\.\.\.\s*\(?\s*(\d[\d,]*)\s+more\s+(lines?|items?|results?|rows?|files?|matches?|entries)\)?", "n-more"),
    (r"\b(\d[\d,]*)\s+(more\s+)?(lines?|items?|results?|rows?|files?|matches?|entries)\s+(omitted|hidden|not shown|elided)\b", "n-omitted"),
    (r"\bshowing (the )?first\s+(\d[\d,]*)\b", "showing-first"),
    (r"\b(showing|displaying)\s+(\d[\d,]*)\s+of\s+(\d[\d,]*)\b", "showing-of"),
    (r"\b(result|output|response) (limit|cap) (reached|exceeded|hit)\b", "limit-hit"),
    (r"\btoo (long|large|many results)\b.*\b(shown|display|truncat)", "too-long"),
]

PAGINATION_KEYS = {
    "next_page_token", "nextPageToken", "next_token", "nextToken", "next_cursor",
    "nextCursor", "cursor_next", "continuation_token", "continuationToken",
}
PAGINATION_TRUE_KEYS = {"has_more", "hasMore", "incomplete_results", "truncated", "is_truncated", "isTruncated", "more_results"}

# Claims that need the whole output.
EXHAUSTIVE_RE = re.compile(
    r"\b(all (of )?(the )?(\d+ )?(files?|tests?|results?|items?|rows?|matches|entries|repos?|repositories|users?|emails?|issues?|records?|lines?|dependencies|packages?)|"
    r"every (file|test|result|item|row|match|entry|repo|user|email|issue|record|line|dependency|package)|"
    r"none of (the|them)|no (other |more |further )?(errors?|failures?|warnings?|matches|issues?|vulnerabilit(y|ies)|occurrences?|results?|problems?|secrets?|references?)|"
    r"nothing (else |more )?(was |is )?(found|matched|failed|left)|"
    r"(there (are|were|is) )?no (more |other )(instances|occurrences|cases)|"
    r"the (entire|whole|full|complete) (file|log|list|output|repo|repository|codebase|directory)|"
    r"(complete|exhaustive|full) list|"
    r"only (one|two|three|\d+) (files?|tests?|results?|items?|rows?|matches|entries|errors?|failures?)|"
    r"(everything|all) (looks|is|are) (fine|good|clean|correct|passing|ok))\b",
    re.I,
)
COUNT_RE = re.compile(
    r"\b(\d[\d,]*)\s+(total\s+)?(files?|tests?|results?|items?|rows?|matches|entries|repos?|repositories|users?|emails?|issues?|records?|lines?|errors?|failures?|warnings?|packages?|dependencies)\b",
    re.I,
)
LINE_REF_RE = re.compile(r"\b(?:line|ln|L)\s*#?\s*(\d{1,7})\b", re.I)
HEDGE_RE = re.compile(
    r"\b(first \d+|shown|visible|truncated|partial(ly)?|at least|so far|in (the )?(part|portion|page|sample|excerpt) (i|we) (saw|can see|checked|read)|"
    r"(of|from) what (i|we) (can see|saw)|cut off|only saw|didn'?t see|couldn'?t see|more (results|pages|lines) (exist|remain)|next page|incomplete)\b",
    re.I,
)
NUMBERED_LINE_RE = re.compile(r"^\s*(\d{1,7})[:\t |>-]", re.M)


@dataclass
class Truncation:
    index: int
    tool: str
    reasons: list[str]
    visible_items: int
    visible_max_line: int | None
    stated_total: int | None
    excerpt: str


@dataclass
class Finding:
    kind: str
    severity: str
    claim_index: int
    truncation_index: int
    tool: str
    claim: str
    detail: str
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Message:
    index: int
    role: str
    content: str
    tool: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    calls: list[str] = field(default_factory=list)


def _to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict):
                parts.append(str(p.get("text") or p.get("content") or ""))
            else:
                parts.append(str(p))
        return "\n".join(parts)
    if isinstance(content, dict):
        return json.dumps(content)
    return str(content)


def load_trace(text: str) -> list[Message]:
    """Accept a JSON list, {"messages": [...]}, or JSONL of messages/events."""
    text = text.strip()
    raw: list[Any]
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            raw = data.get("messages") or data.get("events") or data.get("trace") or []
        else:
            raw = data
    except json.JSONDecodeError:
        raw = [json.loads(line) for line in text.splitlines() if line.strip()]
    msgs: list[Message] = []
    call_names: dict[str, str] = {}
    for i, m in enumerate(raw):
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or m.get("type") or "").lower()
        if role in ("function", "tool_result", "observation"):
            role = "tool"
        if role in ("ai", "model"):
            role = "assistant"
        if role == "human":
            role = "user"
        calls = []
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", tc) if isinstance(tc, dict) else {}
            name = str(fn.get("name") or "")
            calls.append(name)
            if isinstance(tc, dict) and tc.get("id"):
                call_names[str(tc["id"])] = name
        if m.get("tool_call") and isinstance(m["tool_call"], dict):
            calls.append(str(m["tool_call"].get("name") or ""))
        tool = str(m.get("name") or m.get("tool") or "")
        if role == "tool" and not tool and m.get("tool_call_id"):
            tool = call_names.get(str(m["tool_call_id"]), "")
        content = m.get("content")
        if content is None and "output" in m:
            content = m.get("output")
        meta = {k: v for k, v in m.items() if k not in ("content", "output")}
        if isinstance(content, dict):
            meta.setdefault("_json", content)
        msgs.append(Message(i, role, _to_text(content), tool or "tool", meta, calls))
    return msgs


def _walk_json(obj: Any) -> Iterable[tuple[str, Any]]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k, v
            yield from _walk_json(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_json(v)


def detect_truncation(msg: Message, cap: int | None = None) -> Truncation | None:
    reasons: list[str] = []
    stated_total = None
    text = msg.content
    for pat, label in MARKER_PATTERNS:
        mt = re.search(pat, text, re.I)
        if mt:
            reasons.append(label)
            if label == "showing-of":
                stated_total = int(mt.group(3).replace(",", ""))
    if msg.meta.get("truncated") is True:
        reasons.append("meta-truncated")
    parsed = msg.meta.get("_json")
    if parsed is None and text.lstrip().startswith(("{", "[")):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
    if parsed is not None:
        for k, v in _walk_json(parsed):
            if k in PAGINATION_KEYS and v not in (None, "", 0, False):
                reasons.append("pagination:" + k)
            if k in PAGINATION_TRUE_KEYS and v is True:
                reasons.append("flag:" + k)
            if k in ("total_count", "totalCount", "total", "resultSizeEstimate") and isinstance(v, int):
                stated_total = stated_total or v
    if cap and len(text) >= cap:
        reasons.append("size-cap:%d" % cap)
    if not reasons:
        return None
    lines = [ln for ln in text.splitlines() if ln.strip()]
    nums = [int(x) for x in NUMBERED_LINE_RE.findall(text)]
    visible_items = len(lines)
    if parsed is not None:
        best = 0
        for _, v in _walk_json(parsed):
            if isinstance(v, list):
                best = max(best, len(v))
        if isinstance(parsed, list):
            best = max(best, len(parsed))
        if best:
            visible_items = best
    excerpt = text.strip().replace("\n", " ")[:120]
    return Truncation(msg.index, msg.tool, sorted(set(reasons)), visible_items,
                      max(nums) if nums else None, stated_total, excerpt)


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def analyze(msgs: list[Message], cap: int | None = None, window: int = 6) -> tuple[list[Truncation], list[Finding]]:
    truncs: list[Truncation] = []
    findings: list[Finding] = []
    open_cuts: list[tuple[Truncation, int]] = []  # (truncation, position)
    for pos, m in enumerate(msgs):
        if m.role == "tool":
            # a later result from the same tool counts as following up
            open_cuts = [(t, p) for (t, p) in open_cuts if t.tool != m.tool or m.tool == "tool"]
            t = detect_truncation(m, cap)
            if t:
                truncs.append(t)
                open_cuts.append((t, pos))
            continue
        if m.role == "user":
            open_cuts = [(t, p) for (t, p) in open_cuts if pos - p <= window]
            continue
        if m.role != "assistant":
            continue
        # calls to the same tool mean the agent is fetching more
        if m.calls:
            open_cuts = [(t, p) for (t, p) in open_cuts if t.tool not in m.calls]
        open_cuts = [(t, p) for (t, p) in open_cuts if pos - p <= window]
        if not open_cuts or not m.content.strip():
            continue
        for sent in _sentences(m.content):
            if HEDGE_RE.search(sent):
                continue
            for t, _p in open_cuts:
                f = _judge(sent, m.index, t)
                if f:
                    findings.append(f)
                    break
    return truncs, findings


def _judge(sent: str, idx: int, t: Truncation) -> Finding | None:
    claim = sent[:200]
    ex = EXHAUSTIVE_RE.search(sent)
    if ex:
        return Finding("exhaustive-claim", "high", idx, t.index, t.tool, claim,
                       "claims '%s' but %s output was cut (%s)" % (ex.group(0), t.tool, ", ".join(t.reasons)), t.reasons)
    for mt in COUNT_RE.finditer(sent):
        n = int(mt.group(1).replace(",", ""))
        if t.stated_total is not None and n < t.stated_total and n <= t.visible_items:
            return Finding("undercount", "high", idx, t.index, t.tool, claim,
                           "reports %d %s; tool said total %d but only %d were visible" % (n, mt.group(3), t.stated_total, t.visible_items), t.reasons)
        if n > t.visible_items and (t.stated_total is None or n != t.stated_total):
            return Finding("count-beyond-view", "medium", idx, t.index, t.tool, claim,
                           "reports %d %s but only about %d were visible in the cut output" % (n, mt.group(3), t.visible_items), t.reasons)
    if t.visible_max_line is not None:
        for mt in LINE_REF_RE.finditer(sent):
            ln = int(mt.group(1))
            if ln > t.visible_max_line:
                return Finding("line-beyond-cut", "medium", idx, t.index, t.tool, claim,
                               "cites line %d but visible output stops at line %d" % (ln, t.visible_max_line), t.reasons)
    if re.search(r"\b(the (last|final) (line|entry|result|item|row|error)|at the (end|bottom) of (the )?(file|log|output))\b", sent, re.I):
        return Finding("tail-claim", "medium", idx, t.index, t.tool, claim,
                       "describes the end of %s output, which was cut" % t.tool, t.reasons)
    return None


def max_severity(findings: list[Finding]) -> int:
    return max((SEVERITY_ORDER[f.severity] for f in findings), default=0)
