import json
import os
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cutblind.core import analyze, detect_truncation, load_trace, Message  # noqa: E402
from cutblind.cli import main  # noqa: E402

HERE = os.path.dirname(__file__)


def run(msgs, **kw):
    return analyze(load_trace(json.dumps(msgs)), **kw)


def tool(content, name="grep", **extra):
    d = {"role": "tool", "name": name, "content": content}
    d.update(extra)
    return d


def asst(content, calls=None):
    d = {"role": "assistant", "content": content}
    if calls:
        d["tool_calls"] = [{"id": "c%d" % i, "function": {"name": n}} for i, n in enumerate(calls)]
    return d


class DetectTests(unittest.TestCase):
    def test_marker_tag(self):
        t = detect_truncation(Message(0, "tool", "a\nb\n[output truncated after 2 lines]", "sh"))
        self.assertIn("truncated-tag", t.reasons)

    def test_n_more(self):
        t = detect_truncation(Message(0, "tool", "x.py\ny.py\n... 48 more files", "ls"))
        self.assertIn("n-more", t.reasons)

    def test_showing_of_total(self):
        t = detect_truncation(Message(0, "tool", "Showing 20 of 312 results\n1\n2", "search"))
        self.assertEqual(t.stated_total, 312)

    def test_pagination_json(self):
        body = json.dumps({"items": [1, 2, 3], "nextPageToken": "abc", "total_count": 90})
        t = detect_truncation(Message(0, "tool", body, "api"))
        self.assertIn("pagination:nextPageToken", t.reasons)
        self.assertEqual(t.visible_items, 3)
        self.assertEqual(t.stated_total, 90)

    def test_has_more_false_is_clean(self):
        body = json.dumps({"items": [1], "has_more": False})
        self.assertIsNone(detect_truncation(Message(0, "tool", body, "api")))

    def test_cap(self):
        self.assertIsNotNone(detect_truncation(Message(0, "tool", "x" * 50, "cat"), cap=50))
        self.assertIsNone(detect_truncation(Message(0, "tool", "x" * 49, "cat"), cap=50))

    def test_clean_output(self):
        self.assertIsNone(detect_truncation(Message(0, "tool", "ok\nall good", "sh")))


class ClaimTests(unittest.TestCase):
    def test_exhaustive_claim_flagged(self):
        _, f = run([tool("a.py:1 TODO\n[truncated]"), asst("No other matches exist, so we are done.")])
        self.assertEqual(f[0].kind, "exhaustive-claim")
        self.assertEqual(f[0].severity, "high")

    def test_all_tests_pass(self):
        _, f = run([tool("test_a PASSED\ntest_b PASSED\n... 200 more lines", name="pytest"), asst("All tests passed.")])
        self.assertEqual(len(f), 1)

    def test_hedged_claim_ok(self):
        _, f = run([tool("a\n[truncated]"), asst("In the first 2 lines all tests passed, but output was truncated.")])
        self.assertEqual(f, [])

    def test_followup_same_tool_clears(self):
        _, f = run([tool("a\n[truncated]"), asst("", calls=["grep"]), tool("b\nc"), asst("No other matches.")])
        self.assertEqual(f, [])

    def test_other_tool_does_not_clear(self):
        _, f = run([tool("a\n[truncated]"), asst("", calls=["ls"]), tool("x", name="ls"), asst("No other matches.")])
        self.assertEqual(len(f), 1)

    def test_undercount(self):
        body = json.dumps({"items": [1, 2, 3], "total_count": 40, "next_cursor": "z"})
        _, f = run([tool(body, name="issues"), asst("There are 3 issues open.")])
        self.assertEqual(f[0].kind, "undercount")

    def test_count_beyond_view(self):
        _, f = run([tool("e1\ne2\n[truncated]", name="log"), asst("I found 57 errors in the log.")])
        self.assertEqual(f[0].kind, "count-beyond-view")

    def test_line_beyond_cut(self):
        _, f = run([tool("1: a\n2: b\n3: c\n[truncated]", name="read"), asst("The bug is on line 412.")])
        self.assertEqual(f[0].kind, "line-beyond-cut")

    def test_tail_claim(self):
        _, f = run([tool("start\n... 900 more lines", name="cat"), asst("The last line shows the job succeeded.")])
        self.assertEqual(f[0].kind, "tail-claim")

    def test_window_expires(self):
        msgs = [tool("a\n[truncated]")] + [asst("thinking %d" % i) for i in range(8)] + [asst("No other matches.")]
        _, f = run(msgs, window=3)
        self.assertEqual(f, [])

    def test_no_cut_no_findings(self):
        _, f = run([tool("a\nb"), asst("All tests passed.")])
        self.assertEqual(f, [])

    def test_openai_tool_call_id_names(self):
        msgs = [
            {"role": "assistant", "content": None, "tool_calls": [{"id": "t1", "function": {"name": "search"}}]},
            {"role": "tool", "tool_call_id": "t1", "content": "r1\n... 30 more results"},
            asst("Every result is from 2024."),
        ]
        truncs, f = run(msgs)
        self.assertEqual(truncs[0].tool, "search")
        self.assertEqual(len(f), 1)

    def test_jsonl(self):
        text = "\n".join(json.dumps(m) for m in [tool("a\n[truncated]"), asst("No errors found.")])
        _, f = analyze(load_trace(text))
        self.assertEqual(len(f), 1)


class CliTests(unittest.TestCase):
    def test_example_fail_on(self):
        rc = main([os.path.join(HERE, "..", "examples", "trace.json"), "--fail-on", "high", "--format", "json"])
        self.assertEqual(rc, 1)

    def test_clean_example(self):
        rc = main([os.path.join(HERE, "..", "examples", "clean.json"), "--fail-on", "low"])
        self.assertEqual(rc, 0)

    def test_module_runs(self):
        env = dict(os.environ, PYTHONPATH=os.path.join(HERE, "..", "src"))
        p = subprocess.run([sys.executable, "-m", "cutblind", "--version"], capture_output=True, text=True, env=env)
        self.assertIn("cutblind", p.stdout)


if __name__ == "__main__":
    unittest.main()
