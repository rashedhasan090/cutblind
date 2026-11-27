# cutblind

Catch AI agents that make claims about tool output they never fully saw.

Agents read tool results through a keyhole. Shell output gets clipped, search APIs return page one with a `nextPageToken`, file readers stop at a line cap, and harnesses insert `[output truncated]`. The agent then says "only two files call it", "all tests passed", or "the bug is on line 218" as if it had read everything. cutblind reads the trace and flags exactly those moments.

## What is novel

Most trace checkers look at what the agent *did*. cutblind looks at the gap between what the agent *saw* and what it *asserted*:

1. **Finds cut tool results**: truncation tags and phrases, "... N more lines", "showing 20 of 312", JSON pagination tokens (`nextPageToken`, `next_cursor`, `has_more: true`, `incomplete_results: true`), `truncated: true` metadata, and an optional `--cap` size limit. It records how many items were visible and any stated total.
2. **Tracks whether the agent followed up**: a later call or result from the same tool closes the cut. A different tool does not.
3. **Judges later assistant sentences** within a window:
   - `exhaustive-claim` (high): "all tests", "no other matches", "only two files", "the entire log"
   - `undercount` (high): reports the visible count when the tool stated a larger total
   - `count-beyond-view` (medium): a count larger than anything visible, with no total to back it
   - `line-beyond-cut` (medium): cites a line number past the last numbered line shown
   - `tail-claim` (medium): describes "the last line" or "the end of the file" of a cut output
4. **Respects hedging**: sentences that say "first 20", "so far", "partial", "output was cut", or "next page" are not flagged.

Offline, stdlib only, Python 3.9+.

## Install

```bash
pip install git+https://github.com/rashedhasan090/cutblind
# or from a checkout
pip install .
```

## Run

```bash
cutblind trace.json                     # text report
cutblind run.jsonl --format md          # markdown table
cutblind trace.json --format json       # machine readable
cutblind trace.json --cap 16000         # treat 16k-char results as clipped
cutblind traces/*.json --fail-on high   # exit 1 for CI
```

Input is an OpenAI-style message list, `{"messages": [...]}`, or JSONL. Tool names come from `name`/`tool` or are resolved through `tool_call_id`.

## Demo

```
$ cutblind examples/trace.json
cutblind examples/trace.json: 3 cut tool result(s), 3 blind claim(s)
  CUT  #2 grep [n-more] visible~3
  CUT  #5 read_file [truncated-phrase, truncated-tag] visible~5
  CUT  #8 list_issues [pagination:next_cursor] visible~2 total=23
  HIGH   exhaustive-claim msg #3 (cut at #2): claims 'Only two files' but grep output was cut (n-more)
         > Only two files call load_config(), app.py and cli.py.
  MEDIUM line-beyond-cut msg #6 (cut at #5): cites line 218 but visible output stops at line 4
         > The call that matters is on line 218 of cli.py.
  HIGH   undercount msg #9 (cut at #8): reports 2 issues; tool said total 23 but only 2 were visible
         > There are 2 issues mentioning it, so the blast radius is small.

$ cutblind examples/clean.json --fail-on low; echo $?
cutblind examples/clean.json: 1 cut tool result(s), 0 blind claim(s)
  CUT  #2 grep [n-more] visible~2
0
```

In the clean trace the agent notices the cut, calls grep again, and only then makes its claim.

## Tests

```bash
python -m unittest discover -s tests
```

## Limits

Claims are matched with patterns, not a language model, so unusual phrasing can slip through and the window (`--window`, default 6 messages) bounds how far a cut is remembered. A follow-up call to the same tool is assumed to fetch the rest; cutblind does not check that it actually did.

## License

MIT
