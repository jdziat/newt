#!/usr/bin/env python3
"""Task 18B: turn a LLAMA_DSPARK_DEBUG=1 server log (`dspark-dbg P=.. anchor=.. known_lo=.. drafts id:conf ..` lines of an ALWAYS-drafting run, e.g. the Task 16D
log ~/dsv4-16e/dbg16d.log) into a replay trace for tests/deepseek4/dsv4_hybrid_replay.cpp.

Reconstruction: a step at position P with anchor a and drafts d[0..4] committed 1 + n_acc tokens, n_acc = P' - P - 1 where P' is the next step's P (the same request);
the committed tokens are the anchor and d[0 .. n_acc), the next anchor is the bonus token. So the exact greedy token stream of every request is recovered (the prompt
tokens are not in the log: the stream starts at the first anchor; the suffix history therefore lacks the prompt, which makes the offline estimate conservative for prompt-copying workloads).

Output text format, one request per block:
  REQ <name> <prompt_len>
  T <ids...>                    the reconstructed stream (the first anchor, then every committed token and the final bonus)
  S <idx> <id>:<conf> x5        one step: idx = index of the step's anchor in T, the DSpark drafts with sigmoid(confidence)
Usage: dsv4_dbg_to_trace.py LOG OUT [NAMES]   (NAMES: comma list of names by prompt length, e.g. 42=code1,38=code2)
"""
import re
import sys

NAMES = {42: "code1", 38: "code2", 59: "code3", 19: "prose1", 23: "prose2", 30: "chat1", 27: "chat2", 28: "chat3"}


def parse(path):
    steps = []
    for ln in open(path):
        m = re.match(r"dspark-dbg P=(\d+) anchor=(\d+) known_lo=\d+ drafts (.*)", ln)
        if not m:
            continue
        ds = [(int(a), float(b)) for a, b in (x.split(":") for x in m.group(3).split())]
        steps.append((int(m.group(1)), int(m.group(2)), ds))
    return steps


def split_requests(steps):
    reqs, cur = [], []
    for st in steps:
        if cur:
            d = st[0] - cur[-1][0]
            if not (1 <= d <= len(cur[-1][2]) + 1):
                reqs.append(cur)
                cur = []
        cur.append(st)
    if cur:
        reqs.append(cur)
    return reqs


def main():
    steps = parse(sys.argv[1])
    names = dict(NAMES)
    if len(sys.argv) > 3:
        names = {int(a): b for a, b in (x.split("=") for x in sys.argv[3].split(","))}
    reqs = split_requests(steps)
    out = open(sys.argv[2], "w")
    seen = {}
    for r in reqs:
        if len(r) < 8:
            continue
        T, rows = [r[0][1]], []                    # the first anchor
        for i in range(len(r) - 1):                # the last step has an unknown outcome: dropped
            P, a, ds = r[i]
            nacc = r[i + 1][0] - P - 1
            assert 0 <= nacc <= len(ds), "the step committed more than its block: this log is not an always-drafting DSpark-only run"
            rows.append((len(T) - 1, ds))          # T[-1] is this step's anchor
            T.extend(d[0] for d in ds[:nacc])      # the accepted drafts
            T.append(r[i + 1][1])                  # the bonus = the next anchor
        name = names.get(r[0][0], "long%d" % r[0][0])
        seen[name] = seen.get(name, 0) + 1
        out.write("REQ %s.%d %d\n" % (name, seen[name], r[0][0]))
        out.write("T " + " ".join(map(str, T)) + "\n")
        for idx, ds in rows:
            out.write("S %d %s\n" % (idx, " ".join("%d:%.3f" % (t, c) for t, c in ds)))
    out.close()


if __name__ == "__main__":
    main()
