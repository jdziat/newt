#!/usr/bin/env python3
"""Prefix-reuse test for the V4 server (Task 14): prefix_cache_followup_equals_cold and its edge cases, against a LIVE server (the 3-node TP group).

Every scenario sends request 1 (a long prompt A), then request 2 (a prompt B that shares a prefix with A), and compares request 2's TOKENS with a COLD run of B on the same
server (cache_prompt=false = the memory is cleared first). The prompts are token lists made from repo text (tokenised by the server) so that the divergence point is exact.

  followup       A = P + S1, B = P + S2 with |P| = --prefix (16384 / 65536 tokens), S1 and S2 different 300-token suffixes: B must reuse (almost) all of P
  inside_blocks  the divergence inside a ratio-4 pool block (P + 1 token) and inside a ratio-128 pool block (P + 65 tokens), P block aligned minus a bit
  early          divergence within the first 100 tokens: a clean full reprocess
  alternate      two different long prompts alternating A B A B: no cross-contamination (every answer equals its cold answer)
  beyond_r       divergence further back than the live rollback R (here the suffix of A is 600 tokens): a checkpoint restore or a clean full reprocess, never garbage
  chat           a conversation: turn 1, then turn 2 = turn 1 + the reply + a new user turn (the live-state path: no checkpoint needed)
  identity       (not in the default list) warm vs cold BIT identity next to the cluster's own run-to-run floor: B cold twice, then A, B warm, A, B warm
                 again; compares the tokens AND the top-N log-probabilities (--n-probs) of every generated position before the first divergence.
                 Verdict: BIT-IDENTICAL (warm == cold in tokens and log-probs), WITHIN-FLOOR (warm diverges from cold no earlier than cold diverges
                 from cold), or FAIL (no reuse, or warm diverges earlier than the cold-vs-cold floor)

`--plain` sends "speculative.n_max": 0 (no draft) so that only the prefix path differs between warm and cold.

usage: prefix_cache_test.py URL [--prefix 16384] [--scenarios followup,inside_blocks,early,alternate,beyond_r,chat,identity] [--plain] [--n-probs 8] [--json out.json]
Prints, per scenario: tokens processed / reused (timings.prompt_n / cache_n), TTFT, tokens identical to cold, verdict. Exit 0 iff every scenario's tokens equal the cold ones
and the reuse scenarios processed no more than the divergence leaves (plus one checkpoint stride).
"""
import argparse, json, math, os, sys, time, urllib.request


def post(url, body, timeout=7200):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def tokenize(base, text):
    return post(base + "/tokenize", {"content": text, "add_special": False})["tokens"]


def filler_tokens(base, n, skip_chars=0, root=None):
    """n tokens of repo text (docs + server sources), starting skip_chars into the corpus so that different calls give different text"""
    root = root or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    parts = []
    for d in (os.path.join(root, "docs"), os.path.join(root, "tools", "server"), os.path.join(root, "src", "models")):
        for r, _, files in sorted(os.walk(d)):
            for f in sorted(files):
                if f.endswith((".md", ".cpp", ".h", ".py")):
                    try:
                        parts.append(open(os.path.join(r, f), errors="replace").read())
                    except OSError:
                        pass
    text = "\n\n".join(parts)
    out, pos = [], skip_chars
    while len(out) < n:
        chunk = text[pos:pos + 40000]
        if not chunk:
            pos = 0
            continue
        out += tokenize(base, chunk)
        pos += 40000
    return out[:n]


OPTS = {}         # extra /completion fields (--plain, --n-probs)
LAST_PROBS = []   # top log-probs of the last complete() call: one {token id: logprob} per generated position


def _probs(res):
    out = []
    for pos in res.get("completion_probabilities") or []:
        out.append({t["id"]: t.get("logprob", t.get("prob")) for t in (pos.get("top_logprobs") or pos.get("top_probs") or [])})
    return out


def complete(base, prompt, cache=True, n_predict=64):
    global LAST_PROBS
    t0 = time.time()
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "cache_prompt": cache, "return_tokens": True, "seed": 1}
    body.update(OPTS)
    res = post(base + "/completion", body)
    wall = time.time() - t0
    tm = res["timings"]
    LAST_PROBS = _probs(res)
    return res["tokens"], tm.get("prompt_n"), tm.get("cache_n"), tm.get("prompt_ms", 0) / 1000.0, wall


def compare_runs(ta, pa, tb, pb):
    """-> (first divergent token index or None, max |logprob diff| over the common top-N ids before it, positions compared, bit-identical tokens AND log-probs)"""
    fd = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), None)
    if fd is None and len(ta) != len(tb):
        fd = min(len(ta), len(tb))
    n = len(ta) if fd is None else fd
    md, mp, bit = 0.0, 0.0, fd is None
    for i in range(min(n, len(pa), len(pb))):
        if set(pa[i]) != set(pb[i]):
            bit = False
        for k in set(pa[i]) & set(pb[i]):
            d = abs(pa[i][k] - pb[i][k])
            md = max(md, d)
            mp = max(mp, abs(math.exp(pa[i][k]) - math.exp(pb[i][k])))
            bit = bit and d == 0.0
    return fd, (md, mp), n, bit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--prefix", type=int, default=16384)
    ap.add_argument("--stride", type=int, default=2048, help="the server's checkpoint stride (LLAMA_DSV4_CKPT_STRIDE): the work a restore may redo")
    ap.add_argument("--scenarios", default="followup,inside_blocks,early,alternate,beyond_r,chat")
    ap.add_argument("--plain", action="store_true", help='send "speculative.n_max": 0 (no draft tokens)')
    ap.add_argument("--n-probs", type=int, default=0, help="request the top-N log-probs of every generated token and compare them too")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    base = a.url
    if a.plain:
        OPTS["speculative.n_max"] = 0
    if a.n_probs:
        OPTS["n_probs"] = a.n_probs
    want = a.scenarios.split(",")
    results, ok = [], True

    def record(name, tok_equal, processed, reused, ttft, cold_ttft, extra="", limit=None):
        nonlocal ok
        good = tok_equal and (limit is None or processed <= limit)
        # NOTE: on the real weights the router has near ties (logit noise floor ~3e-2, Task 13), so a different ubatch shape / cache history can flip a late token of a 64-token
        # greedy answer; the first divergence index is printed (in `extra`) so such a flip can be told from a broken restore (which diverges at token 0 or gives garbage)
        ok &= good
        results.append({"scenario": name, "tokens_identical": tok_equal, "processed": processed, "reused": reused, "ttft_s": ttft, "cold_ttft_s": cold_ttft, "limit": limit, "pass": good})
        print("%-34s identical %-5s processed %-7s reused %-7s TTFT warm %7.1f s  cold %7.1f s  %s %s" % (name, tok_equal, processed, reused, ttft, cold_ttft or 0, extra, "PASS" if good else "FAIL"), flush=True)

    def pair(name, first, second, limit=None):
        complete(base, first)                                             # request 1 (fills the memory / checkpoints)
        got, proc, reused, ttft, _ = complete(base, second)               # request 2: warm
        want_tokens, cproc, creused, cttft, _ = complete(base, second, cache=False)   # the same prompt, cold
        fd = next((i for i, (x, y) in enumerate(zip(got, want_tokens)) if x != y), None)
        record(name, got == want_tokens, proc, reused, ttft, cttft, "(cold processed %s, first divergence token %s of %d)" % (cproc, fd, len(want_tokens)), limit)

    P = a.prefix
    if "followup" in want:
        base_p = filler_tokens(base, P, 0)
        s1, s2 = filler_tokens(base, 300, 500000), filler_tokens(base, 300, 900000)
        # the checkpoint taken at or before |P| leaves at most one stride to redo, plus the new suffix
        pair("followup P=%d" % P, base_p + s1, base_p + s2, limit=300 + a.stride + 64)
    if "inside_blocks" in want:
        base_p = filler_tokens(base, P - 3, 0)
        for extra in (1, 65):   # one token / 65 tokens into the next ratio-4 / ratio-128 pool block
            sa, sb = filler_tokens(base, 200, 500000), filler_tokens(base, 200, 900000)
            pair("pool block +%d" % extra, base_p + sa, base_p + sb, limit=200 + extra + a.stride + 64)
    if "early" in want:
        head = filler_tokens(base, 60, 0)
        pair("diverge at token 60", head + filler_tokens(base, 4000, 500000), head + filler_tokens(base, 4000, 900000), limit=None)
    if "alternate" in want:
        pa = filler_tokens(base, 6000, 0)
        pb = filler_tokens(base, 6000, 1500000)
        cold = {}
        for k, p in (("A", pa), ("B", pb)):
            cold[k] = complete(base, p, cache=False)[0]
        for k, p in (("A", pa), ("B", pb), ("A", pa), ("B", pb)):
            got, proc, reused, ttft, _ = complete(base, p)
            record("alternate %s" % k, got == cold[k], proc, reused, ttft, None)
    if "beyond_r" in want:
        base_p = filler_tokens(base, 3000, 0)
        pair("beyond R (600 token tail)", base_p + filler_tokens(base, 600, 500000), base_p + filler_tokens(base, 600, 900000), limit=600 + a.stride + 64)
    if "chat" in want:
        msgs = [{"role": "user", "content": "Write a short paragraph about tide pools."}]
        def chat(m):
            t0 = time.time()
            r = post(base + "/v1/chat/completions", {"model": "deepseek-v4-flash", "messages": m, "temperature": 0, "max_tokens": 60, "chat_template_kwargs": {"enable_thinking": False}})
            return r["choices"][0]["message"]["content"], r["timings"], time.time() - t0
        c1, t1, _ = chat(msgs)
        m2 = msgs + [{"role": "assistant", "content": c1}, {"role": "user", "content": "Now one sentence on starfish."}]
        c2, t2, wall = chat(m2)
        r = post(base + "/v1/chat/completions", {"model": "deepseek-v4-flash", "messages": m2, "temperature": 0, "max_tokens": 60, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}})
        record("chat turn 2", c2 == r["choices"][0]["message"]["content"], t2.get("prompt_n"), t2.get("cache_n"), t2.get("prompt_ms", 0) / 1000.0, r["timings"].get("prompt_ms", 0) / 1000.0, "", limit=None)
    if "identity" in want:
        base_p = filler_tokens(base, P, 0)
        A, B = base_p + filler_tokens(base, 300, 500000), base_p + filler_tokens(base, 300, 900000)
        runs = {}
        for label, prompt, cache in (("cold1", B, False), ("cold2", B, False), ("fillA", A, False), ("warm1", B, True), ("fillA2", A, True), ("warm2", B, True)):
            toks, proc, reused, ttft, _ = complete(base, prompt, cache=cache)
            runs[label] = (toks, LAST_PROBS, proc, reused, ttft)
            print("identity %-6s processed %-7s reused %-7s prompt time %7.1f s  tokens %d  prob positions %d" % (label, proc, reused, ttft, len(toks), len(LAST_PROBS)), flush=True)
        cmp = {}
        for x, y in (("cold1", "cold2"), ("warm1", "cold1"), ("warm1", "cold2"), ("warm2", "cold1"), ("warm1", "warm2")):
            fd, md, n, bit = cmp[(x, y)] = compare_runs(runs[x][0], runs[x][1], runs[y][0], runs[y][1])
            results.append({"scenario": "identity %s vs %s" % (x, y), "first_divergence": fd, "max_logprob_diff": md[0], "max_prob_diff": md[1], "positions": n, "bit_identical": bit,
                            "processed": [runs[x][2], runs[y][2]], "reused": [runs[x][3], runs[y][3]]})
            print("identity %-6s vs %-6s tokens identical %-5s first divergence %-5s bit-identical (tokens + top-%d logprobs) %-5s max |dlogprob| %.3g |dprob| %.3g over %d positions" %
                  (x, y, fd is None, fd, a.n_probs, bit, md[0], md[1], n), flush=True)
        reuse_ok = all((runs[w][3] or 0) >= P - a.stride - 64 for w in ("warm1", "warm2"))
        n_tok = len(runs["cold1"][0])
        floor = cmp[("cold1", "cold2")][0]
        floor = n_tok if floor is None else floor
        worst_warm = min(n_tok if cmp[k][0] is None else cmp[k][0] for k in (("warm1", "cold1"), ("warm1", "cold2"), ("warm2", "cold1")))
        if not reuse_ok:
            verdict = "FAIL (no prefix reuse)"
        elif all(cmp[k][3] for k in (("warm1", "cold1"), ("warm1", "cold2"), ("warm2", "cold1"))):
            verdict = "BIT-IDENTICAL"
        elif worst_warm >= floor:
            verdict = "WITHIN-FLOOR"
        else:
            verdict = "FAIL (warm diverges earlier than cold-vs-cold)"
        print("identity verdict: %s (reuse %s, earliest warm-vs-cold divergence %s, cold-vs-cold %s, of %d tokens)" % (verdict, reuse_ok, worst_warm, floor, n_tok), flush=True)
        results.append({"scenario": "identity verdict", "verdict": verdict, "pass": not verdict.startswith("FAIL")})
        ok &= not verdict.startswith("FAIL")
    if a.json:
        json.dump(results, open(a.json, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
