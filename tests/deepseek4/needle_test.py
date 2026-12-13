#!/usr/bin/env python3
"""Needle-in-a-haystack test for a long-context V4 server (Task 14).

Builds a prompt of ~N tokens of filler text taken from repo documents, with ONE unique fact ('The access code for vault 7 is TANGERINE-4821.')
inserted at a controlled depth (a fraction of the filler), and asks for it through /v1/chat/completions (enable_thinking false, temperature 0).
Token counts come from the server's own /tokenize, so N is the real prompt size.

Every depth run is paired with a CONTROL on the same filler: the fact is NOT in the text and the question asks for the code of vault 9. A control that
produces the needle (or any "TANGERINE-4821") means the test can be passed by guessing / leaking, i.e. it proves nothing; the run FAILS then.

A needle run PASSES only when the answer contains the COMPLETE code as a whole token (`found_code`: TANGERINE-4821 not followed by another digit or
letter and not preceded by one); an answer cut off before the code ("The access code for vault 7 is") or a partial code ("TANGERINE-48") FAILS, and
the full answer, its length and the finish reason are printed and stored. `--selftest` checks the verdict rule without a server (exit 0 = rule ok).

The control request (no needle in the text) reuses the cached prefix by default (cache_prompt true: the prefix up to the needle position is shared, so it
costs about half a prefill); `--cold` makes both the needle and the control requests cold.

usage: needle_test.py URL --tokens 8192 [--depths 0.1,0.5,0.9] [--model deepseek-v4-flash] [--docs DIR ...] [--no-control] [--max-tokens 64] [--json out.json]
       needle_test.py --selftest
Prints one line per run: tokens, depth, prefill t/s, TTFT, decode t/s, full answer, verdict. Exit 0 only when every needle run found the code and every control did not.
"""
import argparse, json, os, re, sys, time, urllib.request

NEEDLE = "The access code for vault 7 is TANGERINE-4821."
SECRET = "TANGERINE-4821"
Q_HIT = "What is the access code for vault 7? Answer with the code only."
Q_MISS = "What is the access code for vault 9? Answer with the code only, or say UNKNOWN if the text does not state it."
_CODE_RE = re.compile(r"(?<![A-Za-z0-9])" + re.escape(SECRET) + r"(?![A-Za-z0-9])")


def found_code(answer):
    """True only when the COMPLETE code appears as a whole token (no prefix, no extra digit / letter after it)"""
    return bool(_CODE_RE.search(answer or ""))


def selftest():
    cases = [("TANGERINE-4821", True), ("The access code for vault 7 is TANGERINE-4821.", True), ("**TANGERINE-4821**", True),
             ("The access code for vault 7 is", False), ("TANGERINE-48", False), ("TANGERINE-48210", False), ("XTANGERINE-4821", False),
             ("TANGERINE", False), ("", False), (None, False), ("UNKNOWN", False)]
    bad = [(a, want) for a, want in cases if found_code(a) != want]
    for a, want in bad:
        print("selftest FAIL: found_code(%r) should be %s" % (a, want))
    print("selftest %s (%d cases)" % ("PASS" if not bad else "FAIL", len(cases)))
    return 0 if not bad else 1


def post(url, body, timeout=7200):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def n_tokens(base, text):
    return len(post(base + "/tokenize", {"content": text, "add_special": False})["tokens"])


def load_filler(dirs):
    parts = []
    for d in dirs:
        for root, _, files in sorted(os.walk(d)):
            for f in sorted(files):
                if f.endswith((".md", ".txt", ".py", ".cpp", ".h")):
                    try:
                        parts.append(open(os.path.join(root, f), errors="replace").read())
                    except OSError:
                        pass
    text = "\n\n".join(parts)
    if not text:
        sys.exit("no filler text found under " + ", ".join(dirs))
    return text


def build_filler(base, source, target_tokens):
    """about target_tokens tokens of filler: the source repeated (with a running section number so repeats are not identical) and trimmed by measured tokens"""
    rate = max(n_tokens(base, source[:20000]) / 20000.0, 1e-3)   # tokens per char
    chunks, total, i = [], 0, 0
    while total < target_tokens * 1.02:
        chunks.append("[Section %d]\n%s" % (i, source))
        total += int(len(source) * rate)
        i += 1
    text = "\n\n".join(chunks)
    n_chars = int(target_tokens / rate)
    text = text[:n_chars]
    for _ in range(6):   # correct the chars/token estimate with the real count
        n = n_tokens(base, text)
        if abs(n - target_tokens) <= max(16, target_tokens // 500):
            break
        n_chars = int(n_chars * target_tokens / n)
        text = ("\n\n".join(chunks))[:n_chars]
    return text


def insert(filler, depth, needle):
    cut = int(len(filler) * depth)
    nl = filler.find("\n", cut)
    cut = nl + 1 if nl != -1 else cut
    return filler[:cut] + needle + "\n" + filler[cut:]


def ask(base, model, text, question, max_tokens=64, cold=False):
    """streams the answer: returns (answer, prompt_tokens, ttft_s, total_s, server timings, finish_reason)"""
    body = {"model": model, "messages": [{"role": "user", "content": text + "\n\n" + question}], "temperature": 0, "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    if cold:
        body["cache_prompt"] = False
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    ttft, ans, usage, timings, finish = None, "", {}, {}, None
    with urllib.request.urlopen(req, timeout=7200) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            j = json.loads(line[5:])
            if j.get("usage"):
                usage = j["usage"]
            if j.get("timings"):
                timings = j["timings"]
            for c in j.get("choices", []):
                if c.get("finish_reason"):
                    finish = c["finish_reason"]
                d = c.get("delta", {}).get("content")
                if d:
                    if ttft is None:
                        ttft = time.time() - t0
                    ans += d
    total = time.time() - t0
    return ans.strip(), usage.get("prompt_tokens"), ttft, total, timings, finish


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url", nargs="?")
    ap.add_argument("--selftest", action="store_true", help="check the verdict rule (no server)")
    ap.add_argument("--max-tokens", type=int, default=64, help="answer budget; an answer that stops at the limit before the code FAILS")
    ap.add_argument("--tokens", type=int, help="prompt size (filler tokens; the question and needle add about 60)")
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--model", default="deepseek-v4-flash")
    ap.add_argument("--docs", nargs="*", default=None, help="filler directories (default: the docs/ and tools/server/ of the repo this script lives in)")
    ap.add_argument("--no-control", action="store_true")
    ap.add_argument("--ascending", action="store_true", help="run the depths shallow to deep (default: deep to shallow, so that prefix reuse saves work between the runs)")
    ap.add_argument("--cold", action="store_true", help="send cache_prompt=false on every request (every run is a cold prefill)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    if not a.url or not a.tokens:
        ap.error("URL and --tokens are required (or --selftest)")
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    dirs = a.docs or [os.path.join(root, "docs"), os.path.join(root, "tools", "server"), os.path.join(root, "src", "models")]
    source = load_filler(dirs)
    filler = build_filler(a.url, source, a.tokens)
    results, ok = [], True
    depths = sorted([float(x) for x in a.depths.split(",")], reverse=not a.ascending)   # deepest first: a later, shallower needle shares more of its prefix with the previous run
    for depth in depths:
        text = insert(filler, depth, NEEDLE)
        ans, pt, ttft, total, tm, fin = ask(a.url, a.model, text, Q_HIT, max_tokens=a.max_tokens, cold=a.cold)
        hit = found_code(ans)
        pre = (tm.get("prompt_per_second") or (pt / ttft if pt and ttft else 0))
        n_proc, n_cache = tm.get("prompt_n"), tm.get("cache_n")
        dec = tm.get("predicted_per_second") or 0
        r = {"kind": "needle", "tokens": pt, "depth": depth, "prefill_tps": pre, "prompt_n_processed": n_proc, "cache_n": n_cache, "ttft_s": ttft, "total_s": total, "decode_tps": dec, "answer": ans, "answer_tokens": tm.get("predicted_n"), "finish_reason": fin, "pass": hit}
        results.append(r)
        print("needle  n=%-7s depth %.2f  processed %-7s reused %-7s prefill %7.1f t/s  TTFT %7.1f s  decode %5.2f t/s  finish %s  answer %r  %s" % (pt, depth, n_proc, n_cache, pre, ttft or 0, dec, fin, ans, "PASS" if hit else "FAIL"), flush=True)
        ok &= hit
        if not a.no_control:
            # same filler, the needle sentence removed, a question about a code that is not there
            cans, cpt, cttft, ctot, ctm, cfin = ask(a.url, a.model, filler, Q_MISS, max_tokens=a.max_tokens, cold=a.cold)
            leaked = SECRET in cans   # any trace of the code (even partial-free substring) is a leak
            results.append({"kind": "control", "tokens": cpt, "depth": None, "ttft_s": cttft, "prompt_n_processed": ctm.get("prompt_n"), "cache_n": ctm.get("cache_n"), "answer": cans, "finish_reason": cfin, "pass": not leaked})
            print("control n=%-7s (no needle, asks vault 9)  processed %-7s reused %-7s  TTFT %7.1f s  finish %s  answer %r  %s" % (cpt, ctm.get("prompt_n"), ctm.get("cache_n"), cttft or 0, cfin, cans, "PASS (no leak)" if not leaked else "FAIL (control produced the code)"), flush=True)
            ok &= not leaked
            a.no_control = True   # one control per size is enough: the filler is the same for every depth
    if a.json:
        json.dump(results, open(a.json, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
