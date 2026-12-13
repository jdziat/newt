#!/usr/bin/env python3
"""Evaluate vulnerability detection models on test set.

Tests each model via OpenAI-compatible API and compares predictions
against ground truth. Outputs accuracy metrics to CSV and Google Sheet.

Usage:
  python3 eval-vuln-models.py --test-file ~/training-data/test-contextualized.jsonl \
      --endpoints "base=http://localhost:8080,unsloth=http://localhost:8081,llama=http://localhost:8082" \
      --max-samples 50
"""
import json, argparse, re, time, sys
from pathlib import Path

def load_test_data(path, max_samples=0):
    data = []
    for line in open(path):
        d = json.loads(line)
        data.append(d)
        if max_samples and len(data) >= max_samples:
            break
    return data

def format_prompt(sample):
    """Format test sample into the same prompt format as training data."""
    lang = sample.get("language", "")
    func = sample.get("function_code", "")
    fname = sample.get("function_name", "")
    fpath = sample.get("file_path", "")
    desc = sample.get("description", "")
    context = sample.get("context", "")

    prompt = f"Analyze the following {lang} function for security vulnerabilities:\n\n"
    if fname:
        prompt += f"**Function: {fname}**\n"
    if fpath:
        prompt += f"**File: {fpath}**\n"
    if func:
        prompt += f"\n```{lang}\n{func}\n```\n"
    if desc:
        prompt += f"\n**Advisory:** {desc}\n"
    if context:
        prompt += f"\n**Context:** {context}\n"
    return prompt

def query_model(endpoint, prompt, system_prompt, max_tokens=2048, temperature=0):
    """Query model via OpenAI-compatible API."""
    import urllib.request
    url = f"{endpoint}/v1/chat/completions"
    payload = json.dumps({
        "model": "test",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ],
        "max_tokens": max_tokens,
        "temperature": temperature
    }).encode()

    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
            return data["choices"][0]["message"]["content"]
    except Exception as e:
        return f"ERROR: {e}"

def parse_answer(response):
    """Extract structured answer from model response."""
    result = {
        "vulnerable": None,
        "cwe": [],
        "severity": None,
    }

    # Try to find <answer> block
    if "<answer>" in response:
        answer = response.split("<answer>")[1].split("</answer>")[0] if "</answer>" in response else response.split("<answer>")[1]
    else:
        answer = response

    # Vulnerability detected
    vuln_match = re.search(r"Vulnerability Detected[:\s]*(Yes|No)", answer, re.IGNORECASE)
    if vuln_match:
        result["vulnerable"] = vuln_match.group(1).lower() == "yes"

    # CWE
    cwe_matches = re.findall(r"CWE-(\d+)", answer)
    result["cwe"] = [f"CWE-{c}" for c in cwe_matches]

    # Severity
    sev_match = re.search(r"Severity[:\s]*(critical|high|medium|low|none)", answer, re.IGNORECASE)
    if sev_match:
        result["severity"] = sev_match.group(1).lower()

    return result

def evaluate(test_data, endpoint, name, system_prompt):
    """Run evaluation on one model."""
    results = {
        "name": name,
        "total": 0,
        "vuln_correct": 0,
        "vuln_total": 0,
        "cwe_correct": 0,
        "cwe_total": 0,
        "sev_correct": 0,
        "sev_total": 0,
        "errors": 0,
        "avg_time": 0,
    }

    times = []
    for i, sample in enumerate(test_data):
        prompt = format_prompt(sample)
        t0 = time.time()
        response = query_model(endpoint, prompt, system_prompt)
        elapsed = time.time() - t0
        times.append(elapsed)

        if response.startswith("ERROR"):
            results["errors"] += 1
            continue

        pred = parse_answer(response)
        gt_vuln = sample.get("vulnerable", None)
        gt_cwe = sample.get("cwe", [])
        if isinstance(gt_cwe, str):
            gt_cwe = [gt_cwe]
        gt_sev = sample.get("severity", "").lower()

        results["total"] += 1

        # Vulnerability detection accuracy
        if pred["vulnerable"] is not None and gt_vuln is not None:
            results["vuln_total"] += 1
            if pred["vulnerable"] == gt_vuln:
                results["vuln_correct"] += 1

        # CWE matching (any overlap)
        if pred["cwe"] and gt_cwe:
            results["cwe_total"] += 1
            if any(c in gt_cwe for c in pred["cwe"]):
                results["cwe_correct"] += 1

        # Severity matching
        if pred["severity"] and gt_sev:
            results["sev_total"] += 1
            if pred["severity"] == gt_sev:
                results["sev_correct"] += 1

        if (i + 1) % 10 == 0:
            print(f"  {name}: {i+1}/{len(test_data)} ({results['vuln_correct']}/{results['vuln_total']} vuln acc)", flush=True)

    results["avg_time"] = sum(times) / len(times) if times else 0
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-file", required=True)
    parser.add_argument("--endpoints", required=True, help="name=url,name2=url2,...")
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument("--output", default="eval-results.csv")
    args = parser.parse_args()

    system_prompt = "You are a security researcher analyzing code for vulnerabilities. Analyze the provided function and its context. Think step-by-step about whether this code contains a security vulnerability, then provide your assessment."

    test_data = load_test_data(args.test_file, args.max_samples)
    print(f"Loaded {len(test_data)} test samples")

    endpoints = {}
    for pair in args.endpoints.split(","):
        name, url = pair.split("=", 1)
        endpoints[name] = url

    all_results = []
    for name, url in endpoints.items():
        print(f"\n=== Evaluating: {name} ({url}) ===")
        r = evaluate(test_data, url, name, system_prompt)
        all_results.append(r)

        vuln_acc = r["vuln_correct"] / r["vuln_total"] * 100 if r["vuln_total"] else 0
        cwe_acc = r["cwe_correct"] / r["cwe_total"] * 100 if r["cwe_total"] else 0
        sev_acc = r["sev_correct"] / r["sev_total"] * 100 if r["sev_total"] else 0
        print(f"  Vuln detection: {vuln_acc:.1f}% ({r['vuln_correct']}/{r['vuln_total']})")
        print(f"  CWE matching:   {cwe_acc:.1f}% ({r['cwe_correct']}/{r['cwe_total']})")
        print(f"  Severity:       {sev_acc:.1f}% ({r['sev_correct']}/{r['sev_total']})")
        print(f"  Avg latency:    {r['avg_time']:.1f}s")
        print(f"  Errors:         {r['errors']}")

    # Write CSV
    with open(args.output, "w") as f:
        f.write("Model,Vuln Accuracy %,CWE Match %,Severity Match %,Avg Latency (s),Samples,Errors\n")
        for r in all_results:
            va = r["vuln_correct"] / r["vuln_total"] * 100 if r["vuln_total"] else 0
            ca = r["cwe_correct"] / r["cwe_total"] * 100 if r["cwe_total"] else 0
            sa = r["sev_correct"] / r["sev_total"] * 100 if r["sev_total"] else 0
            f.write(f"{r['name']},{va:.1f},{ca:.1f},{sa:.1f},{r['avg_time']:.1f},{r['total']},{r['errors']}\n")

    print(f"\nResults saved to {args.output}")
    print(json.dumps(all_results, indent=2))

if __name__ == "__main__":
    main()
