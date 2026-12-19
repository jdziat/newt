#!/usr/bin/env python3
"""Public-repository hygiene and CI security checker for Newt.

Runs in CI on every push and pull request to block:
  1. Accidentally committed secrets, tokens, private keys, or .env files.
  2. Private LAN/ring IP addresses, hardcoded local user home paths, or
     internal deployment references.
  3. Unsafe GitHub Actions workflow patterns (pull_request_target, unpinned
     third-party actions without a 40-char commit SHA, or checkout steps
     missing persist-credentials: false).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

# Inherited upstream docs / bundled minified assets / upstream unit tests with benign matches
ALLOWLIST_FILES = {
    "scripts/check-public-hygiene.py",
    "tools/rpc/README.md",
    "tools/server/assets/docs.html",
    "docs/build.md",
    "docs/ops.md",
    "docs/backend/snapdragon/linux.md",
    "examples/sycl/update-ops-doc.sh",
    "scripts/create_ops_docs.py",
    "skills/code-review/SKILL.md",
    "tests/deepseek4/data/ppl_text_build_md.txt",
    "tests/test-model-resolution.cpp",
    "tools/server/tests/unit/test_proxy.py",
    "ui/apps/chat/src/lib/utils/url.ts",
    "ui/apps/chat/tests/client/chat-mention-attachments.svelte.test.ts",
    "ui/apps/chat/tests/unit/conversation-title.test.ts",
    "ui/apps/chat/tests/unit/glob-search-children.test.ts",
    "ui/apps/chat/tests/unit/mention-badge.test.ts",
    "ui/apps/chat/tests/unit/tool-calls.test.ts",
    "ui/apps/chat/tests/unit/working-directory.test.ts",
    "ui/lib/huggingface/tests/client.test.ts",
}

# Official documentation / RFC test vectors
ALLOWLIST_SUBSTRINGS = (
    "AKIAIOSFODNN7EXAMPLE",
    "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
    "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
    "192.168.0.0/16",
)

RULES: list[tuple[str, re.Pattern[str]]] = [
    ("private-ipv4-192-168", re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b")),
    ("private-ipv4-10-77", re.compile(r"\b10\.77\.\d{1,3}\.\d{1,3}\b")),
    ("lab-ip-fragment", re.compile(r"(?:\.48\.92|\.57\.101)\b")),
    ("lab-host-or-iface", re.compile(r"(?:\bcontrol box\b|\bwlp\d+s\d+\b|\.ts\.net\b)", re.I)),
    ("private-home-path", re.compile(r"(?:/home/[a-z_][a-z0-9_-]{2,}/|/Users/[a-zA-Z0-9_-]{2,}/)")),
    ("personal-lab-dir", re.compile(r"~/(?:train2|lbopt|p4dev-build|ds4train|ring-bench-ci|r1work|qwen4-ref)\b")),
    ("internal-deploy-ref", re.compile(r"\bdeploy/ansible\b", re.I)),
    ("internal-notes-ref", re.compile(r"(?:\.?superpowers/|docs/ops/|ci/strix_comm_bound|ci/distributed-eval|p7-drill\.py)", re.I)),
    ("internal-project-token", re.compile(r"(?:\bsalamander\b|baron_bernese|hndst_cel|\bzqk7\b)", re.I)),
    ("unwanted-community-model", re.compile(r"(?:\bnsfw\b|wild[-_ ]?krea|moddiadam|hauhaucs|ltx25_uncensored|quiho|moodykrea)", re.I)),
    ("aws-access-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github-token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}\b")),
    ("hf-token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("slack-token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("openai-key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9]{32,}\b")),
    ("gcp-service-account", re.compile(r'"type"\s*:\s*"service_account"')),
    ("private-key-header", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----")),
]

# Allowed placeholder paths in docs/scripts (not real user home directories)
ALLOWED_HOME_PREFIXES = (
    "/home/user/",
    "/home/username/",
    "/home/runner/",
    "/home/ubuntu/",
    "/home/llama/",
    "/home/newt/",
    "/home/data/",
    "/home/models/",
    "/Users/user/",
    "/Users/username/",
    "/Users/runner/",
    "/Users/abc/",
    "/Users/REDACTED/",
)

USES_RE = re.compile(r"^\s*-?\s*uses:\s*([^\s#]+)")
SHA_PIN_RE = re.compile(r"@[0-9a-f]{40}$")


def list_repo_files() -> list[str]:
    out = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "ls-files", "--cached", "--others", "--exclude-standard"],
        text=True,
    )
    return [line for line in out.splitlines() if line]


def audit_workflow(rel: str, text: str) -> list[tuple[str, int, str, str]]:
    issues: list[tuple[str, int, str, str]] = []
    lines = text.splitlines()
    for i, line in enumerate(lines, 1):
        if re.search(r"\bpull_request_target\b", line):
            issues.append((rel, i, "workflow-unsafe-trigger", "pull_request_target"))
        m = USES_RE.match(line)
        if m:
            ref = m.group(1).strip("'\"")
            if not ref.startswith("./") and not SHA_PIN_RE.search(ref):
                issues.append((rel, i, "workflow-unpinned-action", ref))
            if ref.startswith("actions/checkout@"):
                window = "\n".join(lines[i : min(len(lines), i + 8)])
                if "persist-credentials: false" not in window:
                    issues.append((rel, i, "workflow-checkout-persist-creds", ref))
    return issues


def main() -> int:
    files = list_repo_files()
    violations: list[tuple[str, int, str, str]] = []

    for rel in files:
        if re.search(r"(?:^|/)\.env(?:\.|$)", rel) and not rel.endswith(".example"):
            violations.append((rel, 0, "dotenv-file", rel))
        if rel in ALLOWLIST_FILES:
            continue
        fp = REPO_ROOT / rel
        if not fp.is_file():
            continue
        raw = fp.read_bytes()
        if b"\x00" in raw[:8192]:
            continue
        text = raw.decode("utf-8", errors="ignore")
        if rel.startswith(".github/workflows/") and rel.endswith((".yml", ".yaml")):
            violations.extend(audit_workflow(rel, text))
        for lineno, line in enumerate(text.splitlines(), 1):
            if any(sub in line for sub in ALLOWLIST_SUBSTRINGS):
                continue
            for rule_name, pattern in RULES:
                for m in pattern.finditer(line):
                    tok = m.group(0)
                    if rule_name == "private-home-path" and tok in ALLOWED_HOME_PREFIXES:
                        continue
                    violations.append((rel, lineno, rule_name, tok))

    if violations:
        print(f"FAIL: found {len(violations)} public-hygiene violation(s):", file=sys.stderr)
        for rel, lineno, rule_name, token in violations[:100]:
            print(f"  {rel}:{lineno}: [{rule_name}] matched {token!r}", file=sys.stderr)
        if len(violations) > 100:
            print(f"  ... and {len(violations) - 100} more", file=sys.stderr)
        return 1

    print(f"OK: scanned {len(files)} files with 0 public-hygiene or workflow-security violations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
