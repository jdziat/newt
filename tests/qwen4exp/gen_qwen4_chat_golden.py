"""Render the 20 fixed Qwen4 conversations in tests/fixtures/qwen4-chat/cases.json with the python jinja2 library and write
tests/fixtures/qwen4-chat/<name>.txt. The environment mirrors transformers' apply_chat_template (trim_blocks, lstrip_blocks, tojson without
ASCII escaping, an inert {% generation %} tag, raise_exception). jinja2 is the REFERENCE: test-qwen4-chat-template.cpp checks that the repo's
engine produces the same bytes, and tests/test_qwen4_chat_golden.py checks these files are what jinja2 produces now.

Usage: gen_qwen4_chat_golden.py [--check]   (--check exits 1 when a golden file differs instead of writing it)
"""
import json
import pathlib
import sys

import jinja2
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = pathlib.Path(__file__).resolve().parents[2]
CASES = ROOT / "tests" / "fixtures" / "qwen4-chat" / "cases.json"
TEMPLATE = ROOT / "models" / "templates" / "Qwen-Qwen4-35B-A3B.jinja"


class _Generation(Extension):
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_pass"), [], [], body).set_lineno(lineno)

    def _pass(self, caller):
        return caller()


def render(template: str, variables: dict) -> str:
    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[_Generation, jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env.from_string(template).render(**variables)


def main():
    check = "--check" in sys.argv
    template = TEMPLATE.read_text(encoding="utf-8")
    bad = 0
    for case in json.loads(CASES.read_text(encoding="utf-8")):
        out = render(template, case["vars"])
        path = CASES.with_name(case["name"] + ".txt")
        if check:
            if not path.is_file() or path.read_text(encoding="utf-8") != out:
                print("DIFFERS:", path.name)
                bad += 1
        else:
            path.write_text(out, encoding="utf-8")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
