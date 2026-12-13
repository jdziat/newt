#!/usr/bin/env python3
"""Wrap raw prompts with Gemma-style chat template, write back as TSV.

Input format:  category<TAB>raw_prompt
Output format: category<TAB>templated_prompt   (multi-line prompts joined into a single line, newlines replaced with literal \n that we'll restore in the bash benchmark via printf %b)
"""
import sys

GEMMA_TEMPLATE = "<bos><start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"

def fmt(line):
    if not line.strip() or line.lstrip().startswith("#"):
        return line
    parts = line.rstrip("\n").split("\t", 1)
    if len(parts) != 2:
        return line
    category, prompt = parts
    templated = GEMMA_TEMPLATE.format(prompt=prompt)
    # Bash interpretation: keep literal \n so we can use printf %b later, OR
    # just embed real newlines and use bash heredoc-style read.  Easiest is
    # to produce a single-line representation with literal \n and let the
    # benchmark script use printf "%b" to expand them.
    one_line = templated.replace("\n", r"\n")
    return f"{category}\t{one_line}\n"

if __name__ == "__main__":
    inp = sys.argv[1] if len(sys.argv) > 1 else "scripts/spec-dec-prompts.txt"
    outp = sys.argv[2] if len(sys.argv) > 2 else "scripts/spec-dec-prompts-chat.txt"
    with open(inp) as fin, open(outp, "w") as fout:
        for line in fin:
            fout.write(fmt(line))
    print(f"wrote {outp}")
