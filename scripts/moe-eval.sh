#!/usr/bin/env bash
# MoE Pruning Quality Evaluation
#
# Runs a set of prompts against multiple model variants and saves outputs
# for side-by-side comparison.
#
# Usage:
#   ./scripts/moe-eval.sh model-128.gguf model-64.gguf model-32.gguf
#
# Outputs go to /tmp/moe-eval/<model-basename>/<category>-<N>.txt

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROMPTS="${SCRIPT_DIR}/moe-eval-prompts.jsonl"
CLI="${SCRIPT_DIR}/../build/bin/llama-completion"
OUT_DIR="/tmp/moe-eval"
N_PREDICT="${MOE_EVAL_TOKENS:-256}"
N_CTX="${MOE_EVAL_CTX:-2048}"
TEMP="${MOE_EVAL_TEMP:-0.0}"  # deterministic by default

if [ $# -lt 1 ]; then
    echo "Usage: $0 <model1.gguf> [model2.gguf] [model3.gguf] ..."
    echo ""
    echo "Environment variables:"
    echo "  MOE_EVAL_TOKENS=256   Max tokens to generate per prompt"
    echo "  MOE_EVAL_CTX=2048     Context size"
    echo "  MOE_EVAL_TEMP=0.0     Temperature (0 = greedy)"
    echo "  MOE_EVAL_CLI=path     Path to llama-cli binary"
    exit 1
fi

if [ -n "${MOE_EVAL_CLI:-}" ]; then
    CLI="$MOE_EVAL_CLI"
fi

if [ ! -f "$CLI" ]; then
    echo "ERROR: llama-cli not found at $CLI"
    echo "Set MOE_EVAL_CLI=/path/to/llama-cli or build first"
    exit 1
fi

if [ ! -f "$PROMPTS" ]; then
    echo "ERROR: prompts file not found at $PROMPTS"
    exit 1
fi

mkdir -p "$OUT_DIR"

n_prompts=$(wc -l < "$PROMPTS")
echo "Running $n_prompts prompts against $# model(s)"
echo "Output dir: $OUT_DIR"
echo "Tokens: $N_PREDICT, Temp: $TEMP"
echo ""

for model in "$@"; do
    if [ ! -f "$model" ]; then
        echo "WARNING: $model not found, skipping"
        continue
    fi

    basename=$(basename "$model" .gguf)
    model_dir="${OUT_DIR}/${basename}"
    mkdir -p "$model_dir"

    echo "=== $basename ==="

    idx=0
    while IFS= read -r line <&3; do
        category=$(echo "$line" | python3 -c "import sys,json; print(json.load(sys.stdin)['category'])")
        prompt=$(echo "$line" | python3 -c "import sys,json; print(json.load(sys.stdin)['prompt'])")
        outfile="${model_dir}/${category}-${idx}.txt"

        printf "  [%2d/%d] %-15s " "$((idx+1))" "$n_prompts" "$category"

        # Write prompt header
        {
            echo "=== PROMPT ==="
            echo "$prompt"
            echo ""
            echo "=== RESPONSE ==="
        } > "$outfile"

        # Run inference (stdin from /dev/null to prevent reading prompt file)
        start=$(date +%s%N)
        "$CLI" -m "$model" \
            -p "$prompt" \
            -n "$N_PREDICT" \
            -c "$N_CTX" \
            --temp "$TEMP" \
            --no-display-prompt \
            </dev/null 2>/dev/null >> "$outfile" || echo "(inference failed)" >> "$outfile"
        end=$(date +%s%N)
        elapsed_ms=$(( (end - start) / 1000000 ))

        echo "${elapsed_ms}ms → $outfile"
        idx=$((idx + 1))
    done 3< "$PROMPTS"

    echo ""
done

# Generate comparison summary
summary="${OUT_DIR}/comparison.md"
{
    echo "# MoE Pruning Evaluation"
    echo ""
    echo "| Model | Prompts | Avg Time |"
    echo "|-------|---------|----------|"
} > "$summary"

echo "Results saved to $OUT_DIR"
echo "Compare outputs: diff ${OUT_DIR}/<model-a>/ ${OUT_DIR}/<model-b>/"
