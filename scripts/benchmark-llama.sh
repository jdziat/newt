#!/bin/bash
# Benchmark: Fine-tune Qwen3-4B on vulnerability dataset using Llama
set -e

MODEL="${MODEL:-$HOME/models/Qwen3-4B-Q8_0.gguf}"
DATA_DIR="${DATA_DIR:-$HOME/training-data}"
OUTPUT_DIR="${OUTPUT_DIR:-$HOME/models/vuln-llama-qwen3-4b}"
EPOCHS=3
LR=1e-5
LORA_RANK=16
CTX_LEN=4096
PORT=8095

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SERVER="$SCRIPT_DIR/../build/bin/llama-server"

mkdir -p "$OUTPUT_DIR"

echo "=== Llama Benchmark ==="
echo "Model: $MODEL"
echo "LoRA rank: $LORA_RANK, LR: $LR, epochs: $EPOCHS, ctx: $CTX_LEN"

TOTAL_START=$(date +%s)

# Start server
echo "Starting Llama server..."
"$SERVER" \
    -m "$MODEL" \
    -ngl 99 \
    --port $PORT \
    --ctx-size $CTX_LEN \
    --flash-attn auto \
    > "$OUTPUT_DIR/server.log" 2>&1 &
SERVER_PID=$!

for i in $(seq 1 120); do
    if curl -s http://localhost:$PORT/health > /dev/null 2>&1; then break; fi
    sleep 2
done

if ! curl -s http://localhost:$PORT/health > /dev/null 2>&1; then
    echo "Server failed to start"
    cat "$OUTPUT_DIR/server.log" | tail -20
    kill $SERVER_PID 2>/dev/null
    exit 1
fi
echo "Server ready (PID=$SERVER_PID)"

# Create fine-tuning job via OpenAI-compatible API
TRAIN_START=$(date +%s)
echo "Creating fine-tuning job..."

JOB_RESPONSE=$(curl -s -X POST http://localhost:$PORT/v1/fine-tuning/jobs \
    -H "Content-Type: application/json" \
    -d "{
        \"model\": \"$(basename $MODEL)\",
        \"training_file\": \"$DATA_DIR/train.jsonl\",
        \"validation_file\": \"$DATA_DIR/val.jsonl\",
        \"hyperparameters\": {
            \"n_epochs\": $EPOCHS,
            \"learning_rate_multiplier\": $LR,
            \"lora_rank\": $LORA_RANK
        },
        \"suffix\": \"vuln-benchmark\"
    }")

echo "$JOB_RESPONSE" | python3 -m json.tool 2>/dev/null || echo "$JOB_RESPONSE"

JOB_ID=$(echo "$JOB_RESPONSE" | python3 -c "import sys,json; print(json.load(sys.stdin).get('id',''))" 2>/dev/null)

if [[ -z "$JOB_ID" || "$JOB_ID" == "None" ]]; then
    echo "Failed to create job"
    kill $SERVER_PID 2>/dev/null
    exit 1
fi

echo "Job ID: $JOB_ID"

# Poll job status
while true; do
    STATUS=$(curl -s http://localhost:$PORT/v1/fine-tuning/jobs/$JOB_ID 2>/dev/null)
    STATE=$(echo "$STATUS" | python3 -c "import sys,json; print(json.load(sys.stdin).get('status','unknown'))" 2>/dev/null)

    if [[ "$STATE" == "succeeded" || "$STATE" == "failed" || "$STATE" == "cancelled" ]]; then
        echo ""
        echo "Job $STATE"
        echo "$STATUS" | python3 -m json.tool 2>/dev/null
        break
    fi

    # Get metrics
    METRICS=$(curl -s http://localhost:$PORT/v1/fine-tuning/jobs/$JOB_ID/metrics 2>/dev/null)
    PROGRESS=$(echo "$METRICS" | python3 -c "
import sys, json
try:
    d = json.load(sys.stdin)
    epoch = d.get('current_epoch', 0)
    loss = d.get('train_loss', 0)
    tps = d.get('tokens_per_second', 0)
    print(f'epoch={epoch} loss={loss:.4f} tok/s={tps:.0f}', end='')
except:
    print('...', end='')
" 2>/dev/null)
    printf "\r  %s    " "$PROGRESS"
    sleep 10
done

TRAIN_END=$(date +%s)
TRAIN_TIME=$((TRAIN_END - TRAIN_START))
TOTAL_TIME=$((TRAIN_END - TOTAL_START))

# Get final metrics
FINAL_METRICS=$(curl -s http://localhost:$PORT/v1/fine-tuning/jobs/$JOB_ID/metrics 2>/dev/null)
TRAIN_LOSS=$(echo "$FINAL_METRICS" | python3 -c "import sys,json; print(json.load(sys.stdin).get('train_loss', 'N/A'))" 2>/dev/null)
EVAL_LOSS=$(echo "$FINAL_METRICS" | python3 -c "import sys,json; print(json.load(sys.stdin).get('eval_loss', 'N/A'))" 2>/dev/null)
TOK_SEC=$(echo "$FINAL_METRICS" | python3 -c "import sys,json; print(json.load(sys.stdin).get('tokens_per_second', 0))" 2>/dev/null)

# Save adapter
curl -s -X POST http://localhost:$PORT/v1/fine-tuning/jobs/$JOB_ID/save > /dev/null 2>&1

# Stop server
kill $SERVER_PID 2>/dev/null
wait $SERVER_PID 2>/dev/null

echo ""
echo "=== Llama Results ==="
echo "Training time: ${TRAIN_TIME}s ($((TRAIN_TIME / 60)) min)"
echo "Total time:    ${TOTAL_TIME}s ($((TOTAL_TIME / 60)) min)"
echo "Train loss:    $TRAIN_LOSS"
echo "Eval loss:     $EVAL_LOSS"
echo "Tokens/sec:    $TOK_SEC"
echo "Output:        $OUTPUT_DIR"

# Save benchmark JSON
python3 -c "
import json
results = {
    'framework': 'llama',
    'model': '$MODEL',
    'lora_rank': $LORA_RANK,
    'epochs': $EPOCHS,
    'lr': $LR,
    'batch_size': 'auto',
    'max_seq_len': $CTX_LEN,
    'train_time_s': $TRAIN_TIME,
    'total_time_s': $TOTAL_TIME,
    'train_loss': '$TRAIN_LOSS',
    'eval_loss': '$EVAL_LOSS',
    'tokens_per_sec': '$TOK_SEC',
}
with open('$OUTPUT_DIR/benchmark.json', 'w') as f:
    json.dump(results, f, indent=2)
print(f'Benchmark saved to $OUTPUT_DIR/benchmark.json')
"
