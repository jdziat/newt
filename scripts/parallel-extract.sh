#!/bin/bash
# Parallel feature extraction across N GPUs
# Usage: ./parallel-extract.sh <model> <data.jsonl> <output_base> <layers> <n_gpu>
set -e

MODEL="$1"
DATA="$2"
OUTPUT_BASE="$3"
LAYERS="$4"
N_GPU="${5:-8}"
CTX="${6:-2048}"
EXTRACT_BIN="./build/bin/eagle3-extract"

if [ -z "$MODEL" ] || [ -z "$DATA" ] || [ -z "$OUTPUT_BASE" ]; then
    echo "Usage: $0 <model.gguf> <data.jsonl> <output_base> <layers> [n_gpu] [ctx]"
    exit 1
fi

TOTAL_LINES=$(wc -l < "$DATA")
CHUNK_SIZE=$(( (TOTAL_LINES + N_GPU - 1) / N_GPU ))

echo "=== Parallel Feature Extraction ==="
echo "  Model: $MODEL"
echo "  Data: $DATA ($TOTAL_LINES samples)"
echo "  Layers: $LAYERS"
echo "  GPUs: $N_GPU"
echo "  Chunk size: ~$CHUNK_SIZE samples per GPU"
echo ""

# 1. Split data into N chunks
mkdir -p /tmp/extract-chunks
rm -f /tmp/extract-chunks/chunk_*
split -l "$CHUNK_SIZE" -d -a 1 "$DATA" /tmp/extract-chunks/chunk_
echo "Split into $(ls /tmp/extract-chunks/chunk_* | wc -l) chunks"

# 2. Create output dirs
mkdir -p "$(dirname "$OUTPUT_BASE")"
for i in $(seq 0 $((N_GPU - 1))); do
    mkdir -p "${OUTPUT_BASE}_parts/gpu${i}"
done

# 3. Launch parallel extractions
PIDS=()
for i in $(seq 0 $((N_GPU - 1))); do
    CHUNK="/tmp/extract-chunks/chunk_${i}"
    if [ ! -f "$CHUNK" ]; then
        echo "GPU $i: no chunk, skipping"
        continue
    fi
    CHUNK_LINES=$(wc -l < "$CHUNK")
    OUT="${OUTPUT_BASE}_parts/gpu${i}/features"
    echo "GPU $i: extracting $CHUNK_LINES samples -> $OUT"

    CUDA_VISIBLE_DEVICES=$i $EXTRACT_BIN \
        --model "$MODEL" \
        --data "$CHUNK" \
        --output "$OUT" \
        --layers "$LAYERS" \
        --ctx-size "$CTX" \
        --n-gpu-layers 99 \
        > "${OUTPUT_BASE}_parts/gpu${i}/extract.log" 2>&1 &
    PIDS+=($!)
done

echo ""
echo "Launched ${#PIDS[@]} extraction processes"
echo "PIDs: ${PIDS[*]}"
echo ""

# 4. Wait for all to complete, monitoring progress
while true; do
    RUNNING=0
    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            RUNNING=$((RUNNING + 1))
        fi
    done
    if [ "$RUNNING" -eq 0 ]; then
        break
    fi

    # Show progress from each GPU
    echo -n "$(date +%H:%M:%S) running=$RUNNING: "
    for i in $(seq 0 $((N_GPU - 1))); do
        LOG="${OUTPUT_BASE}_parts/gpu${i}/extract.log"
        if [ -f "$LOG" ]; then
            # Extract last progress line
            PROG=$(grep -oP '\[\d+/\d+\]' "$LOG" | tail -1)
            if [ -n "$PROG" ]; then
                echo -n "GPU$i=$PROG "
            fi
        fi
    done
    echo ""
    sleep 30
done

echo ""
echo "All extractions complete!"

# 5. Merge features files
echo "Merging features..."
python3 - "$OUTPUT_BASE" "$N_GPU" << 'PYEOF'
import struct, os, sys

output_base = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("OUTPUT_BASE", "")
n_gpu = int(sys.argv[2]) if len(sys.argv) > 2 else int(os.environ.get("N_GPU", "8"))

parts_dir = f"{output_base}_parts"
out_features = output_base
out_tokens = f"{output_base}.tokens"

# Read headers from all parts
headers = []
for i in range(n_gpu):
    feat_path = f"{parts_dir}/gpu{i}/features"
    tok_path = f"{parts_dir}/gpu{i}/features.tokens"
    if not os.path.exists(feat_path):
        continue

    with open(feat_path, "rb") as f:
        magic = struct.unpack("I", f.read(4))[0]
        version = struct.unpack("I", f.read(4))[0]
        n_embd = struct.unpack("I", f.read(4))[0]
        n_layers = struct.unpack("I", f.read(4))[0]
        layer_indices = [struct.unpack("i", f.read(4))[0] for _ in range(n_layers)]
        n_tokens = struct.unpack("Q", f.read(8))[0]

    headers.append({
        "gpu": i, "magic": magic, "version": version, "n_embd": n_embd,
        "n_layers": n_layers, "layers": layer_indices, "n_tokens": n_tokens,
        "feat_path": feat_path, "tok_path": tok_path,
    })
    print(f"  GPU {i}: {n_tokens:,} tokens")

if not headers:
    print("ERROR: no feature files found!")
    sys.exit(1)

total_tokens = sum(h["n_tokens"] for h in headers)
ref = headers[0]
print(f"Total: {total_tokens:,} tokens, n_embd={ref['n_embd']}, n_layers={ref['n_layers']}, layers={ref['layers']}")

# Write merged features file
header_size = 16 + ref["n_layers"] * 4 + 8
feat_dim = ref["n_embd"] * ref["n_layers"]
bytes_per_token = feat_dim * 4

with open(out_features, "wb") as fout:
    # Write header
    fout.write(struct.pack("I", ref["magic"]))
    fout.write(struct.pack("I", ref["version"]))
    fout.write(struct.pack("I", ref["n_embd"]))
    fout.write(struct.pack("I", ref["n_layers"]))
    for li in ref["layers"]:
        fout.write(struct.pack("i", li))
    fout.write(struct.pack("Q", total_tokens))

    # Append feature data from each part
    for h in headers:
        part_header_size = 16 + h["n_layers"] * 4 + 8
        data_size = h["n_tokens"] * bytes_per_token
        with open(h["feat_path"], "rb") as fin:
            fin.seek(part_header_size)  # skip header
            remaining = data_size
            while remaining > 0:
                chunk = fin.read(min(remaining, 64 * 1024 * 1024))  # 64MB chunks
                if not chunk:
                    break
                fout.write(chunk)
                remaining -= len(chunk)
        print(f"  Merged GPU {h['gpu']}: {h['n_tokens']:,} tokens ({data_size / 1e9:.1f} GB)")
        # Delete part after merging to save disk space
        os.remove(h["feat_path"])
        print(f"  Deleted {h['feat_path']} to free space")

# Write merged tokens file
with open(out_tokens, "wb") as fout:
    # tokens file format: uint64 count + int32[] tokens
    fout.write(struct.pack("Q", total_tokens))
    for h in headers:
        with open(h["tok_path"], "rb") as fin:
            count = struct.unpack("Q", fin.read(8))[0]
            remaining = count * 4
            while remaining > 0:
                chunk = fin.read(min(remaining, 64 * 1024 * 1024))
                if not chunk:
                    break
                fout.write(chunk)
                remaining -= len(chunk)

print(f"\nMerged: {out_features} ({os.path.getsize(out_features) / 1e9:.1f} GB)")
print(f"Merged: {out_tokens} ({os.path.getsize(out_tokens) / 1e6:.1f} MB)")
PYEOF

echo "Done!"
