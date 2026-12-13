#!/usr/bin/env python3
"""Split an EA3F feature file into fixed-size shards.

Each shard is a standalone EA3F v2 file with its own header.
Optionally uploads each shard to S3 and deletes the local copy.

Usage:
  python3 shard-existing.py features.file tokens.file --shard-tokens 1000000 \
      [--output-dir ./shards/] [--s3-bucket s3://bucket/prefix/] [--s3-endpoint URL]
"""
import struct, sys, os, argparse, subprocess

EA3F_MAGIC = 0x45413346
HEADER_FMT_PREFIX = '<IIII'  # magic, version, n_embd, n_layers

def read_header(path):
    with open(path, 'rb') as f:
        magic, version, n_embd, n_layers = struct.unpack(HEADER_FMT_PREFIX, f.read(16))
        assert magic == EA3F_MAGIC, f"Bad magic: {hex(magic)}"
        layers = struct.unpack(f'<{n_layers}i', f.read(4 * n_layers))
        n_tokens, = struct.unpack('<Q', f.read(8))
        header_size = 16 + 4 * n_layers + 8
        return n_embd, n_layers, layers, n_tokens, header_size

def write_header(f, n_embd, n_layers, layers, n_tokens):
    f.write(struct.pack('<IIII', EA3F_MAGIC, 2, n_embd, n_layers))
    for l in layers:
        f.write(struct.pack('<i', l))
    f.write(struct.pack('<Q', n_tokens))

def main():
    parser = argparse.ArgumentParser(description='Split EA3F features into shards')
    parser.add_argument('features', help='Path to .features file')
    parser.add_argument('tokens', help='Path to .tokens file')
    parser.add_argument('--shard-tokens', type=int, default=1000000, help='Tokens per shard (default: 1M)')
    parser.add_argument('--output-dir', default='./shards', help='Local output directory')
    parser.add_argument('--s3-bucket', default='', help='S3 bucket prefix (e.g., s3://bucket/shards/)')
    parser.add_argument('--s3-endpoint', default='', help='S3 endpoint URL')
    parser.add_argument('--delete-after-upload', action='store_true', help='Delete local shard after S3 upload')
    parser.add_argument('--manifest', default='', help='Write manifest file listing all shard paths')
    args = parser.parse_args()

    n_embd, n_layers, layers, n_tokens, header_size = read_header(args.features)
    feat_dim = n_embd * n_layers
    bytes_per_token = feat_dim * 4  # float32

    print(f"Input: {n_tokens:,} tokens, n_embd={n_embd}, n_layers={n_layers}, layers={layers}")
    print(f"Bytes per token: {bytes_per_token:,} ({bytes_per_token / 1024:.1f} KB)")

    n_shards = (n_tokens + args.shard_tokens - 1) // args.shard_tokens
    print(f"Splitting into {n_shards} shards of {args.shard_tokens:,} tokens each")

    os.makedirs(args.output_dir, exist_ok=True)

    # Read token file header
    with open(args.tokens, 'rb') as ft:
        tok_header = struct.unpack('<Q', ft.read(8))[0]
        print(f"Token file header: {tok_header:,} tokens")

    manifest_lines = []

    with open(args.features, 'rb') as ff, open(args.tokens, 'rb') as ft:
        ff.seek(header_size)
        ft.seek(8)  # skip token count header

        for shard_idx in range(n_shards):
            start_tok = shard_idx * args.shard_tokens
            shard_n = min(args.shard_tokens, n_tokens - start_tok)

            shard_name = f"shard-{shard_idx:03d}"
            feat_path = os.path.join(args.output_dir, f"{shard_name}.features")
            tok_path = os.path.join(args.output_dir, f"{shard_name}.tokens")

            print(f"  {shard_name}: tokens {start_tok:,}-{start_tok + shard_n - 1:,} ({shard_n:,} tokens, {shard_n * bytes_per_token / (1024**3):.1f} GB)")

            # Write features shard
            with open(feat_path, 'wb') as out:
                write_header(out, n_embd, n_layers, layers, shard_n)
                remaining = shard_n * bytes_per_token
                while remaining > 0:
                    chunk = min(remaining, 64 * 1024 * 1024)
                    data = ff.read(chunk)
                    if not data:
                        break
                    out.write(data)
                    remaining -= len(data)

            # Write tokens shard
            with open(tok_path, 'wb') as out:
                out.write(struct.pack('<Q', shard_n))
                remaining = shard_n * 4  # int32 per token
                while remaining > 0:
                    chunk = min(remaining, 64 * 1024 * 1024)
                    data = ft.read(chunk)
                    if not data:
                        break
                    out.write(data)
                    remaining -= len(data)

            # Upload to S3 if requested
            if args.s3_bucket:
                for local_path in [feat_path, tok_path]:
                    s3_path = args.s3_bucket.rstrip('/') + '/' + os.path.basename(local_path)
                    aws_bin = os.path.expanduser('~/.local/bin/aws')
                    if not os.path.exists(aws_bin):
                        aws_bin = 'aws'
                    cmd = [aws_bin, 's3', 'cp']
                    if args.s3_endpoint:
                        cmd += ['--endpoint-url', args.s3_endpoint]
                    cmd += [local_path, s3_path]
                    print(f"    Uploading {os.path.basename(local_path)} to S3...")
                    subprocess.run(cmd, check=True, capture_output=True)

                if args.delete_after_upload:
                    os.remove(feat_path)
                    os.remove(tok_path)
                    print(f"    Deleted local copies")

                manifest_lines.append(f"{args.s3_bucket.rstrip('/')}/{shard_name}.features")
            else:
                manifest_lines.append(feat_path)

    # Write manifest
    manifest_path = args.manifest or os.path.join(args.output_dir, 'manifest.txt')
    with open(manifest_path, 'w') as f:
        for line in manifest_lines:
            f.write(line + '\n')
    print(f"\nManifest written to {manifest_path} ({len(manifest_lines)} shards)")

if __name__ == '__main__':
    main()
