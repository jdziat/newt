"""
Tests for the diffusion training batches API (Task 4 of the Krea-2 LoRA
training plan). Jobs (Task 6) are not implemented yet -- these tests cover
only the batch resource: create, repeated append, get, list, delete.
"""

import base64
import json
import os
import struct
import zlib
from pathlib import Path

import pytest
from utils import *

server: ServerProcess


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.router()


def _png_b64(width: int, height: int, value: int = 128) -> str:
    """A solid-colour PNG, base64. Copied from test_router_diffusion.py --
    the reference-image / dimension checks are decided from the DECODED
    image, so the bytes must be something the server can actually decode.
    """
    raw = b"".join(b"\x00" + bytes([value, value, value]) * width for _ in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode()


def test_training_batch_create_append_get_delete(tmp_path):
    global server
    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request("POST", "/v1/diffusion/training/batches", data={"name": "style-a"})
    assert r.status_code == 200, r.body
    bid = r.body["id"]
    assert bid

    png = _png_b64(300, 300)
    r = server.make_request(
        "POST",
        f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": png, "caption": "a red apple"}, {"image": png, "caption": "a green apple"}]},
    )
    assert r.status_code == 200, r.body
    assert r.body["count"] == 2
    assert r.body["warnings"] == []

    # Append accumulates across separate requests.
    r = server.make_request(
        "POST",
        f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": png, "caption": "x"}]},
    )
    assert r.status_code == 200, r.body
    assert r.body["count"] == 3

    r = server.make_request("GET", f"/v1/diffusion/training/batches/{bid}")
    assert r.status_code == 200, r.body
    assert r.body["count"] == 3
    assert r.body["ready"] is True
    assert r.body["jobs"] == []
    # One dimension bucket: all three items are 300x300.
    assert r.body["dimensions"] == [{"width": 300, "height": 300, "count": 3}]

    assert (tmp_path / "training" / "batches" / bid / "manifest.jsonl").exists()
    manifest_lines = (tmp_path / "training" / "batches" / bid / "manifest.jsonl").read_text().strip().splitlines()
    assert len(manifest_lines) == 3

    r = server.make_request("GET", "/v1/diffusion/training/batches")
    assert r.status_code == 200, r.body
    ids = [b["id"] for b in r.body["batches"]]
    assert bid in ids

    r = server.make_request("DELETE", f"/v1/diffusion/training/batches/{bid}")
    assert r.status_code == 200, r.body

    r = server.make_request("GET", f"/v1/diffusion/training/batches/{bid}")
    assert r.status_code == 404, r.body
    assert not (tmp_path / "training" / "batches" / bid).exists()


def test_training_batch_survives_restart(tmp_path):
    """A fresh store constructed against the same models_dir loads existing
    batches -- verified here by hitting a second server instance rather than
    literally restarting the process (same effect: a new
    diffusion_train_store is constructed against the on-disk manifests).
    """
    global server
    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request("POST", "/v1/diffusion/training/batches", data={"name": "persisted"})
    bid = r.body["id"]
    png = _png_b64(256, 256)
    server.make_request(
        "POST",
        f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": png, "caption": "a thing"}]},
    )
    server.stop()

    server2 = ServerPreset.router()
    server2.models_dir = str(tmp_path)
    try:
        server2.start()
        r = server2.make_request("GET", f"/v1/diffusion/training/batches/{bid}")
        assert r.status_code == 200, r.body
        assert r.body["count"] == 1
        assert r.body["name"] == "persisted"
    finally:
        server2.stop()


def test_training_batch_create_requires_name(tmp_path):
    global server
    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request("POST", "/v1/diffusion/training/batches", data={})
    assert r.status_code == 400, r.body
    assert "name" in str(r.body).lower()


def test_training_batch_items_on_unknown_batch_is_404(tmp_path):
    global server
    server.models_dir = str(tmp_path)
    server.start()

    png = _png_b64(300, 300)
    r = server.make_request(
        "POST",
        "/v1/diffusion/training/batches/does-not-exist/items",
        data={"items": [{"image": png, "caption": "x"}]},
    )
    assert r.status_code == 404, r.body


def test_training_batch_item_validation(tmp_path):
    global server
    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request("POST", "/v1/diffusion/training/batches", data={"name": "val"})
    bid = r.body["id"]

    # Too-small image: below the 256px short-side minimum.
    small = _png_b64(64, 64)
    r = server.make_request(
        "POST",
        f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": small, "caption": "too small"}]},
    )
    assert r.status_code == 400, r.body
    assert "256" in str(r.body)

    # Undecodable base64 -> 400 naming the item index.
    r = server.make_request(
        "POST",
        f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": "not valid base64!!!", "caption": "x"}]},
    )
    assert r.status_code == 400, r.body
    assert "item 0" in str(r.body)

    # Valid bytes that are not a decodable image -> 400 naming the item index.
    garbage = base64.b64encode(b"not a real image").decode()
    r = server.make_request(
        "POST",
        f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": garbage, "caption": "x"}]},
    )
    assert r.status_code == 400, r.body
    assert "item 0" in str(r.body)

    png = _png_b64(300, 300)

    # 5 references exceeds the 4-reference limit.
    r = server.make_request(
        "POST",
        f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": png, "caption": "x", "references": [png] * 5}]},
    )
    assert r.status_code == 400, r.body
    assert "reference" in str(r.body).lower()

    # Missing caption -> 400 naming "caption".
    r = server.make_request(
        "POST",
        f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": png}]},
    )
    assert r.status_code == 400, r.body
    assert "caption" in str(r.body).lower()

    # A failing item in a multi-item request must not partially append.
    r = server.make_request("GET", f"/v1/diffusion/training/batches/{bid}")
    assert r.body["count"] == 0, "no item in this test should have been accepted"

    # 4 references is fine.
    r = server.make_request(
        "POST",
        f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": png, "caption": "x", "references": [png] * 4}]},
    )
    assert r.status_code == 200, r.body
    assert r.body["count"] == 1

    # An overlong caption is a warning, not a rejection.
    long_caption = "a" * 2001
    r = server.make_request(
        "POST",
        f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": png, "caption": long_caption}]},
    )
    assert r.status_code == 200, r.body
    assert r.body["count"] == 2
    assert len(r.body["warnings"]) == 1
    assert "2000" in r.body["warnings"][0]


def test_training_batch_items_per_request_cap(tmp_path):
    """A single POST .../items call is capped at 64 items regardless of batch
    size, so an unbounded call can't hold an unbounded number of decoded
    images in memory at once (Task 4 review, CRITICAL 1). The cap is checked
    before any item is touched, so garbage image payloads are fine here."""
    global server
    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request("POST", "/v1/diffusion/training/batches", data={"name": "too-many"})
    bid = r.body["id"]

    items = [{"image": "", "caption": "x"} for _ in range(65)]
    r = server.make_request(
        "POST", f"/v1/diffusion/training/batches/{bid}/items", data={"items": items}
    )
    assert r.status_code == 400, r.body
    assert "64" in str(r.body)

    r = server.make_request("GET", f"/v1/diffusion/training/batches/{bid}")
    assert r.body["count"] == 0, "the whole over-cap request must be rejected, nothing partially appended"


def test_training_batch_request_decoded_byte_budget(tmp_path):
    """Even within the 64-item-per-request cap, a handful of near-max-size
    (32 MB decoded) images must not be allowed to pile up unbounded decoded
    memory in one call (Task 4 review, CRITICAL 1). Each image here is a
    solid colour PNG -- its base64 payload is tiny (PNG compresses a flat
    fill to almost nothing) even though it decodes to ~32 MB server-side, so
    this test stays cheap despite exercising the multi-image memory budget."""
    global server
    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request("POST", "/v1/diffusion/training/batches", data={"name": "budget"})
    bid = r.body["id"]

    # 3343x3343x3 = 33,547,987 bytes (~32.0 MB), just under the per-item 32 MB
    # cap. The 96 MB cumulative budget is crossed on the 4th image (3 * ~32
    # MB = ~96 MB is at the edge; the 4th pushes cumulative past it).
    big = _png_b64(3343, 3343)
    r = server.make_request(
        "POST",
        f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": big, "caption": "x"} for _ in range(4)]},
    )
    assert r.status_code == 400, r.body
    assert "item 3" in str(r.body), r.body
    assert "96" in str(r.body), r.body

    r = server.make_request("GET", f"/v1/diffusion/training/batches/{bid}")
    assert r.body["count"] == 0, "the whole over-budget request must be rejected, nothing partially appended"


def test_training_batch_delete_unknown_is_404(tmp_path):
    global server
    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request("DELETE", "/v1/diffusion/training/batches/does-not-exist")
    assert r.status_code == 404, r.body


# ── Preprocessing (Task 5), model-gated ─────────────────────────────────────
#
# `POST /v1/diffusion/training/jobs` with `"dry_run": true` runs preprocessing
# ONLY (Task 6 adds the trainer). It needs the real Krea-2 bundle resident: the
# caches are a VAE encode and a Qwen3-VL text encode, so there is nothing to
# stub. Skipped when the bundle is not on the box.

_KREA2_BUNDLE = Path(
    os.environ.get("LLAMA_KREA2_BUNDLE_DIR", os.path.expanduser("~/models/krea2-turbo/bundle"))
)
_KREA2_MODEL_FILE = "krea2-turbo-q8_0.gguf"
_needs_krea2 = pytest.mark.skipif(
    not (_KREA2_BUNDLE / _KREA2_MODEL_FILE).is_file(),
    reason=f"needs the Krea-2 bundle at {_KREA2_BUNDLE}",
)


@_needs_krea2
def test_training_preprocess_writes_caches(tmp_path):
    """Preprocessing writes one latent + one fused-text file per item, plus the
    empty prompt, at exactly the byte sizes the trainer reads back.

    ONE item deliberately: every encode here is CPU work behind a 14 GB model
    load, and a second item proves nothing the first does not (the per-item loop
    is the same code path). The cross-item width check is still covered -- the
    empty prompt is encoded through the same helper and its width is compared
    against the item's.
    """
    import time

    global server
    for src in sorted(_KREA2_BUNDLE.iterdir()):
        if src.suffix == ".gguf":
            os.symlink(src, tmp_path / src.name)
    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request(
        "POST", "/v1/diffusion/models/load", data={"model": _KREA2_MODEL_FILE}, timeout=900
    )
    assert r.status_code in (200, 202), f"Krea-2 should load: {r.body}"
    deadline = time.time() + 900
    while time.time() < deadline:
        st = server.make_request("GET", "/v1/diffusion/models/status").body
        assert "load_error" not in st, f"Krea-2 failed to load: {st}"
        if st.get("model_loaded") and not st.get("is_loading"):
            break
        time.sleep(2)
    else:
        raise AssertionError("Krea-2 did not finish loading within 900s")

    r = server.make_request(
        "POST", "/v1/diffusion/training/batches",
        data={"name": "preprocess", "defaults": {"resolution": 256}},
    )
    assert r.status_code == 200, r.body
    bid = r.body["id"]

    # 320x256 so the fit has a real crop to make. Its 1.25 ratio is nearer the
    # 288x224 bucket (1.286) than the square, so the cached latent is 36x28,
    # not 32x32 -- see want_latent_bytes below.
    r = server.make_request(
        "POST", f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": _png_b64(320, 256), "caption": "a red apple on a table"}]},
    )
    assert r.status_code == 200, r.body
    assert r.body["count"] == 1

    r = server.make_request(
        "POST", "/v1/diffusion/training/jobs",
        data={"batch": bid, "dry_run": True, "resolution": 256, "seed": 1234},
        timeout=1800,
    )
    assert r.status_code == 200, r.body
    body = r.body

    res = 256
    # The ITEM's bucket, not the square nominal: `latent_elems` in the response
    # is the square bucket alias and is deliberately still
    # that, while the item on disk is the 288x224 bucket it was assigned.
    want_latent_bytes = 16 * (224 // 8) * (288 // 8) * 4
    assert body["resolution"] == res
    assert body["latent_elems"] == 16 * (res // 8) * (res // 8)
    # The FUSED stream's width is the DiT refiner width (2560 on the shipped
    # checkpoints), not the 12-tap stack width -- the trainer reads it from
    # llama_dit_train_text_dim(), and this asserts they agree.
    text_dim = body["text_dim"]
    assert text_dim == 2560, (
        f"the fused stream is [refiner_dim, rows] = [2560, rows] on the shipped "
        f"Krea-2 checkpoints, not the 30720 tap stack or the 6144 model width: {text_dim}"
    )
    # The hash names the model that DID THE ENCODE, which is the resident one --
    # not necessarily the model a job will train (see test_training_job_end_to_end).
    assert body["encode_model_sha256"], "the plan must record the encoding model's hash"
    assert body["encode_model"] == _KREA2_MODEL_FILE, body

    assert len(body["items"]) == 1, body
    it = body["items"][0]
    lat = Path(it["latent"])
    txt = Path(it["text"])
    assert lat.is_file(), f"missing latent cache {lat}"
    assert txt.is_file(), f"missing text cache {txt}"
    assert lat.stat().st_size == want_latent_bytes, (
        f"latent must be 16*(h/8)*(w/8)*4 for its bucket = {want_latent_bytes} "
        f"bytes, got {lat.stat().st_size}"
    )
    assert it["bucket"] == 2, it
    assert body["buckets"][it["bucket"]] == {"w": 288, "h": 224}, body
    assert it["latent_bytes"] == want_latent_bytes, it
    assert plan_buckets_of(body)[it["bucket"]] == {"w": 288, "h": 224}, body
    assert it["text_rows"] > 0
    assert txt.stat().st_size == text_dim * it["text_rows"] * 4, (
        f"text cache must be text_dim*rows*4; got {txt.stat().st_size} for "
        f"{text_dim}x{it['text_rows']}"
    )
    rows_file = txt.with_suffix(".rows")
    assert rows_file.is_file(), f"missing {rows_file}"
    assert int(rows_file.read_text().strip()) == it["text_rows"]

    # The empty prompt is cached the same way (caption dropout + CFG).
    empty = Path(body["empty_text"])
    assert empty.is_file(), f"missing {empty}"
    assert body["empty_rows"] > 0
    assert empty.stat().st_size == text_dim * body["empty_rows"] * 4

    plan = json.loads(Path(body["plan"]).read_text())
    assert plan["latent_encoding"] == "qwen-vae-mean-v2", plan
    assert body["latent_encoding"] == plan["latent_encoding"], body
    assert plan["cache_mode"] == "fused", plan
    assert body["cache_mode"] == "fused", body
    assert plan["resolution"] == res
    assert plan["seed"] == 1234
    assert plan["text_dim"] == text_dim
    assert plan["encode_model_sha256"] == body["encode_model_sha256"]
    assert plan["encode_model"] == body["encode_model"]
    assert len(plan["items"]) == 1
    assert plan["items"][0]["caption"] == "a red apple on a table"
    assert plan["items"][0]["latent"] == "latents/0.bin"
    assert plan["items"][0]["text"] == "text/0.bin"


def plan_buckets_of(body):
    return json.loads(Path(body["plan"]).read_text())["buckets"]


def _job_body(bid, **over):
    body = {
        "batch": bid,
        "output_name": "unit-style",
        "steps": 1,
        "rank": 4,
        "resolution": 256,
        "batch_size": 1,
    }
    body.update(over)
    return body


def _await_terminal(jid, timeout=120):
    """Cancel a job and wait for it to reach a terminal state."""
    import time
    global server
    server.make_request("POST", f"/v1/diffusion/training/jobs/{jid}/cancel")
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = server.make_request("GET", f"/v1/diffusion/training/jobs/{jid}").body
        if body["status"] in ("completed", "failed", "cancelled"):
            return body
        time.sleep(1)
    raise AssertionError(f"job {jid} never reached a terminal state")


def _post_job_when_free(body, timeout=120):
    """POST a job, waiting out the one-job latch of a previous job.

    finish_job_ deliberately releases the GPU LAST, after the job record is
    written, so a job can already read `failed` for a moment while the latch is
    still held. Polling the status is therefore not enough: the condition to
    wait on is the 409 itself."""
    import time
    global server
    deadline = time.time() + timeout
    while True:
        r = server.make_request("POST", "/v1/diffusion/training/jobs", data=body)
        if r.status_code != 409 or time.time() > deadline:
            return r
        time.sleep(0.5)


def test_training_cache_mode_is_validated(tmp_path):
    """`cache_mode` is 'fused' or 'taps' and nothing else, on BOTH the dry-run
    and the real-job path, and it is refused by name before anything else is
    reached. Weight-free: the check runs ahead of the model, because a typo is a
    bad request whether or not a model happens to be resident -- answering
    "no diffusion model is loaded" would send the caller looking in the wrong
    place."""
    global server
    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request("POST", "/v1/diffusion/training/batches", data={"name": "cm"})
    bid = r.body["id"]
    server.make_request(
        "POST", f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": _png_b64(256, 256), "caption": "c"}]},
    )

    # dry run, no model loaded: the cache_mode complaint wins.
    r = server.make_request(
        "POST", "/v1/diffusion/training/jobs",
        data={"batch": bid, "dry_run": True, "cache_mode": "fuzed"},
    )
    assert r.status_code == 400, r.body
    msg = r.body["error"]["message"]
    assert "cache_mode" in msg and "fused" in msg and "taps" in msg, msg

    # real job path, same rule.
    r = server.make_request(
        "POST", "/v1/diffusion/training/jobs", data=_job_body(bid, cache_mode="tap"))
    assert r.status_code == 400, r.body
    msg = r.body["error"]["message"]
    assert "cache_mode" in msg and "fused" in msg and "taps" in msg, msg

    # And the key itself is accepted (not refused as unknown): with a legal
    # value the request gets past validation to the model check.
    r = server.make_request(
        "POST", "/v1/diffusion/training/jobs",
        data={"batch": bid, "dry_run": True, "cache_mode": "taps"},
    )
    assert r.status_code == 400, r.body
    assert "cache_mode" not in r.body["error"]["message"], r.body

    assert server.make_request("GET", "/v1/diffusion/training/jobs").body["jobs"] == []


def test_training_scope_full_is_gated_by_cache_mode_and_backend(tmp_path):
    """`scope: "full"` is refused at the REQUEST, and each refusal names the
    thing that is actually missing.

    Two independent requirements, both knowable before a caption is encoded:

      * cache_mode "taps" -- the text-fusion layers only receive a gradient when
        the refiner is inside the training graph, which is what taps mode is.
      * a CUDA backend -- the text-fusion backward contains an ADD into a
        permuted gradient view that ggml's CPU kernels refuse. The refusal must
        name the BACKEND, not the scope: the request is legitimate, the device
        is what cannot serve it.

    Weight-free. The backend half is asserted through "force_cpu": true, which
    settles the answer without needing to know what hardware this box has -- on
    a CUDA host the un-forced request gets past this gate to the model check,
    and on a CPU-only host it is refused here; the assertion below covers both
    without branching on hardware."""
    global server
    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request("POST", "/v1/diffusion/training/batches", data={"name": "sc"})
    bid = r.body["id"]
    server.make_request(
        "POST", f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": _png_b64(256, 256), "caption": "c"}]},
    )

    # An unknown scope is refused by name, and the message offers both values.
    r = server.make_request("POST", "/v1/diffusion/training/jobs",
                            data=_job_body(bid, scope="sideways"))
    assert r.status_code == 400, r.body
    msg = r.body["error"]["message"]
    assert "scope" in msg and "official" in msg and "full" in msg, msg

    # "full" with the default fused cache: refused for the CACHE MODE.
    r = server.make_request("POST", "/v1/diffusion/training/jobs",
                            data=_job_body(bid, scope="full"))
    assert r.status_code == 400, r.body
    msg = r.body["error"]["message"]
    assert "cache_mode" in msg and "taps" in msg, (
        f"the refusal must name the cache mode it needs: {msg}")

    # "full" + taps + force_cpu: refused for the BACKEND, and the message must
    # say so rather than blaming the scope.
    r = server.make_request(
        "POST", "/v1/diffusion/training/jobs",
        data=_job_body(bid, scope="full", cache_mode="taps", force_cpu=True))
    assert r.status_code == 400, r.body
    msg = r.body["error"]["message"]
    assert "CUDA" in msg, f"the refusal must name the backend it needs: {msg}"
    assert "CPU" in msg, f"the refusal must name the backend it would have got: {msg}"

    # "official" is untouched by any of this: it reaches the model check.
    r = server.make_request("POST", "/v1/diffusion/training/jobs",
                            data=_job_body(bid, scope="official"))
    assert r.status_code == 400, r.body
    assert "scope" not in r.body["error"]["message"], r.body

    # Experimental attention also accepts fused/taps on CPU, then reaches the
    # model check. No text-fusion LoRA backward is needed for this scope.
    for cache_mode in ("fused", "taps"):
        r = server.make_request(
            "POST", "/v1/diffusion/training/jobs",
            data=_job_body(bid, scope="attention", cache_mode=cache_mode, force_cpu=True))
        assert r.status_code == 400, r.body
        msg = r.body["error"]["message"]
        assert "scope" not in msg and "CUDA" not in msg, msg

    assert server.make_request("GET", "/v1/diffusion/training/jobs").body["jobs"] == []


def test_training_job_body_validation(tmp_path):
    """Every field is validated by name before anything is started, so a bad
    request can never be reported as a job that began. Weight-free: none of
    these reach the model."""
    global server
    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request("POST", "/v1/diffusion/training/batches", data={"name": "x"})
    bid = r.body["id"]
    server.make_request(
        "POST", f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": _png_b64(256, 256), "caption": "c"}]},
    )

    # 'batch' is still required.
    r = server.make_request("POST", "/v1/diffusion/training/jobs", data={"output_name": "x"})
    assert r.status_code == 400, r.body
    assert "batch" in r.body["error"]["message"]

    # output_name is required for a real job.
    r = server.make_request("POST", "/v1/diffusion/training/jobs", data={"batch": bid, "steps": 1})
    assert r.status_code == 400, r.body
    assert "output_name" in r.body["error"]["message"], r.body

    # rank out of range -> 400 naming 'rank'.
    r = server.make_request("POST", "/v1/diffusion/training/jobs", data=_job_body(bid, rank=0))
    assert r.status_code == 400, r.body
    assert "rank" in r.body["error"]["message"], r.body

    r = server.make_request("POST", "/v1/diffusion/training/jobs", data=_job_body(bid, rank=999))
    assert r.status_code == 400, r.body
    assert "rank" in r.body["error"]["message"], r.body

    # resolution must be a multiple of 16.
    r = server.make_request("POST", "/v1/diffusion/training/jobs", data=_job_body(bid, resolution=250))
    assert r.status_code == 400, r.body
    msg = r.body["error"]["message"]
    assert "resolution" in msg and "16" in msg, msg

    # neither steps nor epochs.
    body = _job_body(bid)
    del body["steps"]
    r = server.make_request("POST", "/v1/diffusion/training/jobs", data=body)
    assert r.status_code == 400, r.body
    assert "steps" in r.body["error"]["message"], r.body

    # an unknown key is refused by name rather than silently dropped.
    r = server.make_request("POST", "/v1/diffusion/training/jobs", data=_job_body(bid, learning_rat=1e-4))
    assert r.status_code == 400, r.body
    assert "learning_rat" in r.body["error"]["message"], r.body

    # an unknown batch is a 404, the same as everywhere else on this resource.
    r = server.make_request("POST", "/v1/diffusion/training/jobs", data=_job_body("batch_nope"))
    assert r.status_code == 404, r.body

    # nothing above may have created a job.
    r = server.make_request("GET", "/v1/diffusion/training/jobs")
    assert r.status_code == 200, r.body
    assert r.body["jobs"] == [], r.body


def test_training_job_events_unknown_is_404(tmp_path):
    global server
    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request("GET", "/v1/diffusion/training/jobs/job_nope/events")
    assert r.status_code == 404, r.body
    r = server.make_request("GET", "/v1/diffusion/training/jobs/job_nope")
    assert r.status_code == 404, r.body
    r = server.make_request("POST", "/v1/diffusion/training/jobs/job_nope/cancel")
    assert r.status_code == 404, r.body


# ── Exclusivity, via the startup test hook ──────────────────────────────────
#
# LLAMA_TEST_FAKE_TRAINING_JOB=1 registers one job in the TRAINING state
# at startup and claims the GPU for it, with no worker behind it. That is the
# only way to observe the 409 / 503 rules without a 14 GB model and ten
# minutes of CPU training.

_FAKE_JOB_ID = "job_fake_training"


def test_training_job_is_refused_while_another_runs(tmp_path, monkeypatch):
    global server
    monkeypatch.setenv("LLAMA_TEST_FAKE_TRAINING_JOB", "1")
    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request("POST", "/v1/diffusion/training/batches", data={"name": "x"})
    bid = r.body["id"]
    server.make_request(
        "POST", f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": _png_b64(256, 256), "caption": "c"}]},
    )

    r = server.make_request("POST", "/v1/diffusion/training/jobs", data=_job_body(bid))
    assert r.status_code == 409, r.body
    assert _FAKE_JOB_ID in r.body["error"]["message"], r.body

    # The fake job is a real job row, so the read endpoints see it.
    r = server.make_request("GET", f"/v1/diffusion/training/jobs/{_FAKE_JOB_ID}")
    assert r.status_code == 200, r.body
    assert r.body["status"] == "training", r.body


def test_images_are_refused_while_training(tmp_path, monkeypatch):
    """While a job holds the GPU, both image endpoints answer 503 naming it --
    checked BEFORE the resident model, so the refusal is about the job and not
    about whether a model happens to be loaded."""
    global server
    monkeypatch.setenv("LLAMA_TEST_FAKE_TRAINING_JOB", "1")
    server.models_dir = str(tmp_path)
    server.start()

    for path, data in (
        ("/v1/images/generations", {"prompt": "a cat"}),
        ("/v1/images/edits", {"prompt": "a cat", "image": _png_b64(256, 256)}),
    ):
        r = server.make_request("POST", path, data=data)
        assert r.status_code == 503, (path, r.body)
        assert r.body["error"]["code"] == "training_in_progress", (path, r.body)
        assert _FAKE_JOB_ID in r.body["error"]["message"], (path, r.body)


# ── The interlock, in the OTHER direction ───────────────────────────────────
#
# Training and video both own the whole GPU, so the refusal has to run both
# ways. The training->video half above is one hook; this is its mirror.
#
# LLAMA_TEST_FAKE_VIDEO_RENDER=1 latches the process-wide video-activity
# flag at startup with no render behind it, exactly as
# LLAMA_TEST_FAKE_TRAINING_JOB latches the training one. Observing this
# for real would need a loaded video model and a multi-minute render.

_FAKE_RENDER = "video render"


def test_video_model_load_is_refused_while_training(tmp_path, monkeypatch):
    """A training job holds the GPU, so loading a video model -- which allocates
    the VRAM the training memory gate measured as free -- answers 503 naming the
    job, the same shape /v1/videos/generations already answers."""
    global server
    monkeypatch.setenv("LLAMA_TEST_FAKE_TRAINING_JOB", "1")
    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request("POST", "/v1/videos/models/load", data={"model": "anything.gguf"})
    assert r.status_code == 503, r.body
    assert r.body["error"]["code"] == "training_in_progress", r.body
    assert _FAKE_JOB_ID in r.body["error"]["message"], r.body

    # The refusal is about the JOB and not about the model: it is answered
    # before resolution, so a name that does not exist still gets the 503 and
    # not a 404.
    r = server.make_request("POST", "/v1/videos/models/load", data={})
    assert r.status_code == 503, r.body
    assert _FAKE_JOB_ID in r.body["error"]["message"], r.body


def test_training_job_is_refused_while_a_video_renders(tmp_path, monkeypatch):
    """The mirror: a video render holds the GPU, so a training job refuses to
    start with 409 naming what holds it -- both the real job path and the dry
    run, which claims the same latch."""
    global server
    monkeypatch.setenv("LLAMA_TEST_FAKE_VIDEO_RENDER", "1")
    server.models_dir = str(tmp_path)
    server.start()

    bid = _batch_with(tmp_path)

    for body in (_job_body(bid), _job_body(bid, dry_run=True)):
        r = server.make_request("POST", "/v1/diffusion/training/jobs", data=body)
        assert r.status_code == 409, (body, r.body)
        assert r.body["error"]["code"] == "video_in_progress", (body, r.body)
        msg = r.body["error"]["message"]
        assert _FAKE_RENDER in msg, r.body
        # The refusal points at the endpoints that end it.
        assert "/v1/videos/status" in msg and "/v1/videos/cancel" in msg, r.body

    # And the latch is not confused with the training one: no job was created.
    assert server.make_request("GET", "/v1/diffusion/training/jobs").body["jobs"] == []


def test_diffusion_model_load_is_refused_while_training(tmp_path, monkeypatch):
    """The image-side twin of the video hole. `/v1/diffusion/models/load` pulls
    multiple GB into the same VRAM, so it answers the same 503 naming the job --
    before the model name is looked at, so a name that does not exist still gets
    the 503 rather than a 404."""
    global server
    monkeypatch.setenv("LLAMA_TEST_FAKE_TRAINING_JOB", "1")
    server.models_dir = str(tmp_path)
    server.start()

    for data in ({"model": "anything.gguf"}, {}):
        r = server.make_request("POST", "/v1/diffusion/models/load", data=data)
        assert r.status_code == 503, (data, r.body)
        assert r.body["error"]["code"] == "training_in_progress", (data, r.body)
        assert _FAKE_JOB_ID in r.body["error"]["message"], (data, r.body)


# ── THE WINDOW, NOT THE STEADY STATE ────────────────────────────────────────
#
# The tests above drive the refusal with a latch that was already set before the
# request arrived. They cannot see the bug this pair exists to catch: a handler
# that reads the OTHER side's latch at entry and sets its OWN hundreds of lines
# later leaves an interval in which both sides read "free" and both proceed.
# Green steady-state tests sat happily on top of exactly that.
#
# LLAMA_TEST_VIDEO_LOAD_STALL_MS holds the video device claim open inside
# the load handler, standing in for the seconds a real load spends allocating.
# The claim is taken at handler ENTRY, before the model name is even resolved,
# so this needs no model file: a request that will end in 404 still holds the
# device for the stall, which is the whole point -- the claim must precede the
# work, not follow it.

_STALL_MS = 3000


def _post_in_background(path, data):
    """Fire a request on another thread and hand back the thread + a slot for
    its response, so the test body runs DURING the request."""
    import threading

    out = {}

    def run():
        out["r"] = server.make_request("POST", path, data=data)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, out


def test_video_load_holds_the_device_for_its_whole_duration(tmp_path, monkeypatch):
    """While a video model load is IN FLIGHT -- not merely queued, and with no
    render running -- the device reads busy and a training job is refused.

    This is the window blocker 1 was about. Before the fix the claim was set
    after the load began, so a training POST landing in between saw a clear
    latch and started on top of the allocation."""
    import time

    global server
    monkeypatch.setenv("LLAMA_TEST_VIDEO_LOAD_STALL_MS", str(_STALL_MS))
    server.models_dir = str(tmp_path)
    server.start()

    bid = _batch_with(tmp_path)

    # Nothing is running yet: the device is free and training is not refused
    # for a video reason.
    st = server.make_request("GET", "/v1/videos/status")
    assert st.status_code == 200, st.body
    assert st.body["device_busy"] is False, st.body
    assert st.body["device_busy_with"] is None, st.body

    t, out = _post_in_background("/v1/videos/models/load", {"model": "nonexistent.gguf"})
    time.sleep(0.75)  # inside the stall, well clear of both edges

    try:
        # The device is claimed even though NO render is running and the load
        # will ultimately 404 -- the claim precedes the work.
        st = server.make_request("GET", "/v1/videos/status")
        assert st.body["device_busy"] is True, st.body
        assert "video model load" in st.body["device_busy_with"], st.body
        assert st.body["is_generating"] is False, st.body

        # ...and a training job cannot start on top of it.
        r = server.make_request("POST", "/v1/diffusion/training/jobs", data=_job_body(bid))
        assert r.status_code == 409, r.body
        assert r.body["error"]["code"] == "video_in_progress", r.body
        assert "video model load" in r.body["error"]["message"], r.body
    finally:
        t.join(timeout=_STALL_MS / 1000 + 20)

    # The claim is released when the handler returns -- including on the 404
    # path, which is the one that never allocated anything.
    assert out["r"].status_code == 404, out["r"].body
    st = server.make_request("GET", "/v1/videos/status")
    assert st.body["device_busy"] is False, st.body
    r = server.make_request("POST", "/v1/diffusion/training/jobs", data=_job_body(bid))
    assert r.status_code != 409, r.body


def test_video_latch_bounds_the_model_name_it_echoes(tmp_path, monkeypatch):
    """The model name goes into PROCESS-WIDE latch state and is echoed back by
    GET /v1/videos/status and by the training 409. On the generation routes it is
    never resolved first, so an arbitrary caller string was being parked in
    shared state and reflected. It is bounded and filtered before it goes in."""
    import time

    global server
    monkeypatch.setenv("LLAMA_TEST_VIDEO_LOAD_STALL_MS", str(_STALL_MS))
    server.models_dir = str(tmp_path)
    server.start()

    # Long, quoted, and carrying a control character -- all three of the things
    # the label must not pass through into shared state.
    nasty = "A" * 4000 + "'\n\"quoted\" \x07bell"

    t, out = _post_in_background("/v1/videos/models/load", {"model": nasty})
    time.sleep(0.75)
    try:
        held = server.make_request("GET", "/v1/videos/status").body["device_busy_with"]
        assert held is not None, held
        # Bounded: nowhere near the 4000 characters that were sent.
        assert len(held) < 200, len(held)
        # Filtered: the only quotes are the two delimiters this label adds.
        assert held.startswith("a video model load on '"), held
        assert held.count("'") == 2, held
        assert '"' not in held and "\\" not in held, held
        assert "\n" not in held and "\x07" not in held, repr(held)
        # Truncation is visible rather than silent.
        assert held.endswith("...'"), held
    finally:
        t.join(timeout=_STALL_MS / 1000 + 20)

    # An empty name yields no quoted pair at all rather than "''".
    assert out["r"].status_code in (400, 404), out["r"].body


def test_video_status_names_whatever_holds_the_device(tmp_path, monkeypatch):
    """The training refusal points the caller at GET /v1/videos/status. That
    endpoint must therefore be able to SEE what was named -- it could not:
    `is_generating` covers a render but not a load, and covered the test hook
    not at all, so the caller was sent somewhere that showed them nothing."""
    global server
    monkeypatch.setenv("LLAMA_TEST_FAKE_VIDEO_RENDER", "1")
    server.models_dir = str(tmp_path)
    server.start()

    st = server.make_request("GET", "/v1/videos/status")
    assert st.status_code == 200, st.body
    assert st.body["device_busy"] is True, st.body

    bid = _batch_with(tmp_path)
    r = server.make_request("POST", "/v1/diffusion/training/jobs", data=_job_body(bid))
    assert r.status_code == 409, r.body

    # The string the refusal names is the string the status endpoint reports,
    # so the caller can reconcile the two rather than guess.
    assert st.body["device_busy_with"] in r.body["error"]["message"], (st.body, r.body)


_KREA2_BASE_GGUF = Path(
    os.environ.get(
        "LLAMA_KREA2_BASE_GGUF",
        os.path.expanduser("~/models/krea2-base/krea2-base-q8_0.gguf"),
    )
)

_KREA2_LORA_PLAIN = Path(
    os.environ.get(
        "LLAMA_KREA2_PLAIN_LORA_GGUF",
        os.path.expanduser("~/models/krea2-loras/krea2-lora-retroanime.gguf"),
    )
)
_needs_krea2_lora = pytest.mark.skipif(
    not (_KREA2_BUNDLE / _KREA2_MODEL_FILE).is_file() or not _KREA2_LORA_PLAIN.is_file(),
    reason=f"needs the Krea-2 bundle at {_KREA2_BUNDLE} and an adapter at {_KREA2_LORA_PLAIN}",
)


def _load_krea2(tmp_path, extra_loras=()):
    """Symlink the bundle into models_dir, start the server, load Krea-2."""
    import time

    global server
    for src in sorted(_KREA2_BUNDLE.iterdir()):
        if src.suffix == ".gguf":
            os.symlink(src, tmp_path / src.name)
    for lora in extra_loras:
        os.symlink(lora, tmp_path / lora.name)
    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request(
        "POST", "/v1/diffusion/models/load", data={"model": _KREA2_MODEL_FILE}, timeout=900
    )
    assert r.status_code in (200, 202), f"Krea-2 should load: {r.body}"
    deadline = time.time() + 900
    while time.time() < deadline:
        st = server.make_request("GET", "/v1/diffusion/models/status").body
        assert "load_error" not in st, f"Krea-2 failed to load: {st}"
        if st.get("model_loaded") and not st.get("is_loading"):
            return server
        time.sleep(2)
    raise AssertionError("Krea-2 did not finish loading within 900s")


def _one_item_batch(res=256):
    r = server.make_request(
        "POST", "/v1/diffusion/training/batches",
        data={"name": "preprocess", "defaults": {"resolution": res}},
    )
    assert r.status_code == 200, r.body
    bid = r.body["id"]
    # NON-SQUARE ON PURPOSE. 320x256 is 1.25, nearer the 288x224 bucket (1.286)
    # than the square, so the cached latent is 36x28 and every caller of this
    # helper that TRAINS is training on a non-square graph. Making it square
    # would hide exactly the regression the per-bucket graphs must not have.
    r = server.make_request(
        "POST", f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": _png_b64(320, 256), "caption": "a red apple on a table"}]},
    )
    assert r.status_code == 200, r.body
    return bid


@_needs_krea2
def test_training_preprocess_taps_mode_caches_the_tap_stack(tmp_path):
    """`cache_mode: "taps"` caches the PRE-fusion 12-layer encoder capture.

    The layout Task 6 codes against: `text/<i>.taps` is
    `taps * tap_dim * rows * 4` bytes = 12 * 2560 * rows * 4, with the stacked
    tap dimension fastest, and `text/<i>.mask` is one F32 per row (all 1.0 --
    the interior-PAD layout is refused in this mode too). plan.json says
    `cache_mode: "taps"` and records the TEXT ENCODER as the encoding model,
    not the checkpoint: the DiT contributed nothing to these rows.
    """
    _load_krea2(tmp_path)
    bid = _one_item_batch()

    r = server.make_request(
        "POST", "/v1/diffusion/training/jobs",
        data={"batch": bid, "dry_run": True, "resolution": 256, "seed": 7, "cache_mode": "taps"},
        timeout=1800,
    )
    assert r.status_code == 200, r.body
    body = r.body

    assert body["cache_mode"] == "taps", body
    assert body["text_taps"] == 12, body
    assert body["text_tap_dim"] == 2560, body
    assert body["text_dim"] == 12 * 2560, (
        f"a taps cache row is the STACKED capture (12 x 2560 = 30720), not the "
        f"2560 refiner width the fused cache holds: {body['text_dim']}"
    )

    it = body["items"][0]
    txt = Path(it["text"])
    assert txt.name == "0.taps", it
    assert txt.stat().st_size == 12 * 2560 * it["text_rows"] * 4, (
        f"taps cache must be 12*2560*rows*4; got {txt.stat().st_size} for {it['text_rows']} rows"
    )
    msk = Path(it["mask"])
    assert msk.is_file(), it
    assert msk.stat().st_size == it["text_rows"] * 4, it
    assert set(struct.unpack(f"<{it['text_rows']}f", msk.read_bytes())) == {1.0}, (
        "the compacted layout has no PAD rows, so every mask entry must be 1.0"
    )

    empty = Path(body["empty_text"])
    assert empty.name == "empty.taps", body
    assert empty.stat().st_size == 12 * 2560 * body["empty_rows"] * 4
    assert Path(body["empty_mask"]).stat().st_size == body["empty_rows"] * 4

    plan = json.loads(Path(body["plan"]).read_text())
    assert plan["cache_mode"] == "taps", plan
    assert plan["text_dim"] == 12 * 2560, plan
    assert plan["text_taps"] == 12 and plan["text_tap_dim"] == 2560, plan
    assert plan["items"][0]["text"] == "text/0.taps", plan
    assert plan["items"][0]["mask"] == "text/0.mask", plan
    assert plan["empty_text"] == "text/empty.taps", plan
    # THE ENCODER, not the checkpoint. Recording the checkpoint here would
    # assert a provenance a taps cache does not have -- and would re-impose the
    # same-checkpoint constraint that taps mode exists to lift.
    assert plan["encode_model"] != _KREA2_MODEL_FILE, plan
    assert "qwen" in plan["encode_model"].lower(), plan
    assert plan["encode_model_sha256"], plan


@_needs_krea2
@pytest.mark.parametrize("cache_mode", ["fused", "taps"])
def test_training_preprocess_refuses_the_padded_prompt_layout(tmp_path, monkeypatch, cache_mode):
    """LLAMA_KREA2_PAD=1 must be REFUSED, not silently cached.

    That flag selects the reference's `[prefix | prompt | PAD... | suffix]`
    template, so the PAD rows land in the MIDDLE of the stream. The fuse itself
    is masked correctly (the mask is materialised and handed through, as
    inference does), but the TRAINER's per-item text mask is a strict suffix
    mask -- `h_mask[r] = (r < src_rows)` -- so it cannot mask an interior PAD
    run, and those rows would be live keys in all 28 blocks. A cache the trainer
    cannot mask correctly must not be written.

    PARAMETRIZED OVER cache_mode BECAUSE THE MASK PROBLEM IS IDENTICAL IN BOTH.
    Taps mode moves fusion into the training graph, which changes nothing here:
    the refiner's token blocks take the same strict suffix bias, so an interior
    PAD run is just as unmaskable there. The two modes share one encode body, so
    this is currently one refusal asserted twice -- which is the point: if that
    body is ever split, this catches the mode that loses the check.
    """
    monkeypatch.setenv("LLAMA_KREA2_PAD", "1")
    _load_krea2(tmp_path)
    bid = _one_item_batch()

    r = server.make_request(
        "POST", "/v1/diffusion/training/jobs",
        data={"batch": bid, "dry_run": True, "resolution": 256, "cache_mode": cache_mode},
        timeout=1800,
    )
    assert r.status_code == 400, r.body
    msg = r.body["error"]["message"]
    assert "LLAMA_KREA2_PAD" in msg, f"the refusal must name the flag: {msg}"

    # And nothing was left behind for a trainer to pick up.
    jobs = Path(tmp_path) / "training" / "jobs"
    for plan in jobs.rglob("plan.json"):
        raise AssertionError(f"a refused preprocess must not write a plan: {plan}")


@_needs_krea2_lora
def test_training_preprocess_refuses_a_merged_lora(tmp_path):
    """A merge-on-load adapter makes the resident weights different from the
    base GGUF, so hashing that file into plan.json would assert a provenance
    nothing downstream can falsify. Refuse, naming the adapter."""
    _load_krea2(tmp_path, extra_loras=(_KREA2_LORA_PLAIN,))
    bid = _one_item_batch()

    r = server.make_request(
        "POST", "/v1/diffusion/lora/load",
        data={"name": _KREA2_LORA_PLAIN.name}, timeout=900,
    )
    assert r.status_code == 200, f"the adapter should merge: {r.body}"

    r = server.make_request(
        "POST", "/v1/diffusion/training/jobs",
        data={"batch": bid, "dry_run": True, "resolution": 256},
        timeout=1800,
    )
    assert r.status_code == 400, r.body
    msg = r.body["error"]["message"]
    assert _KREA2_LORA_PLAIN.name in msg, f"the refusal must name the adapter: {msg}"

    jobs = Path(tmp_path) / "training" / "jobs"
    for plan in jobs.rglob("plan.json"):
        raise AssertionError(f"a refused preprocess must not write a plan: {plan}")


@_needs_krea2
def test_training_job_end_to_end(tmp_path):
    """A real 4-step job on a 2-item batch at 256 px, start to finished GGUF.

    Deliberately tiny: on this box the trainer runs on CPU (`force_cpu`), where
    one 256 px step is ~2 minutes, so 4 steps plus two 15 GB model loads is
    already the whole budget. What it proves is the WIRING -- preprocess ->
    trainer -> per-step SSE -> per-epoch checkpoint -> final GGUF -> registry ->
    the adapter applies to the resident model. The numerics (loss falls, scale 0
    is bitwise identical across all 432 tensors) are Task 3's gated test.
    """
    import time
    import requests as _requests

    global server
    # RESIDENT == TRAINED, and `base_model` names it EXPLICITLY rather than
    # being omitted, so the same-file check is exercised on its accepting side.
    # This test used to train Base while Turbo was resident. That is now refused
    # (see test_training_job_refuses_a_base_model_that_is_not_resident): the
    # fused-text caches are built by the RESIDENT checkpoint's per-checkpoint
    # txtfusion weights, so a cross-checkpoint job trains against one
    # conditioning and renders under another.
    _load_krea2(tmp_path)

    r = server.make_request(
        "POST", "/v1/diffusion/training/batches",
        data={"name": "e2e", "defaults": {"resolution": 256}},
    )
    bid = r.body["id"]
    r = server.make_request(
        "POST", f"/v1/diffusion/training/batches/{bid}/items",
        # TWO DIFFERENT BUCKETS, on purpose: 320x256 lands on 288x224 and
        # 256x320 on 224x288, so this job exercises a graph switch between
        # steps as well as the non-square geometry itself.
        data={"items": [
            {"image": _png_b64(320, 256, 40), "caption": "a red apple on a table"},
            {"image": _png_b64(256, 320, 200), "caption": "a green pear on a table"},
        ]},
    )
    assert r.status_code == 200, r.body
    assert r.body["count"] == 2

    out = "unit-e2e-style"
    r = server.make_request(
        "POST", "/v1/diffusion/training/jobs",
        data={
            "batch": bid,
            "output_name": out,
            "steps": 4,
            "batch_size": 1,
            "rank": 4,
            "alpha": 4,
            "resolution": 256,
            "caption_dropout": 0.0,
            "seed": 1234,
            "checkpoint_every_epochs": 1,
            "force_cpu": True,
            "base_model": _KREA2_MODEL_FILE,
            # OVER THE WHOLE RUN, so every one of the four steps lands on a
            # different point of the ramp and the per-step `lr` in the SSE
            # stream is checkable arithmetic rather than a constant. The
            # historical hidden default here would have been max(1, 4/10) = 1,
            # i.e. all four steps at the peak, so this asserts a schedule the
            # old server could not produce.
            "warmup_steps": 4,
            "learning_rate": 1e-4,
        },
        timeout=120,
    )
    assert r.status_code == 202, r.body
    jid = r.body["id"]
    assert r.body["status"] == "pending", r.body

    # While it runs, the image endpoints must refuse naming this job.
    deadline = time.time() + 5400
    saw_busy = False
    body = None
    while time.time() < deadline:
        body = server.make_request("GET", f"/v1/diffusion/training/jobs/{jid}").body
        if body["status"] in ("preprocessing", "training") and not saw_busy:
            g = server.make_request("POST", "/v1/images/generations", data={"prompt": "x"})
            if g.status_code == 503 and g.body.get("error", {}).get("code") == "training_in_progress":
                assert jid in g.body["error"]["message"], g.body
                saw_busy = True
        if body["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(5)
    assert body is not None and body["status"] == "completed", body
    assert saw_busy, "the image endpoints never reported the running job"
    assert body["step"] == 4, body
    assert len(body["checkpoints"]) == 2, body

    # The SSE backlog replays the whole run for a reader that connects late.
    url = f"http://{server.server_host}:{server.server_port}/v1/diffusion/training/jobs/{jid}/events"
    types = []
    steps = []
    with _requests.get(url, stream=True, timeout=60) as resp:
        assert resp.status_code == 200
        for raw in resp.iter_lines():
            line = raw.decode()
            if not line.startswith("data: "):
                continue
            if "[DONE]" in line:
                break
            ev = json.loads(line[6:])
            types.append(ev["type"])
            if ev["type"] == "step":
                steps.append(ev)
    assert types.count("step") == 4, types
    assert types.count("checkpoint") == 2, types
    assert types[-1] == "completed", types
    for ev in steps:
        loss = ev["loss"]
        assert loss == loss and abs(loss) != float("inf"), ev
        assert ev["lr"] > 0, ev
    # THE WARMUP THE JOB ASKED FOR IS THE WARMUP THAT RAN. Linear ramp over
    # four steps at peak 1e-4: the LR the Nth completed step used is N/4 of it.
    assert [ev["lr"] for ev in steps] == pytest.approx(
        [0.25e-4, 0.5e-4, 0.75e-4, 1e-4], rel=1e-4), steps
    assert body["last_lr"] == pytest.approx(1e-4, rel=1e-4), body

    # Checkpoints and the final GGUF land where the registry can see them.
    loras = tmp_path / "gen" / "loras"
    assert (loras / f"{out}-epoch-1.gguf").is_file()
    assert (loras / f"{out}-epoch-2.gguf").is_file()
    final = loras / f"{out}.gguf"
    assert final.is_file(), sorted(p.name for p in loras.iterdir())
    assert body["output"] == str(final), body

    r = server.make_request("GET", "/v1/diffusion/models?category=lora")
    rows = {m["id"]: m for m in r.body["data"]}
    assert f"{out}.gguf" in rows, sorted(rows)
    assert rows[f"{out}.gguf"]["lora_base_arch"] == "krea2", rows[f"{out}.gguf"]

    # It applies to the resident Krea-2: every pair matches a real weight, or
    # the merge-on-load would fail rather than silently skip.
    r = server.make_request(
        "POST", "/v1/diffusion/lora/load",
        data={"name": f"{out}.gguf", "scale": 0.0}, timeout=1800,
    )
    assert r.status_code == 200, r.body

    # ── provenance: lora.base_model is the file the TRAINER loaded ──────────
    #
    # It used to be *copied* from plan.json without being computed, which is why
    # an adapter trained on Base while Turbo was resident claimed Turbo as its
    # base. The assertion here does not need a mismatched run to have teeth: the
    # sha is recomputed INDEPENDENTLY here, from the file the job reports it
    # trained on, and compared to the KV. `lora.encoded_with` must be present
    # and, because base_model is required to be the resident checkpoint, equal
    # to it in this (the only legal) configuration.
    import hashlib
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "gguf-py"))
    from gguf import GGUFReader

    trained_file = Path(body["base_model"])
    assert trained_file.is_file(), body
    assert trained_file.name == _KREA2_MODEL_FILE, (
        "the job should have trained on the checkpoint it named", body
    )

    h = hashlib.sha256()
    with open(trained_file, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    trained_sha = h.hexdigest()

    kv = {}
    for k, f in GGUFReader(str(final)).fields.items():
        try:
            kv[k] = f.contents()
        except Exception:
            pass
    # The provenance assertion first: it is the one this test exists for, and a
    # cosmetic mismatch below must not stop it from running.
    assert kv["lora.base_model"] == trained_sha, (
        f"lora.base_model must be the sha256 of the file the TRAINER loaded "
        f"({trained_file}), got {kv['lora.base_model']}"
    )

    plan = json.loads((Path(body["job_dir"]) / "plan.json").read_text())
    assert "lora.encoded_with" in kv, sorted(kv)
    assert kv["lora.encoded_with"] == plan["encode_model_sha256"], kv
    assert plan["encode_model"] == _KREA2_MODEL_FILE, plan
    # base_model must be the resident checkpoint, so the two hashes name the
    # same file here -- and both are the sha recomputed above, not merely each
    # other.
    assert kv["lora.encoded_with"] == trained_sha, kv

    assert kv["general.architecture"] == "lora"
    assert kv["lora.base_arch"] == "krea2"
    assert kv["lora.trained_by"] == "llama"
    assert kv["lora.training_job"] == jid
    # extra_kv is a string array, so the trainer writes this KV as a string.
    assert str(kv["lora.training_steps"]) == "4", kv


_needs_krea2_two_checkpoints = pytest.mark.skipif(
    not (_KREA2_BUNDLE / _KREA2_MODEL_FILE).is_file() or not _KREA2_BASE_GGUF.is_file(),
    reason=f"needs the Krea-2 bundle at {_KREA2_BUNDLE} and a second checkpoint at "
           f"{_KREA2_BASE_GGUF}",
)


@_needs_krea2_two_checkpoints
def test_training_job_refuses_a_base_model_that_is_not_resident(tmp_path):
    """Training against a checkpoint other than the resident one is a 400.

    Preprocessing caches the FUSED text, and fusion is DiT-side: the
    `txtfusion.layerwise_blocks` / `refiner_blocks` / `projector` weights differ
    between Base and Turbo. So a job with `base_model != resident` optimises the
    adapter against the resident checkpoint's conditioning and then renders it
    under a different checkpoint's -- silently, with no width change for the
    worker's dimension check to catch. The refusal must name BOTH files so the
    caller can see which one to load.
    """
    global server
    base_link = tmp_path / _KREA2_BASE_GGUF.name
    os.symlink(_KREA2_BASE_GGUF, base_link)
    _load_krea2(tmp_path)   # Turbo is resident

    bid = _one_item_batch(res=256)
    r = server.make_request("POST", "/v1/diffusion/training/jobs", data={
        "batch": bid, "output_name": "mismatch", "steps": 1, "rank": 4,
        "resolution": 256, "batch_size": 1,
        "base_model": _KREA2_BASE_GGUF.name, "force_cpu": True,
    })
    assert r.status_code == 400, r.body
    msg = r.body["error"]["message"]
    assert _KREA2_BASE_GGUF.name in msg, msg          # the file that was asked for
    assert _KREA2_MODEL_FILE in msg, msg              # the file that is resident
    assert "resident" in msg, msg

    # Nothing was started, and the one-job latch was given back.
    assert server.make_request("GET", "/v1/diffusion/training/jobs").body["jobs"] == []
    r = server.make_request("POST", "/v1/diffusion/training/jobs", data={
        "batch": bid, "output_name": "ok", "steps": 1, "rank": 4,
        "resolution": 256, "batch_size": 1,
        "base_model": _KREA2_MODEL_FILE, "force_cpu": True,
    })
    assert r.status_code == 202, r.body
    server.make_request("POST", f"/v1/diffusion/training/jobs/{r.body['id']}/cancel")


@_needs_krea2_two_checkpoints
def test_training_job_taps_mode_allows_a_base_model_that_is_not_resident(tmp_path):
    """The same request that is refused in fused mode is ACCEPTED in taps mode.

    Taps come from the Qwen3-VL text encoder, which every krea2 checkpoint
    shares, so a taps cache is checkpoint-independent: fusion moves into the
    training graph and runs with the trained checkpoint's own txtfusion
    weights. Nothing checkpoint-specific is baked into the cache, so the
    same-checkpoint refusal has nothing left to protect -- while in fused mode
    it still does, and still fires.
    """
    global server
    os.symlink(_KREA2_BASE_GGUF, tmp_path / _KREA2_BASE_GGUF.name)
    _load_krea2(tmp_path)   # Turbo is resident
    bid = _one_item_batch(res=256)

    # fused (the default): still a 400, and the refusal now says which mode.
    r = server.make_request("POST", "/v1/diffusion/training/jobs", data={
        "batch": bid, "output_name": "mismatch", "steps": 1, "rank": 4,
        "resolution": 256, "batch_size": 1,
        "base_model": _KREA2_BASE_GGUF.name, "force_cpu": True,
    })
    assert r.status_code == 400, r.body
    msg = r.body["error"]["message"]
    assert "fused" in msg and "taps" in msg, msg
    assert _KREA2_BASE_GGUF.name in msg and _KREA2_MODEL_FILE in msg, msg
    assert server.make_request("GET", "/v1/diffusion/training/jobs").body["jobs"] == []

    # taps: accepted.
    r = server.make_request("POST", "/v1/diffusion/training/jobs", data={
        "batch": bid, "output_name": "cross-ckpt", "steps": 1, "rank": 4,
        "resolution": 256, "batch_size": 1, "cache_mode": "taps",
        "base_model": _KREA2_BASE_GGUF.name, "force_cpu": True,
    })
    # The request-time memory gate is a SEPARATE refusal, and on a small box it
    # can fire before the checkpoint rule is ever reached. Distinguish them: a
    # 400 is acceptable here only if it is that gate, never the resident-model
    # rule this test exists to show is gone.
    if r.status_code == 400:
        msg = r.body["error"]["message"]
        assert "resident" not in msg, f"taps mode must not refuse a non-resident checkpoint: {msg}"
        assert "working set" in msg, msg
        pytest.skip(f"the memory gate refused before the checkpoint rule could be observed: {msg}")
    assert r.status_code == 202, r.body
    jid = r.body["id"]
    body = _await_terminal(jid)
    # It TRAINS now: the refiner runs inside the training graph, so a taps cache
    # is consumable and nothing is left half-built. What must never happen is a
    # failure that mentions the resident checkpoint -- that would be the rule
    # this test exists to show is gone, coming back through the worker.
    if body["status"] == "failed":
        assert "resident" not in body["error"], body
        assert "cannot consume" not in body["error"], (
            f"the taps caches must be consumable now, not refused: {body['error']}")
    assert body["status"] in ("cancelled", "completed"), body


@_needs_krea2
def test_training_job_taps_mode_trains_end_to_end(tmp_path):
    """A REAL taps-mode job, start to finished GGUF, scope "official" on CPU.

    This is the end-to-end proof that the taps cache is consumable: the
    12-tap stack is read off disk, reshaped into the refiner inside the
    training graph, fused there, and the resulting stream feeds the 28 blocks
    exactly as a pre-fused one did. scope stays "official" because the
    text-fusion BACKWARD has no CPU kernel -- the refiner runs forward-only
    here, which is precisely why this half of the capability is not GPU-gated
    while `scope: "full"` is (tests/test-krea2-train-taps.cpp).

    Deliberately tiny, for the same reason test_training_job_end_to_end is: a
    256 px CPU step costs minutes.
    """
    import time

    global server
    _load_krea2(tmp_path)

    r = server.make_request(
        "POST", "/v1/diffusion/training/batches",
        data={"name": "taps-e2e", "defaults": {"resolution": 256}},
    )
    bid = r.body["id"]
    server.make_request(
        "POST", f"/v1/diffusion/training/batches/{bid}/items",
        # Non-square (see _one_item_batch): 320x256 trains on the 288x224 bucket.
        data={"items": [{"image": _png_b64(320, 256, 40), "caption": "a red apple on a table"}]},
    )

    out = "unit-taps-e2e"
    r = server.make_request(
        "POST", "/v1/diffusion/training/jobs",
        data={
            "batch": bid, "output_name": out, "steps": 2, "batch_size": 1,
            "rank": 4, "alpha": 4, "resolution": 256, "caption_dropout": 0.0,
            "seed": 1234, "checkpoint_every_epochs": 1, "force_cpu": True,
            "cache_mode": "taps",
        },
        timeout=120,
    )
    if r.status_code == 400 and "working set" in r.body["error"]["message"]:
        pytest.skip(f"the memory gate refused this box: {r.body['error']['message']}")
    assert r.status_code == 202, r.body
    jid = r.body["id"]

    deadline = time.time() + 5400
    body = None
    while time.time() < deadline:
        body = server.make_request("GET", f"/v1/diffusion/training/jobs/{jid}").body
        if body["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(5)
    assert body is not None and body["status"] == "completed", body

    # WHAT ACTUALLY RAN, not what was asked for.
    assert body["config"]["cache_mode"] == "taps", body
    assert body["config"]["scope"] == "official", body
    assert body["lora_pairs"] == 226, f"scope 'official' is 226 pairs: {body}"
    assert body["training_backend"] == "CPU", body
    assert body["last_loss"] > 0.0, body

    # THE MEMORY GATE CHARGED FOR THE REFINER, on a scope "official" job.
    # What puts the text-fusion refiner in the training graph is cache_mode
    # "taps", not scope: this job runs the whole multi-gigabyte layerwise stage
    # while asking for the 226-pair official target set. Gating the estimate on
    # scope charged it nothing, which is the OOM the margin exists to prevent.
    gate = body["memory_gate"]
    assert gate["refiner_bytes"] > 0, gate
    # ...and scope "official" is charged NOTHING for the 38 text-side pairs it
    # does not train. That term is scope-shaped, unlike the refiner term above:
    # the 2026-09-07 acceptance run measured it at +2.93 GiB for "full", and a
    # flat margin covering it would over-refuse exactly this job.
    assert gate["text_side_bytes"] == 0, gate
    assert gate["modelled_bytes"] > gate["refiner_bytes"], gate
    assert gate["need_bytes"] > gate["modelled_bytes"], gate   # the 1.25x margin

    # The caches on disk really are the tap stack, not a fused stream: 12 x 2560
    # floats per row. If preprocessing had silently fallen back to fused, the
    # job would still have "completed" -- so check the bytes.
    plan = json.loads((Path(body["job_dir"]) / "plan.json").read_text())
    assert plan["cache_mode"] == "taps" and plan["text_dim"] == 12 * 2560, plan
    t0 = Path(body["job_dir"]) / plan["items"][0]["text"]
    assert t0.suffix == ".taps" and t0.stat().st_size == 12 * 2560 * plan["items"][0]["text_rows"] * 4

    lora = Path(body["output"])
    assert lora.is_file() and lora.stat().st_size > 0, body


def test_training_batch_defaults_are_validated(tmp_path):
    """`defaults.resolution` is validated with exactly the rules the job path
    enforces. It used to be stored unchecked, so a batch could carry a
    resolution only a dry run would ever accept."""
    global server
    server.models_dir = str(tmp_path)
    server.start()

    for bad, needle in ((513, "multiple of 16"), (32, "between 64 and 2048"),
                        (4096, "between 64 and 2048")):
        r = server.make_request("POST", "/v1/diffusion/training/batches",
                                data={"name": "bad", "defaults": {"resolution": bad}})
        assert r.status_code == 400, (bad, r.body)
        msg = r.body["error"]["message"]
        assert "defaults.resolution" in msg and needle in msg, (bad, msg)

    r = server.make_request("POST", "/v1/diffusion/training/batches",
                            data={"name": "bad", "defaults": {"caption_dropout": 1.0}})
    assert r.status_code == 400, r.body
    assert "defaults.caption_dropout" in r.body["error"]["message"], r.body

    r = server.make_request("POST", "/v1/diffusion/training/batches",
                            data={"name": "good", "defaults": {"resolution": 768}})
    assert r.status_code == 200, r.body


def test_training_job_falls_back_to_the_batch_defaults(tmp_path):
    """A job that omits `resolution` / `caption_dropout` takes the BATCH's
    defaults, the same values the dry run honours.

    They used to be hard-coded 512 / 0.1 on this path only, so a caller who
    dry-ran a 768 batch and then started it trained at 512 and was never told."""
    global server
    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request(
        "POST", "/v1/diffusion/training/batches",
        data={"name": "d", "defaults": {"resolution": 768, "caption_dropout": 0.25}},
    )
    bid = r.body["id"]
    server.make_request(
        "POST", f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": _png_b64(256, 256), "caption": "c"}]},
    )
    stub = tmp_path / "stub-base.gguf"
    stub.write_bytes(b"GGUF" + b"\0" * 64)

    body = _job_body(bid, base_model="stub-base.gguf")
    body.pop("resolution", None)
    body.pop("caption_dropout", None)
    r = _post_job_when_free(body)
    assert r.status_code == 202, r.body
    jid = r.body["id"]
    cfg = server.make_request("GET", f"/v1/diffusion/training/jobs/{jid}").body["config"]
    assert cfg["resolution"] == 768, cfg
    assert abs(cfg["caption_dropout"] - 0.25) < 1e-6, cfg
    _await_terminal(jid)

    # An explicit request value still wins over the batch default.
    body = _job_body(bid, base_model="stub-base.gguf")
    body["resolution"] = 256
    r = _post_job_when_free(body)
    assert r.status_code == 202, r.body
    jid = r.body["id"]
    cfg = server.make_request("GET", f"/v1/diffusion/training/jobs/{jid}").body["config"]
    assert cfg["resolution"] == 256, cfg
    _await_terminal(jid)


def test_training_job_running_at_restart_is_marked_failed(tmp_path):
    """A job whose state.json still says it was running cannot be running: this
    process just started. The startup sweep rewrites it `failed: server
    restarted` and keeps its checkpoint list, because the last checkpoint is a
    usable adapter."""
    global server
    jdir = tmp_path / "training" / "jobs" / "job_interrupted"
    jdir.mkdir(parents=True)
    ckpt = str(tmp_path / "gen" / "loras" / "half-trained-epoch-3.gguf")
    (jdir / "state.json").write_text(json.dumps({
        "id": "job_interrupted",
        "batch": "batch_gone",
        "base_model": "/models/krea2.gguf",
        "output_name": "half-trained",
        "status": "training",
        "created": 1757200000,
        "started": 1757200001,
        "step": 37,
        "total_steps": 100,
        "epoch": 3,
        "total_epochs": 10,
        "checkpoints": [ckpt],
    }))

    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request("GET", "/v1/diffusion/training/jobs/job_interrupted")
    assert r.status_code == 200, r.body
    assert r.body["status"] == "failed", r.body
    assert r.body["error"] == "server restarted", r.body
    assert r.body["checkpoints"] == [ckpt], r.body
    assert r.body["step"] == 37, r.body

    # And the sweep persisted its verdict, so a second restart does not have to
    # re-derive it.
    st = json.loads((jdir / "state.json").read_text())
    assert st["status"] == "failed"
    assert st["error"] == "server restarted"

    # It no longer holds the GPU, so a new job is startable and images work.
    r = server.make_request("POST", "/v1/images/generations", data={"prompt": "x"})
    assert r.status_code == 503, r.body
    assert r.body["error"].get("code") != "training_in_progress", r.body


def test_restart_sweep_releases_the_batch(tmp_path):
    """A job killed by a crash must not pin its batch forever.

    `finish_job_` drops the job id from the batch when a job ends while the
    process lives; a crashed one never gets there, and `jobs` is persisted in
    batch.json -- so DELETE /batches/{id} would refuse for good for a job that
    is provably dead. The restart sweep releases it along with marking the job
    failed."""
    global server
    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request("POST", "/v1/diffusion/training/batches", data={"name": "pinned"})
    bid = r.body["id"]
    server.make_request(
        "POST", f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": _png_b64(256, 256), "caption": "c"}]},
    )
    server.stop()

    # Simulate the crash: a running job recorded against that batch, and the
    # batch.json that a live job would have left behind.
    jdir = tmp_path / "training" / "jobs" / "job_crashed"
    jdir.mkdir(parents=True)
    (jdir / "state.json").write_text(json.dumps({
        "id": "job_crashed", "batch": bid, "output_name": "x",
        "status": "training", "created": 1757200000, "step": 5, "total_steps": 10,
    }))
    meta_path = tmp_path / "training" / "batches" / bid / "batch.json"
    meta = json.loads(meta_path.read_text())
    meta["jobs"] = ["job_crashed"]
    meta_path.write_text(json.dumps(meta))

    server2 = ServerPreset.router()
    server2.models_dir = str(tmp_path)
    try:
        server2.start()
        r = server2.make_request("GET", "/v1/diffusion/training/jobs/job_crashed")
        assert r.body["status"] == "failed", r.body
        assert r.body["error"] == "server restarted", r.body

        r = server2.make_request("GET", f"/v1/diffusion/training/batches/{bid}")
        assert r.body["jobs"] == [], r.body

        r = server2.make_request("DELETE", f"/v1/diffusion/training/batches/{bid}")
        assert r.status_code == 200, r.body
    finally:
        server2.stop()


@_needs_krea2
def test_training_job_accepts_a_registry_id_in_a_subdirectory(tmp_path):
    """`base_model` takes a registry id, which is what GET /v1/diffusion/models
    hands the caller -- and the registry scans models_dir RECURSIVELY, so an id
    normally lives in a bundle SUBDIRECTORY and `models_dir/<id>` does not
    exist. Resolving only by path refused every id a caller can actually read.

    Model-gated only because it needs a real krea2 GGUF: a job that gets past
    the base-model check goes on to preprocess and train, so this asserts on
    the state the job reaches rather than on a completed run, then cancels."""
    import time

    global server
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    for src in sorted(_KREA2_BUNDLE.iterdir()):
        if src.suffix == ".gguf":
            os.symlink(src, bundle / src.name)
    server.models_dir = str(tmp_path)
    server.start()

    # The id is NOT directly under models_dir -- `models_dir/<id>` must not exist,
    # or the old path-only resolution would have worked by accident.
    assert not (tmp_path / _KREA2_MODEL_FILE).exists()
    r = server.make_request("GET", "/v1/diffusion/models")
    ids = [m["id"] for m in r.body["data"]]
    assert _KREA2_MODEL_FILE in ids, ids

    r = server.make_request("POST", "/v1/diffusion/training/batches", data={"name": "byid"})
    bid = r.body["id"]
    server.make_request(
        "POST", f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": _png_b64(256, 256), "caption": "c"}]},
    )

    r = server.make_request("POST", "/v1/diffusion/training/jobs", data={
        "batch": bid, "output_name": "byid", "steps": 1, "rank": 4,
        "resolution": 256, "batch_size": 1, "base_model": _KREA2_MODEL_FILE,
        "force_cpu": True,
    })
    assert r.status_code == 202, r.body
    jid = r.body["id"]

    # Resolved to the file inside the bundle, not to models_dir/<id>.
    body = server.make_request("GET", f"/v1/diffusion/training/jobs/{jid}").body
    assert body["base_model"] == str(bundle / _KREA2_MODEL_FILE), body

    # Nothing else needs to run: stop it at the first opportunity. (No model is
    # resident, so the worker fails on preprocessing anyway -- what is asserted
    # here is that it got past the base-model check with an id.)
    server.make_request("POST", f"/v1/diffusion/training/jobs/{jid}/cancel")
    deadline = time.time() + 120
    while time.time() < deadline:
        body = server.make_request("GET", f"/v1/diffusion/training/jobs/{jid}").body
        if body["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(2)
    assert body["status"] in ("failed", "cancelled"), body


def test_training_job_unknown_base_model_is_refused(tmp_path):
    """The 400 is kept for something that is neither a registry id nor a file,
    and it names what was asked for rather than a synthesised path."""
    global server
    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request("POST", "/v1/diffusion/training/batches", data={"name": "nb"})
    bid = r.body["id"]
    server.make_request(
        "POST", f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": _png_b64(256, 256), "caption": "c"}]},
    )
    r = server.make_request("POST", "/v1/diffusion/training/jobs",
                            data=_job_body(bid, base_model="no-such-model.gguf"))
    assert r.status_code == 400, r.body
    assert "no-such-model.gguf" in r.body["error"]["message"], r.body


def test_training_job_checkpoint_budget(tmp_path):
    """Checkpoints are bounded two ways: the default cadence is derived from the
    run length (ten checkpoints, whatever the length), and an explicit cadence
    that would exceed the byte budget is refused with the numbers.

    The first real GPU run took the default of 1 into a 150-epoch job and would
    have written ~64 GB."""
    global server
    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request("POST", "/v1/diffusion/training/batches", data={"name": "ck"})
    bid = r.body["id"]
    server.make_request(
        "POST", f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": _png_b64(256, 256), "caption": "c"}]},
    )

    # A stand-in base model: this test never gets as far as loading it (the job
    # is cancelled immediately), it only has to exist so the request passes the
    # base-model check with no diffusion model resident.
    stub = tmp_path / "stub-base.gguf"
    stub.write_bytes(b"GGUF" + b"\0" * 64)

    # 150 epochs at rank 32, every epoch: ~64 GB. Refused, naming the numbers.
    body = _job_body(bid, rank=32, base_model="stub-base.gguf")
    del body["steps"]
    body["epochs"] = 150
    body["checkpoint_every_epochs"] = 1
    r = server.make_request("POST", "/v1/diffusion/training/jobs", data=body)
    assert r.status_code == 400, r.body
    msg = r.body["error"]["message"]
    assert "checkpoint" in msg and "150" in msg, msg

    # The same job with no cadence given is accepted: the default is derived
    # from the epoch count, so it writes ten checkpoints rather than 150.
    body.pop("checkpoint_every_epochs")
    r = server.make_request("POST", "/v1/diffusion/training/jobs", data=body)
    assert r.status_code == 202, r.body
    jid = r.body["id"]
    cfg = server.make_request("GET", f"/v1/diffusion/training/jobs/{jid}").body["config"]
    assert cfg["checkpoint_every_epochs"] == 15, cfg
    server.make_request("POST", f"/v1/diffusion/training/jobs/{jid}/cancel")


def test_training_job_negative_checkpoint_cadence_is_refused(tmp_path):
    """An explicitly negative cadence is a 400, and an ABSENT field is the
    computed default -- the two must not be conflated.

    They were: presence was encoded as an in-band -1 sentinel, so every explicit
    negative clamped onto it, the guard went unreachable, and `-5` was silently
    replaced by the default instead of being refused. Presence is a separate
    bool now, and this test is what holds the two cases apart."""
    global server
    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request("POST", "/v1/diffusion/training/batches", data={"name": "neg"})
    bid = r.body["id"]
    server.make_request(
        "POST", f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": _png_b64(256, 256), "caption": "c"}]},
    )
    stub = tmp_path / "stub-base.gguf"
    stub.write_bytes(b"GGUF" + b"\0" * 64)

    for bad in (-1, -5):
        body = _job_body(bid, base_model="stub-base.gguf")
        del body["steps"]
        body["epochs"] = 20
        body["checkpoint_every_epochs"] = bad
        r = server.make_request("POST", "/v1/diffusion/training/jobs", data=body)
        assert r.status_code == 400, (bad, r.body)
        msg = r.body["error"]["message"]
        assert "checkpoint_every_epochs" in msg, (bad, msg)
        assert str(bad) in msg, (bad, msg)

    # ...and nothing was started by any of them.
    r = server.make_request("GET", "/v1/diffusion/training/jobs")
    assert r.body["jobs"] == [], r.body

    # 0 is legal and means "no intermediate checkpoints" -- it must NOT be
    # rewritten into the default.
    body = _job_body(bid, base_model="stub-base.gguf")
    del body["steps"]
    body["epochs"] = 20
    body["checkpoint_every_epochs"] = 0
    r = server.make_request("POST", "/v1/diffusion/training/jobs", data=body)
    assert r.status_code == 202, r.body
    jid = r.body["id"]
    cfg = server.make_request("GET", f"/v1/diffusion/training/jobs/{jid}").body["config"]
    assert cfg["checkpoint_every_epochs"] == 0, cfg
    server.make_request("POST", f"/v1/diffusion/training/jobs/{jid}/cancel")


# ── Task 3: deletion, pruning, and the counting bugs ────────────────────────


def _stub_base(tmp_path):
    """A file that resolves as `base_model` without being a real model.

    A job started against it is accepted, then fails in the worker on "no
    diffusion model is loaded" -- which is exactly what a weight-free test of
    the job LIFECYCLE (terminal state, batch release, deletion) needs."""
    stub = tmp_path / "stub-base.gguf"
    stub.write_bytes(b"GGUF" + b"\0" * 64)
    return "stub-base.gguf"


def _batch_with(tmp_path, n_items=1):
    global server
    r = server.make_request("POST", "/v1/diffusion/training/batches", data={"name": "t3"})
    bid = r.body["id"]
    r = server.make_request(
        "POST", f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [
            {"image": _png_b64(256, 256), "caption": f"c{i}"} for i in range(n_items)
        ]},
    )
    assert r.status_code == 200, r.body
    return bid


def test_training_job_typed_wrong_fields_are_400(tmp_path):
    """A field of the WRONG JSON TYPE is a 400 naming it, not a silent default.

    `json_value` falls back to the default on a type mismatch, so `"rank": "32"`
    used to train at rank 32-by-accident (or 4, or whatever the default is) with
    nothing in the response to say the value was ignored -- the same class of
    defect the unknown-key check already refuses."""
    global server
    server.models_dir = str(tmp_path)
    server.start()
    bid = _batch_with(tmp_path)

    for field, value in (
        ("rank", "32"),
        ("alpha", "16"),
        ("learning_rate", "1e-4"),
        ("steps", "10"),
        ("batch_size", "2"),
        ("resolution", "256"),
        ("caption_dropout", "0.1"),
        ("seed", "42"),
        ("checkpoint_every_epochs", "1"),
        ("checkpoint_keep", "3"),
        ("warmup_steps", "10"),
        ("force_cpu", "true"),
        ("scope", 1),
        ("cache_mode", 1),
        ("output_name", 5),
        ("base_model", 5),
        ("rank", 32.5),
    ):
        body = _job_body(bid)
        body[field] = value
        r = server.make_request("POST", "/v1/diffusion/training/jobs", data=body)
        assert r.status_code == 400, (field, value, r.body)
        msg = r.body["error"]["message"]
        assert field in msg, (field, value, r.body)
        # IT MUST BE THE TYPE CHECK. A field the server does not accept at all
        # also answers 400 with the field's name in it, so without this the
        # row would pass on a server that never learned the field -- which is
        # how "warmup_steps" would have slipped in as a vacuous row.
        assert "unknown field" not in msg, (field, value, r.body)

    # ...and none of them started anything.
    r = server.make_request("GET", "/v1/diffusion/training/jobs")
    assert r.body["jobs"] == [], r.body


def test_training_total_epochs_uses_the_step_population(tmp_path):
    """`total_epochs` and `steps` come from ONE population and ONE formula.

    steps_per_epoch = ceil(items / batch_size); a `steps` request reports
    ceil(steps / steps_per_epoch) epochs, and an `epochs` request reports
    epochs * steps_per_epoch steps. 5 items at batch_size 2 is 3 steps/epoch, so
    7 steps is 3 epochs -- the last one PARTIAL, which is the case the epoch
    counter used to overcount."""
    global server
    server.models_dir = str(tmp_path)
    server.start()
    bid = _batch_with(tmp_path, n_items=5)
    base = _stub_base(tmp_path)

    body = _job_body(bid, base_model=base, steps=7, batch_size=2)
    r = server.make_request("POST", "/v1/diffusion/training/jobs", data=body)
    assert r.status_code == 202, r.body
    jid = r.body["id"]
    job = server.make_request("GET", f"/v1/diffusion/training/jobs/{jid}").body
    assert job["total_steps"] == 7, job
    assert job["total_epochs"] == 3, job
    assert job["config"]["epochs"] == 3, job
    _await_terminal(jid)

    body = _job_body(bid, base_model=base, batch_size=2)
    del body["steps"]
    body["epochs"] = 4
    r = _post_job_when_free(body)
    assert r.status_code == 202, r.body
    jid = r.body["id"]
    job = server.make_request("GET", f"/v1/diffusion/training/jobs/{jid}").body
    assert job["total_steps"] == 12, job
    assert job["total_epochs"] == 4, job
    _await_terminal(jid)


def test_training_checkpoint_keep_is_validated(tmp_path):
    """`checkpoint_keep` bounds the checkpoints kept on disk. Default 3, 0 keeps
    every one, negative is refused by name."""
    global server
    server.models_dir = str(tmp_path)
    server.start()
    bid = _batch_with(tmp_path)
    base = _stub_base(tmp_path)

    r = server.make_request(
        "POST", "/v1/diffusion/training/jobs",
        data=_job_body(bid, base_model=base, checkpoint_keep=-1),
    )
    assert r.status_code == 400, r.body
    assert "checkpoint_keep" in r.body["error"]["message"], r.body

    r = server.make_request("POST", "/v1/diffusion/training/jobs", data=_job_body(bid, base_model=base))
    assert r.status_code == 202, r.body
    jid = r.body["id"]
    cfg = server.make_request("GET", f"/v1/diffusion/training/jobs/{jid}").body["config"]
    assert cfg["checkpoint_keep"] == 3, cfg
    _await_terminal(jid)

    r = _post_job_when_free(_job_body(bid, base_model=base, checkpoint_keep=0))
    assert r.status_code == 202, r.body
    jid = r.body["id"]
    cfg = server.make_request("GET", f"/v1/diffusion/training/jobs/{jid}").body["config"]
    assert cfg["checkpoint_keep"] == 0, cfg
    _await_terminal(jid)


def test_training_warmup_steps_is_validated_and_recorded(tmp_path):
    """`warmup_steps` is a request field, and the EFFECTIVE value is echoed.

    It used to be hardcoded in the worker as max(1, steps/10) with no way to
    set it and nothing in the config to say so, while the library default is 0
    and the reference recipe specifies no warmup. Worse, the hidden value
    scaled with the step count, so two jobs differing only in length also
    differed in learning-rate trajectory and no record showed it.

    0 is legal and distinct from omitted, so presence cannot be inferred from
    the value: omitting the field must still give the historical default.
    """
    global server
    server.models_dir = str(tmp_path)
    server.start()
    bid = _batch_with(tmp_path)
    base = _stub_base(tmp_path)

    # Negative is refused BY NAME.
    r = server.make_request(
        "POST", "/v1/diffusion/training/jobs",
        data=_job_body(bid, base_model=base, warmup_steps=-1),
    )
    assert r.status_code == 400, r.body
    msg = r.body["error"]["message"]
    assert "warmup_steps" in msg and "unknown field" not in msg, r.body

    # Longer than the run is refused: the LR would never reach its peak.
    r = server.make_request(
        "POST", "/v1/diffusion/training/jobs",
        data=_job_body(bid, base_model=base, steps=10, warmup_steps=11),
    )
    assert r.status_code == 400, r.body
    msg = r.body["error"]["message"]
    assert "warmup_steps" in msg and "unknown field" not in msg, r.body

    # Values that used to wrap to legal warmups must be rejected before narrowing.
    for value in (2**32, -(2**32), 2**32 + 7, 2**63, 2**64 - 1,
                  float(2**32), -float(2**32), 1e100, -1e100, 0.5):
        r = server.make_request(
            "POST", "/v1/diffusion/training/jobs",
            data=_job_body(bid, base_model=base, steps=200, warmup_steps=value),
        )
        assert r.status_code == 400, (value, r.body)
        assert "warmup_steps" in r.body["error"]["message"], r.body

    # Nothing above started a job.
    assert server.make_request("GET", "/v1/diffusion/training/jobs").body["jobs"] == []

    # OMITTED -> the historical max(1, steps/10), now VISIBLE in the config.
    r = _post_job_when_free(_job_body(bid, base_model=base, steps=200))
    assert r.status_code == 202, r.body
    jid = r.body["id"]
    cfg = server.make_request("GET", f"/v1/diffusion/training/jobs/{jid}").body["config"]
    assert cfg["warmup_steps"] == 20, cfg
    assert cfg["effective"]["warmup_steps"] == 20, cfg
    _await_terminal(jid)

    # EXPLICIT 0 survives as 0. This is the case a sentinel-based default would
    # silently replace with 20, and the case the reference recipe asks for.
    r = _post_job_when_free(_job_body(bid, base_model=base, steps=200, warmup_steps=0))
    assert r.status_code == 202, r.body
    jid0 = r.body["id"]
    cfg = server.make_request("GET", f"/v1/diffusion/training/jobs/{jid0}").body["config"]
    assert cfg["warmup_steps"] == 0, cfg
    assert cfg["effective"]["warmup_steps"] == 0, cfg
    _await_terminal(jid0)

    # An explicit positive that is NOT the 10% default survives too, so the
    # assertions above cannot be satisfied by a formula that happens to agree.
    r = _post_job_when_free(_job_body(bid, base_model=base, steps=200, warmup_steps=7))
    assert r.status_code == 202, r.body
    jid7 = r.body["id"]
    cfg = server.make_request("GET", f"/v1/diffusion/training/jobs/{jid7}").body["config"]
    assert cfg["warmup_steps"] == 7, cfg
    _await_terminal(jid7)

    # The optimizer settings a comparison needs are recorded, not implied.
    eff = cfg["effective"]
    for key in ("beta1", "beta2", "eps", "weight_decay", "max_grad_norm",
                "grad_type_policy", "build"):
        assert key in eff, eff
    assert eff["beta2"] == pytest.approx(0.999), eff

    # AND THEY SURVIVE A RESTART. A job whose schedule is only in memory is a
    # job whose record stops being true the moment the server is bounced.
    server.stop()
    server.start()
    for jid_, want in ((jid0, 0), (jid7, 7)):
        cfg = server.make_request("GET", f"/v1/diffusion/training/jobs/{jid_}").body["config"]
        assert cfg["warmup_steps"] == want, (jid_, cfg)
        assert cfg["effective"]["warmup_steps"] == want, (jid_, cfg)


def test_training_job_delete_removes_a_terminal_job(tmp_path):
    """DELETE /jobs/{id} forgets a finished job, releases its batch and takes
    the job directory (the latent/text caches) with it."""
    global server
    server.models_dir = str(tmp_path)
    server.start()
    bid = _batch_with(tmp_path)
    base = _stub_base(tmp_path)

    r = server.make_request("POST", "/v1/diffusion/training/jobs", data=_job_body(bid, base_model=base))
    assert r.status_code == 202, r.body
    jid = r.body["id"]
    body = _await_terminal(jid)
    assert body["status"] in ("failed", "cancelled"), body

    jdir = tmp_path / "training" / "jobs" / jid
    assert jdir.is_dir()

    r = server.make_request("DELETE", f"/v1/diffusion/training/jobs/{jid}")
    assert r.status_code == 200, r.body
    assert r.body["deleted"] is True, r.body
    assert r.body["id"] == jid, r.body

    assert server.make_request("GET", f"/v1/diffusion/training/jobs/{jid}").status_code == 404
    assert server.make_request("GET", "/v1/diffusion/training/jobs").body["jobs"] == []
    assert not jdir.exists(), sorted(p.name for p in jdir.iterdir())

    # The batch is unpinned, so it is deletable.
    assert server.make_request("GET", f"/v1/diffusion/training/batches/{bid}").body["jobs"] == []
    assert server.make_request("DELETE", f"/v1/diffusion/training/batches/{bid}").status_code == 200


def test_training_job_delete_releases_a_batch_pinned_on_disk(tmp_path):
    """A job that ended before this process started still holds its batch pin in
    batch.json. Deleting the job must release it, not only the in-memory copy."""
    global server
    server.models_dir = str(tmp_path)
    server.start()
    bid = _batch_with(tmp_path)
    server.stop()

    jdir = tmp_path / "training" / "jobs" / "job_done"
    jdir.mkdir(parents=True)
    (jdir / "state.json").write_text(json.dumps({
        "id": "job_done", "batch": bid, "output_name": "x",
        "status": "completed", "created": 1757200000, "step": 10, "total_steps": 10,
    }))
    meta_path = tmp_path / "training" / "batches" / bid / "batch.json"
    meta = json.loads(meta_path.read_text())
    meta["jobs"] = ["job_done"]
    meta_path.write_text(json.dumps(meta))

    server2 = ServerPreset.router()
    server2.models_dir = str(tmp_path)
    try:
        server2.start()
        assert server2.make_request("GET", "/v1/diffusion/training/jobs/job_done").body["status"] == "completed"
        # Pinned: the batch cannot be deleted while the job is recorded.
        assert server2.make_request("DELETE", f"/v1/diffusion/training/batches/{bid}").status_code == 400

        r = server2.make_request("DELETE", "/v1/diffusion/training/jobs/job_done")
        assert r.status_code == 200, r.body
        assert server2.make_request("GET", f"/v1/diffusion/training/batches/{bid}").body["jobs"] == []
        assert server2.make_request("DELETE", f"/v1/diffusion/training/batches/{bid}").status_code == 200
    finally:
        server2.stop()


def test_training_job_delete_refuses_a_running_job(tmp_path, monkeypatch):
    """A running job is not deletable: cancel it first. 409, naming the state."""
    global server
    monkeypatch.setenv("LLAMA_TEST_FAKE_TRAINING_JOB", "1")
    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request("DELETE", f"/v1/diffusion/training/jobs/{_FAKE_JOB_ID}")
    assert r.status_code == 409, r.body
    assert "cancel" in r.body["error"]["message"], r.body
    assert server.make_request("GET", f"/v1/diffusion/training/jobs/{_FAKE_JOB_ID}").status_code == 200


def test_training_job_delete_unknown_is_404(tmp_path):
    global server
    server.models_dir = str(tmp_path)
    server.start()
    r = server.make_request("DELETE", "/v1/diffusion/training/jobs/job_nope")
    assert r.status_code == 404, r.body


def test_training_cancelling_the_hook_job_releases_the_latch(tmp_path, monkeypatch):
    """Cancelling a job with no worker behind it must still release the GPU.

    `cancel` is cooperative: the worker notices the flag and finishes the job,
    which is what releases the latch. The startup test-hook job has no worker,
    so the flag was set and nothing ever cleared it -- the server refused every
    image request for the rest of its life."""
    global server
    monkeypatch.setenv("LLAMA_TEST_FAKE_TRAINING_JOB", "1")
    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request("POST", "/v1/images/generations", data={"prompt": "x"})
    assert r.status_code == 503 and r.body["error"]["code"] == "training_in_progress", r.body

    r = server.make_request("POST", f"/v1/diffusion/training/jobs/{_FAKE_JOB_ID}/cancel")
    assert r.status_code == 200, r.body

    body = server.make_request("GET", f"/v1/diffusion/training/jobs/{_FAKE_JOB_ID}").body
    assert body["status"] == "cancelled", body

    # The GPU is back: images no longer refuse FOR TRAINING (they refuse for a
    # missing model, which is a different code), and a new job is not a 409.
    r = server.make_request("POST", "/v1/images/generations", data={"prompt": "x"})
    assert r.body.get("error", {}).get("code") != "training_in_progress", r.body

    bid = _batch_with(tmp_path)
    r = server.make_request("POST", "/v1/diffusion/training/jobs", data=_job_body(bid))
    assert r.status_code != 409, r.body

    # The hook job is still never persisted.
    assert not (tmp_path / "training" / "jobs" / _FAKE_JOB_ID).exists()


@_needs_krea2
def test_training_job_prunes_checkpoints(tmp_path):
    """Checkpoint pruning, on a real (tiny, CPU) run.

    6 steps over a 2-item batch at batch_size 1 is 3 epochs, one checkpoint
    each; `checkpoint_keep: 1` must leave exactly one epoch checkpoint on disk
    (plus the final adapter), and `epoch` must never exceed `total_epochs`."""
    import time

    global server
    _load_krea2(tmp_path)

    r = server.make_request(
        "POST", "/v1/diffusion/training/batches",
        data={"name": "prune", "defaults": {"resolution": 256}},
    )
    bid = r.body["id"]
    r = server.make_request(
        "POST", f"/v1/diffusion/training/batches/{bid}/items",
        # Two different non-square buckets (288x224 and 224x288), so the
        # checkpoint-pruning run also crosses a graph switch.
        data={"items": [
            {"image": _png_b64(320, 256, 40), "caption": "a red apple on a table"},
            {"image": _png_b64(256, 320, 200), "caption": "a green pear on a table"},
        ]},
    )
    assert r.status_code == 200, r.body

    out = "unit-prune-style"
    r = server.make_request(
        "POST", "/v1/diffusion/training/jobs",
        data={
            "batch": bid, "output_name": out, "steps": 6, "batch_size": 1,
            "rank": 4, "alpha": 4, "resolution": 256, "caption_dropout": 0.0,
            "seed": 1234, "checkpoint_every_epochs": 1, "checkpoint_keep": 1,
            "force_cpu": True, "base_model": _KREA2_MODEL_FILE,
        },
        timeout=120,
    )
    assert r.status_code == 202, r.body
    jid = r.body["id"]

    deadline = time.time() + 7200
    body = None
    while time.time() < deadline:
        body = server.make_request("GET", f"/v1/diffusion/training/jobs/{jid}").body
        assert body["epoch"] <= body["total_epochs"], body
        if body["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(5)
    assert body is not None and body["status"] == "completed", body
    assert body["step"] == 6, body
    assert body["epoch"] == 3, body
    assert body["total_epochs"] == 3, body

    # Exactly one epoch checkpoint survives, and it is the newest one.
    assert len(body["checkpoints"]) == 1, body["checkpoints"]
    assert body["checkpoints"][0].endswith("-epoch-3.gguf"), body["checkpoints"]
    loras = tmp_path / "gen" / "loras"
    epochs_on_disk = sorted(p.name for p in loras.glob(f"{out}-epoch-*.gguf"))
    assert epochs_on_disk == [f"{out}-epoch-3.gguf"], epochs_on_disk
    assert (loras / f"{out}.gguf").is_file(), sorted(p.name for p in loras.iterdir())

    # A PRUNED CHECKPOINT IS DEREGISTERED, not merely unlinked. `save_to` hands
    # every checkpoint to the model registry, so deleting the file without
    # telling the registry leaves GET /v1/diffusion/models advertising an
    # adapter a render can only discover is gone by failing to load it.
    ids = {m["id"] for m in server.make_request("GET", "/v1/diffusion/models").body["data"]}
    assert f"{out}-epoch-1.gguf" not in ids, sorted(i for i in ids if out in i)
    assert f"{out}-epoch-2.gguf" not in ids, sorted(i for i in ids if out in i)
    assert f"{out}-epoch-3.gguf" in ids, sorted(i for i in ids if out in i)
    assert f"{out}.gguf" in ids, sorted(i for i in ids if out in i)

    # This job is cache_mode "fused", so the refiner is NOT in the training
    # graph and the gate must charge nothing for it -- the other half of the
    # condition asserted in test_training_job_taps_mode_trains_end_to_end.
    assert body["memory_gate"]["refiner_bytes"] == 0, body["memory_gate"]
    assert body["memory_gate"]["text_side_bytes"] == 0, body["memory_gate"]


def test_training_job_restores_what_actually_ran(tmp_path):
    """`lora_pairs` and `training_backend` survive a restart.

    They exist so a finished job's scope claim stays CHECKABLE afterwards --
    "full" is 264 pairs on a CUDA backend, "official" is 226 -- which is worth
    nothing if every job reports 0 pairs on backend "" the moment the server is
    restarted. They were written to state.json and never read back."""
    global server
    jdir = tmp_path / "training" / "jobs" / "job_ran"
    jdir.mkdir(parents=True)
    (jdir / "state.json").write_text(json.dumps({
        "id": "job_ran", "batch": "batch_gone", "output_name": "ran",
        "status": "completed", "created": 1757200000, "finished": 1757200500,
        "step": 12, "total_steps": 12, "epoch": 3, "total_epochs": 3,
        "lora_pairs": 264, "training_backend": "CUDA0",
        "memory_gate": {"modelled_bytes": 30000000000,
                        "refiner_bytes": 9000000000,
                        "text_side_bytes": 3037600256,
                        "need_bytes": 52500000000},
        "config": {"scope": "full", "cache_mode": "taps"},
    }))

    server.models_dir = str(tmp_path)
    server.start()

    body = server.make_request("GET", "/v1/diffusion/training/jobs/job_ran").body
    assert body["status"] == "completed", body
    assert body["lora_pairs"] == 264, body
    assert body["training_backend"] == "CUDA0", body

    # The memory gate's arithmetic is part of "what actually ran" too: a job
    # that reports 9 GB of refiner working set is the record that the refiner
    # was in its training graph.
    assert body["memory_gate"]["refiner_bytes"] == 9000000000, body
    assert body["memory_gate"]["text_side_bytes"] == 3037600256, body
    assert body["memory_gate"]["need_bytes"] == 52500000000, body

    # And the sweep did not lose them on the way back out to disk either.
    st = json.loads((jdir / "state.json").read_text())
    assert st["lora_pairs"] == 264, st


# ── Aspect-ratio buckets (Task 3) ───────────────────────────────────────────


@_needs_krea2
def test_training_preprocess_records_aspect_buckets(tmp_path):
    """Preprocessing assigns each item an aspect bucket and records the set.

    THE POINT OF THE FEATURE is that a portrait plate stops being decapitated
    by a forced square centre-crop, so the assertion that matters is not that a
    "buckets" key exists (an empty list would satisfy that) but that THESE
    THREE RATIOS land on THESE THREE INDICES and that the two non-square ones
    get non-square latents:

      1024x1024 -> ratio 1.000 -> bucket 0, the square
       768x1376 -> ratio 0.558 -> bucket 5, the tall  (192x352 at res 256)
      1376x 768 -> ratio 1.792 -> bucket 6, the wide  (352x192 at res 256)

    Resolution 256 rather than the plan's 512: the bucket set is derived from
    res/32 with appended dimensions rounded to /16; the selected indices are identical, and 256
    is what every other preprocess test in this file uses because each item is
    a real VAE + Qwen3-VL encode behind a 14 GB model load.
    """
    _load_krea2(tmp_path)

    res = 256
    r = server.make_request(
        "POST", "/v1/diffusion/training/batches",
        data={"name": "buckets", "defaults": {"resolution": res}},
    )
    assert r.status_code == 200, r.body
    bid = r.body["id"]

    r = server.make_request(
        "POST", f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [
            {"image": _png_b64(1024, 1024), "caption": "a square plate"},
            {"image": _png_b64(768, 1376),  "caption": "a tall character plate"},
            {"image": _png_b64(1376, 768),  "caption": "a wide landscape plate"},
        ]},
        timeout=300,
    )
    assert r.status_code == 200, r.body
    assert r.body["count"] == 3, r.body

    r = server.make_request(
        "POST", "/v1/diffusion/training/jobs",
        data={"batch": bid, "dry_run": True, "resolution": res, "seed": 99},
        timeout=1800,
    )
    assert r.status_code == 200, r.body
    body = r.body

    plan = json.loads(Path(body["plan"]).read_text())

    # The set, in index order. Scaled from the confirmed 512 set by res/512.
    assert len(plan["buckets"]) == 7, plan["buckets"]
    assert plan["buckets"] == [
        {"w": 256, "h": 256},
        {"w": 224, "h": 288},
        {"w": 288, "h": 224},
        {"w": 192, "h": 320},
        {"w": 320, "h": 192},
        {"w": 192, "h": 352},
        {"w": 352, "h": 192},
    ], plan["buckets"]

    got = [it["bucket"] for it in plan["items"]]
    assert got == [0, 5, 6], got
    assert plan["image_preprocessing"] == body["image_preprocessing"] == "bucket-cover-v2"

    # The latent SHAPE actually followed the bucket. Without this the indices
    # above would be a label on an unchanged square crop.
    for it in plan["items"]:
        b = plan["buckets"][it["bucket"]]
        want_bytes = 16 * (b["h"] // 8) * (b["w"] // 8) * 4
        assert it["latent_bytes"] == want_bytes, (it, b)
        assert Path(body["job_dir"], it["latent"]).stat().st_size == want_bytes, it
    # ... and the two non-square ones are genuinely not square, so a fit that
    # silently fell back to the square bucket cannot pass this test.
    assert plan["items"][1]["latent_bytes"] == 16 * (352 // 8) * (192 // 8) * 4
    assert plan["items"][2]["latent_bytes"] == 16 * (192 // 8) * (352 // 8) * 4
    assert plan["items"][1]["latent_bytes"] != plan["items"][0]["latent_bytes"]


@_needs_krea2
def test_training_preprocess_square_item_is_unchanged_by_bucketing(tmp_path):
    """The pre-bucketing contract, still held for a square item.

    A plan.json written BEFORE this change has no "buckets" key and is read as
    a single square bucket (diffusion_train_plan_buckets). The observable half
    of that promise is that a square item still produces exactly the old
    artefact: bucket 0, `latent_elems` = 16*(res/8)^2, and a latent of exactly
    that many floats -- so an old cache and a new one describe the same bytes.
    """
    _load_krea2(tmp_path)

    res = 256
    r = server.make_request(
        "POST", "/v1/diffusion/training/batches",
        data={"name": "legacy-square", "defaults": {"resolution": res}},
    )
    assert r.status_code == 200, r.body
    bid = r.body["id"]
    r = server.make_request(
        "POST", f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": _png_b64(512, 512), "caption": "a red apple on a table"}]},
    )
    assert r.status_code == 200, r.body

    r = server.make_request(
        "POST", "/v1/diffusion/training/jobs",
        data={"batch": bid, "dry_run": True, "resolution": res, "seed": 5},
        timeout=1800,
    )
    assert r.status_code == 200, r.body
    body = r.body

    want_elems = 16 * (res // 8) * (res // 8)
    assert body["latent_elems"] == want_elems, body

    plan = json.loads(Path(body["plan"]).read_text())
    assert plan["latent_elems"] == want_elems, plan
    it = plan["items"][0]
    assert it["bucket"] == 0, plan
    assert plan["buckets"][0] == {"w": res, "h": res}, plan
    assert it["latent_bytes"] == want_elems * 4, it
    assert Path(body["job_dir"], it["latent"]).stat().st_size == want_elems * 4

    # A plan with the bucket keys stripped is what an old cache looks like; the
    # rest of it must still fully describe the same square geometry, because
    # that is all a pre-bucketing reader ever had.
    legacy = {k: v for k, v in plan.items() if k != "buckets"}
    legacy["items"] = [{k: v for k, v in i.items() if k != "bucket"} for i in legacy["items"]]
    assert legacy["resolution"] == res
    assert legacy["latent_elems"] == want_elems
    assert legacy["items"][0]["latent_bytes"] == want_elems * 4


# ── The memory gate sizes on the largest bucket (Task 5) ────────────────────


def _bucket_set(res):
    """Explicit expected sets for gate test resolutions, including the bucket
    larger than square; do not compute expected geometry from the server."""
    expected = {
        96: [(96,96)],  # legacy aspect dimensions would contain partial patches
        256: [(256,256),(224,288),(288,224),(192,320),(320,192),(192,352),(352,192)],
        512: [(512,512),(448,576),(576,448),(384,640),(640,384),(384,688),(688,384)],
    }
    return [{"w": w, "h": h} for w, h in expected[res]]


def _img_tokens(b):
    return (b["w"] // 16) * (b["h"] // 16)


def test_memory_gate_sizes_on_largest_bucket(tmp_path):
    """The gate must charge the WIDEST-token bucket, not the mean and not the
    first one it happens to iterate.

    Bucketing gives one job seven graph shapes. A gate that charges any bucket
    other than the largest admits a job that fits its first bucket and then
    aborts mid-training on a later one -- after the whole preprocessing pass
    has been spent. So the gate publishes WHICH bucket it charged and what the
    smallest bucket would have cost, and both are checked here:

      * `gate_bucket` is the argmax over the bucket set by image-token count,
        computed independently above. At res 256 that is 192x352 (264 tokens)
        against the square256x256 (256),224x288 (252) and192x320 (240).
      * `modelled_bytes` STRICTLY exceeds `modelled_bytes_min_bucket`. Equality
        would mean the two were computed from the same geometry, which is what
        charging a constant looks like.

    Three resolutions, including the square fallback for an unsupported patch
    grid, so a hardcoded bucket cannot pass.
    """
    global server
    server.models_dir = str(tmp_path)
    server.start()

    r = server.make_request("POST", "/v1/diffusion/training/batches", data={"name": "gate"})
    bid = r.body["id"]
    server.make_request(
        "POST", f"/v1/diffusion/training/batches/{bid}/items",
        data={"items": [{"image": _png_b64(256, 256), "caption": "c"}]},
    )

    # A stand-in base model: the job never loads it (no diffusion model is
    # resident, so the worker fails in preprocessing), it only has to exist so
    # the request-time gate has a base-weight size to add.
    stub = tmp_path / "stub-base.gguf"
    stub.write_bytes(b"GGUF" + b"\0" * 64)

    seen = []
    for res in (96, 256, 512):
        # WAIT OUT THE LATCH. This loop posts twice, and finish_job_ releases
        # the GPU LAST, after the job record is written -- so the first job can
        # already read "failed" while the latch is still held and the second
        # POST answers 409. A bare make_request here raced that window and
        # failed the run intermittently.
        r = _post_job_when_free(
            _job_body(bid, base_model="stub-base.gguf", resolution=res, force_cpu=True)
        )
        assert r.status_code == 202, r.body
        jid = r.body["id"]

        mg = server.make_request("GET", f"/v1/diffusion/training/jobs/{jid}").body["memory_gate"]

        bset = _bucket_set(res)
        want = max(bset, key=_img_tokens)
        assert mg["gate_bucket"] == want, (res, mg, bset)
        assert mg["modelled_bytes_min_bucket"] > 0, mg
        if len(bset) == 1:
            assert _img_tokens(want) == (res // 16) ** 2, (res, want)
            assert mg["modelled_bytes"] == mg["modelled_bytes_min_bucket"], (res, mg)
        else:
            assert _img_tokens(want) > (res // 16) ** 2, (res, want)
            assert mg["modelled_bytes"] > mg["modelled_bytes_min_bucket"], (res, mg)
        seen.append(mg["modelled_bytes"])

        _await_terminal(jid)

    # ...and the charge tracks the geometry rather than being a constant.
    assert seen[2] > seen[1] > seen[0], seen


@pytest.mark.parametrize("status", ["completed", "training"])
@pytest.mark.parametrize("has_telemetry", [True, False])
def test_training_latest_telemetry_survives_restart(tmp_path, status, has_telemetry):
    """Samples beyond the replay cutoff survive restore and state rewrites.
    Legacy jobs retain an absent sample rather than inventing a zero norm.
    """
    global server
    jdir = tmp_path / "training" / "jobs" / "job_telemetry"
    jdir.mkdir(parents=True)
    sample = {"step": 1200, "grad_norm": 9.25, "clip_coef": 0.125, "clipped_steps": 101}
    state = {
        "id": "job_telemetry", "status": status, "step": 1200,
        "total_steps": 1200, "output_name": "telemetry", "config": {},
    }
    if has_telemetry:
        state["telemetry"] = sample
    (jdir / "state.json").write_text(json.dumps(state))
    server.models_dir = str(tmp_path)
    server.start()
    response = server.make_request("GET", "/v1/diffusion/training/jobs/job_telemetry")
    assert response.status_code == 200, response.body
    assert response.body["status"] == ("failed" if status == "training" else "completed")
    listing = server.make_request("GET", "/v1/diffusion/training/jobs")
    assert listing.status_code == 200, listing.body
    listed = next(job for job in listing.body["jobs"] if job["id"] == "job_telemetry")
    # The running-job restart sweep rewrites state.json through job_to_json.
    persisted = json.loads((jdir / "state.json").read_text())
    for record in [response.body, listed, persisted]:
        if has_telemetry:
            assert record["telemetry"] == sample, record
        else:
            assert "telemetry" not in record, record
