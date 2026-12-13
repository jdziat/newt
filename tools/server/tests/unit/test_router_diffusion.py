"""
Router mode tests for diffusion/video endpoints.

These tests verify that diffusion and video endpoints are properly routed
in router mode, even when no diffusion model is configured.
"""

import os
import re
from pathlib import Path

import pytest
from utils import *

server: ServerProcess


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.router()


def test_router_images_generations_endpoint_exists():
    """Verify /v1/images/generations endpoint exists in router mode."""
    global server
    server.start()

    # Request without specifying a model should return an error about missing model
    # (not 404, which would indicate the endpoint doesn't exist)
    res = server.make_request(
        "POST",
        "/v1/images/generations",
        data={
            "prompt": "a cat",
            "size": "512x512",
        },
    )

    # Endpoint should exist (not 404) but may return error due to no diffusion model.
    assert res.status_code != 404, "Endpoint should exist in router mode"
    # 503 is the documented no-diffusion-model answer. This assertion used to be
    # [400, 500] and "passed" only when the suite leaked onto a production
    # server on the default :8080 that HAD diffusion models -- run with PORT set
    # to something free on dev boxes that serve production locally.
    assert res.status_code in [400, 503], f"Unexpected status: {res.status_code}"


def test_router_images_edits_endpoint_exists():
    """Verify /v1/images/edits endpoint exists in router mode."""
    global server
    server.start()

    res = server.make_request(
        "POST",
        "/v1/images/edits",
        data={
            "prompt": "make it blue",
            "image": "base64encodedimage",
        },
    )

    assert res.status_code != 404, "Endpoint should exist in router mode"


def test_router_images_status_endpoint_exists():
    """Verify /v1/images/status endpoint exists in router mode."""
    global server
    server.start()

    res = server.make_request("GET", "/v1/images/status")

    assert res.status_code != 404, "Endpoint should exist in router mode"


def test_router_videos_generations_endpoint_exists():
    """Verify /v1/videos/generations endpoint exists in router mode."""
    global server
    server.start()

    res = server.make_request(
        "POST",
        "/v1/videos/generations",
        data={
            "prompt": "a cat walking",
        },
    )

    assert res.status_code != 404, "Endpoint should exist in router mode"


def test_router_videos_from_image_endpoint_exists():
    """Verify /v1/videos/from-image endpoint exists in router mode."""
    global server
    server.start()

    res = server.make_request(
        "POST",
        "/v1/videos/from-image",
        data={
            "image": "base64encodedimage",
        },
    )

    assert res.status_code != 404, "Endpoint should exist in router mode"


def test_router_videos_status_endpoint_exists():
    """Verify /v1/videos/status endpoint exists in router mode."""
    global server
    server.start()

    res = server.make_request("GET", "/v1/videos/status")

    assert res.status_code != 404, "Endpoint should exist in router mode"


def test_router_images_with_model_param():
    """Verify model parameter is accepted in image generation request."""
    global server
    server.start()

    # Request with a non-existent diffusion model
    res = server.make_request(
        "POST",
        "/v1/images/generations",
        data={
            "model": "non-existent-diffusion-model",
            "prompt": "a cat",
            "size": "512x512",
        },
    )

    # Should return error about model not found, not 404
    assert res.status_code != 404
    # Check for error response structure
    assert "error" in res.body or res.status_code in [400, 500]


# ── Parameter honesty on /v1/images/generations ──────────────────────────────
#
# The defect these pin (found 2026-08-31, FLUX.2 Klein rollout): a request
# carrying {"width": 768, "height": 768} rendered at the DEFAULT 512x512 with
# no error and no warning -- the endpoint only read the OpenAI-style "size"
# string and silently dropped every key it did not know. width/height is the
# natural guess (the RESPONSES report width/height as integers), so the trap
# was armed for every client. Same disease as the resolved-model shrug this
# handler already refuses ("AN UNRESOLVABLE `model` IS A 400, NOT A SHRUG").
#
# All four run in router mode with no diffusion model: the validation under
# test happens BEFORE model resolution, so a validation failure must be a 400
# that names the offending key -- and a validation PASS must fall through to
# the model-resolution error, never to a size complaint.

def test_router_images_unknown_key_is_a_400_naming_the_key():
    """A key the endpoint does not read must be refused, not dropped."""
    global server
    server.start()

    res = server.make_request(
        "POST",
        "/v1/images/generations",
        data={"prompt": "a cat", "widht": "768x768"},  # the classic typo
    )
    assert res.status_code == 400, f"unknown key must 400, got {res.status_code}"
    msg = str(res.body)
    assert "widht" in msg, f"the refusal must NAME the unknown key: {msg}"


def test_router_images_width_without_height_is_a_400():
    """width/height are a pair; half a geometry is a refusal, not a default."""
    global server
    server.start()

    res = server.make_request(
        "POST",
        "/v1/images/generations",
        data={"prompt": "a cat", "width": 768},
    )
    assert res.status_code == 400, f"half a pair must 400, got {res.status_code}"
    msg = str(res.body)
    assert "width" in msg and "height" in msg, f"must name the pair rule: {msg}"


def test_router_images_width_height_conflicting_with_size_is_a_400():
    """Two geometries in one request is a contradiction, not a precedence rule."""
    global server
    server.start()

    res = server.make_request(
        "POST",
        "/v1/images/generations",
        data={"prompt": "a cat", "width": 768, "height": 768, "size": "512x512"},
    )
    assert res.status_code == 400, f"conflict must 400, got {res.status_code}"
    msg = str(res.body)
    assert "768" in msg and "512" in msg, f"must name both geometries: {msg}"


def test_router_images_width_height_pair_is_accepted():
    """The natural request shape must pass validation.

    In router mode there is no diffusion model, so success here is falling
    through to the MODEL error -- the failure must not be about geometry.
    """
    global server
    server.start()

    res = server.make_request(
        "POST",
        "/v1/images/generations",
        data={"prompt": "a cat", "width": 768, "height": 768},
    )
    msg = str(res.body)
    assert "width" not in msg and "size" not in msg, (
        f"width+height is a legal geometry; the error may only be about the "
        f"missing model: {msg}"
    )


# ── Video model lifecycle contract (async load + poll) ───────────────────────

def test_video_models_status_reports_lifecycle_shape():
    """The poll endpoint answers with the full lifecycle snapshot even on a
    server with nothing loaded -- state, instance identity, frames block."""
    global server
    server.start()

    res = server.make_request("GET", "/v1/videos/models/status")
    assert res.status_code == 200
    body = res.body
    assert body["state"] in ("unloaded", "loading", "ready", "failed")
    assert body["state"] == "unloaded", "a fresh router server has an empty video slot"
    assert body["error"] is None
    assert "instance" in body and "machine" in body["instance"] and "port" in body["instance"]
    assert body["instance"]["machine"], "instance identity must be non-empty for lease coordination"
    assert "frames" in body
    # THE ADAPTER KEYS ARE ALWAYS PRESENT, null when none is merged. Absent
    # would read as "unknown", and this is the route a client polls after
    # reloading with an adapter to confirm the merge took; the HTTP contract
    # run on a GPU host found the merge applied and this route silent.
    assert "lora" in body and body["lora"] is None, body
    assert "lora_scale" in body and body["lora_scale"] is None, body


def test_server_starts_without_models_dir_and_reports_ltx2_training_unconfigured():
    """A server started with no --models-dir must START. The LTX-2.5 training
    routes used to call fs::absolute("") and fs::create_directories in their
    constructor, which threw an uncaught filesystem_error and aborted the whole
    process before it listened -- so every text-only deployment and every unit
    test that did not set models_dir died at startup with rc -6.

    With no models directory there is nowhere to keep jobs, so the routes
    report not_configured and answer their listing with nothing, rather than
    taking the server down."""
    global server
    assert not server.models_dir, "this test is about the flag being ABSENT"
    server.start()

    res = server.make_request("GET", "/health")
    assert res.status_code == 200, res.body

    res = server.make_request("GET", "/v1/videos/training/capabilities")
    assert res.status_code == 200, res.body
    assert res.body["training_enabled"] is False, res.body
    assert res.body["status"] == "not_configured", res.body
    assert "models-dir" in res.body["reason"], res.body

    res = server.make_request("GET", "/v1/videos/training/jobs")
    assert res.status_code == 200, res.body
    assert res.body["data"] == [], res.body


def test_video_models_unload_is_idempotent_and_refuses_during_a_load(monkeypatch):
    """POST /v1/videos/models/unload releases the slot without a restart.

    Before this route the only way to give back a resident video model (tens of
    GB, possibly with an adapter merged that cannot be un-merged) was to bounce
    the process, which drops every other model on the host.

    Two properties. Unloading an EMPTY slot is a 200 that says nothing was
    loaded: the caller's goal is an empty slot and it has one. And an unload
    that lands while a load holds the device is a 409, never a free of weights
    something is about to read."""
    import threading
    import time

    global server
    stall_ms = 3000
    monkeypatch.setenv("LLAMA_TEST_VIDEO_LOAD_STALL_MS", str(stall_ms))
    server.start()

    # Empty slot: idempotent 200, and the status agrees.
    res = server.make_request("POST", "/v1/videos/models/unload", data={})
    assert res.status_code == 200, res.body
    assert res.body["state"] == "unloaded", res.body
    assert res.body["model_loaded"] is False, res.body
    assert res.body["unloaded"] is None, res.body
    assert res.body["lora"] is None, res.body
    st = server.make_request("GET", "/v1/videos/models/status").body
    assert st["state"] == "unloaded", st

    # A load in flight (it will 404, but the claim precedes the lookup) makes
    # unload a 409 naming what holds the device.
    out = {}

    def run():
        out["r"] = server.make_request("POST", "/v1/videos/models/load", data={"model": "nonexistent.gguf"})

    t = threading.Thread(target=run, daemon=True)
    t.start()
    time.sleep(0.75)  # inside the stall, clear of both edges
    try:
        res = server.make_request("POST", "/v1/videos/models/unload", data={})
        assert res.status_code == 409, res.body
        assert "video model load" in res.body["error"]["message"], res.body
    finally:
        t.join(timeout=stall_ms / 1000 + 20)
    assert out["r"].status_code == 404, out["r"].body

    # Once the load has answered, the slot is free again and unload is a 200.
    res = server.make_request("POST", "/v1/videos/models/unload", data={})
    assert res.status_code == 200, res.body


def test_video_generation_continue_is_validated_by_name(tmp_path):
    """`continue: true` chains a clip onto the previous LTX-2.5 render's latent
    tail. With no render behind it the request is refused by name (409), and
    the status route reports carry_frames: 0. A non-boolean is a 400."""
    global server
    _write_stub_gguf(tmp_path / "ltx-stub.gguf", "ltxv")
    server.models_dir = str(tmp_path)
    server.start()
    st = server.make_request("GET", "/v1/videos/models/status").body
    assert st["carry_frames"] == 0, st
    res = server.make_request("POST", "/v1/videos/generations",
                              data={"model": "ltx-stub.gguf", "prompt": "a", "frames": 8, "continue": "yes"})
    assert res.status_code == 400, res.body
    assert "continue" in res.body["error"]["message"], res.body
    res = server.make_request("POST", "/v1/videos/generations",
                              data={"model": "ltx-stub.gguf", "prompt": "a", "frames": 8, "continue": True})
    assert res.status_code == 409, res.body
    assert "no previous LTX-2.5 render" in res.body["error"]["message"], res.body


def test_image_history_bulk_delete_route_exists():
    """DELETE /v1/images/history forgets every image generation (artifacts and
    rows) and answers 200 with a count, on a server with no database and
    nothing stored. The gallery's "Clear images" uses it: a per-row delete
    404'd on a row whose artifacts were gone and aborted the clear."""
    global server
    server.start()
    # UNCONFIRMED IS REFUSED AND DELETES NOTHING. On 2026-09-15 this route was
    # called on three production hosts as a "does it answer" probe and removed
    # every image generation on all of them, unrecoverably.
    res = server.make_request("DELETE", "/v1/images/history", data={})
    assert res.status_code == 400, res.body
    assert "confirm=delete-all" in res.body["error"]["message"], res.body
    assert "Nothing was deleted" in res.body["error"]["message"], res.body

    res = server.make_request("DELETE", "/v1/images/history?confirm=delete-all", data={})
    assert res.status_code == 200, res.body
    assert res.body["deleted"] == 0, res.body
    # A malformed single id is still refused by name.
    res = server.make_request("DELETE", "/v1/images/generations/not-an-id", data={})
    assert res.status_code == 400, res.body


def test_video_history_delete_routes_validate_then_need_a_database():
    """DELETE /v1/videos/history/:id and DELETE /v1/videos/history exist and
    answer the way GET /v1/videos/history does without a database: 501, not
    404. A malformed id is refused (400) before the database is consulted,
    like the image delete route. Before these routes the video sidebar's
    "Clear all" was local-only and every video came back on reload."""
    global server
    server.start()

    res = server.make_request("DELETE", "/v1/videos/history/not-a-video-id", data={})
    assert res.status_code == 400, res.body
    res = server.make_request("DELETE", "/v1/videos/history/vid-abc123", data={})
    assert res.status_code == 501, res.body
    # Unconfirmed is refused before anything else is considered, database or not.
    res = server.make_request("DELETE", "/v1/videos/history", data={})
    assert res.status_code == 400, res.body
    assert "confirm=delete-all" in res.body["error"]["message"], res.body
    res = server.make_request("DELETE", "/v1/videos/history?confirm=delete-all", data={})
    assert res.status_code == 501, res.body
    # Parity with the read side of the same contract.
    res = server.make_request("GET", "/v1/videos/history")
    assert res.status_code == 501, res.body


def test_video_models_unload_clears_a_failed_verdict(tmp_path):
    """After a load FAILS, the status keeps the terminal error so a poller sees
    it. An explicit unload is the caller asking for an empty slot, so the status
    must then say `unloaded` with no error: before this, unload answered 200
    "unloaded" while status kept saying "failed" with the stale message."""
    import time

    global server
    _write_stub_gguf(tmp_path / "ltx-stub.gguf", "ltxv")
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request("POST", "/v1/videos/models/load", data={"model": "ltx-stub.gguf"})
    assert res.status_code in (202, 500), res.body
    deadline = time.time() + 60
    st = None
    while time.time() < deadline:
        st = server.make_request("GET", "/v1/videos/models/status").body
        if st["state"] in ("failed", "ready"):
            break
        time.sleep(0.2)
    assert st is not None and st["state"] == "failed", st
    assert st.get("error"), st

    res = server.make_request("POST", "/v1/videos/models/unload", data={})
    assert res.status_code == 200, res.body
    st = server.make_request("GET", "/v1/videos/models/status").body
    assert st["state"] == "unloaded", st
    assert not st.get("error"), st


def test_video_models_load_requires_model_field():
    global server
    server.start()

    res = server.make_request("POST", "/v1/videos/models/load", data={})
    assert res.status_code == 400
    assert "model" in str(res.body)


def test_video_models_load_lora_is_validated_by_name(tmp_path):
    """`lora` and `lora_scale` on the video load route are validated BEFORE the
    model is touched, and a wrong JSON type is a 400 naming the field.

    A merge is irreversible and a merged model is indistinguishable from the
    base by inspection, so an adapter the server silently dropped is the worst
    outcome this route can have: the caller gets a 202, the base model loads,
    and every render afterwards looks like an adapter that does nothing.
    `json_value` falls back to its default on a type mismatch, so before this
    `{"lora": 5}` meant "no adapter" and `{"lora_scale": "0.5"}` meant 1.0."""
    global server
    _lora_test_dir(tmp_path)
    _write_stub_lora_gguf(tmp_path / "ltx25-lora-stub.gguf", "ltx2.5")
    server.models_dir = str(tmp_path)
    server.start()

    def load(**over):
        body = {"model": "not-a-video-model.gguf"}
        body.update(over)
        return server.make_request("POST", "/v1/videos/models/load", data=body)

    # WRONG TYPE IS A 400 NAMING THE FIELD, not a silent default. Both rows
    # would otherwise reach the model lookup and answer 404 for the model,
    # which is how a dropped adapter hides behind an unrelated error.
    for field, value in (("lora", 5), ("lora", True), ("lora_scale", "0.5"), ("lora_scale", [1])):
        res = load(**{field: value})
        assert res.status_code == 400, (field, value, res.body)
        msg = res.body["error"]["message"]
        assert field in msg, (field, value, res.body)
        assert "not-a-video-model" not in msg, (field, value, "the lora check must run before the model lookup")

    # Range: negative and non-finite scales are refused by name.
    res = load(lora_scale=-0.5)
    assert res.status_code == 400 and "lora_scale" in res.body["error"]["message"], res.body

    # Unknown adapter is a 404 pointing at the catalogue.
    res = load(lora="nope-lora.gguf")
    assert res.status_code == 404, res.body
    assert "/v1/diffusion/models" in res.body["error"]["message"], res.body

    # Not a LoRA at all.
    res = load(lora="krea2-stub.gguf")
    assert res.status_code == 400 and "not a LoRA" in res.body["error"]["message"], res.body

    # A LoRA for the wrong architecture names the architecture and the converter.
    res = load(lora="flux-lora-stub.gguf")
    assert res.status_code == 400, res.body
    msg = res.body["error"]["message"]
    assert "flux" in msg and "ltx25" in msg, res.body

    # An LTX-2.5 adapter passes the adapter checks; what fails next is the
    # model lookup, which proves the lora path was accepted rather than that
    # the whole request short-circuited on something else.
    res = load(lora="ltx25-lora-stub.gguf", lora_scale=0.7)
    assert res.status_code == 404, res.body
    assert "not-a-video-model" in res.body["error"]["message"], res.body


def test_video_models_load_unknown_is_404_with_catalogue_pointer():
    global server
    server.start()

    res = server.make_request("POST", "/v1/videos/models/load", data={"model": "not-a-model.gguf"})
    assert res.status_code == 404
    assert "/v1/diffusion/models" in str(res.body), "the refusal must point at the catalogue"


# ── Per-model capability contract (Task 4) ───────────────────────────────────
#
# The defect these pin (2026-09-05): the web UI sent a reference image while
# Krea-2-Turbo was loaded. Krea-2-Turbo is a single-stream DiT with no U-Net,
# so /v1/images/edits fell through to the generic img2img path, got a nullptr
# back, and answered HTTP 500 "Image editing failed" -- a server bug's error
# message for a request that was never supportable. The contract is now
# published per model on /v1/diffusion/models and enforced with a 400.
#
# WHAT IS *NOT* COVERED HERE, and why: exercising the 400 itself, or a
# two-image Klein request, needs a LOADED diffusion model, and this suite has
# no diffusion weights (router mode loads none, and the smallest real image
# model is gigabytes). The capability table itself is covered exhaustively in
# C++ by tests/test-diffusion.cpp::test_type_capabilities, including every
# enum value; what is testable over HTTP -- the published contract, the
# serializer, and the request-shape documentation -- is covered below.


def _write_stub_gguf(path, arch: str, tensor_names=()) -> None:
    """Write a tiny GGUF whose metadata is its architecture, plus named tensors.

    The registry inspects GGUF metadata without loading weights, so this is
    enough to make a model appear in /v1/diffusion/models with a real
    architecture string -- and it costs a few hundred bytes instead of
    gigabytes.

    `tensor_names` exists because some architectures are only distinguishable by
    a TENSOR NAME, not by any metadata string: a FLUX.2 Klein GGUF says
    `diffusion.type = "flux"` and is told apart from FLUX.1 by carrying
    `double_stream_modulation_img.lin.weight`. Each name becomes a 1-element F32
    tensor, which is all the detector reads.
    """
    import struct

    ALIGN = 32

    def _str(s: str) -> bytes:
        b = s.encode()
        return struct.pack("<Q", len(b)) + b

    kvs = {"general.architecture": arch, "diffusion.type": arch}
    out = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensor_names))
    out += struct.pack("<Q", len(kvs))
    for k, v in kvs.items():
        out += _str(k) + struct.pack("<I", 8) + _str(v)  # 8 == GGUF_TYPE_STRING

    # Tensor infos: name, n_dims, dims[], type (0 == F32), byte offset into the
    # data section. Offsets must be alignment-multiples.
    for i, name in enumerate(tensor_names):
        out += _str(name)
        out += struct.pack("<I", 1)          # n_dims
        out += struct.pack("<Q", 1)          # ne[0]
        out += struct.pack("<I", 0)          # GGML_TYPE_F32
        out += struct.pack("<Q", i * ALIGN)  # offset

    while len(out) % ALIGN:
        out += b"\x00"

    # Data section: one aligned slot per tensor.
    for _ in tensor_names:
        out += struct.pack("<f", 0.0) + b"\x00" * (ALIGN - 4)

    path.write_bytes(out)


def test_diffusion_models_publish_per_model_capabilities(tmp_path):
    """Every image entry says what this server can do with it, unloaded."""
    global server
    _write_stub_gguf(tmp_path / "krea2-stub.gguf", "krea2")
    _write_stub_gguf(tmp_path / "qwen-image-stub.gguf", "qwen_image")
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request("GET", "/v1/diffusion/models")
    assert res.status_code == 200
    by_id = {m["id"]: m for m in res.body["data"]}

    assert "krea2-stub.gguf" in by_id, f"stub not catalogued: {list(by_id)}"
    krea2 = by_id["krea2-stub.gguf"]["capabilities"]
    assert krea2 == {
        "txt2img": True,
        "edit": False,
        "max_reference_images": 0,
        "lora": True,
    }, f"Krea-2-Turbo is text-to-image only, and merges a LoRA at load: {krea2}"

    assert "qwen-image-stub.gguf" in by_id, f"stub not catalogued: {list(by_id)}"
    qwen = by_id["qwen-image-stub.gguf"]["capabilities"]
    assert qwen == {
        "txt2img": True,
        "edit": True,
        "max_reference_images": 1,
        # Qwen-Image's load branch returns before any merge, so a `lora` on a
        # request for it is refused rather than accepted and ignored.
        "lora": False,
    }, f"Qwen-Image has a single-init-image img2img path: {qwen}"


def test_diffusion_models_capabilities_use_the_loader_detection(tmp_path):
    """Klein must list 4 references, not FLUX.1's 1.

    A FLUX.2 Klein GGUF carries `diffusion.type = "flux"`. The loader refines
    that to FLUX2_KLEIN from a tensor name (`double_stream_modulation_img.
    lin.weight`, the shared modulation FLUX.1 does not have) and the edits
    endpoint checks the LOADED type -- so a real Klein model accepts 2 (and up
    to 4) reference images while the listing, built from the architecture
    string alone, advertised `max_reference_images: 1`. The web UI renders
    reference slots from that number, so it offered one slot for a model that
    takes four.

    The plain-FLUX stub is the control: same architecture string, no Klein
    tensor, and it must still publish FLUX.1's capabilities. Without it this
    test would also pass if the fix simply mapped every "flux" to Klein.
    """
    global server
    _write_stub_gguf(
        tmp_path / "klein-stub.gguf",
        "flux",
        tensor_names=("double_blocks.0.img_attn.qkv.weight",
                      "double_stream_modulation_img.lin.weight"),
    )
    _write_stub_gguf(
        tmp_path / "flux1-stub.gguf",
        "flux",
        tensor_names=("double_blocks.0.img_attn.qkv.weight",),
    )
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request("GET", "/v1/diffusion/models")
    assert res.status_code == 200
    by_id = {m["id"]: m for m in res.body["data"]}

    assert "klein-stub.gguf" in by_id, f"stub not catalogued: {list(by_id)}"
    klein = by_id["klein-stub.gguf"]["capabilities"]
    assert klein == {
        "txt2img": True,
        "edit": True,
        "max_reference_images": 4,
        "lora": False,
    }, f"a Klein-shaped GGUF must advertise 4 reference images: {klein}"

    assert "flux1-stub.gguf" in by_id, f"stub not catalogued: {list(by_id)}"
    flux1 = by_id["flux1-stub.gguf"]["capabilities"]
    assert flux1 == {
        "txt2img": True,
        "edit": True,
        "max_reference_images": 1,
        # FLUX.1 falls through to the generic merge in
        # llama_diffusion_create(); Klein returns before it.
        "lora": True,
    }, f"plain FLUX.1 keeps its single init image: {flux1}"


def test_diffusion_models_video_entries_keep_their_own_capabilities(tmp_path):
    """The image contract must not overwrite the video capability block."""
    global server
    _write_stub_gguf(tmp_path / "wan-stub.gguf", "wan")
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request("GET", "/v1/diffusion/models")
    assert res.status_code == 200
    by_id = {m["id"]: m for m in res.body["data"]}
    assert "wan-stub.gguf" in by_id, f"stub not catalogued: {list(by_id)}"

    caps = by_id["wan-stub.gguf"]["capabilities"]
    assert "text_to_video" in caps, f"video entries keep the video block: {caps}"
    assert "txt2img" not in caps, f"the image block must not clobber it: {caps}"


def test_images_edits_checks_the_loaded_model_before_the_capability(tmp_path):
    """Ordering: with nothing loaded the answer is still 503, not a 400.

    The capability refusal is about the LOADED model, so it cannot fire on a
    server that has no model -- otherwise "no model" would be reported as
    "this model cannot edit".
    """
    global server
    server.start()

    res = server.make_request(
        "POST",
        "/v1/images/edits",
        data={"prompt": "make it blue", "images": ["Zm9v"]},
    )
    assert res.status_code == 503, f"no model loaded is a 503: {res.status_code}"
    assert "unsupported_operation" not in str(res.body)


def test_openapi_documents_multi_reference_edits():
    """The served contract carries images[] and the named refusal."""
    global server
    server.start()

    res = server.make_request("GET", "/openapi.json")
    assert res.status_code == 200
    spec = res.body

    schema = spec["components"]["schemas"]["ImageEditRequest"]
    assert "images" in schema["properties"], "images[] must be documented"
    assert schema["properties"]["images"]["type"] == "array"
    assert "image" in schema["properties"], "the one-element alias stays documented"
    assert schema["required"] == ["prompt"], (
        "'image' is no longer required on its own -- 'images' may carry it"
    )

    edits = spec["paths"]["/v1/images/edits"]["post"]
    assert "unsupported_operation" in edits["responses"]["400"]["description"], (
        "the text-to-image-only refusal must be documented on the 400"
    )


def test_openapi_documents_model_capabilities():
    """/v1/diffusion/models entries document the capability object."""
    global server
    server.start()

    res = server.make_request("GET", "/openapi.json")
    assert res.status_code == 200
    item = res.body["paths"]["/v1/diffusion/models"]["get"]["responses"]["200"][
        "content"
    ]["application/json"]["schema"]["properties"]["data"]["items"]
    caps = item["properties"]["capabilities"]["properties"]
    assert set(caps) == {"txt2img", "edit", "max_reference_images", "lora"}, (
        f"the published capability shape must match the server's: {list(caps)}"
    )


# ── The two architecture-string tables must agree ────────────────────────────
#
# There are two independent lists of architecture strings:
#   category_from_architecture()      in tools/server/server-diffusion-models.cpp
#   diffusion_type_from_architecture() in tools/server/server-diffusion.cpp
# The first decides whether a GGUF is catalogued at all and under which
# category; the second decides which capabilities are published for it. They
# drift silently in opposite ways -- a string only the first knows publishes
# all-false capabilities for a real image model, and a string only the second
# knows drops the model out of /v1/diffusion/models entirely (which is exactly
# what hid every flux2_klein / flux2_dev / flux_kontext / qwen_image_edit
# model). This test reads BOTH tables out of the sources and requires them to
# name the same image architectures.

_REPO_ROOT = Path(__file__).resolve().parents[4]

# Types the enum treats as video; anything else a string maps to is an image
# type for the purposes of this test.
_VIDEO_TYPE_NAMES = {
    "LLAMA_DIFFUSION_WAN",
    "LLAMA_DIFFUSION_WAN_MOE",
    "LLAMA_DIFFUSION_HUNYUAN_VIDEO",
    "LLAMA_DIFFUSION_LTX_VIDEO",
    "LLAMA_DIFFUSION_MOCHI",
    "LLAMA_DIFFUSION_OPENSORA",
    "LLAMA_DIFFUSION_LATTE",
    "LLAMA_DIFFUSION_MODELSCOPE",
}

# Generic converter labels that name no architecture. They are catalogued as
# image models on purpose so the file is visible, and the type table answers
# UNKNOWN for them on purpose so their published capabilities are all false.
_AMBIGUOUS_ARCHS = {"diffusion", "diffusion-dit", "diffusion-unet"}


def _category_table_image_archs() -> set:
    src = (_REPO_ROOT / "tools/server/server-diffusion-models.cpp").read_text()
    body = src[src.index("static diffusion_model_category category_from_architecture"):]
    block = body[: body.index("return DIFFUSION_MODEL_IMAGE;")]
    block = block[block.index("Image model architectures"):]
    return set(re.findall(r'arch == "([^"]+)"', block))


def _type_table_image_archs() -> set:
    src = (_REPO_ROOT / "tools/server/server-diffusion.cpp").read_text()
    body = src[src.index("static enum llama_diffusion_type diffusion_type_from_architecture"):]
    body = body[: body.index("\n}\n")]
    out = set()
    # One `if (a == "x" || ...) { return LLAMA_DIFFUSION_Y; }` per type,
    # matched across line continuations.
    for cond, type_name in re.findall(
        r"if \((.*?)\)\s*\{\s*return (LLAMA_DIFFUSION_\w+);", body, re.S
    ):
        if type_name in _VIDEO_TYPE_NAMES or type_name.endswith("_UNKNOWN"):
            continue
        out.update(re.findall(r'a == "([^"]+)"', cond))
    assert out, "failed to parse the type table -- did the function shape change?"
    return out


def test_arch_tables_agree_on_image_models():
    """Neither table may know an image architecture the other does not."""
    category_archs = _category_table_image_archs() - _AMBIGUOUS_ARCHS
    type_archs = _type_table_image_archs()

    only_category = sorted(category_archs - type_archs)
    only_type = sorted(type_archs - category_archs)
    assert not only_category, (
        f"catalogued as image models but mapped to no type, so their published "
        f"capabilities are all false: {only_category}"
    )
    assert not only_type, (
        f"mapped to an image type but not catalogued as image models, so they "
        f"are dropped from /v1/diffusion/models entirely: {only_type}"
    )


def test_every_image_arch_is_catalogued_with_capabilities(tmp_path):
    """The agreement above, observed end to end on real HTTP output."""
    global server
    archs = sorted(_type_table_image_archs() | _AMBIGUOUS_ARCHS)
    for arch in archs:
        _write_stub_gguf(tmp_path / f"arch-{arch.replace('/', '_')}.gguf", arch)
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request("GET", "/v1/diffusion/models")
    assert res.status_code == 200
    by_arch = {m["architecture"]: m for m in res.body["data"]}

    missing = [a for a in archs if a not in by_arch]
    assert not missing, f"dropped from the catalogue: {missing}"

    for arch in archs:
        entry = by_arch[arch]
        assert entry["category"] == "image", f"{arch}: category {entry['category']}"
        caps = entry["capabilities"]
        assert set(caps) == {"txt2img", "edit", "max_reference_images", "lora"}
        if arch in _AMBIGUOUS_ARCHS:
            assert caps["txt2img"] is False, (
                f"{arch} names no architecture; it must promise nothing: {caps}"
            )
        else:
            assert caps["txt2img"] is True, f"{arch}: not mapped to a type: {caps}"

    # The Klein contract, over HTTP rather than only in C++: four references.
    klein = by_arch["flux2_klein"]["capabilities"]
    assert klein == {
        "txt2img": True,
        "edit": True,
        "max_reference_images": 4,
        "lora": False,
    }, f"FLUX.2 Klein takes up to 4 reference images: {klein}"

    # And the type this whole task exists for, on the same response.
    krea2 = by_arch["krea2"]["capabilities"]
    assert krea2 == {
        "txt2img": True,
        "edit": False,
        "max_reference_images": 0,
        "lora": True,
    }, f"Krea-2-Turbo is text-to-image only: {krea2}"


# ── Per-request LoRA selection (Task 22) ─────────────────────────────────────
#
# Merge-on-load is the only LoRA mechanism this tree has: the adapter is folded
# into the weights while the model file is read. Two consequences shape every
# test below.
#
#   1. A LoRA that does not fit the base model matches NO tensor and merges
#      NOTHING. Accepting it would render the base model and report success --
#      the same silent substitution the unknown-`model` 400 exists to stop. So
#      compatibility is refused up front, by name, from metadata read at scan.
#   2. `capabilities.lora` is not "LoRAs exist for this architecture". It is
#      "THIS type's load path calls llama_lora_apply". Most DiT branches of
#      llama_diffusion_load_unified() return before the generic merge hook,
#      so they would accept `lora_path` and ignore it -- which is exactly what
#      Krea-2 did until this task.
#
# None of this needs weights: the refusals all happen before a byte of tensor
# data is read, which is why they are testable in router mode with stub GGUFs.


def _write_stub_lora_gguf(path, base_arch: str, rank: int = 32, in_context: bool = False) -> None:
    """A tiny GGUF the registry will catalogue as a LoRA for `base_arch`.

    Task 21's converter writes `general.architecture = "lora"` plus
    `lora.name` / `lora.base_arch` / `lora.rank` / `lora.alpha`; the registry
    reads base_arch and rank without touching tensor data, and those are what
    the compatibility refusal is computed from. The real adapters are 200-450
    MB, so the server suite uses this instead.

    THE KV TYPES MATCH THE REAL CONVERTER EXACTLY, and that is not cosmetic.
    src/llama-lora.cpp reads `lora.rank` with gguf_get_val_i32 and
    `lora.alpha` with gguf_get_val_f32, and ggml's typed getters GGML_ASSERT on
    a type mismatch -- which aborts the process, it does not return an error. An
    earlier version of this helper wrote rank as UINT32 and took the whole
    server down the first time a real model actually tried to merge it. A stub
    that is wrong about the interface tests the wrong interface.
    """
    import struct

    ALIGN = 32

    def _str(s: str) -> bytes:
        b = s.encode()
        return struct.pack("<Q", len(b)) + b

    out = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0)  # no tensors
    kv_str = {
        "general.architecture": "lora",
        "lora.name": path.stem,
        "lora.base_arch": base_arch,
    }
    out += struct.pack("<Q", len(kv_str) + 2 + (1 if in_context else 0))
    for k, v in kv_str.items():
        out += _str(k) + struct.pack("<I", 8) + _str(v)  # 8 == GGUF_TYPE_STRING
    out += _str("lora.rank") + struct.pack("<I", 5) + struct.pack("<i", rank)  # 5 == INT32
    out += _str("lora.alpha") + struct.pack("<I", 6) + struct.pack("<f", float(rank))  # 6 == FLOAT32
    if in_context:
        # 7 == GGUF_TYPE_BOOL, one byte. convert-lora.py --in-context writes
        # exactly this, and it is what makes a Krea-2 model take reference
        # images at all -- the registry reads it at scan, the server reads it
        # again from the merged file.
        out += _str("lora.in_context") + struct.pack("<I", 7) + struct.pack("<?", True)
    while len(out) % ALIGN:
        out += b"\x00"
    path.write_bytes(out)


def _lora_test_dir(tmp_path):
    """A krea2 image model, a krea2 LoRA, and a LoRA for a different arch."""
    _write_stub_gguf(tmp_path / "krea2-stub.gguf", "krea2")
    _write_stub_gguf(tmp_path / "sd15-stub.gguf", "sd15")
    _write_stub_lora_gguf(tmp_path / "krea2-lora-stub.gguf", "krea2")
    _write_stub_lora_gguf(tmp_path / "flux-lora-stub.gguf", "flux")
    _write_stub_lora_gguf(tmp_path / "krea2-incontext-stub.gguf", "krea2", in_context=True)
    return tmp_path


def test_diffusion_models_list_loras_with_their_base_arch(tmp_path):
    """A LoRA row says which architecture it was trained against."""
    global server
    _lora_test_dir(tmp_path)
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request("GET", "/v1/diffusion/models?category=lora")
    assert res.status_code == 200
    by_id = {m["id"]: m for m in res.body["data"]}

    assert set(by_id) == {
        "krea2-lora-stub.gguf",
        "flux-lora-stub.gguf",
        "krea2-incontext-stub.gguf",
    }, f"?category=lora must return exactly the LoRA rows: {list(by_id)}"
    assert by_id["krea2-lora-stub.gguf"]["lora_base_arch"] == "krea2"
    assert by_id["flux-lora-stub.gguf"]["lora_base_arch"] == "flux"
    assert by_id["krea2-lora-stub.gguf"]["lora_rank"] == 32

    # Nothing is loaded, so nothing is compatible RIGHT NOW -- and the field
    # must still be present, because "absent" would read as "unknown".
    for row in by_id.values():
        assert row["lora_compatible"] is False, (
            f"no image model is loaded, so no LoRA is usable: {row}"
        )


def test_diffusion_models_list_publishes_lora_in_context(tmp_path):
    """A LoRA row says whether it is an IN-CONTEXT adapter.

    This is the flag a client needs BEFORE anything is merged: Krea-2 takes
    reference images only through such an adapter, and merging one is a 15 GB
    reload, so "which adapters would give me reference slots?" has to be
    answerable from the listing alone. The loaded model's own `capabilities`
    stay the thing the server enforces on -- this is what lets a UI offer the
    control in the first place.
    """
    global server
    _lora_test_dir(tmp_path)
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request("GET", "/v1/diffusion/models?category=lora")
    assert res.status_code == 200
    by_id = {m["id"]: m for m in res.body["data"]}

    assert by_id["krea2-incontext-stub.gguf"]["lora_in_context"] is True, (
        f"an adapter with lora.in_context=true must say so: "
        f"{by_id['krea2-incontext-stub.gguf']}"
    )
    # PRESENT AND FALSE, never absent: absent would read as "unknown", and a
    # client that treats unknown as yes offers a control the server refuses.
    for other in ("krea2-lora-stub.gguf", "flux-lora-stub.gguf"):
        assert by_id[other]["lora_in_context"] is False, (
            f"an ordinary adapter must publish the flag as false: {by_id[other]}"
        )


def test_diffusion_models_list_krea2_file_is_still_txt2img_only(tmp_path):
    """The capability moves with the MERGED adapter, not with the file.

    A krea2 GGUF sitting in the models dir takes no references: nothing is
    merged into it. Publishing edit:true for the file would offer a reference
    slot for a request the server refuses.
    """
    global server
    _lora_test_dir(tmp_path)
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request("GET", "/v1/diffusion/models?category=image")
    assert res.status_code == 200
    by_id = {m["id"]: m for m in res.body["data"]}
    caps = by_id["krea2-stub.gguf"]["capabilities"]
    assert caps == {
        "txt2img": True,
        "edit": False,
        "max_reference_images": 0,
        "lora": True,
    }, f"an unloaded krea2 file has no adapter merged into it: {caps}"


def test_images_generations_unknown_lora_is_a_400_naming_it(tmp_path):
    """Same contract as an unknown `model`: refuse, and say which id."""
    global server
    _lora_test_dir(tmp_path)
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request(
        "POST",
        "/v1/images/generations",
        data={"prompt": "a cat", "lora": {"name": "not-a-lora.gguf"}},
    )
    assert res.status_code == 400, f"unknown LoRA must 400, got {res.status_code}"
    msg = str(res.body)
    assert "not-a-lora.gguf" in msg, f"the refusal must NAME the LoRA: {msg}"


def test_images_generations_incompatible_lora_is_a_400_naming_both_archs(tmp_path):
    """A flux LoRA on a krea2 model would merge nothing and render the base."""
    global server
    _lora_test_dir(tmp_path)
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request(
        "POST",
        "/v1/images/generations",
        data={
            "prompt": "a cat",
            "model": "krea2-stub.gguf",
            "lora": {"name": "flux-lora-stub.gguf"},
        },
    )
    assert res.status_code == 400, f"arch mismatch must 400, got {res.status_code}"
    msg = str(res.body)
    assert "flux" in msg and "krea2" in msg, f"must name BOTH architectures: {msg}"


def test_images_generations_lora_on_a_model_that_cannot_merge_is_a_400(tmp_path):
    """capabilities.lora false means the request is refused, not ignored.

    Qwen-Image's branch of llama_diffusion_load_unified() returns before
    the generic merge hook, so a LoRA named for it would be accepted and
    silently dropped -- a base-model render reported as a LoRA render.
    """
    global server
    _write_stub_gguf(tmp_path / "qwen-image-stub.gguf", "qwen_image")
    _write_stub_lora_gguf(tmp_path / "qwen-lora-stub.gguf", "qwen_image")
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request(
        "POST",
        "/v1/images/generations",
        data={
            "prompt": "a cat",
            "model": "qwen-image-stub.gguf",
            "lora": {"name": "qwen-lora-stub.gguf"},
        },
    )
    assert res.status_code == 400, f"unmergeable model must 400, got {res.status_code}"
    assert "capabilities.lora" in str(res.body), (
        f"the refusal must point at the published capability: {res.body}"
    )


def test_images_generations_two_loras_is_unsupported_operation(tmp_path):
    """`loras` takes exactly one entry in v1; two is refused by name."""
    global server
    _lora_test_dir(tmp_path)
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request(
        "POST",
        "/v1/images/generations",
        data={
            "prompt": "a cat",
            "loras": [{"name": "krea2-lora-stub.gguf"}, {"name": "flux-lora-stub.gguf"}],
        },
    )
    assert res.status_code == 400
    assert "unsupported_operation" in str(res.body), (
        f"stacking must be refused with the named code: {res.body}"
    )


def test_images_generations_lora_and_loras_together_is_a_400(tmp_path):
    """Two spellings of the same field in one request is a contradiction."""
    global server
    _lora_test_dir(tmp_path)
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request(
        "POST",
        "/v1/images/generations",
        data={
            "prompt": "a cat",
            "lora": {"name": "krea2-lora-stub.gguf"},
            "loras": [{"name": "krea2-lora-stub.gguf"}],
        },
    )
    assert res.status_code == 400
    msg = str(res.body)
    assert "lora" in msg and "loras" in msg, f"must name both spellings: {msg}"


def test_images_generations_loras_single_element_is_accepted(tmp_path):
    """The one-element alias resolves exactly like `lora`.

    Success here is reaching the same refusal `lora` reaches -- the arch
    mismatch -- rather than a complaint about the `loras` shape.
    """
    global server
    _lora_test_dir(tmp_path)
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request(
        "POST",
        "/v1/images/generations",
        data={
            "prompt": "a cat",
            "model": "krea2-stub.gguf",
            "loras": [{"name": "flux-lora-stub.gguf"}],
        },
    )
    assert res.status_code == 400
    msg = str(res.body)
    assert "flux" in msg and "krea2" in msg, (
        f"a one-element 'loras' must be resolved, not rejected on shape: {msg}"
    )


def test_images_generations_lora_scale_out_of_range_is_a_400(tmp_path):
    """The merge scale is bounded, and the refusal names the range."""
    global server
    _lora_test_dir(tmp_path)
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request(
        "POST",
        "/v1/images/generations",
        data={"prompt": "a cat", "lora": {"name": "krea2-lora-stub.gguf", "scale": 9.0}},
    )
    assert res.status_code == 400
    assert "'lora.scale'" in str(res.body), f"the refusal must name the field: {res.body}"


def test_images_generations_lora_requires_a_name(tmp_path):
    """A `lora` object with no name is a refusal, not a no-op."""
    global server
    _lora_test_dir(tmp_path)
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request(
        "POST", "/v1/images/generations", data={"prompt": "a cat", "lora": {"scale": 1.0}}
    )
    assert res.status_code == 400
    assert "name" in str(res.body)


def test_images_generations_unknown_key_inside_lora_is_a_400(tmp_path):
    """The same no-shrug rule applies inside the object, not just at the top."""
    global server
    _lora_test_dir(tmp_path)
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request(
        "POST",
        "/v1/images/generations",
        data={"prompt": "a cat", "lora": {"name": "krea2-lora-stub.gguf", "strength": 1.0}},
    )
    assert res.status_code == 400
    assert "strength" in str(res.body), f"the refusal must name the key: {res.body}"


def test_images_generations_lora_is_an_accepted_top_level_key(tmp_path):
    """`lora` must not trip the unknown-parameter refusal.

    Sending it with nothing loaded must fall through to the MODEL error, the
    way a valid width/height pair does -- never to "Unknown parameter 'lora'".
    """
    global server
    server.start()

    res = server.make_request(
        "POST", "/v1/images/generations", data={"prompt": "a cat", "lora": None}
    )
    assert "Unknown parameter" not in str(res.body), (
        f"'lora' is part of the request contract: {res.body}"
    )
    assert res.status_code == 503, f"no model loaded is still a 503: {res.status_code}"


def test_images_edits_accepts_the_lora_field(tmp_path):
    """/v1/images/edits reads the same field; ordering is unchanged.

    With nothing loaded the answer stays 503 -- "no model" is not reported as
    a LoRA problem.
    """
    global server
    _lora_test_dir(tmp_path)
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request(
        "POST",
        "/v1/images/edits",
        data={
            "prompt": "make it blue",
            "images": ["Zm9v"],
            "lora": {"name": "krea2-lora-stub.gguf"},
        },
    )
    assert res.status_code == 503, f"no model loaded is a 503: {res.status_code}"


def test_diffusion_lora_load_without_a_model_is_a_503(tmp_path):
    """There is nothing to merge into, and that is not a LoRA error."""
    global server
    _lora_test_dir(tmp_path)
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request(
        "POST", "/v1/diffusion/lora/load", data={"name": "krea2-lora-stub.gguf"}
    )
    assert res.status_code == 503, f"expected 503, got {res.status_code}: {res.body}"
    assert "model" in str(res.body)


def test_diffusion_lora_load_requires_a_name(tmp_path):
    global server
    _lora_test_dir(tmp_path)
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request("POST", "/v1/diffusion/lora/load", data={"scale": 1.0})
    assert res.status_code == 400
    assert "name" in str(res.body)


def test_diffusion_lora_unload_with_nothing_merged_is_a_noop(tmp_path):
    """Unload is idempotent: no LoRA merged is a 200, not an error."""
    global server
    _lora_test_dir(tmp_path)
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request("POST", "/v1/diffusion/lora/unload", data={})
    assert res.status_code == 200, f"unload must be idempotent: {res.body}"
    assert res.body["success"] is True
    assert "nothing to do" in str(res.body)


def test_openapi_documents_the_lora_request_field():
    """The served contract carries `lora` on both image endpoints."""
    global server
    server.start()

    res = server.make_request("GET", "/openapi.json")
    assert res.status_code == 200
    spec = res.body

    for schema_name in ("ImageGenerationRequest", "ImageEditRequest"):
        props = spec["components"]["schemas"][schema_name]["properties"]
        assert "lora" in props, f"{schema_name} must document the lora field"
        assert set(props["lora"]["properties"]) == {"name", "scale"}, (
            f"{schema_name}.lora shape must match the server's: {props['lora']}"
        )

    item = spec["paths"]["/v1/diffusion/models"]["get"]["responses"]["200"]["content"][
        "application/json"
    ]["schema"]["properties"]["data"]["items"]["properties"]
    assert "lora_compatible" in item, "LoRA rows publish lora_compatible"
    assert "lora_base_arch" in item, "LoRA rows publish lora_base_arch"


def test_images_generations_failed_lora_merge_is_not_a_base_model_render(tmp_path):
    """A compatible LoRA that cannot be merged must FAIL, not fall back.

    The stub GGUFs carry metadata and no weights, so validation passes (the
    architectures match, krea2 merges at load) and the actual load then fails.
    The answer must be an error naming the LoRA -- never a 200, and never a
    silent retry without the adapter, which would return a base-model render
    labelled as a LoRA render. This is the whole reason merge failures are not
    downgraded to warnings.

    The other half of the contract -- that a failed swap does not cost the
    server the model it already had -- needs a model that actually loads, so it
    lives in test_failed_swap_keeps_the_previously_loaded_model below. Here
    nothing was resident to begin with; what is checked is that the failure did
    not leave a stub advertised as loaded, and that the server is still serving.
    """
    global server
    _lora_test_dir(tmp_path)
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request(
        "POST",
        "/v1/images/generations",
        data={
            "prompt": "a cat",
            "model": "krea2-stub.gguf",
            "lora": {"name": "krea2-lora-stub.gguf", "scale": 1.0},
        },
    )
    assert res.status_code >= 400, f"a failed merge must not answer 200: {res.status_code}"
    msg = str(res.body)
    assert "krea2-lora-stub.gguf" in msg, f"the failure must name the LoRA: {msg}"

    after = server.make_request("GET", "/v1/diffusion/models")
    assert after.status_code == 200, "the server must still be serving after a failed merge"
    by_id = {m["id"]: m for m in after.body["data"]}
    assert by_id["krea2-stub.gguf"]["status"] != "loaded", (
        f"a model that failed to load must not be advertised as loaded: "
        f"{by_id['krea2-stub.gguf']}"
    )
    assert by_id["krea2-lora-stub.gguf"]["status"] != "loaded", (
        f"a LoRA that failed to merge must not be advertised as loaded: "
        f"{by_id['krea2-lora-stub.gguf']}"
    )


# ── A failed swap must not cost the server the model it had (needs weights) ──
#
# swap_model() frees the resident model BEFORE loading the new one, so a request
# naming a model (or a LoRA) that then fails to load used to leave a production
# server holding nothing, with every later request answering 503 until an
# operator reloaded by hand. One refused request, whole service down.
#
# Everything above runs on metadata-only stubs, which is why this is the one
# test here that needs a real model: proving the PREVIOUS model survives
# requires a previous model that actually loaded. SD 1.5 Q8 is ~1.8 GB, loads on
# CPU in a couple of seconds from page cache, and reports capabilities.lora true
# (its load path falls through to the generic merge hook), so it exercises the
# LoRA endpoints as well.

_SD15_GGUF = os.environ.get(
    "LLAMA_SD15_GGUF", os.path.expanduser("~/models/sd15-llama-q8_0.gguf")
)
_needs_sd15 = pytest.mark.skipif(
    not os.path.isfile(_SD15_GGUF),
    reason=f"needs a real SD 1.5 GGUF at {_SD15_GGUF} (set LLAMA_SD15_GGUF)",
)


def _sd15_dir(tmp_path):
    """A models dir holding the real SD 1.5, a broken model, and two LoRAs."""
    os.symlink(_SD15_GGUF, tmp_path / "sd15.gguf")
    _write_stub_gguf(tmp_path / "krea2-stub.gguf", "krea2")
    _write_stub_lora_gguf(tmp_path / "sd15-lora-stub.gguf", "sd15")
    _write_stub_lora_gguf(tmp_path / "flux-lora-stub.gguf", "flux")
    return tmp_path


def _statuses(srv):
    res = srv.make_request("GET", "/v1/diffusion/models")
    assert res.status_code == 200
    return {m["id"]: m["status"] for m in res.body["data"]}


@_needs_sd15
def test_failed_swap_keeps_the_previously_loaded_model(tmp_path):
    """A model that fails to load must not evict the one that was working."""
    global server
    _sd15_dir(tmp_path)
    server.models_dir = str(tmp_path)
    server.start()

    # Get SD 1.5 resident by asking for it. One step at 256x256 so this is a
    # model load, not a render benchmark.
    first = server.make_request(
        "POST",
        "/v1/images/generations",
        data={"prompt": "a cat", "model": "sd15.gguf", "steps": 1, "size": "256x256"},
        timeout=300,
    )
    assert first.status_code == 200, f"SD 1.5 should render: {first.body}"
    assert _statuses(server)["sd15.gguf"] == "loaded"

    # Now ask for a model that cannot load. The refusal is expected; losing
    # SD 1.5 over it is the defect.
    broken = server.make_request(
        "POST",
        "/v1/images/generations",
        data={"prompt": "a cat", "model": "krea2-stub.gguf"},
        timeout=300,
    )
    assert broken.status_code >= 400, f"a model that cannot load must be refused: {broken.body}"

    after = _statuses(server)
    assert after["sd15.gguf"] == "loaded", (
        f"the previously loaded model must survive a failed swap, so the next "
        f"caller is not met with 503: {after}"
    )

    # And it is genuinely servable, not merely labelled loaded.
    again = server.make_request(
        "POST",
        "/v1/images/generations",
        data={"prompt": "a dog", "steps": 1, "size": "256x256"},
        timeout=300,
    )
    assert again.status_code == 200, f"the restored model must still render: {again.body}"


@_needs_sd15
def test_lora_load_merges_and_the_next_request_keeps_it(tmp_path):
    """POST /v1/diffusion/lora/load remains resident for the next request.

    An explicitly loaded adapter is used by subsequent requests until another
    adapter is loaded or the adapter is unloaded.
    """
    global server
    _sd15_dir(tmp_path)
    server.models_dir = str(tmp_path)
    server.start()

    first = server.make_request(
        "POST",
        "/v1/images/generations",
        data={"prompt": "a cat", "model": "sd15.gguf", "steps": 1, "size": "256x256"},
        timeout=300,
    )
    assert first.status_code == 200, f"SD 1.5 should render: {first.body}"

    # Only the sd15 adapter is offered; the flux one is listed but not usable.
    models = server.make_request("GET", "/v1/diffusion/models").body["data"]
    by_id = {m["id"]: m for m in models}
    assert by_id["sd15-lora-stub.gguf"]["lora_compatible"] is True
    assert by_id["flux-lora-stub.gguf"]["lora_compatible"] is False

    merged = server.make_request(
        "POST", "/v1/diffusion/lora/load", data={"name": "sd15-lora-stub.gguf"}, timeout=300
    )
    assert merged.status_code == 200, f"a compatible LoRA must merge: {merged.body}"
    assert _statuses(server)["sd15-lora-stub.gguf"] == "loaded"
    assert merged.body["reloaded"] is True
    repeated = server.make_request(
        "POST", "/v1/diffusion/lora/load", data={"name": "sd15-lora-stub.gguf"}, timeout=300
    )
    assert repeated.status_code == 200
    assert repeated.body["reloaded"] is False
    rescaled = server.make_request(
        "POST", "/v1/diffusion/lora/load",
        data={"name": "sd15-lora-stub.gguf", "scale": 0.5}, timeout=300
    )
    assert rescaled.status_code == 200
    assert rescaled.body["reloaded"] is True
    assert rescaled.body["scale"] == 0.5


    # An image request that names no LoRA keeps the resident merge.
    plain = server.make_request(
        "POST",
        "/v1/images/generations",
        data={"prompt": "a dog", "steps": 1, "size": "256x256"},
        timeout=300,
    )
    assert plain.status_code == 200, f"the clean render must succeed: {plain.body}"

    after = _statuses(server)
    assert after["sd15-lora-stub.gguf"] == "loaded", after
    assert after["sd15.gguf"] == "loaded", f"the model itself stays resident: {after}"


@_needs_sd15
def test_lora_unload_reloads_the_clean_model(tmp_path):
    """Unload is a reload of the clean file; there is no unmerge."""
    global server
    _sd15_dir(tmp_path)
    server.models_dir = str(tmp_path)
    server.start()

    server.make_request(
        "POST",
        "/v1/images/generations",
        data={"prompt": "a cat", "model": "sd15.gguf", "steps": 1, "size": "256x256"},
        timeout=300,
    )
    server.make_request(
        "POST", "/v1/diffusion/lora/load", data={"name": "sd15-lora-stub.gguf"}, timeout=300
    )
    assert _statuses(server)["sd15-lora-stub.gguf"] == "loaded"

    res = server.make_request("POST", "/v1/diffusion/lora/unload", data={}, timeout=300)
    assert res.status_code == 200, f"unload must succeed: {res.body}"
    assert "reloaded" in str(res.body), f"say that the model was reloaded: {res.body}"

    after = _statuses(server)
    assert after["sd15-lora-stub.gguf"] == "unloaded"
    assert after["sd15.gguf"] == "loaded", f"the clean model is back: {after}"


# ── Krea-2 reference images (Task 27) ────────────────────────────────────────
#
# Krea-2 is the one image type whose edit capability is not a property of the
# architecture: it is text-to-image only on its own and takes up to 4 IN-CONTEXT
# reference images once an adapter carrying `lora.in_context = true` is merged
# into it. Everything below pins the refusals that make that honest, and they
# are ordered so the cheap ones are reachable without merging anything: a merge
# is a 15 GB reload, and a request that was going to be refused must not cost
# the resident model.


def _png_b64(width: int, height: int, value: int = 128) -> str:
    """A solid-colour PNG, base64. No Pillow on the test host, and none needed.

    The reference-image refusals are decided from the DECODED dimensions (the
    capacity estimate is width/height arithmetic), so the bytes have to be a
    real image the server can decode -- a placeholder string would be refused
    one step earlier, for the wrong reason.
    """
    import base64
    import struct
    import zlib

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


_KREA2_BUNDLE = Path(
    os.environ.get("LLAMA_KREA2_BUNDLE_DIR", os.path.expanduser("~/models/krea2-turbo/bundle"))
)
_KREA2_MODEL_FILE = "krea2-turbo-q8_0.gguf"
_KREA2_LORA_IN_CONTEXT = Path(
    os.environ.get(
        "LLAMA_KREA2_LORA_GGUF",
        os.path.expanduser("~/models/krea2-loras/krea2-identity-edit-r64.gguf"),
    )
)
_KREA2_LORA_PLAIN = Path(
    os.environ.get(
        "LLAMA_KREA2_PLAIN_LORA_GGUF",
        os.path.expanduser("~/models/krea2-loras/krea2-lora-retroanime.gguf"),
    )
)
_needs_krea2 = pytest.mark.skipif(
    not (_KREA2_BUNDLE / _KREA2_MODEL_FILE).is_file()
    or not _KREA2_LORA_IN_CONTEXT.is_file()
    or not _KREA2_LORA_PLAIN.is_file(),
    reason=(
        f"needs the Krea-2 bundle at {_KREA2_BUNDLE} plus an in-context adapter at "
        f"{_KREA2_LORA_IN_CONTEXT} and an ordinary krea2 adapter at {_KREA2_LORA_PLAIN}"
    ),
)


def _krea2_dir(tmp_path):
    """A models dir holding the whole Krea-2 bundle and two krea2 adapters.

    The loader discovers the text encoder, VAE and vision tower BESIDE the model
    file, so the bundle is symlinked whole rather than the DiT alone -- without
    the mmproj the model loads fine and reports no reference support, which is a
    different (also tested) refusal.
    """
    for src in sorted(_KREA2_BUNDLE.iterdir()):
        if src.suffix == ".gguf":
            os.symlink(src, tmp_path / src.name)
    os.symlink(_KREA2_LORA_IN_CONTEXT, tmp_path / "krea2-identity-edit.gguf")
    os.symlink(_KREA2_LORA_PLAIN, tmp_path / "krea2-style.gguf")
    return tmp_path


def _krea2_server(tmp_path):
    """Start the server with Krea-2 RESIDENT, without rendering anything.

    POST /v1/diffusion/models/load, not an image request: every refusal here
    happens before a denoise step, so paying for one would only make the suite
    slower and no more truthful.
    """
    import time

    global server
    _krea2_dir(tmp_path)
    server.models_dir = str(tmp_path)
    server.start()
    res = server.make_request(
        "POST", "/v1/diffusion/models/load", data={"model": _KREA2_MODEL_FILE}, timeout=900
    )
    assert res.status_code in (200, 202), f"Krea-2 should load: {res.body}"

    # The load is asynchronous (202 + a background thread), so wait for it here
    # rather than letting the first request race it and answer 503.
    deadline = time.time() + 900
    while time.time() < deadline:
        st = server.make_request("GET", "/v1/diffusion/models/status").body
        assert "load_error" not in st, f"Krea-2 failed to load: {st}"
        if st.get("model_loaded") and not st.get("is_loading"):
            return server
        time.sleep(2)
    raise AssertionError("Krea-2 did not finish loading within 900s")


@_needs_krea2
def test_krea2_loaded_without_an_adapter_is_txt2img_only(tmp_path):
    """The loaded row reports the RESIDENT WEIGHTS: no adapter, no references."""
    srv = _krea2_server(tmp_path)

    models = srv.make_request("GET", "/v1/diffusion/models").body["data"]
    by_id = {m["id"]: m for m in models}
    assert by_id[_KREA2_MODEL_FILE]["status"] == "loaded"
    caps = by_id[_KREA2_MODEL_FILE]["capabilities"]
    assert caps["edit"] is False and caps["max_reference_images"] == 0, (
        f"Krea-2 with nothing merged takes no reference images: {caps}"
    )
    assert caps["lora"] is True, f"but it does merge adapters: {caps}"

    # And the adapters are told apart on the same response.
    assert by_id["krea2-identity-edit.gguf"]["lora_in_context"] is True
    assert by_id["krea2-style.gguf"]["lora_in_context"] is False
    assert by_id["krea2-identity-edit.gguf"]["lora_compatible"] is True


@_needs_krea2
def test_krea2_edit_without_an_adapter_is_a_400_naming_the_requirement(tmp_path):
    """Reference images with no `lora` are refused, and the refusal says why."""
    srv = _krea2_server(tmp_path)

    res = srv.make_request(
        "POST",
        "/v1/images/edits",
        data={"prompt": "a cat", "images": [_png_b64(64, 64)]},
        timeout=300,
    )
    assert res.status_code == 400, f"must refuse, got {res.status_code}: {res.body}"
    msg = str(res.body)
    assert "in-context" in msg.lower(), f"the refusal must name what is missing: {msg}"
    assert "lora" in msg.lower(), f"and how to supply it: {msg}"
    assert res.body["error"]["code"] == "unsupported_operation"


@_needs_krea2
def test_krea2_edit_with_an_ordinary_adapter_is_a_400_naming_it(tmp_path):
    """A style LoRA merges fine and gives the references nowhere to go.

    Refused BEFORE the merge, from the registry's `lora.in_context`: accepting
    it would evict the resident model for 15 GB of weights that still cannot
    answer the request.
    """
    srv = _krea2_server(tmp_path)

    res = srv.make_request(
        "POST",
        "/v1/images/edits",
        data={
            "prompt": "a cat",
            "images": [_png_b64(64, 64)],
            "lora": {"name": "krea2-style.gguf"},
        },
        timeout=300,
    )
    assert res.status_code == 400, f"must refuse, got {res.status_code}: {res.body}"
    msg = str(res.body)
    assert "krea2-style.gguf" in msg, f"the refusal must NAME the adapter: {msg}"
    assert "in-context" in msg.lower(), f"and say what kind is needed: {msg}"

    # The model that was resident is still resident: the refusal cost nothing.
    assert _statuses(srv)[_KREA2_MODEL_FILE] == "loaded"


@_needs_krea2
def test_krea2_edit_with_five_references_is_a_400_naming_both_counts(tmp_path):
    """The cap is 4, and it is enforced before anything is merged or decoded."""
    srv = _krea2_server(tmp_path)

    res = srv.make_request(
        "POST",
        "/v1/images/edits",
        data={
            "prompt": "a cat",
            "images": [_png_b64(64, 64)] * 5,
            "lora": {"name": "krea2-identity-edit.gguf"},
        },
        timeout=300,
    )
    assert res.status_code == 400, f"must refuse, got {res.status_code}: {res.body}"
    msg = str(res.body)
    assert "5" in msg and "4" in msg, f"the refusal must name both counts: {msg}"
    assert _statuses(srv)[_KREA2_MODEL_FILE] == "loaded", "and cost nothing"


@_needs_krea2
def test_krea2_edit_grounding_px_out_of_range_is_a_400_naming_the_range(tmp_path):
    """The library CLAMPS an out-of-range grounding_px; the API refuses it.

    A client that asked for 4096 and silently got 1024 has no way to learn its
    request was not honoured.
    """
    srv = _krea2_server(tmp_path)

    res = srv.make_request(
        "POST",
        "/v1/images/edits",
        data={
            "prompt": "a cat",
            "images": [_png_b64(64, 64)],
            "lora": {"name": "krea2-identity-edit.gguf"},
            "grounding_px": 4096,
        },
        timeout=300,
    )
    assert res.status_code == 400, f"must refuse, got {res.status_code}: {res.body}"
    msg = str(res.body)
    assert "256" in msg and "1024" in msg, f"the refusal must name the range: {msg}"
    assert _statuses(srv)[_KREA2_MODEL_FILE] == "loaded", "and cost nothing"


@_needs_krea2
def test_krea2_edit_ref_boost_is_refused_by_name(tmp_path):
    """ref_boost is not implemented, so it is refused rather than ignored.

    The distributed workflow ships ref_boost 4.0. Accepting it and conditioning
    at 1.0 would return an image the caller believes was boosted.
    """
    srv = _krea2_server(tmp_path)

    res = srv.make_request(
        "POST",
        "/v1/images/edits",
        data={
            "prompt": "a cat",
            "images": [_png_b64(64, 64)],
            "lora": {"name": "krea2-identity-edit.gguf"},
            "ref_boost": 4.0,
        },
        timeout=300,
    )
    assert res.status_code == 400, f"must refuse, got {res.status_code}: {res.body}"
    assert res.body["error"]["code"] == "unsupported_operation"
    assert "ref_boost" in str(res.body), f"the refusal must name the field: {res.body}"


@_needs_krea2
def test_krea2_edit_mask_is_refused(tmp_path):
    """Krea-2 references are conditioning, not a masked repaint."""
    srv = _krea2_server(tmp_path)

    res = srv.make_request(
        "POST",
        "/v1/images/edits",
        data={
            "prompt": "a cat",
            "images": [_png_b64(64, 64)],
            "mask": _png_b64(64, 64),
            "lora": {"name": "krea2-identity-edit.gguf"},
        },
        timeout=900,
    )
    assert res.status_code == 400, f"must refuse, got {res.status_code}: {res.body}"
    assert "mask" in str(res.body).lower(), f"and say which field: {res.body}"


@_needs_krea2
def test_krea2_merged_adapter_flips_the_capability_and_bounds_the_context(tmp_path):
    """The ONE test that merges: capability flip, then the capacity refusal.

    Both halves need a merged in-context adapter and nothing else does, so they
    share the reload. The request itself asks for four 1024px references at
    grounding_px 1024 -- 4 x 1024 + 546 text = 4642 encoder rows against a 4096
    context -- which is refused with the numbers named, AFTER the merge. So the
    same response proves the merge happened and the bound holds.
    """
    srv = _krea2_server(tmp_path)

    res = srv.make_request(
        "POST",
        "/v1/images/edits",
        data={
            "prompt": "a cat on a mat",
            "images": [_png_b64(1024, 1024)] * 4,
            "lora": {"name": "krea2-identity-edit.gguf"},
            "grounding_px": 1024,
        },
        timeout=1800,
    )
    assert res.status_code == 400, f"must refuse, got {res.status_code}: {res.body}"
    msg = str(res.body)
    assert "4096" in msg, f"the refusal must name the context size: {msg}"
    assert "encoder rows" in msg, f"and what it is bounding: {msg}"

    # The adapter is merged now, so the LOADED row -- and only it -- reports
    # reference support.
    models = srv.make_request("GET", "/v1/diffusion/models").body["data"]
    by_id = {m["id"]: m for m in models}
    caps = by_id[_KREA2_MODEL_FILE]["capabilities"]
    assert caps["edit"] is True and caps["max_reference_images"] == 4, (
        f"a merged in-context adapter must flip the capability: {caps}"
    )
    assert by_id["krea2-identity-edit.gguf"]["status"] == "loaded"


@_needs_sd15
def test_grounding_px_on_a_non_krea2_model_is_refused(tmp_path):
    """`grounding_px` is a Krea-2 reference control and nothing else reads it.

    Silently ignoring it on an SD 1.5 img2img would tell the caller their
    grounding resolution was honoured by a model that has no vision tower at
    all.
    """
    global server
    _sd15_dir(tmp_path)
    server.models_dir = str(tmp_path)
    server.start()
    first = server.make_request(
        "POST",
        "/v1/images/generations",
        data={"prompt": "a cat", "model": "sd15.gguf", "steps": 1, "size": "256x256"},
        timeout=300,
    )
    assert first.status_code == 200, f"SD 1.5 should render: {first.body}"

    res = server.make_request(
        "POST",
        "/v1/images/edits",
        data={"prompt": "a cat", "image": _png_b64(64, 64), "grounding_px": 512},
        timeout=300,
    )
    assert res.status_code == 400, f"must refuse, got {res.status_code}: {res.body}"
    assert res.body["error"]["code"] == "unsupported_operation"
    assert "grounding_px" in str(res.body), f"the refusal must name the field: {res.body}"


@pytest.mark.parametrize("fields,field", [
    ({"sampler": 2}, "sampler"),
    ({"sampler": "unknown"}, "sampler"),
    ({"eta": 0.5}, "eta"),
    ({"sampler": "euler", "eta": 0}, "eta"),
    ({"sampler": "euler_ancestral", "eta": "1"}, "eta"),
    ({"sampler": "euler_ancestral", "eta": -0.1}, "eta"),
    ({"sampler": "euler_ancestral", "eta": 1.1}, "eta"),
    ({"sampler": "euler_ancestral", "seed": 2**63}, "seed"),
    ({"sampler": "euler_ancestral", "n": 2**32+1}, "n"),
    ({"sampler": "euler_ancestral", "n": "2"}, "n"),
    ({"sampler": "euler_ancestral", "seed": 2**63-1, "n": 2}, "seed"),
])
def test_image_sampler_validation_before_model_load(fields, field):
    server.start()
    res = server.make_request("POST", "/v1/images/generations", data={"prompt": "cat", **fields})
    assert res.status_code == 400, res.body
    assert field in res.body["error"]["message"], res.body


@pytest.mark.parametrize("fields", [
    {"sampler": "euler_ancestral", "eta": 0, "seed": 0, "n": 2},
    {"sampler": "euler_ancestral", "eta": 1, "seed": 2**63-2, "n": 2},
    {"sampler": "euler"},
    {},
])
def test_image_sampler_valid_request_reaches_model_check(fields):
    server.start()
    res = server.make_request("POST", "/v1/images/generations", data={"prompt": "cat", **fields})
    assert res.status_code == 503, res.body
    assert "model" in res.body["error"]["message"].lower(), res.body


def _write_history_manifest(artifacts_dir, ident: str, created_at: int, params: dict) -> None:
    """Drop one completed image-gallery record into an artifact store directory.

    The store reads `<root>/<id>/manifest.json` back on startup, so this is the
    only way to exercise the HISTORY ROW SHAPE without a diffusion model: a
    render needs gigabytes of weights, a recorded render is a JSON file.
    """
    import json as _json

    directory = Path(artifacts_dir) / ident
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "manifest.json").write_text(
        _json.dumps(
            {
                "id": ident,
                "type": "image",
                "model": "/models/krea2-turbo-q8_0.gguf",
                "created_at": created_at,
                "completed_at": created_at + 5,
                "prompt": "a portrait of a person",
                "negative_prompt": "",
                "params": params,
                "status": "completed",
                "artifacts": [],
                "retention": {"status": "retained"},
                "format": "png",
            }
        )
    )


def test_image_history_row_names_the_adapter_that_rendered_it(tmp_path):
    """A history row says WHICH ADAPTER produced the image, at the top level.

    The defect: a generation that merged
    `krea2-identity-edit-r64.gguf` -- the server logged "LoRA applied 256 weight
    pairs" for it -- came back from GET /v1/images/history with `.lora` null.
    The merge WAS recorded, but only as a filesystem path nested inside
    `params.lora`, and only as a path: never under the installed filename that
    `lora: {"name": ...}` takes on the way back in. The video side has reported
    `lora`/`lora_scale` on /v1/videos/models/status all along.

    Both keys are always present: absent would read as "this server cannot say",
    null is the positive statement that no adapter was merged.
    """
    global server
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()

    # A row written the way the server used to write them: a path, no name.
    _write_history_manifest(
        artifacts,
        "img-" + "a" * 32,
        1789446652,
        {
            "n": 1,
            "seed": 11,
            "steps": 8,
            "width": 512,
            "height": 512,
            "cfg_scale": 0.0,
            "lora": {
                "path": "/models/krea2-identity-edit-r64/krea2-identity-edit-r64.gguf",
                "scale": 0.8,
            },
            "image_conditioned": False,
        },
    )
    # A row with no adapter at all.
    _write_history_manifest(
        artifacts,
        "img-" + "b" * 32,
        1789446000,
        {"n": 1, "seed": 11, "steps": 8, "width": 512, "height": 512, "cfg_scale": 0.0},
    )

    previous = os.environ.get("LLAMA_ARG_IMAGE_ARTIFACTS_DIR")
    os.environ["LLAMA_ARG_IMAGE_ARTIFACTS_DIR"] = str(artifacts)
    try:
        server.start()
        res = server.make_request("GET", "/v1/images/history")
        assert res.status_code == 200, res.body
        rows = {row["id"]: row for row in res.body["data"]}
        assert set(rows) == {"img-" + "a" * 32, "img-" + "b" * 32}, list(rows)

        merged = rows["img-" + "a" * 32]
        assert "lora" in merged, (
            f"a history row must say whether an adapter was merged: {merged}"
        )
        assert merged["lora"] == "krea2-identity-edit-r64.gguf", (
            f"the row must name the adapter the way the API accepts it back, "
            f"not a filesystem path or null: {merged}"
        )
        assert merged["lora_scale"] == pytest.approx(0.8), (
            f"the row must carry the scale it was merged at: {merged}"
        )

        clean = rows["img-" + "b" * 32]
        assert clean["lora"] is None and clean["lora_scale"] is None, (
            f"a render with no adapter reports null, not a guess: {clean}"
        )

        # The same answer for one generation fetched by id.
        one = server.make_request("GET", "/v1/images/generations/" + "img-" + "a" * 32)
        assert one.status_code == 200, one.body
        assert one.body["lora"] == "krea2-identity-edit-r64.gguf", one.body
        assert one.body["lora_scale"] == pytest.approx(0.8), one.body
    finally:
        if previous is None:
            os.environ.pop("LLAMA_ARG_IMAGE_ARTIFACTS_DIR", None)
        else:
            os.environ["LLAMA_ARG_IMAGE_ARTIFACTS_DIR"] = previous


# ── Per-adapter guidance and the in-context low-scale floor ──────────────────
#
# Evidence behind the numbers (krea2-turbo-q4_0 +
# krea2-identity-edit-r128, one 512x896 reference, seed 42, 10 steps,
# 1024x1024): at scale 1.0 and 0.7 the caption's "bright red scarf" and "heavy
# falling snow" both rendered over a reference whose scarf is TEAL on a FLAT
# GREY background; at 0.4 and 0.2 the reference came back pasted verbatim,
# scarf still teal, with the caption's snow only in the margins.


def test_diffusion_models_list_publishes_per_adapter_guidance(tmp_path):
    """A LoRA row says how to DRIVE it, and only claims numbers it has.

    The guidance lives on the catalogue row rather than in a UI component so
    that the API and the picker cannot tell a user two different things about
    the same adapter.
    """
    global server
    _lora_test_dir(tmp_path)
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request("GET", "/v1/diffusion/models?category=lora")
    assert res.status_code == 200
    by_id = {m["id"]: m for m in res.body["data"]}

    in_ctx = by_id["krea2-incontext-stub.gguf"]
    guidance = in_ctx.get("lora_guidance", "")
    assert guidance, f"an in-context adapter must carry guidance: {in_ctx}"
    assert "reference" in guidance.lower(), (
        f"in-context guidance must say it edits a reference: {guidance!r}"
    )
    for measured in ("0.7", "1.0", "0.6"):
        assert measured in guidance, (
            f"in-context guidance must name the measured range: {guidance!r}"
        )
    assert in_ctx.get("lora_min_scale") == pytest.approx(0.6), (
        "the floor must also be a NUMBER, so a slider can clamp to it without "
        f"parsing English: {in_ctx}"
    )

    # An ordinary style adapter has had no strength sweep on this tree. Its
    # guidance must say what the adapter does and STOP -- an invented range
    # would read exactly like the measured one above.
    style = by_id["krea2-lora-stub.gguf"]
    style_guidance = style.get("lora_guidance", "")
    assert style_guidance, f"a style adapter must carry guidance too: {style}"
    assert "no strength sweep" in style_guidance.lower(), (
        f"style guidance must admit it has no measured range: {style_guidance!r}"
    )
    assert "lora_min_scale" not in style, (
        f"a floor with no measurement behind it must not be published: {style}"
    )


def test_openapi_documents_the_warnings_field():
    """`warnings` is a response field, so the served contract must carry it.

    It is how a caller learns that its request RAN but a setting in it did not
    mean what it thought: an in-context adapter merged below the copy-verbatim
    floor, or a cfg_scale handed to a distilled checkpoint that discards it.
    """
    global server
    server.start()

    res = server.make_request("GET", "/openapi.json")
    assert res.status_code == 200
    spec = res.body

    schema = spec["components"]["schemas"].get("ImageGenerationWarning")
    assert schema is not None, (
        "the warning object must be a named schema, not prose in a description"
    )
    assert set(schema["properties"]) == {"code", "message"}, (
        f"a warning is a machine code plus a sentence: {list(schema['properties'])}"
    )
    codes = schema["properties"]["code"].get("enum", [])
    assert "lora_scale_below_in_context_floor" in codes, (
        f"the in-context floor warning must be documented by code: {codes}"
    )
    assert "cfg_scale_ignored" in codes, (
        f"the discarded-cfg_scale warning must be documented by code: {codes}"
    )
    # The txt2img case. /v1/images/generations carries no reference image, so
    # an in-context adapter merged for it has its reference half installed
    # empty and only its weight merge acting -- which is what a caller who
    # points the chat's image tool at an identity adapter hits.
    assert "lora_in_context_without_reference" in codes, (
        f"the referenceless in-context warning must be documented by code: {codes}"
    )
    # And its description must NOT carry the copy-verbatim floor's numbers: 0.6
    # was measured against a reference being copied, and this request has no
    # reference to copy. A description that recommended a range here would read
    # exactly like the measured one beside it.
    text = schema["properties"]["code"]["description"]
    after = text.split("lora_in_context_without_reference:", 1)[1].split("cfg_scale_ignored:", 1)[0]
    assert "0.7" not in after, (
        f"the referenceless warning must recommend no range: {after!r}"
    )

    # Both /v1/images/generations and /v1/images/edits answer with this one
    # schema, so documenting it once covers both endpoints.
    props = spec["components"]["schemas"]["ImageResponse"]["properties"]
    assert "warnings" in props, (
        f"ImageResponse must document the warnings array: {list(props)}"
    )
    assert props["warnings"]["items"]["$ref"].endswith("ImageGenerationWarning"), (
        f"ImageResponse.warnings must point at the named warning schema: "
        f"{props['warnings']}"
    )
