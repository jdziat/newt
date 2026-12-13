import pytest
from utils import *

server: ServerProcess

@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.router()


@pytest.mark.parametrize(
    "model,success",
    [
        ("ggml-org/tinygemma3-GGUF:Q8_0", True),
        ("non-existent/model", False),
    ]
)
def test_router_chat_completion_stream(model: str, success: bool):
    global server
    server.start()
    content = ""
    ex: ServerError | None = None
    try:
        res = server.make_stream_request("POST", "/chat/completions", data={
            "model": model,
            "max_tokens": 16,
            "messages": [
                {"role": "user", "content": "hello"},
            ],
            "stream": True,
        })
        for data in res:
            if data["choices"]:
                choice = data["choices"][0]
                if choice["finish_reason"] in ["stop", "length"]:
                    assert "content" not in choice["delta"]
                else:
                    assert choice["finish_reason"] is None
                    content += choice["delta"]["content"] or ''
    except ServerError as e:
        ex = e

    if success:
        assert ex is None
        assert len(content) > 0
    else:
        assert ex is not None
        assert content == ""


def _get_model_status(model_id: str) -> str:
    res = server.make_request("GET", "/models")
    assert res.status_code == 200
    for item in res.body.get("data", []):
        if item.get("id") == model_id or item.get("model") == model_id:
            return item["status"]["value"]
    raise AssertionError(f"Model {model_id} not found in /models response")


def _wait_for_model_status(model_id: str, desired: set[str], timeout: int = 60) -> str:
    deadline = time.time() + timeout
    last_status = None
    while time.time() < deadline:
        last_status = _get_model_status(model_id)
        if last_status in desired:
            return last_status
        time.sleep(1)
    raise AssertionError(
        f"Timed out waiting for {model_id} to reach {desired}, last status: {last_status}"
    )


def _load_model_and_wait(
    model_id: str, timeout: int = 60, headers: dict | None = None
) -> None:
    load_res = server.make_request(
        "POST", "/models/load", data={"model": model_id}, headers=headers
    )
    assert load_res.status_code == 200
    assert isinstance(load_res.body, dict)
    assert load_res.body.get("success") is True
    _wait_for_model_status(model_id, {"loaded"}, timeout=timeout)


def test_router_unload_model():
    global server
    server.start()
    model_id = "ggml-org/tinygemma3-GGUF:Q8_0"

    _load_model_and_wait(model_id)

    unload_res = server.make_request("POST", "/models/unload", data={"model": model_id})
    assert unload_res.status_code == 200
    assert unload_res.body.get("success") is True
    _wait_for_model_status(model_id, {"unloaded"})


def test_router_models_max_evicts_lru():
    global server
    server.models_max = 2
    server.start()

    candidate_models = [
        "ggml-org/tinygemma3-GGUF:Q8_0",
        "ggml-org/test-model-stories260K",
        "ggml-org/test-model-stories260K-infill",
    ]

    # Load only the first 2 models to fill the cache
    first, second, third = candidate_models[:3]

    _load_model_and_wait(first, timeout=120)
    _load_model_and_wait(second, timeout=120)

    # Verify both models are loaded
    assert _get_model_status(first) == "loaded"
    assert _get_model_status(second) == "loaded"

    # Load the third model - this should trigger LRU eviction of the first model
    _load_model_and_wait(third, timeout=120)

    # Verify eviction: third is loaded, first was evicted
    assert _get_model_status(third) == "loaded"
    assert _get_model_status(first) == "unloaded"


def test_router_no_models_autoload():
    global server
    server.no_models_autoload = True
    server.start()
    model_id = "ggml-org/tinygemma3-GGUF:Q8_0"

    res = server.make_request(
        "POST",
        "/v1/chat/completions",
        data={
            "model": model_id,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
        },
    )
    assert res.status_code == 400
    assert "error" in res.body

    _load_model_and_wait(model_id)

    success_res = server.make_request(
        "POST",
        "/v1/chat/completions",
        data={
            "model": model_id,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
        },
    )
    assert success_res.status_code == 200
    assert "error" not in success_res.body


def test_router_api_key_required():
    global server
    server.api_key = "sk-router-secret"
    server.start()

    model_id = "ggml-org/tinygemma3-GGUF:Q8_0"
    auth_headers = {"Authorization": f"Bearer {server.api_key}"}

    res = server.make_request(
        "POST",
        "/v1/chat/completions",
        data={
            "model": model_id,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
        },
    )
    assert res.status_code == 401
    assert res.body.get("error", {}).get("type") == "authentication_error"

    _load_model_and_wait(model_id, headers=auth_headers)

    authed = server.make_request(
        "POST",
        "/v1/chat/completions",
        headers=auth_headers,
        data={
            "model": model_id,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
        },
    )
    assert authed.status_code == 200
    assert "error" not in authed.body


def test_router_default_model_setting():
    """POST /v1/settings {default_model} names the model a request gets when it
    names none; GET reads it back; /v1/models flags it; a chat completion
    without `model` is routed to it instead of "model name is missing". An
    unknown name is a 404 and leaves the setting alone; null clears it."""
    global server
    server.start()
    model_id = "ggml-org/tinygemma3-GGUF:Q8_0"

    res = server.make_request("GET", "/v1/settings")
    assert res.status_code == 200, res.body
    assert res.body["default_model"] is None, res.body

    res = server.make_request("POST", "/v1/chat/completions",
                              data={"messages": [{"role": "user", "content": "hello"}], "max_tokens": 4})
    assert res.status_code == 400, res.body
    assert "no default model" in res.body["error"]["message"], res.body

    res = server.make_request("POST", "/v1/settings", data={"default_model": "nope/none"})
    assert res.status_code == 404, res.body
    res = server.make_request("POST", "/v1/settings", data={"default_model": model_id})
    assert res.status_code == 200, res.body
    assert res.body["default_model"] == model_id, res.body
    res = server.make_request("GET", "/v1/settings")
    assert res.body["default_model"] == model_id, res.body

    res = server.make_request("GET", "/v1/models")
    flags = {m["id"]: m.get("status", {}).get("default") for m in res.body["data"]}
    assert flags.get(model_id) is True, flags
    assert all(v is not True for k, v in flags.items() if k != model_id), flags

    res = server.make_request("POST", "/v1/chat/completions",
                              data={"messages": [{"role": "user", "content": "hello"}], "max_tokens": 4})
    assert res.status_code == 200, res.body
    assert res.body["model"] == model_id or model_id in str(res.body), res.body

    res = server.make_request("POST", "/v1/settings", data={"default_model": None})
    assert res.status_code == 200, res.body
    assert res.body["default_model"] is None, res.body


def test_router_video_model_setting_is_patched_and_persisted(tmp_path):
    """THE CHAT'S generate_video TOOL NEEDS A MODEL TOO, and the same document.

    A video model is a separate setting from the image one: a host can render
    pictures and not clips (no LTX bundle installed), and the chat model must
    be told about exactly the tools this host can run. The properties that bite
    are the image setting's, one document down: GET reports it, POST patches
    without dropping its neighbours, and it survives a restart.
    """
    global server
    server.models_dir = str(tmp_path)
    server.start()

    res = server.make_request("GET", "/v1/settings")
    assert res.status_code == 200, res.body
    assert res.body["video_model"] is None, res.body

    res = server.make_request("POST", "/v1/settings", data={
        "image_model": "krea2-turbo-q8_0.gguf",
    })
    assert res.status_code == 200, res.body

    res = server.make_request("POST", "/v1/settings", data={
        "video_model": "LTX-2.5-Distilled-Q8_0.gguf",
    })
    assert res.status_code == 200, res.body
    assert res.body["video_model"] == "LTX-2.5-Distilled-Q8_0.gguf", res.body
    assert res.body["image_model"] == "krea2-turbo-q8_0.gguf", (
        "the video write dropped the image model"
    )

    res = server.make_request("POST", "/v1/settings", data={"video_model": 7})
    assert res.status_code == 400, res.body

    on_disk = json.loads((tmp_path / ".llama-router.json").read_text())
    assert on_disk["video_model"] == "LTX-2.5-Distilled-Q8_0.gguf", on_disk

    server.stop()
    server.start()
    res = server.make_request("GET", "/v1/settings")
    assert res.body["video_model"] == "LTX-2.5-Distilled-Q8_0.gguf", res.body
    assert res.body["image_model"] == "krea2-turbo-q8_0.gguf", res.body

    res = server.make_request("POST", "/v1/settings", data={"video_model": None})
    assert res.status_code == 200, res.body
    assert res.body["video_model"] is None, res.body


def test_router_image_model_setting_is_patched_and_persisted(tmp_path):
    """THE CHAT'S generate_image TOOL NEEDS A MODEL, AND IT IS NOT HARDCODED.

    Same settings document as `default_model`, same file, same route -- a
    second settings path would be a second thing to deploy, a second thing to
    forget. Four properties, and each one bites if it is dropped:

    1. GET reports `image_model` (null until set). A web UI that cannot read
       it cannot decide whether to offer the tool at all.
    2. POST is a PATCH. Writing `image_model` must not clear `default_model`,
       and writing `default_model` must not clear `image_model` -- they share
       one file and one writer, so a replace loses the other key silently.
    3. It reaches the disk. The operator sets the image model once; a restart
       that forgets it turns the tool off with no error anywhere.
    4. `image_lora_scale` must be a number. A string here reaches
       /v1/images/generations, which refuses the whole render.

    Deliberately NOT asserted: that an unknown image model is refused. The
    diffusion registry is a different namespace this router does not index
    (see the comment on load_image_settings); the render reports the real
    reason.
    """
    global server
    server.models_dir = str(tmp_path)
    server.start()
    chat_model = "ggml-org/tinygemma3-GGUF:Q8_0"

    res = server.make_request("GET", "/v1/settings")
    assert res.status_code == 200, res.body
    assert res.body["image_model"] is None, res.body
    assert res.body["image_lora"] is None, res.body

    # (2) a default-model write first, so the image write has something to lose
    res = server.make_request("POST", "/v1/settings", data={"default_model": chat_model})
    assert res.status_code == 200, res.body

    res = server.make_request("POST", "/v1/settings", data={
        "image_model": "krea2-turbo-q8_0.gguf",
        "image_lora": "krea2-lora-neondrip.gguf",
        "image_lora_scale": 0.75,
    })
    assert res.status_code == 200, res.body
    assert res.body["image_model"] == "krea2-turbo-q8_0.gguf", res.body
    assert res.body["image_lora"] == "krea2-lora-neondrip.gguf", res.body
    assert abs(res.body["image_lora_scale"] - 0.75) < 1e-6, res.body
    assert res.body["default_model"] == chat_model, "the image write dropped the default model"

    # (4) type checks
    res = server.make_request("POST", "/v1/settings", data={"image_lora_scale": "loud"})
    assert res.status_code == 400, res.body
    res = server.make_request("POST", "/v1/settings", data={"image_model": 7})
    assert res.status_code == 400, res.body
    res = server.make_request("POST", "/v1/settings", data={"not_a_setting": "x"})
    assert res.status_code == 400, res.body

    # (3) on disk, next to the default model, in the models dir
    on_disk = json.loads((tmp_path / ".llama-router.json").read_text())
    assert on_disk["image_model"] == "krea2-turbo-q8_0.gguf", on_disk
    assert on_disk["default_model"] == chat_model, on_disk

    # ...and read back after a restart
    server.stop()
    server.start()
    res = server.make_request("GET", "/v1/settings")
    assert res.body["image_model"] == "krea2-turbo-q8_0.gguf", res.body
    assert res.body["image_lora"] == "krea2-lora-neondrip.gguf", res.body
    assert res.body["default_model"] == chat_model, res.body

    # clearing the model clears the adapter with it: an adapter with no model
    # would silently reattach to whatever model is configured next.
    res = server.make_request("POST", "/v1/settings", data={"image_model": None})
    assert res.status_code == 200, res.body
    assert res.body["image_model"] is None, res.body
    assert res.body["image_lora"] is None, res.body
