"""GLM-5.3 MTP speculative decoding on a real 3-process TP group (rank 0 server + 2 workers, CPU, tiny synthetic glm-dsa models).

Models: `test-glm-dsa-tp-mtp --write-tiny-mtp FULL HEAD` (env GLM_DSA_TP_MTP_BIN), or GLM_DSA_TINY_MTP_FULL / GLM_DSA_TINY_MTP_HEAD.
The head has random weights: acceptance is near zero, so these tests check plumbing and exactness (a verify is exact: drafts never change the output).
"""
import os
import subprocess

import pytest
from utils import *
from unit.test_tp import TpGroup, _server_bin  # noqa: F401  (pytest imports the module by name)


def _models(tmp_path_factory):
    if "GLM_DSA_TINY_MTP_FULL" in os.environ and "GLM_DSA_TINY_MTP_HEAD" in os.environ:
        return os.environ["GLM_DSA_TINY_MTP_FULL"], os.environ["GLM_DSA_TINY_MTP_HEAD"]
    gen = os.environ.get("GLM_DSA_TP_MTP_BIN")
    if not gen or not os.path.exists(gen):
        pytest.skip("set GLM_DSA_TP_MTP_BIN (build/bin/test-glm-dsa-tp-mtp) or GLM_DSA_TINY_MTP_FULL + _HEAD")
    d = tmp_path_factory.mktemp("tpmtp")
    full, head = str(d / "full.gguf"), str(d / "head.gguf")
    subprocess.run([gen, "--write-tiny-mtp", full, head], check=True)
    return full, head


@pytest.fixture(scope="module")
def mtp_models(tmp_path_factory):
    return _models(tmp_path_factory)


@pytest.fixture
def mtp_group(mtp_models):
    full, head = mtp_models
    g = TpGroup(full, ["--tp-wire", "f16", "-md", head, "-ngld", "0", "--spec-type", "mtp", "--draft-max", "1", "--draft-min", "0"],
                 worker_extra=["--tp-wire", "f16"])
    g.extra_env = {"LLAMA_TP_CHECK": "1"}
    g.start()
    yield g
    g.stop()


def _greedy(g, toks, **kw):
    body = {"prompt": toks, "n_predict": 40, "temperature": 0.0, "cache_prompt": False, "return_tokens": True, **kw}
    return g.server.make_request("POST", "/completion", data=body, timeout=120).body


def test_mtp_under_tp_is_exact_and_really_drafts(mtp_group):
    drafted = 0
    for toks in ([5, 9, 3, 12, 7, 20, 4, 11], [30, 8, 8, 6, 15, 3, 9, 22, 10]):
        spec = _greedy(mtp_group, toks)
        plain = _greedy(mtp_group, toks, **{"speculative.n_max": 0})
        assert spec["tokens"] == plain["tokens"], "MTP changed the greedy output"
        assert len(spec["tokens"]) >= 5  # a random model may hit EOS early
        drafted += spec["timings"].get("draft_n", 0)
        assert plain["timings"].get("draft_n", 0) == 0
    # not vacuous: the MTP path must have drafted (a server that silently dropped --spec-type would draft nothing)
    assert drafted > 0
    assert "speculative decoding context initialized" in mtp_group.text()


def test_glm_multislot_under_tp_is_refused_with_a_clear_message(mtp_models):
    full, head = mtp_models
    g = TpGroup(full, ["--tp-wire", "f16", "-md", head, "-ngld", "0", "--spec-type", "mtp", "--parallel", "3"],
                extra_env={"LLAMA_TP_PARALLEL": "1"}, worker_extra=["--tp-wire", "f16"])
    with pytest.raises(RuntimeError) as e:
        g.start(timeout=60)
    g.stop()
    assert "needs a deepseek4 or qwen4exp model" in str(e.value)
