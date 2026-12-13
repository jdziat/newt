import numpy as np
import torch


def test_chronos2_univariate_predict_shape():
    from chronos import Chronos2Pipeline

    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2")
    pipe.model.eval()

    ctx = torch.tensor(np.sin(np.arange(256) / 6.0), dtype=torch.float32)
    # Chronos2Pipeline.predict() requires a list of tensors (or a 3-D tensor).
    # Passing a bare 1-D tensor raises ValueError; wrap in a list.
    with torch.no_grad():
        out = pipe.predict([ctx], prediction_length=48)

    assert isinstance(out, list) and len(out) == 1
    # (n_variates, n_quantiles, prediction_length)
    assert tuple(out[0].shape) == (1, 21, 48)


def test_chronos2_inner_module_paths_exist():
    """Confirm the submodule attribute paths the parity harness will hook."""
    from chronos import Chronos2Pipeline

    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2")
    m = pipe.model
    assert hasattr(m, "instance_norm")
    assert hasattr(m, "input_patch_embedding")
    assert hasattr(m, "output_patch_embedding")
    assert hasattr(m, "encoder") and hasattr(m.encoder, "final_layer_norm")
    assert len(m.encoder.block) == 12
    blk0 = m.encoder.block[0]
    assert len(blk0.layer) == 3  # [0]=time, [1]=group, [2]=feedforward
