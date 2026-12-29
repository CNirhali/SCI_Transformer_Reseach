"""Tests for INT8, FP8, and MXFP4 quantization helpers."""

import numpy as np

from scilu.numpy_ref import relu2_np, scilu_np
from scilu.quantization import (
    quantization_metrics,
    quantize_fp8_e4m3_sim,
    quantize_int8_per_channel,
    quantize_int8_per_tensor,
    quantize_mxfp4_sim,
)


def test_quantizers_preserve_exact_zeros():
    x = np.array([-5.0, -3.0, -1.5, 0.0, 1.0, 4.0], dtype=np.float64)
    y = scilu_np(x)
    assert y[0] == 0.0 and y[1] == 0.0 and y[2] == 0.0
    for qfn in (quantize_int8_per_tensor, quantize_fp8_e4m3_sim, quantize_mxfp4_sim):
        yq = qfn(y)
        assert yq[0] == 0.0 and yq[1] == 0.0 and yq[2] == 0.0


def test_int8_heavy_tail_scilu_beats_relu2_bulk_rmse():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((512, 64))
    om = rng.random((512, 64)) < 0.005
    x[om] = rng.normal(0.0, 12.0, size=int(om.sum()))

    ys = scilu_np(x)
    yr = relu2_np(x)
    ms = quantization_metrics(ys, quantize_int8_per_tensor(ys), om)
    mr = quantization_metrics(yr, quantize_int8_per_tensor(yr), om)
    assert ms["bulk_rmse"] < mr["bulk_rmse"]
    assert ms["bulk_crushed_to_zero_pct"] < mr["bulk_crushed_to_zero_pct"]


def test_per_channel_int8_shape():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((32, 16))
    y = quantize_int8_per_channel(x, axis=-1)
    assert y.shape == x.shape
    assert np.all(np.isfinite(y))
