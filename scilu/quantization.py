"""Quantization emulators for INT8, FP8 (E4M3), and MXFP4 (E2M1 block-32).

All functions operate on NumPy arrays for exact, hardware-independent
reproducibility on CPU and GPU clusters alike.
"""

from __future__ import annotations

import numpy as np

# Exact representable positive magnitudes for FP4 E2M1 (sign + 2 exp + 1 mantissa)
_FP4_E2M1_LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)


def quantize_int8_per_tensor(x: np.ndarray) -> np.ndarray:
    """Symmetric per-tensor INT8 quantization (range [-127, 127])."""
    x = np.asarray(x, dtype=np.float64)
    amax = float(np.max(np.abs(x)))
    if amax == 0.0:
        return np.zeros_like(x)
    scale = amax / 127.0
    q = np.clip(np.rint(x / scale), -127.0, 127.0)
    return q * scale


def quantize_int8_per_channel(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Symmetric per-channel INT8 quantization along ``axis``."""
    x = np.asarray(x, dtype=np.float64)
    amax = np.max(np.abs(x), axis=axis, keepdims=True)
    scale = np.where(amax > 0.0, amax / 127.0, 1.0)
    q = np.clip(np.rint(x / scale), -127.0, 127.0)
    return np.where(amax > 0.0, q * scale, 0.0)


def _fp8_e4m3_levels() -> np.ndarray:
    """Enumerate all positive finite FP8 E4M3FN magnitudes (bias=7, max=448)."""
    levels = [0.0]
    bias = 7
    # Subnormals (exp=0)
    for m in range(1, 8):
        levels.append((m / 8.0) * (2.0 ** (1 - bias)))
    # Normals (exp=1..15); E4M3FN reserves only (exp=15, m=7) for NaN
    for e in range(1, 16):
        m_max = 7 if e == 15 else 8
        for m in range(0, m_max):
            levels.append((1.0 + m / 8.0) * (2.0 ** (e - bias)))
    return np.array(levels, dtype=np.float64)


_FP8_E4M3_LEVELS = _fp8_e4m3_levels()


def quantize_fp8_e4m3_sim(x: np.ndarray, per_tensor_scale: bool = True) -> np.ndarray:
    """Emulated FP8 E4M3FN quantization with dynamic amax scaling."""
    x = np.asarray(x, dtype=np.float64)
    max_fp8 = float(_FP8_E4M3_LEVELS[-1])  # 448.0
    amax = float(np.max(np.abs(x)))
    if amax == 0.0:
        return np.zeros_like(x)
    scale = amax / max_fp8 if per_tensor_scale else 1.0
    xs = x / scale
    sgn = np.sign(xs)
    mag = np.abs(xs)
    idx = np.searchsorted(_FP8_E4M3_LEVELS, mag, side="left")
    idx_hi = np.clip(idx, 0, len(_FP8_E4M3_LEVELS) - 1)
    idx_lo = np.clip(idx - 1, 0, len(_FP8_E4M3_LEVELS) - 1)
    hi = _FP8_E4M3_LEVELS[idx_hi]
    lo = _FP8_E4M3_LEVELS[idx_lo]
    pick_hi = (hi - mag) < (mag - lo)
    qmag = np.where(pick_hi, hi, lo)
    return sgn * qmag * scale


def quantize_mxfp4_sim(x: np.ndarray, block_size: int = 32) -> np.ndarray:
    """Emulated OCP MXFP4 (E2M1 data + power-of-two shared E8M0 block scale).

    Pads the flattened array to a multiple of ``block_size`` if needed.
    """
    x = np.asarray(x, dtype=np.float64)
    orig_shape = x.shape
    flat = x.reshape(-1)
    pad = (-len(flat)) % block_size
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.float64)])
    blocks = flat.reshape(-1, block_size)

    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    # Shared power-of-two scale (E8M0): scale = 2^(floor(log2(amax)) - 2) so max ~ 6.0
    with np.errstate(divide="ignore"):
        exp = np.floor(np.log2(np.maximum(amax, 1e-30))) - 2.0
    scale = np.where(amax > 0.0, np.exp2(exp), 1.0)

    scaled = blocks / scale
    sgn = np.sign(scaled)
    mag = np.abs(scaled)

    # Nearest-neighbor quantization onto E2M1 positive levels
    idx = np.searchsorted(_FP4_E2M1_LEVELS, mag, side="left")
    idx_hi = np.clip(idx, 0, len(_FP4_E2M1_LEVELS) - 1)
    idx_lo = np.clip(idx - 1, 0, len(_FP4_E2M1_LEVELS) - 1)
    hi = _FP4_E2M1_LEVELS[idx_hi]
    lo = _FP4_E2M1_LEVELS[idx_lo]
    qmag = np.where((hi - mag) < (mag - lo), hi, lo)
    deq = np.where(amax > 0.0, sgn * qmag * scale, 0.0)
    out = deq.reshape(-1)[: x.size].reshape(orig_shape)
    return out


def quantization_metrics(
    y_true: np.ndarray,
    y_quant: np.ndarray,
    outlier_mask: np.ndarray,
) -> dict[str, float]:
    """Compute energy-weighted SNR plus bulk (normal token) degradation metrics."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_quant = np.asarray(y_quant, dtype=np.float64)
    err = y_true - y_quant

    sig_power = float(np.mean(y_true ** 2))
    noise_power = float(np.mean(err ** 2))
    snr_db = float(10.0 * np.log10(max(sig_power, 1e-30) / max(noise_power, 1e-30)))

    bulk_mask = ~outlier_mask
    bulk_true = y_true[bulk_mask]
    bulk_quant = y_quant[bulk_mask]
    bulk_rmse = float(np.sqrt(np.mean((bulk_true - bulk_quant) ** 2)))
    tail_rmse = float(np.sqrt(np.mean((y_true[outlier_mask] - y_quant[outlier_mask]) ** 2))) if np.any(outlier_mask) else 0.0

    nonzero_bulk = np.abs(bulk_true) > 1e-12
    crushed_pct = (
        float(100.0 * np.mean(np.abs(bulk_quant[nonzero_bulk]) <= 1e-12))
        if np.any(nonzero_bulk)
        else 0.0
    )

    rms = float(np.sqrt(max(sig_power, 1e-30)))
    crest_factor = float(np.max(np.abs(y_true)) / rms)
    return {
        "snr_db": snr_db,
        "total_rmse": float(np.sqrt(noise_power)),
        "bulk_rmse": bulk_rmse,
        "tail_rmse": tail_rmse,
        "bulk_crushed_to_zero_pct": crushed_pct,
        "crest_factor": crest_factor,
    }
