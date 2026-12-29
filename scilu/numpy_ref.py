"""Pure NumPy reference implementations and exact analytical derivatives."""

from __future__ import annotations

import numpy as np


def scilu_np(
    x: np.ndarray,
    alpha_p: float = 0.5,
    alpha_n: float = 0.25,
    tau: float = 4.0,
    delta: float = 1.5,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    xp = np.maximum(x, 0.0)
    pos = (alpha_p * tau * xp * xp) / (tau + xp) + alpha_n * xp

    xn = np.minimum(x, 0.0)
    u = np.maximum(1.0 + x / delta, 0.0)
    neg = alpha_n * xn * u * u
    return np.where(x > 0.0, pos, neg)


def scilu_grad_np(
    x: np.ndarray,
    alpha_p: float = 0.5,
    alpha_n: float = 0.25,
    tau: float = 4.0,
    delta: float = 1.5,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    pos_mask = x > 0.0
    neg_mask = (x <= 0.0) & (x > -delta)

    xp = np.maximum(x, 0.0)
    pos_g = alpha_p * tau * (1.0 - (tau * tau) / ((tau + xp) ** 2)) + alpha_n

    r = np.minimum(x, 0.0) / delta
    neg_g = alpha_n * (1.0 + r) * (1.0 + 3.0 * r)
    return np.where(pos_mask, pos_g, np.where(neg_mask, neg_g, 0.0))


def gelu_np(x: np.ndarray) -> np.ndarray:
    from scipy.special import erf

    x = np.asarray(x, dtype=np.float64)
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def gelu_grad_np(x: np.ndarray) -> np.ndarray:
    from scipy.special import erf

    x = np.asarray(x, dtype=np.float64)
    cdf = 0.5 * (1.0 + erf(x / np.sqrt(2.0)))
    pdf = np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)
    return cdf + x * pdf


def silu_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    sig = 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))
    return x * sig


def silu_grad_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    sig = 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))
    return sig * (1.0 + x * (1.0 - sig))


def relu2_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    r = np.maximum(x, 0.0)
    return r * r


def relu2_grad_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return 2.0 * np.maximum(x, 0.0)


def telu_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    t = np.where(x > 20.0, 1.0, np.tanh(np.exp(np.minimum(x, 20.0))))
    return x * t


def telu_grad_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    ex = np.exp(np.minimum(x, 20.0))
    t = np.where(x > 20.0, 1.0, np.tanh(ex))
    sech2 = 1.0 - t * t
    return np.where(x > 20.0, 1.0, t + x * ex * sech2)


def xielu_np(x: np.ndarray, alpha_p: float = 0.8, alpha_n: float = 0.8, beta: float = 0.5) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    pos = alpha_p * x * x + beta * x
    neg = alpha_n * np.expm1(np.minimum(x, 0.0)) - alpha_n * x + beta * x
    return np.where(x > 0.0, pos, neg)


def xielu_grad_np(x: np.ndarray, alpha_p: float = 0.8, alpha_n: float = 0.8, beta: float = 0.5) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    pos = 2.0 * alpha_p * x + beta
    neg = alpha_n * np.exp(np.minimum(x, 0.0)) - alpha_n + beta
    return np.where(x > 0.0, pos, neg)


def s4_np(x: np.ndarray, k: float = 5.0) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    sig = 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))
    alpha = 1.0 / (1.0 + np.exp(-np.clip(k * x, -500.0, 500.0)))
    softsign = x / (1.0 + np.abs(x))
    return alpha * softsign + (1.0 - alpha) * sig


def s4_grad_np(x: np.ndarray, k: float = 5.0) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    eps = 1e-6
    return (s4_np(x + eps, k) - s4_np(x - eps, k)) / (2.0 * eps)


NUMPY_ACTIVATIONS = {
    "GELU": (gelu_np, gelu_grad_np),
    "SiLU": (silu_np, silu_grad_np),
    "ReLU2": (relu2_np, relu2_grad_np),
    "TeLU": (telu_np, telu_grad_np),
    "xIELU": (xielu_np, xielu_grad_np),
    "S4 (k=5)": (s4_np, s4_grad_np),
    "SCILU": (scilu_np, scilu_grad_np),
}
