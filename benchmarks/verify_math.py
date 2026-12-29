"""Formal numerical verification of SCILU's mathematical properties."""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

import numpy as np

from scilu.activations import scilu_functional
from scilu.numpy_ref import scilu_grad_np, scilu_np


def run_math_verification(
    alpha_p: float = 0.5,
    alpha_n: float = 0.25,
    tau: float = 4.0,
    delta: float = 1.5,
    out_dir: Path | None = None,
) -> dict:
    eps_seam = 1e-8
    h_fd = 1e-6

    # 1. C^0 and C^1 continuity at x = 0 and x = -delta
    f_0_pos = float(scilu_np(eps_seam, alpha_p, alpha_n, tau, delta))
    f_0_neg = float(scilu_np(-eps_seam, alpha_p, alpha_n, tau, delta))
    g_0_pos = float(scilu_grad_np(eps_seam, alpha_p, alpha_n, tau, delta))
    g_0_neg = float(scilu_grad_np(-eps_seam, alpha_p, alpha_n, tau, delta))

    f_d_pos = float(scilu_np(-delta + eps_seam, alpha_p, alpha_n, tau, delta))
    f_d_neg = float(scilu_np(-delta - eps_seam, alpha_p, alpha_n, tau, delta))
    g_d_pos = float(scilu_grad_np(-delta + eps_seam, alpha_p, alpha_n, tau, delta))
    g_d_neg = float(scilu_grad_np(-delta - eps_seam, alpha_p, alpha_n, tau, delta))

    # 2. Check C^2 jump at x = 0 (exact analytical: f''(0+) = 2*ap, f''(0-) = 4*an/delta)
    f2_0_pos = 2.0 * alpha_p
    f2_0_neg = 4.0 * alpha_n / delta
    c2_condition_ap = 2.0 * alpha_n / delta

    # 3. Analytical vs central finite-difference gradient on dense grid (excluding exact seam ±h_fd)
    xs = np.linspace(-6.0, 12.0, 20001)
    xs = xs[(np.abs(xs) > 10 * h_fd) & (np.abs(xs + delta) > 10 * h_fd)]
    g_exact = scilu_grad_np(xs, alpha_p, alpha_n, tau, delta)
    g_fd = (
        scilu_np(xs + h_fd, alpha_p, alpha_n, tau, delta)
        - scilu_np(xs - h_fd, alpha_p, alpha_n, tau, delta)
    ) / (2.0 * h_fd)
    max_grad_err = float(np.max(np.abs(g_exact - g_fd)))
    mean_grad_err = float(np.mean(np.abs(g_exact - g_fd)))

    # 4. Global Lipschitz bound check: sup_x |f'(x)| = alpha_p * tau + alpha_n
    L_theory = alpha_p * tau + alpha_n
    x_wide = np.concatenate([np.linspace(-1000, -delta - 1e-3, 2000), np.linspace(-delta, 1000, 20000), [1e6]])
    g_wide = np.abs(scilu_grad_np(x_wide, alpha_p, alpha_n, tau, delta))
    L_empirical_max = float(np.max(g_wide))
    lipschitz_holds = bool(L_empirical_max <= L_theory + 1e-12)

    # 5. Negative lobe minimum at x = -delta / 3 -> -4/27 * alpha_n * delta
    x_min_theory = -delta / 3.0
    y_min_theory = -(4.0 / 27.0) * alpha_n * delta
    y_min_eval = float(scilu_np(x_min_theory, alpha_p, alpha_n, tau, delta))
    x_neg_grid = np.linspace(-delta, 0.0, 50001)
    y_neg_grid = scilu_np(x_neg_grid, alpha_p, alpha_n, tau, delta)
    idx_min = int(np.argmin(y_neg_grid))
    min_err = float(abs(y_min_eval - y_min_theory))

    # 6. Asymptotic linear tail check: lim_{x->inf} [f(x) / x] = alpha_p * tau + alpha_n
    x_tail = 1e6
    tail_slope = float(scilu_np(x_tail, alpha_p, alpha_n, tau, delta) / x_tail)
    tail_err = float(abs(tail_slope - L_theory))

    # 7. Exact zero region check for x <= -delta
    x_zero = np.linspace(-100.0, -delta, 10000)
    max_abs_zero_region = float(np.max(np.abs(scilu_np(x_zero, alpha_p, alpha_n, tau, delta))))

    # 8. Zero-transcendental AST audit of scilu_functional
    src = inspect.getsource(scilu_functional)
    tree = ast.parse(src)
    forbidden = {"exp", "expm1", "tanh", "sinh", "cosh", "erf", "erfc", "log", "log1p", "sin", "cos", "sigmoid", "gelu", "silu"}
    found_forbidden = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in forbidden:
            found_forbidden.append(node.attr)
        elif isinstance(node, ast.Name) and node.id in forbidden:
            found_forbidden.append(node.id)

    results = {
        "params": {"alpha_p": alpha_p, "alpha_n": alpha_n, "tau": tau, "delta": delta},
        "seam_x0": {
            "f_jump": abs(f_0_pos - f_0_neg),
            "grad_jump": abs(g_0_pos - g_0_neg),
            "f_pos": f_0_pos,
            "f_neg": f_0_neg,
            "g_pos": g_0_pos,
            "g_neg": g_0_neg,
        },
        "seam_x_neg_delta": {
            "f_jump": abs(f_d_pos - f_d_neg),
            "grad_jump": abs(g_d_pos - g_d_neg),
        },
        "c2_analysis": {
            "f2_0_pos": f2_0_pos,
            "f2_0_neg": f2_0_neg,
            "c2_jump_at_0": abs(f2_0_pos - f2_0_neg),
            "c2_matching_alpha_p": c2_condition_ap,
            "is_c2_at_defaults": bool(abs(f2_0_pos - f2_0_neg) < 1e-9),
        },
        "gradient_verification": {
            "max_abs_error_vs_fd": max_grad_err,
            "mean_abs_error_vs_fd": mean_grad_err,
        },
        "lipschitz": {
            "theoretical_L": L_theory,
            "empirical_sup_grad": L_empirical_max,
            "bound_holds": lipschitz_holds,
        },
        "negative_lobe": {
            "x_min_theory": x_min_theory,
            "y_min_theory": y_min_theory,
            "y_min_eval": y_min_eval,
            "x_min_grid": float(x_neg_grid[idx_min]),
            "y_min_grid": float(y_neg_grid[idx_min]),
            "abs_error": min_err,
        },
        "tail_asymptote": {
            "x_probe": x_tail,
            "f_over_x": tail_slope,
            "theoretical_slope": L_theory,
            "abs_error": tail_err,
        },
        "exact_zero_region_max_abs": max_abs_zero_region,
        "transcendental_audit": {
            "forbidden_calls_found": sorted(set(found_forbidden)),
            "is_transcendental_free": len(found_forbidden) == 0,
        },
        "all_checks_passed": bool(
            abs(f_0_pos - f_0_neg) < 1e-7
            and abs(g_0_pos - g_0_neg) < 1e-6
            and abs(f_d_pos - f_d_neg) < 1e-12
            and abs(g_d_pos - g_d_neg) < 1e-6
            and max_grad_err < 1e-6
            and lipschitz_holds
            and min_err < 1e-12
            and max_abs_zero_region == 0.0
            and len(found_forbidden) == 0
        ),
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "math_verification.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    return results


if __name__ == "__main__":
    res = run_math_verification(out_dir=Path("results/json"))
    print(json.dumps(res, indent=2))
