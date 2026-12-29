"""Mathematical and autograd unit tests for SCILU."""

import torch
import pytest

from benchmarks.verify_math import run_math_verification
from scilu.activations import SCILU, scilu_analytic_forward, scilu_functional


def test_math_verification_passes():
    res = run_math_verification()
    assert res["all_checks_passed"], f"Math checks failed: {res}"
    assert res["transcendental_audit"]["is_transcendental_free"]
    assert res["lipschitz"]["bound_holds"]
    assert res["exact_zero_region_max_abs"] == 0.0
    assert res["seam_x0"]["f_jump"] < 1e-7
    assert res["seam_x0"]["grad_jump"] < 1e-6
    assert res["seam_x_neg_delta"]["f_jump"] < 1e-12
    assert res["seam_x_neg_delta"]["grad_jump"] < 1e-6


def test_inverse_softplus_init_exact():
    m = SCILU(alpha_p=0.5, alpha_n=0.25, tau=4.0, delta=1.5, learn_delta=True)
    assert torch.isclose(m.alpha_p, torch.tensor(0.5), atol=1e-5)
    assert torch.isclose(m.alpha_n, torch.tensor(0.25), atol=1e-5)
    assert torch.isclose(m.tau, torch.tensor(4.0), atol=1e-5)
    assert torch.isclose(m.delta, torch.tensor(1.5), atol=1e-5)
    assert abs(m.lipschitz_constant - 2.25) < 1e-5


def test_analytic_grad_matches_autograd_and_gradcheck():
    torch.manual_seed(0)
    # Test away from exact piecewise boundaries for strict double-precision gradcheck
    x = torch.tensor([-2.5, -1.1, -0.4, 0.3, 1.7, 5.2], dtype=torch.float64, requires_grad=True)
    ap = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    an = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
    tau = torch.tensor(4.0, dtype=torch.float64, requires_grad=True)
    delta = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(scilu_analytic_forward, (x, ap, an, tau, delta), eps=1e-6, atol=1e-5)

    # Also verify exact agreement with autograd functional path across seams
    xs = torch.tensor([-3.0, -1.5, -0.5, 0.0, 0.5, 10.0], dtype=torch.float64, requires_grad=True)
    xs2 = xs.detach().clone().requires_grad_(True)
    y_an = scilu_analytic_forward(xs, ap.detach(), an.detach(), tau.detach(), delta.detach())
    y_fn = scilu_functional(xs2, ap.detach(), an.detach(), tau.detach(), delta.detach())
    assert torch.allclose(y_an, y_fn, atol=1e-12)
    y_an.sum().backward()
    y_fn.sum().backward()
    assert torch.allclose(xs.grad, xs2.grad, atol=1e-12)
    assert torch.isfinite(xs.grad).all()
