"""Tests for Triton kernel fallback parity and LlamaStyleLM parameter matching."""

import pytest
import torch

from scilu.activations import SCILU
from scilu.cuda_kernel import CUDA_KERNEL_AVAILABLE, scilu_cuda_forward
from scilu.model import LlamaStyleConfig, LlamaStyleLM
from scilu.triton_kernel import scilu_fused


def test_scilu_fused_fallback_matches_module():
    torch.manual_seed(0)
    m = SCILU(alpha_p=0.5, alpha_n=0.25, tau=4.0, delta=1.5, learn_delta=True)
    x1 = torch.randn(32, 64, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y1 = m(x1)
    y2 = scilu_fused(x2, m.alpha_p, m.alpha_n, m.tau, m.delta, prefer_triton=False)
    assert torch.allclose(y1, y2, atol=1e-6)
    y1.sum().backward()
    y2.sum().backward()
    assert torch.allclose(x1.grad, x2.grad, atol=1e-6)


def test_parameter_matching_scilu_vs_swiglu():
    cfg_s = LlamaStyleConfig(vocab_size=256, d_model=96, n_layers=3, n_heads=4, max_seq_len=64, activation="scilu")
    cfg_g = LlamaStyleConfig(vocab_size=256, d_model=96, n_layers=3, n_heads=4, max_seq_len=64, activation="swiglu")
    ms = LlamaStyleLM(cfg_s)
    mg = LlamaStyleLM(cfg_g)
    diff_pct = abs(ms.count_parameters() - mg.count_parameters()) / mg.count_parameters() * 100.0
    assert diff_pct < 2.0, f"Expected close param match, got {diff_pct:.2f}%"


def test_lm_loss_decreases_over_steps():
    torch.manual_seed(0)
    cfg = LlamaStyleConfig(vocab_size=32, d_model=32, n_layers=2, n_heads=4, max_seq_len=16, activation="scilu")
    model = LlamaStyleLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(0, 32, (8, 16))
    y = torch.roll(x, shifts=-1, dims=1)
    _, loss0 = model(x, y)
    for _ in range(15):
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        opt.step()
    assert loss.item() < loss0.item()


@pytest.mark.skipif(not CUDA_KERNEL_AVAILABLE, reason="NVRTC CUDA kernel unavailable")
def test_cuda_fused_kernel_parity():
    torch.manual_seed(0)
    m_cuda = SCILU(learn_delta=True, use_cuda_kernel=True).cuda()
    m_ref = SCILU(learn_delta=True, use_cuda_kernel=False, use_analytic_grad=False).cuda()
    m_ref.load_state_dict(m_cuda.state_dict())

    for shape in ((512, 1024), (127, 13)):
        x1 = torch.randn(*shape, device="cuda", dtype=torch.float32, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        y1 = m_cuda(x1)
        y2 = m_ref(x2)
        assert torch.allclose(y1, y2, atol=1e-5, rtol=1e-5)
        g = torch.randn_like(y1)
        y1.backward(g)
        y2.backward(g)
        assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)
        for p1, p2 in zip(m_cuda.parameters(), m_ref.parameters()):
            assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-4)
        m_cuda.zero_grad()
        m_ref.zero_grad()
