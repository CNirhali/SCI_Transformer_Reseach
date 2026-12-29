"""Tests for activation registry, no-weight-decay groups, and PEFT helper."""

import torch

from scilu.activations import ACTIVATION_REGISTRY, SCILU, build_activation, get_param_groups_no_wd
from scilu.model import LlamaStyleConfig, LlamaStyleLM
from scilu.peft import enable_activation_peft, peft_parameter_summary


def test_all_activations_forward_backward_finite():
    x = torch.tensor([-100.0, -3.0, -1.5, -0.5, 0.0, 0.5, 5.0, 50.0, 100.0], requires_grad=True)
    for name in ACTIVATION_REGISTRY:
        act = build_activation(name)
        xg = x.detach().clone().requires_grad_(True)
        y = act(xg)
        assert y.shape == xg.shape
        assert torch.isfinite(y).all(), f"Non-finite output for {name}"
        y.sum().backward()
        assert torch.isfinite(xg.grad).all(), f"Non-finite grad for {name}"


def test_no_wd_param_groups_excludes_scilu_scalars():
    cfg = LlamaStyleConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, max_seq_len=16, activation="scilu")
    model = LlamaStyleLM(cfg)
    groups = get_param_groups_no_wd(model, weight_decay=0.1)
    assert len(groups) == 2
    assert groups[0]["weight_decay"] == 0.1
    assert groups[1]["weight_decay"] == 0.0
    no_wd_ids = {id(p) for p in groups[1]["params"]}
    for m in model.modules():
        if isinstance(m, SCILU):
            assert id(m.raw_alpha_p) in no_wd_ids
            assert id(m.raw_alpha_n) in no_wd_ids
            assert id(m.raw_tau) in no_wd_ids


def test_peft_freezes_backbone_only_scilu_trainable():
    cfg = LlamaStyleConfig(vocab_size=64, d_model=32, n_layers=3, n_heads=4, max_seq_len=16, activation="scilu")
    model = LlamaStyleLM(cfg)
    trainable = enable_activation_peft(model, unfreeze_delta=True)
    stats = peft_parameter_summary(model)
    assert len(trainable) == 3 * 4
    assert stats["trainable_params"] == 12
    assert stats["trainable_pct"] < 1.0
