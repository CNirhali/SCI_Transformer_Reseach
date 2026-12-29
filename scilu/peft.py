"""Activation-space PEFT utilities inspired by arXiv:2509.13240."""

from __future__ import annotations

import torch.nn as nn

from scilu.activations import SCILU


def enable_activation_peft(
    model: nn.Module,
    unfreeze_delta: bool = True,
    unfreeze_norms: bool = False,
) -> list[nn.Parameter]:
    """Freeze all backbone weights and unfreeze only per-layer SCILU scalars.

    Returns the list of trainable parameters.
    """
    for p in model.parameters():
        p.requires_grad = False

    trainable: list[nn.Parameter] = []
    for mod in model.modules():
        if isinstance(mod, SCILU):
            for name in ("raw_alpha_p", "raw_alpha_n", "raw_tau"):
                attr = getattr(mod, name)
                if isinstance(attr, nn.Parameter):
                    attr.requires_grad = True
                    trainable.append(attr)
                else:
                    # Convert buffer to trainable parameter for PEFT adaptation
                    param = nn.Parameter(attr.detach().clone())
                    setattr(mod, name, param)
                    trainable.append(param)
            if unfreeze_delta:
                attr = getattr(mod, "raw_delta")
                if isinstance(attr, nn.Parameter):
                    attr.requires_grad = True
                    trainable.append(attr)
                else:
                    param = nn.Parameter(attr.detach().clone())
                    setattr(mod, "raw_delta", param)
                    trainable.append(param)
        elif unfreeze_norms and mod.__class__.__name__.lower().endswith("norm"):
            for p in mod.parameters():
                p.requires_grad = True
                trainable.append(p)
    return trainable


def peft_parameter_summary(model: nn.Module) -> dict[str, float | int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "trainable_pct": float(100.0 * trainable / max(total, 1)),
    }
