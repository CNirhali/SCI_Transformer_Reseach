"""Activation-space PEFT benchmark: tune only SCILU's 4 scalars per layer."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
import torch.nn as nn

from benchmarks.bench_mlp_seeds import ResidualRMSNormMLPStack
from scilu.activations import get_param_groups_no_wd
from scilu.peft import enable_activation_peft, peft_parameter_summary


def run_peft_benchmark(
    out_json_dir: Path | None = None,
    seed: int = 7,
    d_model: int = 64,
    n_layers: int = 4,
    pretrain_steps: int = 200,
    adapt_steps: int = 120,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)

    # Source distribution
    W_src = torch.randn(d_model, d_model, generator=g) * (1.0 / d_model**0.5)
    x_src = torch.randn(1024, d_model, generator=g).to(device)
    y_src = (torch.tanh(x_src @ W_src.to(device)) + 0.5 * (x_src @ W_src.to(device))).to(device)

    # Shifted target distribution (higher nonlinearity & amplitude shift)
    x_tgt_tr = (torch.randn(512, d_model, generator=g) * 1.4).to(device)
    y_tgt_tr = (1.6 * torch.relu(x_tgt_tr @ W_src.to(device)) ** 1.25 - 0.3 * (x_tgt_tr @ W_src.to(device))).to(device)
    x_tgt_va = (torch.randn(256, d_model, generator=g) * 1.4).to(device)
    y_tgt_va = (1.6 * torch.relu(x_tgt_va @ W_src.to(device)) ** 1.25 - 0.3 * (x_tgt_va @ W_src.to(device))).to(device)

    # Pretrain base SCILU model on source task
    base = ResidualRMSNormMLPStack(d_model=d_model, n_layers=n_layers, activation="scilu").to(device)
    opt = torch.optim.AdamW(get_param_groups_no_wd(base, weight_decay=1e-2), lr=3e-3)
    for _ in range(pretrain_steps):
        idx = torch.randint(0, x_src.size(0), (128,), device=device)
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(base(x_src[idx]), y_src[idx])
        loss.backward()
        opt.step()

    with torch.no_grad():
        zero_shot_mse = float(nn.functional.mse_loss(base(x_tgt_va), y_tgt_va).item())

    # 1. Activation-space PEFT (only 4 scalars per layer!)
    peft_model = copy.deepcopy(base)
    trainable = enable_activation_peft(peft_model, unfreeze_delta=True, unfreeze_norms=False)
    peft_stats = peft_parameter_summary(peft_model)
    opt_p = torch.optim.Adam(trainable, lr=5e-2)
    peft_curve = []
    for s in range(adapt_steps):
        opt_p.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(peft_model(x_tgt_tr), y_tgt_tr)
        loss.backward()
        opt_p.step()
        if s % 10 == 0 or s == adapt_steps - 1:
            with torch.no_grad():
                peft_curve.append(float(nn.functional.mse_loss(peft_model(x_tgt_va), y_tgt_va).item()))

    # 2. Full fine-tuning reference
    ft_model = copy.deepcopy(base)
    ft_stats = peft_parameter_summary(ft_model)
    opt_f = torch.optim.AdamW(get_param_groups_no_wd(ft_model, weight_decay=1e-2), lr=1.5e-3)
    ft_curve = []
    for s in range(adapt_steps):
        opt_f.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(ft_model(x_tgt_tr), y_tgt_tr)
        loss.backward()
        opt_f.step()
        if s % 10 == 0 or s == adapt_steps - 1:
            with torch.no_grad():
                ft_curve.append(float(nn.functional.mse_loss(ft_model(x_tgt_va), y_tgt_va).item()))

    # Error reduction relative to zero-shot -> full FT gap
    peft_gain = zero_shot_mse - peft_curve[-1]
    ft_gain = zero_shot_mse - ft_curve[-1]
    recovery_pct = float(100.0 * peft_gain / max(ft_gain, 1e-12))

    results = {
        "device": str(device),
        "zero_shot_mse": zero_shot_mse,
        "peft": {
            **peft_stats,
            "final_mse": peft_curve[-1],
            "mse_reduction": peft_gain,
            "curve": peft_curve,
            "adapted_scalars": [b["mlp"].act.parameter_snapshot() for b in peft_model.blocks],
        },
        "full_ft": {
            **ft_stats,
            "final_mse": ft_curve[-1],
            "mse_reduction": ft_gain,
            "curve": ft_curve,
        },
        "recovery_of_full_ft_gain_pct": recovery_pct,
        "param_compression_ratio": float(ft_stats["trainable_params"] / max(peft_stats["trainable_params"], 1)),
    }

    if out_json_dir is not None:
        out_json_dir.mkdir(parents=True, exist_ok=True)
        (out_json_dir / "peft_benchmark.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    return results


if __name__ == "__main__":
    res = run_peft_benchmark(Path("results/json"))
    print(
        f"Zero-shot MSE: {res['zero_shot_mse']:.4f} | "
        f"SCILU-PEFT ({res['peft']['trainable_params']} params, {res['peft']['trainable_pct']:.4f}%): {res['peft']['final_mse']:.4f} | "
        f"Full FT ({res['full_ft']['trainable_params']} params): {res['full_ft']['final_mse']:.4f} | "
        f"Recovery: {res['recovery_of_full_ft_gain_pct']:.1f}%"
    )
