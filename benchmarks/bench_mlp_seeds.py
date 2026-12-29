"""Multi-seed residual RMSNorm-MLP training benchmark with outlier injection."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from scilu.activations import get_param_groups_no_wd
from scilu.model import RMSNorm, TransformerMLP


class ResidualRMSNormMLPStack(nn.Module):
    def __init__(self, d_model: int, n_layers: int, activation: str):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm": RMSNorm(d_model),
                        "mlp": TransformerMLP(d_model, activation=activation),
                    }
                )
                for _ in range(n_layers)
            ]
        )
        self.out_norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, d_model, bias=False)

    def set_collect_stats(self, flag: bool) -> None:
        for b in self.blocks:
            b["mlp"].collect_stats = flag

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for b in self.blocks:
            x = x + b["mlp"](b["norm"](x))
        return self.head(self.out_norm(x))


def _make_teacher_data(
    n_train: int,
    n_val: int,
    d_model: int,
    seed: int = 1234,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    W1 = torch.randn(d_model, d_model * 2, generator=g) * (1.0 / d_model**0.5)
    W2 = torch.randn(d_model * 2, d_model, generator=g) * (1.0 / (d_model * 2) ** 0.5)
    W3 = torch.randn(d_model, d_model, generator=g) * (1.0 / d_model**0.5)

    def gen(n: int):
        x = torch.randn(n, d_model, generator=g)
        # Inject realistic heavy-tail spikes (1% of elements scaled 6x)
        spike_mask = torch.rand(n, d_model, generator=g) < 0.01
        x = torch.where(spike_mask, x * 6.0, x)
        h = torch.sin(x @ W1) + 0.5 * torch.tanh(x @ W1)
        y = 0.6 * (h @ W2) + 0.4 * ((x * torch.sigmoid(x)) @ W3)
        y = (y - y.mean(dim=0)) / y.std(dim=0).clamp_min(1e-6)
        return x, y

    x_tr, y_tr = gen(n_train)
    x_va, y_va = gen(n_val)
    return x_tr, y_tr, x_va, y_va


def run_mlp_benchmark(
    out_json_dir: Path | None = None,
    out_csv_dir: Path | None = None,
    seeds: tuple[int, ...] = (0, 1, 2),
    steps: int = 200,
    d_model: int = 64,
    n_layers: int = 3,
    batch_size: int = 128,
    lr: float = 3e-3,
    activations: tuple[str, ...] = ("gelu", "silu", "relu2", "telu", "xielu", "s4", "swiglu", "scilu"),
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_tr, y_tr, x_va, y_va = _make_teacher_data(n_train=2048, n_val=512, d_model=d_model)
    x_tr, y_tr, x_va, y_va = x_tr.to(device), y_tr.to(device), x_va.to(device), y_va.to(device)

    per_run = []
    curves: dict[str, list[list[float]]] = {a: [] for a in activations}

    for act in activations:
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = ResidualRMSNormMLPStack(d_model=d_model, n_layers=n_layers, activation=act).to(device)
            n_params = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(get_param_groups_no_wd(model, weight_decay=1e-2), lr=lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

            peak_act_max = 0.0
            grad_norm_max = 0.0
            val_hist = []
            best_val = float("inf")
            last_sparsity = 0.0
            last_near_zero = 0.0
            last_crest = 0.0

            model.set_collect_stats(True)
            for step in range(steps):
                idx = torch.randint(0, x_tr.size(0), (batch_size,), device=device)
                xb, yb = x_tr[idx], y_tr[idx]
                opt.zero_grad(set_to_none=True)
                pred = model(xb)
                loss = nn.functional.mse_loss(pred, yb)
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                grad_norm_max = max(grad_norm_max, gn)
                opt.step()
                sched.step()

                # Track peak training activations across blocks
                step_peak = max(b["mlp"].last_stats["peak_abs"] for b in model.blocks)
                peak_act_max = max(peak_act_max, step_peak)

                if step % 10 == 0 or step == steps - 1:
                    model.eval()
                    with torch.no_grad():
                        va_pred = model(x_va)
                        va_loss = float(nn.functional.mse_loss(va_pred, y_va).item())
                        best_val = min(best_val, va_loss)
                        val_hist.append(va_loss)
                        last_sparsity = float(np.mean([b["mlp"].last_stats["exact_zero_pct"] for b in model.blocks]))
                        last_near_zero = float(np.mean([b["mlp"].last_stats["near_zero_pct"] for b in model.blocks]))
                        last_crest = float(np.mean([b["mlp"].last_stats["crest_factor"] for b in model.blocks]))
                    model.train()

            curves[act].append(val_hist)
            run_entry = {
                "activation": act,
                "seed": seed,
                "n_params": n_params,
                "final_val_mse": val_hist[-1],
                "min_val_mse": best_val,
                "peak_train_act": peak_act_max,
                "val_crest_factor": last_crest,
                "exact_zero_pct": last_sparsity,
                "near_zero_pct": last_near_zero,
                "max_grad_norm": grad_norm_max,
            }
            if act == "scilu":
                run_entry["learned_scilu_params"] = [
                    b["mlp"].act.parameter_snapshot() for b in model.blocks
                ]
            per_run.append(run_entry)

    # Aggregate mean ± std across seeds
    summary = []
    mean_curves = {}
    eval_steps = list(range(0, steps, 10)) + ([steps - 1] if (steps - 1) % 10 != 0 else [])
    for act in activations:
        rs = [r for r in per_run if r["activation"] == act]
        arr_curve = np.array(curves[act], dtype=np.float64)
        mean_curves[act] = {
            "mean": arr_curve.mean(axis=0).tolist(),
            "std": arr_curve.std(axis=0).tolist(),
        }
        summary.append(
            {
                "activation": act,
                "n_params": rs[0]["n_params"],
                "final_mse_mean": float(np.mean([r["final_val_mse"] for r in rs])),
                "final_mse_std": float(np.std([r["final_val_mse"] for r in rs])),
                "min_mse_mean": float(np.mean([r["min_val_mse"] for r in rs])),
                "min_mse_std": float(np.std([r["min_val_mse"] for r in rs])),
                "peak_act_mean": float(np.mean([r["peak_train_act"] for r in rs])),
                "val_crest_mean": float(np.mean([r["val_crest_factor"] for r in rs])),
                "exact_zero_pct_mean": float(np.mean([r["exact_zero_pct"] for r in rs])),
                "near_zero_pct_mean": float(np.mean([r["near_zero_pct"] for r in rs])),
                "max_grad_norm_mean": float(np.mean([r["max_grad_norm"] for r in rs])),
            }
        )

    results = {
        "device": str(device),
        "seeds": list(seeds),
        "steps": steps,
        "d_model": d_model,
        "n_layers": n_layers,
        "eval_steps": eval_steps,
        "summary": summary,
        "per_run": per_run,
        "curves": mean_curves,
    }

    if out_json_dir is not None:
        out_json_dir.mkdir(parents=True, exist_ok=True)
        (out_json_dir / "mlp_seeds_benchmark.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    if out_csv_dir is not None:
        out_csv_dir.mkdir(parents=True, exist_ok=True)
        with (out_csv_dir / "mlp_seeds_summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            writer.writeheader()
            writer.writerows(summary)

    return results


if __name__ == "__main__":
    res = run_mlp_benchmark(Path("results/json"), Path("results/csv"))
    for s in sorted(res["summary"], key=lambda r: r["min_mse_mean"]):
        print(
            f"{s['activation']:8s} | params={s['n_params']:6d} | min_MSE={s['min_mse_mean']:.4f}±{s['min_mse_std']:.4f} "
            f"| peak={s['peak_act_mean']:6.2f} | zero={s['exact_zero_pct_mean']:5.1f}%"
        )
