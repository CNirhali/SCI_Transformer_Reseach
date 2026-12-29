"""Token-matched TinyGPT / Llama-style autoregressive LM ablation harness.

Downloads TinyShakespeare (~1.1 MB) into ``data/`` for real natural-language
character-level modeling, with an automatic deterministic fallback corpus if
running offline.
"""

from __future__ import annotations

import csv
import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

from scilu.activations import get_param_groups_no_wd
from scilu.model import LlamaStyleConfig, LlamaStyleLM

TINYSHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def _load_or_create_corpus(data_dir: Path) -> tuple[str, str]:
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "tinyshakespeare.txt"
    if path.exists() and path.stat().st_size > 100_000:
        return path.read_text(encoding="utf-8"), "tinyshakespeare"
    try:
        req = urllib.request.Request(TINYSHAKESPEARE_URL, headers={"User-Agent": "scilu-research/0.1"})
        raw = urllib.request.urlopen(req, timeout=15).read().decode("utf-8")
        if len(raw) > 100_000:
            path.write_text(raw, encoding="utf-8")
            return raw, "tinyshakespeare"
    except Exception:
        pass

    # Deterministic structured synthetic English-like fallback corpus (offline mode)
    rng = np.random.default_rng(2026)
    templates = [
        "In the transformer architecture, layer {n} maps token representations through attention and feedforward blocks.\n",
        "Quantization to INT8 and MXFP4 rewards bounded activation tails while preserving sparse zeros for efficiency.\n",
        "When the slope approaches {v}, gradient stability improves across residual streams during pretraining.\n",
        "Research on smooth nonlinearities balances expressivity near zero with linear growth at large magnitude.\n",
        "Experiment {n}: perplexity dropped as the learning rate decayed smoothly along the cosine schedule.\n",
    ]
    chunks = []
    for i in range(4000):
        t = templates[int(rng.integers(0, len(templates)))]
        chunks.append(t.format(n=int(rng.integers(1, 99)), v=f"{rng.uniform(0.1, 4.0):.2f}"))
    return "".join(chunks), "synthetic_structured_corpus"


def _encode_bytes(text: str) -> torch.Tensor:
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long)


def _sample_batch(data: torch.Tensor, batch_size: int, seq_len: int, device: torch.device):
    ix = torch.randint(0, data.size(0) - seq_len - 1, (batch_size,))
    x = torch.stack([data[i : i + seq_len] for i in ix]).to(device)
    y = torch.stack([data[i + 1 : i + seq_len + 1] for i in ix]).to(device)
    return x, y


def run_tiny_gpt_ablation(
    out_json_dir: Path | None = None,
    out_csv_dir: Path | None = None,
    data_dir: Path = Path("data"),
    activations: tuple[str, ...] = ("scilu", "swiglu", "xielu", "relu2", "gelu"),
    d_model: int = 96,
    n_layers: int = 3,
    n_heads: int = 4,
    seq_len: int = 64,
    batch_size: int = 16,
    steps: int = 240,
    eval_every: int = 40,
    eval_batches: int = 10,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text, corpus_name = _load_or_create_corpus(data_dir)
    tokens = _encode_bytes(text)
    split = int(0.9 * tokens.numel())
    train_data = tokens[:split]
    val_data = tokens[split:]
    vocab_size = 256

    summary = []
    histories = {}

    for act in activations:
        torch.manual_seed(seed)
        np.random.seed(seed)
        cfg = LlamaStyleConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            max_seq_len=seq_len,
            activation=act,
            dropout=0.0,
        )
        model = LlamaStyleLM(cfg).to(device)
        n_params = model.count_parameters()
        opt = torch.optim.AdamW(get_param_groups_no_wd(model, weight_decay=0.05), lr=lr, betas=(0.9, 0.95))

        def get_lr(step: int) -> float:
            warmup = max(1, steps // 10)
            if step < warmup:
                return lr * (step + 1) / warmup
            prog = (step - warmup) / max(1, steps - warmup)
            return lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))

        train_losses = []
        val_losses = []
        eval_step_list = []
        peak_act_overall = 0.0
        max_grad_norm = 0.0
        total_tokens = 0
        t0 = time.perf_counter()

        model.set_collect_stats(True)
        for step in range(steps):
            for pg in opt.param_groups:
                pg["lr"] = get_lr(step)
            xb, yb = _sample_batch(train_data, batch_size, seq_len, device)
            opt.zero_grad(set_to_none=True)
            _, loss = model(xb, yb)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            max_grad_norm = max(max_grad_norm, gn)
            opt.step()

            stats = model.aggregate_mlp_stats()
            if stats:
                peak_act_overall = max(peak_act_overall, stats["peak_abs"])
            train_losses.append(float(loss.item()))
            total_tokens += batch_size * seq_len

            if step == 0 or (step + 1) % eval_every == 0 or step == steps - 1:
                model.eval()
                vl_sum = 0.0
                ez_sum = 0.0
                nz_sum = 0.0
                cf_sum = 0.0
                with torch.no_grad():
                    # Deterministic val slice generator
                    vg = torch.Generator().manual_seed(999)
                    for _ in range(eval_batches):
                        ix = torch.randint(0, val_data.size(0) - seq_len - 1, (batch_size,), generator=vg)
                        vx = torch.stack([val_data[i : i + seq_len] for i in ix]).to(device)
                        vy = torch.stack([val_data[i + 1 : i + seq_len + 1] for i in ix]).to(device)
                        _, vloss = model(vx, vy)
                        vl_sum += float(vloss.item())
                        vs = model.aggregate_mlp_stats()
                        ez_sum += vs.get("mean_exact_zero_pct", 0.0)
                        nz_sum += vs.get("mean_near_zero_pct", 0.0)
                        cf_sum += vs.get("mean_crest_factor", 0.0)
                val_losses.append(vl_sum / eval_batches)
                eval_step_list.append(step + 1)
                last_ez = ez_sum / eval_batches
                last_nz = nz_sum / eval_batches
                last_cf = cf_sum / eval_batches
                model.train()

        elapsed = time.perf_counter() - t0
        final_val_loss = val_losses[-1]
        best_val_loss = min(val_losses)
        entry = {
            "activation": act,
            "is_glu": bool(model.blocks[0].mlp.is_glu),
            "mlp_hidden_dim": int(model.blocks[0].mlp.hidden_dim),
            "n_params": int(n_params),
            "tokens_seen": int(total_tokens),
            "elapsed_sec": round(elapsed, 2),
            "tokens_per_sec": round(total_tokens / max(elapsed, 1e-6), 1),
            "final_train_loss": float(np.mean(train_losses[-10:])),
            "final_val_loss": float(final_val_loss),
            "best_val_loss": float(best_val_loss),
            "final_val_ppl": float(math.exp(min(final_val_loss, 20.0))),
            "best_val_ppl": float(math.exp(min(best_val_loss, 20.0))),
            "peak_train_act": float(peak_act_overall),
            "val_crest_factor": float(last_cf),
            "val_exact_zero_pct": float(last_ez),
            "val_near_zero_pct": float(last_nz),
            "max_grad_norm": float(max_grad_norm),
        }
        summary.append(entry)
        histories[act] = {
            "eval_steps": eval_step_list,
            "val_losses": val_losses,
            "train_losses_sampled": train_losses[:: max(1, steps // 40)],
        }
        print(
            f"[TinyGPT] {act:7s} | params={n_params:,} (h={entry['mlp_hidden_dim']}) | "
            f"val_loss={final_val_loss:.4f} (ppl={entry['final_val_ppl']:.2f}) | "
            f"peak={peak_act_overall:.2f} | zero={last_ez:.1f}% | {entry['tokens_per_sec']:.0f} tok/s"
        )

    results = {
        "corpus": corpus_name,
        "corpus_bytes": int(tokens.numel()),
        "device": str(device),
        "config": {
            "d_model": d_model,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "seq_len": seq_len,
            "batch_size": batch_size,
            "steps": steps,
            "lr": lr,
            "seed": seed,
        },
        "summary": summary,
        "histories": histories,
    }

    if out_json_dir is not None:
        out_json_dir.mkdir(parents=True, exist_ok=True)
        (out_json_dir / "tiny_gpt_ablation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    if out_csv_dir is not None:
        out_csv_dir.mkdir(parents=True, exist_ok=True)
        with (out_csv_dir / "tiny_gpt_ablation.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            writer.writeheader()
            writer.writerows(summary)

    return results


if __name__ == "__main__":
    run_tiny_gpt_ablation(Path("results/json"), Path("results/csv"))
