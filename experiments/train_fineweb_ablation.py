"""FineWeb-Edu streaming DDP/bf16 pretraining harness (125M / 350M / 1.1B / tiny-cpu).

Example (single GPU / multi-GPU DDP):
    torchrun --standalone --nproc_per_node=8 experiments/train_fineweb_ablation.py \
        --preset 125m --activation scilu --max-steps 5000 --bf16

Example (local CPU smoke run):
    python experiments/train_fineweb_ablation.py --preset tiny-cpu --activation scilu --max-steps 5 --synthetic
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from scilu.activations import get_param_groups_no_wd
from scilu.model import MODEL_PRESETS, LlamaStyleConfig, LlamaStyleLM


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FineWeb-Edu Llama-style activation ablation")
    p.add_argument("--preset", choices=sorted(MODEL_PRESETS.keys()), default="125m")
    p.add_argument("--activation", default="scilu")
    p.add_argument("--max-steps", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--dataset-config", default="sample-10BT")
    p.add_argument("--tokenizer", default="gpt2")
    p.add_argument("--synthetic", action="store_true", help="Use deterministic synthetic token stream (offline test)")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, default=Path("results/fineweb"))
    return p.parse_args()


def _init_ddp():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = dist.get_world_size()
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return True, rank, local_rank, world_size
    return False, 0, 0, 1


def _stream_batches(args: argparse.Namespace, seq_len: int, vocab_size: int, device: torch.device, rank: int, world_size: int):
    if args.synthetic:
        g = torch.Generator().manual_seed(args.seed + rank)
        while True:
            x = torch.randint(0, vocab_size, (args.batch_size, seq_len + 1), generator=g).to(device)
            yield x[:, :-1], x[:, 1:]
    else:
        from datasets import load_dataset
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        ds = load_dataset(args.dataset, name=args.dataset_config, split="train", streaming=True)
        buf: list[int] = []
        chunk = args.batch_size * (seq_len + 1)
        for i, row in enumerate(ds):
            if i % world_size != rank:
                continue
            buf.extend(tok.encode(row["text"], add_special_tokens=False))
            buf.append(tok.eos_token_id or 0)
            while len(buf) >= chunk:
                arr = torch.tensor(buf[:chunk], dtype=torch.long).view(args.batch_size, seq_len + 1).to(device)
                buf = buf[chunk:]
                yield arr[:, :-1], arr[:, 1:]


def main():
    args = parse_args()
    is_ddp, rank, local_rank, world_size = _init_ddp()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed + rank)
    preset = dict(MODEL_PRESETS[args.preset])
    if args.seq_len is not None:
        preset["max_seq_len"] = args.seq_len
    cfg = LlamaStyleConfig(**preset, activation=args.activation)
    model = LlamaStyleLM(cfg).to(device)
    raw_model = model
    if is_ddp:
        model = DDP(model, device_ids=[local_rank] if torch.cuda.is_available() else None)

    opt = torch.optim.AdamW(
        get_param_groups_no_wd(raw_model, weight_decay=args.weight_decay),
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )

    use_bf16 = args.bf16 and device.type == "cuda"
    amp_ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16) if use_bf16 else torch.amp.autocast(device_type="cpu", enabled=False)

    data_iter = _stream_batches(args, cfg.max_seq_len, cfg.vocab_size, device, rank, world_size)
    raw_model.set_collect_stats(True)

    run_dir = args.out_dir / f"{args.preset}_{args.activation}_seed{args.seed}"
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(
            json.dumps({**cfg.to_dict(), "args": {k: str(v) for k, v in vars(args).items()}, "n_params": raw_model.count_parameters()}, indent=2),
            encoding="utf-8",
        )
        csv_f = (run_dir / "metrics.csv").open("w", newline="", encoding="utf-8")
        writer = csv.DictWriter(
            csv_f,
            fieldnames=["step", "tokens_seen", "loss", "ppl", "lr", "grad_norm", "peak_act", "exact_zero_pct", "near_zero_pct", "tok_per_sec"],
        )
        writer.writeheader()
    else:
        csv_f = None
        writer = None

    tokens_per_step = args.batch_size * args.grad_accum * cfg.max_seq_len * world_size
    t_start = time.perf_counter()

    for step in range(1, args.max_steps + 1):
        if step <= args.warmup_steps:
            cur_lr = args.lr * step / max(1, args.warmup_steps)
        else:
            prog = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
            cur_lr = args.lr * (args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            xb, yb = next(data_iter)
            with amp_ctx:
                _, loss = model(xb, yb)
                loss = loss / args.grad_accum
            loss.backward()
            loss_acc += float(loss.detach().item())

        gn = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip).item())
        opt.step()

        if rank == 0 and (step == 1 or step % args.log_every == 0 or step == args.max_steps):
            elapsed = max(time.perf_counter() - t_start, 1e-6)
            stats = raw_model.aggregate_mlp_stats()
            row = {
                "step": step,
                "tokens_seen": step * tokens_per_step,
                "loss": round(loss_acc, 5),
                "ppl": round(math.exp(min(loss_acc, 20.0)), 3),
                "lr": round(cur_lr, 8),
                "grad_norm": round(gn, 4),
                "peak_act": round(stats.get("peak_abs", 0.0), 4),
                "exact_zero_pct": round(stats.get("mean_exact_zero_pct", 0.0), 3),
                "near_zero_pct": round(stats.get("mean_near_zero_pct", 0.0), 3),
                "tok_per_sec": round((step * tokens_per_step) / elapsed, 1),
            }
            writer.writerow(row)
            csv_f.flush()
            print(f"[{args.preset}/{args.activation}] step {step}/{args.max_steps} | loss={row['loss']:.4f} | ppl={row['ppl']:.2f} | peak={row['peak_act']:.2f} | zero={row['exact_zero_pct']:.1f}% | {row['tok_per_sec']:.0f} tok/s")

    if csv_f is not None:
        csv_f.close()
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
