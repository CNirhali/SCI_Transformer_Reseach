"""Llama-style Transformer building blocks and parameter-matched language model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from scilu.activations import GLU_ACTIVATIONS, build_activation


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def _precompute_rope(seq_len: int, head_dim: int, base: float = 10000.0, device=None):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    seq_len = x.size(2)
    c = cos[:seq_len].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[:seq_len].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        cos, sin = _precompute_rope(max_seq_len, self.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_rope(q.transpose(1, 2), self.rope_cos, self.rope_sin)
        k = _apply_rope(k.transpose(1, 2), self.rope_cos, self.rope_sin)
        v = v.transpose(1, 2)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class TransformerMLP(nn.Module):
    """Parameter-matched 2-matrix MLP or 3-matrix GLU MLP.

    For standard activations (SCILU, GELU, SiLU, ReLU^2, TeLU, xIELU, S4):
        2 matrices: up (d -> h), down (h -> d), default h = 4 * d (params = 8 * d^2).
    For GLU activations (SwiGLU, GeGLU, SinGLU):
        3 matrices: gate (d -> h_glu), up (d -> h_glu), down (h_glu -> d),
        default h_glu = round(8/3 * d / 8) * 8 (params ~= 8 * d^2, exact match!).
    """

    def __init__(
        self,
        d_model: int,
        activation: str = "scilu",
        hidden_dim: Optional[int] = None,
        dropout: float = 0.0,
        activation_kwargs: Optional[dict] = None,
    ):
        super().__init__()
        self.activation_name = activation.lower()
        self.is_glu = self.activation_name in GLU_ACTIVATIONS
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        if hidden_dim is None:
            if self.is_glu:
                raw_h = int(round((8.0 / 3.0) * d_model))
                # Round to multiple of 8 (or 64 for larger models) for tensor-core friendliness
                mult = 64 if d_model >= 512 else 8
                hidden_dim = max(mult, ((raw_h + mult // 2) // mult) * mult)
            else:
                hidden_dim = 4 * d_model
        self.hidden_dim = hidden_dim

        if self.is_glu:
            self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
            self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
            self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
            self.act = None
        else:
            self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
            self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
            self.act = build_activation(self.activation_name, **(activation_kwargs or {}))

        # Telemetry updated on forward when collect_stats=True
        self.collect_stats = False
        self.last_stats: dict[str, float] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_glu:
            g = self.w_gate(x)
            u = self.w_up(x)
            if self.activation_name == "swiglu":
                h = F.silu(g) * u
            elif self.activation_name == "geglu":
                h = F.gelu(g) * u
            elif self.activation_name == "singlu":
                h = torch.sin(g) * u
            else:
                raise ValueError(f"Unsupported GLU: {self.activation_name}")
        else:
            h = self.act(self.w_up(x))

        if self.collect_stats:
            with torch.no_grad():
                ha = h.detach().float()
                rms = ha.pow(2).mean().sqrt().clamp_min(1e-12)
                peak = ha.abs().max()
                self.last_stats = {
                    "peak_abs": float(peak.item()),
                    "crest_factor": float((peak / rms).item()),
                    "exact_zero_pct": float(100.0 * (ha == 0.0).float().mean().item()),
                    "near_zero_pct": float(100.0 * (ha.abs() < 0.05).float().mean().item()),
                }

        return self.w_down(self.dropout(h))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: "LlamaStyleConfig"):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg.d_model, cfg.n_heads, cfg.max_seq_len, cfg.dropout)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = TransformerMLP(
            cfg.d_model,
            activation=cfg.activation,
            hidden_dim=cfg.mlp_hidden_dim,
            dropout=cfg.dropout,
            activation_kwargs=cfg.activation_kwargs,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


@dataclass
class LlamaStyleConfig:
    vocab_size: int = 50257
    d_model: int = 192
    n_layers: int = 4
    n_heads: int = 6
    max_seq_len: int = 128
    mlp_hidden_dim: Optional[int] = None
    activation: str = "scilu"
    dropout: float = 0.0
    tie_embeddings: bool = True
    activation_kwargs: Optional[dict] = None

    def to_dict(self) -> dict:
        return asdict(self)


MODEL_PRESETS = {
    "tiny-cpu": dict(vocab_size=256, d_model=128, n_layers=4, n_heads=4, max_seq_len=128),
    "small-cpu": dict(vocab_size=4096, d_model=192, n_layers=4, n_heads=6, max_seq_len=128),
    "125m": dict(vocab_size=50257, d_model=768, n_layers=12, n_heads=12, max_seq_len=2048),
    "350m": dict(vocab_size=50257, d_model=1024, n_layers=24, n_heads=16, max_seq_len=2048),
    "1.1b": dict(vocab_size=50257, d_model=2048, n_layers=22, n_heads=32, max_seq_len=2048),
}


class LlamaStyleLM(nn.Module):
    def __init__(self, cfg: LlamaStyleConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self, trainable_only: bool = False) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def set_collect_stats(self, enabled: bool) -> None:
        for b in self.blocks:
            b.mlp.collect_stats = enabled

    def aggregate_mlp_stats(self) -> dict[str, float]:
        stats = [b.mlp.last_stats for b in self.blocks if b.mlp.last_stats]
        if not stats:
            return {}
        return {
            "peak_abs": float(max(s["peak_abs"] for s in stats)),
            "mean_crest_factor": float(sum(s["crest_factor"] for s in stats) / len(stats)),
            "mean_exact_zero_pct": float(sum(s["exact_zero_pct"] for s in stats) / len(stats)),
            "mean_near_zero_pct": float(sum(s["near_zero_pct"] for s in stats) / len(stats)),
        }

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.drop(self.tok_emb(idx))
        for blk in self.blocks:
            x = blk(x)
        logits = self.lm_head(self.norm_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss
