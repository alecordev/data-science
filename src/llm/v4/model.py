"""A small decoder-only transformer, Llama style: RoPE, RMSNorm, SwiGLU, grouped-query attention."""
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1
    n_kv_head: int = 0           # key/value heads (grouped-query attention); 0 means the same as n_head
    rope_base: float = 10000.0

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def kv_heads(self) -> int:
        return self.n_kv_head or self.n_head

    @property
    def ffn_dim(self) -> int:
        """SwiGLU has three matrices instead of two, so the hidden width is 8/3 of n_embd (about the
        parameters of a 4x GELU block), rounded up to a multiple of 64."""
        return -(-int(8 * self.n_embd / 3) // 64) * 64


class RMSNorm(nn.Module):
    """Scale by the root mean square of the features: LayerNorm without the mean and the bias."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x32 * self.weight).type_as(x)


def rope_tables(head_dim: int, block_size: int, base: float):
    """cos and sin for every position and every pair of features: shape (block_size, head_dim / 2)."""
    freq = 1.0 / base ** (torch.arange(0, head_dim, 2).float() / head_dim)
    angle = torch.outer(torch.arange(block_size).float(), freq)
    return angle.cos(), angle.sin()


def apply_rope(x, cos, sin):
    """Rotate each (even, odd) feature pair of x (B, heads, T, head_dim) by an angle that grows with the position."""
    x32 = x.float()
    x1, x2 = x32[..., 0::2], x32[..., 1::2]
    cos, sin = cos[: x.size(2)], sin[: x.size(2)]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2).type_as(x)


class Block(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        assert c.n_head % c.kv_heads == 0, "n_head must be a multiple of n_kv_head"
        self.n_head, self.n_kv, self.dropout = c.n_head, c.kv_heads, c.dropout
        self.hd = c.n_embd // c.n_head
        self.norm1, self.norm2 = RMSNorm(c.n_embd), RMSNorm(c.n_embd)
        self.q = nn.Linear(c.n_embd, c.n_head * self.hd, bias=False)
        self.kv = nn.Linear(c.n_embd, 2 * self.n_kv * self.hd, bias=False)
        self.proj = nn.Linear(c.n_embd, c.n_embd, bias=False)
        self.gate = nn.Linear(c.n_embd, c.ffn_dim, bias=False)
        self.up = nn.Linear(c.n_embd, c.ffn_dim, bias=False)
        self.down = nn.Linear(c.ffn_dim, c.n_embd, bias=False)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        h = self.norm1(x)
        q = self.q(h).view(B, T, self.n_head, self.hd).transpose(1, 2)
        k, v = self.kv(h).view(B, T, 2, self.n_kv, self.hd).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if self.n_kv != self.n_head:   # every group of query heads shares one key/value head
            rep = self.n_head // self.n_kv
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        a = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, C)))
        h = self.norm2(x)
        return x + self.drop(self.down(F.silu(self.gate(h)) * self.up(h)))


class GPT(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        assert c.n_embd % c.n_head == 0
        self.config = c
        self.wte = nn.Embedding(c.vocab_size, c.n_embd)
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.norm_f = RMSNorm(c.n_embd)
        self.head = nn.Linear(c.n_embd, c.vocab_size, bias=False)
        self.head.weight = self.wte.weight  # weight tying
        cos, sin = rope_tables(c.n_embd // c.n_head, c.block_size, c.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)   # derived from the config, not saved
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():  # scale residual projections
            if name.endswith(("proj.weight", "down.weight")):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * c.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx, targets=None):
        """Returns (logits, loss). Without targets, logits cover only the last position.
        Target positions equal to -100 are ignored (used to mask prompts in chat training)."""
        B, T = idx.shape
        assert T <= self.config.block_size, "sequence longer than block_size"
        x = self.drop(self.wte(idx))
        for b in self.blocks:
            x = b(x, self.rope_cos, self.rope_sin)
        x = self.norm_f(x)
        if targets is None:
            return self.head(x[:, [-1], :]), None
        logits = self.head(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.view(-1),
                               ignore_index=-100)
        return logits, loss

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def make_optimizer(self, lr: float, weight_decay: float = 0.1):
        decay = [p for p in self.parameters() if p.dim() >= 2]
        no_decay = [p for p in self.parameters() if p.dim() < 2]
        return torch.optim.AdamW(
            [{"params": decay, "weight_decay": weight_decay},
             {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95))
