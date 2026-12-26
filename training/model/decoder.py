"""PyTorch reference for Mantı's full-prefix, causal text decoder."""

import torch
from torch import nn
from torch.nn import functional as F

from .config import Config


def rotate(x, cos, sin):
    """Rotate adjacent coordinate pairs per head as in the scalar C kernel."""
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class Block(nn.Module):
    """Pre-normalized grouped-query attention followed by a SwiGLU residual."""

    def __init__(self, cfg: Config):
        super().__init__()
        d, f = cfg.hidden_size, cfg.intermediate_size
        self.head_dim = cfg.head_dim
        kv = cfg.num_key_value_heads * self.head_dim

        # Only K and V project to fewer coordinates than the residual stream.
        self.attention_norm = nn.RMSNorm(d, eps=cfg.rms_norm_eps)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, kv, bias=False)
        self.v = nn.Linear(d, kv, bias=False)
        self.o = nn.Linear(d, d, bias=False)

        self.ffn_norm = nn.RMSNorm(d, eps=cfg.rms_norm_eps)
        self.gate = nn.Linear(d, f, bias=False)
        self.up = nn.Linear(d, f, bias=False)
        self.down = nn.Linear(f, d, bias=False)

    def forward(self, x, cos, sin):
        """Keep batch and time separate and return one residual row per input."""
        normalized = self.attention_norm(x)

        def heads(projection):
            """Move heads before time for scaled dot-product attention."""
            return projection(normalized).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        # Consecutive query heads share a KV head. Values carry no rotation.
        attention = F.scaled_dot_product_attention(
            rotate(heads(self.q), cos, sin), rotate(heads(self.k), cos, sin),
            heads(self.v), is_causal=True, enable_gqa=True,
        )
        x = x + self.o(attention.transpose(1, 2).flatten(2))

        # Only the gate branch uses SiLU. Normalize after the first residual.
        hidden = self.ffn_norm(x)
        return x + self.down(F.silu(self.gate(hidden)) * self.up(hidden))


class Decoder(nn.Module):
    """Map integer IDs [batch, time] to raw scores [batch, time, vocabulary]."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.config = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        # The table also projects normalized outputs. Use small initial logits.
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.layers = nn.ModuleList(Block(cfg) for _ in range(cfg.num_hidden_layers))
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight

        # Rebuild the shared position tables from config on load. They have
        # no gradients and contribute no parameters to a saved checkpoint.
        coords = torch.arange(0, cfg.head_dim, 2, dtype=torch.float32)
        frequency = cfg.rope_theta ** (-coords / cfg.head_dim)
        angles = torch.arange(cfg.max_position_embeddings)[:, None] * frequency
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, ids):
        """Use every supplied position, rejecting empty or oversized prefixes."""
        if ids.ndim != 2 or not ids.size(0) or not 0 < ids.size(1) <= len(self.cos):
            raise ValueError("expected a nonempty batch within the context limit")
        length = ids.size(1)
        x = self.embedding(ids)
        for layer in self.layers:
            x = layer(x, self.cos[:length], self.sin[:length])
        return self.lm_head(self.norm(x))
