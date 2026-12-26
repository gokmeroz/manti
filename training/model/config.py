"""Load the Mantı decoder dimensions and count tied weights without PyTorch."""

from dataclasses import dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """One bias-free decoder with equal-sized heads and a shared vocabulary."""

    vocab_size: int
    bos_token_id: int
    eos_token_id: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    intermediate_size: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float

    def __post_init__(self):
        """Reject incompatible shapes and special IDs before allocating weights."""
        for size in (self.vocab_size, self.hidden_size, self.num_hidden_layers,
                     self.num_attention_heads, self.num_key_value_heads,
                     self.intermediate_size, self.max_position_embeddings):
            if type(size) is not int or size <= 0:
                raise ValueError("dimensions must be positive integers")
        if self.hidden_size % (2 * self.num_attention_heads):
            raise ValueError("RoPE needs an even number of coordinates per head")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("each KV head must serve equally many query heads")
        ids = (self.bos_token_id, self.eos_token_id)
        if ids[0] == ids[1] or any(type(i) is not int or not 0 <= i < self.vocab_size
                                   for i in ids):
            raise ValueError("BOS and EOS must be distinct vocabulary IDs")
        if not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0:
            raise ValueError("invalid RMSNorm epsilon")
        if not math.isfinite(self.rope_theta) or self.rope_theta < 1:
            raise ValueError("invalid RoPE base")

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attention_heads

    def parameter_count(self):
        """Count Q/O, K/V, three SwiGLU matrices and two norm scales per block."""
        d = self.hidden_size
        kv = self.num_key_value_heads * self.head_dim
        block = 2*d*d + 2*d*kv + 3*d*self.intermediate_size + 2*d
        return self.vocab_size*d + self.num_hidden_layers*block + d


def prototype():
    """Read the versioned Step 31 configuration relative to this module."""
    path = Path(__file__).resolve().parents[1] / "configs/manti-v0.1.json"
    return Config(**json.loads(path.read_text()))
