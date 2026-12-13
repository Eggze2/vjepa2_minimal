"""Transformer layers for the V-JEPA 2 visual encoder and action-conditioned predictor.

The rotary frequency layout follows Meta's published V-JEPA 2 implementation
(src/models/utils/modules.py, Meta Platforms, Inc. and affiliates, MIT license).
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def rotary_frequencies(positions: torch.Tensor, width: int, dtype: torch.dtype):
    """Return [batch,1,tokens,channels] tables for shared or per-example positions."""
    exponents = torch.arange(width // 2, device=positions.device, dtype=dtype) / (width / 2)
    rates = 1.0 / (10000**exponents)
    # einsum follows the checkpoint's autocast precision for phase calculation.
    positions = positions.reshape(-1, positions.shape[-1])
    angles = torch.einsum("bn,d->bnd", positions, rates).unsqueeze(1)
    # The checkpoint was trained with two copies of the entire frequency vector.
    return angles.cos().repeat(1, 1, 1, 2), angles.sin().repeat(1, 1, 1, 2)


def grid_frequencies(indices, grid_shape, axis_width, dtype):
    _, rows, columns = grid_shape
    coordinates = (indices // (rows * columns), indices // columns % rows, indices % columns)
    return tuple(rotary_frequencies(axis, axis_width, dtype) for axis in coordinates)


def gather_tokens(tokens, indices):
    """Select per-example token indices, preserving their order."""
    return tokens.gather(1, indices.unsqueeze(-1).expand(-1, -1, tokens.size(-1)))


def rotary_axis_width(dim, num_heads):
    if dim % num_heads or dim // num_heads < 6:
        raise ValueError("Attention requires equal-width heads with at least six rotary channels.")
    return 2 * (dim // num_heads // 6)


@torch.no_grad()
def initialize_transformer(model, blocks):
    """Initialize weights and scale the residual projections by block depth."""
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Conv3d)):
            nn.init.trunc_normal_(module.weight, std=0.02)
            nn.init.zeros_(module.bias)
    for position, block in enumerate(blocks, start=1):
        scale = math.sqrt(2 * position)
        block.attn.proj.weight.div_(scale)
        block.mlp.fc2.weight.div_(scale)


def run_blocks(blocks, tokens, *args, checkpoint_activations):
    """Recompute each training block during backward when activation storage is limited."""
    for block in blocks:
        recompute = checkpoint_activations and block.training and torch.is_grad_enabled()
        if recompute and (tokens.requires_grad or any(p.requires_grad for p in block.parameters())):
            tokens = checkpoint(block, tokens, *args, use_reentrant=False)
        else:
            tokens = block(tokens, *args)
    return tokens


def rotate(x, frequencies):
    cos, sin = frequencies
    even, odd = x.unflatten(-1, (-1, 2)).unbind(-1)
    quarter_turn = torch.stack((-odd, even), dim=-1).flatten(-2)
    return x * cos + quarter_turn * sin


def rotate_grid(x, frequencies):
    """Rotate consecutive channel groups using time, row and column coordinates."""
    axis_width = frequencies[0][0].shape[-1]
    rotated = [
        rotate(x[..., i * axis_width : (i + 1) * axis_width], table)
        for i, table in enumerate(frequencies)
    ]
    return torch.cat([*rotated, x[..., 3 * axis_width :]], dim=-1)


class RotaryAttention(nn.Module):
    def __init__(self, dim, num_heads, use_sdpa=True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_sdpa = use_sdpa
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def project_qkv(self, tokens):
        projections = self.qkv(tokens).unflatten(-1, (3, self.num_heads, self.head_dim))
        return projections.permute(2, 0, 3, 1, 4).unbind(0)

    def attend(self, q, k, v, mask=None):
        if self.use_sdpa:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            # JEPA-WMs uses explicit softmax for the unmasked ViT-g encoder.
            logits = (q @ k.transpose(-2, -1)) * self.head_dim**-0.5
            out = logits.softmax(dim=-1) @ v
        return self.proj(out.transpose(1, 2).flatten(2))

    def forward(self, tokens, frequencies):
        q, k, v = self.project_qkv(tokens)
        return self.attend(rotate_grid(q, frequencies), rotate_grid(k, frequencies), v)


class MLP(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, dim, hidden_dim, attention):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = attention
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MLP(dim, hidden_dim)

    def forward(self, tokens, *attention_args, **attention_kwargs):
        tokens = tokens + self.attn(self.norm1(tokens), *attention_args, **attention_kwargs)
        return tokens + self.mlp(self.norm2(tokens))
