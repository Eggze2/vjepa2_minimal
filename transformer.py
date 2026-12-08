"""The Transformer shared by the video encoder and the two predictors."""

import torch
from torch import nn


def grid_positions(time, rows, cols, device):
    """Coordinates in the same time-major order as Conv3d.flatten(2)."""
    axes = [torch.arange(size, device=device) for size in (time, rows, cols)]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)


def rope_3d(x, positions):
    """x: [B, heads, tokens, head_width]. positions: [B, tokens, 3]."""
    axis_width = 2 * (x.size(-1) // 6)
    frequencies = torch.arange(0, axis_width, 2, device=x.device) / axis_width
    frequencies = 10000.0 ** (-frequencies)

    rotated = []
    for axis in range(3):  # time, row, column
        start = axis * axis_width
        part = x[..., start : start + axis_width]
        coordinate = positions[..., axis].clamp_min(0)  # -1 = no spatial position
        angles = coordinate[..., None] * frequencies
        # The original V-JEPA 2 release tiles the frequencies in this order.
        angles = angles.repeat(1, 1, 2).unsqueeze(1).to(x.dtype)
        even, odd = part[..., 0::2], part[..., 1::2]
        quarter_turn = torch.stack((-odd, even), dim=-1).flatten(-2)
        rotated.append(part * angles.cos() + quarter_turn * angles.sin())
    rotated.append(x[..., 3 * axis_width :])  # leftover head channels pass through
    return torch.cat(rotated, dim=-1)


class TransformerBlock(nn.Module):
    def __init__(self, width, heads, mlp_ratio=4.0):
        super().__init__()
        if heads <= 0 or width % heads or width // heads < 6:
            raise ValueError("Each head needs at least six channels for three-axis RoPE.")
        self.heads = heads
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width, eps=1e-6)
        hidden = int(width * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))

    def forward(self, tokens, positions, allowed=None):
        batch, count, width = tokens.shape
        qkv = self.qkv(self.norm1(tokens)).reshape(batch, count, 3, self.heads, width // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        query = rope_3d(query, positions)
        key = rope_3d(key, positions)
        scores = (query @ key.transpose(-2, -1)) * (query.size(-1) ** -0.5)
        if allowed is not None:  # [tokens, tokens], shared across the batch and heads
            scores = scores.masked_fill(~allowed, float("-inf"))
        context = scores.softmax(dim=-1) @ value
        tokens = tokens + self.output(context.transpose(1, 2).reshape(batch, count, width))
        return tokens + self.mlp(self.norm2(tokens))


class Transformer(nn.Module):
    def __init__(self, width, depth, heads, mlp_ratio=4.0):
        super().__init__()
        self.blocks = nn.ModuleList(TransformerBlock(width, heads, mlp_ratio) for _ in range(depth))
        self.norm = nn.LayerNorm(width, eps=1e-6)

    def forward(self, tokens, positions, allowed=None):
        for block in self.blocks:
            tokens = block(tokens, positions, allowed)
        return self.norm(tokens)
