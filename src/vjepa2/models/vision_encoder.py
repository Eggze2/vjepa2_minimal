"""Video Transformer encoder with tubelet embeddings and time/row/column RoPE."""

import torch
from torch import nn

from .transformer import (
    RotaryAttention, TransformerBlock, gather_tokens, grid_frequencies,
    initialize_transformer, rotary_axis_width, run_blocks,
)


class TubeletEmbedding(nn.Module):
    def __init__(self, dim, patch_size, tubelet_size):
        super().__init__()
        size = (tubelet_size, patch_size, patch_size)
        self.proj = nn.Conv3d(3, dim, kernel_size=size, stride=size)

    def forward(self, video):
        return self.proj(video).flatten(2).transpose(1, 2)


class VisionEncoder(nn.Module):
    """Encode [B,3,T,H,W]. Optional [B,K] indices select visible input tubelets."""

    def __init__(
        self, embed_dim=1408, depth=40, num_heads=22, mlp_hidden_dim=None,
        patch_size=16, tubelet_size=2, use_activation_checkpointing=False, use_sdpa=True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.tubelet_size = tubelet_size
        self.use_sdpa = use_sdpa
        self.use_activation_checkpointing = use_activation_checkpointing
        self.axis_width = rotary_axis_width(embed_dim, num_heads)
        self.patch_embed = TubeletEmbedding(embed_dim, patch_size, tubelet_size)
        if mlp_hidden_dim is None:
            mlp_hidden_dim = 6144 if embed_dim == 1408 else 4 * embed_dim
        self.blocks = nn.ModuleList(
            TransformerBlock(embed_dim, mlp_hidden_dim, RotaryAttention(embed_dim, num_heads, use_sdpa))
            for _ in range(depth)
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        initialize_transformer(self, self.blocks)

    def forward(self, video, indices=None):
        tokens = self.patch_embed(video)
        frames, height, width = video.shape[-3:]
        grid = (frames // self.tubelet_size, height // self.patch_size, width // self.patch_size)
        if indices is None:
            indices = torch.arange(tokens.shape[1], device=tokens.device)
        else:
            tokens = gather_tokens(tokens, indices)
        if not self.use_sdpa:
            # JEPA-WMs evaluates spatial RoPE phases in floating-point grid coordinates.
            indices = indices.float()
        frequencies = grid_frequencies(indices, grid, self.axis_width, tokens.dtype)
        tokens = run_blocks(self.blocks, tokens, frequencies,
                           checkpoint_activations=self.use_activation_checkpointing)
        return self.norm(tokens)
