"""Predict masked tubelet representations from visible encoder features."""

import torch
from torch import nn

from .transformer import (
    RotaryAttention, TransformerBlock, gather_tokens, grid_frequencies,
    initialize_transformer, rotary_axis_width, run_blocks,
)


class MaskedFeaturePredictor(nn.Module):
    """V-JEPA 2 predictor with a learned token for each mask configuration."""

    def __init__(self, embed_dim=1408, predictor_embed_dim=384, depth=12,
                 num_heads=12, num_mask_tokens=10, use_activation_checkpointing=False):
        super().__init__()
        self.use_activation_checkpointing = use_activation_checkpointing
        self.axis_width = rotary_axis_width(predictor_embed_dim, num_heads)
        self.predictor_embed = nn.Linear(embed_dim, predictor_embed_dim)
        self.mask_tokens = nn.ParameterList(
            nn.Parameter(torch.zeros(1, 1, predictor_embed_dim)) for _ in range(num_mask_tokens)
        )
        self.predictor_blocks = nn.ModuleList(
            TransformerBlock(predictor_embed_dim, 4 * predictor_embed_dim,
                             RotaryAttention(predictor_embed_dim, num_heads))
            for _ in range(depth)
        )
        self.predictor_norm = nn.LayerNorm(predictor_embed_dim, eps=1e-6)
        self.predictor_proj = nn.Linear(predictor_embed_dim, embed_dim)
        initialize_transformer(self, self.predictor_blocks)

    def forward(self, visible_tokens, visible_indices, target_indices, grid_shape, mask_index=0):
        """Return [B,K_target,D] in target_indices order. Each index addresses (t,row,col)."""
        visible = self.predictor_embed(visible_tokens)
        mask = self.mask_tokens[mask_index % len(self.mask_tokens)]
        targets = mask.expand(*target_indices.shape, -1)
        tokens = torch.cat((visible, targets), dim=1)
        indices = torch.cat((visible_indices, target_indices), dim=1)

        # Process patches in chronological raster order while retaining each example's mask.
        positions, order = indices.sort(dim=1)
        tokens = gather_tokens(tokens, order)
        frequencies = grid_frequencies(positions, grid_shape, self.axis_width, visible.dtype)
        tokens = run_blocks(self.predictor_blocks, tokens, frequencies,
                           checkpoint_activations=self.use_activation_checkpointing)
        tokens = self.predictor_norm(tokens)
        target_order = order.argsort(dim=1)[:, visible.shape[1]:]
        return self.predictor_proj(gather_tokens(tokens, target_order))
