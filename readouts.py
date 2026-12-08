"""V-JEPA 2 Figure 1: classification and language readouts for visual features."""

import torch
from torch import nn
from torch.nn import functional as F


class AttentiveProbe(nn.Module):
    """Read one class from frozen visual features [batch, patches, width]."""

    def __init__(self, width, num_classes, heads=4):
        super().__init__()
        self.heads = heads
        self.self_attention = nn.Sequential(*[
            nn.TransformerEncoderLayer(
                width, heads, dim_feedforward=4 * width, dropout=0.0,
                activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(3)
        ])
        self.query_token = nn.Parameter(torch.empty(1, 1, width))
        nn.init.trunc_normal_(self.query_token, std=0.02)
        self.to_query = nn.Linear(width, width)
        self.to_keys_values = nn.Linear(width, 2 * width)
        self.patch_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4 * width),
            nn.GELU(), nn.Linear(4 * width, width),
        )
        self.classifier = nn.Linear(width, num_classes)

    def forward(self, frozen_features):
        patches = self.self_attention(frozen_features)

        # Fourth block: a single learned query reads all the patches.
        query_token = self.query_token.expand(patches.size(0), -1, -1)
        query = self.to_query(query_token)
        key, value = self.to_keys_values(self.patch_norm(patches)).chunk(2, dim=-1)

        def split_heads(tokens):
            return tokens.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        pooled = F.scaled_dot_product_attention(
            split_heads(query), split_heads(key), split_heads(value)
        )
        pooled = query_token + pooled.transpose(1, 2).flatten(2)
        pooled = pooled + self.mlp(pooled)
        return self.classifier(pooled[:, 0])  # [B, classes]


class LanguageProjector(nn.Module):
    """Project visual tokens into the input width of a language model (Appendix E)."""

    def __init__(self, vision_width, language_width):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(vision_width, language_width), nn.GELU(),
            nn.Linear(language_width, language_width),
        )

    def forward(self, features):
        return self.projector(features)  # [B, patches, language_width]
