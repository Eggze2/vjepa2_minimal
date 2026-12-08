"""Stage 1 of V-JEPA 2. Paper §2.1, Figure 2 (left) and Equation (1)."""

from copy import deepcopy
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from transformer import Transformer, grid_positions


# (number of spatial blocks, approximate area fraction of EACH block).
MASK_RECIPES = ((8, 0.15), (2, 0.70))


def select_tokens(tokens, indices):
    """Select different token IDs for each clip: [B, N, D] -> [B, K, D]."""
    return tokens.gather(1, indices.unsqueeze(-1).expand(-1, -1, tokens.size(-1)))


def multiblock_mask(grid, block_count, area_fraction, batch_size, device):
    """One spatial mask per view, shared across time and, for the demo, across clips."""
    nt, nh, nw = grid
    if nh * nw < 2:
        raise ValueError("Masking needs at least two spatial patches.")
    aspect = torch.empty(()).uniform_(0.75, 1.5).item()
    area = max(1, int(nh * nw * area_fraction))
    height = min(nh, max(1, round(sqrt(area * aspect))))
    width = min(nw, max(1, round(sqrt(area / aspect))))
    if height * width == nh * nw:  # Rounding on a tiny grid must leave context.
        if height >= width:
            height -= 1
        else:
            width -= 1

    hidden = torch.zeros(nh, nw, dtype=torch.bool)
    for _ in range(block_count):
        top = torch.randint(nh - height + 1, ()).item()
        left = torch.randint(nw - width + 1, ()).item()
        proposed = hidden.clone()
        proposed[top : top + height, left : left + width] = True
        if not proposed.all():  # Overlap is fine; keep some context on small grids.
            hidden = proposed

    hidden = hidden.expand(nt, nh, nw).reshape(-1)
    visible_ids = (~hidden).nonzero(as_tuple=True)[0].to(device)
    hidden_ids = hidden.nonzero(as_tuple=True)[0].to(device)
    return visible_ids.expand(batch_size, -1), hidden_ids.expand(batch_size, -1)


class VideoEncoder(nn.Module):
    """E_theta: map each non-overlapping tubelet to a contextual feature."""
    def __init__(self, width=96, depth=2, heads=4, patch_size=16, tubelet_size=2):
        super().__init__()
        self.width = width
        self.patch_size = patch_size
        self.tubelet_size = tubelet_size
        tubelet = (tubelet_size, patch_size, patch_size)
        self.tubelet_embed = nn.Conv3d(3, width, kernel_size=tubelet, stride=tubelet)
        self.transformer = Transformer(width, depth, heads, mlp_ratio=48 / 11)

    def grid_shape(self, video):
        frames, height, width = video.shape[-3:]
        t, p = self.tubelet_size, self.patch_size
        if frames % t or height % p or width % p:
            raise ValueError("Clip dimensions must be divisible by the tubelet dimensions.")
        return frames // t, height // p, width // p

    def forward(self, video, indices=None):
        grid = self.grid_shape(video)
        tokens = self.tubelet_embed(video).flatten(2).transpose(1, 2)
        positions = grid_positions(*grid, video.device).expand(video.size(0), -1, -1)
        if indices is not None:  # Remove hidden tubelets BEFORE encoder attention.
            tokens = select_tokens(tokens, indices)
            positions = select_tokens(positions, indices)
        return self.transformer(tokens, positions)


class MaskedPredictor(nn.Module):
    """P_phi: one prediction per requested hidden address, in the caller's order."""
    def __init__(self, width=96, pred_width=48, depth=2, heads=4):
        super().__init__()
        self.input_projection = nn.Linear(width, pred_width)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_width))
        self.transformer = Transformer(pred_width, depth, heads)
        self.output_projection = nn.Linear(pred_width, width)

    def forward(self, context, positions, visible_ids, hidden_ids):
        visible = self.input_projection(context)
        # Both views have the same clip length and use the same learned placeholder.
        placeholders = self.mask_token.expand(*hidden_ids.shape, -1)
        tokens = torch.cat((visible, placeholders), dim=1)
        ids = torch.cat((visible_ids, hidden_ids), dim=1)
        features = self.transformer(tokens, positions[ids])
        return self.output_projection(features[:, visible.size(1):])


class VJEPA2(nn.Module):
    """The student, its masked-feature predictor and the moving-average teacher."""
    def __init__(self, width=96, pred_width=48, depth=2, pred_depth=2, heads=4,
                 patch_size=16, tubelet_size=2, pred_heads=None):
        super().__init__()
        if pred_heads is None:
            pred_heads = heads
        self.encoder = VideoEncoder(width, depth, heads, patch_size, tubelet_size)
        self.predictor = MaskedPredictor(width, pred_width, pred_depth, pred_heads)
        self.target_encoder = deepcopy(self.encoder).requires_grad_(False)

    def sample_masks(self, video):
        grid = self.encoder.grid_shape(video)
        return [multiblock_mask(grid, count, area, video.size(0), video.device)
                for count, area in MASK_RECIPES]

    @torch.no_grad()
    def target_features(self, video):
        full_clip = self.target_encoder(video)
        return F.layer_norm(full_clip, (full_clip.size(-1),))

    def pretraining_loss(self, video, views=None):
        """Equation (1): compare predictions and teacher features ONLY at hidden positions."""
        if views is None:
            views = self.sample_masks(video)
        teacher = self.target_features(video)
        positions = grid_positions(*self.encoder.grid_shape(video), video.device)
        losses = []
        for visible_ids, hidden_ids in views:
            context = self.encoder(video, visible_ids)
            prediction = self.predictor(context, positions, visible_ids, hidden_ids)
            target = select_tokens(teacher, hidden_ids)
            losses.append(F.l1_loss(prediction, target))
        return torch.stack(losses).mean()

    def forward(self, video, views=None):
        return self.pretraining_loss(video, views)

    @torch.no_grad()
    def update_target_encoder(self, momentum=0.99925):
        """After optimizer.step(): teacher <- momentum * teacher + (1 - momentum) * student."""
        for teacher, student in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            teacher.lerp_(student, 1 - momentum)
