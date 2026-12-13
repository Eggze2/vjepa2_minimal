"""Masked feature prediction with a moving-average video teacher."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .masking import PRETRAIN_MASKS, BlockMask, sample_masks


class MaskedPretraining(nn.Module):
    def __init__(self, encoder, predictor, mask_specs=None):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.teacher = deepcopy(encoder).requires_grad_(False)
        self.mask_specs = PRETRAIN_MASKS if mask_specs is None else tuple(
            BlockMask(**spec) if isinstance(spec, dict) else spec for spec in mask_specs
        )

    def forward(self, video, masks=None):
        """Learn from [B,C,T,H,W]. Optional masks are explicit visible/target index pairs."""
        _, _, frames, height, width = video.shape
        patch = self.encoder.patch_size
        grid = (frames // self.encoder.tubelet_size, height // patch, width // patch)
        if masks is None:
            masks = sample_masks(grid, video.size(0), self.mask_specs)

        with torch.no_grad():
            full = self.teacher(video)
            full = F.layer_norm(full, (full.size(-1),))
        losses = []
        for mask_index, (visible, target) in enumerate(masks):
            visible = visible.to(video.device)
            target = target.to(video.device)
            context = self.encoder(video, visible)
            prediction = self.predictor(context, visible, target, grid, mask_index=mask_index)
            labels = full.gather(1, target.unsqueeze(-1).expand(-1, -1, full.size(-1)))
            losses.append(F.l1_loss(prediction, labels))
        return {"loss": torch.stack(losses).mean()}

    @torch.no_grad()
    def update_teacher(self, momentum):
        """Apply once after a successful optimizer step. The trainer owns the EMA schedule."""
        for teacher, student in zip(self.teacher.parameters(), self.encoder.parameters()):
            teacher.mul_(momentum).add_(student, alpha=1 - momentum)
