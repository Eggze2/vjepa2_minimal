"""Sample target cuboids and visible context on a time × row × column patch grid."""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BlockMask:
    num_blocks: int
    spatial_scale: tuple[float, float]
    temporal_scale: tuple[float, float] = (1.0, 1.0)
    aspect_ratio: tuple[float, float] = (0.75, 1.5)


# Two independent objectives from Meta's pretrain-256px-16f configuration.
PRETRAIN_MASKS = (BlockMask(8, (0.15, 0.15)), BlockMask(2, (0.7, 0.7)))


def _block_shape(grid_shape, spec, generator):
    def uniform(bounds):
        lo, hi = bounds
        return lo + (hi - lo) * torch.rand((), generator=generator).item()

    frames, rows, cols = grid_shape
    duration = int(frames * uniform(spec.temporal_scale))
    area = int(rows * cols * uniform(spec.spatial_scale))
    aspect = uniform(spec.aspect_ratio)
    return (
        max(1, min(frames, duration)),
        max(1, min(rows, round(math.sqrt(area * aspect)))),
        max(1, min(cols, round(math.sqrt(area / aspect)))),
    )


def sample_masks(grid_shape, batch_size, specs=PRETRAIN_MASKS, generator=None):
    """Return one pair of [B,K] visible/target indices per mask configuration.

    Each configuration shares its block size across the batch. Positions vary by
    clip. Overlapping blocks are merged before each side is trimmed to the
    minimum token count in the batch, as in the released pretraining collator.
    """
    masks = []
    for spec in specs:
        shape = _block_shape(grid_shape, spec, generator)
        if shape == tuple(grid_shape):
            raise ValueError("A target block covers the whole clip. Use a smaller scale or a larger patch grid.")
        visible, targets = [], []
        while len(visible) < batch_size:
            target = torch.zeros(grid_shape, dtype=torch.bool)
            for _ in range(spec.num_blocks):
                slices = []
                for size, width in zip(grid_shape, shape):
                    start = torch.randint(size - width + 1, (), generator=generator).item()
                    slices.append(slice(start, start + width))
                target[tuple(slices)] = True
            target = target.flatten()
            context = (~target).nonzero().flatten()
            if context.numel():
                visible.append(context)
                targets.append(target.nonzero().flatten())

        def trim_batch(indices):
            length = min(i.numel() for i in indices)
            return torch.stack([i[:length] for i in indices])

        masks.append((trim_batch(visible), trim_batch(targets)))
    return masks
