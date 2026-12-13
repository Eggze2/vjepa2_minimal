import json
from pathlib import Path
import random
import tomllib

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from vjepa2.data import TrajectoryDataset, VideoDataset, preprocess_video


def expected_pixels(frames, box, flip):
    top, left, h, w = box
    rgb = torch.tensor(frames[:, top:top+h, left:left+w]).float().permute(3, 0, 1, 2)
    rgb = F.interpolate(rgb, size=(16, 16), mode="bilinear", align_corners=False)
    if flip:
        rgb = rgb.flip((-1,))
    mean = torch.tensor([.485, .456, .406])[:, None, None, None] * 255
    std = torch.tensor([.229, .224, .225])[:, None, None, None] * 255
    return (rgb - mean) / std


@pytest.mark.parametrize("stage,shape,seed,box,flip", [
    # Crop parameters and flip decisions from the two released training transforms.
    ("pretrain", (24, 32), 1, (1, 4, 16, 19), False),
    ("pretrain", (24, 32), 2, (0, 0, 24, 31), True),
    ("ac", (24, 64), 1, (0, 16, 24, 32), False),
    ("ac", (64, 24), 2, (16, 0, 32, 24), False),
    ("ac", (24, 32), 3, (0, 0, 24, 32), False),
])
def test_training_crop_and_deterministic_evaluation(tmp_path, stage, shape, seed, box, flip):
    config = Path(__file__).resolve().parents[1] / "configs/vitg16.toml"
    aug = tomllib.loads(config.read_text())["data"][stage + "_augmentation"]
    rng = np.random.default_rng(42)
    frames = rng.integers(256, size=(3, *shape, 3), dtype=np.uint8)
    states = rng.normal(size=(3, 7)).astype(np.float32)
    actions = rng.normal(size=(2, 7)).astype(np.float32)
    row = {}
    for key, array in (("video", frames), ("states", states), ("actions", actions)):
        row[key] = f"{key}.npy"
        np.save(tmp_path / row[key], array)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(row))
    dataset = VideoDataset if stage == "pretrain" else TrajectoryDataset

    random.seed(seed)
    np.random.seed(seed)
    sample = dataset(manifest, 3, 16, augmentation=aug)[0]
    assert torch.equal(sample["video"], expected_pixels(frames, box, flip))
    if stage == "ac":
        assert torch.equal(sample["states"], torch.from_numpy(states))
        assert torch.equal(sample["actions"], torch.from_numpy(actions))
        with pytest.raises(ValueError, match="Horizontal flip"):
            dataset(manifest, 3, 16, augmentation={**aug, "horizontal_flip": True})

    h, w = shape
    side = min(shape)
    centered = expected_pixels(frames, ((h-side)//2, (w-side)//2, side, side), False)
    assert torch.equal(dataset(manifest, 3, 16)[0]["video"], centered)
    assert torch.equal(preprocess_video(frames, 16), centered)
