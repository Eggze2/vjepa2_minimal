"""Clip-wide spatial crops for video training and world-model inference."""

import math
import random

import numpy as np
import torch
from torch.nn import functional as F


def _training_crop(height, width, scale, aspect_ratio):
    """Sample a single crop for every frame, following Meta's video transform."""
    low, high = aspect_ratio
    for _ in range(10):
        area = random.uniform(*scale) * (height * width)
        ratio = math.exp(random.uniform(math.log(low), math.log(high)))
        w, h = round(math.sqrt(area * ratio)), round(math.sqrt(area / ratio))
        # Meta also draws the optional axis-swap coin when the swap is disabled.
        # The next NumPy draw decides the horizontal flip in the video recipe.
        np.random.uniform()
        if 0 < w <= width and 0 < h <= height:
            return random.randint(0, height - h), random.randint(0, width - w), h, w

    h, w = height, width
    if width / height < low:
        h = round(width / low)
    elif width / height > high:
        w = round(height * high)
    return (height - h) // 2, (width - w) // 2, h, w


def preprocess_video(frames, crop_size=256, *, augmentation=None, unit_range=False):
    """Convert RGB frames [T,H,W,3] in [0,255] to normalized [3,T,H,W]."""
    pixels = torch.asarray(frames, dtype=torch.float32, copy=True).permute(3, 0, 1, 2)
    # JEPA-WMs rescales before interpolation. The original AC transform stays in [0,255].
    if unit_range:
        pixels.div_(255)
    height, width = pixels.shape[-2:]
    if augmentation is None:
        h = w = min(height, width)
        top, left = (height - h) // 2, (width - w) // 2
    else:
        top, left, h, w = _training_crop(height, width, augmentation["scale"], augmentation["aspect_ratio"])
    crop = pixels[:, :, top:top + h, left:left + w]
    resized = F.interpolate(crop, size=(crop_size, crop_size), mode="bilinear", align_corners=False)
    if augmentation is not None and augmentation["horizontal_flip"] and np.random.uniform() < 0.5:
        resized = resized.flip((-1,))
    scale = 1 if unit_range else 255
    mean = resized.new_tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1) * scale
    std = resized.new_tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1) * scale
    return (resized - mean) / std
