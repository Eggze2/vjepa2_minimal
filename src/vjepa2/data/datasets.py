"""Consecutive video windows from a manifest containing one row per trajectory."""

from bisect import bisect_right
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocessing import preprocess_video


@contextmanager
def _capture(path):
    import cv2

    reader = cv2.VideoCapture(str(path))
    try:
        if not reader.isOpened():
            raise ValueError(f"Cannot open video {path}")
        yield reader
    finally:
        reader.release()


def _frame_count(path):
    if path.suffix == ".npy":
        array = np.load(path, mmap_mode="r")
        if array.dtype != np.uint8 or array.ndim != 4 or array.shape[-1] != 3:
            raise ValueError(f"Expected uint8 RGB [N,H,W,3] in {path}, got {array.shape} {array.dtype}")
        return len(array)
    import cv2

    with _capture(path) as reader:
        return int(reader.get(cv2.CAP_PROP_FRAME_COUNT))


def _read_frames(path, start, end):
    if path.suffix == ".npy":
        return np.load(path, mmap_mode="r")[start:end]
    import cv2

    frames = []
    with _capture(path) as reader:
        if start:
            reader.set(cv2.CAP_PROP_POS_FRAMES, start)
        for i in range(start, end):
            ok, frame = reader.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {i} from {path}")
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return np.stack(frames)


@dataclass
class _Recording:
    video: Path
    n_frames: int
    states: Path | None
    actions: Path | None


class VideoDataset(Dataset):
    """Return a dict with normalized float32 RGB video [3,T,H,W]."""

    def __init__(self, manifest, clip_length, crop_size=256, window_stride=1, *, augmentation=None):
        manifest = Path(manifest)
        if min(clip_length, crop_size, window_stride) < 1:
            raise ValueError("Clip length, crop size and window stride must be positive.")
        self.clip_length = clip_length
        self.crop_size = crop_size
        self.augmentation = augmentation
        self.window_stride = window_stride
        self._recordings = []
        self._ends = []
        total = 0
        for line in manifest.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            path = manifest.parent / row["video"]
            n_frames = _frame_count(path)
            if n_frames < clip_length:
                continue
            self._recordings.append(_Recording(
                path, n_frames,
                manifest.parent / row["states"] if "states" in row else None,
                manifest.parent / row["actions"] if "actions" in row else None,
            ))
            total += 1 + (n_frames - clip_length) // window_stride
            self._ends.append(total)
        if not self._ends:
            raise ValueError(f"No {clip_length}-frame windows in {manifest}")

    def __len__(self):
        return self._ends[-1]

    def _window(self, index):
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        i = bisect_right(self._ends, index)
        previous = self._ends[i - 1] if i else 0
        start = (index - previous) * self.window_stride
        return self._recordings[i], start, start + self.clip_length

    def _video(self, recording, start, end):
        return preprocess_video(_read_frames(recording.video, start, end), self.crop_size,
                                augmentation=self.augmentation)

    def __getitem__(self, index):
        recording, start, end = self._window(index)
        return {"video": self._video(recording, start, end)}


class TrajectoryDataset(VideoDataset):
    """Also return states [T,7] and commands [T-1,7] for the observed transitions."""

    def __init__(self, manifest, clip_length, crop_size=256, window_stride=1, *, augmentation=None):
        if clip_length < 2:
            raise ValueError("Action-conditioned clips require at least two observations.")
        if augmentation is not None and augmentation["horizontal_flip"]:
            raise ValueError("Horizontal flip changes the image-to-action relation in AC training.")
        super().__init__(manifest, clip_length, crop_size, window_stride, augmentation=augmentation)
        for row in self._recordings:
            for path, length in ((row.states, row.n_frames), (row.actions, row.n_frames - 1)):
                if path is None or np.load(path, mmap_mode="r").shape != (length, 7):
                    raise ValueError(f"{row.video} requires states [{row.n_frames},7] "
                                     f"and actions [{row.n_frames - 1},7] aligned with the video.")

    def __getitem__(self, index):
        row, start, end = self._window(index)
        # Each command belongs to its source frame. The final frame is an observed endpoint.
        states = np.load(row.states, mmap_mode="r")[start:end]
        actions = np.load(row.actions, mmap_mode="r")[start:end - 1]
        return {
            "video": self._video(row, start, end),
            "states": torch.tensor(states, dtype=torch.float32),
            "actions": torch.tensor(actions, dtype=torch.float32),
        }
