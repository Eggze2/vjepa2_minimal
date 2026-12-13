import json

import numpy as np
import pytest
import torch

from vjepa2.data import TrajectoryDataset, VideoDataset, preprocess_video


def test_observation_action_windows_stop_at_episode_boundary(tmp_path):
    rows = []
    expected = []
    for ep, n in enumerate((5, 6)):
        rgb = np.broadcast_to(np.arange(n, dtype=np.uint8)[:, None, None, None] + ep * 10,
                              (n, 6, 8, 3)).copy()
        states = np.arange(n * 7, dtype=np.float32).reshape(n, 7) + ep * 100
        actions = states[:-1] + 1234
        row = {}
        for key, array in (("video", rgb), ("states", states), ("actions", actions)):
            row[key] = f"{ep}-{key}.npy"
            np.save(tmp_path / row[key], array)
        rows.append(row)
        for start in range(0, n - 2, 2):
            expected.append((rgb[start:start+3], states[start:start+3], actions[start:start+2]))
    manifest = tmp_path / "train.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    dataset = TrajectoryDataset(manifest, clip_length=3, crop_size=4, window_stride=2)
    assert len(dataset) == len(expected) == 4
    for i, (frames, states, actions) in enumerate(expected):
        clip = dataset[i]
        torch.testing.assert_close(clip["video"], preprocess_video(frames, 4))
        torch.testing.assert_close(clip["actions"], torch.from_numpy(actions))
        torch.testing.assert_close(clip["states"], torch.from_numpy(states))
    np.save(tmp_path / rows[0]["actions"], np.zeros((5, 7)))
    with pytest.raises(ValueError, match="aligned"):
        TrajectoryDataset(manifest, clip_length=3)


def test_mp4_uses_rgb_order_and_correct_start_frame(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "sequence.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (32, 24))
    assert writer.isOpened()
    colors = [[20 + 30 * i, 100, 220 - 20 * i] for i in range(6)]
    for rgb in colors:
        writer.write(np.full((24, 32, 3), rgb[::-1], dtype=np.uint8))
    writer.release()
    manifest = tmp_path / "val.jsonl"
    manifest.write_text(json.dumps({"video": path.name}) + "\n")
    dataset = VideoDataset(manifest, clip_length=3, crop_size=16)
    assert len(dataset) == 4
    actual = dataset[-1]["video"]
    expected_rgb = np.broadcast_to(np.asarray(colors[-3:], np.uint8)[:, None, None], (3, 24, 32, 3))
    torch.testing.assert_close(actual, preprocess_video(expected_rgb,16), atol=.13, rtol=0)
