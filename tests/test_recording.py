import csv
import json
import subprocess

import numpy as np
import pytest

from franka_demo import recording


def capture(rec, tick, *, video, closed):
    color = np.eye(3, dtype=np.uint8)[tick] * 255
    rgb = np.broadcast_to(color, (24, 24, 3)) if video else None
    rec.capture(
        tick / 20, rgb, ("initial", "goal_1", "settle")[tick], "hold", [0.5, 0, 0.02],
        [0.5, 0], [0.5, 0, 0.16], cmd_closed=closed, left_contact=False,
        right_contact=False, cube_velocity=[0, 0, 0], cube_angular_velocity=[0, 0, 0],
    )


def test_trace_only_writes_observed_wall_time(tmp_path, monkeypatch):
    stamps = iter([8.0, 8.19, 8.21])
    monkeypatch.setattr(recording, "perf_counter", lambda: next(stamps))
    with recording.Recorder(None, trace_path=tmp_path / "trace.csv") as rec:
        for tick in range(3):
            capture(rec, tick, video=False, closed=tick == 1)
    with rec.trace_path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [float(row["wall_s"]) for row in rows] == pytest.approx([0, .19, .21])
    assert [row["cmd_closed"] for row in rows] == ["False", "True", "False"]
    assert rec.last_wall_s == pytest.approx(.21)
    assert rec.export_seconds == 0
    assert list(tmp_path.iterdir()) == [rec.trace_path]


def test_two_decoded_timelines(tmp_path, monkeypatch):
    stamps = iter([5, 5.19, 5.21, 6, 8])
    monkeypatch.setattr(recording, "perf_counter", lambda: next(stamps))
    with recording.Recorder(tmp_path / "simulation.mp4", trace_path=tmp_path / "trace.csv") as rec:
        for tick in range(3):
            capture(rec, tick, video=True, closed=tick == 1)
    audit = json.loads((tmp_path / "video_audit.json").read_text())
    assert audit["last_wall_s"] == pytest.approx(.21)
    assert audit["elapsed_sim_s"] == pytest.approx(.1)
    assert rec.export_seconds == audit["offline_export_seconds"] == 2
    for name, fields, expected_color in [
        ("simulation.mp4", "simulation", [0, 1, 2]),
        ("wall-clock.mp4", "wall_clock", [0, 0, 0, 0, 1, 2]),
    ]:
        info = audit[fields]
        assert info["frames"] == len(expected_color)
        assert info["video_duration_s"] == pytest.approx(len(expected_color) / 20)
        rgb = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(tmp_path / name), "-vf", "crop=2:2:100:100",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-threads", "1", "-",
        ])
        frame_colors = np.frombuffer(rgb, np.uint8).reshape(-1, 4, 3).mean(axis=1)
        assert frame_colors.argmax(axis=1).tolist() == expected_color
    assert audit["wall_clock"]["final_observation_first_pts_s"] == .25
    assert (tmp_path / "preview.png").is_file()
