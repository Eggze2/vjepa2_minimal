"""Record observations on simulation and wall clocks. Render both videos after the run."""

import csv
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLUMNS = (
    "frame time_s phase source tcp_x tcp_y tcp_z cube_x cube_y cube_z target_x target_y "
    "target_xy_error_m cmd_closed left_contact right_contact cube_vx cube_vy cube_vz speed_m_s "
    "cube_wx cube_wy cube_wz angular_speed_rad_s gripper_width_m table_contact cube_bottom_z_m cube_top_z_m target_closedness action_index wall_s"
).split()
SIZE = (1232, 844)
BOARD = (24, 58, 792, 826)
PAPER, INK, MUTED, TEAL, RULE = "#f4f6f3", "#1a3033", "#50656a", "#08776e", "#cdd9d7"
PHASE = {"initial": "Initial state", "settle": "Settle",
         **{f"goal_{i}": f"Goal {i}" for i in range(1, 4)}}
SOURCE = {"vjepa_cem": "V-JEPA 2-AC + CEM", "hold": "Hold position"}


@lru_cache(maxsize=32)
def font(size, bold=False):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def label(draw, xy, string, size, *, bold=False, fill=INK, anchor="lt"):
    draw.text(xy, string, font=font(size, bold), fill=fill, anchor=anchor)


def compose(rgb, row, wall_playback):
    panel = Image.new("RGB", SIZE, PAPER)
    image = Image.fromarray(rgb)
    panel.paste(image.resize((768, 768), Image.Resampling.LANCZOS)
                if image.size != (768, 768) else image, BOARD[:2])
    d = ImageDraw.Draw(panel)
    label(d, (24, 15), "Franka visual MPC", 27, bold=True)
    playback = "Wall-clock playback" if wall_playback else "Simulation-time playback"
    label(d, (1208, 18), f"MuJoCo  ·  Observer camera  ·  {playback}",
          19, fill=MUTED, anchor="rt")

    x, end = 824, 1206
    label(d, (x, 84), "Simulation time", 20, fill=MUTED)
    label(d, (x, 117), f"{row['time_s']:.2f} s", 42, bold=True)
    label(d, (x, 181), "Wall clock" if wall_playback else "Wall clock at observation", 20, fill=MUTED)
    d.line((x, 279, end, 279), fill=RULE, width=2)
    label(d, (x, 314), "Observed stage", 20, fill=MUTED)
    label(d, (x, 349), PHASE.get(row["phase"], row["phase"]), 36, bold=True)
    label(d, (x, 415), "Observed control source", 20, fill=MUTED)
    label(d, (x, 452), SOURCE.get(row["source"], row["source"]), 28, bold=True, fill=TEAL)
    d.line((x, 515, end, 515), fill=RULE, width=2)
    label(d, (x, 544), "Tool position (x, y, z) in metres", 19, fill=MUTED)
    label(d, (x, 579), "   ".join(f"{row[f'tcp_{axis}']:+.3f}" for axis in "xyz"), 25)

    def field(y, name, value):
        label(d, (x, y), name, 20, fill=MUTED)
        label(d, (end, y), value, 21, anchor="rt")

    field(639, "Object center height", f"{row['cube_z'] * 100:.2f} cm")
    target = row["target_closedness"]
    field(690, "Commanded closure", f"{target:.0%}" if target is not None else str(row["cmd_closed"]))
    if row["gripper_width_m"] is not None:
        field(741, "Finger spacing", f"{row['gripper_width_m'] * 1000:.1f} mm")
    return panel


class Recorder:
    """Capture RGB and state once per simulation tick, with a monotonic wall timestamp."""

    def __init__(self, video_path, *, trace_path, fps=20, movie_pool=None):
        self.movie_pool = movie_pool
        self.path = Path(video_path) if video_path is not None else None
        self.has_video = self.path is not None
        self.trace_path = Path(trace_path)
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.table = self.trace_path.open("w", newline="")
        self.writer = csv.DictWriter(self.table, fieldnames=COLUMNS)
        self.writer.writeheader()
        self.fps, self.count = fps, 0
        self.start = self.wall_start = None
        self.last_wall_s = self.export_seconds = 0.0
        if self.has_video:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.frames = tempfile.TemporaryFile(dir=self.path.parent)
            self.rows = []

    def __enter__(self):
        return self

    def capture(
        self,
        sim_time,
        rgb,
        phase,
        source,
        cube_xyz,
        goal_xyz,
        gripper_xyz,
        *,
        cmd_closed,
        left_contact,
        right_contact,
        cube_velocity,
        cube_angular_velocity,
        gripper_width_m=None,
        table_contact=None,
        cube_bottom_z_m=None,
        cube_top_z_m=None,
        target_closedness=None,
        action_index=None,
    ):
        now = perf_counter()
        t = float(sim_time)
        if self.count == 0:
            self.start, self.wall_start = t, now
        self.last_wall_s = now - self.wall_start
        expected = self.start + self.count / self.fps
        if abs(t - expected) > 1e-5:
            raise ValueError(
                f"Video sample {self.count} has simulation time {t}, expected {expected}"
            )
        cx, cy, cz = map(float, cube_xyz)
        gx, gy = map(float, goal_xyz[:2])
        tx, ty, tz = map(float, gripper_xyz)
        vx, vy, vz = map(float, cube_velocity)
        wx, wy, wz = map(float, cube_angular_velocity)
        values = [
            self.count,
            t,
            phase,
            source,
            tx,
            ty,
            tz,
            cx,
            cy,
            cz,
            gx,
            gy,
            float(np.hypot(cx - gx, cy - gy)),
            bool(cmd_closed),
            int(left_contact),
            int(right_contact),
            vx,
            vy,
            vz,
            float(np.linalg.norm((vx, vy, vz))),
            wx,
            wy,
            wz,
            float(np.linalg.norm((wx, wy, wz))),
            gripper_width_m,
            None if table_contact is None else int(table_contact),
            cube_bottom_z_m,
            cube_top_z_m,
            target_closedness,
            action_index,
            self.last_wall_s,
        ]
        row = dict(zip(COLUMNS, values, strict=True))
        if self.has_video:
            frame = np.ascontiguousarray(rgb, dtype=np.uint8)
            if self.count == 0:
                self.shape = frame.shape
            if frame.shape != self.shape:
                raise ValueError(f"Camera shape changed from {self.shape} to {frame.shape}")
            self.frames.write(memoryview(frame))
            self.rows.append(row)
        self.writer.writerow(row)
        self.table.flush()
        self.count += 1

    def __exit__(self, exc_type, exc_value, traceback):
        self.table.close()
        if not self.has_video:
            return
        if exc_type is not None:
            self.frames.close()
        elif self.movie_pool is None:
            self.export()
        else:
            self.movie_pool.submit(self.export)

    def export(self):
        with self.frames:
            start = perf_counter()
            wall_path = self.path.with_name("wall-clock.mp4")
            wall_times = np.array([r["wall_s"] for r in self.rows])
            wall_indices = _wall_indices(wall_times, self.fps)
            sim_times = np.array([r["time_s"] for r in self.rows])
            self._encode(self.path, np.arange(self.count), wall_playback=False)
            self._encode(wall_path, wall_indices, wall_playback=True)
            audit = {
                "trace": self.trace_path.name,
                "time_origin": "First observation on each clock",
                "last_wall_s": self.last_wall_s,
                "elapsed_sim_s": sim_times[-1] - sim_times[0],
                "simulation": _verify_video(self.path, self.fps, sim_times - sim_times[0]),
                "wall_clock": _verify_video(wall_path, self.fps, np.arange(len(wall_indices)) / self.fps),
            }
            audit["wall_clock"].update(
                sampling="Latest captured observation at each wall-clock frame time",
                final_observation_first_pts_s=float(np.flatnonzero(wall_indices == self.count - 1)[0]) / self.fps,
                distinct_observations=int(np.unique(wall_indices).size),
            )
            selected = [0, int(np.argmax([r["cube_z"] for r in self.rows])), self.count - 1]
            _preview(self.path, self.rows, selected)
            audit["simulation"]["preview_frames"] = selected
            self.export_seconds = perf_counter() - start
            audit["offline_export_seconds"] = self.export_seconds
            (self.path.parent / "video_audit.json").write_text(json.dumps(audit, indent=2) + "\n")

    def _encode(self, path, indices, *, wall_playback):
        frame_bytes = int(np.prod(self.shape))
        temporary = path.with_suffix(".partial.mp4")
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{SIZE[0]}x{SIZE[1]}", "-framerate", str(self.fps), "-i", "-",
               "-an", "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "17",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
        last = None
        try:
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
                with process.stdin as sink:
                    for tick, index in enumerate(indices):
                        row = self.rows[index]
                        if index != last:
                            self.frames.seek(int(index) * frame_bytes)
                            rgb = np.frombuffer(self.frames.read(frame_bytes), np.uint8).reshape(self.shape)
                            panel = compose(rgb, row, wall_playback)
                            draw = ImageDraw.Draw(panel)
                            last = index
                        wall_s = min(tick / self.fps, self.last_wall_s) if wall_playback else row["wall_s"]
                        draw.rectangle((824, 212, 1206, 264), fill=PAPER)
                        label(draw, (824, 215), f"{wall_s:.2f} s", 42, bold=True)
                        sink.write(panel.tobytes())
                if process.wait():
                    raise RuntimeError(f"ffmpeg could not encode {path}")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _wall_indices(times, fps):
    """Hold the last available observation until the next arrives. Include the final state."""
    ticks = np.arange(int(np.ceil(times[-1] * fps)) + 1) / fps
    indices = np.searchsorted(times, ticks, side="right") - 1
    indices[0], indices[-1] = 0, len(times) - 1
    return indices


def _verify_video(path, fps, expected_pts):
    data = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames", "-show_streams",
        "-show_entries", "stream=codec_name,pix_fmt,width,height,avg_frame_rate,duration:frame=best_effort_timestamp_time",
        "-of", "json", str(path),
    ]))
    stream = data["streams"][0]
    pts = np.array([float(frame["best_effort_timestamp_time"]) for frame in data["frames"]])
    assert len(pts) == len(expected_pts) and len(pts) > 0
    assert Fraction(stream["avg_frame_rate"]) == fps
    assert (stream["width"], stream["height"]) == SIZE
    np.testing.assert_allclose(pts, expected_pts, atol=1e-5, rtol=0)
    np.testing.assert_allclose(float(stream["duration"]), len(pts) / fps, atol=1e-5, rtol=0)
    return dict(video=path.name, codec=stream["codec_name"], pixel_format=stream["pix_fmt"],
                width=stream["width"], height=stream["height"], fps=fps, frames=len(pts),
                video_duration_s=float(stream["duration"]), last_pts_s=float(pts[-1]),
                max_pts_error_s=float(np.abs(pts - expected_pts).max()),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def _preview(video_path, rows, selected):
    indices = sorted(set(selected))
    select = "+".join(f"eq(n\\,{i})" for i in indices)
    buf = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vf",
            "select=" + select,
            "-fps_mode",
            "vfr",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-threads",
            "1",
            "-",
        ]
    )
    rgb = np.frombuffer(buf, dtype=np.uint8).reshape(len(indices), SIZE[1], SIZE[0], 3)
    cameras = {
        idx: Image.fromarray(value).crop(BOARD) for idx, value in zip(indices, rgb)
    }
    result = Image.new("RGB", (1320, 558), PAPER)
    d = ImageDraw.Draw(result)
    label(d, (22, 18), "Franka visual MPC · simulation-time playback", 30, bold=True)
    for j, (idx, title) in enumerate(zip(selected, ["Initial state", "Peak object height", "Final frame"])):
        x = 22 + j * 432
        result.paste(cameras[idx].resize((412, 412), Image.Resampling.LANCZOS), (x, 72))
        label(d, (x, 505), title, 22, bold=True)
        label(
            d,
            (x + 411, 508),
            f"{float(rows[idx]['time_s']):.2f} s",
            19,
            fill=MUTED,
            anchor="rt",
        )
    result.save(video_path.parent / "preview.png", optimize=True)
