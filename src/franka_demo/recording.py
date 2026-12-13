"""Record uniformly sampled MuJoCo states and a real-time video of the same frames."""

import csv
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLUMNS = (
    "frame time_s phase source tcp_x tcp_y tcp_z cube_x cube_y cube_z target_x target_y "
    "target_xy_error_m cmd_closed left_contact right_contact cube_vx cube_vy cube_vz speed_m_s "
    "cube_wx cube_wy cube_wz angular_speed_rad_s gripper_width_m table_contact cube_bottom_z_m action_index"
).split()
SIZE = (1232, 844)
BOARD = (24, 58, 792, 826)
PAPER, INK, MUTED, TEAL, RULE = "#f4f6f3", "#1a3033", "#50656a", "#08776e", "#cdd9d7"
PHASE = {
    "initial": "Initial state",
    "approach": "Approach",
    "descend": "Descend",
    "grasp": "Grasp",
    "lift": "Lift",
    "transfer": "Transfer",
    "place": "Place",
    "release": "Release",
    "retreat": "Retreat",
    "settle": "Settle",
}
SOURCE = {
    "geometry": "Geometric control",
    "gripper": "Gripper control",
    "vjepa_cem": "V-JEPA 2-AC + CEM",
    "hold": "Hold position",
}


@lru_cache(maxsize=32)
def font(size, bold=False):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def label(draw, xy, string, size, *, bold=False, fill=INK, anchor="lt"):
    draw.text(xy, string, font=font(size, bold), fill=fill, anchor=anchor)


def compose(rgb, row, fps):
    panel = Image.new("RGB", SIZE, PAPER)
    image = Image.fromarray(rgb)
    panel.paste(
        image.resize((768, 768), Image.Resampling.LANCZOS)
        if image.size != (768, 768)
        else image,
        BOARD[:2],
    )
    d = ImageDraw.Draw(panel)
    label(d, (24, 15), "Franka block pick and place", 27, bold=True)
    label(d, (1208, 18), f"MuJoCo  ·  Observer view  ·  Real time at {fps} fps",
          19, fill=MUTED, anchor="rt")

    x, end = 824, 1206
    label(d, (x, 84), "Simulation time", 20, fill=MUTED)
    label(d, (x, 125), f"{row['time_s']:.2f} s", 56, bold=True)
    d.line((x, 205, end, 205), fill=RULE, width=2)
    label(d, (x, 237), "Phase", 20, fill=MUTED)
    label(d, (x, 274), PHASE.get(row["phase"], row["phase"]), 36, bold=True)
    label(d, (x, 352), "Control source", 20, fill=MUTED)
    label(d, (x, 390), SOURCE.get(row["source"], row["source"]), 28, bold=True,
          fill=TEAL if row["source"] == "vjepa_cem" else INK)
    d.line((x, 452, end, 452), fill=RULE, width=2)

    def field(y, name, value):
        label(d, (x, y), name, 21, fill=MUTED)
        label(d, (end, y), value, 23, anchor="rt")

    field(485, "Goal XY error", f"{row['target_xy_error_m'] * 100:.2f} cm")
    field(536, "Block center height", f"{row['cube_z'] * 100:.2f} cm")
    field(587, "Gripper command", "Close" if row["cmd_closed"] else "Open")
    if row["gripper_width_m"] is not None:
        field(638, "Finger spacing", f"{row['gripper_width_m'] * 1000:.1f} mm")
    d.line((x, 704, end, 704), fill=RULE, width=2)
    label(d, (x, 726), "Finger contact with block", 19, fill=MUTED)
    for left, contacted, caption in [
        (x, row["left_contact"], "Left"),
        (x + 186, row["right_contact"], "Right"),
    ]:
        d.ellipse((left, 772, left + 15, 787), fill=TEAL if contacted else "#a5b4b1")
        label(d, (left + 26, 768), f"{caption}  ·  {'Yes' if contacted else 'No'}", 20)
    return panel


class Recorder:
    """Pass a native camera frame at t=0 and after every 1/fps seconds of physics."""

    def __init__(self, video_path, *, trace_path, fps=20):
        self.path = Path(video_path) if video_path is not None else None
        self.has_video = self.path is not None
        self.trace_path = Path(trace_path)
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.table = self.trace_path.open("w", newline="")
        self.writer = csv.DictWriter(self.table, fieldnames=COLUMNS)
        self.writer.writeheader()
        self.fps, self.count, self.start = fps, 0, None
        self.process = None
        if self.has_video:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.partial = self.path.with_suffix(".partial.mp4")
            self.process = subprocess.Popen(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgb24",
                    "-video_size",
                    f"{SIZE[0]}x{SIZE[1]}",
                    "-framerate",
                    str(fps),
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "2",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "17",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(self.partial),
                ],
                stdin=subprocess.PIPE,
            )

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
        action_index=None,
    ):
        t = float(sim_time)
        if self.count == 0:
            self.start = t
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
            int(cmd_closed),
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
            action_index,
        ]
        row = dict(zip(COLUMNS, values, strict=True))
        if self.has_video:
            self.process.stdin.write(compose(rgb, row, self.fps).tobytes())
        self.writer.writerow(row)
        self.count += 1

    def __exit__(self, exc_type, exc_value, traceback):
        self.table.close()
        if self.process is None:
            return
        try:
            self.process.stdin.close()
        finally:
            status = self.process.wait()
        if exc_type is not None or status != 0:
            self.partial.unlink(missing_ok=True)
            if exc_type is None:
                raise RuntimeError(f"ffmpeg exited with {status}")
            return
        self.partial.replace(self.path)
        verify_recording(self.path, self.trace_path, self.fps)


def verify_recording(video_path, trace_path, fps=20):
    """Check container, decoded frame count and PTS against the trace, then extract a preview."""
    video_path, trace_path = Path(video_path), Path(trace_path)
    with trace_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    data = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_frames",
                "-show_streams",
                "-show_entries",
                "stream=codec_name,pix_fmt,width,height,avg_frame_rate,duration:frame=best_effort_timestamp_time",
                "-of",
                "json",
                str(video_path),
            ]
        )
    )
    stream = data["streams"][0]
    pts = np.array(
        [float(frame["best_effort_timestamp_time"]) for frame in data["frames"]]
    )
    times = np.array([float(row["time_s"]) for row in rows])
    assert len(pts) == len(rows) and len(pts) > 0
    assert Fraction(stream["avg_frame_rate"]) == fps
    assert (stream["width"], stream["height"]) == SIZE
    np.testing.assert_allclose(pts, np.arange(len(pts)) / fps, atol=1e-5, rtol=0)
    np.testing.assert_allclose(pts, times - times[0], atol=1e-5, rtol=0)
    np.testing.assert_allclose(
        float(stream["duration"]), len(pts) / fps, atol=1e-5, rtol=0
    )
    selected = [
        0,
        int(np.argmax([float(row["cube_z"]) for row in rows])),
        len(rows) - 1,
    ]
    _preview(video_path, rows, selected)
    audit = dict(
        video=video_path.name,
        trace=trace_path.name,
        codec=stream["codec_name"],
        pixel_format=stream["pix_fmt"],
        width=stream["width"],
        height=stream["height"],
        fps=fps,
        frames=len(pts),
        first_sim_time_s=times[0],
        last_sim_time_s=times[-1],
        elapsed_sim_s=times[-1] - times[0],
        video_duration_s=float(stream["duration"]),
        max_pts_error_s=float(np.abs(pts - (times - times[0])).max()),
        preview_frames=selected,
        sha256=hashlib.sha256(video_path.read_bytes()).hexdigest(),
    )
    (video_path.parent / "video_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )
    return audit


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
    label(d, (22, 18), "Franka pick and place · simulation recording", 30, bold=True)
    for j, (idx, title) in enumerate(zip(selected, ["Initial state", "Peak block height", "Final frame"])):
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
