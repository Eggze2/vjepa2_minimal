"""Fixed task manifest. Coordinates here never enter the visual planner."""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

from .tasks import SCHEDULES


# Object start XY, destination XY, initial hand XYZ, reach goal XYZ (millimetres).
LAYOUTS = (
    ((490, -90), (490, 90), (490, 0, 200), (430, -70, 165)),
    ((470, -70), (530, 70), (480, 25, 190), (520, 95, 155)),
    ((510, 75), (460, -85), (490, -20, 200), (460, 45, 130)),
    ((450, 55), (515, -75), (515, -30, 190), (455, -85, 180)),
    ((505, -65), (450, 80), (465, 35, 185), (545, 15, 140)),
    ((480, 95), (510, -60), (505, 5, 210), (480, 80, 175)),
    ((530, -75), (465, 80), (510, 15, 195), (490, -55, 150)),
    ((460, 70), (520, -80), (465, -25, 180), (425, 60, 170)),
    ((485, -80), (520, 65), (510, 25, 190), (465, 80, 135)),
    ((520, 60), (475, -90), (480, -30, 200), (540, -80, 160)),
)
OBJECTS = ("box", "cup", "cube")


@dataclass(frozen=True)
class Setup:
    index: int
    kind: str
    source_xy: tuple
    target_xy: tuple
    start_xyz: tuple
    reach_xyz: tuple
    camera: int
    gripper: str = "robotiq"

    @property
    def name(self):
        return f"{self.index:02}-{self.kind}"

    def scene_args(self):
        return dict(source_xy=self.source_xy, target_xy=self.target_xy,
                    start_xyz=self.start_xyz, gripper=self.gripper, kind=self.kind,
                    camera_azimuth=self.camera)


def setups(camera):
    for i, layout in enumerate(LAYOUTS, 1):
        coordinates = [tuple(x / 1000 for x in point) for point in layout]
        for kind in OBJECTS:
            yield Setup(i, kind, *coordinates, camera)


def trials(camera):
    """Interleave objects and skills. Every grasp shares its seed with pick-and-place."""
    for setup in setups(camera):
        for task in SCHEDULES:
            if task == "reach" and setup.kind != OBJECTS[(setup.index - 1) % len(OBJECTS)]:
                continue
            yield setup, task, 85200 + setup.index


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(camera, references):
    from .controller import BUDGETS
    items = []
    for setup, task, seed in trials(camera):
        items.append(dict(setup=asdict(setup), task=task, seed=seed, schedule=SCHEDULES[task],
                          name=f"{setup.name}-{task}"))
    files = {str(p.relative_to(references)): sha256(p) for p in sorted(references.glob("*/*"))}
    return dict(search=asdict(BUDGETS["paper"]), planning_horizon=1, score="full patch L1",
                items=items, references=files)


def load_manifest(root):
    path = root / "manifest.json"
    frozen = json.loads(path.read_text())
    current = manifest(frozen["items"][0]["setup"]["camera"], root / "references")
    if json.loads(json.dumps(current)) != frozen:
        raise ValueError("Protocol or references have changed since registration")
    return frozen
