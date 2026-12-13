"""Record reference images and initial carry states for the registered Franka study."""

import argparse
import json
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from franka_demo.objects import OBJECTS
from franka_demo.physics import Scene
from franka_demo.protocol import manifest, setups


INTEGRATION = mj.mjtState.mjSTATE_INTEGRATION


def record_reach(path, settings, destination):
    with closing(Scene(**settings)) as scene:
        initial = scene.cube
        scene.move(destination, False, 1.4)
        scene.hold(False, 0.4)
        assert np.linalg.norm(scene.tcp - destination) < 0.001
        assert np.linalg.norm(scene.cube - initial) < 1e-4
        assert scene.table_contact and not any(scene.finger_contacts)
        Image.fromarray(scene.rgb()).save(path)


def record_manipulation(directory, settings):
    with closing(Scene(**settings)) as scene:
        source, target = scene.source_xy, scene.target_xy
        grasp_z = OBJECTS[scene.kind].grasp_z
        scene.move([*source, 0.14], False, 0.9)
        scene.move([*source, grasp_z], False, 1.0)
        scene.hold(True, 0.8)
        assert all(scene.finger_contacts) and scene.table_contact
        Image.fromarray(scene.rgb()).save(directory / "grasp.png")

        scene.move([*source, 0.145], True, 1.1)
        scene.hold(True, 0.4)
        assert all(scene.finger_contacts) and scene.cube_bottom >= 0.05
        assert np.linalg.norm(scene.tcp - [*source, 0.145]) < 0.002
        Image.fromarray(scene.rgb()).save(directory / "lift.png")
        snapshot = np.empty(mj.mj_stateSize(scene.model, INTEGRATION))
        mj.mj_getState(scene.model, scene.data, snapshot, INTEGRATION)
        np.save(directory / "held.npy", snapshot, allow_pickle=False)
        held_height = scene.cube_bottom

        scene.move([*target, 0.145], True, 1.3)
        scene.hold(True, 0.4)
        assert all(scene.finger_contacts) and np.linalg.norm(scene.cube[:2] - target) < 0.005
        assert np.linalg.norm(scene.tcp - [*target, 0.145]) < 0.002
        Image.fromarray(scene.rgb()).save(directory / "carry.png")

        scene.move([*target, grasp_z + 0.002], True, 1.0)
        scene.hold(False, 0.6)
        scene.move([*target, 0.16], False, 1.0)
        scene.hold(False, 0.7)
        error = np.linalg.norm(scene.cube[:2] - target)
        assert np.linalg.norm(scene.tcp - [*target, 0.16]) < 0.002
        assert scene.table_contact and not any(scene.finger_contacts) and error <= 0.02
        assert np.linalg.norm(scene.cube_velocity) <= 0.01
        assert np.linalg.norm(scene.cube_angular_velocity) <= 0.15
        Image.fromarray(scene.rgb()).save(directory / "place.png")
        print(f"{directory.name}: held object bottom {held_height:.4f} m, "
              f"settled placement error {error * 1000:.3f} mm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True, help="Study directory containing camera/selection.json")
    study = parser.parse_args().study
    camera = json.loads((study / "camera/selection.json").read_text())["azimuth"]
    root = study / "references"
    root.mkdir()
    for setup in setups(camera):
        directory = root / setup.name
        directory.mkdir()
        settings = setup.scene_args()
        record_reach(directory / "reach.png", settings, setup.reach_xyz)
        record_manipulation(directory, settings)
    with (study / "manifest.json").open("x") as stream:
        json.dump(manifest(camera, root), stream, indent=2)


if __name__ == "__main__":
    main()
