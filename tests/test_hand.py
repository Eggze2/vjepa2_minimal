"""Integration tests of the Menagerie joints, position drives and contact geometry."""

from contextlib import closing

import numpy as np
import pytest

from franka_demo.hand import ROBOTIQ_XML
from franka_demo.objects import OBJECTS
from franka_demo.physics import PANDA_XML, Scene
from franka_demo.robot import STEP_SECONDS, command


pytestmark = pytest.mark.skipif(
    not (PANDA_XML.is_file() and ROBOTIQ_XML.is_file()),
    reason="Install both Menagerie models to exercise the physical grippers.",
)


@pytest.mark.parametrize("gripper,span", [("panda", .080), ("robotiq", .085)])
def test_stationary_opening_and_closing(gripper, span):
    with closing(Scene(gripper=gripper)) as scene:
        start = scene.tcp
        widths = []
        for target in (0., .25, .50, .75, 1.):
            scene.hold(target, STEP_SECONDS)
            widths.append(scene.gripper_width)
            assert scene.state()[6] == pytest.approx(target, abs=.005)
            np.testing.assert_allclose(scene.tcp, start, atol=1e-4)
        assert np.all(np.diff(widths) < 0)
        assert widths[0] == pytest.approx(span, abs=.001)
        assert widths[-1] < .001


@pytest.mark.parametrize("kind", OBJECTS)
def test_robotiq_holds_under_zero_delta_then_releases(kind):
    with closing(Scene(kind=kind, gripper="robotiq")) as scene:
        spec = OBJECTS[kind]
        scene.move([*scene.source_xy, .14], 0, .9)
        scene.move([*scene.source_xy, spec.grasp_z], 0, 1.0)
        scene.hold(1, .8)
        assert all(scene.finger_contacts) and scene.table_contact
        assert scene.gripper_width == pytest.approx(spec.width, abs=.001)
        scene.move([*scene.source_xy, .145], 1, 1.1)
        scene.hold(1, .4)
        for _ in range(10):
            scene.move(*command(scene.state(), np.zeros(7)), STEP_SECONDS)
            assert all(scene.finger_contacts) and scene.cube_bottom >= .05
        scene.hold(0, .8)
        assert scene.table_contact and not any(scene.finger_contacts)
