from math import cos, pi, sin
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pytest

from franka_demo.objects import OBJECTS, create_object, vertical_bounds


def make_scene(kind):
    root = ET.fromstring("""
    <mujoco>
      <option cone="elliptic" integrator="implicitfast"/>
      <worldbody>
        <geom name="table" type="box" size="1 1 .03" pos="0 0 -.03"/>
      </worldbody>
    </mujoco>
    """)
    create_object(root.find("worldbody"), kind, (0, 0))
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return model, data, model.body("cube").id


@pytest.mark.parametrize("kind", OBJECTS)
def test_object_is_free_and_supported_by_the_table(kind):
    model, data, body = make_scene(kind)
    spec = OBJECTS[kind]
    assert model.joint("cube_free").type[0] == mj.mjtJoint.mjJNT_FREE
    assert model.body_mass[body] == pytest.approx(spec.mass)
    assert vertical_bounds(model, data, body) == pytest.approx((.0001, .0001 + 2 * spec.half_height))

    data.qpos[2] += .04
    mj.mj_step(model, data, nstep=500)
    mj.mj_forward(model, data)
    assert data.ncon and abs(vertical_bounds(model, data, body)[0]) < .001
    assert np.linalg.norm(data.qvel[:3]) < .001
    assert np.linalg.norm(data.qvel[3:]) < .01


def test_cube_retains_original_size_and_contact():
    model, _, body = make_scene("cube")
    geom = model.geom("red_cube")
    assert model.body_mass[body] == pytest.approx(.055)
    assert geom.size == pytest.approx([.020, .020, .020])
    assert geom.friction == pytest.approx([1.4, .005, .0001])
    assert geom.solref == pytest.approx([.012, 1])
    assert geom.condim[0] == 4


def test_cup_is_open_with_a_solid_floor_and_sides():
    model, data, _ = make_scene("cup")
    ray = np.array([0., 0., -1.])
    center_depth = mj.mj_ray(model, data, np.array([0., 0., .1]), ray, None, False, -1, None)
    rim_depth = mj.mj_ray(model, data, np.array([.029, 0., .1]), ray, None, False, -1, None)
    assert center_depth - rim_depth == pytest.approx(.067)
    assert .1 - center_depth == pytest.approx(.0031)


def test_tilted_cup_uses_different_floor_and_rim_support_radii():
    model, data, body = make_scene("cup")
    tilt, azimuth = pi / 4, pi / 16
    data.qpos[2] = .2
    data.qpos[3:] = [cos(tilt / 2), -sin(tilt / 2) * sin(azimuth), sin(tilt / 2) * cos(azimuth), 0]
    mj.mj_forward(model, data)

    bottom, top = vertical_bounds(model, data, body)
    assert bottom == pytest.approx(.2 - .035 * cos(tilt) - .030 * sin(tilt))
    assert top == pytest.approx(.2 + .035 * cos(tilt) + .030 * sin(tilt) / cos(azimuth))
