"""Free objects for the Franka tasks. Lengths are metres, masses are kilograms."""

from dataclasses import dataclass
from math import cos, pi, sin, tan
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np


@dataclass(frozen=True)
class ObjectSpec:
    length: float
    width: float
    half_height: float
    mass: float
    grasp_z: float  # TCP height for recording offline reference images only.
    rgba: str


OBJECTS = {
    "cube": ObjectSpec(.040, .040, .020, .055, .024, ".83 .055 .035 1"),
    "box": ObjectSpec(.062, .050, .025, .080, .030, ".90 .38 .06 1"),
    "cup": ObjectSpec(.060, .060, .035, .050, .045, ".055 .35 .76 1"),
}

CONTACT = dict(friction="1.4 .005 .0001", condim="4", solref=".012 1")


def create_object(world, kind, source_xy):
    """Keep the original body and joint identifiers for the trajectory recorder."""
    spec = OBJECTS[kind]
    x, y = source_xy
    body = ET.SubElement(world, "body", name="cube", pos=f"{x} {y} {spec.half_height + .0001}")
    ET.SubElement(body, "freejoint", name="cube_free")
    if kind == "cup":
        _cup(body, spec)
    else:
        ET.SubElement(body, "geom", name="red_cube" if kind == "cube" else "box", type="box",
                      size=f"{spec.length / 2} {spec.width / 2} {spec.half_height}",
                      mass=str(spec.mass), rgba=spec.rgba, **CONTACT)


def _cup(body, spec):
    """Use a solid floor and a ring of flat walls so fingers can enter the cup."""
    segments = 16
    thickness = .003
    radius = spec.width / 2
    floor_mass = .010
    ET.SubElement(body, "geom", name="cup_floor", type="cylinder",
                  size=f"{radius} {thickness / 2}", pos=f"0 0 {thickness / 2 - spec.half_height}",
                  mass=str(floor_mass), rgba=spec.rgba, **CONTACT)
    offset = radius - thickness / 2
    half_span = radius * tan(pi / segments)
    for i in range(segments):
        angle = 2 * pi * i / segments
        ET.SubElement(body, "geom", name=f"cup_wall_{i}", type="box",
                      pos=f"{offset * cos(angle)} {offset * sin(angle)} {thickness / 2}",
                      quat=f"{cos(angle / 2)} 0 0 {sin(angle / 2)}",
                      size=f"{thickness / 2} {half_span} {spec.half_height - thickness / 2}",
                      mass=str((spec.mass - floor_mass) / segments), rgba=spec.rgba, **CONTACT)


def vertical_bounds(model, data, body_id):
    """Return world-space bottom and top from the rotated boxes and circular floor."""
    start = model.body_geomadr[body_id]
    geoms = slice(start, start + model.body_geomnum[body_id])
    z = data.geom_xpos[geoms, 2]
    axes = data.geom_xmat[geoms, 6:9]
    sizes = model.geom_size[geoms]
    extent = (np.abs(axes) * sizes).sum(axis=1)
    cylinders = model.geom_type[geoms] == mj.mjtGeom.mjGEOM_CYLINDER
    radial = np.linalg.norm(axes[cylinders, :2], axis=1)
    extent[cylinders] = radial * sizes[cylinders, 0] + np.abs(axes[cylinders, 2]) * sizes[cylinders, 1]
    return float((z - extent).min()), float((z + extent).max())
