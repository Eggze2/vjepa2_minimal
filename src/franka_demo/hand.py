"""Mount either Menagerie gripper and expose its measured aperture and actuator."""

import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


ROBOTIQ_XML = Path(os.environ.get(
    "ROBOTIQ_XML", Path.home() / ".cache/mujoco_menagerie/robotiq_2f85/2f85.xml"
))
SIDES = ("left", "right")


def attach_hand(root, gripper):
    """Align the grasp axes of either hand with the original Panda TCP frame."""
    wrist = root.find(".//body[@name='link7']")
    hand = wrist.find("body[@name='hand']")
    if gripper == "panda":
        ET.SubElement(hand, "site", name="tcp", pos="0 0 .1034", size=".001", rgba="0 0 0 0")
        return

    tool = ET.parse(ROBOTIQ_XML).getroot()
    for mesh in tool.findall("asset/mesh"):
        mesh.set("file", str((ROBOTIQ_XML.parent / "assets" / mesh.get("file")).resolve()))
    # Both original models use these class and material names.
    for node in tool.iter():
        if node.get("class") in ("visual", "collision"):
            node.set("class", "robotiq_" + node.get("class"))
        if node.get("material") == "black":
            node.set("material", "robotiq_black")
    tool.find("asset/material[@name='black']").set("name", "robotiq_black")

    # Retain the Panda flange transform. Cancel the mount's -90 degree base rotation.
    for node in list(hand):
        hand.remove(node)
    mount = tool.find("worldbody/body")
    mount.set("quat", "1 0 0 1")
    hand.append(mount)
    tcp = mount.find(".//site[@name='pinch']")
    tcp.attrib.update(name="tcp", rgba="0 0 0 0")
    for side in SIDES:
        pad = mount.find(f".//body[@name='{side}_pad']")
        # Centre of the inner surface of the two collision boxes on each pad.
        ET.SubElement(pad, "site", name=f"{side}_surface", pos="0 -.0066 .01875",
                      size=".001", rgba="0 0 0 0")

    root.find("option").attrib.update(tool.find("option").attrib)
    root.find("default").extend(tool.find("default"))
    root.find("asset").extend(tool.find("asset"))
    for name in ("tendon", "equality"):
        root.remove(root.find(name))
        root.append(tool.find(name))
    root.append(tool.find("contact"))
    actuators = root.find("actuator")
    actuators.remove(actuators.find("general[@name='actuator8']"))
    actuators.extend(tool.find("actuator"))


class Hand:
    """Map a closedness in [0, 1] to the hand's original 0–255 position drive."""

    def __init__(self, model, gripper):
        self.panda = gripper == "panda"
        body = "finger" if self.panda else "pad"
        self.fingers = tuple(model.body(f"{side}_{body}").id for side in SIDES)
        if not self.panda:
            self.surfaces = [model.site(f"{side}_surface").id for side in SIDES]
            self.drivers = [model.joint(f"{side}_driver_joint").qposadr[0] for side in SIDES]

    def reset(self, data):
        if self.panda:
            data.qpos[7:9] = 0.04
        self.command(data, 0.0)

    def width(self, data):
        """Return the distance between opposing finger surfaces in metres."""
        if self.panda:
            return float(data.qpos[7:9].sum())
        left, right = data.site_xpos[self.surfaces]
        return float(np.linalg.norm(left - right))

    def closedness(self, data):
        """Measure the driven joint position on the same scale as its control."""
        if self.panda:
            fraction = 1.0 - self.width(data) / 0.08
        else:
            fraction = data.qpos[self.drivers].mean() / 0.8
        return float(np.clip(fraction, 0.0, 1.0))

    def command(self, data, closedness):
        data.ctrl[7] = 255.0 * (1.0 - closedness if self.panda else closedness)
