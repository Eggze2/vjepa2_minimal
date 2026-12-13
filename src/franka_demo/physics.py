"""Dynamic MuJoCo Panda and a free red cube. Coordinates are base-frame metres."""

import os
from pathlib import Path
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


PANDA_XML = Path(
    os.environ.get(
        "PANDA_XML",
        Path.home() / ".cache/mujoco_menagerie/franka_emika_panda/panda.xml",
    )
)
CUBE_SIDE = 0.04
GRASP_Z = 0.024
LIFT_Z = 0.16
START_XYZ = np.array([0.49, 0.0, 0.20])
FIXED_R = Rotation.from_euler("xyz", [-np.pi, 0.0, 0.0])
CAPTURE_HZ = 20


def vector(x):
    return " ".join(map(str, x))


def scene_model(source, target, panda_xml):
    root = ET.parse(panda_xml).getroot()
    root.find("compiler").set("meshdir", str((panda_xml.parent / "assets").resolve()))
    opt = root.find("option")
    opt.set("timestep", ".002")
    opt.set("gravity", "0 0 -9.81")
    opt.set("cone", "elliptic")
    # The source MJCF's keyframe has no free body. Append a freejoint after the robot.
    root.remove(root.find("keyframe"))
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1024", offheight="1024")
    ET.SubElement(visual, "quality", shadowsize="2048", offsamples="4")
    ET.SubElement(
        visual,
        "headlight",
        diffuse=".45 .45 .45",
        ambient=".28 .28 .28",
        specular=".05 .05 .05",
    )
    asset = root.find("asset")
    ET.SubElement(
        asset,
        "texture",
        name="sky",
        type="skybox",
        builtin="gradient",
        rgb1=".72 .78 .78",
        rgb2=".37 .41 .41",
        width="128",
        height="768",
    )
    ET.SubElement(
        asset,
        "material",
        name="green_ink",
        rgba=".12 .70 .34 1",
        emission=".30",
        specular="0",
    )
    world = root.find("worldbody")
    # Broad fill keeps the dark red block and the target visible under the gripper's shadow.
    ET.SubElement(
        world,
        "light",
        name="fill",
        pos="1.0 -.6 .9",
        dir="-.6 .5 -.65",
        directional="true",
        castshadow="false",
        diffuse=".42 .42 .40",
        specular=".04 .04 .04",
    )
    hand = world.find('.//body[@name="hand"]')
    ET.SubElement(
        hand, "site", name="tcp", pos="0 0 .1034", size=".001", rgba="0 0 0 0"
    )
    ET.SubElement(
        world,
        "geom",
        name="table",
        type="box",
        pos=".30 0 -.03",
        size="1.10 .68 .03",
        rgba=".63 .54 .44 1",
        friction="1.1 .01 .001",
    )
    # Flat printed outline. The marker cannot touch or constrain the free cube.
    for i, (dx, dy, sx, sy) in enumerate(
        [
            (0, -0.038, 0.040, 0.002),
            (0, 0.038, 0.040, 0.002),
            (-0.038, 0, 0.002, 0.038),
            (0.038, 0, 0.002, 0.038),
        ]
    ):
        ET.SubElement(
            world,
            "geom",
            name=f"goal_line_{i}",
            type="box",
            pos=vector([target[0] + dx, target[1] + dy, 0.00015]),
            size=vector([sx, sy, 0.00012]),
            material="green_ink",
            contype="0",
            conaffinity="0",
        )
    obj = ET.SubElement(
        world, "body", name="cube", pos=vector([*source, CUBE_SIDE / 2 + 0.0001])
    )
    ET.SubElement(obj, "freejoint", name="cube_free")
    ET.SubElement(
        obj,
        "geom",
        name="red_cube",
        type="box",
        size=vector([CUBE_SIDE / 2] * 3),
        mass=".055",
        rgba=".83 .055 .035 1",
        friction="1.4 .005 .0001",
        condim="4",
        solref=".012 1",
    )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Scene:
    def __init__(
        self,
        source_xy=(0.49, -0.09),
        target_xy=(0.49, 0.09),
        *,
        render_size=256,
        camera_azimuth=151.0,
        panda_xml=PANDA_XML,
    ):
        self.source_xy = np.array(source_xy, dtype=float)
        self.target_xy = np.array(target_xy, dtype=float)
        self.model = scene_model(self.source_xy, self.target_xy, Path(panda_xml))
        self.data = mj.MjData(self.model)
        self._reference = mj.MjData(
            self.model
        )  # inverse-kinematics scratch, never the active cube
        self._fixture = mj.MjData(self.model)  # static goal photographs only
        self._site = self.model.site("tcp").id
        self._cube_body = self.model.body("cube").id
        self._cube_geom = self.model.geom("red_cube").id
        self._cube_q = self.model.jnt_qposadr[self.model.joint("cube_free").id]
        self._fingers = (
            self.model.body("left_finger").id,
            self.model.body("right_finger").id,
        )
        self._render_size = render_size
        self._renderers = {}
        # The policy camera always matches its goal photographs. A fixed side view
        # records the same physical time from a clear view of both fingers and the cube.
        self._camera = mj.MjvCamera()
        self._video_camera = mj.MjvCamera()
        for camera, azimuth in [
            (self._camera, camera_azimuth),
            (self._video_camera, 151.0),
        ]:
            camera.lookat[:] = [0.46, 0.0, 0.135]
            camera.distance = 0.68
            camera.azimuth = azimuth
            camera.elevation = -19.0
        self._opt = mj.MjvOption()
        self._opt.geomgroup[3] = 0
        self.data.qpos[:7] = [0, -0.2, 0, -1.9, 0, 1.9, 0.7854]
        self.data.qpos[7:9] = 0.04
        self.data.qpos[:7] = self._ik(START_XYZ, self.data.qpos[:7])
        self.data.ctrl[:7] = self.data.qpos[:7].copy()
        self.data.ctrl[7] = 255
        self._command_xyz = START_XYZ.copy()
        mj.mj_forward(self.model, self.data)
        self.hold(False, 0.25)
        self._t0 = self.data.time

    @property
    def time(self):
        return self.data.time - getattr(self, "_t0", 0.0)

    @property
    def tcp(self):
        return self.data.site_xpos[self._site].copy()

    @property
    def cube(self):
        return self.data.xpos[self._cube_body].copy()

    @property
    def cube_bottom(self):
        """Minimum world z of the eight oriented cube corners, in metres."""
        rotation = self.data.geom_xmat[self._cube_geom].reshape(3, 3)
        half_extent = np.abs(rotation[2]) @ self.model.geom_size[self._cube_geom]
        return float(self.data.geom_xpos[self._cube_geom, 2] - half_extent)

    @property
    def gripper_width(self):
        """Physical finger-joint opening, in metres (0 to .080 nominal)."""
        return float(self.data.qpos[7:9].sum())

    @property
    def table_contact(self):
        table = self.model.geom("table").id
        return any(
            contact.dist <= 0
            and {contact.geom1, contact.geom2} == {table, self._cube_geom}
            for contact in self.data.contact
        )

    def _velocity(self):
        result = np.empty(6)
        mj.mj_objectVelocity(
            self.model, self.data, mj.mjtObj.mjOBJ_BODY, self._cube_body, result, 0
        )
        return result

    @property
    def cube_velocity(self):
        return self._velocity()[3:]

    @property
    def cube_angular_velocity(self):
        return self._velocity()[:3]

    @property
    def finger_contacts(self):
        touched = set()
        for contact in self.data.contact:
            if contact.dist > 0:
                continue
            for cube, other in [
                (contact.geom1, contact.geom2),
                (contact.geom2, contact.geom1),
            ]:
                if cube == self._cube_geom:
                    touched.add(int(self.model.geom_bodyid[other]))
        return tuple(i in touched for i in self._fingers)

    def state(self):
        rot = Rotation.from_matrix(
            self.data.site_xmat[self._site].reshape(3, 3).copy()
        ).as_euler("xyz")
        rot += 2 * np.pi * np.rint((np.array([-np.pi, 0.0, 0.0]) - rot) / (2 * np.pi))
        return np.r_[
            self.tcp, rot, np.clip(1.0 - self.data.qpos[7:9].sum() / 0.08, 0.0, 1.0)
        ].astype(np.float32)

    def _ik(self, target, initial_q):
        ref = self._reference
        m = self.model
        ref.qpos[:7] = initial_q
        jp = np.empty((3, m.nv))
        jr = np.empty_like(jp)
        for _ in range(100):
            mj.mj_kinematics(m, ref)
            mj.mj_comPos(m, ref)
            pos = target - ref.site_xpos[self._site]
            current = Rotation.from_matrix(
                ref.site_xmat[self._site].reshape(3, 3).copy()
            )
            rot = (FIXED_R * current.inv()).as_rotvec()
            if np.linalg.norm(pos) < 3e-6 and np.linalg.norm(rot) < 1e-5:
                return ref.qpos[:7].copy()
            mj.mj_jacSite(m, ref, jp, jr, self._site)
            J = np.vstack([jp[:, :7], jr[:, :7]])
            dq = J.T @ np.linalg.solve(J @ J.T + 2e-5 * np.eye(6), np.r_[pos, rot])
            ref.qpos[:7] += dq * min(1.0, 0.12 / max(np.abs(dq)))
            ref.qpos[:7] = np.clip(ref.qpos[:7], m.jnt_range[:7, 0], m.jnt_range[:7, 1])
        raise ValueError(f"Cannot reach Cartesian reference {target}")

    def move(self, xyz, closed, duration, callback=None):
        """Follow a minimum-jerk Cartesian reference via joint position actuators and mj_step."""
        dest = np.array(xyz, dtype=float)
        initial = self.tcp
        dt = self.model.opt.timestep
        ticks = max(1, round(duration / dt))
        update = 5
        capture = round(1.0 / (CAPTURE_HZ * dt))
        qref = self.data.ctrl[:7].copy()
        self.data.ctrl[7] = 0.0 if closed else 255.0
        for n in range(1, ticks + 1):
            if n == 1 or (n - 1) % update == 0:
                u = min(1.0, n / max(1, ticks * 0.73))
                blend = u**3 * (10 + u * (-15 + 6 * u))
                qref = self._ik(initial + (dest - initial) * blend, qref)
                self.data.ctrl[:7] = qref
            # Standard robot gravity/Coriolis compensation only on the seven driven arm joints.
            self.data.qfrc_applied[:7] = self.data.qfrc_bias[:7]
            mj.mj_step(self.model, self.data)
            if callback is not None and n % capture == 0:
                mj.mj_forward(self.model, self.data)
                callback(self)
        mj.mj_forward(self.model, self.data)
        self._command_xyz = dest
        return self.tcp

    def hold(self, closed, duration, callback=None):
        return self.move(self._command_xyz, closed, duration, callback)

    def _image(self, data, size, camera):
        if size not in self._renderers:
            self._renderers[size] = mj.Renderer(self.model, height=size, width=size)
        renderer = self._renderers[size]
        renderer.update_scene(data, camera=camera, scene_option=self._opt)
        return renderer.render().copy()

    def rgb(self):
        return self._image(self.data, self._render_size, self._camera)

    def view(self, size=512):
        return self._image(self.data, size, self._video_camera)

    def goal_rgb(self, tcp_xyz, closed, cube_xyz):
        """Render a target in an independent MjData, leaving the measured episode untouched."""
        ref = self._fixture
        ref.qpos[:7] = self._ik(np.asarray(tcp_xyz), self.data.qpos[:7])
        ref.qpos[7:9] = 0.01992 if closed else 0.04
        ref.qpos[self._cube_q : self._cube_q + 3] = cube_xyz
        ref.qpos[self._cube_q + 3 : self._cube_q + 7] = [1, 0, 0, 0]
        mj.mj_forward(self.model, ref)
        return self._image(ref, self._render_size, self._camera)

    def close(self):
        for renderer in self._renderers.values():
            renderer.close()
