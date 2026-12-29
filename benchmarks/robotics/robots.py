"""The four robots of verify.py and benchmark.py: their URDF, the joints
that move, and the same robot in MuJoCo.

The URDFs are in ``urdf/``, next to this file: their kinematics and
inertias, taken from ``robot_descriptions`` (licences in ``urdf/LICENSE``).
"""

import os
import xml.etree.ElementTree as ET

import numpy as np

# name: (module of robot_descriptions, joints moved, end-effector frame)
ROBOTS = {
    "panda": (
        "panda_description",
        [f"panda_joint{i}" for i in range(1, 8)],
        "panda_hand",
    ),
    "iiwa14": (
        "iiwa14_description",
        [f"iiwa_joint_{i}" for i in range(1, 8)],
        "iiwa_link_ee",
    ),
    "z1": ("z1_description", [f"joint{i}" for i in range(1, 7)], "link06"),
    # The two fingers slide: prismatic joints.
    "piper": ("piper_description", [f"joint{i}" for i in range(1, 9)], "link6"),
}


def urdf(name: str) -> str:
    """The URDF text of robot ``name``: only the kinematics and the inertias,
    without visuals and collisions."""
    with open(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "urdf", f"{name}.urdf")
    ) as file:
        return file.read()


def joints(name: str) -> list[str]:
    return list(ROBOTS[name][1])


def end_effector(name: str) -> str:
    return ROBOTS[name][2]


def mujoco_model(name: str, gravity=(0.0, 0.0, -9.81)):
    """The robot in MuJoCo: the joints not moved made fixed, no joint
    damping, friction, armature or limits, so that it follows the rigid-body
    dynamics alone, as the nnodely layers model it."""
    import mujoco

    root = ET.fromstring(urdf(name))
    moved = set(joints(name))
    for joint in root.findall("joint"):
        if joint.get("type") != "fixed" and joint.get("name") not in moved:
            joint.set("type", "fixed")
        for tag in ("dynamics", "limit", "safety_controller", "mimic"):
            for element in joint.findall(tag):
                joint.remove(element)
        if joint.get("type") == "revolute":
            joint.set("type", "continuous")
    compiler = ET.SubElement(ET.SubElement(root, "mujoco"), "compiler")
    compiler.set("discardvisual", "true")
    compiler.set("balanceinertia", "false")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.opt.gravity[:] = gravity
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
    model.dof_damping[:] = 0.0
    model.dof_frictionloss[:] = 0.0
    model.dof_armature[:] = 0.0
    # The columns of qpos and qvel in the order of joints(name).
    order = np.array([model.joint(j).dofadr[0] for j in joints(name)])
    return model, order
