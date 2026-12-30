"""The description of a robot: its joints, its frames and the nominal values
of its parameters, read from a URDF or made from the types of its joints."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET

import keras
import numpy as np

from nnodely.layers.transforms import _LEVI, _checked_pose, _rpy

# The body of every joint of a robot made from joint types, before training.
_GENERIC_MASS, _GENERIC_INERTIA = 1.0, [0.01, 0.0, 0.0, 0.01, 0.0, 0.01]
# Index of the 3x3 inertia matrix in the vector (ixx, ixy, ixz, iyy, iyz, izz),
# the order of the attributes of a URDF <inertia>.
_INERTIA_INDEX = [0, 1, 2, 1, 3, 4, 2, 4, 5]
# The spatial inertia of a body is linear in its inertial parameters
# pi = (m, m cx, m cy, m cz, ixx, ixy, ixz, iyy, iyz, izz), the inertia about
# the origin of the body frame: _INERTIAL_BASIS[k] is that of pi = e_k.
_INERTIAL_BASIS = np.zeros((10, 6, 6), dtype=np.float32)
_INERTIAL_BASIS[0, 3:, 3:] = np.eye(3)
for _k in range(3):
    _INERTIAL_BASIS[1 + _k, :3, 3:] = _LEVI[_k]
    _INERTIAL_BASIS[1 + _k, 3:, :3] = -_LEVI[_k]
for _k, (_i, _j) in enumerate(((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))):
    _INERTIAL_BASIS[4 + _k, _i, _j] = _INERTIAL_BASIS[4 + _k, _j, _i] = 1.0


def _floats(text: str | None, default) -> np.ndarray:
    return np.array(
        default if text is None else [float(v) for v in text.split()], dtype=np.float64
    )


def _origin(element) -> np.ndarray:
    """The pose of an <origin>, a 4x4 homogeneous transform."""
    origin = None if element is None else element.find("origin")
    pose = np.eye(4)
    if origin is not None:
        pose[:3, :3] = _rpy(_floats(origin.get("rpy"), [0.0, 0.0, 0.0]))
        pose[:3, 3] = _floats(origin.get("xyz"), [0.0, 0.0, 0.0])
    return pose


def _link_of(joint, tag: str) -> str:
    """The link a joint names as its ``tag``, parent or child."""
    element = joint.find(tag)
    name = None if element is None else element.get("link")
    if name is None:
        raise ValueError(
            f"Robot: joint {joint.get('name')!r} names no <{tag} link=...>; every "
            "joint of a URDF names its parent and its child link."
        )
    return name


class _Tree:
    """The kinematic tree of a URDF, reduced to the bodies that move.

    A body is a movable joint and the links its child carries, through fixed
    joints and through the movable joints not among the degrees of freedom,
    which stay at zero. The bodies are in depth-first order, every parent
    before its children; body ``-1`` is the root, which does not move.

    The frame of the joint of body ``b`` in its parent body is the row
    ``rows[b]`` of the kinematic parameters, ``rotation`` and
    ``translation``, those of the URDF here. Every frame is ``(body, pose,
    row)``: its pose in its body is that of the row ``row``, when it has one,
    then ``pose``.
    """

    def __init__(self, urdf: str, joints=None):
        try:
            xml = ET.fromstring(urdf)
        except ET.ParseError as error:
            raise ValueError(
                f"Robot: the URDF is no valid XML: {error}. Correct it, or give "
                "the path of a .urdf file."
            ) from error
        if xml.tag != "robot":
            raise ValueError(
                f"Robot: a URDF has a <robot> root element, got <{xml.tag}>. Give "
                "the URDF text or the path of a .urdf file."
            )
        self.robot_name = xml.get("name", "robot")
        links = {str(link.get("name")): link for link in xml.findall("link")}
        children: dict[str, list] = {}
        child_links = set()
        movable = []
        for joint in xml.findall("joint"):
            kind = joint.get("type")
            if kind in ("floating", "planar"):
                raise ValueError(
                    f"Robot: joint {joint.get('name')!r} is {kind}, and only fixed "
                    "bases with revolute, continuous, prismatic and fixed joints "
                    "are supported. Remove the joint, or make it fixed."
                )
            if kind not in ("revolute", "continuous", "prismatic", "fixed"):
                raise ValueError(
                    f"Robot: joint {joint.get('name')!r} has the type {kind!r}, "
                    "which is none of revolute, continuous, prismatic and fixed. "
                    "Correct the type of the joint in the URDF."
                )
            children.setdefault(_link_of(joint, "parent"), []).append(joint)
            child_links.add(_link_of(joint, "child"))
            if kind != "fixed":
                movable.append(joint.get("name"))

        roots = [name for name in links if name not in child_links]
        if len(roots) != 1:
            raise ValueError(
                "Robot: a URDF is one tree, its root the one link that is the "
                f"child of no joint; this one has the root links {roots}. Join "
                "them with fixed joints, or remove the links that are not part "
                "of the robot."
            )
        root = roots[0]

        # Every joint, parents before children, in the order of the URDF.
        def depth_first(link):
            for joint in children.get(link, []):
                yield joint
                yield from depth_first(_link_of(joint, "child"))

        tree_joints = list(depth_first(root))
        # The degrees of freedom: those asked for, else every movable joint.
        if joints is None:
            joints = [j.get("name") for j in tree_joints if j.get("type") != "fixed"]
        else:
            joints = list(joints)
            unknown = [name for name in joints if name not in movable]
            if unknown:
                raise ValueError(
                    f"Robot: {unknown} are no movable joints of the URDF; the "
                    f"movable ones are {movable}."
                )
        self.joints = joints

        self.parent: list[int] = []
        self.dof: list[int] = []
        self.revolute: list[bool] = []
        # The tensors of constants() of the layer computing on the tree.
        self.k: dict = {}
        self.axis: list[np.ndarray] = []
        self.tree: list[np.ndarray] = []  # the joint frame in its parent body
        # Every link: its body and its pose in the frame of that body.
        self.frames: dict[str, tuple[int, np.ndarray, int | None]] = {
            root: (-1, np.eye(4), None)
        }
        for joint in tree_joints:
            body, pose, _ = self.frames[_link_of(joint, "parent")]
            child = _link_of(joint, "child")
            placed = pose @ _origin(joint)
            if joint.get("name") in joints:
                axis_element = joint.find("axis")
                axis = _floats(
                    None if axis_element is None else axis_element.get("xyz"),
                    [1.0, 0.0, 0.0],
                )
                self.parent.append(body)
                self.dof.append(joints.index(joint.get("name")))
                self.revolute.append(joint.get("type") != "prismatic")
                self.axis.append(axis / np.linalg.norm(axis))
                self.tree.append(placed)
                self.frames[child] = (len(self.parent) - 1, np.eye(4), None)
            else:
                self.frames[child] = (body, placed, None)
        self.rows = list(self.dof)
        self.types = "".join(
            "R" if self.revolute[self.dof.index(j)] else "P" for j in range(len(joints))
        )
        by_joint = [self.tree[self.dof.index(j)] for j in range(len(joints))]
        self.rotation = np.stack([pose[:3, :3] for pose in by_joint])
        self.translation = np.stack([pose[:3, 3] for pose in by_joint])

        # The links of every body, by joint, and the pseudo-inertia of each
        # body in its frame: the sum of those of its links, moved into it.
        self.bodies: list[list[str]] = [[] for _ in joints]
        pseudo = np.zeros((len(joints), 4, 4))
        for name, (body, pose, _) in self.frames.items():
            if body < 0:
                continue
            self.bodies[self.dof[body]].append(name)
            J = _link_pseudo_inertia(name, links[name].find("inertial"))
            pseudo[self.dof[body]] += pose @ J @ pose.T
        for index, J in enumerate(pseudo):
            if J[3, 3] <= 0.0:
                raise ValueError(
                    f"Robot: the body of joint {joints[index]!r}, the links "
                    f"{self.bodies[index]}, has no mass, so it has no dynamics. "
                    "Give one of its links a <mass> greater than zero in the URDF, "
                    "or leave the joint out of joints=, to keep it at zero."
                )
        # Mass, centre of mass in the body frame, inertia about it in the
        # axes of the body frame.
        self.mass = pseudo[:, 3, 3]
        self.com = pseudo[:, :3, 3] / self.mass[:, None]
        sigma = pseudo[:, :3, :3] - self.mass[:, None, None] * np.einsum(
            "bi,bj->bij", self.com, self.com
        )
        inertia = np.trace(sigma, axis1=1, axis2=2)[:, None, None] * np.eye(3) - sigma
        self.inertia = inertia.reshape(-1, 9)[:, [0, 1, 2, 4, 5, 8]]
        # pi: the mass, its first moment and the inertia about the body origin,
        # whose second moment is the block of the pseudo-inertia.
        second = pseudo[:, :3, :3]
        origin = np.trace(second, axis1=1, axis2=2)[:, None, None] * np.eye(3) - second
        self.inertial_params = np.concatenate(
            [
                self.mass[:, None],
                pseudo[:, :3, 3],
                origin.reshape(-1, 9)[:, [0, 1, 2, 4, 5, 8]],
            ],
            axis=1,
        )

    @classmethod
    def chain(cls, types: str, base: np.ndarray, ee: np.ndarray) -> _Tree:
        """The chain of joints of ``types``, each turning about or sliding
        along the z axis of its frame: ``base``, the base, then ``link1``,
        ``link2``, ... moved by ``joint1``, ``joint2``, ..., and ``ee``, the
        end effector, fixed to the last. The rows of its kinematic
        parameters are the frames of the joints, then that of ``ee``; the
        first is ``base``, the last ``ee``, the others the identity. Every
        body is a generic one."""
        tree = cls.__new__(cls)
        n = len(types)
        tree.robot_name, tree.types = "robot", types
        tree.joints = [f"joint{i}" for i in range(1, n + 1)]
        tree.parent = list(range(-1, n - 1))
        tree.dof = tree.rows = list(range(n))
        tree.revolute = [kind == "R" for kind in types]
        tree.axis = [np.array([0.0, 0.0, 1.0]) for _ in types]
        tree.k = {}
        tree.frames = {"base": (-1, np.eye(4), None)}
        tree.frames.update({f"link{i + 1}": (i, np.eye(4), None) for i in range(n)})
        tree.frames["ee"] = (n - 1, np.eye(4), n)
        tree.bodies = [[f"link{i + 1}"] for i in range(n)]
        tree.bodies[-1].append("ee")
        tree.rotation = np.tile(np.eye(3), (n + 1, 1, 1))
        tree.translation = np.zeros((n + 1, 3))
        tree.rotation[0], tree.translation[0] = base[:3, :3], base[:3, 3]
        tree.rotation[n], tree.translation[n] = ee[:3, :3], ee[:3, 3]
        tree.mass = np.full(n, _GENERIC_MASS)
        tree.com = np.zeros((n, 3))
        tree.inertia = np.tile(_GENERIC_INERTIA, (n, 1))
        # With the centre of mass at the origin, the inertia about it is that
        # about the origin.
        tree.inertial_params = np.concatenate(
            [tree.mass[:, None], tree.com, tree.inertia], axis=1
        )
        return tree

    def constants(self) -> dict:
        """The tensors the computation reads that no parameter changes, made
        under the backend of the layer that reads them: for every body its
        axis, the cross-product matrix of its axis and its square, its motion
        subspace S, angular part first."""
        tensor = keras.ops.convert_to_tensor
        skews = [np.tensordot(a, _LEVI, axes=1) for a in self.axis]
        return {
            "axis": [tensor(a, "float32") for a in self.axis],
            "K": [tensor(K, "float32") for K in skews],
            "K2": [tensor(K @ K, "float32") for K in skews],
            "S": [
                tensor(
                    np.concatenate([a, np.zeros(3)] if rev else [np.zeros(3), a]),
                    "float32",
                )
                for a, rev in zip(self.axis, self.revolute)
            ],
            "eye": tensor(np.eye(3), "float32"),
            "basis": tensor(_INERTIAL_BASIS),
        }


def _link_pseudo_inertia(name: str, inertial) -> np.ndarray:
    """The pseudo-inertia of a link in its frame, [[Sigma, h], [h^T, m]]:
    Sigma the second moment of its mass, h its first moment, m its mass.
    A link of no mass has none; any other has a physical inertia."""
    J = np.zeros((4, 4))
    if inertial is None:
        return J
    element = inertial.find("mass")
    mass = 0.0 if element is None else float(element.get("value", 0.0))
    element = inertial.find("inertia")
    values = [
        0.0 if element is None else float(element.get(key, 0.0))
        for key in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")
    ]
    if mass < 0.0 or (mass == 0.0 and any(values)):
        raise ValueError(
            f"Robot: link {name!r} has the mass {mass} and the inertia {values}, "
            "which no rigid body has. Correct its <inertial> in the URDF: a "
            "positive mass, or no mass and no inertia."
        )
    if mass == 0.0:
        return J
    pose = _origin(inertial)
    inertia = pose[:3, :3] @ np.array(values)[_INERTIA_INDEX].reshape(3, 3)
    inertia = inertia @ pose[:3, :3].T
    sigma = 0.5 * np.trace(inertia) * np.eye(3) - inertia
    if np.linalg.eigvalsh(sigma).min() <= 0.0:
        moments = np.round(np.linalg.eigvalsh(inertia), 12).tolist()
        raise ValueError(
            f"Robot: link {name!r} has an inertia no rigid body has: its "
            f"principal moments {moments} must each be smaller than the sum of "
            "the other two. Correct the <inertia> of the link in the URDF."
        )
    com = pose[:3, 3]
    J[:3, :3] = sigma + mass * np.outer(com, com)
    J[:3, 3] = J[3, :3] = mass * com
    J[3, 3] = mass
    return J


class RobotDef:
    r"""The description of a fixed-base robot: its joints, frames and bodies.

    Syntax
    ------
    ``RobotDef.from_urdf(urdf)``
        The robot of the URDF file at the path ``urdf``, or of the URDF text.
    ``RobotDef.from_urdf(urdf, joints=J)``
        The same, its degrees of freedom the joints ``J``.
    ``RobotDef.from_types(types)``
        A chain of joints of ``types``, one letter per joint from the base:
        ``R`` for a revolute joint, ``P`` for a prismatic one.
    ``RobotDef.from_types(types, base=T0, ee=T1)``
        The same, its first joint at the pose ``T0`` in the base and its end
        effector at the pose ``T1`` in the frame of the last joint.
    ``d.links = names``, ``d.joints = names``
        The frames, or the joints, of the description ``d`` renamed, before
        a :class:`Robot` is made of it.

    A description holds data only, NumPy arrays: :class:`Robot` makes from
    it the streams that the layers compute with. Its nominal values are the
    starts of the Parameters the robot makes, and they can be read to make
    Parameters of one's own before making the robot.

    Every joint has a frame, in the frame of its parent body, and turns
    about its axis or slides along it: the kinematic parameters are the
    rotation and the translation of these frames, one row per joint.

    - **From a URDF**, the frames and the bodies are those of the URDF, the
      axis of each joint that of its ``<axis>``.
    - **From joint types**, every joint turns about or slides along the z
      axis of its frame. The frames are ``base``, fixed, then ``link1``,
      ``link2``, ... moved by ``joint1``, ``joint2``, ..., then ``ee``, the
      end effector, fixed to the last link: where a tool, a marker or a
      sensor is. Its rows of kinematic parameters are the frame of every
      joint, the first at ``base``, then that of ``ee``, last. Its nominal
      frames are at ``base`` and ``ee``, the others coincide, and every body
      is generic: 1 kg, its centre of mass at the joint, 0.01 kg m² about
      every axis. Where the frames coincide no gradient moves them: the
      Parameters of :class:`Robot` start the joints between ``base`` and
      ``ee`` a small random step away.

    Attributes
    ----------
    name : str
        The name of the robot in the URDF, ``"robot"`` for one of joint
        types.
    types : str
        The type of every degree of freedom, ``R`` or ``P``, in the order of
        ``joints``.
    joints : list of str
        The degrees of freedom, in the order of the feature axis of the
        joint streams and of the rows of the parameters. Assigned a list of
        as many names, they are renamed, until a :class:`Robot` is made of
        the description.
    bodies : list of list of str
        The links of the body of every joint, the child of the joint first.
    links : list of str
        The frames the layers can be asked about, the root first. Assigned a
        list of as many names, they are renamed, until a :class:`Robot` is
        made of the description: the layers find the frames by name.
    ndof : int
        The number of degrees of freedom.
    rotation : numpy.ndarray
        The rotation of the frame of every joint in its parent body,
        ``(rows, 3, 3)``, in the order of ``joints``, then, for a robot of
        joint types, that of ``ee`` in the last link.
    translation : numpy.ndarray
        The translation of the same frames, ``(rows, 3)``.
    mass : numpy.ndarray
        The mass of every body, ``(ndof,)``.
    com : numpy.ndarray
        The centre of mass of every body, in its frame, ``(ndof, 3)``.
    inertia : numpy.ndarray
        The inertia of every body about its centre of mass, in the axes of
        its frame, ``(ndof, 6)``, each row ``(ixx, ixy, ixz, iyy, iyz,
        izz)`` as in a URDF.
    inertial_params : numpy.ndarray
        The inertial parameters of every body, ``(ndof, 10)``, as
        ``robot.inertial_params`` of a :class:`Robot`.

    Raises
    ------
    TypeError
        If it is made by calling ``RobotDef`` itself.
    ValueError
        If the names assigned to ``links`` or ``joints`` are not as
        many as before and all different, or a :class:`Robot` was made of
        the description already.

    See Also
    --------
    Robot : The parameters of a description as streams.
    InverseDynamics : The torques of a robot, a layer that computes with it.
    ForwardKinematics : The pose of a frame, one of ``links``.

    Basic Examples
    --------------
    A chain of two revolute joints and a prismatic one, to learn from data:

    >>> from nnodely.robotics import Robot, RobotDef
    >>> d = RobotDef.from_types("RRP")
    >>> d.joints, d.links
    (['joint1', 'joint2', 'joint3'], ['base', 'link1', 'link2', 'link3', 'ee'])
    >>> d.rotation.shape, d.translation.shape, d.mass.shape, d.inertia.shape
    ((4, 3, 3), (4, 3), (3,), (3, 6))

    Scope
    -----
    A URDF, as the path of its file or as text:

    >>> urdf = '''<robot name="pendulum">
    ...   <link name="base"/>
    ...   <link name="arm">
    ...     <inertial><origin xyz="0 0 -0.5"/><mass value="2"/>
    ...       <inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.01"/></inertial>
    ...   </link>
    ...   <link name="tip"/>
    ...   <joint name="hinge" type="revolute">
    ...     <parent link="base"/><child link="arm"/><axis xyz="0 1 0"/>
    ...   </joint>
    ...   <joint name="weld" type="fixed">
    ...     <parent link="arm"/><child link="tip"/><origin xyz="0 0 -1"/>
    ...   </joint>
    ... </robot>'''
    >>> d = RobotDef.from_urdf(urdf)
    >>> d.name, d.joints, d.bodies, d.types
    ('pendulum', ['hinge'], [['arm', 'tip']], 'R')
    >>> d.mass, d.com
    (array([2.]), array([[ 0. ,  0. , -0.5]]))

    Options
    -------
    ``joints`` of :meth:`RobotDef.from_urdf` chooses the degrees of freedom and their
    order; the other movable joints stay at zero:

    >>> RobotDef.from_urdf(urdf, joints=["hinge"]).joints
    ['hinge']

    ``base`` and ``ee`` of :meth:`RobotDef.from_types` place the first joint in the
    base and the end effector on the last link, as homogeneous transforms:

    >>> import numpy as np
    >>> tool = np.eye(4)
    >>> tool[:3, 3] = [0.0, 0.0, 0.1]
    >>> RobotDef.from_types("RR", ee=tool).translation
    array([[0. , 0. , 0. ],
           [0. , 0. , 0. ],
           [0. , 0. , 0.1]])

    The frames and the joints are renamed by assigning their lists, before a
    robot is made of the description:

    >>> d.links = ["base", "arm", "pen"]
    >>> d.links, d.bodies
    (['base', 'arm', 'pen'], [['arm', 'pen']])

    Applications
    ------------
    Parameters of one's own start from the nominal values: here the masses
    trained, the centres of mass and the inertias known.

    >>> from nnodely import Constant
    >>> d = RobotDef.from_types("RR")
    >>> robot = Robot(d, com=Constant("com", value=d.com), inertia=Constant("inertia", value=d.inertia))
    >>> robot.mass.name, robot.com.name
    ('robot_mass', 'com')

    Possible Issues
    ---------------
    A description comes from one of its two constructors:

    >>> RobotDef("RR")
    Traceback (most recent call last):
        ...
    TypeError: RobotDef: a description is made from a URDF, RobotDef.from_urdf('panda.urdf'), or from joint types, RobotDef.from_types('RRP'); not by calling RobotDef itself.

    The names are fixed once a robot is made of it, whose layers find the
    frames by name:

    >>> d.links = ["root", "upper", "lower", "tool"]
    Traceback (most recent call last):
        ...
    ValueError: RobotDef: its links are named once a Robot is made of it, whose layers find them by name. Rename them before making the Robot.

    .. versionadded:: 2.1
    """

    _tree: _Tree
    _config: dict
    _fixed: bool

    def __init__(self, *args, **kwargs):
        raise TypeError(
            "RobotDef: a description is made from a URDF, "
            "RobotDef.from_urdf('panda.urdf'), or from joint types, "
            "RobotDef.from_types('RRP'); not by calling RobotDef itself."
        )

    @classmethod
    def _made(cls, tree: _Tree, config: dict) -> RobotDef:
        definition = cls.__new__(cls)
        definition._tree = tree
        definition._config = config
        # Its names stay once a Robot is made of it: the layers find its
        # frames by name.
        definition._fixed = False
        return definition

    @classmethod
    def from_urdf(
        cls, urdf: str | os.PathLike, joints: list[str] | None = None
    ) -> RobotDef:
        r"""The description of the robot of a URDF.

        Parameters
        ----------
        urdf : str or path-like
            The path of the URDF file, or the URDF text, which begins with
            ``<``. A path-like object is always a path.
        joints : list of str or None, default None
            The degrees of freedom, in the order of the joint streams. The
            other movable joints stay at zero. None keeps every movable
            joint, parents first, in the order of the URDF.

        Returns
        -------
        RobotDef
            The description: frames, axes and bodies those of the URDF.

        Raises
        ------
        ValueError
            If ``urdf`` is no URDF text or path of a file, or the URDF is
            not one tree, has a joint of another type, a link of a body
            with a mass and an inertia no rigid body has, or a body with no
            mass.

        Basic Examples
        --------------
        >>> from nnodely.robotics import RobotDef
        >>> urdf = '''<robot name="pendulum">
        ...   <link name="base"/>
        ...   <link name="arm"><inertial><mass value="2"/>
        ...     <inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.01"/></inertial></link>
        ...   <joint name="hinge" type="revolute">
        ...     <parent link="base"/><child link="arm"/><axis xyz="0 1 0"/>
        ...   </joint>
        ... </robot>'''
        >>> RobotDef.from_urdf(urdf).joints
        ['hinge']

        .. versionadded:: 2.1
        """
        if isinstance(urdf, str) and urdf.lstrip().startswith("<"):
            text = urdf
        elif os.path.isfile(urdf):
            with open(urdf, encoding="utf-8") as file:
                text = file.read()
        else:
            raise ValueError(
                f"RobotDef.from_urdf: {urdf!r} is no URDF. Give the URDF text, "
                "which begins with <, or the path of a URDF file."
            )
        tree = _Tree(text, joints)
        return cls._made(tree, {"urdf": text, "joints": list(tree.joints)})

    @classmethod
    def from_types(cls, types: str, base=None, ee=None) -> RobotDef:
        r"""The description of a chain of joints of the given types, its
        frames and bodies generic, for the layers to learn.

        Parameters
        ----------
        types : str
            One letter per joint from the base: ``R`` for a revolute joint,
            ``P`` for a prismatic one, such as ``"RRPR"``.
        base : array of shape (4, 4) or None, default None
            The pose of the frame of the first joint in the base, a
            homogeneous transform; None for the identity.
        ee : array of shape (4, 4) or None, default None
            The pose of the end effector in the frame of the last joint;
            None for the identity.

        Returns
        -------
        RobotDef
            The description, as the class says of a robot of joint types.

        Raises
        ------
        ValueError
            If ``types`` is not a string of R and P, or ``base`` or ``ee`` is
            no homogeneous transform.

        Basic Examples
        --------------
        >>> from nnodely.robotics import RobotDef
        >>> d = RobotDef.from_types("RP")
        >>> d.types, d.joints, d.links
        ('RP', ['joint1', 'joint2'], ['base', 'link1', 'link2', 'ee'])

        .. versionadded:: 2.1
        """
        if not isinstance(types, str) or not types or not set(types) <= set("RP"):
            raise ValueError(
                f"RobotDef.from_types: types is one letter per joint from the "
                f"base, R (revolute) or P (prismatic), such as 'RRPR'; got "
                f"{types!r}."
            )
        owner = "RobotDef.from_types"
        base = _checked_pose(owner, "base", base, "the pose of the first joint")
        ee = _checked_pose(owner, "ee", ee, "the pose of the end effector")
        config = {"types": types, "base": base.tolist(), "ee": ee.tolist()}
        return cls._made(_Tree.chain(types, base, ee), config)

    @classmethod
    def _from_config(cls, config: dict) -> RobotDef:
        if "urdf" in config:
            definition = cls.from_urdf(config["urdf"], config["joints"])
        else:
            definition = cls.from_types(
                config["types"], base=config["base"], ee=config["ee"]
            )
        names = config.get("names", {})
        if "links" in names:
            definition.links = names["links"]
        if "joints" in names:
            definition.joints = names["joints"]
        return definition

    def _names(self, label: str, names, old: list[str]) -> list[str]:
        """``names``, those assigned to ``label``: as many as ``old``, all
        different, before a Robot is made of the description."""
        if self._fixed:
            raise ValueError(
                f"RobotDef: its {label} are named once a Robot is made of it, "
                "whose layers find them by name. Rename them before making the "
                "Robot."
            )
        given = list(names) if isinstance(names, (list, tuple)) else None
        if (
            given is None
            or len(given) != len(old)
            or not all(isinstance(name, str) and name for name in given)
            or len(set(given)) != len(given)
        ):
            raise ValueError(
                f"RobotDef: {label} are {len(old)} different names, in the order "
                f"of {old}; got {names!r}."
            )
        self._config["names"] = {**self._config.get("names", {}), label: given}
        return given

    @property
    def name(self) -> str:
        return self._tree.robot_name

    @property
    def types(self) -> str:
        return self._tree.types

    @property
    def joints(self) -> list[str]:
        return list(self._tree.joints)

    @joints.setter
    def joints(self, names: list[str]) -> None:
        self._tree.joints = self._names("joints", names, self.joints)

    @property
    def bodies(self) -> list[list[str]]:
        return [list(links) for links in self._tree.bodies]

    @property
    def links(self) -> list[str]:
        return list(self._tree.frames)

    @links.setter
    def links(self, names: list[str]) -> None:
        tree = self._tree
        renamed = dict(zip(tree.frames, self._names("links", names, self.links)))
        tree.frames = {renamed[link]: frame for link, frame in tree.frames.items()}
        tree.bodies = [[renamed[link] for link in body] for body in tree.bodies]

    @property
    def ndof(self) -> int:
        return len(self._tree.joints)

    @property
    def rotation(self) -> np.ndarray:
        return self._tree.rotation.copy()

    @property
    def translation(self) -> np.ndarray:
        return self._tree.translation.copy()

    @property
    def mass(self) -> np.ndarray:
        return self._tree.mass.copy()

    @property
    def com(self) -> np.ndarray:
        return self._tree.com.copy()

    @property
    def inertia(self) -> np.ndarray:
        return self._tree.inertia.copy()

    @property
    def inertial_params(self) -> np.ndarray:
        return self._tree.inertial_params.copy()

    def __repr__(self) -> str:
        return (
            f"RobotDef(name={self.name!r}, types={self.types!r}, joints={self.joints})"
        )
