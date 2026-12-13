"""Rigid-body dynamics of fixed-base robots described by a URDF.

A :class:`Robot` reads the kinematic tree of a URDF and holds the dynamic
parameters of the bodies it moves as trainable :class:`Parameter` objects,
in a log-Cholesky form that keeps every body physical. The layers of this
module compute with them, in spatial algebra (Featherstone, *Rigid Body
Dynamics Algorithms*, 2008):

- :class:`ForwardDynamics`, the accelerations from the torques (ABA);
- :class:`InverseDynamics`, the torques from the accelerations (RNEA);
- :class:`Regressor`, the matrix of the inverse dynamics, linear in the
  standard parameters of the bodies;
- :class:`MassMatrix` (CRBA), :class:`BiasForce`, :class:`CoriolisTerm`,
  :class:`GravityTerm`, the terms of
  :math:`\\tau = M(q)\\ddot q + C(q, \\dot q)\\dot q + g(q)`;
- :class:`ForwardKinematics` and :class:`Jacobian` of a frame.

Every joint stream is laid out with the joints along its feature axis,
``D=(ndof,)``, in the order of :attr:`Robot.joints`; every sample of the
window and every step of the sequence is computed alone. Friction and joint
damping are not modelled.
"""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from typing import Any

import keras
import numpy as np

from nnodely.core.layer import Layer, _refuse_non_streams, _refuse_uncalled
from nnodely.core.stream import Stream
from nnodely.layers.parameter import Constant, Parameter
from nnodely.layers.partitions import Concatenate

_GRAVITY = (0.0, 0.0, -9.81)
# Index of the 3x3 inertia matrix in the vector (ixx, ixy, ixz, iyy, iyz, izz),
# the order of the attributes of a URDF <inertia>.
_INERTIA_INDEX = [0, 1, 2, 1, 3, 4, 2, 4, 5]
# _LEVI[j, i, k] is the Levi-Civita symbol e_ijk: tensordot(c, _LEVI, 1) is
# the matrix of the cross product c x.
_LEVI = np.zeros((3, 3, 3), dtype=np.float32)
for _i, _j, _k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
    _LEVI[_j, _i, _k], _LEVI[_k, _i, _j] = 1.0, -1.0

# The spatial inertia of a body is linear in its standard parameters
# pi = (m, m cx, m cy, m cz, ixx, ixy, ixz, iyy, iyz, izz), the inertia about
# the origin of the body frame: _STANDARD_BASIS[k] is that of pi = e_k.
_STANDARD_BASIS = np.zeros((10, 6, 6), dtype=np.float32)
_STANDARD_BASIS[0, 3:, 3:] = np.eye(3)
for _k in range(3):
    _STANDARD_BASIS[1 + _k, :3, 3:] = _LEVI[_k]
    _STANDARD_BASIS[1 + _k, 3:, :3] = -_LEVI[_k]
for _k, (_i, _j) in enumerate(((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))):
    _STANDARD_BASIS[4 + _k, _i, _j] = _STANDARD_BASIS[4 + _k, _j, _i] = 1.0


# ----------------------------------------------------------------------
# URDF
# ----------------------------------------------------------------------


def _floats(text: str | None, default) -> np.ndarray:
    return np.array(
        default if text is None else [float(v) for v in text.split()], dtype=np.float64
    )


def _rpy(rpy) -> np.ndarray:
    """The rotation of URDF roll, pitch, yaw: Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = (
        math.cos(r),
        math.sin(r),
        math.cos(p),
        math.sin(p),
        math.cos(y),
        math.sin(y),
    )
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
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


def _motion_transform(pose: np.ndarray) -> np.ndarray:
    """The 6x6 transform of motion vectors, angular part first, from the
    frame a ``pose`` is expressed in to the frame it places."""
    E, r = pose[:3, :3].T, pose[:3, 3]
    X = np.zeros((6, 6))
    X[:3, :3] = X[3:, 3:] = E
    X[3:, :3] = -E @ np.tensordot(r, _LEVI, axes=1)
    return X


class _Tree:
    """The kinematic tree of a URDF, reduced to the bodies that move.

    A body is a movable joint and the links its child carries, through fixed
    joints and through the movable joints not among the degrees of freedom,
    which stay at zero. The bodies are in depth-first order, every parent
    before its children; body ``-1`` is the root, which does not move.
    """

    def __init__(self, urdf: str, joints=None, root=None):
        xml = ET.fromstring(urdf)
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
            children.setdefault(_link_of(joint, "parent"), []).append(joint)
            child_links.add(_link_of(joint, "child"))
            if kind != "fixed":
                movable.append(joint.get("name"))

        roots = [name for name in links if name not in child_links]
        if root is None:
            if len(roots) != 1:
                raise ValueError(
                    f"Robot: the URDF has the root links {roots}, so it is not "
                    "one tree. Choose one with root=."
                )
            root = roots[0]
        elif root not in links:
            raise ValueError(
                f"Robot: root {root!r} is no link of the URDF {list(links)}."
            )
        self.root = root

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
        self.frames: dict[str, tuple[int, np.ndarray]] = {root: (-1, np.eye(4))}
        for joint in tree_joints:
            body, pose = self.frames[_link_of(joint, "parent")]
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
                self.frames[child] = (len(self.parent) - 1, np.eye(4))
            else:
                self.frames[child] = (body, placed)

        # The links of every body, by joint, and the pseudo-inertia of each
        # body in its frame: the sum of those of its links, moved into it.
        self.bodies: list[list[str]] = [[] for _ in joints]
        pseudo = np.zeros((len(joints), 4, 4))
        for name, (body, pose) in self.frames.items():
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
        # theta, and the values it stands for: mass, centre of mass in the
        # body frame, inertia about it in the axes of the body frame.
        self.theta = np.stack([_theta(J) for J in pseudo])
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

    def constants(self) -> dict:
        """The tensors the computation reads, made under the backend of the
        layer that reads them: for every body the transform from its parent
        to its joint frame at zero, E and r, its axis, the direction it
        slides along in its parent, the cross-product matrix of its axis and
        its square, its motion subspace S, angular part first."""
        tensor = keras.ops.convert_to_tensor
        skews = [np.tensordot(a, _LEVI, axes=1) for a in self.axis]
        return {
            "E": [tensor(p[:3, :3].T, "float32") for p in self.tree],
            "r": [tensor(p[:3, 3], "float32") for p in self.tree],
            "axis": [tensor(a, "float32") for a in self.axis],
            "slide": [
                tensor(p[:3, :3] @ a, "float32") for p, a in zip(self.tree, self.axis)
            ],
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
            "levi": tensor(_LEVI),
            "basis": tensor(_STANDARD_BASIS),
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


def _theta(J: np.ndarray) -> np.ndarray:
    """The log-Cholesky parameters of the pseudo-inertia J (Rucker and
    Wensing, 2022): J = U U^T, with U = e^alpha [[e^d1, s12, s13, t1],
    [0, e^d2, s23, t2], [0, 0, e^d3, t3], [0, 0, 0, 1]], laid out
    (alpha, d1, d2, d3, s12, s23, s13, t1, t2, t3)."""
    flip = np.eye(4)[::-1]
    # The Cholesky factor of J reversed is upper triangular.
    U = flip @ np.linalg.cholesky(flip @ J @ flip) @ flip
    V = U / U[3, 3]
    return np.array(
        [
            np.log(U[3, 3]),
            *np.log(np.diag(V)[:3]),
            V[0, 1],
            V[1, 2],
            V[0, 2],
            *V[:3, 3],
        ]
    )


# ----------------------------------------------------------------------
# Spatial algebra on tensors laid out (..., 6), angular part first
# ----------------------------------------------------------------------


def _mv(A, x):
    """A @ x for matrices (..., n, n) and vectors (..., n), broadcast."""
    return keras.ops.squeeze(keras.ops.matmul(A, keras.ops.expand_dims(x, -1)), -1)


def _T(A):
    return keras.ops.swapaxes(A, -1, -2)


def _split(x):
    return x[..., :3], x[..., 3:]


def _cross(a, b):
    """a x b along the last axis, broadcast. Torch crosses only vectors of
    one rank, and without an axis along the first of size 3, which may be
    the batch."""
    return keras.ops.cross(
        a + keras.ops.zeros_like(b), b + keras.ops.zeros_like(a), axis=-1
    )


def _xm(E, r, m):
    """X m: a motion vector from the parent frame to the child one."""
    w, v = _split(m)
    return keras.ops.concatenate([_mv(E, w), _mv(E, v - _cross(r, w))], axis=-1)


def _xf(E, r, f):
    """X^T f: a force from the child frame to the parent one."""
    n, fl = _split(f)
    fl = _mv(_T(E), fl)
    return keras.ops.concatenate([_mv(_T(E), n) + _cross(r, fl), fl], -1)


def _x6(k, E, r):
    """The 6x6 matrix of the motion transform (E, r)."""
    rx = keras.ops.tensordot(r, k["levi"], axes=1)
    zero = keras.ops.zeros_like(E)
    return keras.ops.concatenate(
        [
            keras.ops.concatenate([E, zero], -1),
            keras.ops.concatenate([-keras.ops.matmul(E, rx), E], -1),
        ],
        -2,
    )


def _crm(v, m):
    """v x m, the cross product of motion vectors."""
    w, vl = _split(v)
    mw, ml = _split(m)
    cross = _cross
    return keras.ops.concatenate([cross(w, mw), cross(w, ml) + cross(vl, mw)], -1)


def _crf(v, f):
    """v x* f, the cross product of a motion and a force vector."""
    w, vl = _split(v)
    n, fl = _split(f)
    cross = _cross
    return keras.ops.concatenate([cross(w, n) + cross(vl, fl), cross(w, fl)], -1)


def _dot(S, x):
    return keras.ops.sum(x * S, axis=-1)


def _lift(x):
    """A scalar per sample (...,) as (..., 1, 1), to scale matrices."""
    return keras.ops.expand_dims(keras.ops.expand_dims(x, -1), -1)


def _body_values(alpha, shape):
    """The mass (..., n) and the inertia about the centre of mass
    (..., n, 3, 3) of the bodies of log-Cholesky parameters ``alpha``
    (..., n) and ``shape`` (..., n, 6), laid out (d1, d2, d3, s12, s23, s13)."""
    ops = keras.ops
    mass = ops.exp(2.0 * alpha)
    e = ops.exp(shape[..., :3])
    zero = ops.zeros_like(alpha)
    L = ops.stack(
        [
            ops.stack([e[..., 0], shape[..., 3], shape[..., 5]], -1),
            ops.stack([zero, e[..., 1], shape[..., 4]], -1),
            ops.stack([zero, zero, e[..., 2]], -1),
        ],
        -2,
    )
    sigma = _lift(mass) * ops.matmul(L, _T(L))
    eye = ops.eye(3, dtype=sigma.dtype)
    trace = ops.sum(sigma * eye, axis=(-2, -1))
    return mass, _lift(trace) * eye - sigma


def _inertial_params(alpha, shape, com):
    """The inertial parameters (..., n, 10) of the bodies of log-Cholesky
    parameters: the mass, its first moment and the inertia about the body
    origin, laid out as the columns of the regressor."""
    ops = keras.ops
    mass, inertia = _body_values(alpha, shape)
    m = ops.expand_dims(mass, -1)
    eye = ops.eye(3, dtype=inertia.dtype)
    shift = _lift(ops.sum(com * com, axis=-1)) * eye - ops.expand_dims(
        com, -1
    ) * ops.expand_dims(com, -2)
    origin = inertia + ops.expand_dims(m, -1) * shift
    entries = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    return ops.concatenate(
        [m, m * com, ops.stack([origin[..., i, j] for i, j in entries], -1)], -1
    )


def _spatial_inertias(tree: _Tree, alpha, shape, com) -> list:
    """The 6x6 spatial inertia of every body in its frame, in the order of
    the bodies, from the parameters of the joints."""
    ops, k = keras.ops, tree.k
    mass, inertia = _body_values(ops.reshape(alpha, (-1,)), shape)
    m = ops.reshape(mass, (-1, 1, 1))
    cx = ops.tensordot(com, k["levi"], axes=1)
    m_cx = m * cx
    spatial = ops.concatenate(
        [
            ops.concatenate([inertia - ops.matmul(m_cx, cx), m_cx], -1),
            ops.concatenate([-m_cx, m * k["eye"]], -1),
        ],
        -2,
    )
    return [spatial[d] for d in tree.dof]


def _joint_transforms(tree: _Tree, q) -> list[tuple[Any, Any]]:
    """The transform (E, r) from the parent body to every body at ``q``,
    each with the leading axes of ``q``."""
    ops, k = keras.ops, tree.k
    transforms = []
    for b in range(len(tree.parent)):
        qb = q[..., tree.dof[b]]
        if tree.revolute[b]:
            # Rodrigues: the joint rotation, whose transpose turns the parent
            # coordinates into the child ones.
            s, c = _lift(ops.sin(qb)), _lift(ops.cos(qb))
            R = k["eye"] + s * k["K"][b] + (1.0 - c) * k["K2"][b]
            E = ops.matmul(_T(R), k["E"][b])
            r = k["r"][b] + ops.expand_dims(qb * 0.0, -1)
        else:
            E = k["E"][b] + _lift(qb * 0.0)
            r = k["r"][b] + ops.expand_dims(qb, -1) * k["slide"][b]
        transforms.append((E, r))
    return transforms


def _by_dof(tree: _Tree, values: list, zero):
    """The values of the bodies stacked along the last axis by joint."""
    ordered = [zero] * len(values)
    for b, value in enumerate(values):
        ordered[tree.dof[b]] = value + zero
    return keras.ops.stack(ordered, axis=-1)


def _motions(tree: _Tree, base, q, qd, qdd):
    """The joint transforms and the velocity and acceleration of every body
    at ``q``, ``qd``, ``qdd``, with the root accelerating as ``base``,
    minus the gravity (None for no gravity)."""
    S, X = tree.k["S"], _joint_transforms(tree, q)
    v, a = [], []
    for b, p in enumerate(tree.parent):
        E, r = X[b]
        vJ = S[b] * qd[..., tree.dof[b], None]
        aJ = S[b] * qdd[..., tree.dof[b], None]
        if p < 0:
            v.append(vJ)
            a.append(aJ if base is None else _xm(E, r, base) + aJ)
        else:
            v.append(_xm(E, r, v[p]) + vJ)
            a.append(_xm(E, r, a[p]) + aJ + _crm(v[b], vJ))
    return X, v, a


def _rnea(tree: _Tree, base, bodies, q, qd, qdd):
    """The torques of the accelerations ``qdd`` at ``q``, ``qd``, with the
    root accelerating as ``base``, minus the gravity (None for no gravity)."""
    S = tree.k["S"]
    X, v, a = _motions(tree, base, q, qd, qdd)
    f = [
        _mv(bodies[b], a[b]) + _crf(v[b], _mv(bodies[b], v[b]))
        for b in range(len(tree.parent))
    ]
    tau: list = [None] * len(f)
    for b in reversed(range(len(f))):
        tau[b] = _dot(S[b], f[b])
        p = tree.parent[b]
        if p >= 0:
            f[p] = f[p] + _xf(*X[b], f[b])
    return _by_dof(tree, tau, keras.ops.zeros_like(q[..., 0]))


def _regressor(tree: _Tree, base, q, qd, qdd):
    """The matrix Y of ``tau = Y pi`` at ``q``, ``qd``, ``qdd``,
    (..., ndof, 10 ndof): column ``10 j + k`` is the torque of the ``k``-th
    standard parameter of the body of joint ``j``, alone at one."""
    ops = keras.ops
    S, n = tree.k["S"], len(tree.parent)
    X, v, a = _motions(tree, base, q, qd, qdd)
    basis = tree.k["basis"]
    zero = ops.zeros_like(q[..., :1]) * ops.zeros((10,))
    blocks = [[zero] * n for _ in range(n)]
    for b in range(n):
        # The force of body b for every standard parameter: (..., 10, 6).
        vb, ab = ops.expand_dims(v[b], -2), ops.expand_dims(a[b], -2)
        F = _mv(basis, ab) + _crf(vb, _mv(basis, vb))
        blocks[tree.dof[b]][tree.dof[b]] = _dot(S[b], F) + zero
        j = b
        while tree.parent[j] >= 0:
            E, r = X[j]
            F = _xf(ops.expand_dims(E, -3), ops.expand_dims(r, -2), F)
            j = tree.parent[j]
            blocks[tree.dof[j]][tree.dof[b]] = _dot(S[j], F) + zero
    return ops.stack([ops.concatenate(row, -1) for row in blocks], -2)


def _crba(tree: _Tree, bodies, q):
    """The joint-space mass matrix at ``q``, (..., ndof, ndof)."""
    S, X = tree.k["S"], _joint_transforms(tree, q)
    zero = keras.ops.zeros_like(q[..., 0])
    Ic = [bodies[b] for b in range(len(tree.parent))]
    for b in reversed(range(len(Ic))):
        p = tree.parent[b]
        if p >= 0:
            X6 = _x6(tree.k, *X[b])
            Ic[p] = Ic[p] + keras.ops.matmul(_T(X6), keras.ops.matmul(Ic[b], X6))
    n = len(Ic)
    M = [[zero] * n for _ in range(n)]
    for b in range(n):
        F = _mv(Ic[b], S[b])
        i = tree.dof[b]
        M[i][i] = _dot(S[b], F) + zero
        j = b
        while tree.parent[j] >= 0:
            F = _xf(*X[j], F)
            j = tree.parent[j]
            M[i][tree.dof[j]] = M[tree.dof[j]][i] = _dot(S[j], F) + zero
    return keras.ops.stack([keras.ops.stack(row, -1) for row in M], -2)


def _aba(tree: _Tree, base, bodies, q, qd, tau):
    """The accelerations the torques ``tau`` give at ``q``, ``qd``, with the
    root accelerating as ``base``, minus the gravity."""
    ops = keras.ops
    S, X = tree.k["S"], _joint_transforms(tree, q)
    n = len(tree.parent)
    v, c, IA, pA = [], [], [], []
    for b, p in enumerate(tree.parent):
        vJ = S[b] * qd[..., tree.dof[b], None]
        v.append(vJ if p < 0 else _xm(*X[b], v[p]) + vJ)
        c.append(_crm(v[b], vJ))
        IA.append(bodies[b])
        pA.append(_crf(v[b], _mv(bodies[b], v[b])))
    U: list = [None] * n
    d: list = [None] * n
    u: list = [None] * n
    for b in reversed(range(n)):
        U[b] = _mv(IA[b], S[b])
        d[b] = _dot(S[b], U[b])
        u[b] = tau[..., tree.dof[b]] - _dot(S[b], pA[b])
        p = tree.parent[b]
        if p >= 0:
            Ub = U[b]
            Ia = IA[b] - ops.expand_dims(Ub, -1) * ops.expand_dims(Ub, -2) / _lift(d[b])
            pa = pA[b] + _mv(Ia, c[b]) + Ub * ops.expand_dims(u[b] / d[b], -1)
            X6 = _x6(tree.k, *X[b])
            IA[p] = IA[p] + ops.matmul(_T(X6), ops.matmul(Ia, X6))
            pA[p] = pA[p] + _xf(*X[b], pa)
    a: list = [None] * n
    qdd: list = [None] * n
    for b, p in enumerate(tree.parent):
        a[b] = _xm(*X[b], base if p < 0 else a[p]) + c[b]
        qdd[b] = (u[b] - _dot(U[b], a[b])) / d[b]
        a[b] = a[b] + S[b] * ops.expand_dims(qdd[b], -1)
    return _by_dof(tree, qdd, ops.zeros_like(q[..., 0]))


def _poses(tree: _Tree, q):
    """The rotation and the position of every body in the root frame."""
    poses: list = []
    for b, (E, r) in enumerate(_joint_transforms(tree, q)):
        p = tree.parent[b]
        if p < 0:
            poses.append((_T(E), r))
        else:
            R, o = poses[p]
            poses.append((keras.ops.matmul(R, _T(E)), o + _mv(R, r)))
    return poses


def _frame_pose(tree: _Tree, poses, frame: str, zero):
    """The rotation and the position of the link ``frame`` in the root
    frame, with the leading axes of ``zero``."""
    body, pose = tree.frames[frame]
    R_l = keras.ops.convert_to_tensor(pose[:3, :3], "float32")
    p_l = keras.ops.convert_to_tensor(pose[:3, 3], "float32")
    if body < 0:
        return R_l + _lift(zero), p_l + keras.ops.expand_dims(zero, -1)
    R, o = poses[body]
    return keras.ops.matmul(R, R_l), o + _mv(R, p_l)


# ----------------------------------------------------------------------
# Robot
# ----------------------------------------------------------------------


class Robot:
    r"""A fixed-base robot read from a URDF, whose bodies have trainable
    dynamic parameters.

    Syntax
    ------
    ``Robot.from_urdf(path)``
        Reads the URDF file at ``path``.
    ``Robot.from_urdf(text)``
        Reads the URDF given as XML text.
    ``Robot.from_urdf(path, joints=[...])``
        Keeps only the listed joints as degrees of freedom, in that order;
        the other movable joints stay at zero.

    The root link is fixed in the world, with the gravity along ``gravity``
    in its frame. Every degree of freedom moves one body: the child link of
    its joint, with the links fixed to it, and those moved only by joints
    that are not degrees of freedom. The dynamic parameters are those of the
    bodies, one row per joint in the order of :attr:`joints`, shared by every
    layer built on the robot, so that :class:`ForwardDynamics` and
    :class:`InverseDynamics` of one robot train the same values.

    The parameters of a body are its log-Cholesky parameters
    :math:`\theta = (\alpha, d_1, d_2, d_3, s_{12}, s_{23}, s_{13}, t_1,
    t_2, t_3)` (Rucker and Wensing, 2022). Its pseudo-inertia is
    :math:`J = U U^T`, with
    :math:`U = e^\alpha [[e^{d_1}, s_{12}, s_{13}, t_1], [0, e^{d_2},
    s_{23}, t_2], [0, 0, e^{d_3}, t_3], [0, 0, 0, 1]]`: its mass is
    :math:`e^{2\alpha}`, its centre of mass :math:`t`. Every value of
    :math:`\theta` is a physical body, of positive mass and of an inertia
    that meets the triangle inequality, so training keeps every mass matrix
    positive definite. They are three Parameters:

    - ``<name>_alpha``, :math:`\alpha`, ``D=(ndof, 1)``;
    - ``<name>_shape``, the distribution of the mass,
      :math:`(d_1, d_2, d_3, s_{12}, s_{23}, s_{13})`, ``D=(ndof, 6)``;
    - ``<name>_com``, the centre of mass :math:`t`, ``D=(ndof, 3)``.

    Freeze one of them to train the others.

    Parameters
    ----------
    urdf : str
        The URDF text.
    joints : list of str, optional
        The degrees of freedom, in the order of the joint streams. The
        default is every movable joint, parents first, in the order of the
        URDF.
    root : str, optional
        The root link. The default is the one link no joint moves.
    gravity : tuple of float, default (0.0, 0.0, -9.81)
        The gravity acceleration in the frame of the root link.
    name : str, optional
        The prefix of the names of the Parameters. The default is the name
        of the robot in the URDF.
    alpha, shape, com : Parameter, optional
        Parameters to use instead of those the robot makes from the URDF,
        of the shapes listed above.

    Attributes
    ----------
    joints : list of str
        The degrees of freedom, in the order of the feature axis of the
        joint streams and of the rows of the parameters.
    bodies : list of list of str
        The links of the body of every joint, the child of the joint first.
    ndof : int
        The number of degrees of freedom.
    params : Stream
        :math:`\theta` of every body, ``D=(ndof, 10)``.
    mass : Stream
        The mass of every body, ``D=(ndof,)``.
    com : Parameter
        The centre of mass of every body in its frame, the frame of the
        child link of its joint, ``D=(ndof, 3)``.
    inertia : Stream
        The inertia of every body about its centre of mass, in the axes of
        its frame, ``D=(ndof, 6)``, each row ``(ixx, ixy, ixz, iyy, iyz,
        izz)`` as in a URDF.
    inertial_params : Stream
        The inertial parameters :math:`\pi` of every body, ``D=(ndof, 10)``,
        each row :math:`(m, m c_x, m c_y, m c_z, I_{xx}, I_{xy}, I_{xz},
        I_{yy}, I_{yz}, I_{zz})`: the mass, its first moment and the inertia
        about the origin of the body frame. The dynamics are linear in them,
        :math:`\tau = Y \pi` (see :class:`Regressor`).
    urdf_params, urdf_mass, urdf_com, urdf_inertia, urdf_inertial_params : Constant
        The same values as the URDF gives them, which training does not
        change: targets to keep the trained ones close to, as in
        ``model.minimize("prior", source=robot.params,
        target=robot.urdf_params)``.

    Raises
    ------
    ValueError
        If a link of a body has a mass and an inertia no rigid body has, or
        a body has no mass.

    Examples
    --------
    >>> from nnodely.layers.robotics import Robot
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
    >>> robot = Robot.from_urdf(urdf)
    >>> robot.joints, robot.bodies, robot.ndof
    (['hinge'], [['arm', 'tip']], 1)
    >>> robot.params.shape.dim, robot.mass.shape.dim, robot.com.name
    ((1, 10), (1,), 'pendulum_com')
    >>> robot.urdf_mass.value
    array([2.], dtype=float32)

    .. versionadded:: 2.1
    """

    def __init__(
        self,
        urdf: str,
        joints: list[str] | None = None,
        root: str | None = None,
        gravity: tuple[float, float, float] = _GRAVITY,
        name: str | None = None,
        alpha: Parameter | None = None,
        shape: Parameter | None = None,
        com: Parameter | None = None,
    ):
        self.urdf = urdf
        self._tree = _Tree(urdf, joints, root)
        self.gravity = np.asarray(gravity, dtype=np.float32)
        if self.gravity.shape != (3,):
            raise ValueError(
                f"Robot: gravity is the acceleration vector (x, y, z) in the root "
                f"frame, got {gravity!r}."
            )
        self.name = self._tree.robot_name if name is None else name
        self._parameters = {"alpha": alpha, "shape": shape, "com": com}
        # The streams and Constants made from them, each made once.
        self._made: dict[str, Any] = {}

    @classmethod
    def from_urdf(cls, source: str | os.PathLike, **kwargs) -> Robot:
        """The robot of the URDF file at ``source``, or of the URDF text
        ``source``; ``kwargs`` are those of the constructor."""
        text = str(source)
        if not text.lstrip().startswith("<"):
            with open(source, encoding="utf-8") as file:
                text = file.read()
        return cls(text, **kwargs)

    @property
    def joints(self) -> list[str]:
        return list(self._tree.joints)

    @property
    def bodies(self) -> list[list[str]]:
        return [list(links) for links in self._tree.bodies]

    @property
    def ndof(self) -> int:
        return len(self._tree.joints)

    def _parameter(self, label: str) -> Parameter:
        """The Parameter ``label`` of the bodies. Made the first time it is
        read, so that a robot rebuilt from the config of a saved layer, which
        reads its weights from the file, makes none."""
        if self._parameters[label] is None:
            theta = self._tree.theta
            value = {"alpha": theta[:, :1], "shape": theta[:, 1:7], "com": theta[:, 7:]}
            self._parameters[label] = Parameter(
                f"{self.name}_{label}", value=value[label]
            )
        return self._parameters[label]  # type: ignore[return-value]

    def _once(self, key: str, make):
        if key not in self._made:
            self._made[key] = make()
        return self._made[key]

    @property
    def com(self) -> Parameter:
        return self._parameter("com")

    @property
    def params(self) -> Stream:
        return self._once(
            "params",
            lambda: Concatenate(axis=1, name=f"{self.name}_params")(
                [self._parameter("alpha"), self._parameter("shape"), self.com]
            ),
        )

    @property
    def mass(self) -> Stream:
        return self._once(
            "mass",
            lambda: _BodyMass(name=f"{self.name}_mass")(
                [self._parameter("alpha"), self._parameter("shape")]
            ),
        )

    @property
    def inertia(self) -> Stream:
        return self._once(
            "inertia",
            lambda: _BodyInertia(name=f"{self.name}_inertia")(
                [self._parameter("alpha"), self._parameter("shape")]
            ),
        )

    @property
    def inertial_params(self) -> Stream:
        return self._once(
            "inertial_params",
            lambda: _BodyInertialParams(name=f"{self.name}_inertial_params")(
                [self._parameter("alpha"), self._parameter("shape"), self.com]
            ),
        )

    def _urdf_constant(self, label: str, value) -> Constant:
        return self._once(
            f"urdf_{label}",
            lambda: Constant(f"{self.name}_urdf_{label}", value=value),
        )

    @property
    def urdf_params(self) -> Constant:
        return self._urdf_constant("params", self._tree.theta)

    @property
    def urdf_mass(self) -> Constant:
        return self._urdf_constant("mass", self._tree.mass)

    @property
    def urdf_com(self) -> Constant:
        return self._urdf_constant("com", self._tree.com)

    @property
    def urdf_inertia(self) -> Constant:
        return self._urdf_constant("inertia", self._tree.inertia)

    @property
    def urdf_inertial_params(self) -> Constant:
        return self._urdf_constant("inertial_params", self._tree.inertial_params)

    def get_config(self) -> dict:
        return {
            "urdf": self.urdf,
            "joints": self.joints,
            "root": self._tree.root,
            "gravity": self.gravity.tolist(),
            "name": self.name,
        }

    def __repr__(self) -> str:
        return f"Robot(name={self.name!r}, joints={self.joints})"


# ----------------------------------------------------------------------
# Keras layers
# ----------------------------------------------------------------------


class _RobotImpl(keras.layers.Layer):
    """A computation on the tree of a robot. It owns no weight: the dynamic
    parameters, when it reads them, follow the joint streams, mass, com and
    inertia, read whole."""

    _streams = 1

    def __init__(self, robot: dict, frame: str | None = None, name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.robot = dict(robot)
        self.frame = frame
        built = Robot(**self.robot)
        self.tree = built._tree
        self.tree.k = self.tree.constants()
        # The root accelerates upwards: the gravity of every body.
        self.base = keras.ops.convert_to_tensor(
            np.concatenate([np.zeros(3), -built.gravity]), "float32"
        )

    def get_config(self):
        config = super().get_config()
        config.update({"robot": self.robot, "frame": self.frame})
        return config

    def call(self, inputs):
        inputs = list(inputs) if isinstance(inputs, (list, tuple)) else [inputs]
        streams = inputs[: self._streams]
        weights = inputs[self._streams :]
        inertias = (
            _spatial_inertias(self.tree, *(w[0] for w in weights)) if weights else None
        )
        return self.compute(inertias, streams)

    def compute(self, bodies, streams: list):
        """The result from the spatial inertias of the bodies, None for a
        layer that reads none, and the joint streams."""
        raise NotImplementedError


@keras.saving.register_keras_serializable(package="nnodely")
class ForwardDynamicsImpl(_RobotImpl):
    _streams = 3

    def compute(self, bodies, streams):
        return _aba(self.tree, self.base, bodies, *streams)


@keras.saving.register_keras_serializable(package="nnodely")
class InverseDynamicsImpl(_RobotImpl):
    _streams = 3

    def compute(self, bodies, streams):
        return _rnea(self.tree, self.base, bodies, *streams)


@keras.saving.register_keras_serializable(package="nnodely")
class RegressorImpl(_RobotImpl):
    _streams = 3

    def compute(self, bodies, streams):
        return _regressor(self.tree, self.base, *streams)


@keras.saving.register_keras_serializable(package="nnodely")
class MassMatrixImpl(_RobotImpl):
    def compute(self, bodies, streams):
        return _crba(self.tree, bodies, streams[0])


@keras.saving.register_keras_serializable(package="nnodely")
class BiasForceImpl(_RobotImpl):
    _streams = 2

    def compute(self, bodies, streams):
        q, qd = streams
        return _rnea(self.tree, self.base, bodies, q, qd, keras.ops.zeros_like(q))


@keras.saving.register_keras_serializable(package="nnodely")
class CoriolisTermImpl(_RobotImpl):
    _streams = 2

    def compute(self, bodies, streams):
        q, qd = streams
        return _rnea(self.tree, None, bodies, q, qd, keras.ops.zeros_like(q))


@keras.saving.register_keras_serializable(package="nnodely")
class GravityTermImpl(_RobotImpl):
    def compute(self, bodies, streams):
        zero = keras.ops.zeros_like(streams[0])
        return _rnea(self.tree, self.base, bodies, streams[0], zero, zero)


@keras.saving.register_keras_serializable(package="nnodely")
class ForwardKinematicsImpl(_RobotImpl):
    def compute(self, bodies, streams):
        q = streams[0]
        zero = keras.ops.zeros_like(q[..., 0])
        R, p = _frame_pose(self.tree, _poses(self.tree, q), self.frame, zero)  # type: ignore[arg-type]
        last = keras.ops.stack([zero, zero, zero, zero + 1.0], -1)
        top = keras.ops.concatenate([R, keras.ops.expand_dims(p, -1)], -1)
        return keras.ops.concatenate([top, keras.ops.expand_dims(last, -2)], -2)


@keras.saving.register_keras_serializable(package="nnodely")
class JacobianImpl(_RobotImpl):
    def compute(self, bodies, streams):
        q, tree = streams[0], self.tree
        zero = keras.ops.zeros_like(q[..., 0])
        poses = _poses(tree, q)
        _, p_frame = _frame_pose(tree, poses, self.frame, zero)  # type: ignore[arg-type]
        columns = [keras.ops.stack([zero] * 6, -1)] * len(tree.parent)
        body = tree.frames[self.frame][0]  # type: ignore[index]
        while body >= 0:
            R, o = poses[body]
            z = _mv(R, tree.k["axis"][body])
            if tree.revolute[body]:
                linear, angular = _cross(z, p_frame - o), z
            else:
                linear, angular = z, keras.ops.zeros_like(z)
            columns[tree.dof[body]] = keras.ops.concatenate([linear, angular], -1)
            body = tree.parent[body]
        return keras.ops.stack(columns, axis=-1)


@keras.saving.register_keras_serializable(package="nnodely")
class BodyMassImpl(keras.layers.Layer):
    """The masses of the bodies from their parameters alpha and shape."""

    def call(self, inputs):
        alpha, shape = inputs
        return _body_values(alpha[..., 0], shape)[0]


@keras.saving.register_keras_serializable(package="nnodely")
class BodyInertiaImpl(keras.layers.Layer):
    """The inertias of the bodies about their centres of mass from their
    parameters alpha and shape, laid out (ixx, ixy, ixz, iyy, iyz, izz)."""

    def call(self, inputs):
        alpha, shape = inputs
        inertia = _body_values(alpha[..., 0], shape)[1]
        entries = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
        return keras.ops.stack([inertia[..., i, j] for i, j in entries], -1)


@keras.saving.register_keras_serializable(package="nnodely")
class BodyInertialParamsImpl(keras.layers.Layer):
    """The inertial parameters of the bodies from their parameters alpha,
    shape and com."""

    def call(self, inputs):
        alpha, shape, com = inputs
        return _inertial_params(alpha[..., 0], shape, com)


# ----------------------------------------------------------------------
# nnodely layers
# ----------------------------------------------------------------------


class _RobotLayer(Layer):
    """A layer computing on the tree of a robot, called on its joint streams,
    each ``D=(ndof,)`` and all of one shape."""

    _streams: tuple[str, ...] = ("q",)
    _impl: type[_RobotImpl]

    def __init__(self, robot: Robot | dict, name: str | None = None, **settings):
        self._robot = robot if isinstance(robot, Robot) else Robot(**robot)
        super().__init__(name, robot=self._robot, **settings)

    def __call__(self, inputs):  # type: ignore[override]
        kind = type(self).__name__
        if isinstance(inputs, dict):
            if set(inputs) != set(self._streams):
                raise ValueError(
                    f"{self.name}: {kind} is called on the streams named "
                    f"{list(self._streams)}, got {list(inputs)}. Give each of "
                    "them once."
                )
            inputs = [inputs[label] for label in self._streams]
        inputs = list(inputs) if isinstance(inputs, (list, tuple)) else [inputs]
        _refuse_non_streams(self, inputs)
        _refuse_uncalled(inputs)
        if len(inputs) != len(self._streams):
            raise ValueError(
                f"{self.name}: {kind} is called on the streams "
                f"[{', '.join(self._streams)}], got {len(inputs)}."
            )
        ndof = self._robot.ndof
        for label, stream in zip(self._streams, inputs):
            if tuple(stream.dim) != (ndof,):
                raise ValueError(
                    f"{self.name}: {kind} reads {label} with one feature per joint "
                    f"of {self._robot.name!r}, D=({ndof},), and {stream.name!r} "
                    f"has D={tuple(stream.dim)}. Declare it with dim={ndof}."
                )
            if (stream.seq, stream.tw) != (inputs[0].seq, inputs[0].tw):
                raise ValueError(
                    f"{self.name}: {kind} reads streams of one shape, and "
                    f"{stream.name!r} is {stream.shape} where {inputs[0].name!r} is "
                    f"{inputs[0].shape}. Give them the same window and sequence."
                )
        weights = self._obtain_weights(inputs[0]) if self._weight_labels else []
        return self._apply([*inputs, *weights])

    @classmethod
    def from_config(cls, config: dict, preds=None):
        layer = cls(**config)
        if not preds:
            return layer
        count = len(cls._streams)
        for label, weight in zip(cls._weight_labels, preds[count:]):
            layer._weight_settings[label] = weight
        return layer(preds[:count])

    def get_config(self):
        config = super().get_config()
        config["robot"] = self._robot.get_config()
        return config

    def _out_dim(self) -> tuple[int, ...]:
        return (self._robot.ndof,)

    def output_shape(self, *inputs):
        return inputs[0].shape.replace(dim=self._out_dim())

    def build_layer(self):
        return self._impl(
            robot=self._robot.get_config(),
            frame=self._properties.get("frame"),
            name=self.name,
        )


class _DynamicsLayer(_RobotLayer):
    """A robot layer computing with the dynamic parameters of the bodies."""

    _weight_labels = ("alpha", "shape", "com")
    # Read only before the weights are made: the robot gives them.
    _weight_defaults = {"alpha": "zeros", "shape": "zeros", "com": "zeros"}

    def __init__(
        self,
        robot: Robot | dict,
        alpha: Parameter | bool | None = None,
        shape: Parameter | bool | None = None,
        com: Parameter | bool | None = None,
        name: str | None = None,
    ):
        robot = robot if isinstance(robot, Robot) else Robot(**robot)
        given = {"alpha": alpha, "shape": shape, "com": com}
        # None takes the Parameter of the robot; True, as a saved layer is
        # rebuilt, a weight its predecessors give.
        weights = {
            label: robot._parameter(label) if value is None else value
            for label, value in given.items()
        }
        super().__init__(robot, name, alpha=alpha, shape=shape, com=com)
        self._weight_settings = weights

    def _weight_shapes(self, x):
        n = self._robot.ndof
        return (n, 1), (n, 6), (n, 3)


class ForwardDynamics(_DynamicsLayer):
    r"""The joint accelerations the torques give, by the articulated-body
    algorithm: :math:`\ddot q = M(q)^{-1}(\tau - C(q, \dot q)\dot q - g(q))`.

    Syntax
    ------
    ``ForwardDynamics(robot)([q, qd, tau])``
        The accelerations of ``robot`` at the positions ``q`` and the
        velocities ``qd``, under the joint torques ``tau``.
    ``ForwardDynamics(robot)({"q": q, "qd": qd, "tau": tau})``
        The same, the streams given by name.

    Parameters
    ----------
    robot : Robot
        The robot, whose Parameters the layer computes with.
    alpha, shape, com : Parameter, optional
        Parameters to compute with instead of those of the robot.
    name : str, optional
        The name of the layer.

    Returns
    -------
    Stream
        The accelerations, of the shape of ``q``.

    .. versionadded:: 2.1
    """

    _streams = ("q", "qd", "tau")
    _impl = ForwardDynamicsImpl


class InverseDynamics(_DynamicsLayer):
    r"""The joint torques that give the accelerations, by the recursive
    Newton-Euler algorithm:
    :math:`\tau = M(q)\ddot q + C(q, \dot q)\dot q + g(q)`.

    Syntax
    ------
    ``InverseDynamics(robot)([q, qd, qdd])``
        The torques of ``robot`` at ``q``, ``qd`` for the accelerations
        ``qdd``.
    ``InverseDynamics(robot)({"q": q, "qd": qd, "qdd": qdd})``
        The same, the streams given by name.

    Parameters
    ----------
    robot : Robot
        The robot, whose Parameters the layer computes with.
    alpha, shape, com : Parameter, optional
        Parameters to compute with instead of those of the robot.
    name : str, optional
        The name of the layer.

    Returns
    -------
    Stream
        The torques, of the shape of ``q``.

    .. versionadded:: 2.1
    """

    _streams = ("q", "qd", "qdd")
    _impl = InverseDynamicsImpl


class Regressor(_RobotLayer):
    r"""The regressor of the inverse dynamics: the matrix :math:`Y` of
    :math:`\tau = Y(q, \dot q, \ddot q)\,\pi`, linear in the standard
    parameters :math:`\pi` of the bodies.

    Every body has ten standard parameters, in its joint frame:
    :math:`(m, m c_x, m c_y, m c_z, I_{xx}, I_{xy}, I_{xz}, I_{yy}, I_{yz},
    I_{zz})`, the mass, the first moment of mass and the inertia about the
    origin of the frame, :math:`I_o = I_c + m (\lVert c\rVert^2 1 - c c^T)`:
    those of the robot are :attr:`Robot.inertial_params`.
    The columns of :math:`Y` are those of the bodies in the order of
    :attr:`Robot.joints`: column :math:`10 j + k` holds the torques of the
    :math:`k`-th parameter of the body of joint :math:`j`. The gravity of
    the robot is in :math:`Y`. The layer reads no parameter, so it does not
    change in training.

    Syntax
    ------
    ``Regressor(robot)([q, qd, qdd])``
        The regressor of ``robot`` at ``q``, ``qd`` and ``qdd``:
        ``D=(ndof, 10 ndof)``.
    ``Regressor(robot)({"q": q, "qd": qd, "qdd": qdd})``
        The same, the streams given by name.

    Parameters
    ----------
    robot : Robot
        The robot, whose kinematic tree and gravity the layer computes with.
    name : str, optional
        The name of the layer.

    Returns
    -------
    Stream
        The regressor, of the window and sequence of ``q``.

    .. versionadded:: 2.1
    """

    _streams = ("q", "qd", "qdd")
    _impl = RegressorImpl

    def _out_dim(self):
        return (self._robot.ndof, 10 * self._robot.ndof)


class MassMatrix(_DynamicsLayer):
    r"""The joint-space mass matrix :math:`M(q)`, by the composite-rigid-body
    algorithm.

    Syntax
    ------
    ``MassMatrix(robot)(q)``
        The mass matrix of ``robot`` at ``q``: ``D=(ndof, ndof)``.

    .. versionadded:: 2.1
    """

    _impl = MassMatrixImpl

    def _out_dim(self):
        return (self._robot.ndof, self._robot.ndof)


class BiasForce(_DynamicsLayer):
    r"""The joint torques at rest acceleration,
    :math:`C(q, \dot q)\dot q + g(q)`.

    Syntax
    ------
    ``BiasForce(robot)([q, qd])``

    .. versionadded:: 2.1
    """

    _streams = ("q", "qd")
    _impl = BiasForceImpl


class CoriolisTerm(_DynamicsLayer):
    r"""The Coriolis and centrifugal torques, :math:`C(q, \dot q)\dot q`.

    Syntax
    ------
    ``CoriolisTerm(robot)([q, qd])``

    .. versionadded:: 2.1
    """

    _streams = ("q", "qd")
    _impl = CoriolisTermImpl


class GravityTerm(_DynamicsLayer):
    r"""The gravity torques, :math:`g(q)`.

    Syntax
    ------
    ``GravityTerm(robot)(q)``

    .. versionadded:: 2.1
    """

    _impl = GravityTermImpl


class _FrameLayer(_RobotLayer):
    """A kinematic layer about one link frame of the robot."""

    def __init__(self, robot: Robot | dict, frame: str, name: str | None = None):
        robot = robot if isinstance(robot, Robot) else Robot(**robot)
        if frame not in robot._tree.frames:
            raise ValueError(
                f"{type(self).__name__}: frame {frame!r} is no link of "
                f"{robot.name!r}; its links are {list(robot._tree.frames)}."
            )
        super().__init__(robot, name, frame=frame)


class ForwardKinematics(_FrameLayer):
    r"""The pose of a link frame in the root frame, a 4x4 homogeneous
    transform.

    Syntax
    ------
    ``ForwardKinematics(robot, frame)(q)``
        The pose of the link ``frame`` at ``q``: ``D=(4, 4)``.

    .. versionadded:: 2.1
    """

    _impl = ForwardKinematicsImpl

    def _out_dim(self):
        return (4, 4)


class Jacobian(_FrameLayer):
    r"""The geometric Jacobian of a link frame: the linear velocity of its
    origin and its angular velocity, both in the axes of the root frame,
    from the joint velocities.

    Syntax
    ------
    ``Jacobian(robot, frame)(q)``
        The Jacobian of the link ``frame`` at ``q``: ``D=(6, ndof)``, the
        linear rows first.

    .. versionadded:: 2.1
    """

    _impl = JacobianImpl

    def _out_dim(self):
        return (6, self._robot.ndof)


class _BodyValue(Layer):
    """A value of the bodies computed from their parameters alpha and
    shape, called on them: a stream of the robot, as Robot.mass."""

    _impl: type[keras.layers.Layer]
    _features: tuple[int, ...]

    def __init__(self, name: str | None = None):
        super().__init__(name)

    def output_shape(self, *inputs):
        return inputs[0].shape.replace(dim=(inputs[0].dim[0], *self._features))

    def build_layer(self):
        return self._impl(name=self.name)


class _BodyMass(_BodyValue):
    _impl = BodyMassImpl
    _features = ()


class _BodyInertia(_BodyValue):
    _impl = BodyInertiaImpl
    _features = (6,)


class _BodyInertialParams(_BodyValue):
    _impl = BodyInertialParamsImpl
    _features = (10,)
