"""The algorithms of the robot layers, on tensors.

They compute on the tree of a robot in spatial algebra (Featherstone, *Rigid
Body Dynamics Algorithms*, 2008): the recursive Newton-Euler (``_rnea``), the
articulated-body (``_aba``) and the composite-rigid-body (``_crba``)
algorithms, the regressor, and the poses and the Jacobians of the frames.
"""

from __future__ import annotations

from typing import Any

import keras

from nnodely.constraints import _matrix, _six
from nnodely.layers.transforms import _T, _crf, _crm, _cross, _mv, _skew, _x6, _xf, _xm
from nnodely.robotics.description import _Tree


def _dot(S, x):
    return keras.ops.sum(x * S, axis=-1)


def _lift(x):
    """A scalar per sample (...,) as (..., 1, 1), to scale matrices."""
    return keras.ops.expand_dims(keras.ops.expand_dims(x, -1), -1)


def _inertial_params(mass, com, inertia):
    """The inertial parameters (..., n, 10) of the bodies of masses
    (..., n), centres of mass (..., n, 3) and inertias about them
    (..., n, 6): the mass, its first moment and the inertia about the body
    origin, laid out as the columns of the regressor."""
    ops = keras.ops
    m = ops.expand_dims(mass, -1)
    shift = _lift(ops.sum(com * com, axis=-1)) * ops.eye(3) - ops.expand_dims(
        com, -1
    ) * ops.expand_dims(com, -2)
    origin = _matrix(inertia, ops) + ops.expand_dims(m, -1) * shift
    return ops.concatenate([m, m * com, _six(origin, ops)], -1)


def _spatial_inertias(tree: _Tree, mass, com, inertia) -> list:
    """The 6x6 spatial inertia of every body in its frame, in the order of
    the bodies, from the parameters of the joints."""
    ops, k = keras.ops, tree.k
    inertia = _matrix(inertia, ops)
    m = ops.reshape(mass, (-1, 1, 1))
    cx = _skew(com)
    m_cx = m * cx
    spatial = ops.concatenate(
        [
            ops.concatenate([inertia - ops.matmul(m_cx, cx), m_cx], -1),
            ops.concatenate([-m_cx, m * k["eye"]], -1),
        ],
        -2,
    )
    return [spatial[d] for d in tree.dof]


def _kinematics(tree: _Tree, rotation, translation) -> dict:
    """The tensors of the joints that the kinematic parameters ``rotation``
    (rows, 3, 3) and ``translation`` (rows, 3) give: for every body the
    transform from its parent to its joint frame at zero, E and r, and the
    direction it slides along in its parent."""
    E, r, slide = [], [], []
    for b, row in enumerate(tree.rows):
        R = rotation[row]
        E.append(_T(R))
        r.append(translation[row])
        slide.append(_mv(R, tree.k["axis"][b]))
    return {"E": E, "r": r, "slide": slide}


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
    inertial parameter of the body of joint ``j``, alone at one."""
    ops = keras.ops
    S, n = tree.k["S"], len(tree.parent)
    X, v, a = _motions(tree, base, q, qd, qdd)
    basis = tree.k["basis"]
    zero = ops.zeros_like(q[..., :1]) * ops.zeros((10,))
    blocks = [[zero] * n for _ in range(n)]
    for b in range(n):
        # The force of body b for every inertial parameter: (..., 10, 6).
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
            X6 = _x6(*X[b])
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
            X6 = _x6(*X[b])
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


def _local_pose(tree: _Tree, frame: str, rotation, translation):
    """The rotation and the position of ``frame`` in the frame of its body."""
    _, pose, row = tree.frames[frame]
    R_l = keras.ops.convert_to_tensor(pose[:3, :3], "float32")
    p_l = keras.ops.convert_to_tensor(pose[:3, 3], "float32")
    if row is None:
        return R_l, p_l
    R_r = rotation[row]
    return keras.ops.matmul(R_r, R_l), translation[row] + _mv(R_r, p_l)


def _frame_pose(tree: _Tree, poses, frame: str, zero, rotation, translation):
    """The rotation and the position of ``frame`` in the root frame, with
    the leading axes of ``zero``."""
    body = tree.frames[frame][0]
    R_l, p_l = _local_pose(tree, frame, rotation, translation)
    if body < 0:
        return R_l + _lift(zero), p_l + keras.ops.expand_dims(zero, -1)
    R, o = poses[body]
    return keras.ops.matmul(R, R_l), o + _mv(R, p_l)


def _chain(tree: _Tree, body: int) -> list[int]:
    """The bodies from ``body`` up to the root, ``body`` first."""
    chain = []
    while body >= 0:
        chain.append(body)
        body = tree.parent[body]
    return chain


def _axes(tree: _Tree, poses) -> list:
    """The axis of every joint in the root frame."""
    return [_mv(R, tree.k["axis"][b]) for b, (R, _) in enumerate(poses)]


def _linear(tree: _Tree, joint: int, axes, poses, point):
    """The velocity of ``point``, carried past ``joint``, that the joint
    gives at a unit rate: its column of the linear Jacobian of the point."""
    z = axes[joint]
    return _cross(z, point - poses[joint][1]) if tree.revolute[joint] else z


def _point_velocity(tree: _Tree, body: int, axes, poses, point, qd):
    """The velocity of ``point``, fixed to ``body``, in the root frame."""
    velocity = keras.ops.zeros_like(point)
    for j in _chain(tree, body):
        rate = keras.ops.expand_dims(qd[..., tree.dof[j]], -1)
        velocity = velocity + _linear(tree, j, axes, poses, point) * rate
    return velocity


def _angular_velocity(tree: _Tree, body: int, axes, qd):
    """The angular velocity of ``body`` in the root frame, zero for the
    root, the body -1."""
    w = keras.ops.zeros_like(axes[0])
    for j in _chain(tree, body):
        if tree.revolute[j]:
            w = w + axes[j] * keras.ops.expand_dims(qd[..., tree.dof[j]], -1)
    return w


def _body_coms(tree: _Tree, poses, com) -> list:
    """The centre of mass of every body in the root frame."""
    return [o + _mv(R, com[tree.dof[b]]) for b, (R, o) in enumerate(poses)]


def _placed(tree: _Tree, poses, frame: str, zero, rows, point=None):
    """The rotation of ``frame`` and the position of ``point`` on it, in its
    axes (None for its origin), both in the root frame."""
    R, p = _frame_pose(tree, poses, frame, zero, *rows)
    return R, p if point is None else p + _mv(R, point)


def _point_jacobian(tree: _Tree, poses, axes, body: int, x, reference: int, qd=None):
    """The Jacobian (..., 6, ndof) of the point ``x``, fixed to ``body``,
    relative to the body ``reference`` (-1 for the root), in the root axes:
    the velocity of the point as the reference sees it, then the angular
    velocity of the body less that of the reference. With ``qd``, also its
    time derivative, the point moving with its body, in the same axes.

    A joint that carries both moves them together, and its columns cancel:
    those of the joints that carry the body count, those that carry the
    reference count reversed."""
    carry, carried = _chain(tree, body), set(_chain(tree, reference))
    signs = {j: 1.0 for j in carry if j not in carried}
    signs.update({j: -1.0 for j in carried if j not in carry})
    # Every column has the shape of the points, the axes of a joint the
    # shape of the joint streams.
    fill = keras.ops.zeros_like(x)
    columns = [keras.ops.concatenate([fill, fill], -1)] * len(tree.parent)
    derivatives = list(columns)
    x_dot = None if qd is None else _point_velocity(tree, body, axes, poses, x, qd)
    for j, sign in signs.items():
        z, o = axes[j], poses[j][1]
        if tree.revolute[j]:
            linear, angular = _cross(z, x - o), z + fill
        else:
            linear, angular = z + fill, fill
        columns[tree.dof[j]] = sign * keras.ops.concatenate([linear, angular], -1)
        if qd is None:
            continue
        # The axis turns with its body, and the column of a revolute joint,
        # z x (x - o), changes as z, the point and the point o of the axis
        # move.
        z_dot = _cross(_angular_velocity(tree, j, axes, qd), z)
        if tree.revolute[j]:
            o_dot = _point_velocity(tree, j, axes, poses, o, qd)
            linear = _cross(z_dot, x - o) + _cross(z, x_dot - o_dot)
            angular = z_dot + fill
        else:
            linear, angular = z_dot + fill, fill
        derivatives[tree.dof[j]] = sign * keras.ops.concatenate([linear, angular], -1)
    J = keras.ops.stack(columns, axis=-1)
    if qd is None:
        return J, None
    J_dot = keras.ops.stack(derivatives, axis=-1)
    if reference >= 0:
        # Seen from a turning reference, a vector also changes by w x of it.
        w = keras.ops.expand_dims(_angular_velocity(tree, reference, axes, qd), -2)
        turned = [
            keras.ops.swapaxes(
                _cross(w, keras.ops.swapaxes(J[..., k : k + 3, :], -1, -2)), -1, -2
            )
            for k in (0, 3)
        ]
        J_dot = J_dot - keras.ops.concatenate(turned, axis=-2)
    return J, J_dot
