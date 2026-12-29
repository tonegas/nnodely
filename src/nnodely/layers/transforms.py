"""Rigid transforms as streams, named as in Modern Robotics (Lynch and Park):
the skew-symmetric matrix of a vector, the homogeneous transform of a rotation
and a translation, built, taken apart and inverted, its adjoint, and the
rotation of Euler angles, of a quaternion and of a rotation vector.

Every layer computes on the last dim axes: the axes before them, the
window and the sequence are kept, so a stack of vectors or of transforms is
computed element by element.
"""

import math

import keras
import numpy as np

from nnodely.core.checks import _refuse
from nnodely.core.layer import Layer
from nnodely.core.shape import Shape, align
from nnodely.layers.arithmetic import _cross as _cross_along


# ----------------------------------------------------------------------
# Rotations and transforms, NumPy
# ----------------------------------------------------------------------

# _LEVI[j, i, k] is the Levi-Civita symbol e_ijk: tensordot(c, _LEVI, 1) is
# the matrix of the cross product c x.
_LEVI = np.zeros((3, 3, 3), dtype=np.float32)
for _i, _j, _k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
    _LEVI[_j, _i, _k], _LEVI[_k, _i, _j] = 1.0, -1.0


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


def _checked_pose(owner: str, label: str, pose, what: str) -> np.ndarray:
    """``pose`` as a 4x4 homogeneous transform, the identity for None."""
    if pose is None:
        return np.eye(4)
    T = np.asarray(pose, dtype=float)
    if T.shape != (4, 4):
        raise ValueError(
            f"{owner}: {label} is {what}, a 4x4 homogeneous transform; got an "
            f"array of shape {T.shape}."
        )
    R = T[:3, :3]
    if (
        not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0])
        or not np.allclose(R.T @ R, np.eye(3), atol=1e-6)
        or np.linalg.det(R) < 0.0
    ):
        raise ValueError(
            f"{owner}: {label} is {what}, a 4x4 homogeneous transform: a "
            "rotation, orthonormal with determinant +1, and a translation, over "
            "the row (0, 0, 0, 1). Correct its values."
        )
    return T


# ----------------------------------------------------------------------
# Rotations and transforms, Keras
# ----------------------------------------------------------------------


def _mv(A, x):
    """A @ x for matrices (..., n, n) and vectors (..., n), broadcast."""
    return keras.ops.squeeze(keras.ops.matmul(A, keras.ops.expand_dims(x, -1)), -1)


def _T(A):
    return keras.ops.swapaxes(A, -1, -2)


def _skew(v):
    """The skew-symmetric matrices (..., 3, 3) of the vectors (..., 3):
    ``_skew(a) @ b`` is ``a x b``."""
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    zero = keras.ops.zeros_like(x)
    rows = [[zero, -z, y], [z, zero, -x], [-y, x, zero]]
    return keras.ops.stack([keras.ops.stack(row, -1) for row in rows], -2)


def _rp_to_trans(R, p):
    """The homogeneous transforms (..., 4, 4) of the rotations (..., 3, 3)
    and the translations (..., 3), their leading axes broadcast."""
    p = keras.ops.expand_dims(p, -1)
    top = keras.ops.concatenate(
        [R + keras.ops.zeros_like(p), p + keras.ops.zeros_like(R[..., :1])], -1
    )
    last = keras.ops.convert_to_tensor([0.0, 0.0, 0.0, 1.0], dtype=top.dtype)
    bottom = keras.ops.zeros_like(top[..., :1, :]) + last
    return keras.ops.concatenate([top, bottom], -2)


def _in_axes(R, x):
    """The columns or vectors (..., 6, n) or (..., 6), linear part first,
    in the axes of the rotation R (..., 3, 3), which they are expressed
    against now."""
    if len(x.shape) == len(R.shape):
        Rt = _T(R)
        return keras.ops.concatenate(
            [keras.ops.matmul(Rt, x[..., :3, :]), keras.ops.matmul(Rt, x[..., 3:, :])],
            axis=-2,
        )
    return keras.ops.concatenate([_mv(_T(R), x[..., :3]), _mv(_T(R), x[..., 3:])], -1)


# ----------------------------------------------------------------------
# Spatial vectors (Featherstone): motions and forces, angular part first
# ----------------------------------------------------------------------


def _split(x):
    return x[..., :3], x[..., 3:]


def _cross(a, b):
    """a x b along the last axis, broadcast: that of :class:`Cross`, whose
    operands have one shape."""
    return _cross_along(a + keras.ops.zeros_like(b), b + keras.ops.zeros_like(a), -1)


def _xm(E, r, m):
    """X m: a motion vector from the parent frame to the child one."""
    w, v = _split(m)
    return keras.ops.concatenate([_mv(E, w), _mv(E, v - _cross(r, w))], axis=-1)


def _xf(E, r, f):
    """X^T f: a force from the child frame to the parent one."""
    n, fl = _split(f)
    fl = _mv(_T(E), fl)
    return keras.ops.concatenate([_mv(_T(E), n) + _cross(r, fl), fl], -1)


def _x6(E, r):
    """The 6x6 matrix of the motion transform (E, r)."""
    rx = _skew(r)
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
    return keras.ops.concatenate([_cross(w, mw), _cross(w, ml) + _cross(vl, mw)], -1)


def _crf(v, f):
    """v x* f, the cross product of a motion and a force vector."""
    w, vl = _split(v)
    n, fl = _split(f)
    return keras.ops.concatenate([_cross(w, n) + _cross(vl, fl), _cross(w, fl)], -1)


def _refuse_dim(owner: str, node, what: str, hint: str) -> None:
    raise ValueError(
        f"{owner}: it reads {what}, and {node.name!r} has D={tuple(node.dim)}. {hint}"
    )


def _check_matrices(owner: str, node, n: int, what: str) -> None:
    """Refuse ``node`` where it is no stack of nxn matrices, ``what``."""
    if tuple(node.dim[-2:]) != (n, n):
        _refuse_dim(
            owner,
            node,
            f"{what}, {n}x{n} matrices along its last two dim axes",
            f"Give a stream of D=({n}, {n}), or of D=(k, {n}, {n}) for k of them.",
        )


@keras.saving.register_keras_serializable(package="nnodely")
class SkewImpl(keras.layers.Layer):
    """The skew-symmetric matrix of the 3-vectors along the last axis."""

    def call(self, v):
        return _skew(v)


class Skew(Layer):
    r"""The skew-symmetric matrix of a 3-vector.

    Syntax
    ------
    ``Skew()(v)``
        The matrix of the vector ``v``, ``D=(3,)``: ``D=(3, 3)``.
    ``Skew(name="S")(v)``
        The same, the layer named.

    It multiplies as the cross product: ``Skew()(a) @ b`` is ``a x b``.

    It is ``VecToso3`` of Modern Robotics, and ``skew`` of Pinocchio and of
    the Robotics Toolbox.

    Parameters
    ----------
    name : str or None, default None
        The name of the layer.

    Call arguments
    --------------
    v : Stream
        3-vectors along the last dim axis: ``D=(3,)``, or ``D=(k, 3)`` for k
        of them, with any window and sequence.

    Returns
    -------
    Stream
        ``Shape(S, T, (*K, 3, 3))`` for ``v`` of ``Shape(S, T, (*K, 3))``: a
        matrix for every vector of the stack. For example ``D=(2, 3)`` gives
        ``D=(2, 3, 3)``.

    Raises
    ------
    ValueError
        If the last dim axis of ``v`` is not of length 3 ("it reads 3-vectors
        along its last dim axis").

    See Also
    --------
    Cross : The cross product of two streams.
    MatMul : The product of the matrix with a vector.
    RotVecToRot : Its matrix exponential, a rotation.
    RpToTrans : The transform of a rotation and a translation.

    Notes
    -----
    .. math:: [v]_\times = \begin{bmatrix} 0 & -v_z & v_y \\ v_z & 0 & -v_x \\ -v_y & v_x & 0 \end{bmatrix},
              \qquad [a]_\times\, b = a \times b, \qquad [v]_\times^T = -[v]_\times

    Basic Examples
    --------------
    >>> import numpy as np
    >>> from nnodely import Input, Modely, Output, Skew
    >>> v = Input("v", dim=3)
    >>> model = Modely("skew", inputs=[v], outputs=[Output("S", Skew()(v))]).build()
    >>> model({"v": np.array([[1.0, 2.0, 3.0]])})["S"]
    array([[[ 0., -3.,  2.],
            [ 3.,  0., -1.],
            [-2.,  1.,  0.]]], dtype=float32)

    Scope
    -----
    A stack of vectors gives a stack of matrices; windows and sequences,
    dynamic ones too, are kept:

    >>> Skew()(Input("vs", dim=(2, 3))).shape
    Shape(S=(), T=None, D=(2, 3, 3))
    >>> Skew()(Input("vw", dim=3, tw=4, seq=5)).shape
    Shape(S=(5,), T=4, D=(3, 3))
    >>> Skew()(Input("dynamic", dim=3, tw=1, seq=-1)).shape
    Shape(S=(dyn,), T=1, D=(3, 3))

    Options
    -------
    ``name`` names the layer and the stream it returns:

    >>> Skew(name="S")(v).name
    'S'

    Applications
    ------------
    The velocity of a point at ``r`` on a body turning at ``w``,
    :math:`\omega \times r`:

    >>> w, r = Input("w", dim=3), Input("r", dim=3)
    >>> velocity = Output("velocity", Skew()(w) @ r)
    >>> model = Modely("point", inputs=[w, r], outputs=[velocity]).build()
    >>> model({"w": np.array([[0.0, 0.0, 2.0]]), "r": np.array([[1.0, 0.0, 0.0]])})["velocity"]
    array([[0., 2., 0.]], dtype=float32)

    Properties & Relations
    ----------------------
    ``Skew()(a) @ b`` is the cross product of ``a`` and ``b``:

    >>> from nnodely import Cross
    >>> a, b = Input("a", dim=3), Input("b", dim=3)
    >>> outputs = [Output("matrix", Skew()(a) @ b), Output("cross", Cross()([a, b]))]
    >>> result = Modely("same", inputs=[a, b], outputs=outputs).build()(
    ...     {"a": np.array([[1.0, 2.0, 3.0]]), "b": np.array([[-1.0, 0.5, 2.0]])})
    >>> bool(np.allclose(result["matrix"], result["cross"]))
    True

    Having no setting, the layer is applied as it is made: ``Skew(v)`` is
    ``Skew()(v)``.

    >>> Skew(v).shape
    Shape(S=(), T=None, D=(3, 3))

    Possible Issues
    ---------------
    The stream holds 3-vectors along its last dim axis:

    >>> Skew()(Input("planar", dim=2))
    Traceback (most recent call last):
        ...
    ValueError: ...it reads 3-vectors along its last dim axis, and 'planar' has D=(2,). Give a stream of D=(3,), or of D=(k, 3) for k vectors.

    .. versionadded:: 2.1
    """

    def __init__(self, name: str | None = None):
        super().__init__(name=name)

    def output_shape(self, *inputs):
        (v,) = inputs
        if tuple(v.dim[-1:]) != (3,):
            _refuse_dim(
                self.name,
                v,
                "3-vectors along its last dim axis",
                "Give a stream of D=(3,), or of D=(k, 3) for k vectors.",
            )
        return v.shape.replace(dim=(*v.dim, 3))

    def build_layer(self):
        return SkewImpl(name=self.name)


@keras.saving.register_keras_serializable(package="nnodely")
class RpToTransImpl(keras.layers.Layer):
    """The homogeneous transforms of rotations ``(..., 3, 3)`` and
    translations ``(..., 3)``, aligned as BinaryOpImpl aligns its operands:
    ``seq_ranks``, ``dim_ranks`` and ``windows`` of the rotation and of the
    translation as a column."""

    def __init__(self, seq_ranks=(), dim_ranks=(), windows=(), name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.seq_ranks = tuple(int(rank) for rank in seq_ranks)
        self.dim_ranks = tuple(int(rank) for rank in dim_ranks)
        self.windows = tuple(bool(window) for window in windows)

    def call(self, xs):
        R, p = xs[0], keras.ops.expand_dims(xs[1], -1)
        seq_rank, dim_rank, to_window = (
            max(self.seq_ranks),
            max(self.dim_ranks),
            any(self.windows),
        )
        R, p = (
            align(x, *ranks, seq_rank, dim_rank, window=window, to_window=to_window)
            for x, *ranks, window in zip(
                (R, p), self.seq_ranks, self.dim_ranks, self.windows
            )
        )
        return _rp_to_trans(R, p[..., 0])

    def get_config(self):
        return {
            **super().get_config(),
            "seq_ranks": self.seq_ranks,
            "dim_ranks": self.dim_ranks,
            "windows": self.windows,
        }


class RpToTrans(Layer):
    r"""The homogeneous transform of a rotation and a translation.

    Syntax
    ------
    ``RpToTrans()([R, p])``
        The transform of the rotation ``R``, ``D=(3, 3)``, and the
        translation ``p``, ``D=(3,)``: ``D=(4, 4)``.
    ``RpToTrans(name="T")([R, p])``
        The same, the layer named.

    It is the 4x4 matrix ``[[R, p], [0, 1]]``.

    It is ``RpToTrans`` of Modern Robotics; :class:`TransToRp` takes it
    apart.

    Parameters
    ----------
    name : str or None, default None
        The name of the layer.

    Call arguments
    --------------
    R : Stream
        Rotations, 3x3 matrices along the last two dim axes: ``D=(3, 3)`` or
        ``D=(k, 3, 3)``.
    p : Stream
        Translations, 3-vectors along the last dim axis: ``D=(3,)`` or
        ``D=(k, 3)``.

    The call takes them in a list, ``[R, p]``. Their stacks, windows and
    sequences broadcast as in an elementwise operation: a Constant
    translation applies to every rotation of a window.

    Returns
    -------
    Stream
        ``Shape(S, T, (*K, 4, 4))`` for ``R`` of ``Shape(S, T, (*K, 3, 3))``
        and ``p`` of ``Shape(S, T, (*K, 3))``. For example ``R`` of
        ``D=(2, 3, 3)`` and ``p`` of ``D=(3,)`` give ``D=(2, 4, 4)``.

    Raises
    ------
    ValueError
        If it is not called on two streams ("RpToTrans reads two streams, [R,
        p]"), ``R`` is not a stack of 3x3 matrices or ``p`` of 3-vectors ("it
        reads the translation p, 3-vectors along its last dim axis"), or their
        stacks, windows or sequences do not broadcast.

    See Also
    --------
    TransToRp : The rotation and the translation of a transform.
    EulerToRot : The rotation of Euler angles.
    :class:`~nnodely.robotics.ForwardKinematics` : The transform of a frame of a robot.
    MatMul : The composition of two transforms.

    Notes
    -----
    .. math:: T = \begin{bmatrix} R & p \\ 0 & 1 \end{bmatrix}, \qquad
              T \begin{bmatrix} x \\ 1 \end{bmatrix} = \begin{bmatrix} R x + p \\ 1 \end{bmatrix}

    Transforms compose by their product, ``T1 @ T2``.

    Basic Examples
    --------------
    >>> import numpy as np
    >>> from nnodely import Constant, Input, Modely, Output, RpToTrans
    >>> R = Input("R", dim=(3, 3))
    >>> p = Constant("p", value=[1.0, 2.0, 3.0])
    >>> model = Modely("pose", inputs=[R], outputs=[Output("T", RpToTrans()([R, p]))]).build()
    >>> model({"R": np.eye(3)[None]})["T"]
    array([[[1., 0., 0., 1.],
            [0., 1., 0., 2.],
            [0., 0., 1., 3.],
            [0., 0., 0., 1.]]], dtype=float32)

    Scope
    -----
    A stack of rotations with one translation, and a window of both:

    >>> RpToTrans()([Input("Rs", dim=(2, 3, 3)), p]).shape
    Shape(S=(), T=None, D=(2, 4, 4))
    >>> RpToTrans()([Input("Rw", dim=(3, 3), tw=4), Input("pw", dim=3, tw=4)]).shape
    Shape(S=(), T=4, D=(4, 4))

    A sequence, here a dynamic one, is kept too:

    >>> RpToTrans()([Input("Rd", dim=(3, 3), tw=1, seq=-1), p]).shape
    Shape(S=(dyn,), T=1, D=(4, 4))

    Options
    -------
    ``name`` names the layer and the stream it returns:

    >>> RpToTrans(name="T")([R, p]).name
    'T'

    Applications
    ------------
    The pose of a tool mounted on a flange, from a trained rotation and
    offset, composed with the pose of the flange:

    >>> from nnodely import Parameter
    >>> from nnodely import constraints as C
    >>> flange = Input("flange", dim=(4, 4))
    >>> mount = RpToTrans()([Parameter("R_m", value=np.eye(3), constraint=C.Rotation()), Parameter("p_m", value=[0.0, 0.0, 0.1])])
    >>> (flange @ mount).shape
    Shape(S=(), T=None, D=(4, 4))

    Properties & Relations
    ----------------------
    :class:`TransToRp` gives back the rotation and the translation:

    >>> from nnodely import TransToRp
    >>> turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    >>> R_back, p_back = TransToRp()(RpToTrans()([R, p]))
    >>> model = Modely("back", inputs=[R], outputs=[Output("R", R_back), Output("p", p_back)]).build()
    >>> result = model({"R": turn[None]})
    >>> bool(np.allclose(result["R"], turn)), result["p"]
    (True, array([[1., 2., 3.]], dtype=float32))

    Possible Issues
    ---------------
    The rotation and the translation are given together, in a list:

    >>> RpToTrans()(R)
    Traceback (most recent call last):
        ...
    ValueError: ...RpToTrans reads two streams, [R, p], got 1.

    A translation is a 3-vector, not a homogeneous 4-vector:

    >>> RpToTrans()([R, Input("p4", dim=4)])
    Traceback (most recent call last):
        ...
    ValueError: ...it reads the translation p, 3-vectors along its last dim axis, and 'p4' has D=(4,). Give a stream of D=(3,), or of D=(k, 3) for k of them.

    .. versionadded:: 2.1
    """

    def __init__(self, name: str | None = None):
        super().__init__(name=name)

    def output_shape(self, *inputs):
        if len(inputs) != 2:
            raise ValueError(
                f"{self.name}: RpToTrans reads two streams, [R, p], got {len(inputs)}."
            )
        R, p = inputs
        if tuple(R.dim[-2:]) != (3, 3):
            _refuse_dim(
                self.name,
                R,
                "the rotation R, 3x3 matrices along its last two dim axes",
                "Give a stream of D=(3, 3), or of D=(k, 3, 3) for k of them.",
            )
        if tuple(p.dim[-1:]) != (3,):
            _refuse_dim(
                self.name,
                p,
                "the translation p, 3-vectors along its last dim axis",
                "Give a stream of D=(3,), or of D=(k, 3) for k of them.",
            )
        shapes = [
            R.shape.replace(dim=(*R.dim[:-2], 4, 4)),
            p.shape.replace(dim=(*p.dim[:-1], 4, 4)),
        ]
        return Shape.broadcast(shapes, self.name)

    def build_layer(self):
        R, p = (node.shape for node in self._preds)  # type: ignore[union-attr]
        return RpToTransImpl(
            seq_ranks=(R.seq_rank, p.seq_rank),
            # The translation is aligned as a column, of one more dim axis.
            dim_ranks=(R.dim_rank, p.dim_rank + 1),
            windows=(R.tw is not None, p.tw is not None),
            name=self.name,
        )


@keras.saving.register_keras_serializable(package="nnodely")
class TransPartImpl(keras.layers.Layer):
    """The rotation or the translation of homogeneous transforms."""

    def __init__(self, part: str, name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.part = str(part)

    def call(self, T):
        return T[..., :3, :3] if self.part == "rotation" else T[..., :3, 3]

    def get_config(self):
        return {**super().get_config(), "part": self.part}


class _TransPart(Layer):
    """The rotation or the translation of a transform: one of the two
    streams of TransToRp."""

    def __init__(self, part: str, name: str | None = None):
        self._part = part
        super().__init__(name=name, part=part)

    def output_shape(self, *inputs):
        stack = tuple(inputs[0].dim[:-2])
        dim = (*stack, 3, 3) if self._part == "rotation" else (*stack, 3)
        return inputs[0].shape.replace(dim=dim)

    def build_layer(self):
        return TransPartImpl(part=self._part, name=self.name)


class TransToRp(Layer):
    r"""The rotation and the translation of a homogeneous transform.

    Syntax
    ------
    ``R, p = TransToRp()(T)``
        The rotation ``R``, ``D=(3, 3)``, and the translation ``p``,
        ``D=(3,)``, of the transform ``T``, ``D=(4, 4)``.
    ``R, p = TransToRp(name="T")(T)``
        The same, the layer named: its streams are ``T_R`` and ``T_p``.

    The call returns two streams.

    It is ``TransToRp`` of Modern Robotics; :class:`RpToTrans` builds the
    transform.

    Parameters
    ----------
    name : str or None, default None
        The name of the layer, which names its two streams.

    Call arguments
    --------------
    T : Stream
        Homogeneous transforms, 4x4 matrices along the last two dim axes:
        ``D=(4, 4)`` or ``D=(k, 4, 4)``, with any window and sequence.

    Returns
    -------
    tuple of Stream
        The rotations, ``Shape(S, T, (*K, 3, 3))``, and the translations,
        ``Shape(S, T, (*K, 3))``, for ``T`` of ``Shape(S, T, (*K, 4, 4))``.
        For example ``D=(2, 4, 4)`` gives ``D=(2, 3, 3)`` and ``D=(2, 3)``.

    Raises
    ------
    ValueError
        If ``T`` is not a stack of 4x4 matrices ("it reads homogeneous
        transforms, 4x4 matrices along its last two dim axes").

    See Also
    --------
    RpToTrans : The transform of a rotation and a translation.
    TransInv : The inverse of a transform.
    RotToEuler : The angles of the rotation.
    :class:`~nnodely.robotics.ForwardKinematics` : The transform of a frame of a robot.

    Notes
    -----
    .. math:: T = \begin{bmatrix} R & p \\ 0 & 1 \end{bmatrix} \mapsto (R, p)

    The last row of ``T`` is not read.

    Basic Examples
    --------------
    >>> import numpy as np
    >>> from nnodely import Input, Modely, Output, RpToTrans, TransToRp
    >>> T = Input("T", dim=(4, 4))
    >>> R, p = TransToRp()(T)
    >>> model = Modely("parts", inputs=[T], outputs=[Output("R", R), Output("p", p)]).build()
    >>> pose = np.eye(4)
    >>> pose[:3, 3] = [1.0, 2.0, 3.0]
    >>> model({"T": pose[None]})["p"]
    array([[1., 2., 3.]], dtype=float32)

    Scope
    -----
    A stack of transforms, with a window:

    >>> Rs, ps = TransToRp()(Input("Ts", dim=(2, 4, 4), tw=3))
    >>> Rs.shape, ps.shape
    (Shape(S=(), T=3, D=(2, 3, 3)), Shape(S=(), T=3, D=(2, 3)))

    A sequence, here a dynamic one, is kept too:

    >>> Rd, pd = TransToRp()(Input("Td", dim=(4, 4), tw=1, seq=-1))
    >>> Rd.shape, pd.shape
    (Shape(S=(dyn,), T=1, D=(3, 3)), Shape(S=(dyn,), T=1, D=(3,)))

    Options
    -------
    ``name`` names the layer, and its streams after it:

    >>> R_f, p_f = TransToRp(name="flange")(T)
    >>> R_f.name, p_f.name
    ('flange_R', 'flange_p')

    Applications
    ------------
    The position of a tracked drone alone, to train on without its attitude:

    >>> _, position = TransToRp()(T)
    >>> model = Modely("tracker", inputs=[T], outputs=[Output("position", position)]).build()
    >>> model({"T": pose[None]})["position"]
    array([[1., 2., 3.]], dtype=float32)

    The position and the orientation of the end effector of a robot, to
    compare with those a tracker measures:

    >>> from nnodely.robotics import ForwardKinematics, Robot, RobotDef
    >>> d = RobotDef.from_types("RR")
    >>> robot = Robot(d)
    >>> R_ee, p_ee = TransToRp()(ForwardKinematics(robot, "ee")(Input("q", dim=2)))
    >>> R_ee.shape, p_ee.shape
    (Shape(S=(), T=None, D=(3, 3)), Shape(S=(), T=None, D=(3,)))

    Properties & Relations
    ----------------------
    :class:`RpToTrans` gives back the transform:

    >>> model = Modely("back", inputs=[T], outputs=[Output("T", RpToTrans()(TransToRp()(T)))]).build()
    >>> bool(np.allclose(model({"T": pose[None]})["T"], pose))
    True

    Possible Issues
    ---------------
    A rotation matrix is no transform: give the 4x4 matrix, or use the
    rotation as it is.

    >>> TransToRp()(Input("M", dim=(3, 3)))
    Traceback (most recent call last):
        ...
    ValueError: ...it reads homogeneous transforms, 4x4 matrices along its last two dim axes, and 'M' has D=(3, 3). Give a stream of D=(4, 4), or of D=(k, 4, 4) for k of them.

    .. versionadded:: 2.1
    """

    def __init__(self, name: str | None = None):
        super().__init__(name=name)

    def __call__(self, inputs):  # type: ignore[override]
        streams = list(inputs) if isinstance(inputs, (list, tuple)) else [inputs]
        if len(streams) != 1:
            raise ValueError(
                f"{self.name}: TransToRp reads one stream, the transform T, got "
                f"{len(streams)}."
            )
        (T,) = streams
        _check_matrices(self.name, T, 4, "homogeneous transforms")
        return (
            _TransPart("rotation", name=f"{self.name}_R")(T),
            _TransPart("translation", name=f"{self.name}_p")(T),
        )


def _turn(axis: int, angle):
    """The rotations (..., 3, 3) by the angles (...) about axis 0, 1 or 2."""
    j, k = (axis + 1) % 3, (axis + 2) % 3
    cos, sin = keras.ops.cos(angle), keras.ops.sin(angle)
    rows = [[keras.ops.zeros_like(angle)] * 3 for _ in range(3)]
    rows[axis][axis] = keras.ops.ones_like(angle)
    rows[j][j] = rows[k][k] = cos
    rows[j][k], rows[k][j] = -sin, sin
    return keras.ops.stack([keras.ops.stack(row, -1) for row in rows], -2)


def _checked_axes(owner: str, axes, counts: tuple[int, ...], what: str) -> str:
    """``axes``, a sequence of rotation axes, checked: ``what`` says what it
    is, ``counts`` how many it may have."""
    if not isinstance(axes, str):
        _refuse(TypeError, owner, "axes", what, axes)
    if (
        len(axes) not in counts
        or not (axes.islower() or axes.isupper())
        or set(axes.lower()) - set("xyz")
        or any(a == b for a, b in zip(axes, axes[1:]))
    ):
        hint = (
            "Write lower case for fixed axes, upper case for the axes of the "
            "body, not both, and no axis twice in a row."
        )
        _refuse(ValueError, owner, "axes", what, axes, hint)
    return axes


@keras.saving.register_keras_serializable(package="nnodely")
class EulerToRotImpl(keras.layers.Layer):
    """The rotations of the angles along the last axis, about ``axes``."""

    def __init__(self, axes: str, name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.axes = str(axes)

    def call(self, angles):
        turns = [
            _turn("xyz".index(axis), angles[..., k])
            for k, axis in enumerate(self.axes.lower())
        ]
        # About fixed axes every rotation multiplies on the left.
        if self.axes.islower():
            turns.reverse()
        R = turns[0]
        for turn in turns[1:]:
            R = keras.ops.matmul(R, turn)
        return R

    def get_config(self):
        return {**super().get_config(), "axes": self.axes}


class EulerToRot(Layer):
    r"""The rotation matrix of Euler angles, such as roll, pitch and yaw.

    Syntax
    ------
    ``EulerToRot()(angles)``
        The rotation of the roll, pitch and yaw ``angles``, ``D=(3,)``:
        ``D=(3, 3)``.
    ``EulerToRot(axes)(angles)``
        The rotation of one angle for each of ``axes``, such as ``"ZXZ"``,
        or ``"z"`` for a turn about one axis, ``D=(1,)``.

    The rotations follow one another in the order of ``axes``. Lower case
    turns about the fixed axes, upper case about the axes of the body, which
    turn with it. The convention is that of ``Rotation.from_euler`` in SciPy.

    The matrix takes a vector from the axes of the body to the fixed ones,
    ``R @ v``, and ``R.T @ v`` takes it back.

    Parameters
    ----------
    axes : str, default "xyz"
        The axes of the rotations, one to three letters:

        - ``x``, ``y``, ``z`` for the fixed axes, ``X``, ``Y``, ``Z`` for
          those of the body, the two never mixed;
        - no axis twice in a row.

        The default, ``"xyz"``, is roll, pitch and yaw, as in a URDF.
    name : str or None, default None
        The name of the layer.

    Call arguments
    --------------
    angles : Stream
        The angles (rad) along the last dim axis, in the order of ``axes``:
        ``D=(n,)`` for n axes, or ``D=(k, n)`` for k rotations, with any
        window and sequence.

    Returns
    -------
    Stream
        ``Shape(S, T, (*K, 3, 3))`` for ``angles`` of ``Shape(S, T, (*K,
        n))``. For example ``D=(2, 3)`` gives ``D=(2, 3, 3)``.

    Raises
    ------
    TypeError
        If ``axes`` is not a string.
    ValueError
        If ``axes`` is no sequence of axes ("axes is one to three rotation
        axes"), or the last dim axis of ``angles`` has not one angle for each
        of them ("it reads the angles about").

    See Also
    --------
    RotToEuler : The angles of a rotation.
    QuatToRot : The rotation of a quaternion.
    RotVecToRot : The rotation of an axis times an angle.
    RpToTrans : The transform of a rotation and a translation.
    Deg2Rad : Radians from degrees.

    Notes
    -----
    With :math:`R_x, R_y, R_z` the rotations about one axis, roll
    :math:`\phi`, pitch :math:`\theta` and yaw :math:`\psi` give

    .. math:: R = R_z(\psi)\, R_y(\theta)\, R_x(\phi)

    Fixed axes multiply on the left, those of the body on the right: ``"ZYX"``
    of :math:`(\psi, \theta, \phi)` is the same rotation.

    Basic Examples
    --------------
    A yaw of 90 degrees turns the x axis of the body to the fixed y axis, the
    first column:

    >>> import numpy as np
    >>> from nnodely import EulerToRot, Input, Modely, Output
    >>> rpy = Input("rpy", dim=3)
    >>> model = Modely("attitude", inputs=[rpy], outputs=[Output("R", EulerToRot()(rpy))]).build()
    >>> np.round(model({"rpy": np.array([[0.0, 0.0, np.pi / 2]])})["R"], 3) + 0.0
    array([[[ 0., -1.,  0.],
            [ 1.,  0.,  0.],
            [ 0.,  0.,  1.]]], dtype=float32)

    Scope
    -----
    A stack of attitudes gives a stack of matrices; windows and sequences,
    dynamic ones too, are kept:

    >>> EulerToRot()(Input("wheels", dim=(4, 3))).shape
    Shape(S=(), T=None, D=(4, 3, 3))
    >>> EulerToRot()(Input("w", dim=3, tw=4, seq=5)).shape
    Shape(S=(5,), T=4, D=(3, 3))
    >>> EulerToRot()(Input("dynamic", dim=3, tw=1, seq=-1)).shape
    Shape(S=(dyn,), T=1, D=(3, 3))

    Options
    -------
    ``axes`` with one letter is a turn about one axis, such as the heading of
    a vehicle on a plane:

    >>> EulerToRot("z")(Input("yaw", dim=1)).shape
    Shape(S=(), T=None, D=(3, 3))

    With three letters, the classic Euler angles, about the axes of the body:

    >>> EulerToRot("ZXZ")(Input("euler", dim=3)).shape
    Shape(S=(), T=None, D=(3, 3))

    ``name`` names the layer and the stream it returns:

    >>> EulerToRot(name="R")(rpy).name
    'R'

    Applications
    ------------
    What the accelerometer of a drone at rest reads, the gravity reversed in
    the axes of the body, here rolled by 90 degrees:

    >>> from nnodely import Constant
    >>> up = Constant("up", value=[0.0, 0.0, 9.81])
    >>> reading = Output("reading", EulerToRot()(rpy).T @ up)
    >>> model = Modely("rest", inputs=[rpy], outputs=[reading]).build()
    >>> np.round(model({"rpy": np.array([[np.pi / 2, 0.0, 0.0]])})["reading"], 2) + 0.0
    array([[0.  , 9.81, 0.  ]], dtype=float32)

    Properties & Relations
    ----------------------
    The axes of the body in the opposite order, with the angles in that order
    too, give the same rotation:

    >>> ypr = Input("ypr", dim=3)
    >>> outputs = [Output("fixed", EulerToRot("xyz")(rpy)), Output("body", EulerToRot("ZYX")(ypr))]
    >>> model = Modely("same", inputs=[rpy, ypr], outputs=outputs).build()
    >>> result = model({"rpy": np.array([[0.1, 0.2, 0.3]]), "ypr": np.array([[0.3, 0.2, 0.1]])})
    >>> bool(np.allclose(result["fixed"], result["body"], atol=1e-6))
    True

    Possible Issues
    ---------------
    The stream has one angle for each axis:

    >>> EulerToRot()(Input("heading", dim=1))
    Traceback (most recent call last):
        ...
    ValueError: ...it reads the angles about 'xyz', 3 along its last dim axis, and 'heading' has D=(1,). Give a stream of D=(3,), or of D=(k, 3) for k rotations, or other axes.

    Fixed axes and axes of the body are not mixed:

    >>> EulerToRot("xYz")
    Traceback (most recent call last):
        ...
    ValueError: EulerToRot: axes is one to three rotation axes, such as 'xyz' or 'ZXZ', got 'xYz'. Write lower case for fixed axes, upper case for the axes of the body, not both, and no axis twice in a row.

    .. versionadded:: 2.1
    """

    def __init__(self, axes: str = "xyz", name: str | None = None):
        self._axes = _checked_axes(
            "EulerToRot",
            axes,
            (1, 2, 3),
            "one to three rotation axes, such as 'xyz' or 'ZXZ'",
        )
        super().__init__(name=name, axes=self._axes)

    def output_shape(self, *inputs):
        (angles,) = inputs
        n = len(self._axes)
        if tuple(angles.dim[-1:]) != (n,):
            _refuse_dim(
                self.name,
                angles,
                f"the angles about {self._axes!r}, {n} along its last dim axis",
                f"Give a stream of D=({n},), or of D=(k, {n}) for k rotations, "
                "or other axes.",
            )
        return angles.shape.replace(dim=(*angles.dim[:-1], 3, 3))

    def build_layer(self):
        return EulerToRotImpl(axes=self._axes, name=self.name)


@keras.saving.register_keras_serializable(package="nnodely")
class RotToEulerImpl(keras.layers.Layer):
    """The angles about ``axes`` of the rotations on the last two axes."""

    def __init__(self, axes: str, name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.axes = str(axes)

    def call(self, R):
        # Fixed axes are those of the body in the opposite order, so solve
        # R = R_i(a) R_j(b) R_k(c), with m the axis that is neither i nor j.
        order = ["xyz".index(axis) for axis in self.axes.lower()]
        fixed = self.axes.islower()
        i, j, k = reversed(order) if fixed else order
        m = 3 - i - j
        sign = 1.0 if (j - i) % 3 == 1 else -1.0
        atan2 = keras.ops.arctan2

        if k == i:
            a = atan2(R[..., j, i], -sign * R[..., m, i])
        else:
            a = atan2(-sign * R[..., j, m], R[..., m, m])
        # The rows j and m of R_i(a)^T R = R_j(b) R_k(c). Taking b and c from
        # them, not from R, gives back R where a is not determined too.
        cos, sin = keras.ops.cos(a)[..., None], sign * keras.ops.sin(a)[..., None]
        row_j = cos * R[..., j, :] + sin * R[..., m, :]
        row_m = cos * R[..., m, :] - sin * R[..., j, :]
        if k == i:
            b = atan2(-sign * row_m[..., i], R[..., i, i])
            c = atan2(-sign * row_j[..., m], row_j[..., j])
        else:
            b = atan2(sign * R[..., i, m], row_m[..., m])
            c = atan2(sign * row_j[..., i], row_j[..., j])
        return keras.ops.stack([c, b, a] if fixed else [a, b, c], -1)

    def get_config(self):
        return {**super().get_config(), "axes": self.axes}


class RotToEuler(Layer):
    r"""The Euler angles of a rotation matrix, such as roll, pitch and yaw.

    Syntax
    ------
    ``RotToEuler()(R)``
        The roll, pitch and yaw of the rotation ``R``, ``D=(3, 3)``:
        ``D=(3,)``.
    ``RotToEuler(axes)(R)``
        Its angles about ``axes``, such as ``"ZXZ"``.

    The axes are written as for :class:`EulerToRot`, which gives the rotation
    back.

    Parameters
    ----------
    axes : str, default "xyz"
        The axes of the rotations, three letters:

        - ``x``, ``y``, ``z`` for the fixed axes, ``X``, ``Y``, ``Z`` for
          those of the body, the two never mixed;
        - no axis twice in a row.

        The default, ``"xyz"``, is roll, pitch and yaw, as in a URDF.
    name : str or None, default None
        The name of the layer.

    Call arguments
    --------------
    R : Stream
        Rotations, 3x3 matrices along the last two dim axes: ``D=(3, 3)`` or
        ``D=(k, 3, 3)``, with any window and sequence.

    Returns
    -------
    Stream
        The angles (rad) in the order of ``axes``: ``Shape(S, T, (*K, 3))``
        for ``R`` of ``Shape(S, T, (*K, 3, 3))``. For example ``D=(2, 3, 3)``
        gives ``D=(2, 3)``.

    Raises
    ------
    TypeError
        If ``axes`` is not a string.
    ValueError
        If ``axes`` is no sequence of three axes ("axes is three rotation
        axes"), or ``R`` is not a stack of 3x3 matrices ("it reads rotations,
        3x3 matrices along its last two dim axes").

    See Also
    --------
    EulerToRot : The rotation of the angles.
    RotToQuat : The quaternion of a rotation.
    TransToRp : The rotation and the translation of a transform.
    Rad2Deg : Degrees from radians.

    Notes
    -----
    For ``"xyz"``, with roll :math:`\phi`, pitch :math:`\theta` and yaw
    :math:`\psi`:

    .. math:: \psi = \operatorname{atan2}(R_{21}, R_{11}), \qquad
              \theta = \operatorname{atan2}\left(-R_{31}, \sqrt{R_{11}^2 + R_{21}^2}\right), \qquad
              \phi = \operatorname{atan2}(R_{32}, R_{33})

    The first and the third angle are between :math:`-\pi` and :math:`\pi`.
    The second is between :math:`-\pi/2` and :math:`\pi/2` for three different
    axes, and between 0 and :math:`\pi` where the first is also the third.

    Basic Examples
    --------------
    The matrix that turns x to y is a yaw of 90 degrees:

    >>> import numpy as np
    >>> from nnodely import Input, Modely, Output, RotToEuler
    >>> R = Input("R", dim=(3, 3))
    >>> model = Modely("angles", inputs=[R], outputs=[Output("rpy", RotToEuler()(R))]).build()
    >>> turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    >>> np.round(model({"R": turn[None]})["rpy"], 3) + 0.0
    array([[0.   , 0.   , 1.571]], dtype=float32)

    Scope
    -----
    A stack of rotations gives a stack of angles; windows and sequences,
    dynamic ones too, are kept:

    >>> RotToEuler()(Input("Rs", dim=(2, 3, 3))).shape
    Shape(S=(), T=None, D=(2, 3))
    >>> RotToEuler()(Input("Rw", dim=(3, 3), tw=4, seq=5)).shape
    Shape(S=(5,), T=4, D=(3,))
    >>> RotToEuler()(Input("dynamic", dim=(3, 3), tw=1, seq=-1)).shape
    Shape(S=(dyn,), T=1, D=(3,))

    Options
    -------
    ``axes`` chooses the angles, here yaw, pitch and roll about the axes of
    the body:

    >>> model = Modely("ypr", inputs=[R], outputs=[Output("ypr", RotToEuler("ZYX")(R))]).build()
    >>> np.round(model({"R": turn[None]})["ypr"], 3) + 0.0
    array([[1.571, 0.   , 0.   ]], dtype=float32)

    ``name`` names the layer and the stream it returns:

    >>> RotToEuler(name="rpy")(R).name
    'rpy'

    Applications
    ------------
    The error of the attitude of a drone, as the roll, pitch and yaw from the
    one it has to the one asked for:

    >>> R_ref = Input("R_ref", dim=(3, 3))
    >>> error = Output("error", RotToEuler()(R.T @ R_ref))
    >>> model = Modely("control", inputs=[R, R_ref], outputs=[error]).build()
    >>> np.round(model({"R": np.eye(3)[None], "R_ref": turn[None]})["error"], 3) + 0.0
    array([[0.   , 0.   , 1.571]], dtype=float32)

    Properties & Relations
    ----------------------
    :class:`EulerToRot` with the same axes gives back the rotation:

    >>> from nnodely import EulerToRot
    >>> back = Output("back", EulerToRot("ZXZ")(RotToEuler("ZXZ")(R)))
    >>> model = Modely("back", inputs=[R], outputs=[back]).build()
    >>> bool(np.allclose(model({"R": turn[None]})["back"], turn, atol=1e-6))
    True

    Possible Issues
    ---------------
    Where the first and the third axis line up, only the sum or the
    difference of their angles is determined. It is at a pitch of 90 degrees
    for ``"xyz"``, and at a second angle of 0 or 180 degrees for ``"ZXZ"``.
    The angles still give back the rotation, but they jump nearby, and their
    gradient grows without limit or is not a number. To train through any
    attitude, compare the matrices or use :class:`RotToQuat`.

    An angle also jumps from :math:`\pi` to :math:`-\pi`: the difference of
    two angles is not always the angle between them.

    Every rotation needs three angles:

    >>> RotToEuler("z")
    Traceback (most recent call last):
        ...
    ValueError: RotToEuler: axes is three rotation axes, such as 'xyz' or 'ZXZ', got 'z'. Write lower case for fixed axes, upper case for the axes of the body, not both, and no axis twice in a row.

    The stream holds rotations, not transforms: take the rotation of a
    transform with :class:`TransToRp`.

    >>> RotToEuler()(Input("T", dim=(4, 4)))
    Traceback (most recent call last):
        ...
    ValueError: ...it reads rotations, 3x3 matrices along its last two dim axes, and 'T' has D=(4, 4). Give a stream of D=(3, 3), or of D=(k, 3, 3) for k of them.

    .. versionadded:: 2.1
    """

    def __init__(self, axes: str = "xyz", name: str | None = None):
        self._axes = _checked_axes(
            "RotToEuler", axes, (3,), "three rotation axes, such as 'xyz' or 'ZXZ'"
        )
        super().__init__(name=name, axes=self._axes)

    def output_shape(self, *inputs):
        (R,) = inputs
        _check_matrices(self.name, R, 3, "rotations")
        return R.shape.replace(dim=(*R.dim[:-2], 3))

    def build_layer(self):
        return RotToEulerImpl(axes=self._axes, name=self.name)


def _sum_of_squares(x):
    """The squared norms (..., 1) of the vectors (..., n)."""
    return keras.ops.sum(x * x, axis=-1, keepdims=True)


@keras.saving.register_keras_serializable(package="nnodely")
class QuatToRotImpl(keras.layers.Layer):
    """The rotations of the quaternions w, x, y, z along the last axis."""

    def call(self, q):
        w, v = q[..., :1], q[..., 1:]
        K = _skew(v)
        scale = (2.0 / _sum_of_squares(q))[..., None]
        turn = w[..., None] * K + keras.ops.matmul(K, K)
        return keras.ops.eye(3, dtype=turn.dtype) + scale * turn


class QuatToRot(Layer):
    r"""The rotation matrix of a quaternion.

    Syntax
    ------
    ``QuatToRot()(q)``
        The rotation of the quaternion ``q``, ``D=(4,)``: ``D=(3, 3)``.
    ``QuatToRot(name="R")(q)``
        The same, the layer named.

    The quaternion is in the order **w, x, y, z**, the scalar part first, as in
    MATLAB, PX4 and MuJoCo. ROS, SciPy and Eigen write it x, y, z, w: see
    Possible Issues to reorder it.

    The quaternion need not have norm 1: the layer divides it by its norm. So
    a trained quaternion always gives a rotation, with no constraint.

    Parameters
    ----------
    name : str or None, default None
        The name of the layer.

    Call arguments
    --------------
    q : Stream
        Quaternions w, x, y, z along the last dim axis: ``D=(4,)``, or
        ``D=(k, 4)`` for k of them, with any window and sequence.

    Returns
    -------
    Stream
        ``Shape(S, T, (*K, 3, 3))`` for ``q`` of ``Shape(S, T, (*K, 4))``. For
        example ``D=(2, 4)`` gives ``D=(2, 3, 3)``.

    Raises
    ------
    ValueError
        If the last dim axis of ``q`` is not of length 4 ("it reads
        quaternions, 4 values along its last dim axis").

    See Also
    --------
    RotToQuat : The quaternion of a rotation.
    EulerToRot : The rotation of Euler angles.
    RotVecToRot : The rotation of an axis times an angle.
    RpToTrans : The transform of a rotation and a translation.

    Notes
    -----
    With :math:`q = (w, v)` and :math:`v = (x, y, z)`:

    .. math:: R = 1 + \frac{2}{\|q\|^2} \left(w\,[v]_\times + [v]_\times^2\right)

    ``q`` and ``-q`` give the same rotation.

    Basic Examples
    --------------
    A turn of 90 degrees about z, whose half angle has equal sine and cosine:

    >>> import numpy as np
    >>> from nnodely import Input, Modely, Output, QuatToRot
    >>> q = Input("q", dim=4)
    >>> model = Modely("attitude", inputs=[q], outputs=[Output("R", QuatToRot()(q))]).build()
    >>> np.round(model({"q": np.array([[1.0, 0.0, 0.0, 1.0]])})["R"], 3) + 0.0
    array([[[ 0., -1.,  0.],
            [ 1.,  0.,  0.],
            [ 0.,  0.,  1.]]], dtype=float32)

    Scope
    -----
    A stack of quaternions gives a stack of matrices; windows and sequences,
    dynamic ones too, are kept:

    >>> QuatToRot()(Input("qs", dim=(2, 4))).shape
    Shape(S=(), T=None, D=(2, 3, 3))
    >>> QuatToRot()(Input("qw", dim=4, tw=4, seq=5)).shape
    Shape(S=(5,), T=4, D=(3, 3))
    >>> QuatToRot()(Input("dynamic", dim=4, tw=1, seq=-1)).shape
    Shape(S=(dyn,), T=1, D=(3, 3))

    Options
    -------
    ``name`` names the layer and the stream it returns:

    >>> QuatToRot(name="R")(q).name
    'R'

    Applications
    ------------
    The thrust of a drone, along its z axis, in the axes of the world. The
    drone is rolled by 90 degrees:

    >>> from nnodely import Constant
    >>> thrust = Constant("thrust", value=[0.0, 0.0, 10.0])
    >>> model = Modely("thrust", inputs=[q], outputs=[Output("f", QuatToRot()(q) @ thrust)]).build()
    >>> np.round(model({"q": np.array([[1.0, 1.0, 0.0, 0.0]])})["f"], 3) + 0.0
    array([[  0., -10.,   0.]], dtype=float32)

    Properties & Relations
    ----------------------
    :class:`RotToQuat` gives back a quaternion of norm 1 and positive w:

    >>> from nnodely import RotToQuat
    >>> model = Modely("back", inputs=[q], outputs=[Output("q", RotToQuat()(QuatToRot()(q)))]).build()
    >>> np.round(model({"q": np.array([[-4.0, 0.0, 0.0, -3.0]])})["q"], 3) + 0.0
    array([[0.8, 0. , 0. , 0.6]], dtype=float32)

    Having no setting, the layer is applied as it is made: ``QuatToRot(q)`` is
    ``QuatToRot()(q)``.

    >>> QuatToRot(q).shape
    Shape(S=(), T=None, D=(3, 3))

    Possible Issues
    ---------------
    A quaternion in the wrong order gives another rotation, and no error.
    Reorder one written x, y, z, w, as ROS and SciPy give it, before the layer,
    here a turn of 90 degrees about z:

    >>> from nnodely import Concatenate, Range, Select
    >>> xyzw = Input("xyzw", dim=4)
    >>> wxyz = Concatenate()([Select(3)(xyzw), Range(0, 3)(xyzw)])
    >>> model = Modely("reordered", inputs=[xyzw], outputs=[Output("R", QuatToRot()(wxyz))]).build()
    >>> np.round(model({"xyzw": np.array([[0.0, 0.0, 1.0, 1.0]])})["R"], 3) + 0.0
    array([[[ 0., -1.,  0.],
            [ 1.,  0.,  0.],
            [ 0.,  0.,  1.]]], dtype=float32)

    A quaternion of zeros has no rotation: the result is not a number. Start a
    trained one from ``[1.0, 0.0, 0.0, 0.0]``, not from zeros.

    The stream holds 4 values along its last dim axis:

    >>> QuatToRot()(Input("v", dim=3))
    Traceback (most recent call last):
        ...
    ValueError: ...it reads quaternions, 4 values along its last dim axis, and 'v' has D=(3,). Give a stream of D=(4,), or of D=(k, 4) for k of them.

    .. versionadded:: 2.1
    """

    def __init__(self, name: str | None = None):
        super().__init__(name=name)

    def output_shape(self, *inputs):
        (q,) = inputs
        if tuple(q.dim[-1:]) != (4,):
            _refuse_dim(
                self.name,
                q,
                "quaternions, 4 values along its last dim axis",
                "Give a stream of D=(4,), or of D=(k, 4) for k of them.",
            )
        return q.shape.replace(dim=(*q.dim[:-1], 3, 3))

    def build_layer(self):
        return QuatToRotImpl(name=self.name)


@keras.saving.register_keras_serializable(package="nnodely")
class RotToQuatImpl(keras.layers.Layer):
    """The quaternions w, x, y, z of the rotations on the last two axes, with
    w >= 0."""

    def call(self, R):
        ops = keras.ops
        r = [[R[..., i, j] for j in range(3)] for i in range(3)]
        x, y, z = r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]
        xy, xz, yz = r[0][1] + r[1][0], r[0][2] + r[2][0], r[1][2] + r[2][1]
        # Every row is 4 q_k q, for q_k = w, x, y, z, and every square 4 q_k²:
        # the row of the largest q_k is never near zero, whatever the rotation.
        squares = [
            1.0 + r[0][0] + r[1][1] + r[2][2],
            1.0 + r[0][0] - r[1][1] - r[2][2],
            1.0 - r[0][0] + r[1][1] - r[2][2],
            1.0 - r[0][0] - r[1][1] + r[2][2],
        ]
        rows = [
            [squares[0], x, y, z],
            [x, squares[1], xy, xz],
            [y, xy, squares[2], yz],
            [z, xz, yz, squares[3]],
        ]
        # Chosen by where: the argmax of Keras has no ONNX export.
        q, largest = ops.stack(rows[0], -1), squares[0]
        for row, square in zip(rows[1:], squares[1:]):
            q = ops.where((square > largest)[..., None], ops.stack(row, -1), q)
            largest = ops.maximum(square, largest)
        q = q / (2.0 * ops.sqrt(largest))[..., None]
        return ops.where(q[..., :1] < 0.0, -q, q)


class RotToQuat(Layer):
    r"""The quaternion of a rotation matrix.

    Syntax
    ------
    ``RotToQuat()(R)``
        The quaternion of the rotation ``R``, ``D=(3, 3)``: ``D=(4,)``.
    ``RotToQuat(name="q")(R)``
        The same, the layer named.

    The quaternion is in the order **w, x, y, z**, the scalar part first, as
    :class:`QuatToRot` reads it.

    The quaternion has norm 1. Of the two of a rotation, ``q`` and ``-q``, it
    is the one whose w is not negative.

    Parameters
    ----------
    name : str or None, default None
        The name of the layer.

    Call arguments
    --------------
    R : Stream
        Rotations, 3x3 matrices along the last two dim axes: ``D=(3, 3)`` or
        ``D=(k, 3, 3)``, with any window and sequence.

    Returns
    -------
    Stream
        The quaternions w, x, y, z: ``Shape(S, T, (*K, 4))`` for ``R`` of
        ``Shape(S, T, (*K, 3, 3))``. For example ``D=(2, 3, 3)`` gives
        ``D=(2, 4)``.

    Raises
    ------
    ValueError
        If ``R`` is not a stack of 3x3 matrices ("it reads rotations, 3x3
        matrices along its last two dim axes").

    See Also
    --------
    QuatToRot : The rotation of a quaternion.
    RotToEuler : The Euler angles of a rotation.
    TransToRp : The rotation and the translation of a transform.

    Notes
    -----
    For a turn by the angle :math:`\theta` about the axis :math:`u`:

    .. math:: w = \cos\frac{\theta}{2}, \qquad (x, y, z) = u \sin\frac{\theta}{2}

    Every rotation has a finite gradient, unlike with :class:`RotToEuler`.

    Basic Examples
    --------------
    The matrix that turns x to y is a turn of 90 degrees about z:

    >>> import numpy as np
    >>> from nnodely import Input, Modely, Output, RotToQuat
    >>> R = Input("R", dim=(3, 3))
    >>> model = Modely("quaternion", inputs=[R], outputs=[Output("q", RotToQuat()(R))]).build()
    >>> turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    >>> np.round(model({"R": turn[None]})["q"], 3) + 0.0
    array([[0.707, 0.   , 0.   , 0.707]], dtype=float32)

    Scope
    -----
    A stack of rotations gives a stack of quaternions; windows and sequences,
    dynamic ones too, are kept:

    >>> RotToQuat()(Input("Rs", dim=(2, 3, 3))).shape
    Shape(S=(), T=None, D=(2, 4))
    >>> RotToQuat()(Input("Rw", dim=(3, 3), tw=4, seq=5)).shape
    Shape(S=(5,), T=4, D=(4,))
    >>> RotToQuat()(Input("dynamic", dim=(3, 3), tw=1, seq=-1)).shape
    Shape(S=(dyn,), T=1, D=(4,))

    Options
    -------
    ``name`` names the layer and the stream it returns:

    >>> RotToQuat(name="q")(R).name
    'q'

    Applications
    ------------
    The angle between the attitude of a drone and the one asked for, from the
    w of the rotation between them:

    >>> from nnodely import Acos, Clamp, Select
    >>> R_ref = Input("R_ref", dim=(3, 3))
    >>> w = Select(0)(RotToQuat()(R.T @ R_ref))
    >>> angle = Output("angle", 2 * Acos()(Clamp(-1.0, 1.0)(w)))
    >>> model = Modely("error", inputs=[R, R_ref], outputs=[angle]).build()
    >>> np.round(model({"R": np.eye(3)[None], "R_ref": turn[None]})["angle"], 3)
    array([[1.571]], dtype=float32)

    Properties & Relations
    ----------------------
    :class:`QuatToRot` gives back the rotation:

    >>> from nnodely import QuatToRot
    >>> model = Modely("back", inputs=[R], outputs=[Output("R_back", QuatToRot()(RotToQuat()(R)))]).build()
    >>> bool(np.allclose(model({"R": turn[None]})["R_back"], turn, atol=1e-6))
    True

    Having no setting, the layer is applied as it is made: ``RotToQuat(R)`` is
    ``RotToQuat()(R)``.

    >>> RotToQuat(R).shape
    Shape(S=(), T=None, D=(4,))

    Possible Issues
    ---------------
    At a turn of 180 degrees w is 0, and the quaternion jumps to its opposite
    just beyond. To compare two attitudes, compare the matrices, or the
    absolute value of the product ``q1 @ q2``, 1 where they are the same.

    The stream holds rotations, not transforms: take the rotation of a
    transform with :class:`TransToRp`.

    >>> RotToQuat()(Input("T", dim=(4, 4)))
    Traceback (most recent call last):
        ...
    ValueError: ...it reads rotations, 3x3 matrices along its last two dim axes, and 'T' has D=(4, 4). Give a stream of D=(3, 3), or of D=(k, 3, 3) for k of them.

    .. versionadded:: 2.1
    """

    def __init__(self, name: str | None = None):
        super().__init__(name=name)

    def output_shape(self, *inputs):
        (R,) = inputs
        _check_matrices(self.name, R, 3, "rotations")
        return R.shape.replace(dim=(*R.dim[:-2], 4))

    def build_layer(self):
        return RotToQuatImpl(name=self.name)


@keras.saving.register_keras_serializable(package="nnodely")
class RotVecToRotImpl(keras.layers.Layer):
    """The rotations of the rotation vectors along the last axis."""

    def call(self, v):
        ops = keras.ops
        square = _sum_of_squares(v)[..., None]
        # sin(a)/a and (1 - cos(a))/a², by their series near zero, where the
        # square root has no gradient: the series is exact there in float32.
        near = square < 1e-4
        away = ops.where(near, ops.ones_like(square), square)
        angle = ops.sqrt(away)
        sine = ops.where(near, 1.0 - square / 6.0, ops.sin(angle) / angle)
        half = ops.sin(angle / 2.0)
        versine = ops.where(near, 0.5 - square / 24.0, 2.0 * half * half / away)
        K = _skew(v)
        return ops.eye(3, dtype=K.dtype) + sine * K + versine * ops.matmul(K, K)


class RotVecToRot(Layer):
    r"""The rotation matrix of a rotation vector, an axis times an angle.

    Syntax
    ------
    ``RotVecToRot()(v)``
        The rotation about the axis along ``v``, ``D=(3,)``, by its length in
        radians: ``D=(3, 3)``.
    ``RotVecToRot(name="R")(v)``
        The same, the layer named.

    It is the matrix exponential of ``Skew()(v)``, ``MatrixExp3`` of Modern
    Robotics and ``Rotation.from_rotvec`` of SciPy.

    Parameters
    ----------
    name : str or None, default None
        The name of the layer.

    Call arguments
    --------------
    v : Stream
        Rotation vectors (rad) along the last dim axis: ``D=(3,)``, or
        ``D=(k, 3)`` for k of them, with any window and sequence.

    Returns
    -------
    Stream
        ``Shape(S, T, (*K, 3, 3))`` for ``v`` of ``Shape(S, T, (*K, 3))``. For
        example ``D=(2, 3)`` gives ``D=(2, 3, 3)``.

    Raises
    ------
    ValueError
        If the last dim axis of ``v`` is not of length 3 ("it reads rotation
        vectors, 3 values along its last dim axis").

    See Also
    --------
    Skew : The matrix whose exponential it is.
    EulerToRot : The rotation of Euler angles.
    QuatToRot : The rotation of a quaternion.

    Notes
    -----
    Rodrigues' formula, with :math:`\theta = \|v\|`:

    .. math:: R = 1 + \frac{\sin\theta}{\theta}\, [v]_\times
              + \frac{1 - \cos\theta}{\theta^2}\, [v]_\times^2

    The gradient is finite everywhere, at :math:`v = 0` too: a trained vector
    can start from zeros, which is no rotation.

    Basic Examples
    --------------
    A turn of 90 degrees about z:

    >>> import numpy as np
    >>> from nnodely import Input, Modely, Output, RotVecToRot
    >>> v = Input("v", dim=3)
    >>> model = Modely("turn", inputs=[v], outputs=[Output("R", RotVecToRot()(v))]).build()
    >>> np.round(model({"v": np.array([[0.0, 0.0, np.pi / 2]])})["R"], 3) + 0.0
    array([[[ 0., -1.,  0.],
            [ 1.,  0.,  0.],
            [ 0.,  0.,  1.]]], dtype=float32)

    Scope
    -----
    A stack of vectors gives a stack of matrices; windows and sequences,
    dynamic ones too, are kept:

    >>> RotVecToRot()(Input("vs", dim=(2, 3))).shape
    Shape(S=(), T=None, D=(2, 3, 3))
    >>> RotVecToRot()(Input("vw", dim=3, tw=4, seq=5)).shape
    Shape(S=(5,), T=4, D=(3, 3))
    >>> RotVecToRot()(Input("dynamic", dim=3, tw=1, seq=-1)).shape
    Shape(S=(dyn,), T=1, D=(3, 3))

    Options
    -------
    ``name`` names the layer and the stream it returns:

    >>> RotVecToRot(name="R")(v).name
    'R'

    Applications
    ------------
    The attitude of a drone after a sample of 0.01 s, from the angular velocity
    its gyroscope reads, in the axes of the body:

    >>> R, w = Input("R", dim=(3, 3)), Input("w", dim=3)
    >>> after = Output("R_next", R @ RotVecToRot()(0.01 * w))
    >>> model = Modely("gyroscope", inputs=[R, w], outputs=[after]).build()
    >>> np.round(model({"R": np.eye(3)[None], "w": np.array([[0.0, 0.0, 10.0]])})["R_next"], 3) + 0.0
    array([[[ 0.995, -0.1  ,  0.   ],
            [ 0.1  ,  0.995,  0.   ],
            [ 0.   ,  0.   ,  1.   ]]], dtype=float32)

    Properties & Relations
    ----------------------
    The opposite vector gives the inverse rotation:

    >>> outputs = [Output("back", RotVecToRot()(-v)), Output("transposed", RotVecToRot()(v).T)]
    >>> result = Modely("inverse", inputs=[v], outputs=outputs).build()({"v": np.array([[0.1, 0.2, 0.3]])})
    >>> bool(np.allclose(result["back"], result["transposed"], atol=1e-6))
    True

    Having no setting, the layer is applied as it is made: ``RotVecToRot(v)``
    is ``RotVecToRot()(v)``.

    >>> RotVecToRot(v).shape
    Shape(S=(), T=None, D=(3, 3))

    Possible Issues
    ---------------
    Rotation vectors do not add up: turning by ``a``, then by ``b``, is not
    turning by ``a + b``, unless their axes are the same. Multiply the
    matrices.

    The vector is an axis times an angle, not Euler angles, which
    :class:`EulerToRot` reads. The two agree only for small angles, or about
    one axis.

    The stream holds 3 values along its last dim axis:

    >>> RotVecToRot()(Input("q", dim=4))
    Traceback (most recent call last):
        ...
    ValueError: ...it reads rotation vectors, 3 values along its last dim axis, and 'q' has D=(4,). Give a stream of D=(3,), or of D=(k, 3) for k of them.

    .. versionadded:: 2.1
    """

    def __init__(self, name: str | None = None):
        super().__init__(name=name)

    def output_shape(self, *inputs):
        (v,) = inputs
        if tuple(v.dim[-1:]) != (3,):
            _refuse_dim(
                self.name,
                v,
                "rotation vectors, 3 values along its last dim axis",
                "Give a stream of D=(3,), or of D=(k, 3) for k of them.",
            )
        return v.shape.replace(dim=(*v.dim, 3))

    def build_layer(self):
        return RotVecToRotImpl(name=self.name)


@keras.saving.register_keras_serializable(package="nnodely")
class TransInvImpl(keras.layers.Layer):
    """The inverses of homogeneous transforms."""

    def call(self, T):
        Rt = _T(T[..., :3, :3])
        return _rp_to_trans(Rt, -_mv(Rt, T[..., :3, 3]))


class TransInv(Layer):
    r"""The inverse of a homogeneous transform.

    Syntax
    ------
    ``TransInv()(T)``
        The inverse of the transform ``T``, ``D=(4, 4)``: ``D=(4, 4)``.
    ``TransInv(name="T_inv")(T)``
        The same, the layer named.

    Where ``T`` is the pose of b seen from a, the result is the pose of a
    seen from b. It is ``TransInv`` of Modern Robotics.

    Parameters
    ----------
    name : str or None, default None
        The name of the layer.

    Call arguments
    --------------
    T : Stream
        Homogeneous transforms, 4x4 matrices along the last two dim axes:
        ``D=(4, 4)`` or ``D=(k, 4, 4)``, with any window and sequence.

    Returns
    -------
    Stream
        ``Shape(S, T, D)``, that of the transforms: ``D=(2, 4, 4)`` gives
        ``D=(2, 4, 4)``.

    Raises
    ------
    ValueError
        If ``T`` is not a stack of 4x4 matrices ("it reads homogeneous
        transforms, 4x4 matrices along its last two dim axes").

    See Also
    --------
    Transpose : The inverse of a rotation, ``R.T``.
    MatMul : The composition of two transforms.
    TransToRp : The rotation and the translation of a transform.
    Adjoint : The matrix that moves a velocity from one frame to another.

    Notes
    -----
    .. math:: T^{-1} = \begin{bmatrix} R^T & -R^T p \\ 0 & 1 \end{bmatrix}

    It inverts no matrix: the transpose of a rotation is its inverse.

    Basic Examples
    --------------
    The inverse of a translation goes back:

    >>> import numpy as np
    >>> from nnodely import Input, Modely, Output, TransInv
    >>> T = Input("T", dim=(4, 4))
    >>> model = Modely("inverse", inputs=[T], outputs=[Output("T_inv", TransInv()(T))]).build()
    >>> pose = np.eye(4)
    >>> pose[:3, 3] = [1.0, 2.0, 3.0]
    >>> model({"T": pose[None]})["T_inv"] + 0.0
    array([[[ 1.,  0.,  0., -1.],
            [ 0.,  1.,  0., -2.],
            [ 0.,  0.,  1., -3.],
            [ 0.,  0.,  0.,  1.]]], dtype=float32)

    Scope
    -----
    A stack of transforms; windows and sequences, dynamic ones too, are kept:

    >>> TransInv()(Input("Ts", dim=(2, 4, 4))).shape
    Shape(S=(), T=None, D=(2, 4, 4))
    >>> TransInv()(Input("Tw", dim=(4, 4), tw=4, seq=5)).shape
    Shape(S=(5,), T=4, D=(4, 4))
    >>> TransInv()(Input("dynamic", dim=(4, 4), tw=1, seq=-1)).shape
    Shape(S=(dyn,), T=1, D=(4, 4))

    Options
    -------
    ``name`` names the layer and the stream it returns:

    >>> TransInv(name="T_inv")(T).name
    'T_inv'

    Applications
    ------------
    The pose of a vehicle seen from the one that follows it, from the poses of
    both in the world. The follower is at x = 1 m, the leader at x = 6 m:

    >>> follower, leader = Input("follower", dim=(4, 4)), Input("leader", dim=(4, 4))
    >>> seen = Output("seen", TransInv()(follower) @ leader)
    >>> model = Modely("platoon", inputs=[follower, leader], outputs=[seen]).build()
    >>> behind, ahead = np.eye(4), np.eye(4)
    >>> behind[0, 3], ahead[0, 3] = 1.0, 6.0
    >>> model({"follower": behind[None], "leader": ahead[None]})["seen"][0, :3, 3]
    array([5., 0., 0.], dtype=float32)

    Properties & Relations
    ----------------------
    The product with the transform is the identity:

    >>> model = Modely("identity", inputs=[T], outputs=[Output("I", TransInv()(T) @ T)]).build()
    >>> bool(np.allclose(model({"T": pose[None]})["I"], np.eye(4)))
    True

    Having no setting, the layer is applied as it is made: ``TransInv(T)`` is
    ``TransInv()(T)``.

    >>> TransInv(T).shape
    Shape(S=(), T=None, D=(4, 4))

    Possible Issues
    ---------------
    It inverts rigid transforms only: a matrix whose 3x3 block is no rotation,
    such as one that scales, gets a wrong inverse, and no error.

    A rotation is no transform. Its inverse is its transpose, ``R.T``:

    >>> TransInv()(Input("R", dim=(3, 3)))
    Traceback (most recent call last):
        ...
    ValueError: ...it reads homogeneous transforms, 4x4 matrices along its last two dim axes, and 'R' has D=(3, 3). Give a stream of D=(4, 4), or of D=(k, 4, 4) for k of them.

    .. versionadded:: 2.1
    """

    def __init__(self, name: str | None = None):
        super().__init__(name=name)

    def output_shape(self, *inputs):
        (T,) = inputs
        _check_matrices(self.name, T, 4, "homogeneous transforms")
        return T.shape

    def build_layer(self):
        return TransInvImpl(name=self.name)


@keras.saving.register_keras_serializable(package="nnodely")
class AdjointImpl(keras.layers.Layer):
    """The 6x6 adjoints of homogeneous transforms, linear part first."""

    def call(self, T):
        ops = keras.ops
        R = T[..., :3, :3]
        shift = ops.matmul(_skew(T[..., :3, 3]), R)
        top = ops.concatenate([R, shift], -1)
        return ops.concatenate([top, ops.concatenate([ops.zeros_like(R), R], -1)], -2)


class Adjoint(Layer):
    r"""The matrix that moves a velocity from one frame to another.

    Syntax
    ------
    ``Adjoint()(T)``
        The adjoint of the transform ``T``, ``D=(4, 4)``: ``D=(6, 6)``.
    ``Adjoint(name="Ad")(T)``
        The same, the layer named.

    Take two frames, a and b, fixed to one body, and ``T`` the pose of b seen
    from a. Then:

    - ``Adjoint()(T) @ V_b`` is ``V_a``, the velocity at a in the axes of a,
      from that at b in the axes of b;
    - ``Adjoint()(T).T @ F_a`` is ``F_b``, the force and the torque at b, from
      those at a.

    Both have the linear part first: a velocity is ``(v, w)``, a force ``(f,
    torque)``. It is the order of ROS and Pinocchio.

    Parameters
    ----------
    name : str or None, default None
        The name of the layer.

    Call arguments
    --------------
    T : Stream
        Homogeneous transforms, 4x4 matrices along the last two dim axes:
        ``D=(4, 4)`` or ``D=(k, 4, 4)``, with any window and sequence.

    Returns
    -------
    Stream
        ``Shape(S, T, (*K, 6, 6))`` for ``T`` of ``Shape(S, T, (*K, 4, 4))``.
        For example ``D=(2, 4, 4)`` gives ``D=(2, 6, 6)``.

    Raises
    ------
    ValueError
        If ``T`` is not a stack of 4x4 matrices ("it reads homogeneous
        transforms, 4x4 matrices along its last two dim axes").

    See Also
    --------
    TransInv : The inverse of a transform.
    Skew : The matrix of a cross product.
    RpToTrans : The transform of a rotation and a translation.

    Notes
    -----
    .. math:: \mathrm{Ad}_T = \begin{bmatrix} R & [p]_\times R \\ 0 & R \end{bmatrix},
              \qquad \begin{bmatrix} v_a \\ \omega_a \end{bmatrix} =
              \begin{bmatrix} R\, v_b + p \times R\, \omega_b \\ R\, \omega_b \end{bmatrix}

    Basic Examples
    --------------
    A sensor b, 1 m along x from the centre a of a body that turns about it at
    2 rad/s. The sensor moves along y at 2 m/s, the centre stays still:

    >>> import numpy as np
    >>> from nnodely import Adjoint, Input, Modely, Output
    >>> T, V_b = Input("T", dim=(4, 4)), Input("V_b", dim=6)
    >>> V_a = Output("V_a", Adjoint()(T) @ V_b)
    >>> model = Modely("velocity", inputs=[T, V_b], outputs=[V_a]).build()
    >>> pose = np.eye(4)
    >>> pose[:3, 3] = [1.0, 0.0, 0.0]
    >>> model({"T": pose[None], "V_b": np.array([[0.0, 2.0, 0.0, 0.0, 0.0, 2.0]])})["V_a"] + 0.0
    array([[0., 0., 0., 0., 0., 2.]], dtype=float32)

    Scope
    -----
    A stack of transforms gives a stack of matrices; windows and sequences,
    dynamic ones too, are kept:

    >>> Adjoint()(Input("Ts", dim=(2, 4, 4))).shape
    Shape(S=(), T=None, D=(2, 6, 6))
    >>> Adjoint()(Input("Tw", dim=(4, 4), tw=4, seq=5)).shape
    Shape(S=(5,), T=4, D=(6, 6))
    >>> Adjoint()(Input("dynamic", dim=(4, 4), tw=1, seq=-1)).shape
    Shape(S=(dyn,), T=1, D=(6, 6))

    Options
    -------
    ``name`` names the layer and the stream it returns:

    >>> Adjoint(name="Ad")(T).name
    'Ad'

    Applications
    ------------
    The torque that a rotor of a drone gives about its centre of mass. The
    rotor pushes up with 5 N, 1 m along x from the centre. The centre seen
    from the rotor is the inverse of the pose of the rotor:

    >>> from nnodely import TransInv
    >>> F_rotor = Input("F_rotor", dim=6)
    >>> F_centre = Output("F_centre", Adjoint()(TransInv()(T)).T @ F_rotor)
    >>> model = Modely("rotor", inputs=[T, F_rotor], outputs=[F_centre]).build()
    >>> model({"T": pose[None], "F_rotor": np.array([[0.0, 0.0, 5.0, 0.0, 0.0, 0.0]])})["F_centre"] + 0.0
    array([[ 0.,  0.,  5.,  0., -5.,  0.]], dtype=float32)

    Properties & Relations
    ----------------------
    The adjoint of a product is the product of the adjoints:

    >>> A, B = Input("A", dim=(4, 4)), Input("B", dim=(4, 4))
    >>> outputs = [Output("of_product", Adjoint()(A @ B)), Output("product", Adjoint()(A) @ Adjoint()(B))]
    >>> result = Modely("same", inputs=[A, B], outputs=outputs).build()({"A": pose[None], "B": pose[None]})
    >>> bool(np.allclose(result["of_product"], result["product"]))
    True

    Having no setting, the layer is applied as it is made: ``Adjoint(T)`` is
    ``Adjoint()(T)``.

    >>> Adjoint(T).shape
    Shape(S=(), T=None, D=(6, 6))

    Possible Issues
    ---------------
    Modern Robotics and Featherstone put the angular part first. Swap the two
    halves of a vector that comes from there.

    The two frames are fixed to one body: the adjoint does not add the
    velocity of one frame relative to the other.

    A rotation is no transform. Give it a translation with
    :class:`RpToTrans`:

    >>> Adjoint()(Input("R", dim=(3, 3)))
    Traceback (most recent call last):
        ...
    ValueError: ...it reads homogeneous transforms, 4x4 matrices along its last two dim axes, and 'R' has D=(3, 3). Give a stream of D=(4, 4), or of D=(k, 4, 4) for k of them.

    .. versionadded:: 2.1
    """

    def __init__(self, name: str | None = None):
        super().__init__(name=name)

    def output_shape(self, *inputs):
        (T,) = inputs
        _check_matrices(self.name, T, 4, "homogeneous transforms")
        return T.shape.replace(dim=(*T.dim[:-2], 6, 6))

    def build_layer(self):
        return AdjointImpl(name=self.name)
