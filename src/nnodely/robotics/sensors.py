"""What the sensors fixed to a robot read."""

from __future__ import annotations

import keras

from nnodely.layers.parameter import Constant, Parameter
from nnodely.layers.transforms import _T, _cross, _mv, _split
from nnodely.robotics.algorithms import _local_pose, _motions
from nnodely.robotics.base import _FrameLayer, _RobotImpl
from nnodely.robotics.robot import Robot


@keras.saving.register_keras_serializable(package="nnodely.robotics")
class ImuImpl(_RobotImpl):
    _streams = 3
    _inertias = False

    def compute(self, bodies, streams, rows):
        q, qd, qdd = streams[:3]
        tree = self.tree
        body = tree.frames[self.frame][0]  # type: ignore[index]
        R_l, p_l = _local_pose(tree, self.frame, *rows)  # type: ignore[arg-type]
        if self.point is not None:
            p_l = p_l + _mv(R_l, streams[3])
        zero = keras.ops.zeros_like(keras.ops.expand_dims(q[..., 0], -1) + p_l)
        if body < 0:
            # On the root: still, the accelerometer reads the gravity alone.
            gyro, specific = zero, zero + self.base[3:]
        else:
            # The root accelerates upwards by the gravity: every acceleration
            # is the true one minus the gravity, what an accelerometer reads.
            _, v, a = _motions(tree, self.base, q, qd, qdd)
            w, linear = _split(v[body])
            dw, dlinear = _split(a[body])
            # A spatial acceleration is that of the point at the origin less
            # w x v: the classical acceleration of the point p_l of the body.
            specific = dlinear + _cross(dw, p_l) + _cross(w, linear + _cross(w, p_l))
            # One angular velocity for all the points of the frame.
            gyro = w + keras.ops.zeros_like(specific)
        return keras.ops.concatenate(
            [_mv(_T(R_l), gyro), _mv(_T(R_l), specific)], axis=-1
        )


class Imu(_FrameLayer):
    r"""The readings of an inertial measurement unit fixed to a frame.

    Syntax
    ------
    ``Imu(robot, frame)([q, qd, qdd])``
        The readings of a unit at ``frame`` at the positions ``q``, the
        velocities ``qd`` and the accelerations ``qdd``: ``D=(6,)``, the
        gyroscope first.
    ``Imu(robot, frame, point=r)([q, qd, qdd])``
        The readings of a unit at the point ``r`` fixed to the frame:
        ``D=(6,)``; at k points, ``r`` of shape (k, 3): ``D=(k, 6)``.
    ``Imu(robot, frame)({"q": q, "qd": qd, "qdd": qdd})``
        The same, the streams given by name.

    The gyroscope reads the angular velocity, and the accelerometer the
    acceleration minus the gravity. Both are in the axes of the frame, at its
    origin or at a point fixed to it.

    At rest the accelerometer reads the gravity reversed: 9.81 m/s² upwards
    under the default gravity of :class:`Robot`.

    Parameters
    ----------
    robot : Robot
        The robot, whose kinematic parameters and gravity the layer computes
        with.
    frame : str
        The frame the unit is fixed to, one of ``robot.links``; ``"ee"``
        for the end effector of a robot of joint types.
    point : array of shape (3,) or (k, 3), Parameter, Constant or None, default None
        A point fixed to the frame, its coordinates in the axes of the frame,
        or k of them, for one result each. Values make a Parameter
        ``<name>_point``, which training moves: give a Constant for a point
        that stays. None for the origin of the frame.
    rotation, translation : Parameter, Constant or None, default None
        Kinematic parameters to compute with instead of those of the robot, of
        the shapes of ``robot.rotation`` and ``robot.translation``;
        None for those of the robot.
    name : str or None, default None
        The name of the layer, and the prefix of the Parameter that values of
        ``point`` make.

    Call arguments
    --------------
    q : Stream
        The joint positions (rad, m), one feature per joint in the order of
        ``robot.joints``: ``D=(ndof,)``.
    qd : Stream
        The joint velocities, one feature per joint in the order of
        ``robot.joints``: ``D=(ndof,)``.
    qdd : Stream
        The joint accelerations, one feature per joint in the order of
        ``robot.joints``: ``D=(ndof,)``.
    All of one window and one sequence, or none. The call takes them in a
    list, in this order, or in a dict by name.

    Returns
    -------
    Stream
        The readings, the gyroscope first: ``Shape(S, T, (6,))`` for ``q`` of ``Shape(S, T, (ndof,))``;
        with k points, ``Shape(S, T, (k, 6))``. A robot of 6 joints at
        ``q`` of ``Shape(S=(), T=1, D=(6,))`` gives ``Shape(S=(), T=1, (6,))``.

    Raises
    ------
    ValueError
        If ``frame`` is no frame of the robot ("is no frame of
        'robot'; its frames are [...]"), if ``point`` is neither of shape (3,)
        nor (k, 3), or if a joint stream is not ``D=(ndof,)``.
    TypeError
        If ``point`` is a stream the model computes, not a Parameter or a
        Constant ("Give a Parameter or a Constant").

    See Also
    --------
    FrameAcceleration : The acceleration without the gravity.
    FrameVelocity : The angular velocity in other axes.

    Notes
    -----
    In the axes of the frame, rotation :math:`R` in the root:

    .. math:: \omega_{\text{gyro}} = R^T \omega, \qquad
              a_{\text{acc}} = R^T (a - \mathbf{g})

    with :math:`a` the acceleration of the point and :math:`\mathbf{g}` the
    gravity of the robot. A unit mounted turned on the frame reads
    :math:`R_m^T` of these: compose it with ``@``.

    Basic Examples
    --------------
    A pendulum turning about z, its end 1 m below the pivot, at rest, then
    turning at 2 rad/s through its lowest point: the accelerometer reads the
    gravity reversed, then also the centripetal acceleration, 4 m/s² towards
    the pivot.

    >>> import numpy as np
    >>> from nnodely import Constant, Input, Modely, Output
    >>> from nnodely.robotics import Robot, RobotDef, Imu
    >>> T = np.eye(4)
    >>> T[:3, 3] = [0.0, -1.0, 0.0]
    >>> d = RobotDef.from_types("R", ee=T)
    >>> pendulum = Robot(d, rotation=d.rotation, translation=d.translation, gravity=(0.0, -9.81, 0.0))
    >>> pendulum.links
    ['base', 'link1', 'ee']
    >>> q, qd, qdd = (Input(k, dim=1) for k in ("q", "qd", "qdd"))
    >>> imu = Output("imu", Imu(pendulum, "ee")([q, qd, qdd]))
    >>> model = Modely("pendulum", inputs=[q, qd, qdd], outputs=[imu]).build()
    >>> data = {"q": np.array([[0.0], [0.0]]), "qd": np.array([[0.0], [2.0]]), "qdd": np.array([[0.0], [0.0]])}
    >>> np.round(model(data)["imu"], 4) + 0.0
    array([[ 0.  ,  0.  ,  0.  ,  0.  ,  9.81,  0.  ],
           [ 0.  ,  0.  ,  2.  ,  0.  , 13.81,  0.  ]], dtype=float32)

    Scope
    -----
    A window and a sequence are kept, every sample computed alone:

    >>> q_w, qd_w, qdd_w = (Input(k, dim=1, tw=3, seq=4) for k in ("q_w", "qd_w", "qdd_w"))
    >>> Imu(pendulum, "ee")([q_w, qd_w, qdd_w]).shape
    Shape(S=(4,), T=3, D=(6,))

    Options
    -------
    ``point`` places the unit on the frame. Values make a Parameter, so that
    training finds where the unit is mounted:

    >>> unit = Imu(pendulum, "link1", point=[0.0, -0.8, 0.0], name="unit")([q, qd, qdd])
    >>> [p.name for p in Modely("unit", inputs=[q, qd, qdd], outputs=[Output("imu", unit)]).parameters]
    ['robot_rotation', 'robot_translation', 'unit_point']

    Applications
    ------------
    A real unit adds a bias to every reading. As a Parameter, it is learned
    with the robot:

    >>> from nnodely import Parameter
    >>> bias = Parameter("bias", value=[0.0, 0.0, 0.1, 0.0, 0.0, 0.0])
    >>> reading = Output("reading", Imu(pendulum, "ee")([q, qd, qdd]) + bias)
    >>> model = Modely("biased", inputs=[q, qd, qdd], outputs=[reading]).build()
    >>> np.round(model(data)["reading"], 4) + 0.0
    array([[ 0.  ,  0.  ,  0.1 ,  0.  ,  9.81,  0.  ],
           [ 0.  ,  0.  ,  2.1 ,  0.  , 13.81,  0.  ]], dtype=float32)

    Properties & Relations
    ----------------------
    The accelerometer reads the acceleration of :class:`FrameAcceleration`,
    in the axes of the frame, less the gravity: the difference is the
    9.81 m/s² of the gravity reversed, in the axes of the pendulum turned by
    0.4 rad, :math:`9.81 (\sin 0.4, \cos 0.4, 0)`.

    >>> from nnodely import Range
    >>> from nnodely.robotics import FrameAcceleration
    >>> a = Range(0, 3)(FrameAcceleration(pendulum, "ee", axes="frame")([q, qd, qdd]))
    >>> outputs = [Output("acc", Range(3, 6)(Imu(pendulum, "ee")([q, qd, qdd]))), Output("a", a)]
    >>> result = Modely("same", inputs=[q, qd, qdd], outputs=outputs).build()(
    ...     {"q": np.array([[0.4]]), "qd": np.array([[1.5]]), "qdd": np.array([[-0.5]])})
    >>> np.round(result["acc"] - result["a"], 3) + 0.0
    array([[3.82 , 9.036, 0.   ]], dtype=float32)

    Possible Issues
    ---------------
    A frame is named as the robot names it; ``robot.links`` lists them:

    >>> Imu(pendulum, "hand")
    Traceback (most recent call last):
        ...
    ValueError: Imu: frame 'hand' is no frame of 'robot'; its frames are ['base', 'link1', 'ee'].

    A point is a weight of the layer, values, a Parameter or a Constant, not
    a stream the model computes. For a point that changes with the inputs,
    compose the pose with it: ``R @ r + p``, ``R, p = TransToRp()(T)``.

    >>> Imu(pendulum, "link1", point=Input("r", dim=3))
    Traceback (most recent call last):
        ...
    TypeError: Imu: point is ...; 'r' is a stream the model computes. Give a Parameter or a Constant.

    .. versionadded:: 2.1
    """

    _streams = ("q", "qd", "qdd")
    _impl = ImuImpl

    def __init__(
        self,
        robot: Robot | dict,
        frame: str,
        point=None,
        rotation: Parameter | Constant | bool | None = None,
        translation: Parameter | Constant | bool | None = None,
        name: str | None = None,
    ):
        super().__init__(robot, frame, point, rotation, translation, name)

    def _out_dim(self):
        return (6,)
