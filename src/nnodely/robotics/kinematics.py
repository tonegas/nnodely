"""The pose, the Jacobian and the motion of a frame of a robot."""

from __future__ import annotations

from enum import StrEnum

import keras

from nnodely.layers.parameter import Constant, Parameter
from nnodely.layers.transforms import _T, _in_axes, _mv, _rp_to_trans
from nnodely.robotics.algorithms import _axes, _placed, _point_jacobian, _poses
from nnodely.robotics.base import _FrameLayer, _RobotImpl
from nnodely.robotics.robot import Robot


class _FrameImpl(_RobotImpl):
    """A computation about a point of a frame, relative to a reference."""

    _inertias = False

    def placed(self, streams, rows):
        """The poses of the bodies, the rotation of the frame and the
        position of its points in the root frame, and the rotation and the
        origin of the reference (None for the root)."""
        q = streams[0]
        zero = keras.ops.zeros_like(q[..., 0])
        poses = _poses(self.tree, q)
        point = streams[self._streams] if self.point is not None else None
        R, x = _placed(self.tree, poses, self.frame, zero, rows, point)  # type: ignore[arg-type]
        if self.reference is None:
            return poses, R, x, None
        return poses, R, x, _placed(self.tree, poses, self.reference, zero, rows)

    def relative(self, R, x, reference):
        """The rotation and the position of the point seen from the
        reference, in its axes."""
        if reference is None:
            return R, x
        R_r, o_r = reference
        return keras.ops.matmul(_T(R_r), R), _mv(_T(R_r), x - o_r)

    def jacobians(self, streams, rows, derivative=False):
        """The Jacobian of the points relative to the reference, and with
        ``derivative`` its time derivative, in the axes of the reference, and
        the rotation of the frame relative to it."""
        poses, R, x, reference = self.placed(streams, rows)
        qd = streams[1] if derivative else None
        tree = self.tree
        body = tree.frames[self.frame][0]  # type: ignore[index]
        ref = -1 if self.reference is None else tree.frames[self.reference][0]
        J, J_dot = _point_jacobian(tree, poses, _axes(tree, poses), body, x, ref, qd)
        R_rel = R
        if reference is not None:
            J = _in_axes(reference[0], J)
            J_dot = None if J_dot is None else _in_axes(reference[0], J_dot)
            R_rel = keras.ops.matmul(_T(reference[0]), R)
        return J, J_dot, R_rel

    def expressed(self, R_rel, motion):
        """``motion`` (..., 6) in the axes asked for: those of the
        reference, as it is, or those of the frame."""
        return motion if self.axes == "reference" else _in_axes(R_rel, motion)


@keras.saving.register_keras_serializable(package="nnodely.robotics")
class ForwardKinematicsImpl(_FrameImpl):
    def compute(self, bodies, streams, rows):
        _, R, x, reference = self.placed(streams, rows)
        return _rp_to_trans(*self.relative(R, x, reference))


@keras.saving.register_keras_serializable(package="nnodely.robotics")
class JacobianImpl(_FrameImpl):
    def compute(self, bodies, streams, rows):
        return self.jacobians(streams, rows)[0]


@keras.saving.register_keras_serializable(package="nnodely.robotics")
class JacobianDotImpl(_FrameImpl):
    _streams = 2

    def compute(self, bodies, streams, rows):
        return self.jacobians(streams, rows, derivative=True)[1]


@keras.saving.register_keras_serializable(package="nnodely.robotics")
class FrameVelocityImpl(_FrameImpl):
    _streams = 2

    def compute(self, bodies, streams, rows):
        J, _, R_rel = self.jacobians(streams, rows)
        return self.expressed(R_rel, _mv(J, streams[1]))


@keras.saving.register_keras_serializable(package="nnodely.robotics")
class FrameAccelerationImpl(_FrameImpl):
    _streams = 3

    def compute(self, bodies, streams, rows):
        J, J_dot, R_rel = self.jacobians(streams, rows, derivative=True)
        motion = _mv(J, streams[2]) + _mv(J_dot, streams[1])  # type: ignore[arg-type]
        return self.expressed(R_rel, motion)


class FrameAxes(StrEnum):
    r"""The axes in which a layer gives the motion of a frame.

    They are the ``axes`` of :class:`FrameVelocity` and
    :class:`FrameAcceleration`.

    A member is also the string of its value: ``FrameAxes.FRAME`` and
    ``"frame"`` are the same ``axes``. Messages, reprs and saved models
    write the string.

    Attributes
    ----------
    REFERENCE : str
        ``"reference"``: the axes of the reference frame, the root's by
        default.
    FRAME : str
        ``"frame"``: the axes of the frame itself, as a sensor fixed to it
        reads the motion.

    See Also
    --------
    FrameVelocity : Its ``axes`` setting.
    FrameAcceleration : Its ``axes`` setting.

    Basic Examples
    --------------
    A robot of two revolute joints. ``links`` lists its frames, named by
    default from the fixed base to the end effector, ``ee``:

    >>> from nnodely import Input
    >>> from nnodely.robotics import FrameAxes, FrameVelocity, Robot, RobotDef
    >>> robot = Robot(RobotDef.from_types("RR"))
    >>> robot.links
    ['base', 'link1', 'link2', 'ee']

    The velocity of ``ee`` in the axes of ``base``, which stay still:

    >>> q, qd = Input("q", dim=2), Input("qd", dim=2)
    >>> v_base = FrameVelocity(robot, "ee", axes=FrameAxes.REFERENCE)([q, qd])

    The same velocity in the axes of ``ee``, which turn with it:

    >>> v_ee = FrameVelocity(robot, "ee", axes=FrameAxes.FRAME)([q, qd])

    .. versionadded:: 2.1
    """

    REFERENCE = "reference"
    FRAME = "frame"


class _RelativeLayer(_FrameLayer):
    """A kinematic layer about one frame, seen from another."""

    def __init__(
        self,
        robot: Robot | dict,
        frame: str,
        point=None,
        reference: str | None = None,
        rotation: Parameter | Constant | bool | None = None,
        translation: Parameter | Constant | bool | None = None,
        name: str | None = None,
    ):
        super().__init__(
            robot, frame, point, rotation, translation, name, reference=reference
        )


class _MotionLayer(_FrameLayer):
    """The motion of a frame, seen from another, in the axes of either."""

    def __init__(
        self,
        robot: Robot | dict,
        frame: str,
        point=None,
        reference: str | None = None,
        axes: FrameAxes | str = FrameAxes.REFERENCE,
        rotation: Parameter | Constant | bool | None = None,
        translation: Parameter | Constant | bool | None = None,
        name: str | None = None,
    ):
        try:
            axes = FrameAxes(axes)
        except ValueError:
            names = sorted(member.value for member in FrameAxes)
            raise ValueError(
                f"{type(self).__name__}: axes must be one of {names}, got {axes!r}."
            ) from None
        super().__init__(
            robot,
            frame,
            point,
            rotation,
            translation,
            name,
            reference=reference,
            axes=str(axes),
        )


class ForwardKinematics(_RelativeLayer):
    r"""The pose of a link frame, as a 4x4 homogeneous transform.

    Syntax
    ------
    ``ForwardKinematics(robot, frame)(q)``
        The pose of the link ``frame`` at ``q``: ``D=(4, 4)``.
    ``ForwardKinematics(robot, frame, point=r)(q)``
        The pose of the frame moved to the point ``r`` fixed to it:
        ``D=(4, 4)``; at k points, ``r`` of shape (k, 3): ``D=(k, 4, 4)``.
    ``ForwardKinematics(robot, frame, reference=other)(q)``
        The pose relative to the frame ``other``, in its axes.

    The pose is in the root frame, or in another, ``reference``.

    Parameters
    ----------
    robot : Robot
        The robot, whose kinematic parameters the layer computes with.
    frame : str
        The frame, one of ``robot.links``; ``"ee"`` for the end effector
        of a robot of joint types.
    point : array of shape (3,) or (k, 3), Parameter, Constant or None, default None
        A point fixed to the frame, its coordinates in the axes of the frame,
        or k of them, for one result each. Values make a Parameter
        ``<name>_point``, which training moves: give a Constant for a point
        that stays. None for the origin of the frame.
    reference : str or None, default None
        The frame the result is seen from, one of ``robot.links``: it is
        relative to that frame and in its axes. None for the root frame.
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
    With any window and sequence, or none.

    Returns
    -------
    Stream
        The pose: ``Shape(S, T, (4, 4))`` for ``q`` of ``Shape(S, T, (ndof,))``;
        with k points, ``Shape(S, T, (k, 4, 4))``. A robot of 6 joints at
        ``q`` of ``Shape(S=(), T=1, D=(6,))`` gives ``Shape(S=(), T=1, (4, 4))``.

    Raises
    ------
    ValueError
        If ``frame`` or ``reference`` is no frame of the robot ("is no frame of
        'robot'; its frames are [...]"), if ``point`` is neither of shape (3,)
        nor (k, 3), or if a joint stream is not ``D=(ndof,)``.
    TypeError
        If ``point`` is a stream the model computes, not a Parameter or a
        Constant ("Give a Parameter or a Constant").

    See Also
    --------
    :class:`~nnodely.TransToRp` : The rotation and the position of a pose.
    Jacobian : The velocity of the frame from the joint velocities.
    FrameVelocity : The velocity of the frame.

    Notes
    -----
    The pose is the product of the transforms of the chain from the root to
    the frame: for each joint, its fixed frame
    (``robot.rotation``, ``robot.translation``) and its motion, a
    turn about z for a revolute joint, a slide along z for a prismatic one.
    With a reference, :math:`T = T_{\text{reference}}^{-1}\, T_{\text{frame}}`.

    Basic Examples
    --------------
    A pendulum turning about z, its end 1 m along -y, turned by a quarter of
    a turn: the end moves to +x, its axes turned with it.

    >>> import numpy as np
    >>> from nnodely import Constant, Input, Modely, Output
    >>> from nnodely.robotics import Robot, RobotDef, ForwardKinematics
    >>> T = np.eye(4)
    >>> T[:3, 3] = [0.0, -1.0, 0.0]
    >>> d = RobotDef.from_types("R", ee=T)
    >>> pendulum = Robot(d, rotation=d.rotation, translation=d.translation, gravity=(0.0, -9.81, 0.0))
    >>> pendulum.links
    ['base', 'link1', 'ee']
    >>> q = Input("q", dim=1)
    >>> pose = Output("pose", ForwardKinematics(pendulum, "ee")(q))
    >>> model = Modely("pendulum", inputs=[q], outputs=[pose]).build()
    >>> np.round(model({"q": np.array([[np.pi / 2]])})["pose"], 3) + 0.0
    array([[[ 0., -1.,  0.,  1.],
            [ 1.,  0.,  0.,  0.],
            [ 0.,  0.,  1.,  0.],
            [ 0.,  0.,  0.,  1.]]], dtype=float32)

    Scope
    -----
    A window and a sequence are kept, every sample computed alone:

    >>> ForwardKinematics(pendulum, "ee")(Input("q_w", dim=1, tw=3, seq=4)).shape
    Shape(S=(4,), T=3, D=(4, 4))

    Options
    -------
    ``point`` places points fixed to the frame, one pose each: here the
    middle and the end of the pendulum, fixed to ``link1``.

    >>> points = Constant("points", value=[[0.0, -0.5, 0.0], [0.0, -1.0, 0.0]])
    >>> poses = ForwardKinematics(pendulum, "link1", point=points)(q)
    >>> poses.shape
    Shape(S=(), T=None, D=(2, 4, 4))

    Values make a Parameter, which training moves, as for the position of
    a marker on the flange:

    >>> marker = ForwardKinematics(pendulum, "link1", point=[0.0, -0.9, 0.0], name="marker")(q)
    >>> [p.name for p in Modely("marker", inputs=[q], outputs=[Output("m", marker)]).parameters]
    ['robot_rotation', 'robot_translation', 'marker_point']

    Two joints in a plane, the second 1 m along x from the first:

    >>> d2 = RobotDef.from_types("RR")
    >>> translation = d2.translation
    >>> translation[1] = [1.0, 0.0, 0.0]
    >>> arm = Robot(d2, rotation=d2.rotation, translation=translation, name="arm")
    >>> q2 = Input("q2", dim=2)
    >>> relative = Output("relative", ForwardKinematics(arm, "link2", reference="link1")(q2))
    >>> model = Modely("arm", inputs=[q2], outputs=[relative]).build()
    >>> np.round(model({"q2": np.array([[0.7, np.pi / 2]])})["relative"], 3) + 0.0
    array([[[ 0., -1.,  0.,  1.],
            [ 1.,  0.,  0.,  0.],
            [ 0.,  0.,  1.,  0.],
            [ 0.,  0.,  0.,  1.]]], dtype=float32)

    ``reference`` gives the pose of ``link2`` seen from ``link1``, so the first
    joint does not move it.

    Applications
    ------------
    The position and the orientation of the end, to compare with those a
    tracker measures:

    >>> from nnodely import TransToRp
    >>> R, p = TransToRp()(ForwardKinematics(pendulum, "ee")(q))
    >>> R.shape, p.shape
    (Shape(S=(), T=None, D=(3, 3)), Shape(S=(), T=None, D=(3,)))

    Properties & Relations
    ----------------------
    A point is the pose of the frame times the point:
    :math:`p_{\text{point}} = R\, r + p`.

    >>> R1, p1 = TransToRp()(ForwardKinematics(pendulum, "link1")(q))
    >>> _, p_end = TransToRp()(ForwardKinematics(pendulum, "link1", point=Constant("r", value=[0.0, -1.0, 0.0]))(q))
    >>> outputs = [Output("composed", R1 @ Constant("r2", value=[0.0, -1.0, 0.0]) + p1), Output("point", p_end)]
    >>> result = Modely("same", inputs=[q], outputs=outputs).build()({"q": np.array([[0.4]])})
    >>> bool(np.allclose(result["composed"], result["point"], atol=1e-6))
    True

    Possible Issues
    ---------------
    A frame is named as the robot names it; ``robot.links`` lists them:

    >>> ForwardKinematics(pendulum, "hand")
    Traceback (most recent call last):
        ...
    ValueError: ForwardKinematics: frame 'hand' is no frame of 'robot'; its frames are ['base', 'link1', 'ee'].

    A point is a weight of the layer, values, a Parameter or a Constant, not
    a stream the model computes. For a point that changes with the inputs,
    compose the pose with it: ``R @ r + p``, ``R, p = TransToRp()(T)``.

    >>> ForwardKinematics(pendulum, "link1", point=Input("r", dim=3))
    Traceback (most recent call last):
        ...
    TypeError: ForwardKinematics: point is ...; 'r' is a stream the model computes. Give a Parameter or a Constant.

    .. versionadded:: 2.1
    """

    _impl = ForwardKinematicsImpl

    def _out_dim(self):
        return (4, 4)


class Jacobian(_RelativeLayer):
    r"""The geometric Jacobian of a link frame.

    Syntax
    ------
    ``Jacobian(robot, frame)(q)``
        The Jacobian of the link ``frame`` at ``q``: ``D=(6, ndof)``, the
        linear rows first.
    ``Jacobian(robot, frame, point=r)(q)``
        The same at the point ``r`` fixed to the frame: ``D=(6, ndof)``; at k
        points, ``r`` of shape (k, 3): ``D=(k, 6, ndof)``.
    ``Jacobian(robot, frame, reference=other)(q)``
        The Jacobian relative to the frame ``other``, in its axes.

    From the joint velocities, it gives the linear velocity of the origin of
    the frame, or of a point fixed to it, and the angular velocity of the
    frame. Both are in the axes of the root frame, or of another,
    ``reference``.

    Parameters
    ----------
    robot : Robot
        The robot, whose kinematic parameters the layer computes with.
    frame : str
        The frame, one of ``robot.links``; ``"ee"`` for the end effector
        of a robot of joint types.
    point : array of shape (3,) or (k, 3), Parameter, Constant or None, default None
        A point fixed to the frame, its coordinates in the axes of the frame,
        or k of them, for one result each. Values make a Parameter
        ``<name>_point``, which training moves: give a Constant for a point
        that stays. None for the origin of the frame.
    reference : str or None, default None
        The frame the result is seen from, one of ``robot.links``: it is
        relative to that frame and in its axes. None for the root frame.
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
    With any window and sequence, or none.

    Returns
    -------
    Stream
        The Jacobian: ``Shape(S, T, (6, ndof))`` for ``q`` of ``Shape(S, T, (ndof,))``;
        with k points, ``Shape(S, T, (k, 6, ndof))``. A robot of 6 joints at
        ``q`` of ``Shape(S=(), T=1, D=(6,))`` gives ``Shape(S=(), T=1, (6, 6))``.

    Raises
    ------
    ValueError
        If ``frame`` or ``reference`` is no frame of the robot ("is no frame of
        'robot'; its frames are [...]"), if ``point`` is neither of shape (3,)
        nor (k, 3), or if a joint stream is not ``D=(ndof,)``.
    TypeError
        If ``point`` is a stream the model computes, not a Parameter or a
        Constant ("Give a Parameter or a Constant").

    See Also
    --------
    FrameVelocity : The velocity itself, :math:`J \dot q`.
    JacobianDot : Its time derivative.
    CenterOfMassJacobian : The Jacobian of the centre of mass.

    Notes
    -----
    .. math:: \begin{bmatrix} v \\ \omega \end{bmatrix} = J(q)\,\dot q

    Column :math:`j` of a revolute joint, of axis :math:`z_j` through
    :math:`o_j`, is :math:`(z_j \times (x - o_j),\ z_j)`; of a prismatic
    joint, :math:`(z_j,\ 0)`, with :math:`x` the point. Use
    ``Range(0, 3)(J)`` and ``Range(3, 6)(J)`` for the linear and the angular
    rows.

    Basic Examples
    --------------
    The pendulum of :class:`ForwardKinematics`, hanging: its end moves along
    x at 1 m/s for every rad/s, and turns about z.

    >>> import numpy as np
    >>> from nnodely import Constant, Input, Modely, Output
    >>> from nnodely.robotics import Robot, RobotDef, Jacobian
    >>> T = np.eye(4)
    >>> T[:3, 3] = [0.0, -1.0, 0.0]
    >>> d = RobotDef.from_types("R", ee=T)
    >>> pendulum = Robot(d, rotation=d.rotation, translation=d.translation, gravity=(0.0, -9.81, 0.0))
    >>> pendulum.links
    ['base', 'link1', 'ee']
    >>> q = Input("q", dim=1)
    >>> J = Output("J", Jacobian(pendulum, "ee")(q))
    >>> model = Modely("pendulum", inputs=[q], outputs=[J]).build()
    >>> np.round(model({"q": np.zeros((1, 1))})["J"], 3) + 0.0
    array([[[1.],
            [0.],
            [0.],
            [0.],
            [0.],
            [1.]]], dtype=float32)

    Scope
    -----
    A window and a sequence are kept, every sample computed alone:

    >>> Jacobian(pendulum, "ee")(Input("q_w", dim=1, tw=3, seq=4)).shape
    Shape(S=(4,), T=3, D=(6, 1))

    Options
    -------
    ``point`` gives the Jacobian of points fixed to the frame, one each:

    >>> points = Constant("points", value=[[0.0, -0.5, 0.0], [0.0, -1.0, 0.0]])
    >>> Jacobian(pendulum, "link1", point=points)(q).shape
    Shape(S=(), T=None, D=(2, 6, 1))

    Two joints in a plane, the second 1 m along x from the first:

    >>> d2 = RobotDef.from_types("RR")
    >>> translation = d2.translation
    >>> translation[1] = [1.0, 0.0, 0.0]
    >>> arm = Robot(d2, rotation=d2.rotation, translation=translation, name="arm")
    >>> q2 = Input("q2", dim=2)
    >>> relative = Output("J", Jacobian(arm, "link2", point=Constant("tip", value=[1.0, 0.0, 0.0]), reference="link1")(q2))
    >>> model = Modely("arm", inputs=[q2], outputs=[relative]).build()
    >>> np.round(model({"q2": np.zeros((1, 2))})["J"], 3) + 0.0
    array([[[0., 0.],
            [0., 1.],
            [0., 0.],
            [0., 0.],
            [0., 0.],
            [0., 1.]]], dtype=float32)

    Seen from ``link1``, only the second joint moves the tip: the first
    column is zero.

    Applications
    ------------
    The joint torques of a force on the end, :math:`J_v^T f`, with
    :math:`J_v` the linear rows: 10 N along x on the pendulum hanging, 1 m
    long.

    >>> from nnodely import Range
    >>> force = Input("force", dim=3)
    >>> tau = Output("tau", Range(0, 3, axis=0)(Jacobian(pendulum, "ee")(q)).T @ force)
    >>> model = Modely("contact", inputs=[q, force], outputs=[tau]).build()
    >>> np.round(model({"q": np.zeros((1, 1)), "force": np.array([[10.0, 0.0, 0.0]])})["tau"], 3)
    array([[10.]], dtype=float32)

    Properties & Relations
    ----------------------
    Times the joint velocities, it is :class:`FrameVelocity`:

    >>> from nnodely.robotics import FrameVelocity
    >>> qd = Input("qd", dim=1)
    >>> outputs = [Output("Jqd", Jacobian(pendulum, "ee")(q) @ qd), Output("v", FrameVelocity(pendulum, "ee")([q, qd]))]
    >>> result = Modely("same", inputs=[q, qd], outputs=outputs).build()({"q": np.array([[0.4]]), "qd": np.array([[1.5]])})
    >>> bool(np.allclose(result["Jqd"], result["v"], atol=1e-6))
    True

    Possible Issues
    ---------------
    A frame is named as the robot names it; ``robot.links`` lists them:

    >>> Jacobian(pendulum, "hand")
    Traceback (most recent call last):
        ...
    ValueError: Jacobian: frame 'hand' is no frame of 'robot'; its frames are ['base', 'link1', 'ee'].

    A point is a weight of the layer, values, a Parameter or a Constant, not
    a stream the model computes. For a point that changes with the inputs,
    compose the pose with it: ``R @ r + p``, ``R, p = TransToRp()(T)``.

    >>> Jacobian(pendulum, "link1", point=Input("r", dim=3))
    Traceback (most recent call last):
        ...
    TypeError: Jacobian: point is ...; 'r' is a stream the model computes. Give a Parameter or a Constant.

    .. versionadded:: 2.1
    """

    _impl = JacobianImpl

    def _out_dim(self):
        return (6, self._robot.ndof)


class JacobianDot(_RelativeLayer):
    r"""The time derivative :math:`\dot J` of the Jacobian of a link frame.

    Syntax
    ------
    ``JacobianDot(robot, frame)([q, qd])``
        The derivative of the Jacobian of the link ``frame`` at ``q`` and
        ``qd``: ``D=(6, ndof)``.
    ``JacobianDot(robot, frame, point=r)([q, qd])``
        The same at the point ``r`` fixed to the frame: ``D=(6, ndof)``; at k
        points, ``r`` of shape (k, 3): ``D=(k, 6, ndof)``.
    ``JacobianDot(robot, frame, reference=other)([q, qd])``
        The derivative of the Jacobian relative to the frame ``other``.
    ``JacobianDot(robot, frame)({"q": q, "qd": qd})``
        The same, the streams given by name.

    It is that of the matrix :class:`Jacobian` gives, at the joint velocities.

    The acceleration of the frame, its linear acceleration first, is
    :math:`J \ddot q + \dot J \dot q`.

    Parameters
    ----------
    robot : Robot
        The robot, whose kinematic parameters the layer computes with.
    frame : str
        The frame, one of ``robot.links``; ``"ee"`` for the end effector
        of a robot of joint types.
    point : array of shape (3,) or (k, 3), Parameter, Constant or None, default None
        A point fixed to the frame, its coordinates in the axes of the frame,
        or k of them, for one result each. Values make a Parameter
        ``<name>_point``, which training moves: give a Constant for a point
        that stays. None for the origin of the frame.
    reference : str or None, default None
        The frame the result is seen from, one of ``robot.links``: it is
        relative to that frame and in its axes. None for the root frame.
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
    All of one window and one sequence, or none. The call takes them in a
    list, in this order, or in a dict by name.

    Returns
    -------
    Stream
        The derivative: ``Shape(S, T, (6, ndof))`` for ``q`` of ``Shape(S, T, (ndof,))``;
        with k points, ``Shape(S, T, (k, 6, ndof))``. A robot of 6 joints at
        ``q`` of ``Shape(S=(), T=1, D=(6,))`` gives ``Shape(S=(), T=1, (6, 6))``.

    Raises
    ------
    ValueError
        If ``frame`` or ``reference`` is no frame of the robot ("is no frame of
        'robot'; its frames are [...]"), if ``point`` is neither of shape (3,)
        nor (k, 3), or if a joint stream is not ``D=(ndof,)``.
    TypeError
        If ``point`` is a stream the model computes, not a Parameter or a
        Constant ("Give a Parameter or a Constant").

    See Also
    --------
    Jacobian : The Jacobian it derives.
    FrameAcceleration : The acceleration, :math:`J \ddot q + \dot J \dot q`.

    Notes
    -----
    .. math:: \dot J(q, \dot q) = \frac{d}{dt} J(q) = \sum_j \frac{\partial J}{\partial q_j}\,\dot q_j

    The linear rows give the acceleration of the point, the centripetal one
    included.

    Basic Examples
    --------------
    The pendulum of :class:`ForwardKinematics`, through its lowest point at
    2 rad/s: :math:`\dot J \dot q` is the centripetal acceleration of its
    end, 4 m/s² towards the pivot.

    >>> import numpy as np
    >>> from nnodely import Constant, Input, Modely, Output
    >>> from nnodely.robotics import Robot, RobotDef, JacobianDot
    >>> T = np.eye(4)
    >>> T[:3, 3] = [0.0, -1.0, 0.0]
    >>> d = RobotDef.from_types("R", ee=T)
    >>> pendulum = Robot(d, rotation=d.rotation, translation=d.translation, gravity=(0.0, -9.81, 0.0))
    >>> pendulum.links
    ['base', 'link1', 'ee']
    >>> q, qd = Input("q", dim=1), Input("qd", dim=1)
    >>> acc = Output("acc", JacobianDot(pendulum, "ee")([q, qd]) @ qd)
    >>> model = Modely("pendulum", inputs=[q, qd], outputs=[acc]).build()
    >>> np.round(model({"q": np.zeros((1, 1)), "qd": np.full((1, 1), 2.0)})["acc"], 3) + 0.0
    array([[0., 4., 0., 0., 0., 0.]], dtype=float32)

    Scope
    -----
    A window and a sequence are kept, every sample computed alone:

    >>> q_w, qd_w = (Input(k, dim=1, tw=3, seq=4) for k in ("q_w", "qd_w"))
    >>> JacobianDot(pendulum, "ee")([q_w, qd_w]).shape
    Shape(S=(4,), T=3, D=(6, 1))

    Options
    -------
    ``point`` and ``reference`` work as in :class:`Jacobian`:

    >>> points = Constant("points", value=[[0.0, -0.5, 0.0], [0.0, -1.0, 0.0]])
    >>> JacobianDot(pendulum, "link1", point=points)([q, qd]).shape
    Shape(S=(), T=None, D=(2, 6, 1))

    Two joints in a plane, the second 1 m along x from the first. Seen from
    ``link1``, the tip only turns about the second joint, at 1 rad/s:

    >>> d2 = RobotDef.from_types("RR")
    >>> translation = d2.translation
    >>> translation[1] = [1.0, 0.0, 0.0]
    >>> arm = Robot(d2, rotation=d2.rotation, translation=translation, name="arm")
    >>> q2, qd2 = Input("q2", dim=2), Input("qd2", dim=2)
    >>> tip = Constant("tip", value=[1.0, 0.0, 0.0])
    >>> seen = JacobianDot(arm, "link2", point=tip, reference="link1")([q2, qd2]) @ qd2
    >>> model = Modely("arm", inputs=[q2, qd2], outputs=[Output("acc", seen)]).build()
    >>> np.round(model({"q2": np.zeros((1, 2)), "qd2": np.array([[3.0, 1.0]])})["acc"], 3) + 0.0
    array([[-1.,  0.,  0.,  0.,  0.,  0.]], dtype=float32)

    ``name`` names the layer:

    >>> JacobianDot(pendulum, "ee", name="dJ")([q, qd]).name
    'dJ'

    Applications
    ------------
    A control of the end in space solves :math:`J \ddot q = a - \dot J \dot q`
    for the joint accelerations, with :math:`a` the acceleration wanted. Its
    right side, for the end at its lowest point at 2 rad/s:

    >>> wanted = Input("wanted", dim=6)
    >>> right = Output("right", wanted - JacobianDot(pendulum, "ee")([q, qd]) @ qd)
    >>> model = Modely("control", inputs=[q, qd, wanted], outputs=[right]).build()
    >>> np.round(model({"q": np.zeros((1, 1)), "qd": np.full((1, 1), 2.0), "wanted": np.array([[1.0, 4.0, 0.0, 0.0, 0.0, 1.0]])})["right"], 3) + 0.0
    array([[1., 0., 0., 0., 0., 1.]], dtype=float32)

    Properties & Relations
    ----------------------
    With :class:`Jacobian` it gives :class:`FrameAcceleration`:

    >>> from nnodely.robotics import FrameAcceleration, Jacobian
    >>> qdd = Input("qdd", dim=1)
    >>> composed = Jacobian(pendulum, "ee")(q) @ qdd + JacobianDot(pendulum, "ee")([q, qd]) @ qd
    >>> outputs = [Output("composed", composed), Output("a", FrameAcceleration(pendulum, "ee")([q, qd, qdd]))]
    >>> data = {"q": np.array([[0.4]]), "qd": np.array([[1.5]]), "qdd": np.array([[-0.5]])}
    >>> result = Modely("same", inputs=[q, qd, qdd], outputs=outputs).build()(data)
    >>> bool(np.allclose(result["composed"], result["a"], atol=1e-5))
    True

    Possible Issues
    ---------------
    A frame is named as the robot names it; ``robot.links`` lists them:

    >>> JacobianDot(pendulum, "hand")
    Traceback (most recent call last):
        ...
    ValueError: JacobianDot: frame 'hand' is no frame of 'robot'; its frames are ['base', 'link1', 'ee'].

    A point is a weight of the layer, values, a Parameter or a Constant, not
    a stream the model computes. For a point that changes with the inputs,
    compose the pose with it: ``R @ r + p``, ``R, p = TransToRp()(T)``.

    >>> JacobianDot(pendulum, "link1", point=Input("r", dim=3))
    Traceback (most recent call last):
        ...
    TypeError: JacobianDot: point is ...; 'r' is a stream the model computes. Give a Parameter or a Constant.

    .. versionadded:: 2.1
    """

    _streams = ("q", "qd")
    _impl = JacobianDotImpl

    def _out_dim(self):
        return (6, self._robot.ndof)


class FrameVelocity(_MotionLayer):
    r"""The velocity of a link frame, or of a point fixed to it.

    Syntax
    ------
    ``FrameVelocity(robot, frame)([q, qd])``
        The velocity of the origin of the link ``frame`` at ``q`` and
        ``qd``: ``D=(6,)``, the linear velocity first.
    ``FrameVelocity(robot, frame, point=r)([q, qd])``
        The same at the point ``r`` fixed to the frame: ``D=(6,)``; at k
        points, ``r`` of shape (k, 3): ``D=(k, 6)``.
    ``FrameVelocity(robot, frame, reference=other, axes="frame")([q, qd])``
        The velocity seen from the frame ``other``, in the axes of ``frame``.
    ``FrameVelocity(robot, frame)({"q": q, "qd": qd})``
        The same, the streams given by name.

    The linear velocity comes first, then the angular velocity of the frame.
    Both are seen from the root frame, or from another, ``reference``.

    Seen from a moving reference, the velocity is the one its observer
    measures: that of the point less that of the reference at the same
    place, its turning included.

    Parameters
    ----------
    robot : Robot
        The robot, whose kinematic parameters the layer computes with.
    frame : str
        The frame, one of ``robot.links``; ``"ee"`` for the end effector
        of a robot of joint types.
    point : array of shape (3,) or (k, 3), Parameter, Constant or None, default None
        A point fixed to the frame, its coordinates in the axes of the frame,
        or k of them, for one result each. Values make a Parameter
        ``<name>_point``, which training moves: give a Constant for a point
        that stays. None for the origin of the frame.
    reference : str or None, default None
        The frame the result is seen from, one of ``robot.links``: it is
        relative to that frame and in its axes. None for the root frame.
    axes : FrameAxes or str, default "reference"
        The axes of the result: ``"reference"``, those of the reference, or
        ``"frame"``, those of the frame itself, as a sensor fixed to it reads
        them.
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
    All of one window and one sequence, or none. The call takes them in a
    list, in this order, or in a dict by name.

    Returns
    -------
    Stream
        The velocity: ``Shape(S, T, (6,))`` for ``q`` of ``Shape(S, T, (ndof,))``;
        with k points, ``Shape(S, T, (k, 6))``. A robot of 6 joints at
        ``q`` of ``Shape(S=(), T=1, D=(6,))`` gives ``Shape(S=(), T=1, (6,))``.

    Raises
    ------
    ValueError
        If ``frame`` or ``reference`` is no frame of the robot ("is no frame of
        'robot'; its frames are [...]"), if ``point`` is neither of shape (3,)
        nor (k, 3), if ``axes`` is no :class:`FrameAxes` ("axes must be one
        of ['frame', 'reference']"), or if a joint stream is not ``D=(ndof,)``.
    TypeError
        If ``point`` is a stream the model computes, not a Parameter or a
        Constant ("Give a Parameter or a Constant").

    See Also
    --------
    Jacobian : The matrix of the velocity, :math:`J \dot q`.
    FrameAcceleration : The acceleration.
    Imu : The angular velocity a gyroscope reads.

    Notes
    -----
    .. math:: \begin{bmatrix} v \\ \omega \end{bmatrix} = J(q)\,\dot q

    With ``axes="frame"`` both are rotated by :math:`R^T`, the rotation of
    the frame in the reference.

    Basic Examples
    --------------
    Two points of a pendulum turning about z at 2 rad/s, half way down and
    at its end, a quarter of a turn from hanging down: they move along +y,
    along +x in the axes of the pendulum.

    >>> import numpy as np
    >>> from nnodely import Constant, Input, Modely, Output
    >>> from nnodely.robotics import Robot, RobotDef, FrameVelocity
    >>> T = np.eye(4)
    >>> T[:3, 3] = [0.0, -1.0, 0.0]
    >>> d = RobotDef.from_types("R", ee=T)
    >>> pendulum = Robot(d, rotation=d.rotation, translation=d.translation, gravity=(0.0, -9.81, 0.0))
    >>> pendulum.links
    ['base', 'link1', 'ee']
    >>> q, qd = Input("q", dim=1), Input("qd", dim=1)
    >>> points = Constant("points", value=[[0.0, -0.5, 0.0], [0.0, -1.0, 0.0]])
    >>> v = FrameVelocity(pendulum, "link1", point=points)([q, qd])
    >>> v_local = FrameVelocity(pendulum, "link1", point=points, axes="frame")([q, qd])
    >>> outputs = [Output("v", v), Output("v_local", v_local)]
    >>> model = Modely("pendulum", inputs=[q, qd], outputs=outputs).build()
    >>> result = model({"q": np.array([[np.pi / 2]]), "qd": np.array([[2.0]])})
    >>> np.round(result["v"], 3) + 0.0
    array([[[0., 1., 0., 0., 0., 2.],
            [0., 2., 0., 0., 0., 2.]]], dtype=float32)
    >>> np.round(result["v_local"], 3) + 0.0
    array([[[1., 0., 0., 0., 0., 2.],
            [2., 0., 0., 0., 0., 2.]]], dtype=float32)

    Scope
    -----
    A window and a sequence are kept, every sample computed alone:

    >>> q_w, qd_w = (Input(k, dim=1, tw=3, seq=4) for k in ("q_w", "qd_w"))
    >>> FrameVelocity(pendulum, "ee")([q_w, qd_w]).shape
    Shape(S=(4,), T=3, D=(6,))

    Options
    -------
    Two joints in a plane, the second 1 m along x from the first:

    >>> d2 = RobotDef.from_types("RR")
    >>> translation = d2.translation
    >>> translation[1] = [1.0, 0.0, 0.0]
    >>> arm = Robot(d2, rotation=d2.rotation, translation=translation, name="arm")
    >>> q2, qd2 = Input("q2", dim=2), Input("qd2", dim=2)
    >>> tip = Constant("tip", value=[1.0, 0.0, 0.0])
    >>> seen = FrameVelocity(arm, "link2", point=tip, reference="link1")([q2, qd2])
    >>> model = Modely("arm", inputs=[q2, qd2], outputs=[Output("v", seen)]).build()
    >>> np.round(model({"q2": np.zeros((1, 2)), "qd2": np.array([[3.0, 1.0]])})["v"], 3) + 0.0
    array([[0., 1., 0., 0., 0., 1.]], dtype=float32)

    Seen from ``link1``, the tip turns at the 1 rad/s of the second joint
    only: the 3 rad/s of the first turn ``link1`` with it.
    ``axes`` is a :class:`FrameAxes` or its string:

    >>> from nnodely.robotics import FrameAxes
    >>> FrameVelocity(pendulum, "ee", axes=FrameAxes.FRAME)([q, qd]).shape
    Shape(S=(), T=None, D=(6,))

    Applications
    ------------
    The speed of the end, to keep below a limit near people:

    >>> from nnodely import Norm, Range
    >>> speed = Output("speed", Norm()(Range(0, 3)(FrameVelocity(pendulum, "ee")([q, qd]))))
    >>> model = Modely("speed", inputs=[q, qd], outputs=[speed]).build()
    >>> np.round(model({"q": np.array([[0.4]]), "qd": np.array([[-2.0]])})["speed"], 3)
    array([[2.]], dtype=float32)

    Properties & Relations
    ----------------------
    It is the Jacobian times the joint velocities:

    >>> from nnodely.robotics import Jacobian
    >>> outputs = [Output("Jqd", Jacobian(pendulum, "ee")(q) @ qd), Output("v", FrameVelocity(pendulum, "ee")([q, qd]))]
    >>> result = Modely("same", inputs=[q, qd], outputs=outputs).build()({"q": np.array([[0.4]]), "qd": np.array([[1.5]])})
    >>> bool(np.allclose(result["Jqd"], result["v"], atol=1e-6))
    True

    Possible Issues
    ---------------
    A frame is named as the robot names it; ``robot.links`` lists them:

    >>> FrameVelocity(pendulum, "hand")
    Traceback (most recent call last):
        ...
    ValueError: FrameVelocity: frame 'hand' is no frame of 'robot'; its frames are ['base', 'link1', 'ee'].

    A point is a weight of the layer, values, a Parameter or a Constant, not
    a stream the model computes. For a point that changes with the inputs,
    compose the pose with it: ``R @ r + p``, ``R, p = TransToRp()(T)``.

    >>> FrameVelocity(pendulum, "link1", point=Input("r", dim=3))
    Traceback (most recent call last):
        ...
    TypeError: FrameVelocity: point is ...; 'r' is a stream the model computes. Give a Parameter or a Constant.

    .. versionadded:: 2.1
    """

    _streams = ("q", "qd")
    _impl = FrameVelocityImpl

    def _out_dim(self):
        return (6,)


class FrameAcceleration(_MotionLayer):
    r"""The acceleration of a link frame, or of a point fixed to it.

    Syntax
    ------
    ``FrameAcceleration(robot, frame)([q, qd, qdd])``
        The acceleration of the origin of the link ``frame`` at ``q``,
        ``qd`` and ``qdd``: ``D=(6,)``, the linear acceleration first.
    ``FrameAcceleration(robot, frame, point=r)([q, qd, qdd])``
        The same at the point ``r`` fixed to the frame: ``D=(6,)``; at k
        points, ``r`` of shape (k, 3): ``D=(k, 6)``.
    ``FrameAcceleration(robot, frame, reference=other, axes="frame")([q, qd, qdd])``
        The acceleration seen from the frame ``other``, in the axes of
        ``frame``.
    ``FrameAcceleration(robot, frame)({"q": q, "qd": qd, "qdd": qdd})``
        The same, the streams given by name.

    The linear acceleration comes first, then the angular acceleration of the
    frame. Both are seen from the root frame, or from another, ``reference``.

    The linear acceleration is that of the point, the centripetal one
    included, not a spatial acceleration. Seen from a moving reference, it
    is the one its observer measures: the Coriolis and centripetal terms of
    the turning of the reference included.

    Parameters
    ----------
    robot : Robot
        The robot, whose kinematic parameters the layer computes with.
    frame : str
        The frame, one of ``robot.links``; ``"ee"`` for the end effector
        of a robot of joint types.
    point : array of shape (3,) or (k, 3), Parameter, Constant or None, default None
        A point fixed to the frame, its coordinates in the axes of the frame,
        or k of them, for one result each. Values make a Parameter
        ``<name>_point``, which training moves: give a Constant for a point
        that stays. None for the origin of the frame.
    reference : str or None, default None
        The frame the result is seen from, one of ``robot.links``: it is
        relative to that frame and in its axes. None for the root frame.
    axes : FrameAxes or str, default "reference"
        The axes of the result: ``"reference"``, those of the reference, or
        ``"frame"``, those of the frame itself, as a sensor fixed to it reads
        them.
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
        The acceleration: ``Shape(S, T, (6,))`` for ``q`` of ``Shape(S, T, (ndof,))``;
        with k points, ``Shape(S, T, (k, 6))``. A robot of 6 joints at
        ``q`` of ``Shape(S=(), T=1, D=(6,))`` gives ``Shape(S=(), T=1, (6,))``.

    Raises
    ------
    ValueError
        If ``frame`` or ``reference`` is no frame of the robot ("is no frame of
        'robot'; its frames are [...]"), if ``point`` is neither of shape (3,)
        nor (k, 3), if ``axes`` is no :class:`FrameAxes` ("axes must be one
        of ['frame', 'reference']"), or if a joint stream is not ``D=(ndof,)``.
    TypeError
        If ``point`` is a stream the model computes, not a Parameter or a
        Constant ("Give a Parameter or a Constant").

    See Also
    --------
    FrameVelocity : The velocity.
    JacobianDot : The derivative of the Jacobian.
    Imu : What an accelerometer reads, the gravity included.

    Notes
    -----
    .. math:: \begin{bmatrix} a \\ \dot\omega \end{bmatrix} = J(q)\,\ddot q + \dot J(q, \dot q)\,\dot q

    Basic Examples
    --------------
    The end of a pendulum turning about z, through its lowest point at
    2 rad/s and speeding up by 1 rad/s²: 1 m/s² along its path and 4 m/s²
    towards the pivot.

    >>> import numpy as np
    >>> from nnodely import Constant, Input, Modely, Output
    >>> from nnodely.robotics import Robot, RobotDef, FrameAcceleration
    >>> T = np.eye(4)
    >>> T[:3, 3] = [0.0, -1.0, 0.0]
    >>> d = RobotDef.from_types("R", ee=T)
    >>> pendulum = Robot(d, rotation=d.rotation, translation=d.translation, gravity=(0.0, -9.81, 0.0))
    >>> pendulum.links
    ['base', 'link1', 'ee']
    >>> q, qd, qdd = (Input(k, dim=1) for k in ("q", "qd", "qdd"))
    >>> a = Output("a", FrameAcceleration(pendulum, "ee")([q, qd, qdd]))
    >>> model = Modely("pendulum", inputs=[q, qd, qdd], outputs=[a]).build()
    >>> data = {"q": np.zeros((1, 1)), "qd": np.full((1, 1), 2.0), "qdd": np.ones((1, 1))}
    >>> np.round(model(data)["a"], 3) + 0.0
    array([[1., 4., 0., 0., 0., 1.]], dtype=float32)

    Scope
    -----
    A window and a sequence are kept, every sample computed alone:

    >>> q_w, qd_w, qdd_w = (Input(k, dim=1, tw=3, seq=4) for k in ("q_w", "qd_w", "qdd_w"))
    >>> FrameAcceleration(pendulum, "ee")([q_w, qd_w, qdd_w]).shape
    Shape(S=(4,), T=3, D=(6,))

    Options
    -------
    ``point`` gives the acceleration of points fixed to the frame, and
    ``axes="frame"`` expresses it as the frame sees it: along and across the
    pendulum.

    >>> points = Constant("points", value=[[0.0, -0.5, 0.0], [0.0, -1.0, 0.0]])
    >>> local = FrameAcceleration(pendulum, "link1", point=points, axes="frame")([q, qd, qdd])
    >>> model = Modely("local", inputs=[q, qd, qdd], outputs=[Output("a", local)]).build()
    >>> np.round(model({"q": np.full((1, 1), np.pi / 2), "qd": np.full((1, 1), 2.0), "qdd": np.ones((1, 1))})["a"], 3) + 0.0
    array([[[0.5, 2. , 0. , 0. , 0. , 1. ],
            [1. , 4. , 0. , 0. , 0. , 1. ]]], dtype=float32)

    Two joints in a plane, the second 1 m along x from the first. Seen from
    ``link1``, the tip only turns about the second joint, at 1 rad/s:

    >>> d2 = RobotDef.from_types("RR")
    >>> translation = d2.translation
    >>> translation[1] = [1.0, 0.0, 0.0]
    >>> arm = Robot(d2, rotation=d2.rotation, translation=translation, name="arm")
    >>> q2, qd2, qdd2 = (Input(k, dim=2) for k in ("q2", "qd2", "qdd2"))
    >>> tip = Constant("tip", value=[1.0, 0.0, 0.0])
    >>> seen = FrameAcceleration(arm, "link2", point=tip, reference="link1")([q2, qd2, qdd2])
    >>> model = Modely("arm", inputs=[q2, qd2, qdd2], outputs=[Output("a", seen)]).build()
    >>> np.round(model({"q2": np.zeros((1, 2)), "qd2": np.array([[3.0, 1.0]]), "qdd2": np.zeros((1, 2))})["a"], 3) + 0.0
    array([[-1.,  0.,  0.,  0.,  0.,  0.]], dtype=float32)

    ``name`` names the layer:

    >>> FrameAcceleration(pendulum, "ee", name="acceleration")([q, qd, qdd]).name
    'acceleration'

    Applications
    ------------
    The force that carries a load of 0.5 kg at the end,
    :math:`m (a - \mathbf{g})`:

    >>> from nnodely import Range
    >>> acceleration = Range(0, 3)(FrameAcceleration(pendulum, "ee")([q, qd, qdd]))
    >>> force = Output("force", 0.5 * (acceleration - pendulum.gravity))
    >>> model = Modely("load", inputs=[q, qd, qdd], outputs=[force]).build()
    >>> np.round(model(data)["force"], 3) + 0.0
    array([[0.5  , 6.905, 0.   ]], dtype=float32)

    Properties & Relations
    ----------------------
    It is :math:`J \ddot q + \dot J \dot q`:

    >>> from nnodely.robotics import Jacobian, JacobianDot
    >>> composed = Jacobian(pendulum, "ee")(q) @ qdd + JacobianDot(pendulum, "ee")([q, qd]) @ qd
    >>> outputs = [Output("composed", composed), Output("a", FrameAcceleration(pendulum, "ee")([q, qd, qdd]))]
    >>> data = {"q": np.array([[0.4]]), "qd": np.array([[1.5]]), "qdd": np.array([[-0.5]])}
    >>> result = Modely("same", inputs=[q, qd, qdd], outputs=outputs).build()(data)
    >>> bool(np.allclose(result["composed"], result["a"], atol=1e-5))
    True

    Possible Issues
    ---------------
    A frame is named as the robot names it; ``robot.links`` lists them:

    >>> FrameAcceleration(pendulum, "hand")
    Traceback (most recent call last):
        ...
    ValueError: FrameAcceleration: frame 'hand' is no frame of 'robot'; its frames are ['base', 'link1', 'ee'].

    A point is a weight of the layer, values, a Parameter or a Constant, not
    a stream the model computes. For a point that changes with the inputs,
    compose the pose with it: ``R @ r + p``, ``R, p = TransToRp()(T)``.

    >>> FrameAcceleration(pendulum, "link1", point=Input("r", dim=3))
    Traceback (most recent call last):
        ...
    TypeError: FrameAcceleration: point is ...; 'r' is a stream the model computes. Give a Parameter or a Constant.

    .. versionadded:: 2.1
    """

    _streams = ("q", "qd", "qdd")
    _impl = FrameAccelerationImpl

    def _out_dim(self):
        return (6,)
