"""The centre of mass of a robot and its Jacobian."""

from __future__ import annotations

import keras

from nnodely.layers.parameter import Constant, Parameter
from nnodely.robotics.algorithms import _axes, _body_coms, _chain, _linear, _poses
from nnodely.robotics.base import _RobotImpl, _RobotLayer
from nnodely.robotics.robot import Robot


@keras.saving.register_keras_serializable(package="nnodely.robotics")
class CenterOfMassImpl(_RobotImpl):
    _inertias = False

    def compute(self, bodies, streams, rows):
        mass, com = bodies
        tree = self.tree
        coms = _body_coms(tree, _poses(tree, streams[0]), com)
        weighted = [mass[tree.dof[b]] * x for b, x in enumerate(coms)]
        return sum(weighted[1:], weighted[0]) / keras.ops.sum(mass)


@keras.saving.register_keras_serializable(package="nnodely.robotics")
class CenterOfMassJacobianImpl(_RobotImpl):
    _inertias = False

    def compute(self, bodies, streams, rows):
        mass, com = bodies
        q, tree = streams[0], self.tree
        poses = _poses(tree, q)
        axes = _axes(tree, poses)
        coms = _body_coms(tree, poses, com)
        zero = keras.ops.zeros_like(q[..., 0])
        columns = [keras.ops.stack([zero] * 3, -1)] * len(tree.parent)
        # Every joint moves the centres of mass of the bodies it carries.
        for b, x in enumerate(coms):
            for j in _chain(tree, b):
                velocity = _linear(tree, j, axes, poses, x) * mass[tree.dof[b]]
                columns[tree.dof[j]] = columns[tree.dof[j]] + velocity
        return keras.ops.stack(columns, axis=-1) / keras.ops.sum(mass)


class _BodiesLayer(_RobotLayer):
    """A robot layer computing with the masses and the centres of mass of
    the bodies, and not their inertias."""

    _weight_labels = ("rotation", "translation", "mass", "com")

    def __init__(
        self,
        robot: Robot | dict,
        rotation: Parameter | Constant | bool | None = None,
        translation: Parameter | Constant | bool | None = None,
        mass: Parameter | Constant | bool | None = None,
        com: Parameter | Constant | bool | None = None,
        name: str | None = None,
    ):
        super().__init__(
            robot,
            rotation=rotation,
            translation=translation,
            name=name,
            mass=mass,
            com=com,
        )


class CenterOfMass(_BodiesLayer):
    r"""The centre of mass of the bodies the joints move, in the root frame.

    Syntax
    ------
    ``CenterOfMass(robot)(q)``
        The centre of mass of ``robot`` at ``q``: ``D=(3,)``.

    The links fixed to the root are not bodies of the robot: their mass,
    which does not move, is not in it.

    Parameters
    ----------
    robot : Robot
        The robot, whose parameters the layer computes with.
    rotation, translation, mass, com : Parameter, Constant or None, default None
        Parameters or Constants to compute with instead of those of the robot,
        of the shapes of ``robot.rotation`` and the others; None for those
        of the robot.
    name : str or None, default None
        The name of the layer.

    Call arguments
    --------------
    q : Stream
        The joint positions (rad, m), one feature per joint in the order of
        ``robot.joints``: ``D=(ndof,)``.
    With any window and sequence, or none.

    Returns
    -------
    Stream
        The centre of mass, in the root frame: ``Shape(S, T, (3,))`` for streams of ``Shape(S, T, (ndof,))``.
        A robot of 6 joints gives ``D=(3,)``.

    Raises
    ------
    ValueError
        If a stream is not ``D=(ndof,)`` ("reads q with one feature per
        joint"), or a parameter given has another shape.
    TypeError
        If the layer is called on a value that is no stream.

    See Also
    --------
    CenterOfMassJacobian : Its velocity from the joint velocities.
    ForwardKinematics : Where every body is.
    GravityTerm : The torques of its weight.

    Notes
    -----
    .. math:: c(q) = \frac{\sum_j m_j\, c_j(q)}{\sum_j m_j}

    with :math:`c_j(q)` the centre of mass of body :math:`j` in the root
    frame.

    Basic Examples
    --------------
    The pendulum of :class:`ForwardDynamics`, hanging, then turned by a
    quarter of a turn:

    >>> import numpy as np
    >>> from nnodely import Constant, Input, Modely, Output
    >>> from nnodely.robotics import Robot, RobotDef, CenterOfMass
    >>> d = RobotDef.from_types("R")
    >>> pendulum = Robot(d, rotation=d.rotation, translation=d.translation,
    ...     mass=[2.0], com=[[0.0, -0.5, 0.0]],
    ...     inertia=[[0.02, 0.0, 0.0, 0.02, 0.0, 0.01]], gravity=(0.0, -9.81, 0.0))
    >>> q = Input("q", dim=1)
    >>> c = Output("c", CenterOfMass(pendulum)(q))
    >>> model = Modely("pendulum", inputs=[q], outputs=[c]).build()
    >>> np.round(model({"q": np.array([[0.0], [np.pi / 2]])})["c"], 3) + 0.0
    array([[ 0. , -0.5,  0. ],
           [ 0.5,  0. ,  0. ]], dtype=float32)

    Scope
    -----
    A window and a sequence are kept, every sample computed alone:

    >>> q_w = Input("q_w", dim=1, tw=3, seq=4)
    >>> CenterOfMass(pendulum)(q_w).shape
    Shape(S=(4,), T=3, D=(3,))

    Options
    -------
    A centre of mass given to the layer replaces that of the robot for this
    layer alone: here 1 m from the pivot.

    >>> far = CenterOfMass(pendulum, com=Constant("far", value=[[0.0, -1.0, 0.0]]))(q)
    >>> model = Modely("far", inputs=[q], outputs=[Output("c", far)]).build()
    >>> np.round(model({"q": np.zeros((1, 1))})["c"], 3) + 0.0
    array([[ 0., -1.,  0.]], dtype=float32)
    >>> CenterOfMass(pendulum, name="com")(q).name
    'com'

    Applications
    ------------
    How far the robot is from tipping over, on a base that reaches 0.3 m on
    either side: positive while its centre of mass is above the base.

    >>> from nnodely import Abs, Range
    >>> margin = Output("margin", 0.3 - Abs(Range(0, 1)(CenterOfMass(pendulum)(q))))
    >>> model = Modely("balance", inputs=[q], outputs=[margin]).build()
    >>> np.round(model({"q": np.array([[np.pi / 6], [np.pi / 2]])})["margin"], 3)
    array([[ 0.05],
           [-0.2 ]], dtype=float32)

    Properties & Relations
    ----------------------
    For one body it is the centre of mass of the body, placed by the forward
    kinematics as a point of its frame:

    >>> from nnodely import TransToRp
    >>> from nnodely.robotics import ForwardKinematics
    >>> _, placed = TransToRp()(ForwardKinematics(pendulum, "link1", point=Constant("c1", value=[0.0, -0.5, 0.0]))(q))
    >>> outputs = [Output("c", CenterOfMass(pendulum)(q)), Output("placed", placed)]
    >>> result = Modely("placed", inputs=[q], outputs=outputs).build()({"q": np.array([[0.7]])})
    >>> bool(np.allclose(result["c"], result["placed"], atol=1e-6))
    True

    Possible Issues
    ---------------
    A joint stream has one feature per joint: declare it with ``dim``.

    >>> CenterOfMass(pendulum)(Input("q3", dim=3))
    Traceback (most recent call last):
        ...
    ValueError: ...reads q with one feature per joint of 'robot', D=(1,), and 'q3' has D=(3,). Declare it with dim=1.

    .. versionadded:: 2.1
    """

    _impl = CenterOfMassImpl

    def _out_dim(self):
        return (3,)


class CenterOfMassJacobian(_BodiesLayer):
    r"""The Jacobian of the centre of mass of the bodies.

    Syntax
    ------
    ``CenterOfMassJacobian(robot)(q)``
        The Jacobian of the centre of mass of ``robot`` at ``q``:
        ``D=(3, ndof)``.

    From the joint velocities, it gives the velocity in the root frame of the
    centre of mass that :class:`CenterOfMass` computes.

    Parameters
    ----------
    robot : Robot
        The robot, whose parameters the layer computes with.
    rotation, translation, mass, com : Parameter, Constant or None, default None
        Parameters or Constants to compute with instead of those of the robot,
        of the shapes of ``robot.rotation`` and the others; None for those
        of the robot.
    name : str or None, default None
        The name of the layer.

    Call arguments
    --------------
    q : Stream
        The joint positions (rad, m), one feature per joint in the order of
        ``robot.joints``: ``D=(ndof,)``.
    With any window and sequence, or none.

    Returns
    -------
    Stream
        The Jacobian: ``Shape(S, T, (3, ndof))`` for streams of ``Shape(S, T, (ndof,))``.
        A robot of 6 joints gives ``D=(3, 6)``.

    Raises
    ------
    ValueError
        If a stream is not ``D=(ndof,)`` ("reads q with one feature per
        joint"), or a parameter given has another shape.
    TypeError
        If the layer is called on a value that is no stream.

    See Also
    --------
    CenterOfMass : The centre of mass.
    GravityTerm : The torques of its weight, :math:`-m J_c^T \mathbf{g}`.
    Jacobian : The Jacobian of a frame.

    Notes
    -----
    .. math:: \dot c = J_c(q)\,\dot q, \qquad
              J_c = \frac{\sum_j m_j\, J_{c_j}}{\sum_j m_j}

    with :math:`J_{c_j}` the linear Jacobian of the centre of mass of body
    :math:`j`.

    Basic Examples
    --------------
    The pendulum of :class:`ForwardDynamics`, hanging: its centre of mass,
    0.5 m below the pivot, moves along x at 0.5 m/s for every rad/s.

    >>> import numpy as np
    >>> from nnodely import Constant, Input, Modely, Output
    >>> from nnodely.robotics import Robot, RobotDef, CenterOfMassJacobian
    >>> d = RobotDef.from_types("R")
    >>> pendulum = Robot(d, rotation=d.rotation, translation=d.translation,
    ...     mass=[2.0], com=[[0.0, -0.5, 0.0]],
    ...     inertia=[[0.02, 0.0, 0.0, 0.02, 0.0, 0.01]], gravity=(0.0, -9.81, 0.0))
    >>> q = Input("q", dim=1)
    >>> J = Output("J", CenterOfMassJacobian(pendulum)(q))
    >>> model = Modely("pendulum", inputs=[q], outputs=[J]).build()
    >>> np.round(model({"q": np.zeros((1, 1))})["J"], 3) + 0.0
    array([[[0.5],
            [0. ],
            [0. ]]], dtype=float32)

    Scope
    -----
    A window and a sequence are kept, every sample computed alone:

    >>> q_w = Input("q_w", dim=1, tw=3, seq=4)
    >>> CenterOfMassJacobian(pendulum)(q_w).shape
    Shape(S=(4,), T=3, D=(3, 1))

    Options
    -------
    A centre of mass given to the layer replaces that of the robot for this
    layer alone: 1 m from the pivot, it moves twice as fast.

    >>> far = CenterOfMassJacobian(pendulum, com=Constant("far", value=[[0.0, -1.0, 0.0]]))(q)
    >>> model = Modely("far", inputs=[q], outputs=[Output("J", far)]).build()
    >>> np.round(model({"q": np.zeros((1, 1))})["J"], 3) + 0.0
    array([[[1.],
            [0.],
            [0.]]], dtype=float32)
    >>> CenterOfMassJacobian(pendulum, name="Jc")(q).name
    'Jc'

    Applications
    ------------
    The linear momentum of the robot, :math:`m J_c \dot q`, hanging and
    turning at 2 rad/s:

    >>> qd = Input("qd", dim=1)
    >>> momentum = Output("momentum", 2.0 * (CenterOfMassJacobian(pendulum)(q) @ qd))
    >>> model = Modely("momentum", inputs=[q, qd], outputs=[momentum]).build()
    >>> np.round(model({"q": np.zeros((1, 1)), "qd": np.full((1, 1), 2.0)})["momentum"], 3) + 0.0
    array([[2., 0., 0.]], dtype=float32)

    Properties & Relations
    ----------------------
    Its transpose gives the gravity torques, :math:`-m J_c^T \mathbf{g}`:

    >>> from nnodely.robotics import GravityTerm
    >>> weight = -2.0 * CenterOfMassJacobian(pendulum)(q).T @ Constant("gravity", value=[0.0, -9.81, 0.0])
    >>> outputs = [Output("g", GravityTerm(pendulum)(q)), Output("weight", weight)]
    >>> result = Modely("weight", inputs=[q], outputs=outputs).build()({"q": np.array([[0.4]])})
    >>> bool(np.allclose(result["g"], result["weight"], atol=1e-5))
    True

    Possible Issues
    ---------------
    A joint stream has one feature per joint: declare it with ``dim``.

    >>> CenterOfMassJacobian(pendulum)(Input("q3", dim=3))
    Traceback (most recent call last):
        ...
    ValueError: ...reads q with one feature per joint of 'robot', D=(1,), and 'q3' has D=(3,). Declare it with dim=1.

    .. versionadded:: 2.1
    """

    _impl = CenterOfMassJacobianImpl

    def _out_dim(self):
        return (3, self._robot.ndof)
