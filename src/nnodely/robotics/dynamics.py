"""The joint torques and accelerations of a robot, and the terms of its
equation of motion."""

from __future__ import annotations

import keras

from nnodely.layers.parameter import Constant, Parameter
from nnodely.robotics.algorithms import _aba, _crba, _regressor, _rnea
from nnodely.robotics.base import _RobotImpl, _RobotLayer
from nnodely.robotics.robot import Robot


@keras.saving.register_keras_serializable(package="nnodely.robotics")
class ForwardDynamicsImpl(_RobotImpl):
    _streams = 3

    def compute(self, bodies, streams, rows):
        return _aba(self.tree, self.base, bodies, *streams)


@keras.saving.register_keras_serializable(package="nnodely.robotics")
class InverseDynamicsImpl(_RobotImpl):
    _streams = 3

    def compute(self, bodies, streams, rows):
        return _rnea(self.tree, self.base, bodies, *streams)


@keras.saving.register_keras_serializable(package="nnodely.robotics")
class RegressorImpl(_RobotImpl):
    _streams = 3

    def compute(self, bodies, streams, rows):
        return _regressor(self.tree, self.base, *streams)


@keras.saving.register_keras_serializable(package="nnodely.robotics")
class MassMatrixImpl(_RobotImpl):
    def compute(self, bodies, streams, rows):
        return _crba(self.tree, bodies, streams[0])


@keras.saving.register_keras_serializable(package="nnodely.robotics")
class BiasForceImpl(_RobotImpl):
    _streams = 2

    def compute(self, bodies, streams, rows):
        q, qd = streams
        return _rnea(self.tree, self.base, bodies, q, qd, keras.ops.zeros_like(q))


@keras.saving.register_keras_serializable(package="nnodely.robotics")
class CoriolisTermImpl(_RobotImpl):
    _streams = 2

    def compute(self, bodies, streams, rows):
        q, qd = streams
        return _rnea(self.tree, None, bodies, q, qd, keras.ops.zeros_like(q))


@keras.saving.register_keras_serializable(package="nnodely.robotics")
class GravityTermImpl(_RobotImpl):
    def compute(self, bodies, streams, rows):
        zero = keras.ops.zeros_like(streams[0])
        return _rnea(self.tree, self.base, bodies, streams[0], zero, zero)


class _DynamicsLayer(_RobotLayer):
    """A robot layer computing with the dynamic parameters of the bodies."""

    _weight_labels = Robot._LABELS

    def __init__(
        self,
        robot: Robot | dict,
        rotation: Parameter | Constant | bool | None = None,
        translation: Parameter | Constant | bool | None = None,
        mass: Parameter | Constant | bool | None = None,
        com: Parameter | Constant | bool | None = None,
        inertia: Parameter | Constant | bool | None = None,
        name: str | None = None,
    ):
        super().__init__(
            robot,
            rotation=rotation,
            translation=translation,
            name=name,
            mass=mass,
            com=com,
            inertia=inertia,
        )


class ForwardDynamics(_DynamicsLayer):
    r"""The joint accelerations that the torques of a robot give.

    Syntax
    ------
    ``ForwardDynamics(robot)([q, qd, tau])``
        The accelerations of ``robot`` at the positions ``q`` and the
        velocities ``qd``, under the joint torques ``tau``.
    ``ForwardDynamics(robot)({"q": q, "qd": qd, "tau": tau})``
        The same, the streams given by name.

    They are :math:`\ddot q = M(q)^{-1}(\tau - C(q, \dot q)\dot q - g(q))`.

    Parameters
    ----------
    robot : Robot
        The robot, whose parameters the layer computes with.
    rotation, translation, mass, com, inertia : Parameter, Constant or None, default None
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
    qd : Stream
        The joint velocities, one feature per joint in the order of
        ``robot.joints``: ``D=(ndof,)``.
    tau : Stream
        The joint torques and forces, one feature per joint in the order of
        ``robot.joints``: ``D=(ndof,)``.
    All of one window and one sequence, or none. The call takes them in a list, in this order, or in a dict by name.

    Returns
    -------
    Stream
        The joint accelerations: ``Shape(S, T, (ndof,))`` for streams of ``Shape(S, T, (ndof,))``.
        A robot of 6 joints and ``q`` of ``Shape(S=(), T=1, D=(6,))`` give ``D=(6,)``.

    Raises
    ------
    ValueError
        If a stream is not ``D=(ndof,)`` ("reads q with one feature per
        joint"), the streams differ in window or sequence ("reads streams
        of one shape"), the call has another number of streams, or a parameter given has another shape.
    TypeError
        If the layer is called on a value that is no stream.

    See Also
    --------
    InverseDynamics : The torques of the accelerations, its inverse.
    MassMatrix : The mass matrix it inverts.
    BiasForce : The torques it subtracts.

    Notes
    -----
    The articulated-body algorithm (Featherstone, 2008) computes

    .. math:: \ddot q = M(q)^{-1}\left(\tau - C(q, \dot q)\,\dot q - g(q)\right)

    in :math:`O(n)` without forming :math:`M`. It differentiates on every
    backend, with respect to the streams and to every parameter.

    Basic Examples
    --------------
    A pendulum of 2 kg turning about z, its centre of mass 0.5 m from the
    pivot, hanging along the gravity, -y. Held horizontal and let go, it
    falls with :math:`\ddot q = -m g l / I_o`:

    >>> import numpy as np
    >>> from nnodely import Constant, Input, Modely, Output
    >>> from nnodely.robotics import Robot, RobotDef, ForwardDynamics
    >>> d = RobotDef.from_types("R")
    >>> pendulum = Robot(d, rotation=d.rotation, translation=d.translation,
    ...     mass=[2.0], com=[[0.0, -0.5, 0.0]],
    ...     inertia=[[0.02, 0.0, 0.0, 0.02, 0.0, 0.01]], gravity=(0.0, -9.81, 0.0))
    >>> q, qd, tau = (Input(k, dim=1) for k in ("q", "qd", "tau"))
    >>> qdd = Output("qdd", ForwardDynamics(pendulum)([q, qd, tau]))
    >>> model = Modely("pendulum", inputs=[q, qd, tau], outputs=[qdd]).build()
    >>> data = {"q": np.array([[np.pi / 2]]), "qd": np.zeros((1, 1)), "tau": np.zeros((1, 1))}
    >>> np.round(model(data)["qdd"], 3)
    array([[-19.235]], dtype=float32)

    Scope
    -----
    A window and a sequence are kept, every sample computed alone:

    >>> q_w, qd_w, tau_w = (Input("q_w", dim=1, tw=3, seq=4), Input("qd_w", dim=1, tw=3, seq=4), Input("tau_w", dim=1, tw=3, seq=4))
    >>> ForwardDynamics(pendulum)([q_w, qd_w, tau_w]).shape
    Shape(S=(4,), T=3, D=(1,))

    Options
    -------
    A parameter given to the layer replaces that of the robot for this
    layer alone: here a mass of 4 kg, as a Constant.

    >>> heavy = ForwardDynamics(pendulum, mass=Constant("m4", value=[4.0]))([q, qd, tau])
    >>> model = Modely("heavy", inputs=[q, qd, tau], outputs=[Output("qdd", heavy)]).build()
    >>> np.round(model(data)["qdd"], 3) + 0.0
    array([[-19.426]], dtype=float32)

    The kinematic ones the same way: ``translation=`` and ``rotation=``.
    ``name`` names the layer, and the stream it returns:

    >>> ForwardDynamics(pendulum, name="accelerations")([q, qd, tau]).name
    'accelerations'

    Applications
    ------------
    A step of 0.01 s of a simulation of the pendulum, let go horizontal: the
    velocity from the acceleration, then the position from the new velocity.

    >>> qd_next = qd + 0.01 * ForwardDynamics(pendulum)([q, qd, tau])
    >>> outputs = [Output("q_next", q + 0.01 * qd_next), Output("qd_next", qd_next)]
    >>> step = Modely("step", inputs=[q, qd, tau], outputs=outputs).build()(data)
    >>> np.round(step["qd_next"], 3), np.round(step["q_next"], 3)
    (array([[-0.192]], dtype=float32), array([[1.569]], dtype=float32))

    Properties & Relations
    ----------------------
    It inverts :class:`InverseDynamics`: the torques of an acceleration give
    it back.

    >>> from nnodely.robotics import InverseDynamics
    >>> qdd_in = Input("qdd_in", dim=1)
    >>> tau_id = InverseDynamics(pendulum)([q, qd, qdd_in])
    >>> back = Output("back", ForwardDynamics(pendulum)([q, qd, tau_id]))
    >>> model = Modely("inverse", inputs=[q, qd, qdd_in], outputs=[back]).build()
    >>> np.round(model({"q": np.array([[0.3]]), "qd": np.array([[1.0]]), "qdd_in": np.array([[-2.0]])})["back"], 3)
    array([[-2.]], dtype=float32)

    Possible Issues
    ---------------
    A joint stream has one feature per joint: declare it with ``dim``.

    >>> ForwardDynamics(pendulum)([Input("q3", dim=3), qd, tau])
    Traceback (most recent call last):
        ...
    ValueError: ...reads q with one feature per joint of 'robot', D=(1,), and 'q3' has D=(3,). Declare it with dim=1.

    .. versionadded:: 2.1
    """

    _streams = ("q", "qd", "tau")
    _impl = ForwardDynamicsImpl


class InverseDynamics(_DynamicsLayer):
    r"""The joint torques that give the accelerations of a robot.

    Syntax
    ------
    ``InverseDynamics(robot)([q, qd, qdd])``
        The torques of ``robot`` at ``q``, ``qd`` for the accelerations
        ``qdd``.
    ``InverseDynamics(robot)({"q": q, "qd": qd, "qdd": qdd})``
        The same, the streams given by name.

    They are :math:`\tau = M(q)\ddot q + C(q, \dot q)\dot q + g(q)`.

    Parameters
    ----------
    robot : Robot
        The robot, whose parameters the layer computes with.
    rotation, translation, mass, com, inertia : Parameter, Constant or None, default None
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
    qd : Stream
        The joint velocities, one feature per joint in the order of
        ``robot.joints``: ``D=(ndof,)``.
    qdd : Stream
        The joint accelerations, one feature per joint in the order of
        ``robot.joints``: ``D=(ndof,)``.
    All of one window and one sequence, or none. The call takes them in a list, in this order, or in a dict by name.

    Returns
    -------
    Stream
        The joint torques and forces: ``Shape(S, T, (ndof,))`` for streams of ``Shape(S, T, (ndof,))``.
        A robot of 6 joints and ``q`` of ``Shape(S=(), T=1, D=(6,))`` give ``D=(6,)``.

    Raises
    ------
    ValueError
        If a stream is not ``D=(ndof,)`` ("reads q with one feature per
        joint"), the streams differ in window or sequence ("reads streams
        of one shape"), the call has another number of streams, or a parameter given has another shape.
    TypeError
        If the layer is called on a value that is no stream.

    See Also
    --------
    ForwardDynamics : The accelerations of the torques, its inverse.
    Regressor : The same torques, linear in the inertial parameters.
    MassMatrix : The matrix of the accelerations.
    BiasForce : The torques at zero acceleration.

    Notes
    -----
    The recursive Newton-Euler algorithm (Featherstone, 2008) computes

    .. math:: \tau = M(q)\,\ddot q + C(q, \dot q)\,\dot q + g(q)

    in :math:`O(n)`. It differentiates on every backend, with respect to the
    streams and to every parameter: the masses, centres of mass and inertias
    train from measured torques.

    Basic Examples
    --------------
    The pendulum of :class:`ForwardDynamics`: the torque that holds it
    horizontal, :math:`m g l`, and the one that also turns it up at
    1 rad/s², :math:`m g l + I_o`:

    >>> import numpy as np
    >>> from nnodely import Constant, Input, Modely, Output
    >>> from nnodely.robotics import Robot, RobotDef, InverseDynamics
    >>> d = RobotDef.from_types("R")
    >>> pendulum = Robot(d, rotation=d.rotation, translation=d.translation,
    ...     mass=[2.0], com=[[0.0, -0.5, 0.0]],
    ...     inertia=[[0.02, 0.0, 0.0, 0.02, 0.0, 0.01]], gravity=(0.0, -9.81, 0.0))
    >>> q, qd, qdd = (Input(k, dim=1) for k in ("q", "qd", "qdd"))
    >>> tau = Output("tau", InverseDynamics(pendulum)([q, qd, qdd]))
    >>> model = Modely("pendulum", inputs=[q, qd, qdd], outputs=[tau]).build()
    >>> data = {"q": np.full((2, 1), np.pi / 2), "qd": np.zeros((2, 1)), "qdd": np.array([[0.0], [1.0]])}
    >>> np.round(model(data)["tau"], 3)
    array([[ 9.81],
           [10.32]], dtype=float32)

    Scope
    -----
    A window and a sequence are kept, every sample computed alone:

    >>> q_w, qd_w, qdd_w = (Input("q_w", dim=1, tw=3, seq=4), Input("qd_w", dim=1, tw=3, seq=4), Input("qdd_w", dim=1, tw=3, seq=4))
    >>> InverseDynamics(pendulum)([q_w, qd_w, qdd_w]).shape
    Shape(S=(4,), T=3, D=(1,))

    Options
    -------
    A parameter given to the layer replaces that of the robot for this
    layer alone: here a mass of 4 kg, as a Constant.

    >>> heavy = InverseDynamics(pendulum, mass=Constant("m4", value=[4.0]))([q, qd, qdd])
    >>> model = Modely("heavy", inputs=[q, qd, qdd], outputs=[Output("tau", heavy)]).build()
    >>> np.round(model(data)["tau"], 3) + 0.0
    array([[19.62],
           [20.63]], dtype=float32)

    The kinematic ones the same way: ``translation=`` and ``rotation=``.
    ``name`` names the layer, and the stream it returns:

    >>> InverseDynamics(pendulum, name="torques")([q, qd, qdd]).name
    'torques'

    Applications
    ------------
    The mass of the pendulum, from the torques it takes: a robot whose mass
    starts at 1 kg, its centre of mass and inertia known, learns the 2 kg
    of the true one.

    >>> from nnodely import DataLoader, set_seed
    >>> set_seed(0)
    >>> guess = Robot(d, rotation=d.rotation, translation=d.translation, mass=[1.0],
    ...     com=Constant("c", value=[[0.0, -0.5, 0.0]]),
    ...     inertia=Constant("I", value=[[0.02, 0.0, 0.0, 0.02, 0.0, 0.01]]),
    ...     gravity=(0.0, -9.81, 0.0), name="guess")
    >>> fit = InverseDynamics(guess)([q, qd, qdd])
    >>> model = Modely("fit", inputs=[q, qd, qdd], outputs=[Output("fit", fit)])
    >>> _ = model.minimize("torque", fit, Input("tau_meas", dim=1))
    >>> _ = model.build()
    >>> rng = np.random.default_rng(0)
    >>> states = {k: rng.uniform(-2, 2, (64, 1)) for k in ("q", "qd", "qdd")}
    >>> measured = Modely("truth", inputs=[q, qd, qdd], outputs=[tau]).build()(states)["tau"]
    >>> _ = model.train(DataLoader(model, source={**states, "tau_meas": measured}), epochs=200, lr=0.05, verbose=False)
    >>> round(float(guess.mass.value[0]), 1)
    2.0

    Properties & Relations
    ----------------------
    The torques are those of the mass matrix and of the bias:
    :math:`M\ddot q` plus :class:`BiasForce`.

    >>> from nnodely.robotics import BiasForce, MassMatrix
    >>> rebuilt = MassMatrix(pendulum)(q) @ qdd + BiasForce(pendulum)([q, qd])
    >>> outputs = [Output("tau", InverseDynamics(pendulum)([q, qd, qdd])), Output("rebuilt", rebuilt)]
    >>> result = Modely("same", inputs=[q, qd, qdd], outputs=outputs).build()(
    ...     {"q": np.array([[0.3]]), "qd": np.array([[1.0]]), "qdd": np.array([[-2.0]])})
    >>> bool(np.allclose(result["tau"], result["rebuilt"], atol=1e-5))
    True

    Possible Issues
    ---------------
    A joint stream has one feature per joint: declare it with ``dim``.

    >>> InverseDynamics(pendulum)([Input("q3", dim=3), qd, qdd])
    Traceback (most recent call last):
        ...
    ValueError: ...reads q with one feature per joint of 'robot', D=(1,), and 'q3' has D=(3,). Declare it with dim=1.

    The streams are given all at once, in a list or a dict:

    >>> InverseDynamics(pendulum)([q, qd])
    Traceback (most recent call last):
        ...
    ValueError: ...InverseDynamics is called on the streams [q, qd, qdd], got 2.

    .. versionadded:: 2.1
    """

    _streams = ("q", "qd", "qdd")
    _impl = InverseDynamicsImpl


class Regressor(_RobotLayer):
    r"""The matrix of the torques, linear in the inertial parameters.

    Syntax
    ------
    ``Regressor(robot)([q, qd, qdd])``
        The regressor of ``robot`` at ``q``, ``qd`` and ``qdd``:
        ``D=(ndof, 10 ndof)``.
    ``Regressor(robot)({"q": q, "qd": qd, "qdd": qdd})``
        The same, the streams given by name.

    It is the matrix :math:`Y` of :math:`\tau = Y(q, \dot q, \ddot q)\,\pi`,
    with :math:`\pi` the inertial parameters of the bodies.

    Every body has ten inertial parameters, in its joint frame:
    :math:`(m, m c_x, m c_y, m c_z, I_{xx}, I_{xy}, I_{xz}, I_{yy}, I_{yz},
    I_{zz})`, the mass, the first moment of mass and the inertia about the
    origin of the frame, :math:`I_o = I_c + m (\lVert c\rVert^2 1 - c c^T)`:
    those of the robot are ``robot.inertial_params``.
    The columns of :math:`Y` are those of the bodies in the order of
    ``robot.joints``: column :math:`10 j + k` holds the torques of the
    :math:`k`-th parameter of the body of joint :math:`j`. The gravity of
    the robot is in :math:`Y`. The layer reads no dynamic parameter, so it
    does not change in training, but for its kinematic parameters.

    Parameters
    ----------
    robot : Robot
        The robot, whose kinematic parameters and gravity the layer computes
        with.
    rotation, translation : Parameter, Constant or None, default None
        Kinematic parameters to compute with instead of those of the robot, of
        the shapes of ``robot.rotation`` and ``robot.translation``;
        None for those of the robot.
    name : str or None, default None
        The name of the layer.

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
    All of one window and one sequence, or none. The call takes them in a list, in this order, or in a dict by name.

    Returns
    -------
    Stream
        The regressor: ``Shape(S, T, (ndof, 10 ndof))`` for streams of ``Shape(S, T, (ndof,))``.
        A robot of 6 joints gives ``D=(6, 60)``.

    Raises
    ------
    ValueError
        If a stream is not ``D=(ndof,)`` ("reads q with one feature per
        joint"), the streams differ in window or sequence ("reads streams
        of one shape"), the call has another number of streams, or a parameter given has another shape.
    TypeError
        If the layer is called on a value that is no stream.

    See Also
    --------
    InverseDynamics : The torques, :math:`Y \pi`.
    Robot : Its ``inertial_params``, :math:`\pi`.
    :class:`~nnodely.Flatten` : The parameters as one column.

    Notes
    -----
    .. math:: \tau = Y(q, \dot q, \ddot q)\,\pi, \qquad
              \pi = (\pi_1, \dots, \pi_n), \quad
              \pi_j = (m, m c, I_{xx}, I_{xy}, I_{xz}, I_{yy}, I_{yz}, I_{zz})_j

    The torques are linear in :math:`\pi`: given torques measured at many
    states, :math:`\pi` is the least-squares solution of the stacked
    regressors, up to the combinations of parameters no torque sees.

    Basic Examples
    --------------
    The regressor of the pendulum of :class:`ForwardDynamics`, horizontal and
    at rest: only the first moment of mass along the gravity moves its joint.

    >>> import numpy as np
    >>> from nnodely import Constant, Input, Modely, Output
    >>> from nnodely.robotics import Robot, RobotDef, Regressor
    >>> d = RobotDef.from_types("R")
    >>> pendulum = Robot(d, rotation=d.rotation, translation=d.translation,
    ...     mass=[2.0], com=[[0.0, -0.5, 0.0]],
    ...     inertia=[[0.02, 0.0, 0.0, 0.02, 0.0, 0.01]], gravity=(0.0, -9.81, 0.0))
    >>> q, qd, qdd = (Input(k, dim=1) for k in ("q", "qd", "qdd"))
    >>> Y = Regressor(pendulum)([q, qd, qdd])
    >>> Y.shape
    Shape(S=(), T=None, D=(1, 10))
    >>> model = Modely("regressor", inputs=[q, qd, qdd], outputs=[Output("Y", Y)]).build()
    >>> data = {"q": np.array([[np.pi / 2]]), "qd": np.zeros((1, 1)), "qdd": np.zeros((1, 1))}
    >>> np.round(model(data)["Y"], 3) + 0.0
    array([[[ 0.  ,  0.  , -9.81,  0.  ,  0.  ,  0.  ,  0.  ,  0.  ,  0.  ,
              0.  ]]], dtype=float32)

    Scope
    -----
    A window and a sequence are kept, every sample computed alone:

    >>> q_w, qd_w, qdd_w = (Input("q_w", dim=1, tw=3, seq=4), Input("qd_w", dim=1, tw=3, seq=4), Input("qdd_w", dim=1, tw=3, seq=4))
    >>> Regressor(pendulum)([q_w, qd_w, qdd_w]).shape
    Shape(S=(4,), T=3, D=(1, 10))

    Options
    -------
    Kinematic parameters given to the layer replace those of the robot:
    here the pivot moved, which leaves a pendulum turning about z the same.

    >>> moved = Regressor(pendulum, translation=Constant("p", value=[[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]))
    >>> moved([q, qd, qdd]).shape
    Shape(S=(), T=None, D=(1, 10))
    >>> Regressor(pendulum, name="Y")([q, qd, qdd]).name
    'Y'

    Applications
    ------------
    The inertial parameters by least squares, from the torques at 50 states:
    the first moment :math:`m c_y` and the inertia :math:`I_{zz}` about the
    pivot.

    >>> from nnodely.robotics import InverseDynamics
    >>> outputs = [Output("Y", Y), Output("tau", InverseDynamics(pendulum)([q, qd, qdd]))]
    >>> rng = np.random.default_rng(0)
    >>> states = {k: rng.uniform(-1.0, 1.0, (50, 1)) for k in ("q", "qd", "qdd")}
    >>> measured = Modely("measured", inputs=[q, qd, qdd], outputs=outputs).build()(states)
    >>> found = np.linalg.lstsq(measured["Y"].reshape(50, 10), measured["tau"].reshape(50), rcond=1e-5)[0]
    >>> bool(np.allclose(found[[2, 9]], [-1.0, 0.51], atol=1e-3))
    True

    Properties & Relations
    ----------------------
    The regressor times the inertial parameters, :class:`~nnodely.Flatten` making
    them one column, is the inverse dynamics:

    >>> from nnodely import Flatten
    >>> from nnodely.robotics import InverseDynamics
    >>> outputs = [
    ...     Output("linear", Y @ Flatten()(pendulum.inertial_params)),
    ...     Output("tau", InverseDynamics(pendulum)([q, qd, qdd])),
    ... ]
    >>> model = Modely("linear", inputs=[q, qd, qdd], outputs=outputs).build()
    >>> result = model({"q": np.array([[0.3]]), "qd": np.array([[1.0]]), "qdd": np.array([[-2.0]])})
    >>> bool(np.allclose(result["linear"], result["tau"], atol=1e-5))
    True

    Possible Issues
    ---------------
    A joint stream has one feature per joint: declare it with ``dim``.

    >>> Regressor(pendulum)([Input("q3", dim=3), qd, qdd])
    Traceback (most recent call last):
        ...
    ValueError: ...reads q with one feature per joint of 'robot', D=(1,), and 'q3' has D=(3,). Declare it with dim=1.

    .. versionadded:: 2.1
    """

    _streams = ("q", "qd", "qdd")
    _impl = RegressorImpl

    def __init__(
        self,
        robot: Robot | dict,
        rotation: Parameter | Constant | bool | None = None,
        translation: Parameter | Constant | bool | None = None,
        name: str | None = None,
    ):
        super().__init__(robot, rotation, translation, name)

    def _out_dim(self):
        return (self._robot.ndof, 10 * self._robot.ndof)


class MassMatrix(_DynamicsLayer):
    r"""The joint-space mass matrix :math:`M(q)` of a robot.

    Syntax
    ------
    ``MassMatrix(robot)(q)``
        The mass matrix of ``robot`` at ``q``: ``D=(ndof, ndof)``.

    Parameters
    ----------
    robot : Robot
        The robot, whose parameters the layer computes with.
    rotation, translation, mass, com, inertia : Parameter, Constant or None, default None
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
        The mass matrix, symmetric and positive definite: ``Shape(S, T, (ndof, ndof))`` for streams of ``Shape(S, T, (ndof,))``.
        A robot of 6 joints gives ``D=(6, 6)``.

    Raises
    ------
    ValueError
        If a stream is not ``D=(ndof,)`` ("reads q with one feature per
        joint"), or a parameter given has another shape.
    TypeError
        If the layer is called on a value that is no stream.

    See Also
    --------
    InverseDynamics : The torques, :math:`M \ddot q` plus the bias.
    ForwardDynamics : The accelerations, which invert it.
    CenterOfMassJacobian : The Jacobian of the centre of mass.

    Notes
    -----
    The kinetic energy of the robot is :math:`\tfrac12 \dot q^T M(q)\,\dot q`.
    The composite-rigid-body algorithm (Featherstone, 2008) computes
    :math:`M` in :math:`O(n^2)`.

    Basic Examples
    --------------
    The pendulum of :class:`ForwardDynamics`: its inertia about the pivot,
    :math:`I_{zz} + m l^2`, the same at every angle:

    >>> import numpy as np
    >>> from nnodely import Constant, Input, Modely, Output
    >>> from nnodely.robotics import Robot, RobotDef, MassMatrix
    >>> d = RobotDef.from_types("R")
    >>> pendulum = Robot(d, rotation=d.rotation, translation=d.translation,
    ...     mass=[2.0], com=[[0.0, -0.5, 0.0]],
    ...     inertia=[[0.02, 0.0, 0.0, 0.02, 0.0, 0.01]], gravity=(0.0, -9.81, 0.0))
    >>> q = Input("q", dim=1)
    >>> M = Output("M", MassMatrix(pendulum)(q))
    >>> model = Modely("pendulum", inputs=[q], outputs=[M]).build()
    >>> np.round(model({"q": np.array([[0.0], [1.0]])})["M"][:, 0, 0], 3)
    array([0.51, 0.51], dtype=float32)

    Scope
    -----
    A window and a sequence are kept, every sample computed alone:

    >>> q_w = Input("q_w", dim=1, tw=3, seq=4)
    >>> MassMatrix(pendulum)(q_w).shape
    Shape(S=(4,), T=3, D=(1, 1))

    Options
    -------
    A parameter given to the layer replaces that of the robot for this
    layer alone: here a mass of 4 kg, as a Constant.

    >>> heavy = MassMatrix(pendulum, mass=Constant("m4", value=[4.0]))(q)
    >>> model = Modely("heavy", inputs=[q], outputs=[Output("M", heavy)]).build()
    >>> np.round(model({"q": np.zeros((1, 1))})["M"], 3) + 0.0
    array([[[1.01]]], dtype=float32)

    The kinematic ones the same way: ``translation=`` and ``rotation=``.
    ``name`` names the layer, and the stream it returns:

    >>> MassMatrix(pendulum, name="M")(q).name
    'M'

    Applications
    ------------
    The kinetic energy, :math:`\tfrac12 \dot q^T M \dot q`, of the pendulum
    at 2 rad/s:

    >>> qd = Input("qd", dim=1)
    >>> energy = Output("energy", 0.5 * (qd @ (MassMatrix(pendulum)(q) @ qd)))
    >>> model = Modely("energy", inputs=[q, qd], outputs=[energy]).build()
    >>> np.round(model({"q": np.zeros((1, 1)), "qd": np.full((1, 1), 2.0)})["energy"], 3)
    array([[1.02]], dtype=float32)

    Properties & Relations
    ----------------------
    A unit acceleration adds a column of :math:`M` to the torques:

    >>> from nnodely.robotics import InverseDynamics
    >>> qd, qdd = Input("qd", dim=1), Input("qdd", dim=1)
    >>> tau = Output("tau", InverseDynamics(pendulum)([q, qd, qdd]))
    >>> model = Modely("columns", inputs=[q, qd, qdd], outputs=[tau]).build()
    >>> result = model({"q": np.ones((2, 1)), "qd": np.zeros((2, 1)), "qdd": np.array([[0.0], [1.0]])})
    >>> np.round(result["tau"][1] - result["tau"][0], 3)
    array([0.51], dtype=float32)

    Possible Issues
    ---------------
    A joint stream has one feature per joint: declare it with ``dim``.

    >>> MassMatrix(pendulum)(Input("q3", dim=3))
    Traceback (most recent call last):
        ...
    ValueError: ...reads q with one feature per joint of 'robot', D=(1,), and 'q3' has D=(3,). Declare it with dim=1.

    .. versionadded:: 2.1
    """

    _impl = MassMatrixImpl

    def _out_dim(self):
        return (self._robot.ndof, self._robot.ndof)


class BiasForce(_DynamicsLayer):
    r"""The joint torques of a robot at zero acceleration.

    Syntax
    ------
    ``BiasForce(robot)([q, qd])``
        The torques of ``robot`` at ``q`` and ``qd``.
    ``BiasForce(robot)({"q": q, "qd": qd})``
        The same, the streams given by name.

    They are :math:`C(q, \dot q)\dot q + g(q)`, those of
    :class:`InverseDynamics` for :math:`\ddot q = 0`.

    Parameters
    ----------
    robot : Robot
        The robot, whose parameters the layer computes with.
    rotation, translation, mass, com, inertia : Parameter, Constant or None, default None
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
    qd : Stream
        The joint velocities, one feature per joint in the order of
        ``robot.joints``: ``D=(ndof,)``.
    All of one window and one sequence, or none. The call takes them in a list, in this order, or in a dict by name.

    Returns
    -------
    Stream
        The torques: ``Shape(S, T, (ndof,))`` for streams of ``Shape(S, T, (ndof,))``.
        A robot of 6 joints gives ``D=(6,)``.

    Raises
    ------
    ValueError
        If a stream is not ``D=(ndof,)`` ("reads q with one feature per
        joint"), the streams differ in window or sequence ("reads streams
        of one shape"), the call has another number of streams, or a parameter given has another shape.
    TypeError
        If the layer is called on a value that is no stream.

    See Also
    --------
    CoriolisTerm : Its velocity part.
    GravityTerm : Its gravity part.
    InverseDynamics : The torques of any acceleration.

    Notes
    -----
    .. math:: h(q, \dot q) = C(q, \dot q)\,\dot q + g(q)

    Basic Examples
    --------------
    The pendulum of :class:`ForwardDynamics`, horizontal: a single joint
    has no Coriolis torque, so the bias is the gravity alone, whatever the
    velocity.

    >>> import numpy as np
    >>> from nnodely import Constant, Input, Modely, Output
    >>> from nnodely.robotics import Robot, RobotDef, BiasForce
    >>> d = RobotDef.from_types("R")
    >>> pendulum = Robot(d, rotation=d.rotation, translation=d.translation,
    ...     mass=[2.0], com=[[0.0, -0.5, 0.0]],
    ...     inertia=[[0.02, 0.0, 0.0, 0.02, 0.0, 0.01]], gravity=(0.0, -9.81, 0.0))
    >>> q, qd = Input("q", dim=1), Input("qd", dim=1)
    >>> h = Output("h", BiasForce(pendulum)([q, qd]))
    >>> model = Modely("pendulum", inputs=[q, qd], outputs=[h]).build()
    >>> data = {"q": np.full((2, 1), np.pi / 2), "qd": np.array([[0.0], [3.0]])}
    >>> np.round(model(data)["h"], 3)
    array([[9.81],
           [9.81]], dtype=float32)

    Scope
    -----
    A window and a sequence are kept, every sample computed alone:

    >>> q_w, qd_w = (Input("q_w", dim=1, tw=3, seq=4), Input("qd_w", dim=1, tw=3, seq=4))
    >>> BiasForce(pendulum)([q_w, qd_w]).shape
    Shape(S=(4,), T=3, D=(1,))

    Options
    -------
    A parameter given to the layer replaces that of the robot for this
    layer alone: here a mass of 4 kg, as a Constant.

    >>> heavy = BiasForce(pendulum, mass=Constant("m4", value=[4.0]))([q, qd])
    >>> model = Modely("heavy", inputs=[q, qd], outputs=[Output("h", heavy)]).build()
    >>> np.round(model(data)["h"], 3) + 0.0
    array([[19.62],
           [19.62]], dtype=float32)

    The kinematic ones the same way: ``translation=`` and ``rotation=``.
    ``name`` names the layer, and the stream it returns:

    >>> BiasForce(pendulum, name="bias")([q, qd]).name
    'bias'

    Applications
    ------------
    The computed-torque control: with the bias compensated, the joint follows
    the acceleration :math:`4 (q_{\text{ref}} - q) - 4 \dot q`. Here 1 rad
    from its reference, at rest, the pendulum takes
    :math:`4 I_o + m g l`:

    >>> from nnodely.robotics import MassMatrix
    >>> q_ref = Input("q_ref", dim=1)
    >>> wanted = 4.0 * (q_ref - q) - 4.0 * qd
    >>> tau = Output("tau", MassMatrix(pendulum)(q) @ wanted + BiasForce(pendulum)([q, qd]))
    >>> control = Modely("control", inputs=[q, qd, q_ref], outputs=[tau]).build()
    >>> np.round(control({"q": np.full((1, 1), np.pi / 2), "qd": np.zeros((1, 1)), "q_ref": np.full((1, 1), np.pi / 2 + 1.0)})["tau"], 3)
    array([[11.85]], dtype=float32)

    Properties & Relations
    ----------------------
    It is the sum of :class:`CoriolisTerm` and :class:`GravityTerm`:

    >>> from nnodely.robotics import CoriolisTerm, GravityTerm
    >>> parts = CoriolisTerm(pendulum)([q, qd]) + GravityTerm(pendulum)(q)
    >>> outputs = [Output("h", BiasForce(pendulum)([q, qd])), Output("parts", parts)]
    >>> result = Modely("sum", inputs=[q, qd], outputs=outputs).build()(data)
    >>> bool(np.allclose(result["h"], result["parts"], atol=1e-5))
    True

    Possible Issues
    ---------------
    A joint stream has one feature per joint: declare it with ``dim``.

    >>> BiasForce(pendulum)([Input("q3", dim=3), qd])
    Traceback (most recent call last):
        ...
    ValueError: ...reads q with one feature per joint of 'robot', D=(1,), and 'q3' has D=(3,). Declare it with dim=1.

    .. versionadded:: 2.1
    """

    _streams = ("q", "qd")
    _impl = BiasForceImpl


class CoriolisTerm(_DynamicsLayer):
    r"""The Coriolis and centrifugal torques, :math:`C(q, \dot q)\dot q`.

    Syntax
    ------
    ``CoriolisTerm(robot)([q, qd])``
        The torques of ``robot`` at ``q`` and ``qd``.
    ``CoriolisTerm(robot)({"q": q, "qd": qd})``
        The same, the streams given by name.

    They are those of :class:`InverseDynamics` without the gravity, for
    :math:`\ddot q = 0`.

    Parameters
    ----------
    robot : Robot
        The robot, whose parameters the layer computes with.
    rotation, translation, mass, com, inertia : Parameter, Constant or None, default None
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
    qd : Stream
        The joint velocities, one feature per joint in the order of
        ``robot.joints``: ``D=(ndof,)``.
    All of one window and one sequence, or none. The call takes them in a list, in this order, or in a dict by name.

    Returns
    -------
    Stream
        The torques: ``Shape(S, T, (ndof,))`` for streams of ``Shape(S, T, (ndof,))``.
        A robot of 6 joints gives ``D=(6,)``.

    Raises
    ------
    ValueError
        If a stream is not ``D=(ndof,)`` ("reads q with one feature per
        joint"), the streams differ in window or sequence ("reads streams
        of one shape"), the call has another number of streams, or a parameter given has another shape.
    TypeError
        If the layer is called on a value that is no stream.

    See Also
    --------
    BiasForce : With the gravity.
    GravityTerm : The gravity alone.
    MassMatrix : Whose derivatives give :math:`C`.

    Notes
    -----
    The torques are quadratic in the velocities, and zero at rest:

    .. math:: C(q, \dot q)\,\dot q = h(q, \dot q) - g(q)

    Basic Examples
    --------------
    Two links of 1 kg in a plane, each 1 m long with its centre of mass at
    its end. With the first joint still and the second turning at 1 rad/s,
    the centrifugal force of the second body pulls on the first joint:
    :math:`-m_2 l_1 l_2 \sin q_2 \dot q_2^2`.

    >>> import numpy as np
    >>> from nnodely import Constant, Input, Modely, Output
    >>> from nnodely.robotics import Robot, RobotDef, CoriolisTerm
    >>> d = RobotDef.from_types("RR")
    >>> translation = d.translation
    >>> translation[1] = [1.0, 0.0, 0.0]
    >>> arm = Robot(d, rotation=d.rotation, translation=translation,
    ...     com=[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], inertia=np.full((2, 6), 1e-6) * [1, 0, 0, 1, 0, 1])
    >>> q, qd = Input("q", dim=2), Input("qd", dim=2)
    >>> c = Output("c", CoriolisTerm(arm)([q, qd]))
    >>> model = Modely("arm", inputs=[q, qd], outputs=[c]).build()
    >>> data = {"q": np.array([[0.0, np.pi / 2]]), "qd": np.array([[0.0, 1.0]])}
    >>> np.round(model(data)["c"], 3) + 0.0
    array([[-1.,  0.]], dtype=float32)

    Scope
    -----
    A window and a sequence are kept, every sample computed alone:

    >>> q_w, qd_w = (Input(k, dim=2, tw=3, seq=4) for k in ("q_w", "qd_w"))
    >>> CoriolisTerm(arm)([q_w, qd_w]).shape
    Shape(S=(4,), T=3, D=(2,))

    Options
    -------
    A parameter given to the layer replaces that of the robot for this
    layer alone: here masses of 2 kg, which double the torques.

    >>> heavy = CoriolisTerm(arm, mass=Constant("m2", value=[2.0, 2.0]))([q, qd])
    >>> model = Modely("heavy", inputs=[q, qd], outputs=[Output("c", heavy)]).build()
    >>> np.round(model(data)["c"], 3) + 0.0
    array([[-2.,  0.]], dtype=float32)
    >>> CoriolisTerm(arm, name="coriolis")([q, qd]).name
    'coriolis'

    Applications
    ------------
    The torques of the arm at constant speed, its gravity balanced: the
    Coriolis ones, and a viscous friction to learn.

    >>> from nnodely import Parameter
    >>> friction = Parameter("friction", value=[0.1, 0.1])
    >>> tau = Output("tau", CoriolisTerm(arm)([q, qd]) + friction * qd)
    >>> constant_speed = Modely("friction", inputs=[q, qd], outputs=[tau]).build()
    >>> np.round(constant_speed(data)["tau"], 3) + 0.0
    array([[-1. ,  0.1]], dtype=float32)

    Properties & Relations
    ----------------------
    The torques grow with the square of the velocities:

    >>> np.round(model({"q": data["q"], "qd": 2.0 * data["qd"]})["c"], 3) + 0.0
    array([[-8.,  0.]], dtype=float32)

    Possible Issues
    ---------------
    A joint stream has one feature per joint: declare it with ``dim``.

    >>> CoriolisTerm(arm)([Input("q3", dim=3), qd])
    Traceback (most recent call last):
        ...
    ValueError: ...reads q with one feature per joint of 'robot', D=(2,), and 'q3' has D=(3,). Declare it with dim=2.

    .. versionadded:: 2.1
    """

    _streams = ("q", "qd")
    _impl = CoriolisTermImpl


class GravityTerm(_DynamicsLayer):
    r"""The gravity torques :math:`g(q)` of a robot.

    Syntax
    ------
    ``GravityTerm(robot)(q)``
        The torques that hold ``robot`` still at ``q``.

    They are those of :class:`InverseDynamics` at rest.

    Parameters
    ----------
    robot : Robot
        The robot, whose parameters the layer computes with.
    rotation, translation, mass, com, inertia : Parameter, Constant or None, default None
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
        The torques: ``Shape(S, T, (ndof,))`` for streams of ``Shape(S, T, (ndof,))``.
        A robot of 6 joints gives ``D=(6,)``.

    Raises
    ------
    ValueError
        If a stream is not ``D=(ndof,)`` ("reads q with one feature per
        joint"), or a parameter given has another shape.
    TypeError
        If the layer is called on a value that is no stream.

    See Also
    --------
    BiasForce : With the Coriolis torques.
    CenterOfMassJacobian : Whose transpose gives them.
    Robot : Its ``gravity``.

    Notes
    -----
    The weight of the whole robot acts at its centre of mass:

    .. math:: g(q) = -m\, J_c(q)^T\, \mathbf{g}

    with :math:`m` the mass of the bodies, :math:`J_c` the Jacobian of their
    centre of mass and :math:`\mathbf{g}` the gravity of the robot.

    Basic Examples
    --------------
    The pendulum of :class:`ForwardDynamics`: :math:`m g l \sin q`.

    >>> import numpy as np
    >>> from nnodely import Constant, Input, Modely, Output
    >>> from nnodely.robotics import Robot, RobotDef, GravityTerm
    >>> d = RobotDef.from_types("R")
    >>> pendulum = Robot(d, rotation=d.rotation, translation=d.translation,
    ...     mass=[2.0], com=[[0.0, -0.5, 0.0]],
    ...     inertia=[[0.02, 0.0, 0.0, 0.02, 0.0, 0.01]], gravity=(0.0, -9.81, 0.0))
    >>> q = Input("q", dim=1)
    >>> g = Output("g", GravityTerm(pendulum)(q))
    >>> model = Modely("pendulum", inputs=[q], outputs=[g]).build()
    >>> np.round(model({"q": np.array([[0.0], [np.pi / 6], [np.pi / 2]])})["g"], 3) + 0.0
    array([[0.   ],
           [4.905],
           [9.81 ]], dtype=float32)

    Scope
    -----
    A window and a sequence are kept, every sample computed alone:

    >>> q_w = Input("q_w", dim=1, tw=3, seq=4)
    >>> GravityTerm(pendulum)(q_w).shape
    Shape(S=(4,), T=3, D=(1,))

    Options
    -------
    A parameter given to the layer replaces that of the robot for this
    layer alone: here a mass of 4 kg, as a Constant.

    >>> heavy = GravityTerm(pendulum, mass=Constant("m4", value=[4.0]))(q)
    >>> model = Modely("heavy", inputs=[q], outputs=[Output("g", heavy)]).build()
    >>> np.round(model({"q": np.full((1, 1), np.pi / 2)})["g"], 3) + 0.0
    array([[19.62]], dtype=float32)

    The kinematic ones the same way: ``translation=`` and ``rotation=``.
    ``name`` names the layer, and the stream it returns:

    >>> GravityTerm(pendulum, name="gravity_torques")(q).name
    'gravity_torques'

    Applications
    ------------
    A position control with the gravity compensated: a spring of 10 N m/rad
    pulls the joint to its reference, 0.1 rad away.

    >>> q_ref = Input("q_ref", dim=1)
    >>> tau = Output("tau", 10.0 * (q_ref - q) + GravityTerm(pendulum)(q))
    >>> control = Modely("control", inputs=[q, q_ref], outputs=[tau]).build()
    >>> np.round(control({"q": np.full((1, 1), np.pi / 6), "q_ref": np.full((1, 1), np.pi / 6 + 0.1)})["tau"], 3)
    array([[5.905]], dtype=float32)

    Properties & Relations
    ----------------------
    They are the weight of the robot at its centre of mass,
    :math:`-m J_c^T \mathbf{g}`:

    >>> from nnodely.robotics import CenterOfMassJacobian
    >>> weight = -2.0 * CenterOfMassJacobian(pendulum)(q).T @ Constant("gravity", value=[0.0, -9.81, 0.0])
    >>> outputs = [Output("g", GravityTerm(pendulum)(q)), Output("weight", weight)]
    >>> result = Modely("weight", inputs=[q], outputs=outputs).build()({"q": np.array([[0.4]])})
    >>> bool(np.allclose(result["g"], result["weight"], atol=1e-5))
    True

    Possible Issues
    ---------------
    A joint stream has one feature per joint: declare it with ``dim``.

    >>> GravityTerm(pendulum)(Input("q3", dim=3))
    Traceback (most recent call last):
        ...
    ValueError: ...reads q with one feature per joint of 'robot', D=(1,), and 'q3' has D=(3,). Declare it with dim=1.

    .. versionadded:: 2.1
    """

    _impl = GravityTermImpl
