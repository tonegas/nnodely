"""The parameters of a robot, as the streams its layers compute with."""

from __future__ import annotations

import math
from typing import Any

import keras
import numpy as np

from nnodely.constraints import Inertia, Positive, Rotation
from nnodely.core.layer import Layer
from nnodely.core.checks import _shown
from nnodely.core.stream import Node, Stream
from nnodely.layers.parameter import Constant, Parameter
from nnodely.layers.transforms import _LEVI
from nnodely.robotics.algorithms import _inertial_params
from nnodely.robotics.description import RobotDef

_GRAVITY = (0.0, 0.0, -9.81)
# The random step, a standard deviation per axis, that the joints of a robot
# made from joint types start from, away from the coinciding frames of its
# description: there no gradient moves them. Small, so that values given
# for the description stay close.
_START_ANGLE, _START_TRANSLATION = math.radians(5.0), 0.01
# The smallest mass and eigenvalue of the second moment of a body: above
# zero, so that every body keeps a positive definite spatial inertia, and the
# forward dynamics a mass matrix they can invert, even when projected.
_MASS_EPS, _MOMENT_EPS = 1e-6, 1e-12


class Robot:
    r"""The parameters of a fixed-base robot, as streams.

    Syntax
    ------
    ``Robot(definition)``
        The robot of ``definition``, a :class:`RobotDef`, every parameter by
        default.
    ``Robot(definition, rotation=..., mass=...)``
        The same, with the parameters given.

    They are the frames of its joints and the bodies they move.

    Every parameter is given as the kernel of a :class:`~nnodely.Fir`: a
    :class:`~nnodely.Parameter` or a :class:`~nnodely.Constant` is used as it
    is; values make a Parameter ``<name>_<parameter>`` starting from them, with the
    constraint of the default one; left out, the parameter is the default,
    which starts from the nominal values of ``definition``, but for the
    frames of a robot of joint types (see below):

    - ``rotation``, the rotation of the frame of every joint in its parent
      body, ``D=(rows, 3, 3)``: a :class:`~nnodely.constraints.Rotation`;
    - ``translation``, the translation of the same frames, ``D=(rows, 3)``;
    - ``mass``, the mass of every body, ``D=(ndof,)``: at least 1e-6 kg
      (:class:`~nnodely.constraints.Positive`);
    - ``com``, the centre of mass of every body in its frame,
      ``D=(ndof, 3)``;
    - ``inertia``, the inertia of every body about its centre of mass in the
      axes of its frame, ``D=(ndof, 6)``, each row ``(ixx, ixy, ixz, iyy,
      iyz, izz)`` as in a URDF: its principal moments meet the triangle
      inequality (:class:`~nnodely.constraints.Inertia`).

    The default kinematic parameters are Constants for a robot of a URDF,
    whose geometry is that of its drawing, and Parameters for one of joint
    types; the dynamic ones are Parameters. The nominal frames of a robot of
    joint types coincide, and there no gradient moves them: its frames start
    from them, but for the joints between the first and ``ee``, each turned
    by a random rotation of 5 degrees and moved by a random translation of
    1 cm (standard deviations per axis), drawn by NumPy:
    :func:`~nnodely.set_seed` makes them the same from one run to the next.
    The constraints keep every body physical, and so every mass matrix
    positive definite, while the model trains. For another constraint, or another method, give a Parameter of
    one's own, starting from the nominal values of the description.

    The parameters are shared by every layer built on the robot, so that
    :class:`ForwardDynamics` and :class:`InverseDynamics` of one robot train
    the same values. Freeze one of them to train the others.

    The root is fixed in the world, with the gravity along ``gravity`` in
    its frame. Some parameters move no torque: where the robot stands, its
    translation and its rotation about the gravity, and the end effector,
    which no body carries. Their gradient is zero but for the rounding,
    which an optimizer that scales its steps, as Adam does, turns into a
    drift: torques alone do not keep them where they start.

    Parameters
    ----------
    definition : RobotDef
        The description of the robot.
    rotation, translation, mass, com, inertia : Parameter, Constant, array or None, default None
        The parameters, as listed above; None for the default.
    gravity : tuple of float, default (0.0, 0.0, -9.81)
        The gravity acceleration in the frame of the root.
    name : str or None, default None
        The prefix of the names of the Parameters and Constants the robot
        makes; None for the name of the description.

    Attributes
    ----------
    definition : RobotDef
        The description of the robot.
    joints : list of str
        The degrees of freedom, those of ``definition``.
    bodies : list of list of str
        The links of every body, those of ``definition``.
    links : list of str
        The frames, those of ``definition``.
    ndof : int
        The number of degrees of freedom.
    gravity : numpy.ndarray
        The gravity acceleration in the frame of the root, ``(3,)``.
    rotation : Parameter or Constant
        The rotation of the frame of every joint, as listed above.
    translation : Parameter or Constant
        The translation of the same frames.
    mass : Parameter or Constant
        The mass of every body.
    com : Parameter or Constant
        The centre of mass of every body.
    inertia : Parameter or Constant
        The inertia of every body.
    inertial_params : Stream
        The inertial parameters :math:`\pi` of every body, ``D=(ndof, 10)``,
        each row :math:`(m, m c_x, m c_y, m c_z, I_{xx}, I_{xy}, I_{xz},
        I_{yy}, I_{yz}, I_{zz})`: the mass, its first moment and the inertia
        about the origin of the body frame. The dynamics are linear in them,
        :math:`\tau = Y \pi` (see :class:`Regressor`).
    nominal_mass : Constant
        The nominal masses of the description, which training does not
        change: a target to keep the trained ones close to, as in
        ``model.minimize("prior", source=robot.mass,
        target=robot.nominal_mass)``.
    nominal_com : Constant
        The same for the centres of mass.
    nominal_inertia : Constant
        The same for the inertias.
    nominal_inertial_params : Constant
        The same for the inertial parameters.
    nominal_rotation : Constant
        The rotations of the description: for a robot of joint types, those
        where the frames coincide, not the random start.
    nominal_translation : Constant
        The same for the translations.

    Raises
    ------
    TypeError
        If ``definition`` is no RobotDef, or a parameter is a stream other
        than a Parameter or a Constant.
    ValueError
        If a parameter has another shape, or ``gravity`` is no vector of 3.

    See Also
    --------
    RobotDef : The description a robot is made of.
    InverseDynamics : The torques of a robot.
    ForwardKinematics : The pose of one of its frames.
    Regressor : The torques, linear in ``inertial_params``.

    Notes
    -----
    The inertia of a body about the origin of its frame, in
    ``inertial_params``, comes from the inertia :math:`I_c` about its centre
    of mass :math:`c`, by the parallel-axis theorem:

    .. math:: I = I_c + m \left(c^T c\, 1 - c\, c^T\right)

    Basic Examples
    --------------
    A robot from the types of its joints, here two revolute ones:

    >>> from nnodely.robotics import Robot, RobotDef
    >>> d = RobotDef.from_types("RR")
    >>> robot = Robot(d)
    >>> robot.joints, robot.mass.value
    (['joint1', 'joint2'], array([1., 1.], dtype=float32))

    A robot from a URDF, given as text or as the path of its file:

    >>> urdf = '''<robot name="pendulum">
    ...   <link name="base"/>
    ...   <link name="arm">
    ...     <inertial><origin xyz="0 0 -0.5"/><mass value="2"/>
    ...       <inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.01"/></inertial>
    ...   </link>
    ...   <joint name="hinge" type="revolute">
    ...     <parent link="base"/><child link="arm"/><axis xyz="0 1 0"/>
    ...   </joint>
    ... </robot>'''
    >>> pendulum = Robot(RobotDef.from_urdf(urdf))
    >>> pendulum.joints, pendulum.mass.value
    (['hinge'], array([2.], dtype=float32))

    Scope
    -----
    A robot of a URDF keeps its geometry as Constants, and trains its
    bodies:

    >>> type(pendulum.rotation).__name__, type(pendulum.mass).__name__
    ('Constant', 'Parameter')
    >>> pendulum.inertial_params.shape
    Shape(S=(), T=None, D=(1, 10))

    Options
    -------
    Values start a Parameter ``<name>_<parameter>``, with the constraint of
    the default one:

    >>> robot = Robot(d, mass=[2.0, 1.5], name="arm")
    >>> robot.mass.name, robot.mass.value, robot.mass.constraint
    ('arm_mass', array([2. , 1.5], dtype=float32), Positive(eps=1e-06, method='transform'))

    A Parameter of one's own brings its own constraint and start:

    >>> from nnodely import Parameter
    >>> from nnodely import constraints as C
    >>> robot = Robot(d, mass=Parameter("m", value=[2.0, 1.5], constraint=C.Positive(eps=0.1)))
    >>> robot.mass.constraint
    Positive(eps=0.1)

    The kinematic parameters, ``rotation`` and ``translation``, are given
    the same way; values of the description make a robot of joint types
    exact, not started a small random step away:

    >>> robot = Robot(d, rotation=d.rotation, translation=d.translation, name="exact")
    >>> robot.translation.name
    'exact_translation'

    A Constant keeps a parameter known, such as the inertias:

    >>> from nnodely import Constant
    >>> Robot(d, inertia=Constant("known_inertia", value=d.inertia)).inertia.name
    'known_inertia'

    ``gravity`` is the gravity in the root frame:

    >>> Robot(d, gravity=(0.0, -9.81, 0.0), name="wall").gravity
    array([ 0.  , -9.81,  0.  ], dtype=float32)

    ``name`` prefixes the Parameters and Constants the robot makes:

    >>> Robot(d, name="left").inertia.name
    'left_inertia'

    Applications
    ------------
    The torques of the pendulum with its mass alone to learn, the centre of
    mass and the inertia known:

    >>> from nnodely import Input, Modely, Output
    >>> from nnodely.robotics import InverseDynamics
    >>> d_urdf = RobotDef.from_urdf(urdf)
    >>> pendulum = Robot(d_urdf, com=Constant("com", value=d_urdf.com), inertia=Constant("inertia", value=d_urdf.inertia))
    >>> q, qd, qdd = (Input(k, dim=1) for k in ("q", "qd", "qdd"))
    >>> tau = Output("tau", InverseDynamics(pendulum)([q, qd, qdd]))
    >>> [p.name for p in Modely("pendulum", inputs=[q, qd, qdd], outputs=[tau]).parameters]
    ['pendulum_mass']

    Properties & Relations
    ----------------------
    The nominal values are Constants of the description, to keep the
    trained ones close to:

    >>> robot = Robot(d, name="prior")
    >>> robot.nominal_mass.name, robot.nominal_mass.value
    ('prior_nominal_mass', array([1., 1.], dtype=float32))

    Possible Issues
    ---------------
    A parameter has the shape of the description:

    >>> Robot(d, mass=[1.0])
    Traceback (most recent call last):
        ...
    ValueError: Robot: mass of 'robot' has D=(2,), one row per body; got D=(1,). Give it of that shape, or leave it out for the default.

    A robot is made of a description, not of the path of a URDF:

    >>> Robot("panda.urdf")
    Traceback (most recent call last):
        ...
    TypeError: Robot: definition is the description of the robot, a RobotDef such as RobotDef.from_urdf('panda.urdf') or RobotDef.from_types('RRP'); got str.

    .. versionadded:: 2.1
    """

    _LABELS = ("rotation", "translation", "mass", "com", "inertia")

    name = Node.name  # checked as the name of a layer, on renaming too

    def __init__(
        self,
        definition: RobotDef,
        rotation: Parameter | Constant | Any = None,
        translation: Parameter | Constant | Any = None,
        mass: Parameter | Constant | Any = None,
        com: Parameter | Constant | Any = None,
        inertia: Parameter | Constant | Any = None,
        gravity: tuple[float, float, float] = _GRAVITY,
        name: str | None = None,
    ):
        if not isinstance(definition, RobotDef):
            raise TypeError(
                "Robot: definition is the description of the robot, a RobotDef "
                "such as RobotDef.from_urdf('panda.urdf') or "
                f"RobotDef.from_types('RRP'); got "
                f"{type(definition).__name__}."
            )
        self.definition = definition
        definition._fixed = True
        self.gravity = np.asarray(gravity, dtype=np.float32)
        if self.gravity.shape != (3,):
            raise ValueError(
                f"Robot: gravity is the acceleration vector (x, y, z) in the root "
                f"frame, got {gravity!r}."
            )
        self.name = definition.name if name is None else name
        given = {
            "rotation": rotation,
            "translation": translation,
            "mass": mass,
            "com": com,
            "inertia": inertia,
        }
        for label, value in given.items():
            self._check(label, value)
        self._given = given
        # The streams and Constants made from them, each made once.
        self._made: dict[str, Any] = {}

    def _shape(self, label: str) -> tuple[int, ...]:
        rows, n = len(self.definition._tree.rotation), self.ndof
        return {
            "rotation": (rows, 3, 3),
            "translation": (rows, 3),
            "mass": (n,),
            "com": (n, 3),
            "inertia": (n, 6),
        }[label]

    def _check(self, label: str, value) -> None:
        if value is None:
            return
        shape = self._shape(label)
        if isinstance(value, Stream):
            if not isinstance(value, (Parameter, Constant)):
                raise TypeError(
                    f"Robot: {label} is a Parameter, a Constant or values; "
                    f"{value.name!r} is a stream the model computes, which a "
                    "robot does not take. Give a Parameter or a Constant."
                )
            got = tuple(value.dim)
        else:
            got = np.shape(value)
        if got != shape:
            raise ValueError(
                f"Robot: {label} of {self.name!r} has D={shape}, one row per "
                f"{'frame' if label in ('rotation', 'translation') else 'body'}; "
                f"got D={got}. Give it of that shape, or leave it out for the "
                "default."
            )

    def _stream(self, label: str) -> Parameter | Constant:
        """The parameter ``label``. Made the first time it is read, so that a
        robot rebuilt from the config of a saved layer, which reads its
        weights from the file, makes none."""
        if label not in self._made:
            value = self._given[label]
            if not isinstance(value, Stream):
                label_name = f"{self.name}_{label}"
                kinematic = label in ("rotation", "translation")
                urdf = "urdf" in self.definition._config
                if value is None and kinematic and urdf:
                    value = Constant(label_name, value=getattr(self.definition, label))
                else:
                    if value is None:
                        value = (
                            self._once("start", self._random_start)[label]
                            if kinematic
                            else getattr(self.definition, label)
                        )
                    value = Parameter(
                        label_name, value=value, constraint=self._constraint(label)
                    )
            self._made[label] = value
        return self._made[label]

    def _random_start(self) -> dict:
        """The frames of a robot of joint types, those of the joints between
        the first and ``ee`` turned and moved by a small random step. Both
        are drawn together, so that the start does not depend on which one
        is read first."""
        rotation = self.definition.rotation
        translation = self.definition.translation
        inner = slice(1, len(rotation) - 1)
        count = len(rotation) - 2
        w = np.random.normal(0.0, _START_ANGLE, (count, 3))
        K = np.einsum("nj,jik->nik", w, _LEVI)
        a = np.linalg.norm(w, axis=1)[:, None, None]
        # Rodrigues' formula, sin(a)/a and (1 - cos(a))/a² by sinc to stay
        # finite at a = 0.
        turn = (
            np.eye(3)
            + np.sinc(a / np.pi) * K
            + 0.5 * np.sinc(a / (2.0 * np.pi)) ** 2 * K @ K
        )
        rotation[inner] = rotation[inner] @ turn
        translation[inner] += np.random.normal(0.0, _START_TRANSLATION, (count, 3))
        return {"rotation": rotation, "translation": translation}

    @staticmethod
    def _constraint(label: str):
        return {
            "rotation": Rotation(),
            "translation": None,
            "mass": Positive(_MASS_EPS, method="transform"),
            "com": None,
            "inertia": Inertia(_MOMENT_EPS, method="transform"),
        }[label]

    def _once(self, key: str, make):
        if key not in self._made:
            self._made[key] = make()
        return self._made[key]

    @property
    def joints(self) -> list[str]:
        return self.definition.joints

    @property
    def bodies(self) -> list[list[str]]:
        return self.definition.bodies

    @property
    def links(self) -> list[str]:
        return self.definition.links

    @property
    def ndof(self) -> int:
        return self.definition.ndof

    @property
    def rotation(self) -> Parameter | Constant:
        return self._stream("rotation")

    @property
    def translation(self) -> Parameter | Constant:
        return self._stream("translation")

    @property
    def mass(self) -> Parameter | Constant:
        return self._stream("mass")

    @property
    def com(self) -> Parameter | Constant:
        return self._stream("com")

    @property
    def inertia(self) -> Parameter | Constant:
        return self._stream("inertia")

    @property
    def inertial_params(self) -> Stream:
        return self._once(
            "inertial_params",
            lambda: _InertialParams(name=f"{self.name}_inertial_params")(
                [self.mass, self.com, self.inertia]
            ),
        )

    def _nominal(self, label: str) -> Constant:
        return self._once(
            f"nominal_{label}",
            lambda: Constant(
                f"{self.name}_nominal_{label}", value=getattr(self.definition, label)
            ),
        )

    @property
    def nominal_rotation(self) -> Constant:
        return self._nominal("rotation")

    @property
    def nominal_translation(self) -> Constant:
        return self._nominal("translation")

    @property
    def nominal_mass(self) -> Constant:
        return self._nominal("mass")

    @property
    def nominal_com(self) -> Constant:
        return self._nominal("com")

    @property
    def nominal_inertia(self) -> Constant:
        return self._nominal("inertia")

    @property
    def nominal_inertial_params(self) -> Constant:
        return self._nominal("inertial_params")

    def get_config(self) -> dict:
        return {
            "definition": dict(self.definition._config),
            "gravity": self.gravity.tolist(),
            "name": self.name,
        }

    @classmethod
    def _from_config(cls, config: dict) -> Robot:
        if not isinstance(config, dict) or "definition" not in config:
            raise TypeError(
                "The layers of a robot take a Robot, such as "
                f"Robot(RobotDef.from_urdf('panda.urdf')), got {_shown(config)}."
            )
        return cls(
            RobotDef._from_config(config["definition"]),
            gravity=tuple(config["gravity"]),
            name=config["name"],
        )

    def __repr__(self) -> str:
        return f"Robot(name={self.name!r}, joints={self.joints})"


@keras.saving.register_keras_serializable(package="nnodely.robotics")
class InertialParamsImpl(keras.layers.Layer):
    """The inertial parameters of the bodies from their masses, centres of
    mass and inertias."""

    def call(self, inputs):
        return _inertial_params(*inputs)


class _InertialParams(Layer):
    """The inertial parameters of the bodies, called on their mass, com and
    inertia: Robot.inertial_params."""

    def __init__(self, name: str | None = None):
        super().__init__(name)

    def output_shape(self, *inputs):
        return inputs[0].shape.replace(dim=(inputs[0].dim[0], 10))

    def build_layer(self):
        return InertialParamsImpl(name=self.name)
