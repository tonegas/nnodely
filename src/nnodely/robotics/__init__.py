"""Rigid-body kinematics and dynamics of fixed-base robots.

A :class:`RobotDef` describes a robot: its joints and the nominal values of
its parameters, read from a URDF or made for a chain of joints given by
their types, such as ``"RRPR"``. A :class:`Robot` holds its parameters as
streams: the frame of every joint, as a rotation and a translation, and the
mass, the centre of mass and the inertia of every body, each a trainable
:class:`Parameter` or a :class:`Constant`. The layers of this package compute
with them, in spatial algebra (Featherstone, *Rigid Body
Dynamics Algorithms*, 2008):

- :class:`ForwardDynamics`, the accelerations from the torques (ABA);
- :class:`InverseDynamics`, the torques from the accelerations (RNEA);
- :class:`Regressor`, the matrix of the inverse dynamics, linear in the
  inertial parameters of the bodies;
- :class:`MassMatrix` (CRBA), :class:`BiasForce`, :class:`CoriolisTerm`,
  :class:`GravityTerm`, the terms of
  :math:`\\tau = M(q)\\ddot q + C(q, \\dot q)\\dot q + g(q)`;
- :class:`ForwardKinematics`, :class:`Jacobian`, :class:`JacobianDot`,
  :class:`FrameVelocity` and :class:`FrameAcceleration` of a frame, at its
  origin or at points fixed to it (``point=``), seen from the root or from
  another frame (``reference=``);
- :class:`CenterOfMass` and :class:`CenterOfMassJacobian` of the bodies;
- :class:`Imu`, what an inertial measurement unit fixed to a frame reads.

The rotations and the transforms they compute with, and the layers that
build and take apart a pose, are in :mod:`nnodely.layers.transforms`.

Every joint stream is laid out with the joints along its feature axis,
``D=(ndof,)``, in the order of ``robot.joints``; every sample of the
window and every step of the sequence is computed alone. Friction and joint
damping are not modelled.
"""

from nnodely.robotics.center_of_mass import CenterOfMass, CenterOfMassJacobian
from nnodely.robotics.description import RobotDef
from nnodely.robotics.dynamics import (
    BiasForce,
    CoriolisTerm,
    ForwardDynamics,
    GravityTerm,
    InverseDynamics,
    MassMatrix,
    Regressor,
)
from nnodely.robotics.kinematics import (
    ForwardKinematics,
    FrameAcceleration,
    FrameAxes,
    FrameVelocity,
    Jacobian,
    JacobianDot,
)
from nnodely.robotics.robot import Robot
from nnodely.robotics.sensors import Imu

__all__ = [
    "RobotDef",
    "Robot",
    "InverseDynamics",
    "ForwardDynamics",
    "MassMatrix",
    "BiasForce",
    "CoriolisTerm",
    "GravityTerm",
    "Regressor",
    "CenterOfMass",
    "CenterOfMassJacobian",
    "ForwardKinematics",
    "Jacobian",
    "JacobianDot",
    "FrameVelocity",
    "FrameAcceleration",
    "FrameAxes",
    "Imu",
]
