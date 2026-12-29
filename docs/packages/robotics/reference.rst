Reference
=========

.. currentmodule:: nnodely.robotics

Every name is imported from ``nnodely.robotics``. A page has the parts that
:doc:`../../api/index` describes.

The layers that build a pose and take it apart, :class:`~nnodely.Skew`,
:class:`~nnodely.RpToTrans` and :class:`~nnodely.TransToRp`, are in *nnodely*
itself.

Description
-----------

.. autosummary::
   :toctree: ../../api/generated
   :nosignatures:

   RobotDef
   Robot

Dynamics
--------

The joint torques and accelerations, by the recursive Newton-Euler and the
articulated-body algorithms, and their parts.

.. autosummary::
   :toctree: ../../api/generated
   :nosignatures:

   InverseDynamics
   ForwardDynamics
   MassMatrix
   BiasForce
   CoriolisTerm
   GravityTerm
   Regressor
   CenterOfMass
   CenterOfMassJacobian

Kinematics
----------

The pose, the Jacobian and the motion of a frame of the robot, at its origin
or at points fixed to it (``point=``), seen from the root or from another
frame (``reference=``).

.. autosummary::
   :toctree: ../../api/generated
   :nosignatures:

   ForwardKinematics
   Jacobian
   JacobianDot
   FrameVelocity
   FrameAcceleration
   FrameAxes
   Imu
