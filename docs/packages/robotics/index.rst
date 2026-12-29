Robotics
========

.. currentmodule:: nnodely.robotics

The kinematics and the dynamics of a fixed-base robot arm, as layers whose
weights are the physical parameters of the robot. They train like any weight,
so a model identifies a robot from measured torques, poses or inertial
readings.

- A :class:`RobotDef` describes the robot, from a URDF or from the types of its
  joints.
- A :class:`Robot` makes its parameters: the frames of the joints, and the
  mass, centre of mass and inertia of every body.
- The layers compute with them on streams of joint positions, velocities and
  accelerations, one feature per joint.

A pendulum of 2 kg, its centre of mass 0.5 m from the joint, and the torque
that holds it horizontal, :math:`m g l`:

.. code-block:: python

   import numpy as np
   from nnodely import Input, Modely, Output
   from nnodely.robotics import InverseDynamics, Robot, RobotDef

   description = RobotDef.from_types("R")
   pendulum = Robot(
       description, mass=[2.0], com=[[0.0, -0.5, 0.0]], gravity=(0.0, -9.81, 0.0)
   )

   q, qd, qdd = Input("q", dim=1), Input("qd", dim=1), Input("qdd", dim=1)
   tau = InverseDynamics(pendulum)([q, qd, qdd])
   model = Modely("pendulum", inputs=[q, qd, qdd], outputs=[Output("tau", tau)]).build()

   horizontal = {"q": [[np.pi / 2]], "qd": [[0.0]], "qdd": [[0.0]]}
   result = model({name: np.array(value) for name, value in horizontal.items()})
   print(np.round(result["tau"], 2))

.. code-block:: text
   :class: output

   [[9.81]]

.. toctree::
   :maxdepth: 2

   guide
   tutorial
   reference
