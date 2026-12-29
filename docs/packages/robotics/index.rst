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

.. rubric:: Where to start

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Page
     - Content
   * - :doc:`guide`
     - One planar arm of two joints, from its URDF to its identification, in
       one page.
   * - :doc:`tutorials/index`
     - Five notebooks on a 6-joint arm, the Unitree Z1: the description, the
       kinematics, the dynamics, and the identification of its geometry and of
       its bodies.
   * - :doc:`validation/index`
     - Every layer against MuJoCo and ADAM, on four robots and three backends,
       and the speed of each.
   * - :doc:`reference`
     - Every public name, with its options.

.. rubric:: Limits

- Fixed base only: no floating base, contacts or closed chains. Trees work.
- Rigid bodies only. Friction, motor inertia and elasticity go in a network
  beside the layer.
- Float32. A robot with very light distal bodies has an ill-conditioned mass
  matrix, and :class:`ForwardDynamics` loses precision: see
  :doc:`validation/accuracy`.
- What can be identified is what the data see. The rest comes from the
  constraints, the bounds and the priors: see
  :doc:`tutorials/04_kinematic_identification` and
  :doc:`tutorials/05_dynamic_identification`.

.. toctree::
   :maxdepth: 2
   :hidden:

   guide
   tutorials/index
   validation/index
   reference
