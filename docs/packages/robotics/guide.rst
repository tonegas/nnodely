Modelling a Robot
=================

At the end of this page you will be able to describe a robot arm from its
URDF or from its joint types, compute its dynamics and kinematics inside a
model, and identify its parameters from measurements.

**Prerequisites:** :doc:`../../guide/models`, :doc:`../../guide/training`.

**Tutorials:** :doc:`tutorials/index`.

**The example.** A planar arm of two revolute joints, the shoulder and the
elbow, turning about y in the vertical plane xz: an upper arm of 2 kg and a
forearm of 1 kg, each 1 m long, with a tool at the tip. Its URDF is written
here as text; a path to a URDF file works the same way.

The layers of this page compute on streams of joint positions, velocities
and accelerations, one feature per joint. They train, save and export like
any other layer, on every backend.

.. code-block:: python

   import numpy as np
   from nnodely import Constant, DataLoader, Flatten, Input, Modely, Output, TransToRp, set_seed
   from nnodely.robotics import (
       ForwardDynamics, ForwardKinematics, FrameVelocity, InverseDynamics, Jacobian,
       MassMatrix, Regressor, Robot, RobotDef,
   )

   set_seed(0)
   np.set_printoptions(precision=3, suppress=True)

   URDF = """<robot name="arm">
     <link name="base"/>
     <link name="upper">
       <inertial><origin xyz="0.5 0 0"/><mass value="2"/>
         <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.17" iyz="0" izz="0.17"/></inertial>
     </link>
     <link name="fore">
       <inertial><origin xyz="0.5 0 0"/><mass value="1"/>
         <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.085" iyz="0" izz="0.085"/></inertial>
     </link>
     <link name="tip"/>
     <joint name="shoulder" type="revolute">
       <parent link="base"/><child link="upper"/><axis xyz="0 1 0"/>
     </joint>
     <joint name="elbow" type="revolute">
       <parent link="upper"/><child link="fore"/><origin xyz="1 0 0"/><axis xyz="0 1 0"/>
     </joint>
     <joint name="wrist" type="fixed">
       <parent link="fore"/><child link="tip"/><origin xyz="1 0 0"/>
     </joint>
   </robot>"""

Step 1: describe the robot
--------------------------

:meth:`RobotDef.from_urdf <nnodely.robotics.RobotDef.from_urdf>` reads the joints, the
frames and the bodies of the URDF. A :class:`~nnodely.robotics.RobotDef` holds data
only, NumPy arrays: the nominal values of the parameters, which can be read
before deciding what to train.

.. code-block:: python

   description = RobotDef.from_urdf(URDF)
   print(description.joints, description.types)
   print(description.links)
   print(description.mass)
   print(description.com)

.. code-block:: text
   :class: output

   ['shoulder', 'elbow'] RR
   ['base', 'upper', 'fore', 'tip']
   [2. 1.]
   [[0.5 0.  0. ]
    [0.5 0.  0. ]]

The joints are the degrees of freedom, in the order of the features of the
joint streams. The links are the frames the layers can be asked about, the
root first: the fixed ``tip`` is one of them. ``joints=`` of ``from_urdf``
chooses the degrees of freedom of a larger URDF; the other joints stay at
zero.

Step 2: make its parameters
---------------------------

:class:`~nnodely.robotics.Robot` makes the streams the layers compute with: the
frames of the joints (``rotation``, ``translation``) and the bodies
(``mass``, ``com``, ``inertia``). Each is given as the kernel of a
:class:`~nnodely.Fir`: a Parameter or a Constant is used as it is, values
start a Parameter, and left out it takes the default. For a URDF, the
default geometry is a Constant, that of the drawing, and the bodies are
Parameters, constrained to stay physical.

.. code-block:: python

   arm = Robot(description)
   print(type(arm.translation).__name__, type(arm.mass).__name__)
   print(arm.mass.name, arm.mass.constraint)
   print(arm.inertia.constraint)

.. code-block:: text
   :class: output

   Constant Parameter
   arm_mass Positive(eps=1e-06, method='transform')
   Inertia(eps=1e-12, method='transform')

The masses stay positive and the inertias meet the triangle inequality, so
the mass matrix stays positive definite while the model trains. Every layer
built on ``arm`` shares these parameters.

Step 3: dynamics
----------------

:class:`~nnodely.robotics.InverseDynamics` gives the joint torques of an acceleration,
:math:`\tau = M(q)\ddot q + C(q, \dot q)\dot q + g(q)`, and
:class:`~nnodely.robotics.ForwardDynamics` the accelerations of the torques. Held
horizontal and still, the arm needs the torques that balance its weight:
:math:`(2 \cdot 0.5 + 1 \cdot 1.5) \cdot 9.81` at the shoulder and
:math:`1 \cdot 0.5 \cdot 9.81` at the elbow, negative because a positive
turn about y lowers the arm.

.. code-block:: python

   q, qd, qdd, tau = (Input(name, dim=2) for name in ("q", "qd", "qdd", "tau"))

   dynamics = Modely(
       "dynamics",
       inputs=[q, qd, qdd, tau],
       outputs=[
           Output("tau_id", InverseDynamics(arm)([q, qd, qdd])),
           Output("qdd_fd", ForwardDynamics(arm)([q, qd, tau])),
           Output("M", MassMatrix(arm)(q)),
       ],
   ).build()

   rest = {"q": np.zeros((1, 2)), "qd": np.zeros((1, 2)), "qdd": np.zeros((1, 2)), "tau": np.zeros((1, 2))}
   result = dynamics(rest)
   print(result["tau_id"])
   print(result["qdd_fd"])
   print(result["M"][0])

.. code-block:: text
   :class: output

   [[-24.525  -4.905]]
   [[ 13.315 -18.545]]
   [[3.005 0.835]
    [0.835 0.335]]

Let go, the arm falls as a double pendulum: the shoulder turns down,
positive, and the elbow folds back, negative. The layers
:class:`~nnodely.robotics.BiasForce`, :class:`~nnodely.robotics.CoriolisTerm` and
:class:`~nnodely.robotics.GravityTerm` give the parts of the torques, and
:class:`~nnodely.robotics.CenterOfMass` the centre of mass of the bodies.

Step 4: kinematics
------------------

:class:`~nnodely.robotics.ForwardKinematics` gives the pose of a frame, a 4x4
homogeneous transform, and :class:`~nnodely.TransToRp` splits it into the
rotation and the position. With the elbow bent up by a quarter of a turn,
the tip is 1 m forward and 1 m up:

.. code-block:: python

   R_tip, p_tip = TransToRp()(ForwardKinematics(arm, "tip")(q))
   J_tip = Jacobian(arm, "tip")(q)

   kinematics = Modely(
       "kinematics", inputs=[q], outputs=[Output("p", p_tip), Output("J", J_tip)]
   ).build()
   result = kinematics({"q": np.array([[0.0, -np.pi / 2]])})
   print(result["p"])
   print(result["J"][0])

.. code-block:: text
   :class: output

   [[1. 0. 1.]]
   [[ 1.  1.]
    [ 0.  0.]
    [-1.  0.]
    [ 0.  0.]
    [ 1.  1.]
    [ 0.  0.]]

The Jacobian maps the joint velocities to the linear velocity of the tip and
the angular velocity of its frame, the linear rows first: ``Range(0, 3)`` and
``Range(3, 6)`` take them apart.

``point=`` asks about points fixed to a frame, and ``reference=`` about the
motion seen from another frame. :class:`~nnodely.robotics.FrameVelocity` and
:class:`~nnodely.robotics.FrameAcceleration` give the motion itself; here the middle
and the end of the forearm, seen from the upper arm, when the elbow turns at
2 rad/s:

.. code-block:: python

   points = Constant("points", value=[[0.5, 0.0, 0.0], [1.0, 0.0, 0.0]])
   velocity = FrameVelocity(arm, "fore", point=points, reference="upper")([q, qd])

   motion = Modely("motion", inputs=[q, qd], outputs=[Output("v", velocity)]).build()
   print(motion({"q": np.zeros((1, 2)), "qd": np.array([[3.0, 2.0]])})["v"][0])

.. code-block:: text
   :class: output

   [[ 0.  0. -1.  0.  2.  0.]
    [ 0.  0. -2.  0.  2.  0.]]

The 3 rad/s of the shoulder turn the upper arm too, so the forearm is seen to
turn at the 2 rad/s of the elbow alone. :class:`~nnodely.robotics.JacobianDot` gives
the derivative of the Jacobian, and :class:`~nnodely.robotics.Imu` what an inertial
unit fixed to a frame reads.

Step 5: identify the masses
---------------------------

The parameters of a robot train like any weight. Here the torques of the
arm, at random states, are the measurements; a second robot, whose masses
start at 1 kg, learns them. Its centres of mass and inertias are given as
Constants, so only the masses train.

.. code-block:: python

   rng = np.random.default_rng(0)
   states = {name: rng.uniform(-2.0, 2.0, (256, 2)) for name in ("q", "qd", "qdd")}
   measured = dynamics({**states, "tau": np.zeros((256, 2))})["tau_id"]

   guess = Robot(
       description,
       mass=[1.0, 1.0],
       com=Constant("com", value=description.com),
       inertia=Constant("inertia", value=description.inertia),
       name="guess",
   )
   fit = InverseDynamics(guess)([q, qd, qdd])
   identification = Modely("identification", inputs=[q, qd, qdd], outputs=[Output("fit", fit)])
   identification.minimize("torque", fit, Input("tau_meas", dim=2))
   identification.build()

   data = DataLoader(identification, source={**states, "tau_meas": measured})
   history = identification.train(data, epochs=200, lr=0.05, verbose=False)
   print(guess.mass.value)

.. code-block:: text
   :class: output

   [2. 1.]

Left out, ``com`` and ``inertia`` would train too. The torques do not
determine every parameter of every body: some combinations move no joint.
``guess.nominal_mass`` and the other nominal values of a
:class:`~nnodely.robotics.Robot` are Constants to keep the trained ones close to,
as a second objective.

Step 6: the torques are linear in the inertial parameters
---------------------------------------------------------

Every body has ten inertial parameters :math:`\pi`: its mass, the first
moment of its mass and its inertia about its frame. The torques are linear
in them, :math:`\tau = Y(q, \dot q, \ddot q)\,\pi`, and
:class:`~nnodely.robotics.Regressor` gives the matrix :math:`Y`:

.. code-block:: python

   Y = Regressor(arm)([q, qd, qdd])
   linear = Y @ Flatten()(arm.inertial_params)

   check = Modely("linear", inputs=[q, qd, qdd], outputs=[Output("linear", linear)]).build()
   print(Y.shape)
   print(np.allclose(check(states)["linear"], measured, atol=1e-3))

.. code-block:: text
   :class: output

   Shape(S=(), T=None, D=(2, 20))
   True

Stacked over many states, the regressor gives the parameters by least
squares, or a check of how well the data excite them.

Step 7: a robot of joint types
------------------------------

Without a URDF, :meth:`RobotDef.from_types <nnodely.robotics.RobotDef.from_types>`
makes a chain of joints from their types, ``R`` revolute and ``P``
prismatic. Every joint turns about the z axis of its frame, and the frames,
which the layers learn, start close to each other; ``ee=`` places the end
effector on the last link.

.. code-block:: python

   tool = np.eye(4)
   tool[:3, 3] = [1.0, 0.0, 0.0]
   chain = RobotDef.from_types("RR", ee=tool)
   print(chain.joints, chain.links)

   chain.links = ["base", "upper", "fore", "tip"]
   learner = Robot(chain, name="learner")
   print(type(learner.rotation).__name__, learner.rotation.constraint)

.. code-block:: text
   :class: output

   ['joint1', 'joint2'] ['base', 'link1', 'link2', 'ee']
   Parameter Rotation(closed_form='auto')

The frames are renamed before the robot is made, by assigning the list of
links. Here every parameter is a Parameter: trained on the poses of the tip
that a tracker measures, through ``ForwardKinematics(learner, "tip")``, the
robot learns where its joints are; trained on torques, it also learns its
bodies. The tutorials
:doc:`Kinematic identification <tutorials/04_kinematic_identification>` and
:doc:`Dynamic identification <tutorials/05_dynamic_identification>` do both.

Common errors
-------------

.. list-table::
   :header-rows: 1
   :widths: 35 30 35

   * - Error
     - Cause
     - Fix
   * - ``RobotDef: a description is made from a URDF, ...``
     - ``RobotDef(...)`` called directly.
     - Use ``RobotDef.from_urdf(...)`` or ``RobotDef.from_types(...)``.
   * - ``reads q with one feature per joint of 'arm', D=(2,), ...``
     - A joint stream of another size.
     - Declare the Input with ``dim`` equal to the number of joints.
   * - ``frame 'hand' is no frame of 'arm'; its frames are [...]``
     - A frame name the robot does not have.
     - Use one of ``robot.links``, or rename them before making the robot.
   * - ``its links are named once a Robot is made of it``
     - Frames renamed after the robot was made.
     - Rename them on the description first.
   * - ``point is ...; 'r' is a stream the model computes``
     - A stream given as ``point=``.
     - Give values, a Parameter or a Constant; compose a moving point with
       the pose, ``R @ r + p``.
   * - ``Robot: mass of 'arm' has D=(2,), one row per body; got ...``
     - A parameter of another shape.
     - Give one row per body, as the description's nominal values.

See also
--------

- :doc:`reference`: every layer of this page, with its options.
- :doc:`../../guide/physics`: derivatives and integrators, to simulate the arm.
- :doc:`tutorials/index`: five notebooks on a 6-joint arm, the Unitree Z1,
  from its description to the identification of its geometry and bodies.
- :doc:`validation/index`: every layer against MuJoCo and ADAM, and its speed.
