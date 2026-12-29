Tutorials
=========

Five notebooks on one robot, the Unitree Z1, an arm of six revolute joints.
Each runs on its own, from top to bottom. Read them in order: each uses what
the ones before explain.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Notebook
     - Content
   * - :doc:`01_robot`
     - :class:`~nnodely.robotics.RobotDef` and
       :class:`~nnodely.robotics.Robot`: the description from a URDF or from
       the joint types, the names of the frames, the parameters, their
       constraints, saving and loading.
   * - :doc:`02_kinematics`
     - Poses, Jacobians, velocities, accelerations and an IMU, with the
       options ``point=``, ``reference=`` and ``axes=``; the rigid transforms;
       the workspace and a motion of the tool.
   * - :doc:`03_dynamics`
     - The dynamics layers and the relations between them; inertia and
       gravity over the workspace; the parts of the torque; a simulation; the
       regressor; a robot inside a network, which learns a friction.
   * - :doc:`04_kinematic_identification`
     - The lengths from the flange, and from a marker on every link; where a
       marker is; the geometry without a URDF; where an IMU is, and how it is
       turned.
   * - :doc:`05_dynamic_identification`
     - The bodies of the URDF, fine-tuned on a simulated experiment: the
       masses, the masses with the lengths, every body parameter with and
       without constraints, a payload.

The URDF of the Z1 is in the folder ``urdf/`` next to the notebooks, with its
licence. To run a notebook, open it in Google Colab with the link at the top
of its page: its first cell installs *nnodely* and downloads the URDF. Or run
it on your computer, from its folder in the repository.

.. toctree::
   :maxdepth: 1
   :hidden:

   01_robot
   02_kinematics
   03_dynamics
   04_kinematic_identification
   05_dynamic_identification
