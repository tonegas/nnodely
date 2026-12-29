Validation
==========

Every robotics layer is checked against libraries that compute the same
quantities on their own, and timed against them.

- **Robots.** Four arms from their URDFs: the Franka Emika Panda and the KUKA
  LBR iiwa 14 (7 joints), the Unitree Z1 (6 joints), and the AgileX Piper
  (8 joints, two of them the prismatic fingers of a gripper, on a branch).
- **Backends.** TensorFlow, PyTorch and JAX, each in a process of its own.
- **References**, in float64:

  - MuJoCo: the dynamics, the centre of mass and its Jacobian;
  - ADAM: the poses;
  - finite differences of the poses of ADAM along the motion: the Jacobians,
    their derivatives, the velocities, the accelerations and the IMU;
  - NumPy: the rigid transforms.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Page
     - Result
   * - :doc:`accuracy`
     - On 200 random states, every error relative to the largest value of the
       reference is between 1e-7 and 6e-7, the rounding of float32. The
       accelerations and the IMU reach 4e-6, from the finite differences. The
       largest error, 5e-5, is the forward dynamics of the Piper: its light
       fingers make the mass matrix ill-conditioned in float32.
   * - :doc:`speed`
     - On a batch of 1000 states, *nnodely* computes a state faster than
       MuJoCo called from Python one state at a time: 5.1 times on JAX, 2.5
       on TensorFlow. On one state, a model call costs more: MuJoCo is the
       fastest.

Both pages are written by the scripts in ``benchmarks/robotics`` of the
repository, from the results saved next to them, ``verification.json`` and
``performance.json``. From the root of the repository:

.. code-block:: bash

   python benchmarks/robotics/verify.py      # accuracy.md, from verification.json
   python benchmarks/robotics/benchmark.py   # speed.md, from performance.json

``--measure`` runs the checks or the timing again, and replaces the saved
results. It needs MuJoCo and ADAM besides *nnodely*:

.. code-block:: bash

   uv run --with mujoco --with "adam-robotics<0.4" python benchmarks/robotics/verify.py --measure

``SAMPLES=20`` before it gives a quick check. The speed depends on the
computer: the page names the one it was measured on.

.. toctree::
   :maxdepth: 1
   :hidden:

   accuracy
   speed
