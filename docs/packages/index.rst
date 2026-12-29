Packages
========

A package holds the layers of one field of application. It comes with
*nnodely*, and its names are imported from the package, not from ``nnodely``.
Its layers combine with all the others, train, save and export as they do.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Package
     - Content
   * - :doc:`nnodely.robotics <robotics/index>`
     - The kinematics and the dynamics of a fixed-base robot arm, from a URDF
       or from the types of its joints.

.. toctree::
   :maxdepth: 2
   :hidden:

   robotics/index
