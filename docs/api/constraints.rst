Constraints
===========

.. automodule:: nnodely.constraints
   :no-members:

Import the module once and name the constraints through it:

.. code-block:: python
   :class: skip-test

   from nnodely import Parameter
   from nnodely import constraints as C

   Parameter("gain", value=0.3, constraint=C.Interval(0.0, 1.0))

Guide: :doc:`../guide/training`.

.. currentmodule:: nnodely.constraints

How the value stays inside
--------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ConstraintMethod
   Constraint

Bounds and orderings
--------------------

Sets of the values one by one, along a dim axis, or along all of dim.

.. autosummary::
   :toctree: generated
   :nosignatures:

   Interval
   Positive
   Increasing
   Decreasing
   Simplex
   UnitNorm
   MaxNorm

Matrices
--------

Sets of the matrices on the last two dim axes. ``Inertia`` also takes an
inertia as its six values, on the last dim axis.

.. autosummary::
   :toctree: generated
   :nosignatures:

   Symmetric
   PositiveDefinite
   Inertia
   Rotation
   SpectralNorm
