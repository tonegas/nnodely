Adding Physics: Derivatives and Integrators
===========================================

At the end of this page you will be able to differentiate a stream with
respect to an input or to time, integrate a rate, solve a differential
equation by a Runge-Kutta method, and impose a physical law as a training objective.

**Prerequisites:** :doc:`models`, :doc:`training`; :doc:`recurrent` for the
step-by-step layers and the ``Loop``.

**Tutorial:** :doc:`../tutorial/11_calculus`.

**The example.** The motion of a body: its position, velocity and
acceleration are linked by derivatives and integrals. A decaying signal shows
a physical law used in training, and a pendulum a differential equation.

These layers are ordinary *nnodely* layers: they train, roll out and export
like any other. The time step ``dt`` is a number; ``IntegrateStep`` and
``Integrate`` also take a stream, read from the data.

.. code-block:: python

   import keras
   import numpy as np
   from nnodely import (
       DataLoader, Derivative, DerivativeStep, Gradient, Input, Integrate, IntegrateStep,
       IntegrationMethod, Linear, Loop, Modely, Output, Parameter, Sin, Tanh, set_seed,
   )

   set_seed(0)

Step 1: derivatives with respect to an input
--------------------------------------------

:class:`~nnodely.Gradient` computes the derivative of a stream with respect
to an Input, by the automatic differentiation of the backend. It accounts for
every path from the Input to the stream, trainable weights included, and can
be trained through. This is how a physical law becomes an objective, as in
physics-informed neural networks.

The model below fits :math:`u(t) = e^{-t}` from data, while imposing the law
:math:`\dot u = -u` as a second objective:

.. code-block:: python

   t = Input("t")              # one value per sample, no window
   u = Linear(features=1)(Tanh()(Linear(features=16)(t)))
   du_dt = Gradient(wrt=t)(u)

   u_out = Output("u", u)
   decay = Modely("decay", inputs=[t], outputs=[u_out])
   decay.minimize("data", u_out, Input("u_meas"))
   decay.minimize("physics", du_dt + u)       # no target: the residual goes to zero
   decay.build()

   times = np.linspace(0.0, 2.0, 200)
   data = DataLoader(decay, source={"t": times, "u_meas": np.exp(-times)})
   history = decay.train(data, epochs=50, batch_size=32, lr=1e-2, verbose=False)

``Gradient(order=2, wrt=t)`` gives the second derivative.

Step 2: derivatives with respect to time
----------------------------------------

:class:`~nnodely.DerivativeStep` differentiates a stream along its window,
and keeps its length: one derivative per sample, from that sample and the
ones before it. The value before the window, ``init``, comes first in the
call, ``DerivativeStep(dt=dt)(init, x)``, and is zero when left out. With
``dt=1``, the window ``[0, 1, 4, 9]`` gives ``[0, 1, 3, 5]``:

.. code-block:: python

   x = Input("x", tw=4)
   speed = DerivativeStep(dt=1.0)(0.0, x)
   derivative = Modely("derivative", inputs=[x], outputs=[Output("speed", speed)]).build()
   result = derivative({"x": np.array([0.0, 1.0, 4.0, 9.0]).reshape(1, 4, 1)})
   print(keras.ops.convert_to_numpy(result["speed"]).ravel())

.. code-block:: text
   :class: output

   [0. 1. 3. 5.]

``poly_order`` sets how many samples before each one it reads, and so how
exact it is:

- ``1``, the default, is :math:`(x_i - x_{i-1}) / dt`, exact on a line;
- ``2`` is exact on a parabola, ``3`` on a cubic.

A higher order amplifies noise more: keep ``1`` for measured signals. Applied
twice, ``DerivativeStep`` gives the second derivative.

.. code-block:: python

   dt = 0.01
   position = Input("position", tw=10)
   velocity = DerivativeStep(dt=dt)(0.0, position)
   acceleration = DerivativeStep(dt=dt)(velocity)
   sharper_velocity = DerivativeStep(dt=dt, poly_order=2)(position)
   print(velocity.shape)

.. code-block:: text
   :class: output

   Shape(S=(), T=10, D=(1,))

Step 3: integrators over a window
---------------------------------

:class:`~nnodely.IntegrateStep` integrates a rate along its window by the
Euler rule, :math:`y_i = y_{i-1} + dt \, r_i`. The calling forms are:

- ``IntegrateStep(dt=dt)(rate)``, which starts from zero;
- ``IntegrateStep(dt=dt)(init, rate)``, which starts from ``init``, the value
  before the window.

On a one-sample window it is exactly one integration step, the state update
of a recurrent model:

.. code-block:: python

   a = Input("a", tw=1)
   v = Input("v", tw=1)
   v_next = IntegrateStep(dt=dt)(v, a)   # v + dt * a

On a longer window it returns the whole integrated trajectory in one pass, so
a position is obtained from an acceleration with no rollout:

.. code-block:: python

   acceleration_window = Input("acceleration_window", tw=50)
   v_window = IntegrateStep(dt=dt)(acceleration_window)
   x_window = IntegrateStep(dt=dt)(v_window)
   print(x_window.shape)

.. code-block:: text
   :class: output

   Shape(S=(), T=50, D=(1,))

The Euler rule inverts the time derivative with the same ``init``:
``IntegrateStep(dt=dt)(x0, DerivativeStep(dt=dt)(x0, x))`` returns ``x``.
The other methods of :class:`~nnodely.IntegrationMethod` need the rate between
the samples, which a window does not have: they integrate one sample, the
update of a state, in a rollout (Step 5).

Step 4: integrators and derivatives step by step
------------------------------------------------

:class:`~nnodely.Integrate` integrates one step at a time, in a model rolled
out by :meth:`~nnodely.Modely.loop` or in the body of a :class:`~nnodely.Loop`.
The rate is one sample of a step, and the integral is a hidden state, fed back
with the result. Its rule, and its results on the same samples, are those of
``IntegrateStep``. ``init`` is the integral before the first step, zero
without one. An ``init`` that is an Input reads its first step, since every
Input of a rollout carries one element per step:

.. code-block:: python

   acc = Input("acc", tw=1)           # one acceleration per step
   v0 = Input("v0", tw=1)
   speed = Integrate(dt=dt, init=v0)(acc)
   place = Integrate(dt=dt)(speed)
   kinematics = Modely("kinematics", inputs=[acc, v0],
                       outputs=[Output("speed", speed), Output("place", place)]).loop()
   kinematics.build()
   result = kinematics({"acc": np.ones((1, 30, 1, 1)), "v0": np.zeros((1, 30, 1, 1))})
   print(keras.ops.convert_to_numpy(result["place"]).shape)   # one value per step

.. code-block:: text
   :class: output

   (1, 30, 1, 1)

:class:`~nnodely.Derivative` differentiates one step at a time, as
``Integrate`` integrates. The samples its rule reads before the step are a
hidden state, fed back with the signal. Its rule and its results on the same
samples are those of ``DerivativeStep``. ``init`` is the value before the
first step, or the values a higher ``poly_order`` reads, oldest first. It is
zero without one: a signal at rest before the start. With the same ``init``,
the Euler rule of ``Integrate`` inverts it:

.. code-block:: python

   p = Input("p", tw=1)               # one position per step
   p0 = Input("p0", tw=1)
   rate = Derivative(dt=dt, init=p0)(p)
   p_again = Integrate(dt=dt, init=p0)(rate)   # p again, in a rollout

Step 5: a differential equation
-------------------------------

A rate that reads its own integral, :math:`\dot x = f(x, u)`, needs the
integral before the rate is written. ``Integrate(state=x)`` takes it: ``x`` is
an Input you declare, the rate reads it, and ``Integrate`` feeds the result
back to it. Each state has its own ``Integrate``.

Here a pendulum with an unknown ratio :math:`g/l` is simulated for 100 steps
of the fourth-order Runge-Kutta method:

.. code-block:: python

   theta = Input("theta", tw=1)
   omega = Input("omega", tw=1)
   g_over_l = Parameter("g_over_l", value=5.0)
   rk4 = IntegrationMethod.RUNGE_KUTTA_4
   theta_next = Integrate(dt=0.05, method=rk4, state=theta)(omega)
   omega_next = Integrate(dt=0.05, method=rk4, state=omega)(-g_over_l * Sin(theta))
   simulator = Modely(
       "pendulum",
       inputs=[theta, omega],
       outputs=[Output("theta_next", theta_next), Output("omega_next", omega_next)],
   ).loop()
   simulator.build()

   result = simulator({"theta": np.full((1, 100, 1, 1), 0.5),
                       "omega": np.zeros((1, 100, 1, 1))})
   print(keras.ops.convert_to_numpy(result["theta_next"]).shape)

.. code-block:: text
   :class: output

   (1, 100, 1, 1)

The states are declared, as with :meth:`~nnodely.Input.feedback`: they are
inputs of the model, read from the first step of their data, or from the
``init`` of a :class:`~nnodely.Loop`. ``hidden=True`` keeps them out of the
inputs, starting from ``init``. ``g_over_l`` is a Parameter, so training the
simulator on measured angles identifies it.

The method is a member of :class:`~nnodely.IntegrationMethod`. Those of
several stages are the explicit fixed-step solvers of Simulink:

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * - Method
     - Simulink
     - Order
     - Stages
   * - ``EULER``, the default
     - ode1
     - 1
     - 1
   * - ``HEUN``
     - ode2
     - 2
     - 2
   * - ``BOGACKI_SHAMPINE``
     - ode3
     - 3
     - 3
   * - ``RUNGE_KUTTA_4``
     - ode4
     - 4
     - 4
   * - ``DORMAND_PRINCE_5``
     - ode5
     - 5
     - 6

The rollout runs the stages: at each one it evaluates the step again, with the
states advanced to the stage, and every input held at its value of the step.
The stages make the rules below:

- every ``Integrate`` and ``Derivative`` of a rollout has the same ``dt``, a
  number or one stream, which a method of several stages does not compute
  from an integrated state;
- the result of an ``Integrate`` of several stages exists at the end of the
  step only, so it is one output and nothing else reads it: the rates read the
  state. By ``EULER`` it exists after one evaluation, and any stream reads it;
- a rate integrated by a method of several stages reads no state integrated by
  another method, which keeps its value through the stages;
- a model of one step, not rolled out, runs no stages, and refuses a method
  of several stages;
- a state with a window, ``tw`` greater than 1, is integrated by ``EULER``
  only.

``substeps=n`` integrates each step in ``n`` equal parts, each a step of the
method, with the inputs held. A fast equation, unstable at the step of the
data, stays stable: :math:`\dot x = -50 x` with ``dt=0.1`` grows at every step
by ``EULER`` and by ``RUNGE_KUTTA_4``, and decays in 4 substeps. The states
whose rates read each other have the same method and the same ``substeps``,
and a model of one step refuses ``substeps`` as it refuses several stages.

The cost is the number of stages times the substeps: a step of
``RUNGE_KUTTA_4`` evaluates the model four times, and keeps four times the
values for the gradient.

Step 6: computing after the integration, and a digital controller
-----------------------------------------------------------------

Inside a model integrated by several stages, the rates read the states, the
values at the start of the step, and the result of an ``Integrate`` is an
output only. To compute with the integrated values, integrate in a model of
its own, the plant, and use it in the model that computes with them. Here a
mass, :math:`\ddot p = u`, integrated by Runge-Kutta 4:

.. code-block:: python

   u, p, v = Input("u", tw=1), Input("p", tw=1), Input("v", tw=1)
   rk4 = IntegrationMethod.RUNGE_KUTTA_4
   plant = Modely(
       "plant",
       inputs=[u, p, v],
       outputs=[
           Output("p_next", Integrate(dt=0.1, method=rk4, state=p)(v)),
           Output("v_next", Integrate(dt=0.1, method=rk4, state=v)(u)),
       ],
   )

**Computing after the integration.** Roll the plant out, and call the rolled
model as a block: its outputs are the trajectories, which any stream reads.
Here the kinetic energy of the mass, pushed from rest by :math:`u = 1`:

.. code-block:: python

   simulation = plant.loop(seq=50)
   push = Input("push", seq=50, tw=1)
   p_start, v_start = Input("p_start", seq=50, tw=1), Input("v_start", seq=50, tw=1)
   p_trajectory, v_trajectory = simulation([push, p_start, v_start])
   energy = Modely(
       "energy",
       inputs=[push, p_start, v_start],
       outputs=[Output("energy", 0.5 * v_trajectory * v_trajectory)],
   ).build()

   steps = np.zeros((1, 50, 1, 1))
   result = energy({"push": steps + 1.0, "p_start": steps, "v_start": steps})
   print(keras.ops.convert_to_numpy(result["energy"]).ravel()[[9, 49]].round(3))

.. code-block:: text
   :class: output

   [ 0.5 12.5]

At :math:`t = 1` and :math:`t = 5` the velocity is 1 and 5. The states of
the plant start from the first step of ``p_start`` and ``v_start``; a hidden
state of the plant would start from its ``init``, and works the same.

**A digital controller.** When a value computed from the end of the step goes
back into the plant at the next step, the model that computes it is rolled
out step by step too. A :class:`~nnodely.Loop` of one step rolls the plant
inside it. Here a controller with an integral action drives the mass to a
reference:

.. code-block:: python

   reference = Input("reference", tw=1)
   position, velocity = Input("position", tw=1), Input("velocity", tw=1)
   error_sum = Input("error_sum", tw=1)
   command = 4.0 * (reference - position) - 3.0 * velocity + 2.0 * error_sum
   step = Loop(f=plant, init={p: position, v: velocity}, seq=1, collect=False)({u: command})
   p_end, v_end = step["p_next"], step["v_next"]
   position.feedback(p_end)
   velocity.feedback(v_end)
   sum_next = error_sum.feedback(
       error_sum + 0.1 * (reference - p_end), init=0.0, hidden=True
   )
   controlled = Modely(
       "controlled",
       inputs=[reference, position, velocity],
       outputs=[Output("position", p_end), Output("error_sum", sum_next)],
   ).loop()
   controlled.build()

   steps = np.zeros((1, 100, 1, 1))
   result = controlled({"reference": steps + 1.0, "position": steps, "velocity": steps})
   print(keras.ops.convert_to_numpy(result["position"]).ravel()[[9, 49, 99]].round(3))

.. code-block:: text
   :class: output

   [0.868 1.015 1.   ]

The ``Loop`` runs the stages on the plant alone. The model around it
integrates nothing by stages: ``controlled.loop()`` evaluates it once a step,
and it reads ``p_end``, the value at the end of the step, as any other
stream.

- **What the plant reads is held through the stages.** ``command`` is
  computed once, at the start of the step, from the states of that instant:
  a digital controller, sampled and held. Written in the rate of ``plant``,
  it would be computed again at every stage: a continuous controller.
- **The states of the plant are declared.** The ``Loop`` runs one step at
  every call, and starts each state from ``init``: the states of the outer
  model, ``position`` and ``velocity``, which keep them from one step to the
  next. A state the plant keeps hidden (``hidden=True``, or the past a
  ``Derivative`` or a ``Buffer`` keeps) would start again from its own
  ``init`` at every step: keep it in the outer model, and pass it in.
- **The model trains, saves and exports** like any other, with the gradient
  through the stages. Its cost is the same as one model on TensorFlow and
  JAX, which compile away what the stages do not use, and lower on PyTorch,
  which runs the stages on the plant alone.

Common errors
-------------

.. list-table::
   :header-rows: 1
   :widths: 35 30 35

   * - Error
     - Cause
     - Fix
   * - ``DerivativeStep acts on the window of its stream, and 'x' has none``
     - A time derivative of a stream without a window.
     - Declare the Input with a window, ``tw=n``; step by step, use
       ``Derivative`` in a model rolled out by ``loop()``.
   * - ``... integrates a window of n samples by the Euler rule only``
     - A method of several stages on a window.
     - Integrate one sample, the update of a state, in a rollout.
   * - ``... needs the stages of a rollout``
     - A method of several stages in a model of one step.
     - Roll it out, ``model.loop()`` or a ``Loop``, or integrate by
       ``IntegrationMethod.EULER``.
   * - ``... exists only once every stage is computed``
     - A stream reads the result of an ``Integrate`` of several stages.
     - Read the state instead, or integrate by ``IntegrationMethod.EULER``,
       whose result exists after one evaluation.
   * - A derivative that is very noisy
     - A high ``poly_order`` on a measured signal.
     - Use ``poly_order=1``, or filter the signal first.

See also
--------

:class:`~nnodely.Gradient`, :class:`~nnodely.DerivativeStep`,
:class:`~nnodely.Derivative`, :class:`~nnodely.IntegrateStep`,
:class:`~nnodely.Integrate`, :class:`~nnodely.IntegrationMethod`,
:doc:`recurrent`.
