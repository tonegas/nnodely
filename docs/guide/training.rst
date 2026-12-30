Training a Model
================

At the end of this page you will be able to declare what a model minimizes,
train it with any Keras optimizer, stop the training early, freeze some of
its weights, keep a Parameter inside a set, and make the results
reproducible.

**Prerequisites:** :doc:`models`, :doc:`data`.

**Tutorial:** :doc:`../tutorial/03_model_training`.

**The example.** A first-order system,
:math:`y[t+1] = 0.9 \, y[t] + 0.5 \, u[t]`. The model learns the two
coefficients from data, split into a training and a validation set.

Step 1: the data and the model
------------------------------

.. code-block:: python

   import numpy as np
   import keras
   from nnodely import DataLoader, Fir, Input, Modely, Output, TimeSelect, set_seed

   set_seed(42)

   rng = np.random.default_rng(0)
   u_data = rng.uniform(-1.0, 1.0, 1000)
   y_data = np.zeros(1000)
   for t in range(999):
       y_data[t + 1] = 0.9 * y_data[t] + 0.5 * u_data[t]

   y = Input("y", tw=(1, 1))   # the current sample and the next one
   u = Input("u", tw=1)
   y_now = TimeSelect(0)(y)
   y_next = Output(
       "y_next",
       Fir(name="fir_y")(y_now) + Fir(name="fir_u")(u),
   )
   model = Modely("first_order", inputs=[y, u], outputs=[y_next])

Step 2: objectives
------------------

:meth:`~nnodely.Modely.minimize` registers an **objective**: a loss between a
*source* and a *target*, which training reduces. The method names call it a
*minimizer*: :attr:`~nnodely.Modely.minimizers` lists them, and
:meth:`minimizers[name].remove() <nnodely.core.minimizer.Minimizer.remove>` removes one. Every objective has a
name, which labels its loss during training and validation. Declare the
objectives before :meth:`~nnodely.Modely.build`:

.. code-block:: python

   model.minimize("one_step", y_next, TimeSelect(-1)(y), loss="mse")
   model.build()

The **target** is one of:

- an Input, or a part of its window, read from the data. Here it is
  ``TimeSelect(-1)(y)``, the sample after the current one. An Input may be
  read by the model and be a target at once, or be only a target, such as
  ``Input("y_measured", tw=1)``;
- a number, compared with every sample of the source;
- nothing: ``minimize(name, residual)`` drives ``residual`` to zero. This is
  how a physical law is imposed (see :doc:`physics`).

Source and target have one shape (a number aside, which broadcasts), checked
when the objective is declared. Both are streams of the model: a stream of
the graph of another model, such as a block it calls, is refused, since the
model has no value for it. So is a stream of the body of a Loop the model
rolls out: a trajectory is minimized as the output of the model that
collects it (see :doc:`recurrent`).

The **loss** is anything Keras accepts:

- a name, such as ``"mse"``, ``"mae"`` or ``"huber"``;
- a ``keras.losses.Loss`` instance;
- a function ``loss(y_true, y_pred)``.

``gain`` weighs an objective in the total loss: ``gain=0.5`` gives it half
the importance. The loss it logs stays unweighted.

An array of gains weighs each value of the source by itself. It broadcasts to
the shape of a sample, ``(*seq, tw, *dim)``: on a window of 3 steps of one
feature, ``gain=[[1.0], [0.5], [0.1]]`` weighs the first step most, and on 2
features ``gain=[1.0, 0.01]`` weighs the first one most.

Step 3: training
----------------

:meth:`~nnodely.Modely.train` trains the model on a
:class:`~nnodely.DataLoader`. With ``val_data``, it also computes the losses
on a validation set at the end of every epoch:

.. code-block:: python

   signals = {"y": y_data, "u": u_data}
   train_data = DataLoader(model, source={k: v[:800] for k, v in signals.items()})
   val_data = DataLoader(model, source={k: v[800:] for k, v in signals.items()})

   trained = model.train(
       train_data,
       val_data=val_data,
       epochs=50,
       batch_size=32,
       lr=1e-2,
       verbose=False,
   )
   print(list(trained.losses))
   print(trained.epochs, trained.losses["val_loss_one_step"].shape)

.. code-block:: text
   :class: output

   ['loss', 'loss_one_step', 'val_loss', 'val_loss_one_step']
   50 (50,)

``train`` returns a :class:`~nnodely.core.results.TrainResult`, read by its
attributes. Its ``losses`` hold a value per epoch under the keys Keras logs:
``loss`` is the total, and ``loss_<objective>`` the loss of each objective,
each with a ``val_`` version when ``val_data`` is given. ``print(trained)``
shows a row per objective with its last losses. The model does not keep the
result: save it in a variable. The two learned coefficients are now close to
0.9 and 0.5.

The arguments, with their defaults:

``epochs=10``, ``batch_size=1``, ``shuffle=True``
    As in Keras. The default batch of one sample is slow: pass ``epochs``
    and ``batch_size`` for your data.
``optimizer=None``
    A Keras optimizer name, a serialized configuration, or an optimizer
    instance. ``None`` is ``"adam"``. The names are ``"adam"``, ``"adamw"``,
    ``"sgd"``, ``"rmsprop"``, ``"adagrad"``, ``"adadelta"``, ``"adamax"``,
    ``"adafactor"``, ``"nadam"``, ``"ftrl"`` and ``"lion"``.
``lr=1e-3``, ``optimizer_kwargs=None``
    The learning rate and the other arguments of an optimizer given by name.
    An optimizer instance keeps its own.
``early_stopping=None``
    When to stop before ``epochs`` (see Step 5).
``verbose=True``
    ``True`` prints a table of the losses of every objective, a row per
    sampled epoch; ``False`` prints nothing.

Every call continues from the current weights, so a model can be trained in
several rounds.

Step 4: optimizers
------------------

.. code-block:: python

   trained = model.train(
       train_data,
       epochs=10,
       batch_size=32,
       optimizer="adamw",
       lr=1e-3,
       optimizer_kwargs={"weight_decay": 1e-4, "global_clipnorm": 1.0},
       verbose=False,
   )

   trained = model.train(
       train_data,
       epochs=10,
       batch_size=32,
       optimizer=keras.optimizers.SGD(learning_rate=1e-2, momentum=0.9),
       verbose=False,
   )

Step 5: early stopping
----------------------

``early_stopping`` ends the training before ``epochs`` once a loss stops
improving. It takes one of:

- the **name** of the loss to watch, made into a Keras `EarlyStopping
  <https://keras.io/api/callbacks/early_stopping/>`_ with its default
  arguments;
- a **dict** of the arguments of ``keras.callbacks.EarlyStopping``: the loss
  to watch as ``"monitor"``, and ``"patience"``,
  ``"restore_best_weights"``, ...;
- a **callback**: a configured ``keras.callbacks.EarlyStopping``, or one of
  your own that sets ``self.model.stop_training = True``.

The names are the keys of ``losses``: ``"loss"``, ``"loss_<objective>"``,
and their ``val_`` versions when ``val_data`` is given. The prefix keeps the
keys of every objective its own, whatever its name: an objective named
``val`` or ``loss`` logs ``loss_val`` or ``loss_loss``, apart from the totals.
Watching a loss that is not logged raises an error, rather than training to
the end.

.. code-block:: python

   trained = model.train(
       train_data,
       val_data=val_data,
       epochs=500,
       batch_size=32,
       lr=1e-2,
       early_stopping={
           "monitor": "val_loss",
           "patience": 10,
           "restore_best_weights": True,
       },
       verbose=False,
   )
   print(trained.epochs < 500)   # it stopped early

.. code-block:: text
   :class: output

   True

.. code-block:: python

   class StopBelow(keras.callbacks.Callback):
       """Stop once the objective's loss falls below a level."""

       def on_epoch_end(self, epoch, logs=None):
           if logs["loss_one_step"] < 1e-4:
               self.model.stop_training = True


   trained = model.train(
       train_data, epochs=500, batch_size=32, early_stopping=StopBelow(), verbose=False
   )

Step 6: freezing weights
------------------------

The weights of ``Fir``, ``Linear``, ``PReLU`` and ``BatchNorm`` are
:class:`~nnodely.Parameter` objects, like any other Parameter.
:attr:`~nnodely.Modely.parameters` lists every Parameter the model computes
with, in a table:

.. code-block:: python

   model.freeze("fir_y_kernel")
   print(model.parameters)

.. code-block:: text
   :class: output

   ┏━━━━━┳━━━━━━━━━━━━━━┳━━━━━┳━━━━┳━━━━━━┳━━━━━━━━┳━━━━━━━━━━━┓
   ┃ idx ┃ parameter    ┃ seq ┃ tw ┃ dim  ┃ values ┃ trainable ┃
   ┡━━━━━╇━━━━━━━━━━━━━━╇━━━━━╇━━━━╇━━━━━━╇━━━━━━━━╇━━━━━━━━━━━┩
   │ 0   │ fir_y_kernel │ ()  │ 1  │ (1,) │ 1      │ no        │
   │ 1   │ fir_y_bias   │ ()  │ -  │ (1,) │ 1      │ yes       │
   │ 2   │ fir_u_kernel │ ()  │ 1  │ (1,) │ 1      │ yes       │
   │ 3   │ fir_u_bias   │ ()  │ -  │ (1,) │ 1      │ yes       │
   ├─────┼──────────────┼─────┼────┼──────┼────────┼───────────┤
   │     │ total        │     │    │      │ 4      │ 3         │
   └─────┴──────────────┴─────┴────┴──────┴────────┴───────────┘

A frozen Parameter keeps its value through training, until it is unfrozen.
:meth:`~nnodely.Modely.freeze` and :meth:`~nnodely.Modely.unfreeze` act on:

- every Parameter of the model, without arguments, including those of the
  models it calls and of its Loop bodies;
- the Parameters named, given a name or a list of names;
- every Parameter of a model the graph reaches, given its name: a block, the
  body of a Loop, or the model of a LocalModel.

A name that matches nothing raises, and nothing is frozen. Both work before
or after ``build()``, and the next ``train()`` follows them. A single
Parameter is frozen with ``p.freeze()``, and found by its name or by its
index:

.. code-block:: python

   model.unfreeze()                              # every Parameter trains again
   model.freeze(["fir_y_kernel", "fir_y_bias"])  # those two only
   model.parameters[2].freeze()                  # fir_u_kernel, by its index
   kernel = model.parameters["fir_y_kernel"].param   # its Keras variable
   print(kernel.shape)
   model.unfreeze()

.. code-block:: text
   :class: output

   (1, 1)

``param`` is the Keras variable the built model computes with, whose value
training changes. ``value`` is the value the Parameter was declared with.

``freeze()`` does not reach two kinds of weights:

- the Keras weights of a :class:`~nnodely.KerasFunction`, which are not
  Parameters: set ``trainable`` on its Keras layer;
- the moving statistics of a :class:`~nnodely.BatchNorm`, which training
  keeps updating.

A block is frozen the same way, ``block.freeze()``, or by its name from the
larger model, ``model.freeze("block")``, to train the rest of the model
around it (see :doc:`composition`).

Step 7: keeping a Parameter inside a set
----------------------------------------

A physical coefficient often has a range: a mass is positive, and the pole
of a stable first-order system lies between 0 and 1. ``constraint=`` keeps a
:class:`~nnodely.Parameter` inside such a set while it is trained. The
constraints are in :mod:`nnodely.constraints`. Here the coefficient of ``y``
is the pole, kept between 0 and 1, and the coefficient of ``u`` is kept
positive:

.. code-block:: python

   from nnodely import Parameter
   from nnodely import constraints as C

   pole = Parameter("pole", value=0.5, constraint=C.Interval(0.0, 1.0))
   gain = Parameter("gain", value=0.1, constraint=C.Positive())
   y_stable = Output("y_stable", pole * y_now + gain * u)
   stable = Modely("stable", inputs=[y, u], outputs=[y_stable])
   stable.minimize("one_step", y_stable, TimeSelect(-1)(y)).build()

   stable_data = DataLoader(stable, source={k: v[:800] for k, v in signals.items()})
   stable.train(stable_data, epochs=50, batch_size=32, lr=1e-2, verbose=False)
   print(stable.parameters)
   print(pole.value.round(2), gain.value.round(2))

.. code-block:: text
   :class: output

   ┏━━━━━┳━━━━━━━━━━━┳━━━━━┳━━━━┳━━━━━━┳━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
   ┃ idx ┃ parameter ┃ seq ┃ tw ┃ dim  ┃ values ┃ trainable ┃ constraint                  ┃
   ┡━━━━━╇━━━━━━━━━━━╇━━━━━╇━━━━╇━━━━━━╇━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
   │ 0   │ pole      │ ()  │ -  │ (1,) │ 1      │ yes       │ Interval(low=0.0, high=1.0) │
   │ 1   │ gain      │ ()  │ -  │ (1,) │ 1      │ yes       │ Positive(eps=0.0)           │
   ├─────┼───────────┼─────┼────┼──────┼────────┼───────────┼─────────────────────────────┤
   │     │ total     │     │    │      │ 2      │ 2         │                             │
   └─────┴───────────┴─────┴────┴──────┴────────┴───────────┴─────────────────────────────┘
   [0.9] [0.5]

The table shows the constraint of each Parameter that has one. The pole
learned is inside its set, and so is every value training passes through.
The constraint acts on the dim axes of the value: every sample of the window
and every step of the sequence is a set of its own. Vectors and matrices
have constraints of their own, such as :class:`~nnodely.constraints.Simplex`
or :class:`~nnodely.constraints.PositiveDefinite` (see
:doc:`../api/constraints`).

A constraint keeps the value inside by one of two methods,
:class:`~nnodely.constraints.ConstraintMethod`:

- ``ConstraintMethod.PROJECT``, or ``"project"``, the default: after every
  step of the optimizer, a value that left the set moves back into it, to its
  nearest point (for ``Inertia``, to the nearest ``Σ``). An optimum on the
  boundary is reached exactly.
- ``ConstraintMethod.TRANSFORM``, or ``"transform"``: the model computes the
  value as ``f(z)`` of a free variable ``z``, always inside the set. The
  gradient flows through ``f``, and the boundary is reached only in the
  limit.

``assign`` sets the value of a built model. It checks
the value against the set, and with ``TRANSFORM`` it sets the ``z`` of the
value:

.. code-block:: python

   pole.assign(0.8)
   print(pole.value)

.. code-block:: text
   :class: output

   [0.8]

Step 8: reproducibility
-----------------------

:func:`~nnodely.set_seed` seeds Python, NumPy and the backend together. Call
it before creating the layers, so the initial weights are reproducible too.
It also sets the ``NNODELY_SEED`` environment variable, which child processes
inherit and which has the same effect when set by hand.
:func:`~nnodely.get_seed` returns the current seed.

Common errors
-------------

.. list-table::
   :header-rows: 1
   :widths: 35 30 35

   * - Error
     - Cause
     - Fix
   * - ``No minimizers defined. Call minimize() before train().``
     - The model has no objective.
     - Declare one with ``minimize()``, then ``build()``.
   * - ``Early stopping monitors 'val_loss', which training does not log``
     - A validation loss is watched without ``val_data``.
     - Pass ``val_data``, or watch ``"loss"``.
   * - ``Model 'm' reaches no Parameter and no model named 'x'``
     - ``freeze`` or ``unfreeze`` with a name that does not exist.
     - Use a name of the table ``model.parameters``.
   * - ``... at indices [0, 1]`` when freezing by name
     - Several Parameters or models share the name.
     - Freeze one by its index, ``model.parameters[1].freeze()``, or rename
       one (see :doc:`composition`).
   * - The loss does not decrease
     - A weight is frozen, or the learning rate is too low or too high.
     - Check the ``trainable`` column of ``model.parameters``; try another
       ``lr``.
   * - ``the value given is outside the set of its constraint``
     - The value declared, or the one assigned, is outside the set.
     - Give a value inside the set.
   * - ``no z gives the value``
     - With ``method='transform'``, the value is one ``f`` does not reach:
       on the boundary of the set, or a rotation by half a turn.
     - Give another value, or use ``method='project'``.
   * - ``compiles no det``, ``fails on solve``, ``exports no solve``
     - A ``Rotation(closed_form=False)``, computed by the ``det`` and
       ``solve`` of the backend: TensorFlow does not compile ``det`` and
       PyTorch ``solve`` with ``jit_compile=True``, and ``export_onnx`` does
       not export ``solve`` on PyTorch and JAX.
     - Use ``closed_form=True`` or ``"auto"``, the default.
   * - ``A constraint of your own is not supported``
     - A subclass of ``constraints.Constraint`` given to a Parameter.
     - Use a constraint of :mod:`nnodely.constraints`.
   * - ``needs the last two axes of dim equal``
     - A constraint on matrices, on a Parameter whose dim does not end with
       ``(k, k)``.
     - Declare the matrices last, as ``dim=(k, k)``.

See also
--------

:meth:`Modely.minimize <nnodely.Modely.minimize>`,
:meth:`Modely.train <nnodely.Modely.train>`,
:attr:`Modely.parameters <nnodely.Modely.parameters>`,
:meth:`Modely.freeze <nnodely.Modely.freeze>`, :class:`~nnodely.Parameter`,
:mod:`nnodely.constraints`, :func:`~nnodely.set_seed`.
