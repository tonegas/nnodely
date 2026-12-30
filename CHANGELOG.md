# Changelog

All notable changes to nnodely are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [2.1.0]

### Added

- **Constraints on Parameters**: `Parameter(..., constraint=c)` keeps the
  value inside a set while the model trains, with the constraints of
  `nnodely.constraints`. `Interval` and `Positive` bound each value;
  `Increasing`, `Decreasing`, `Simplex`, `UnitNorm` and `MaxNorm` act along a
  dim axis, or along all of dim; `Symmetric`, `PositiveDefinite`, `Rotation`
  (of 2, 3 or 4 axes) and `SpectralNorm` act on matrices, and `Inertia` on
  inertias held as matrices or as their six values. A constraint acts on the
  dim axes: every sample of the window and every step of the sequence is a
  set of its own. `constraint=(low, high)` is `Interval(low, high)`. A
  constraint of your own is not supported yet. `Rotation(closed_form=...)`
  computes its determinant and transform written out, by the backend, or by
  the faster that runs, the default. A model saved with constraints keeps
  them, and `model.parameters` shows them in a column of their own.
- **`ConstraintMethod`**, exported by `nnodely` as the other options, says
  how a constraint keeps the value inside. `PROJECT`, the default, moves a
  value that left the set back into it after every step of the optimizer.
  `TRANSFORM` computes the value as `f(z)` of a free variable `z`, always
  inside the set.
- **`Parameter.assign(value)`** and `Constant.assign(value)` set the value of
  a built model, checked against the constraint. With `TRANSFORM` they set
  the `z` of the value.
- **`kernel=` and `bias=` of `Fir` and `Linear` take a `Constant`**, a
  fixed weight that `model.parameters` does not list, **or the values the
  weight starts from**, a number, a list or an array, made into the
  Parameter `<layer>_kernel` or `<layer>_bias`, which trains.
- **`MatMul`, the matrix product of two streams, `a @ b`**, as
  `numpy.matmul` multiplies their dim axes: the last two are matrices, the
  axes before them stacks, and a vector is a row on the left and a column on
  the right. Two vectors give their dot product, `D=(1,)`. The window and the
  sequence combine as for the other operators: `R @ p`, with `R` a
  Parameter, multiplies every sample of `p`.
- **`Reshape(dim)`, `Flatten()` and `Transpose(axes)`** rearrange the dim
  axes of a stream, every sample by itself: `Reshape` puts the values in
  other axes, row by row, with `-1` for one axis; `Flatten()` is
  `Reshape(-1)`; `Transpose` swaps the last two axes, or orders them as
  `axes`. `x.T` is `Transpose()(x)`.
- **`RpToTrans`, `TransToRp`, `TransInv` and `Adjoint`**, on homogeneous
  transforms: the transform of a rotation and a translation, its two parts,
  `R, p = TransToRp()(T)`, its inverse, and the 6x6 matrix that moves
  velocities and forces from one frame to another, linear part first.
- **`EulerToRot` and `RotToEuler`**: the rotation matrix of Euler angles, and
  the angles of a rotation. The default is roll, pitch and yaw, as in a URDF;
  `axes` gives another sequence, written as in SciPy: `"ZXZ"` about the axes
  of the body, `"zxz"` about the fixed ones. `EulerToRot("z")` turns about one
  axis.
- **`QuatToRot` and `RotToQuat`**: the rotation matrix of a quaternion, of any
  norm, and the unit quaternion of a rotation. The order is w, x, y, z, as in
  MATLAB and PX4: reorder the x, y, z, w of ROS and SciPy.
- **`RotVecToRot` and `Skew`**: the rotation matrix of an axis times an angle,
  and the skew-symmetric matrix of a vector, whose exponential it is.
- **`nnodely.robotics`, a package for the dynamics and the kinematics of a
  fixed-base robot arm**, as layers whose weights are its physical
  parameters. It comes with nnodely, and its names are imported from it:
  `from nnodely.robotics import Robot`. `RobotDef.from_urdf` reads a
  URDF, as a path or as text, and `RobotDef.from_types("RRP")` makes a chain
  of revolute and prismatic joints whose frames the layers learn; its frames
  and joints are renamed by assigning `d.links` and `d.joints`.
  `Robot(description, ...)` makes the parameters: the frames of the joints
  and the mass, centre of mass and inertia of every body, each a
  `Parameter`, a `Constant` or the values a `Parameter` starts from, as the
  kernel of a `Fir`, constrained by default to stay physical. The layers:
  - `InverseDynamics`, `ForwardDynamics`, `MassMatrix`, `BiasForce`,
    `CoriolisTerm` and `GravityTerm`, by the recursive Newton-Euler, the
    articulated-body and the composite-rigid-body algorithms;
  - `Regressor`, the matrix of the torques linear in the inertial
    parameters, `Robot.inertial_params`;
  - `CenterOfMass` and `CenterOfMassJacobian`;
  - `ForwardKinematics`, `Jacobian`, `JacobianDot`, `FrameVelocity`,
    `FrameAcceleration` and `Imu`, of a frame, at points fixed to it,
    `point=`, seen from another frame, `reference=`, and in the axes of the
    frame, `axes=FrameAxes.FRAME`.

  They train, save and export on every backend. See "Packages" in
  the documentation.
- **The documentation of `nnodely.robotics`**: five tutorials on the Unitree
  Z1 arm, from its description to the identification of its geometry and of
  its bodies on simulated data, and a validation section. The validation
  checks every layer against MuJoCo and ADAM on four robots and the three
  backends, and gives its speed. The scripts that measure them, and the
  results they saved, from which they write the pages, are in
  `benchmarks/robotics`.
- **Open in Colab**: the page of every tutorial links to its notebook in
  Google Colab, in place of the source of the page. The first cell of a
  notebook installs nnodely when it runs in Colab.
- **A gain for each value of an objective**: `gain` in `Modely.minimize`, and
  the `gain` of a minimizer, also take an array that broadcasts to a sample of
  the source. It weighs the steps of a sequence or of a window, the features,
  or parameters of different scales, each by itself. The logged loss stays
  unweighted.

### Changed

- **Every name follows one rule, on creation and on renaming**: a non-empty
  string without `/` or `\`. Any other raises `TypeError` or `ValueError` at
  once, also for `x.name = "a/b"`, the name of a `Modely`, an `Output` or a
  minimizer. Such a name failed later with an error of Keras or TensorFlow, or
  worked for some objects and backends only. A model saved with one no longer
  loads: rename the object with the version that saved it, and save again.
- **A model called on NumPy arrays that are not `float32` says so** with a
  warning, unless they are `float64`, the default of NumPy. The values are
  converted as before.
- **`NNODELY_AI_GUIDE.md`**, the reference for AI coding assistants, moved
  from the root of the repository into the package, `src/nnodely/`: it is
  installed with nnodely, next to its code. The README shows how to find it.
- **`Modely.jit_compile`**, a property, sets how both `train()` and a call
  on NumPy arrays run, so the two always run the same way. It replaces the
  `jit_compile` argument of `train()`: write `model.jit_compile = False`
  before `model.train(data)`. `"auto"`, the default, compiles as Keras
  decides; `True` compiles with XLA (`torch.compile` on PyTorch); `False`
  runs op by op on every backend, TensorFlow included, where
  `train(jit_compile=False)` still traced a graph. The value is not saved.
- **A call on NumPy arrays runs compiled**, and returns NumPy arrays, no
  longer tensors. A model of many small operations runs many times faster:
  the forward dynamics of a 7-joint arm goes from 35 ms to 0.4 ms a call on
  TensorFlow, from 13 ms to 0.07 ms on JAX. The first call of each shape of
  the data traces the model. A call on tensors of the backend still runs op
  by op and returns tensors, with their gradient; with `jit_compile` `True`
  it raises.
- **Arrays laid out exactly as their Input**: a call refuses an array with
  an axis too few or too many, such as one sample without its batch axis,
  and a value with no shape, such as a list, with a `ValueError` that shows
  the layout. Keras used to add or drop an axis of size 1, and read one
  sample as a batch without a word.
- **`Integrate` integrates a differential equation by an explicit
  Runge-Kutta method.** `Integrate(dt, method, init, state, hidden)`:
  `state=x` is the Input the rate reads, `x_next =
  Integrate(dt=0.05, method=IntegrationMethod.RUNGE_KUTTA_4, state=x)(-1.0 * x)`,
  one `Integrate` per state, `hidden=False` by default as in
  `Input.feedback`. A rollout, `model.loop()` or a `Loop`, evaluates the step
  once per stage of the method, with every input held through the step.
  `model.loop(seq=1)` trains one step from states read from the data.
- **`IntegrationMethod`** holds the explicit fixed-step methods of Simulink:
  `EULER`, `HEUN`, `BOGACKI_SHAMPINE`, `RUNGE_KUTTA_4`, `DORMAND_PRINCE_5`
  (ode1 to ode5). `IntegrateStep` integrates a window by `EULER` only, and
  one sample by any of them.
- **`IntegrateStep(dt, method)`** takes `dt` first, as `Integrate` does, and
  `dt` is a number or a stream of one sample: an Input read from the data, a
  Parameter or a Constant.
- **A rollout refuses integrated states that cannot advance together**, with
  a `ValueError` that says what to do: a different `dt` in two `Integrate` or
  `Derivative` of the step, which it used to accept; the result of an
  `Integrate` of several stages read by anything other than an output; a rate
  of several stages that reads a state of another method; a `dt` computed
  from an integrated state. A model of one step, not rolled out, refuses a
  method of several stages.
- **`Integrate(substeps=n)`** and `IntegrateStep(substeps=n)` integrate each
  step of a state in `n` equal parts, each a step of the method of `dt / n`,
  with the inputs held: a fast equation stays stable at the step of the data.
- **`Modely.import_keras` no longer reads the `.keras` files of nnodely
  2.0**: a Parameter or a Constant now writes its shape, sequence, window and
  dim, where it wrote the sizes of its value alone. Declare the model again
  and export it with `export_keras`.
- **Every setting of a layer is checked where the layer is configured**,
  and a refusal reads `<Layer>: <setting> is <what it must be>, got
  <value>.`; the checks of `train()`, `loop()`, `export_onnx()`,
  `DataLoader`, `set_seed()`, the gain of a minimizer and the axis of a
  constraint read alike. A setting of the wrong type raises `TypeError`,
  where some raised `ValueError`; a value out of range raises `ValueError`.
  Code that relied on a conversion now raises:
  - an integer setting (`features`, `idx`, `axis`, `start`, `end`, `tw`,
    `substeps`, `poly_order`, `epochs`, `batch_size`, `seed`, ...) takes an
    `int` or a NumPy integer, never a float, even `2.0`, nor a bool;
  - a flag (`keep_dim`, `keep_tw`, `shared_kernel`, `center`, `scale`,
    `normalize`, `vectorized`, `approximate`) takes `True` or `False` only;
  - a number setting takes a Python or NumPy number, never nan;
  - `kernel=` and `bias=` take no dict of a Keras configuration: give a
    Parameter;
  - the `name` of a layer, an Input, a Parameter or a Constant is a
    non-empty string without `/`.
- **The kernel of a `Fir` declares the window of its stream as its `T`**,
  no longer as an axis of its dim. On `Input("v", dim=3, tw=4)`,
  `Fir(features=2)` makes the kernel `Shape(S=(), T=4, D=(3, 2))`, where it
  made `Shape(S=(), T=None, D=(3, 4, 2))`, and its value is laid out
  `(window, *dim, features)`: reorder values written for the old layout with
  `np.moveaxis(K, -2, 0)`. A `Parameter` or a `Constant` given as `kernel=`
  declares the window with `tw`, `Parameter("k", value=K, tw=4)`: one
  without it raises a `ValueError` that says which `tw` to give. A
  constraint along an axis of the dim of such a kernel counts the axes
  without the window. The bias is unchanged.
- **The save format is version 22, and a file loads only in its own
  version.** `Modely.load` refuses a file of another version, those of
  nnodely 2.0 included, with a `ValueError`: declare the model again and
  save it.
- **A training that diverges stops with an error.** `Modely.train` ran every
  epoch on a loss that is infinite or nan, and left the weights at nan. It now
  stops at the first such batch, puts the weights back to their values before
  the training, and raises a `RuntimeError`. A training on data that holds n/a
  values ends the same way.
- **A loss function that depends neither on what the model computes nor on
  its weights is refused** by `Modely.build`, with the same `ValueError` on
  every backend: training could not change the model.
- **A model called on arrays asks for the same number of samples in every
  input.** An input of one sample was repeated for the others, which hid a
  batch given by mistake. Repeat the value with `np.repeat(value, n, axis=0)`.

### Removed

- **`Ode` and `OdeMethod`.** Write one `Integrate(..., state=x)` per state:
  `Ode(lambda th, om: (om, -g * Sin(th)), [th, om], dt=0.05, method="rk4")`
  is `Integrate(dt=0.05, method=IntegrationMethod.RUNGE_KUTTA_4, state=th)(om)`
  and `Integrate(dt=0.05, method=IntegrationMethod.RUNGE_KUTTA_4,
  state=om)(-g * Sin(th))`, rolled out by `model.loop()` or a `Loop`.
  `"midpoint"` has no successor: use `HEUN`. Models saved with `Ode` do not
  load, as no file of an earlier format version does: declare them again.
- **The trapezoidal and rectangular rules, and `init_rate`.** `"rectangular"`
  is `EULER`. Models saved with them do not load: declare them again.

### Fixed

- **Mistakes that gave a wrong result without a word now raise**:
  - a URDF joint of an unknown type, such as `prismtic`, was a revolute joint;
  - a key of the `format` of a `DataLoader` that names no Input was ignored,
    and an Input missing from `format` read the column of its own name;
  - dates and durations in the data were read as counts of nanoseconds or of
    days: convert them to numbers first.
- **Text among the numbers of a `DataLoader`** raises an error that names the
  Input and the file, no longer one of pandas or NumPy.
- **A CSV without a header** read without `header=None` lost its first sample
  without a word when its columns are given by index: a warning now says so.
  With the columns missing, the error says to give `header=None`.
- **Mistakes that Keras, a backend, NumPy or Python answered** now raise an
  error of nnodely that says how to fix them: a model called on arrays of
  objects or text, or on batches of different sizes; a `DataLoader` made for a
  model with other windows, made without a model, reading an empty CSV or
  indexed by something else than a number; a loss function that uses NumPy,
  takes other arguments or returns nothing; `val_data` that is no
  `DataLoader`; an optimizer given as a class; an `Output` of something else
  than a stream; `inputs` or `outputs` that are not a list; an `initializer`
  of a `Parameter` that Keras does not know, refused at the declaration and no
  longer at the build; a malformed URDF; and a layer of a robot given something else than a `Robot`.
- **An array on the left of a stream**, `k * x` or `k + x` with `k` a NumPy
  array, gave a NumPy array of streams, each `x` times one value of `k`.
  NumPy now leaves the operation to the stream, which gives the layer, as
  with the array on the right.
- **`EquationLearner`** with a lambda among its functions trains on
  TensorFlow: the label of the lambda named its layers with `<lambda>`, which
  a TensorFlow graph refuses. They are now named with `lambda`.
- **`Fir` and `Linear` accepted any `kernel=` or `bias=`** and failed only
  at the build, with an error of Keras: a stream, a class, a function or
  `None`. They raise `TypeError` where the layer is configured, an unknown
  initializer name `ValueError`. `Linear(kernel=False)` took the bias for the
  kernel; `kernel=False` raises in both layers, since only the bias can be
  left out.
- **Settings read as another value**: `Fir(features=2.5)` made 2 channels,
  `Select(keep_dim="false")` kept the axis, `BatchNorm(axis=5)` normalized
  another axis, and `PReLU(shared_axes=-1)` shared the slopes along the
  wrong axis. A negative `momentum` or `epsilon` of `BatchNorm`, and nan
  for a number, were taken.
- **Settings that failed late**: a NumPy number given to `Clamp`, `ReLU`,
  `Triangular` and the other number settings failed at `save()`; a name
  with `/` failed at the build; a negative setting of `ReLU` or `LeakyReLU`
  failed at the call. Each is checked where it is given, and a NumPy number
  is kept as a Python one, so the model saves.
- **Errors that named neither the layer nor the setting**: `Softmax(axis=5)`
  asked to implement `output_shape()`, `PReLU(shared_axes=5)` raised an
  `IndexError`, `EquationLearner(linear_in=Sigmoid())` an `AttributeError`,
  and a `LocalModel` factory returning no layer failed when called.
- **`Modely.save`** hid the warnings of the models it builds to write their
  weights, and nothing showed them again. They are now shown.

## [2.0.0]

nnodely 2.0 is a rewrite of the library on **Keras 3**. The same model runs on
TensorFlow, PyTorch or JAX, chosen with the `KERAS_BACKEND` environment
variable, and trains, validates and exports through Keras 3.15.1 or later,
which clears five Keras security advisories of earlier versions. It needs
Python 3.11 or later, as Keras does, and is tested on 3.11 to 3.13. Models
saved with 1.x cannot be loaded by 2.0: see
[Migrating from 1.x](#migrating-from-1x) for the 1.x names and their
replacements.

One rule reads everything nnodely returns: an object prints its fields, and
a row of a printed table has the fields of the object it stands for.

### Added

- **`Modely`**, a model declared by its inputs and outputs and built with
  `build()`. A built model is called on data, or on streams to become a block
  of a larger model. Both calls take a dict keyed by Input or input name, or
  a list in the order of the model's inputs. Building again keeps the weights
  the graph holds. `build(keep_weights=False)` gives every weight the model
  computes with its initial value again, in place: frozen ones, those of the
  blocks it calls and of its Loop bodies, the Keras weights of a
  `KerasFunction` and the statistics of a `BatchNorm` included. A build that
  fails leaves the model as it was. A model declares every Input it reads,
  including one a layer starts from (`Integrate(init=x0)`) and one it gives a
  block; one it reads undeclared is refused when the model is declared, and
  the error lists each of them. Only hidden states and Inputs only an
  objective reads are left out: a fed-back Input is declared, or hidden. A
  declared Input the outputs do not read is refused too. The
  Keras models a build makes are private.
- **`DataLoader`** for dicts, DataFrames and CSV files or folders, with
  several simulations, sequences and padding masks. `delimiter` and `header`
  are passed to `pandas.read_csv`; n/a values are reported. An array holds
  the features of each sample laid out as the input's `dim`, or flat in
  row-major order; another layout of as many values is refused rather than
  reordered. `windowed=True` takes arrays already laid out as the model's
  tensors, `(N, *seq, tw, *dim)`, and uses them as given: dynamic sequence
  lengths, several per input, are read from their shape, and rollouts of
  different lengths are padded and masked. `DataLoader.get_samples(n)`
  returns `n` consecutive samples of one simulation, ready for a call of the
  model. Its keys are resolved as a call of the model resolves them.
- **`minimize()`** with any Keras loss and a `gain` per objective. A target
  is an Input, a stream computed from the data, a number, or nothing, which
  drives the source to zero. Both sides are streams of the model and have
  one shape, a number aside: a stream of another graph (a block called, the
  body of a Loop, the step `model.loop()` rolls out) or a target of another
  shape is refused when the objective is declared, naming the output to minimize
  or the `seq` to declare.
- **`Modely.minimizers`**: the objectives a model trains, not those of the
  models it calls, printed as a table of their source and target, loss and
  gain. Setting the gain, loss or name of a row changes that objective from
  the next `train()`: `model.minimizers[0].gain = 0.1`.
  `model.minimizers[name].remove()` removes one, `model.minimizers.clear()`
  all of them; `Minimizer`, a row, is in the API reference. Every table of a
  model (`inputs`, `outputs`, `parameters`, `models`, `minimizers`) is a
  tuple, read only.
- **`train()` returns a `TrainResult`**, read by its attributes: `model`,
  `samples`, `epochs`, `minimizers` (a snapshot) and `losses`, an array per
  epoch under the keys Keras logs: `loss`, `loss_<objective>` and their
  `val_` versions. The model does not keep the result.
- **Early stopping in `train()`**: the name of a monitored loss, one of the
  keys of `losses` (made into a Keras `EarlyStopping`), its configuration
  (`{"monitor": "val_loss", "patience": 10}`), or any callback, Keras's or
  your own.
- **The progress of `train()`**, with `verbose=True` (the default): a table
  of the losses of every objective, train and val, a row per sampled epoch,
  then the training time. `verbose=False` prints nothing. A loss the logs
  lack is left blank.
- **`validate()` returns a `ValidationResult`**, read as a `TrainResult`
  is: `model`, `samples`, `minimizers`, `losses` (`loss`,
  `loss_<objective>`), `signals` and `figures`. Every objective is scored as
  training scores it: the same forward pass, target and padding mask, and
  the loss `train()` logs for validation data. Each `Signal` holds the source
  and target compared, whole, laid out as the stream, and the
  system-identification metrics as functions: RMSE, MAE, max error, bias,
  error std, NRMSE, FIT, R², VAF and correlation. Without arguments a metric
  is a number; with `seq=`, `tw=` or `dim=` it is an array along the axes it
  keeps. The rollout steps padded onto shorter simulations are left out.
  `result.plot()` draws prediction, error, parity, error distribution and
  the error along the rollout, one file per objective,
  `<model>_<index>_<objective>.png`, and draws again elsewhere or with the
  loss curves without validating again. The table prints only with
  `verbose=True`.
- **A layer whose constructor takes only `name` is applied as it is
  created**: `Sin(x)` is `Sin()(x)`. These are `Sin`, `Cos`, `Tan`, `Asin`,
  `Acos`, `Atan`, `Atan2`, `Exp`, `Log`, `Log10`, `Sqrt`, `Abs`, `Floor`,
  `Ceil`, `Deg2Rad`, `Sign`, `Negative`, `Sigmoid`, `Tanh`, `Swish` and
  `Softplus`. Layers with settings (`ReLU`, `GELU`, `Clamp`, `Sum`,
  `TimeConcatenate`, ...) are configured first. The layers show their real
  signature in `help()` and in the documentation.
- **An activation, a math or trigonometric layer, `Clamp` or a membership
  function** called on a list of streams is applied to each and returns a
  list: `Sin([a, b])` gives `[sin(a), sin(b)]`.
- **Stream operators** `+`, `-`, `*`, `/`, `**` and `%` between streams and
  numbers, on either side (`2 ** x`), the modulo taking the sign of the
  divisor as Python's does; `-x`, `abs(x)` and `+x`.
- **Layers new in 2.0**: `BatchNorm`, `LeakyReLU`, `PReLU`, `Swish`, `GELU`,
  `Softplus`, `Asin`, `Acos`, `Atan`, `Exp`, `Log`, `Log10`, `Sqrt`, `Abs`,
  `Floor`, `Ceil`, `Deg2Rad`, `Negative` and `Clamp`.
- **Math layers** `Sinh`, `Asinh`, `Acosh`, `Atanh`, `Log2`, `Square`,
  `Round` and `Rad2Deg`; `Maximum([a, b, ...])` and
  `Minimum([a, b, ...])`, elementwise and broadcast as the operators are, so
  that a bound can be a learned Parameter; `Mean`, `Max`, `Min` and `Norm`
  over the dim axes, as `Sum`, `Norm` with gradient 0 at the zero vector;
  and `Cross(axis=-1)([a, b])`, the cross product of 3-vectors.
- **`Atan2([y, x])`**, the two-argument arctangent: the angle of the point
  `(x, y)` in `[-pi, pi]`, with its quadrant. `y` and `x` broadcast as the
  arithmetic operators do.
- **Window layers** `TimeSelect`, `TimeRange`, `TimeConcatenate` and
  `TimeReverse`, the counterparts of `Select`, `Range` and `Concatenate` on
  the window. They take no axis. `TimeSelect(-1, keep_tw=False)` drops the
  window, so the newest sample combines with every sample of the window.
- **Sequence layers** `SeqSelect`, `SeqRange`, `SeqConcatenate`, `SeqStack`
  and `SeqReverse`, on a sequence axis, fixed or dynamic, counted outermost
  first: `axis=0`, the default, is the rollout of the outermost `Loop`.
  `SeqSelect` removes the axis, and so does `SeqRange` when its range is one
  step long: `SeqSelect(-1)` of a collected trajectory, its last step, can
  be fed back by a `Loop` into an input without that axis. `SeqStack` stacks
  streams of one shape into a new sequence axis.
- **`keep_dim` on `Select`**: it drops the selected dim axis by default, and
  `keep_dim=True` keeps it with length 1. A stream keeps at least one dim
  axis, so selecting from a vector gives a scalar `(1,)`.
- **`Fir` on a multi-dimensional input**: every element is filtered over its
  window alone, with a kernel of its own or, with `shared_kernel=True`, one
  for all. `features > 1` adds the channels as a trailing dim axis, laid out
  as the bias: `D=(2, 3)` becomes `D=(2, 3, 4)` with 4 channels, and a
  scalar becomes `D=(4,)` as in 1.x.
- **`Linear` maps the whole dim of a multi-dimensional input**,
  `(*seq, tw, *dim)` to `(*seq, tw, features)`, or only one dim axis with
  `axis=k`: with a matrix and a bias for each position of the other dim
  axes, as the elements of a `Fir`, or with `shared_kernel=True` one for all.
- **The weights of a layer are `Parameter`s**, predecessors of the layer in
  the graph. `kernel` and `bias` of `Fir` and `Linear` are each a
  `Parameter`, of the shape of the weight, or a Keras
  initializer, by name or object, from which the layer makes one, a
  `Parameter` named `<layer>_kernel` or
  `<layer>_bias`. `bias=False` leaves the bias out. Assigning, training or
  freezing the Parameter changes the layer, and layers given one Parameter
  share it. The slopes of a `PReLU` (`<layer>_alpha`) and the scale and
  offset of a `BatchNorm` (`<layer>_gamma`, `<layer>_beta`) are Parameters
  too; a BatchNorm holds its moving statistics itself. Any `Layer` subclass
  can declare weights held by Parameters (`_weight_labels`,
  `_weight_shapes`), as Keras layers declare theirs with `add_weight`.
  `Parameter(draw=...)` fills a value with draws of a smaller shape, each
  drawn as a tensor of its own, as `Fir` draws the filter of each element.
- **Freezing**: `Parameter.freeze()` / `unfreeze()` (or `trainable`, also a
  constructor argument) keep one Parameter fixed through training or release
  it. `Modely.freeze()` / `unfreeze()` do it for every Parameter a model
  computes with, those of the models it calls and of its Loop bodies
  included. Given a name or a list of names, they act on those alone: a
  Parameter by its name, or a model the graph reaches (a block, a Loop body,
  the model of a LocalModel) for all its Parameters:
  `model.freeze(["k", "g"])`, `model.freeze("submodel")`. A name that
  matches nothing raises, and nothing is frozen. Freezing works before or
  after `build()` and is saved with the model.
- **`Modely.parameters`** lists every Parameter a model computes with, finds
  one by name (`model.parameters["kernel"]`) or index, and prints as a table
  of names, shapes, numbers of values and trainable flags. When the models
  it calls have Parameters, a `model` column groups the rows of each model
  between rules, each Parameter under the first model whose graph reaches
  it. A `total` row counts the values, all and trainable.
- **`Modely.inputs`**: every Input a model reads (those it declares, those
  only an objective reads, its hidden states, inside the models it calls
  too) and every state of the Loops it rolls out. It prints as a table of
  their shapes, their flags (`required` or `optional` for a declared input,
  `target` for training only, `hidden` for the model's own memory) and how
  each is fed: `<- v`, what it reads at every step, and `x₀ = v`, what it
  starts from, with `'name'` for the data of an Input. A state shows both,
  the stream it is fed back with and its initial value. A rollout of `model.loop()`
  prints the rows of the Loop it is a shortcut for, its Inputs with the
  horizon.
- **`Modely.outputs`**: the outputs a model is declared with, in that order,
  printed as a table of their shapes, `-> s`, the Inputs a loop feeds the
  stream of each back into, and the objectives that read it.
- **Tables** (`inputs`, `outputs`, `parameters`, `minimizers`, `models`)
  pick an item by its name or by its index, never both, from the `idx`
  column they print; `model.parameters[2]` picks the same row after save
  and load. `keys()`, `values()` and `items()` return lists, and `in` takes
  a name or an object. `print` draws the table as a box, its first column
  named after what it lists; `repr` gives the same items as
  `Class(\n  [i] 'name': Object(...),\n)`. A missing window prints `-`.
  Tables are coloured when the standard output is a terminal or a notebook,
  plain otherwise; `NO_COLOR` prints them plain and `FORCE_COLOR` colours
  them anyway.
- **Objects print on one line**, `Class(field=value, ...)`, the same with
  `print`, the objects they refer to by name, their attributes giving the
  objects. A declared stream (`Input`, `Output`, `Parameter`, `Constant`)
  prints its class; a stream a call returns (of a layer, an operator, a
  model, a Loop) prints `Stream(name=..., shape=...)`. A layer as an object
  prints the Parameter of each weight (its initializer before the first
  call) and the shape of its last call, `Fir(name=..., kernel=...,
  bias=..., shape=...)`. `Minimizer`, `Loop`, `Integrate`, `LocalModel`,
  `EquationLearner` print the same way. `print(model)` is a
  table of the Inputs it reads, its outputs and its objectives, with the
  number of Parameters and `(built)`. `print(loader)` is a row per input,
  with its sequence as the loader resolved it, its window, its dim and the
  shape of its array, under the model's name, the number of samples and the
  source.
- **Names and identity.** Nothing keeps two objects from sharing a name: two
  layers named alike, a block and the model calling it, two copies of one
  loaded model. A name the user types (`parameters[...]`, `models[...]`,
  `inputs[...]`, `outputs[...]`, `minimizers[...]`, the sides of `minimize`,
  `freeze` and `unfreeze`, the keys of a call or of a `DataLoader`) is
  resolved to its object where it is given, among the objects the graph
  reaches, the model's own first. A name several objects carry raises
  `ValueError` listing them, each with its index and the model it is in;
  renaming one, `obj.name = "new_name"`, tells them apart. Inside nnodely
  only objects are used, so anything can be renamed and is still found: a
  renamed Input is read by its new name, a renamed output returned under it,
  a Loop body keeps rolling out, a `Gradient` follows its input. A call of a
  model or block keyed by name ignores a name no Input carries, as another
  column of the data, and refuses an Input of another model.
- **Names reach Keras unique.** A clash of names the user chose (Inputs,
  outputs, objectives) raises: at `build()`, at a call, at `save`, and
  before training, validation and export when a name changed since the
  build, which asks for a new `build()`. Names nnodely generates take the
  first free `_2`, `_3`, ...: Keras layers named alike, the kept state of
  `Integrate`, `Derivative` or `Buffer` named like an Input, the copies a
  Loop makes, saved folders and HTML pages. A call of a model is named as
  the model. The user's objects are never renamed.
- **A model used as a block keeps the shapes it was declared with**: each
  stream it is called on must have the shape its graph reads that input
  with, and another one is refused; an `Input` given itself is read through
  the block's own windows. A block reads only the Inputs it declares, each
  given a stream by the call. A block whose Inputs share a name is called
  with a list, by position, or with a dict keyed by the Inputs themselves.
- **A `Parameter` or `Constant` read by several models** (Loop bodies,
  blocks, the outer model) is one object in the saved model too: loaded
  once, listed once, frozen once. So is an Input a model reads and gives a
  block, and a model called in several places.
- **`Input.feedback(stream, *, init=None, hidden=False)`**: feeds `stream`,
  one sample of the Input, back into it at the next step, and returns
  `stream`. The Inputs of a step read each other's previous values, so
  coupled dynamics are written as they are, one Input per state variable. A
  `Loop` or `model.loop()` feeds them back; built as a `Modely`, the same
  graph is the one-step model. A state is declared among the inputs of its
  model (read from data by a `Modely`, started from `Loop(init=)` or from the
  data of the Input in a `model.loop()` rollout, given by the call in a
  block), or
  hidden, `hidden=True`: the model's own memory, as the state of an
  `Integrate`. A hidden state cannot be declared, and starts from `init` (a
  number, a `Parameter` for a trainable initial state, a `Constant` or a
  declared Input), zero without one, in every rollout and every call; a
  `Modely` reads `init` in its place. It keeps the name it is given: named
  like another Input of the model, it is refused.
- **`model.loop(seq=None)`** returns a new `Modely`, the rollout of a model
  declared one step at a time, of the name of the model: its fed-back Inputs
  are all fed back by a single rollout, one `Loop` over the model, its step,
  which stays a one-step model and shares its weights with the rollout.
  Every listed Input
  carries the horizon as its outermost sequence axis (`seq` steps, or as
  many as the data has), and every output is a trajectory. A declared
  fed-back Input starts from the first window of its data, zeros where the
  data leaves it out, and a hidden one from its `init`. A model called as a
  block keeps the feedback of its fed-back Inputs, one per call. The model
  is minimized on its outputs, the trajectories, against targets declared
  with the horizon (`Input("x_meas", seq=-1, tw=1)`); a stream of the step
  is refused, naming the output that collects it. The one-step model it
  rolls out is `rollout.models[0]`: the model itself when it declares every
  state and outputs every stream a state is fed back with, else a model of
  its graph and name with its states among its inputs.
- **`Loop(f=step)(inputs)`** rolls a step out, finding the Inputs its body
  feeds back (with `Input.feedback`, inside the models it calls, or kept by
  `Integrate`, `Derivative` and `Buffer`) as `model.loop()` does, and adding
  an output for an update that is not one. The inputs are given as a dict, a
  list in the order the step declares them, or a stream alone. `feedback=`
  adds feedbacks, for a model that is built or loaded, or to reuse one step
  with different feedbacks. `init=` takes only the fed-back Inputs, the
  inputs of the call only the others, and a state has one initial value. A
  body input its outputs never read, such as the target it is trained on,
  is not an input of the `Loop`. With one output a `Loop` is that output, a
  stream. With several, its outputs are `Output`s of the loop, named
  `<loop name>_<output name>`, unpacked (`x, v = Loop(...)(inputs)`) or
  indexed by position (`loop[1]`) or by the name of the output in the body
  (`loop["v"]`); read as one stream it raises. An output it adds for an
  update is not returned.
- **`Buffer(tw=n, init=None)(signal)`**: the last `n` values of a signal
  computed one sample per step, the current one included: the window a model
  reads of what another computes, such as a controller's commands fed to a
  plant. Its past values are a hidden Input fed back with the signal, and
  `init` holds them before the first step.
- **Calculus blocks.** `Gradient(wrt=x)` differentiates with respect to an
  input, also inside a block called several times in a `Loop` or a
  `model.loop()` rollout, against the state of each call.
  `DerivativeStep(dt=dt)` differentiates with respect to time over a window,
  `Derivative(dt=dt)` with the same stencil one step at a time in a
  `model.loop()` rollout: the backward difference of order `poly_order`, 1 by
  default, `(x[i] - x[i-1]) / dt`, each order more reading one sample more
  and exact on a polynomial of one degree more; the second derivative is one
  applied to the other's result. `IntegrateStep` integrates over a window and
  `Integrate` one step at a time in a `model.loop()` rollout, with
  `method="euler"` or `"trapezoidal"`. `Ode(f, states, dt, method=)`
  integrates a vector field with Euler, midpoint, Heun or RK4. `IntegrateStep`,
  `Integrate`, `DerivativeStep` and `Derivative` take the time step `dt`, 1.0
  by default.
  `Integrate` and `Derivative` keep their state (the integral,
  `<name>_<rate>`, with `<name>_<rate>_rate` for the trapezoid, or the
  samples before the step, `<name>_<signal>`) in hidden Inputs fed back by
  the `model.loop()` rollout or `Loop` with its other fed-back Inputs, so
  they need no `Loop` of their own; their result is named after the block.
  `IntegrateStep` and `DerivativeStep` take their initial condition, a stream
  or a number,
  as the first argument of the call, `IntegrateStep(dt=dt)(init, rate)`, and
  start from zero when called on the signal alone. `Integrate`, `Derivative`
  and `Buffer` take it at declaration, `init=`, each checked by one rule:
  one sample, or the samples read before the first, a scalar dim or the
  signal's, no sequence or the signal's. The trapezoidal rule averages the
  first rate with the rate before it, `init_rate`, zero without one:
  `IntegrateStep(method="trapezoidal", dt=dt)(init, init_rate, rate)`, or
  `Integrate(..., init_rate=)`.
- **`KerasFunction(function)`**: any Keras layer, class or instance, as an
  nnodely layer: a custom function in the graph, its streams passed to
  `call` as separate arguments. The model saves, loads and exports with it.
- **Membership functions as elementwise layers of their own**, 1 at 0:
  `Triangular(radius)`, `Rectangular(radius)`, 1 on `[-left, right)`, and
  `Gaussian(sigma)`. The signal is shifted to center them,
  `Triangular(radius=0.5)([x - c])`. A `radius` is a number, a
  `(left, right)` pair or a `Parameter` of dim `(1,)` or `(2,)`, and `sigma`
  a number or a `Parameter` of dim `(1,)`: a Parameter is trained with the
  model. A width trained to zero or below is held at 1e-7, so the set
  collapses rather than giving NaN. A step has no gradient: a Parameter read
  by rectangles alone does not train.
- **`Fuzzify(centers, function=...)`** is one layer, whose Keras layer
  computes every membership at once. `function` has no default and takes a
  membership class placed on each center, a membership name (`"Triangular"`,
  ...), any other layer class or instance applied to `x - center`
  (`function=Sin` gives `sin(x - c)`), or a list of one function per center.
  A custom function is a Keras layer evaluated on every center and saved and
  exported with the model; its `call` reads one argument, `x - c`. The
  Parameters the functions read are predecessors of the Fuzzify.
- **Trainable `Fuzzify` centers**: besides numbers, `centers` is one stream
  of shape `(n,)`, such as a `Parameter` vector trained with the model or a
  `Fir` with `features=n`, which gives every sample its own centers, or a
  list of scalar streams and numbers. The memberships are placed on them and
  sized by their neighbors as they are computed, so the sets move with them,
  widths included, and the gradient reaches them through both. They are used
  in the order given, ascending. A matrix, a time window or a list item that
  is not a scalar is refused.
- **`Fuzzify(..., normalize=True)`** divides the memberships of each sample
  by their sum, so that they add up to one (all zeros stay zeros), for
  memberships that are not negative. `normalize=False`, the default, keeps
  the values of the functions.
- **`Fuzzify(..., bounds=...)`** holds the signal within bounds before the
  functions read it: `True` between the lowest and the highest center
  (moving centers as they are computed), so a value beyond the centers is in
  the outer set instead of in none; `(left, right)` between two numbers;
  `False`, the default, not at all.
- **`Fuzzify.plot()`** draws the memberships with matplotlib as the layer
  computes them now, its Parameters at their current values.
- **`LocalModel(input_function, output_function, vectorized=False)(inputs,
  activations)`**: several activations are multiplied into joint
  memberships. A function is a factory of the cell index, giving each cell a
  layer of its own; a layer instance is shared by every cell;
  `vectorized=True` calls it once on all the cells, which it returns on a
  last dim axis, as `Fir(features=N)` does. Each call is a block, its cells
  a model of their own, which `export_html` shows on a page of its own.
- **`EquationLearner(functions, linear_in=, linear_out=, threshold=)`**: an
  input projection gives each function its arguments, and `linear_out`
  combines the results. Functions are names (the trigonometric, math and
  activation layers, `gaussian`, `triangular`, `rectangular`, and `add`,
  `subtract`, `multiply`, `divide`, `power`, `atan2`, `maximum`, `minimum`,
  `mod` of two arguments), layer classes or instances, or callables on
  streams. `threshold` drops the coefficients of both projections below it
  from what the model computes, while they keep training;
  `learner.threshold` can be changed on a built model, which is saved with
  it. `learner.plot()` draws the learned equation as LaTeX, every stream a
  variable of its own, and returns it as a sympy `Eq`.
- **`save(path, weights=True)` / `Modely.load(path, weights=True)`**, in
  cascade: the path is a folder with the model's graph, `model.json`, and
  weights, `model.weights.h5`, and every model it calls as a block or rolls
  out in a `Loop`, saved the same way in a folder of its own, nested as the
  models are. The loaded model calls the same models (`models` lists them,
  `freeze` reaches them by name, one called several times is one model
  again), keeps the feedback of the fed-back Inputs they declare, and each
  folder loads on its own. `save` builds a model not built yet to write its
  weights, and refuses Inputs that share a name. A block keeps weights of
  its own in its folder only if it was built on its own, as a Loop body
  always is; `weights="all"` saves every block with its own weights, so
  each folder is a trained model. Node classes are saved with their module,
  so a class of your own named like one of nnodely's never takes its place
  on load.
- **`export_keras` and `Modely.import_keras`**: a stand-alone Keras copy of
  every model, a weight read from several Keras graphs (a body rolled out by
  two Loops, a Parameter read inside and outside a body, several `Gradient`
  of one relation) written once per graph with the same value.
  **`export_onnx` and `Modely.run_onnx`** on every backend, through
  tf2onnx, the PyTorch exporter or jax2onnx. Every axis
  of the file is fixed: the batch is `batch_size` samples, one by default,
  and a sequence of dynamic length, such as a rollout of `model.loop()`, is
  exported `seq` steps long; without it the export raises. Every block
  exports, `Cross` and `Log2` included, but a `Gradient`
  with respect to an Input: it exports from JAX, from TensorFlow when tf2onnx
  converts the gradient of every layer it differentiates, and not from
  PyTorch. A file with an operator ONNX does not define is removed, and the
  error names the operators. Both exports refuse a model renamed since its
  build.
- **`export_html`**, an interactive HTML graph of the model. Every node is
  coloured by its role, with a legend that highlights a role, and labelled
  with its name; two nodes of one name are both drawn. A panel explains the
  node selected (its shape axis by axis, what it reads and feeds), with
  search; the flattened page draws each block's body in a region of its own,
  and a block has a page of its own named after it. The layout switches
  between left to right and force at any size.
- **`set_seed()` and `get_seed()`** for reproducible runs, and
  `nnodely.__version__`.
- **A splash at import**, one band of 80 columns by 6 lines: a neural network
  of 3, 5 and 2 neurons feeds the nn of the wordmark, which drives a mass on
  a spring and a damper, with the versions of nnodely and Keras and the
  backend under the wordmark. It shows only in a terminal or a notebook;
  `NNODELY_SPLASH=0` turns it off. It replaces the banner 1.x printed.
- **Tutorials**: 13 Jupyter notebooks in `docs/tutorial`, shown in the
  documentation with their outputs: model design and the shape convention,
  data management, training, validation and the HTML graph, save, load and
  export, `Parameter` and `Constant`, partitioning, `Fir` and `Linear`,
  `Fuzzify` and `LocalModel`, recurrent models (`model.loop()`, `Loop`,
  `Buffer`), calculus, custom functions and layers (`KerasFunction`, `Layer`
  subclasses) and the `EquationLearner`.
- **Documentation for the release**: every public name has a reference page
  of its own, in the numpydoc style, with its calling forms, every argument
  with its type and default, the shape it returns, the errors it raises, and
  examples from the basic use to the edge cases. The guide pages each follow
  one example through numbered steps, with the output of every step and a
  table of the common errors, and link their tutorials. A glossary defines
  the terms. A test runs every example of the reference pages, every guide
  page and the README, and checks what they print.

- **Options with a fixed set of names are `StrEnum`s**, each in the module
  that uses it and exported by `nnodely`: `IntegrationMethod`
  (`IntegrateStep`, `Integrate`), `OdeMethod` (`Ode`), `InterpolationMode`
  (`Interpolation`), `MembershipName` (`Fuzzify`), `EquationFunction`
  (`EquationLearner`) and `OnShort` (`DataLoader(on_short=)`). A member is its string:
  `method=IntegrationMethod.TRAPEZOIDAL` and `method="trapezoidal"` are the
  same, and a model saves the string. An unknown name raises where it is
  given, `on_short` included. `seq` keeps `-1` and `"dyn"`.

### Changed

- **The backend is chosen at the import**: `KERAS_BACKEND`, else the
  `backend` of `~/.keras/keras.json`, else TensorFlow. Without
  `KERAS_BACKEND`, a backend that is not installed gives way to the first
  installed of TensorFlow, PyTorch and JAX, so `nnodely[jax]` alone runs on
  JAX. A `KERAS_BACKEND` that is not installed fails the import, naming it,
  how to install it and the backends installed. `nnodely.get_backend()`
  returns the backend in use.
- **nnodely computes on the CPU by default, on every backend**, where its
  small models run fastest. `NNODELY_DEVICE=gpu`, set before the import, takes the accelerator of the
  backend, and the import fails, saying how to have one, when there is none.
  `nnodely.get_device()` returns the device in use.
- **The package installs no backend**: install `nnodely[tensorflow]`,
  `nnodely[torch]` or `nnodely[jax]`, which brings the converter Keras
  exports ONNX with from it (tf2onnx, onnxscript, jax2onnx); `onnx` and
  `onnxruntime` are dependencies of nnodely itself.
- **Every stream is laid out `(batch, *seq, tw, *dim)`**, a `Parameter` or a
  `Constant` included: their value is repeated for every sample. The
  sequence axes come first, outermost first, where a `Loop` rolls out. Then
  the time window, `tw`, where `Fir`, derivatives, integrals and the time
  selections act, or no window at all: `(batch, *seq, *dim)`. Then the dims.
  `Shape` holds `seq` (a tuple, possibly empty), `tw` (an int, or `None`
  without a window) and `dim`, and prints as `Shape(S=(5,), T=3, D=(4,))`;
  `shape.dimensions` is `(seq, tw, dim)`. The arrays given to a model or
  built by `DataLoader` are laid out the same, `(samples, *seq, tw, *dim)`.
  `tw` is the one name of the window everywhere, and it counts samples, not
  seconds.
- **An `Input` is declared once**, with the shape of the data it reads, and
  does not change: `Input("x", dim=4, seq=5, tw=3)` is
  `Shape(S=(5,), T=3, D=(4,))`. `tw=n` is the last `n` samples up to and
  including the current one; `tw=(past, future)` adds future samples,
  `T = past + future`. Without `tw` the Input has no window: one value per
  sample, `(samples, *dim)` in the data. A sequence, `seq=5` or
  `seq=(4, -1)` (outermost first, `-1` or `"dyn"` dynamic), needs a window.
  `dim` is one feature by default, each axis at least 1: `dim=0` or
  `dim=()` is refused. There is no `tw()`, `sw()`, `z()`, `next()` or
  `last()` on an Input: the layers that read it take what they need of its
  window, `TimeSelect(-1)(x)` its newest sample, `TimeRange(0, 3)(x)` its
  first three.
- **Arithmetic between streams follows one rule for every stream**, an
  Input, a computed stream, a number, a `Parameter` or a `Constant`: an axis
  a stream lacks broadcasts, an axis it has must match. Windows must be
  equal, or one of them absent, which applies to every sample of the other's
  window; a single sample, `T=1`, is a window like any other and does not
  combine with a longer one. Sequences must be equal, or one of them
  absent. Dims broadcast as Keras broadcasts them, from the last axis, each
  axis equal or 1. One stream must already have the shape of the result.
  `Concatenate` repeats a single sample along the sequence and window of the
  others. The layers that act on the window (`Fir`, the `Time*` layers,
  `DerivativeStep`, `IntegrateStep`) refuse a stream without one.
- **A `Parameter` or `Constant` declares its shape as an `Input` does**, with
  `seq`, `tw` and `dim` as sizes: `dim` one feature by default, each axis at
  least 1, and a sequence of fixed lengths that needs a window. A `value`
  fills that shape. A list of numbers holds exactly as many, read in the
  order `(*seq, tw, *dim)` (`value=[1, ..., 10], tw=2, dim=5`); an array of
  several axes has the declared sizes, in any order, its axes moved into
  place (a `(2, 3, 4, 5)` array with `seq=5, tw=3, dim=(2, 4)` is
  `S=(5,), T=3, D=(2, 4)`). Anything else raises `ValueError`. Without
  `dim`, `seq` and `tw` take the axes of the value of their sizes, and the
  axes they leave are the dim, in their order (a `(2, 4, 6)` value with
  `tw=4` is `T=4, D=(2, 6)`); with neither, every axis is dim and the value
  has no window: `value=[1, 2, 3]` is `D=(3,)`. A `Constant` requires a
  value; a `Parameter` without one is drawn by its `initializer`. `.value`
  and the variable are laid out `(*seq, tw, *dim)`, without the window when
  no `tw` is given.
- **A layer is identified by the Python object it comes from**: applying one
  layer object several times shares its weights, and layers created apart
  never share them, whatever their names. `clearNames` is not needed.
- **The fed-back stream is named `feedback` everywhere**:
  `Input.feedback(stream)` and `Loop(feedback=)` replace `closedLoop`,
  `connect`, `ClosedLoop`, `Connect` and `prediction_samples`.
- **Each objective logs its loss as `loss_<objective>`** in the training
  history, beside the totals `loss` and `val_loss`, so no name an objective
  takes can collide with them; each batch weighs as many samples as it
  holds, as Keras weighs `loss`.
- **`BatchNorm` normalizes along the first dim axis by default**; `Softmax`,
  `PReLU` and `BatchNorm` take an explicit `axis` as a tensor axis, the
  batch as 0, as Keras does: a negative one counts from the last dim axis.
- **Attributes that are not part of the API start with an underscore**, as
  in Python: a model's order, a node's predecessors, the settings a layer
  keeps, the Keras models a build makes.
- **A `Modely` keeps lists of its own**: the `inputs` and `outputs` lists it
  is declared with are copied, so changing them afterwards leaves the model
  as it was declared.
- **A model's graph is sorted and inlined without recursion**: declaring a
  model, `flatten()` and `build()` take a graph of any depth. Keras still
  builds its functional models recursively: a graph about a thousand layers
  deep, such as a simulation unrolled in Python, is rolled out with a `Loop`
  or `model.loop()`, or built after raising `sys.setrecursionlimit`.
- **The save format is a folder**, `model.json` and `model.weights.h5`, at
  format version 18. Saves and exports made with 1.x do not load.

### Removed

- **The 1.x API that has a 2.0 replacement**: see
  [Migrating from 1.x](#migrating-from-1x).
- **`Sech`, `SampleTime` and `ParamFun`**, without a direct counterpart:
  `1 / Cosh(x)`, the `dt=` of the blocks that need a time step, and a
  function written with streams and `Parameter`s or a custom `Layer`.
- **The visualizers** (`TextVisualizer`, `MPLVisualizer`,
  `MPLNotebookVisualizer`), **`StandardExporter`**, **`logger`** and the
  initializers `init_negexp`, `init_lin`, `init_constant`, `init_exp`.
  Training prints its progress table, validation draws its own figures, the
  model saves and exports itself, and a `Parameter` takes a Keras
  initializer or a `value`.
- **`Identity`** is no longer exported: it is `nnodely.core.layer.Identity`.

## Migrating from 1.x

| nnodely 1.x | nnodely 2.0 |
|---|---|
| `model = Modely()` or `nnodely()`, then `model.addModel("name", outputs)` | `model = Modely("name", inputs=[...], outputs=[...])` |
| `model.removeModel(name)` | declare a new `Modely` with the outputs you keep |
| `model.neuralizeModel(sample_time)` | `model.build()`; blocks that need a time step take it (`dt=`) |
| `model(inputs)` | `model(inputs)` on a built model, a dict keyed by Input or input name, or a list |
| `model.addMinimize(name, a, b, loss_function=...)` | `model.minimize(name, source, target, loss=..., gain=...)`: the prediction first |
| `model.removeMinimize(name)` | `model.minimizers[name].remove()` |
| `model.loadData(name, source)` | `data = DataLoader(model, source=...)` |
| `model.getSamples(...)` | `data.get_samples(n)` |
| `model.filterData(...)` | filter the arrays before giving them to `DataLoader` |
| `model.trainModel(...)` | `model.train(data, val_data=..., epochs=..., batch_size=..., lr=...)`, returning a `TrainResult` |
| `model.analyzeModel(...)`, performance reports | `model.validate(data)`, returning a `ValidationResult` |
| `model.trainAndAnalyze(...)` | `model.train(...)` then `model.validate(...)` |
| `x.closedLoop(...)`, `x.connect(...)`, `ClosedLoop`, `Connect`, `addClosedLoop`, `addConnect`, `prediction_samples=` | `x.feedback(stream)` in a `model.loop()` rollout or a `Loop` |
| `model.resetStates(...)` | the initial value of a fed-back Input: `Loop(init=)`, the data of the Input in a `model.loop()` rollout, or the `init` of a hidden state, `x.feedback(stream, init=x0, hidden=True)` |
| `x.tw(seconds)`, `x.sw(samples)`, `x.z(...)` | `Input("x", tw=samples)` or `tw=(past, future)`, declared once, in samples; `TimeSelect` / `TimeRange` take parts of the window |
| `model.resetSeed(seed)` | `set_seed(seed)` |
| `saveModel` / `loadModel` | `model.save(path)` / `Modely.load(path)` |
| `exportPythonModel` / `importPythonModel`, `saveTorchModel` / `loadTorchModel` | `model.export_keras(path)` / `Modely.import_keras(file)` |
| `exportONNX` / `onnxInference` | `model.export_onnx(path)` / `Modely.run_onnx(file, inputs)` |
| `exportReport`, the visualizers | `model.validate(data).plot(out_dir=...)` figures, the training progress (`verbose`), `model.export_html(path)` |
| `StandardExporter`, `getWorkspace()` | the methods of the model, with the path given to each |
| `Fir(output_dimension, W=..., b=..., W_init=..., b_init=...)` | `Fir(features, kernel=..., bias=...)`: each a `Parameter` or an initializer, and `bias` also `True` or `False` |
| `Linear(output_dimension, W=..., b=..., W_init=..., b_init=...)` | `Linear(features, kernel=..., bias=...)`, as `Fir` |
| `init_negexp`, `init_lin`, `init_constant`, `init_exp` | a Keras initializer, or `Parameter(value=...)` |
| `Relu` | `ReLU` |
| `Add`, `Sub`, `Mul`, `Div`, `Pow` | `+`, `-`, `*`, `/`, `**` between streams |
| `Neg` | `-x` or `Negative` |
| `Sech` | `1 / Cosh(x)` |
| `Differentiate` | `Gradient(wrt=x)` with respect to an input; with respect to time `DerivativeStep(dt=...)` over a window, `Derivative(dt=...)` one step at a time in a `model.loop()` rollout |
| `Integrate(stream, method=...)` | `IntegrateStep(method=..., dt=...)(init, rate)`; 2.0's `Integrate` integrates one step at a time in a `model.loop()` rollout |
| `ForwardEuler`, `RK2`, `RK4` | `Ode(f, states, dt, method=...)` |
| `NeuralODE` | an `Ode` step, the layers of its field created outside `f`, rolled out by a `Loop` |
| `Part` | `Range` |
| `SamplePart`, `TimePart` | `TimeRange` (in samples) |
| `SampleSelect` | `TimeSelect` (`Select` is the same in both) |
| `LocalModel(input_function, output_function, pass_indexes=...)` | `LocalModel(input_function, output_function, vectorized=False)(inputs, activations)`: a function is a factory of the cell index, a layer instance is shared by every cell |
| `Fuzzify(output_dimension, range=..., functions=...)` | `Fuzzify(centers, function=...)`: the centers listed explicitly; `normalize=True` makes the memberships add up to one |
| `Optimizer`, `SGD`, `Adam` | `train(optimizer="sgd" / "adam" / a Keras optimizer)` |
| `Parameter(name, dimensions, tw=..., values=..., init=...)`, `Constant(name, values, tw=...)` | `Parameter(name, value=..., tw=...)` or `Parameter(name, dim=..., tw=..., initializer=...)`, `Constant(name, value=..., tw=...)` |
| `ParamFun` | the function written with streams and `Parameter`s, or a custom `Layer` |
| `SampleTime` | the `dt=` of the blocks that need a time step |
| `clearNames` | not needed: names never decide which layers share weights |
| `Identity` | `nnodely.core.layer.Identity` |

[2.0.0]: https://github.com/tonegas/nnodely/compare/v1.5.4...v2.0.0
