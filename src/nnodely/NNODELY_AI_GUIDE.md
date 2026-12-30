# nnodely — reference for AI code generation

Target reader: an LLM or coding agent that has to write, debug or explain Python code
using **nnodely 2.0.0** (Model-Structured Neural Networks on Keras 3; backends TensorFlow,
PyTorch, JAX; Python 3.11–3.13). The file is dense on purpose, and exact signatures are
given. Items marked **[verified]** were checked by running code against the source tree
(TensorFlow backend, Keras 3.15.1). The recipes in §15 run once `numpy` is imported as `np` (as in R1) and their data arrays (`th`, `om`, `tq`) are defined.

Use this order:
1. Read §1 (hard rules) before writing anything.
2. Map the user's equations to blocks with §2.
3. Compute the shape of every stream with §3 before wiring.
4. Choose the training scheme: one-step (§8), multi-step (§10), physics residual (§11).
5. Start from the closest recipe in §15.
6. Run the checklist in §17 before returning code.

---

## 1. Hard rules

1. **The lifecycle order is fixed:** declare streams → `Modely(name, inputs, outputs)` (rolled out by `.loop()`, §10.2) → `minimize(...)` → `build()` → `DataLoader(model, ...)` → `train` / `validate` / `model(...)` / export. `DataLoader`, `train`, `validate`, inference and export all need a built model. Objectives must be declared **before** `build()`. `build()` returns the model, so `Modely(...).build()` chains.
2. **`Input(name, *, dim=None, seq=None, tw=None)`**: all keyword-only, so `Input("x", 3)` is an error. An Input is **declared once with the shape of its data and never changes**. `tw` is its window: `tw=n` the last `n` samples up to the current one, `tw=(past, future)` adds future samples, `T = past + future`. `seq` is its sequence, the axes outside the window (§3): `Input("s", seq=H, tw=1)`, `-1` or `"dyn"` for a dynamic length; **a sequence needs a window** (`ValueError` otherwise). `dim` is one feature by default, each axis at least 1 (`dim=0` or `dim=()` raise `ValueError`). A `Parameter` / `Constant` declares `seq`, `tw` and `dim` by the same rules (§5).
3. **Without `tw` an Input has no tw axis**: one value per sample, `Shape(S=(), T=None, D=dim)`, data `(batch, *dim)`. There is no `sw()`, `next()` or `last()` on an Input [verified]: layers take what they need of its window, `TimeSelect(-1)(x)` the newest sample (`T=1`; `keep_tw=False` drops the window), `TimeRange(0, n)(x)` a part. To read a signal both through a window and as one sample, declare the union window and select: `x = Input("x", tw=(5, 1))`, `TimeRange(0, 5)(x)` the past, `TimeSelect(-2)(x)` the current sample, `TimeSelect(-1)(x)` the next one.
4. **Stream operators:** `+ - * / ** %` work between streams and Python numbers, either side (`2 ** x`, `1.0 - x`); `%` takes the sign of the divisor, as Python's does. `-x` is `Negative()(x)`, `abs(x)` is `Abs()(x)`, `+x` is `x`; numbers and NumPy arrays become `Constant`s without a window, applied to every sample, on either side (`k * x` with `k` an array is a stream). `a @ b` is the matrix product, `MatMul()([a, b])`, as `numpy.matmul` multiplies the dim axes (a vector is a row on the left, a column on the right; two vectors give `D=(1,)`); `x.T` is `Transpose()(x)`, the last two dim axes swapped. Every stream follows the same rule, an Input, a relation, a number, a Parameter or a Constant: windows must be equal, or one of them absent, which applies to every sample of the other's; a single sample, `T=1`, is a window like any other and does not combine with a longer one (§3). Not supported: indexing `x[0]`, comparisons, functions of NumPy (`np.sin(x)` raises `TypeError`: use `Sin()(x)`). For indexing use `Select` / `Range` (dim), `TimeSelect` / `TimeRange` (window) or `SeqSelect` / `SeqRange` (sequence).
5. **Objective targets** (`minimize(name, source, target, loss)`). `target` is one of:
   (a) an `Input` (`Input("y", tw=1)`, its current sample, or `Input("y", seq=H, tw=1)` for a trajectory), or a part of its window (`TimeSelect(-1)(y)` of `Input("y", tw=(1, 1))`, the next sample);
   (b) any stream computed from the data, such as `Sin()(y)` or `y * 2` [verified: the loss is computed against `sin(y)` and `2y`];
   (c) a number (`0` and `0.0` alike), which becomes a `Constant`;
   (d) `None`, which drives `source` to 0.
6. **Objectives are identified by name.** Several objectives may read the same source, and each is logged under its own name [verified]. Registering a name again replaces the objective it names, with a warning.
7. **Per-objective weights:** `minimize(..., gain=0.5)` weighs an objective in the total loss; its logged loss stays unweighted [verified].
8. **Numbers as targets:** `target=0` and `target=0.0` are the same; a number becomes a one-sample `Constant`, broadcast to the source's shape [verified]. A target read from data must have exactly the source's shape.
9. **Names are keys, not identities.** Input and Output names must be unique within a model: they are the keys of data dicts, results and history. Layer names do not decide weight sharing: two layer objects are two layers with their own weights, even when created with the **same explicit `name=`**; Keras then receives them as `twin` and `twin_2` [verified]. Pass `name=` to name a layer and the weights it makes (`<name>_kernel` in `model.parameters`). Auto names are `Linear1`, `Fir2`, ... from a global counter that skips names in use. **Name tags** [verified]: nothing keeps two objects from sharing a name (two layers named alike, a block and its caller, two copies of a loaded model, auto names of models made in two sessions). Every call taking a name (`parameters[...]`, `models[...]`, `inputs[...]`, `outputs[...]`, `minimizers[...]`, the `minimize` sides, `freeze` / `unfreeze`, Loop feedback and call keys) looks it up among the objects the graph reaches, in order (the model's own, then the models it calls, breadth first): a name one object carries picks it; one several carry raises `ValueError` listing them with their index (`... at indices [0, 2]: [0] k in 'outer'; [2] k in 'inner'`). **An item is picked by its name or by its index, never both**: every table of a model (`parameters`, `models`, `inputs`, `outputs`, `minimizers`) prints an `idx` column first (for `parameters` it runs on across the per-model sections), and `model.parameters[2]` picks the item of that row; a tuple key (`parameters["k", 0]`) raises `TypeError`. **Renaming** one, `obj.name = "new_name"`, gives each its own (`model.parameters[2].name = "k_inner"`). Every name, of a minimizer too, is a non-empty string without `/` or `\`, refused alike at creation and on renaming (`TypeError`, `ValueError`). `freeze` / `unfreeze` take names only and raise like every other call, listing `(parameters[i])` / `(models[j])`: freeze one of several by itself, `model.parameters[2].freeze()`; `minimize` takes a stream or its name: pass the stream itself when its name is ambiguous. An index out of range raises `IndexError`, an unknown name `KeyError` (`ValueError` for `freeze`). Indices are the same after save/load. Inside nnodely objects are used, never names: two calls of one block, or a stream named like an output, are minimized apart; **anything can be renamed** at any time and is still found: a Parameter or model is picked, frozen and saved under its new name, an Input is read from the data by its new name and an output returned under it (a built model records the Keras key of every Input and output, its name at build, and maps the current names onto them), a Loop body keeps rolling out, a `Gradient` follows its `wrt`; a minimizer is renamed like any object, `model.minimizers["fit"].name = "track"`, and removed by its row, `model.minimizers["fit"].remove()` (an unknown name raises, as in every table; a row set after its removal raises) [verified]. `train()`, `validate()`, `DataLoader`, `export_keras` and `export_onnx` use the names of the build: after renaming an Input or output they raise ("build it again to use them") until `build()`, before writing any file [verified]. The inputs of a `model.loop()` rollout are its own objects, rolled out from the step's: rename `sim.inputs["x"]` for its data key. For Inputs the name is the data key. Input and Output names stay one per model (the data keys): two Inputs of one name raise at build; renamed alike after the build, running the model on data (`model(...)`, `train`, `validate`, `DataLoader`) raises "reads several Inputs named [...]" until one is renamed. `save` refuses two Inputs of one name, as build does: a loaded model is built [verified]. A block whose declared inputs share a name is called with a list, paired by position (a dict keyed by that name raises "several inputs named"). A layer's kept state (`<name>_<signal>`) named like another Input of the model takes a free name, `<name>_<signal>_2`. Every name nnodely makes unique (Keras layers, kept states, Loop copies, saved folders, HTML pages) takes the first free `_2`, `_3`, ... [verified]. Node classes are saved with their module (`nnodely.layers.trigonometric.Sin`), so a user class named like a nnodely one never replaces it on load; a class saved by its bare name loads when one class has it.
10. **Weight sharing means reusing the same layer object:** `lin = Linear(features=4)`, then `lin([a])` and `lin([b])` share weights. A `Linear(...)` created *inside* a function that runs several times creates new weights on every call. Create weight-bearing layers and `Parameter`s outside it and call them inside.
11. **Body models** passed to `Loop` keep their own objectives to themselves: the outer model neither trains them nor needs their target inputs [verified]. Put the objectives on the outer model.
12. **Inference reads only what the outputs need:** `model(data)` takes the Inputs its outputs read (`required` in the `flags` column of `print(model.inputs)`), keyed by name or by the Input itself, or as a list of one array per declared input in the order of `inputs`, or, with one declared input, its array alone. Target-only Inputs can be left out of a dict and extra keys are ignored [verified]. A name is resolved as `model.inputs[name]` resolves it: a name several Inputs carry raises `ValueError` listing them, and an Input of another model raises; keyed by the Input objects, two Inputs renamed alike are told apart [verified]. A missing needed input raises `ValueError` naming it.
13. **`validate()` scores every objective as training does**, including residual (`target=None`) and number targets: its loss is `train()`'s `val_loss_<name>`, its metrics are per channel and leave padded rollout steps out (§13) [verified].
14. **`save()` / `load()`** (nnodely format) **supports every model**, `Loop` and `model.loop()` rollouts included, **in cascade**: every model a model calls as a block, or rolls out in a `Loop`, is saved the same way in a sub-folder of its own, named after it (a Loop body after the Loop), nested as the models are. The loaded model calls the same models: `models` lists them, `freeze("name")` reaches them, a model called several times is one model again [verified]. The weights are in the saved model's file: a block is never built to be saved, its sub-folder holds its graph, and its own weights only if it was built on its own; to keep a block trained within the model, `block.save(path)` (which builds it, keeping its weights), or `save(path, weights="all")`, which builds every block and saves its own weights in its sub-folder too, so `Modely.load("outer/block")` is the trained block; then every block needs Inputs of names of their own, refused before anything is written [verified]. `save` builds a model not built yet to write its weights, and refuses Inputs that share a name (a model is built once loaded), at any `weights` [verified]. Every declared input is saved, read or not. A fed-back Input is saved with the stream it is fed back with (and the `init` of the layer that keeps it), so a loaded model called in a step that `loop()` rolls out, or rolled out by a `Loop`, feeds it back as the saved one does [verified]. A call giving a stream for a fed-back Input its model declares keeps that feedback too. `save` warns where it cannot hold: a trained weight read only by such a stream, which the model does not compute, is saved as declared. Weights are saved and loaded by default; `save(path, weights=False)` stores the architecture alone and `load(path, weights=False)` ignores saved weights, and either way the model is initialized as `build()` does. A loaded model's layers are its own: they never share weights with the model it was saved from or with another load of the same file. A `Parameter` or `Constant` read by several models of the tree (Loop bodies, blocks, the outer model) is one object: saved under one id in each model's file, it is loaded as one object, listed once in `parameters`, and frozen everywhere at once [verified]; so is an Input a model reads and gives the model it calls, and a model called in several places of the tree [verified]. Objectives are not saved: a loaded model has no minimizers; call `minimize(...)` and `build()` again before `train()` [verified].
15. **`Softmax()` normalizes each sample as a whole**: its values over every sequence, window and dim axis sum to one [verified]. For a softmax over the features use `Softmax(axis=-1)` [verified]: `axis` is a raw tensor axis (batch 0, then the sequence, the window, the dims last), so `-1` is the last dim axis. `BatchNorm()` already normalizes per feature (its default axis is the first dim axis).
16. **`Gradient(wrt=x)`**: `x` must be the `Input` object. The result has the shape of `x`, its whole window: zero for the samples the differentiated relation does not read [verified]. Inside a block it differentiates against the copy of `x` each call makes, a state of the block, one per call in a Loop or a `loop()` rollout; against an input of the block, which a call replaces by its stream, it raises (§12) [verified].
17. **`train()` defaults to `batch_size=1` and `epochs=10`.** Always pass both (typical batch sizes are 32–256).
18. **Set `KERAS_BACKEND` before the first import** of `keras` or `nnodely`: the backend is read once, at the import, and kept until the process ends (setting it later changes nothing; restart the process or kernel). Order: `KERAS_BACKEND`, else the `backend` of `~/.keras/keras.json` (`KERAS_HOME`), else TensorFlow. Without `KERAS_BACKEND`, one of those that is not installed gives way to the first installed of tensorflow, torch, jax (`nnodely[jax]` alone runs on jax) [verified]. A `KERAS_BACKEND` that is not installed raises `ImportError` naming it, `pip install "nnodely[<backend>]"`, and the backends installed [verified]. `nnodely.get_backend()` returns the active one. `pip install nnodely` installs no backend. **Device: the CPU by default on every backend** (nnodely's small models train up to 4x faster there than on the Apple GPU [verified]). `NNODELY_DEVICE`, read at the import like `KERAS_BACKEND`: unset or `cpu` = CPU; `gpu` = the backend's accelerator (torch CUDA or MPS, TF/JAX CUDA on Linux), else `RuntimeError` at import naming how to get one; another value `ValueError` [verified]. Unset, a `KERAS_TORCH_DEVICE` / `JAX_PLATFORMS` the user set is kept; `NNODELY_DEVICE` overrides it. Keras imported before nnodely fixes the torch device: nnodely warns [verified]. `nnodely.get_device()` returns `'cpu'` or the accelerator (`'cuda:0'`, `'mps:0'`, `'gpu:0'`). Several GPUs: `CUDA_VISIBLE_DEVICES`. Never install `jax-metal`: with jax 0.12 it breaks every JAX computation [verified].
19. **`Parameter` initializes to `random_normal` when no value is given.** For physical constants pass `value=<initial guess>`.
20. **`dt` is always explicit** for `IntegrateStep`, `Integrate`, `DerivativeStep` and `Derivative`; nothing is inferred from data. Windows are counted in samples, not seconds.
21. **A `Loop` returns every output of `f`, in `f.outputs` order.** With one output the loop is that output's trajectory, a stream. With more it is all of them: unpack them (`a, b = Loop(...)(inputs)`) or pick one, by position (`loop[1]`) or by its output name in `f` (`loop["b"]`; an unknown name raises `KeyError`, an output the loop adds is not picked); read as one stream (`Output("y", loop)`, `loop + 1`, a layer) it raises `ValueError` ("returns the 2 outputs [...] ..., and is read as one stream") [verified]. An output the loop adds for an update `f` does not declare, as the hidden state of `Integrate`, is not returned.
22. **A model called twice as a block** returns outputs with the same names both times. Combine them, or wrap each in an `Output` with a distinct name; otherwise `build` raises `two different outputs named ...`.
23. **`DataLoader(..., delimiter=, header=)` are passed to `pd.read_csv`** as its `sep` and `header`. Missing (n/a) cells are kept as NaN, with a warning naming the input and the count [verified].
24. **Inference arrays are always batched:** `(batch, *seq, tw, *dim)`, a batch of 1 for one sample; an Input without a window is `(batch, *dim)`. `x.shape` gives the per-sample shape, as declared. Each array is laid out exactly so, or the call raises `ValueError` ("takes shape (batch, ...)"): no axis of size 1 is added or dropped, an unbatched array is refused [verified]. A value without a shape (a list, a scalar) raises it too. `loader[i]` has no batch axis: pass `{k: v[None] for k, v in loader[i].items()}`, or `loader.as_dict()` for every sample.
25. **`x.feedback(stream)` feeds an Input back, and only a `Loop` or `model.loop()` applies it** (§10.1, §10.2). `stream` is one sample of `x` (its dim and sequence, `T=1`; no window for an Input without one) and is returned: `x_next = x.feedback(IntegrateStep(dt=dt)(x, v_next))`. Inside the step `x` holds the value at the end of the previous step. A state is **declared or hidden**, else the model that reads it raises when declared ("The fed-back ones, [...], are states") [verified]. Declared among the model's `inputs`, it is an input: its initial value is given where the feedback is applied, `Loop(init={x: x0})`, the data of `x` in a `model.loop()` rollout (zero where the data leaves it out), the stream a call gives a block; built as a `Modely`, the same graph is the one-step model and it is read from data [verified]. Hidden, `x.feedback(stream, init=x0, hidden=True)`, it is the model's own memory: it cannot be declared ("declares the hidden states"), the data does not seed it, and it starts from `init` (a number, a `Parameter` for a trainable initial state, a `Constant`, or a declared Input whose first step is read; zero without one) in every rollout and every call of its model, and a `Modely` reads `init` in its place [verified]. `init` without `hidden=True` raises ("only a hidden state takes an init"). A hidden state keeps the name it is given: named like another Input of the model, the build raises ("and one is a hidden state"), where the state of a layer takes a free name (rule 9) [verified]. `Integrate`, `Derivative` and `Buffer` feed back hidden Inputs of their own, which a `Loop` or `model.loop()` finds; their `init` is the only initial value of that state, and one that is an Input is declared among the `inputs` of the model that holds the layer (§7); built as a `Modely`, these start from it (zero without one), as at the first step of a loop, and are never read from data [verified]. There is no `x.close(...)`, and no `callback=` on `Loop`: the name is `feedback` everywhere.
26. **A layer is applied by calling it on streams.** A layer object used as a stream itself (`b + Exp()`, `Output("y", Sin())`) reads nothing, and raises `ValueError` ("was never called on a stream") [verified]: write `Exp()(b)` or `Exp(b)`. A layer is called on streams only: an array or a number raises `TypeError` ("is called on streams, got ndarray"); a number enters the graph as a `Constant`. `Fir` and `Linear` read one stream; given several they raise ("reads one stream, got 2"): join them first with `Concatenate` or `TimeConcatenate`; given none, "got none".
27. **Closed option sets are `StrEnum`s, and a member is its string** [verified]: `IntegrateStep`/`Integrate(method=)` `IntegrationMethod` (EULER, HEUN, BOGACKI_SHAMPINE, RUNGE_KUTTA_4, DORMAND_PRINCE_5), `Interpolation(mode=)` `InterpolationMode` (LINEAR, POLYNOMIAL; any case), `Fuzzify(function=)` `MembershipName` (TRIANGULAR, RECTANGULAR, GAUSSIAN; any case, or the class), `EquationLearner(functions=)` `EquationFunction` (SIN, MULTIPLY, LEAKY_RELU, ...: every named function; any case), `DataLoader(on_short=)` `OnShort` (ERROR, SKIP). Each is defined in the module that uses it and exported by `nnodely`; `method="heun"` and `method=IntegrationMethod.HEUN` are the same, resolved where the option enters (an unknown name raises there, listing the values; `on_short` too, which was not checked before). Configs, saved files, reprs and messages hold the plain string, so the save format is unchanged. Open sets stay plain strings (Keras optimizer, loss, initializer names), and so do words among numbers: `seq=-1` / `"dyn"`, `seq_length="full"`, `save(weights="all")`.

---

## 2. Mapping equations to blocks

| Physical or modeling concept | nnodely construct |
|---|---|
| Measured signal `x(t)`, one sample per step | `x = Input("x", tw=1)`; vector signal: `Input("x", dim=3, tw=1)` |
| A static value per sample (no tw: PINN coordinate, operating point) | `Input("x")`, no window; it applies to every sample of a windowed stream |
| Past n samples `x[t-n+1..t]` | `x = Input("x", tw=n)` |
| Past n samples and the next one | `x = Input("x", tw=(n, 1))`: `TimeRange(0, n)(x)` the past, `TimeSelect(-2)(x)` the current `x[t]`, `TimeSelect(-1)(x)` the next `x[t+1]` (typical one-step target) |
| Trajectory of H steps (rollout data, seed, target) | `Input("x", seq=H, tw=1)`: H consecutive samples as a sequence axis; `seq=-1` follows the data |
| Linear combination of past samples (ARX / FIR term) | `Fir(features=1)([x])` with `x = Input("x", tw=n)` |
| Static affine map / MLP layer on features | `Linear(features=k)([s])` plus an activation |
| Unknown physical constant (mass, stiffness, g/l) | `Parameter("m", value=guess)` |
| Physical constant with a range (mass > 0, 0 < pole < 1, inertia, rotation) | `Parameter("m", value=guess, constraint=C.Positive())`, `constraint=(0.0, 1.0)` for an `Interval`, with `from nnodely import constraints as C` |
| Known constant | `Constant("g", value=9.81)`, or just a number in arithmetic |
| Nonlinearity `sin`, `exp`, `abs`, saturation | `Sin()(s)`, `Exp()(s)`, `Abs()(s)`, `Clamp(min, max)(s)` |
| Lookup table / characteristic curve (fixed) | `Interpolation(x_points, y_points)(s)` |
| Gain scheduling / operating regimes | `Fuzzify(centers, function=Triangular)` → `LocalModel(lambda i: Fir(features=1))([x], [membership])`, `x` with `tw=n` |
| Symbolic regression of an unknown law | `EquationLearner(["sin", "multiply", ...], linear_out=Linear(1))` |
| `du/dx` exact (PINN residual, Sobolev) | `Gradient(order=1, wrt=x_input)(u)` |
| `dx/dt` from a sampled window | `DerivativeStep(dt=dt)(init, x)`, `x` with `tw=n`; `d2x/dt2` applies it twice |
| `dx/dt` step by step, in a model declared one step at a time | `Derivative(dt=dt, init=x0)(x)` with `x = Input("x", tw=1)`, in a `model.loop()` rollout: the inverse of `Integrate` |
| `∫ rate dt` over a window / one Euler state update | `IntegrateStep(dt=dt)(state, rate)` |
| `∫ rate dt` step by step (one rate sample per step) | `Integrate(dt=dt, init=x0)(rate)` with `rate = Input("rate", tw=1)`, in a `model.loop()` rollout |
| `dx/dt = f(x, u, θ)` by an explicit Runge-Kutta method | `x = Input("x", tw=1)`, `x_next = Integrate(dt=dt, method=IntegrationMethod.RUNGE_KUTTA_4, state=x)(f_of_x)`, one `Integrate` per state, in `model.loop()` or a `Loop` (§11.2b) |
| A state `x[k]` computed from `x[k-1]`; several coupled states | `x = Input("x", tw=1)`, `x_next = x.feedback(<stream of x and the others>)` (`x` declared, or `hidden=True`), rolled out with `model.loop()` (§10.2), or with `Loop(f=step)` (§10.1) |
| The last n values of a signal computed step by step (a controller's commands read by a plant) | `Buffer(tw=n)(u)`, in a `model.loop()` rollout |
| Multi-step / simulation-error training | `model.loop()` (states declared one step at a time) or `Loop` (a body rolled out over a sequence) |
| Physical law as a soft constraint | `model.minimize("law", residual_stream)` (no target) |
| Reuse a trained sub-model | `sub_model([stream_a, stream_b])` or `sub_model({a: stream_a, "b": stream_b})` (composition) |

---

## 3. Shapes and windows

**Semantic shape** (no batch axis): `(*seq, tw, *dim)`, printed `Shape(S=seq, T=tw, D=dim)`; a stream without a window is `(*seq, *dim)`, printed `T=None`.
- `seq` (`S`): a tuple of **sequence axes**, outermost first, possibly empty. A `Loop` rolls out along the outermost one; a collected rollout is prepended as a new outermost sequence axis. Declared with `Input(..., seq=, tw=)`. A dynamic axis (`seq=-1` or `"dyn"`) is `None` internally, `dyn` when printed.
- `tw` (`T`): the **time window**, of consecutive samples, an int, or `None` for no window. `Shape(tw=(5, 4))` or `tw=0` raises `TypeError`. `Fir`, `DerivativeStep`, `IntegrateStep` and the `Time*` layers act on it, and raise `ValueError` on a stream without one ("acts on the window of its stream ... has none"). A **single sample** is `T=1`. A stream without a window (an Input declared without tw, a number, a `Parameter` / `Constant` declared without tw, or a relation of those alone) applies to every sample of any stream it is combined with.
- `dim` (`D`): feature axes. Default `(1,)`; `dim=3` gives `(3,)`; `dim=(3,2)` gives a matrix per sample.

**Runtime tensor**: `[batch, *seq, tw, *dim]`, or `[batch, *seq, *dim]` without a window: the sequence axes are tensor axes `1 … seq_rank`, the window is axis `1 + seq_rank` (`tw_axis` is `None` without one), the dims are the last axes. The **outer axis** (tensor axis 1) is the outermost sequence axis, or the window without a sequence: rollout masks run along it. Every data array passed to a model or produced by the `DataLoader` follows this layout.

Stream attributes: `s.shape` (a `Shape(dim, tw, seq)`, tuple-like over its axes), `s.seq` (a tuple), `s.tw` (an int or `None`), `s.dim`, `s.name`, `s.shape.tuple`, `s.shape.dimensions` (= `(seq, tw, dim)`), `s.shape.seq_rank`, `s.shape.dim_rank`, `s.shape.outer` (the outer axis's length), and the tensor axes `s.shape.seq_axes`, `s.shape.tw_axis`, `s.shape.dim_axes` [verified: `Input("w", dim=3, seq=5, tw=10)` prints `Shape(S=(5,), T=10, D=(3,))`, `seq_axes` `(1,)`, `tw_axis` 2, `dim_axes` `(3,)`].

**The window of an `Input`**, declared once:

| Declaration | Samples | `T` |
|---|---|---|
| `Input("x", tw=n)` | `x[t-n+1] … x[t]` | `n` |
| `Input("x", tw=(p, f))` | `x[t-p+1] … x[t], x[t+1] … x[t+f]` | `p+f` |
| `Input("x", tw=(0, 1))` | `x[t+1]` | `1` |
| `Input("x")` | `x[t]`, without a tw axis | `None` |
| `Input("x", seq=s, tw=...)` | `s` consecutive windows, the last ending at `t` (§9) | as above, with `S=s` |

`tw` is an int ≥ 1 or a pair `(past, future)` of ints ≥ 0 with at least one sample (`ValueError` otherwise). `seq=` (an int or a tuple, outermost first; `-1` or `"dyn"` dynamic) is the Input's sequence and **needs `tw`**: `Input("x", seq=(4, -1), tw=3)` is `S=(4, dyn), T=3` [verified]. An Input never changes: its `shape` is the shape of its data, before and after any build, and `x.past`, `x.future` are its window. Layers take parts of it: `TimeSelect(i)(x)` one sample (`T=1`, no window with `keep_tw=False`; `-1` the newest), `TimeRange(a, b)(x)` a part. Windows are ordered oldest first. Every model of an Input reads the same window: for different windows of one signal, declare their union and select from it, or declare two Inputs and feed the same column under both names.

**Shape rules of common layers** [verified]. `v = Input("v", dim=3, tw=4)`, `S=(), T=4, D=(3,)`:

| Expression | Output shape |
|---|---|
| `Fir(features=2)([v])` | `S=(), T=1, D=(3, 2)`: each of the 3 features filtered alone over its 4 samples onto 2 channels, a new last dim axis; one output sample; the sequence is kept (an Input with `seq=5, tw=4` gives `S=(5,), T=1`). `Fir(features=1)` keeps the dim, `D=(3,)`; on a scalar the channels replace it, `Fir(features=2)([Input("x", tw=4)])` is `S=(), T=1, D=(2,)`. A stream without a window raises |
| `Linear(features=5)([v])` | `S=(), T=4, D=(5,)`: per-sample map of the whole dim, sequence and window kept (none stays none); a `D=(2, 3)` input gives `D=(5,)` too, and `axis=k` maps only dim axis `k` (`Linear(5, axis=1)` on `D=(2, 3)` gives `D=(2, 5)`), with a matrix per row unless `shared_kernel=True` |
| `Sum()([v])` | `S=(), T=4, D=(1,)`: sums dim axes (keepdims) |
| `Select(1)([v])` | `S=(), T=4, D=(1,)` |
| `Range(0, 2)([v])` | `S=(), T=4, D=(2,)` |
| `TimeSelect(-1)([v])` | `S=(), T=1, D=(3,)`: the window is kept; `TimeSelect(-1, keep_tw=False)([v])` drops it, `S=(), T=None, D=(3,)`, which applies to every sample of a window |
| `SeqSelect(-1)([Input("s", seq=5, tw=4)])` | `S=(), T=4, D=(1,)`: the sequence axis is removed |
| `TimeRange(0, 2)([v])` | `S=(), T=2, D=(3,)` |
| `Concatenate()([TimeSelect(-1)(v), w])`, `w = Input("w", dim=2, tw=1)` | `S=(), T=1, D=(5,)`: along dim axis 0 |
| `TimeConcatenate()([TimeRange(0, 2)(v), TimeRange(1, 4)(v)])` | `S=(), T=5, D=(3,)` |
| `Fuzzify(centers=[0,1,2], function=Triangular)([g])`, `g = Input("g", tw=1)` | `S=(), T=1, D=(3,)`: one feature per center |
| `Fuzzify(centers=[0,1,2], function=Triangular)([Input("g4", tw=4)])` | `S=(), T=4, D=(3,)` |
| `Fuzzify(centers=Parameter("c", value=[0,1,2]), function=Triangular)([g])` | `S=(), T=1, D=(3,)`: trainable centers |
| `LocalModel(lambda i: Fir(features=1))([t], [Fuzzify(...)([g])])`, `t = Input("t", tw=10)` | `S=(), T=1, D=(1,)` |
| `DerivativeStep(dt=dt)(x)`, `x` with `tw=n` | `S=(), T=n, D=(1,)`: window length preserved |
| `Derivative(dt=dt)(r)`, `Integrate(dt=dt)(r)`, `r = Input("r", tw=1)` | `S=(), T=1, D=(1,)`: one value per step of a `model.loop()` rollout; a signal with a sequence or a longer window raises |
| `Buffer(tw=3)(u)`, `u = Input("u", tw=1)` | `S=(), T=3, D=(1,)`: `[u[k-2], u[k-1], u[k]]` |
| `Gradient(wrt=t_input)(u)` | the shape of `t_input` |
| `IntegrateStep(dt=dt)(a)`, `a` with `tw=n` | `S=(), T=n, D=(1,)` |
| Elementwise layers (activations, trig, `Exp`, `Clamp`, `Interpolation`, `BatchNorm`) | unchanged, with a window or without |

**Arithmetic broadcasting** (`+ - * / **`, `Shape.broadcast`) [verified]:
- **The same rule for every stream**, read from data or not (an Input, a number, a Parameter, a Constant): an axis a stream does not have broadcasts along the others', an axis it has must match.
- **Window**: equal, or one of them absent, which applies to every sample of the other's window: `Input("p") + Input("x", tw=3)` gives `T=3`. A single sample, `T=1`, is a window like any other: `x + TimeSelect(-1)(x)` with `x` of `tw=3` raises `ValueError` ("windows of 1 and 3"), while `x + TimeSelect(-1, keep_tw=False)(x)` gives `T=3`, the selected sample having no window; so does `Input("a", tw=3) + Input("b", tw=2)` ("windows of 2 and 3").
- **Sequence**: the same, or one of them absent; a dynamic axis matches any length and stays dynamic: `s + x` with `s = Input("s", seq=4, tw=1)` and `x = Input("x", tw=1)` gives `S=(4,), T=1` [verified]. A single step, `seq=1`, is a sequence like any other and does not combine with `seq=4`.
- **Dim**: as Keras broadcasts them, lined up from the last axis, a dim of fewer axes getting leading axes of 1: each axis the same, or 1 in one of them. `(1, 1)` with `(3,)` gives `(1, 3)`, `(3,)` with `(2, 3)` or `(3, 3)` gives the matrix, `(2, 1)` with `(1, 3)` gives `(2, 3)`; `(2,)` with `(2, 3)` raises ("each axis must be the same, or 1").
- **One operand must already have the result's shape**; there is no two-way broadcast, and a stream without a window does not count as `T=1`. A `(2, 3)` Constant without a window plus `Input("x", tw=1)` raises (each would be broadcast), and so does `Input("p", dim=3) + Input("x", tw=1)`; a `(2, 3)` Constant plus `Input("x")` gives `S=(), T=None, D=(2, 3)`.
- Examples: `v * Input("x", tw=4)` gives `S=(), T=4, D=(3,)`; `v * 2`, `v * Parameter("g", value=2.0)` and `v + Constant("c", value=[1., 2., 3.])` give `S=(), T=4, D=(3,)`.
- At run time the missing sequence axes of an operand are inserted right after the batch, a value's missing window right before its dims, and the missing leading dims of a scalar before its dims. Parameters and Constants carry the batch axis like any stream.

**Parameter / Constant shapes** [verified]: `seq`, `tw` and `dim` are **sizes**, declared as for an `Input` (an int, where an Input's `tw` also takes `(past, future)`): `dim` the feature axes, one feature by default, each at least 1; `tw` the window `T`, none by default; `seq` the sequence axes, outermost first, each of a fixed length (no `-1`/`"dyn"`: a value holds every step), and **a sequence needs a window** (`ValueError` otherwise, like an Input). Every bad size raises `ValueError` (`dim=0`, `dim=()`, `tw=0`, `tw=(2, 1)`, `seq=-1`). A `value` fills the declared shape, laid out `(*seq, tw, *dim)`: a **list of numbers** (a 1-D array, or a number) holds exactly `prod(seq) * tw * prod(dim)` values, read row-major (`value=[1..10], tw=2, dim=5` is `[[1..5], [6..10]]`); an **array of several axes** has the declared sizes **in any order** - its axes are moved into place (a transpose, not a reshape), each declared size taking the first axis of that size not taken yet, so axes of one size keep their order: `value=ones((2,3,4,5)), seq=5, tw=3, dim=(2,4)` gives `S=(5,), T=3, D=(2, 4)`, the value `transpose(3, 1, 0, 2)`. Another number of values, or sizes no order gives (`(2,3,2,2,5)` for `(5,3,2,4)`), raises `ValueError` ("shape error"). **With a value and no `dim`**, `seq` and `tw` take the axes of the value of their sizes (first free axis of each size) and **the axes they leave are the dim, in their order**: `value=ones((2,4,6)), tw=4` gives `S=(), T=4, D=(2, 6)` (value `transpose(1, 0, 2)`); `value=ones((2,3,5,4)), seq=5, tw=3` gives `S=(5,), T=3, D=(2, 4)`. With neither, every axis is dim and there is **no window**: `value=2.0` gives `S=(), T=None, D=(1,)`; `value=[1,2,3]` gives `D=(3,)`; `value=[[1,2]]` gives `D=(1, 2)`; an array of shape `(2,3,2)` gives `D=(2, 3, 2)`. When they take every axis the dim is one feature: `value=[1,2,3,4], tw=4` gives `S=(), T=4, D=(1,)`; a list whose length is no axis of theirs fills them with dim 1 (`value=range(8), seq=2, tw=4` gives `S=(2,), T=4, D=(1,)`). No axis of the size of `tw` / `seq` raises ("has no axes of the sizes seq and tw declare"). Without `value` (Parameter only) the same sizes are drawn by `initializer`: `dim=3` gives `S=(), T=None, D=(3,)`, `dim=(2,3), tw=4` gives `S=(), T=4, D=(2, 3)`, `dim=2, tw=4, seq=3` gives `S=(3,), T=4, D=(2,)`. `.value` (the declared value before build, the current one after) and the variable (`.param`) are laid out `(*seq, tw, *dim)`, without the window when no `tw` is given: a `(3, 2)` value is a `(3, 2)` variable, its stream `S=(), T=None, D=(3, 2)`; `value=ones((3, 4)), tw=4, dim=3` is `S=(), T=4, D=(3,)` and a `(4, 3)` variable.

---

## 4. Public API and imports

```python
import os; os.environ["KERAS_BACKEND"] = "torch"   # or "tensorflow" / "jax"; BEFORE imports
from nnodely import (
    Modely, DataLoader, Input, Output, Parameter, Constant, set_seed, get_seed, get_backend, get_device,
    # layers with weights
    Linear, Fir, LocalModel, EquationLearner, BatchNorm,
    # fuzzy / lookup
    Fuzzify, Triangular, Rectangular, Gaussian, Interpolation, KerasFunction,
    # dim axes / window / sequence axes
    Select, Range, Concatenate, Reshape, Flatten, Transpose,
    Sum, Mean, Max, Min, Norm, Cross, MatMul,
    TimeSelect, TimeRange, TimeConcatenate, TimeReverse,
    SeqSelect, SeqRange, SeqConcatenate, SeqStack, SeqReverse,
    # calculus / recurrence
    Gradient, DerivativeStep, Derivative, Integrate, IntegrateStep, Loop, Buffer,
    # activations
    ReLU, LeakyReLU, ELU, PReLU, Sigmoid, Tanh, Softmax, Swish, GELU, Softplus,
    # math
    Sin, Cos, Tan, Asin, Acos, Atan, Atan2, Sinh, Cosh, Asinh, Acosh, Atanh,
    Exp, Log, Log10, Log2, Sqrt, Square, Abs, Floor, Ceil, Round,
    Deg2Rad, Rad2Deg, Sign, Negative, Clamp, Maximum, Minimum,
    # rotations and rigid transforms (§6.6)
    Skew, EulerToRot, RotToEuler, QuatToRot, RotToQuat, RotVecToRot,
    RpToTrans, TransToRp, TransInv, Adjoint,
    # option enums (StrEnum: a member or its string, rule 27)
    IntegrationMethod, InterpolationMode, MembershipName,
    EquationFunction, OnShort,
)
from nnodely import constraints as C                          # Parameter(..., constraint=C.Interval(0, 1))
# Domain packages: their names are imported from the package, never from nnodely
from nnodely.robotics import (                                # §11.3
    RobotDef, Robot, InverseDynamics, ForwardDynamics, MassMatrix, BiasForce, CoriolisTerm,
    GravityTerm, Regressor, CenterOfMass, CenterOfMassJacobian, ForwardKinematics, Jacobian,
    JacobianDot, FrameVelocity, FrameAcceleration, FrameAxes, Imu,
)
# Not exported at top level:
from nnodely.core.layer import Layer, Identity                # base class for custom layers
from nnodely.core.results import ValidationResult
import nnodely; nnodely.__version__
```

Install: `pip install "nnodely[torch]"` (or `[tensorflow]` / `[jax]`): each backend extra brings its ONNX converter (tf2onnx, onnxscript, jax2onnx), and `onnx` / `onnxruntime` are core dependencies, so every install exports ONNX. Python 3.11 or later, Keras 3.15.1 or later.

---

## 5. Core objects

### Input
`Input(name: str, *, dim: int | tuple | None = None, seq: int | str | tuple | None = None, tw: int | tuple | None = None)`
- Declared once with the shape of its data, and never changed (§3): `tw=n` the last `n` samples, `tw=(past, future)` adds future samples; without `tw` no tw axis.
- No methods take windows: there is no `.sw()`, `.next()` or `.last()`. `TimeSelect` / `TimeRange` take parts of the window.
- Attributes: `.shape` (the per-sample shape of its data, as declared), `.past`, `.future` (its window; `(1, 0)` without one), `.seq`, `.dim`, `.tw` (`None` without a window), `.name`.
- `feedback(stream, *, init=None, hidden=False)` → `stream`: feeds `stream` back into the Input at the next step, in a `Loop` or a `model.loop()` rollout (§10.1, §10.2). `stream` is one sample of the Input: `T=1` (no window for an Input without one), its dim and sequence; otherwise `ValueError` ("fed back with the value of one step"). An Input reading future samples cannot be fed back, nor one already fed back [verified]. A declared state's initial value is given where the feedback is applied (§10.1, §10.2); `hidden=True` makes it the model's own, starting from `init` (rule 25); `init` is checked as the one of `Buffer` (one sample, or the window; a scalar dim or the Input's) [verified].
- `seq=N` gives a fixed-length sequence (trajectory): `Input("x", seq=N, tw=1)` is `S=(N,), T=1`. A tuple gives several sequence axes, outermost first. `seq=-1`, or `seq="dyn"` as a shape prints it (`seq=(4, "dyn")` in a tuple), gives a dynamic length, resolved by `DataLoader(seq_length=...)`, or read from the shape of `DataLoader(..., windowed=True)` data, and followed by a `Loop` at call time. Building the windows resolves one dynamic axis per input; several, `seq=(-1, -1)`, need `windowed=True` data. A sequence needs `tw`.
- An Input used only as a target (for example `Input("y_meas", tw=1)`) is read by training and validation (`target` in the `flags` column of `print(model.inputs)`), not by inference (§1.12).

### Output
`Output(name: str, stream: Stream)`: gives a stream a public name. It is the key in results, history and `Loop` mappings.

### Parameter (trainable)
`Parameter(name=None, *, value=None, initializer="random_normal", tw=None, dim=None, seq=None, trainable=True, draw=None, constraint=None)`
- `seq` / `tw` / `dim` are always sizes, declared as for an Input (§3): `dim` one feature by default, each at least 1; `tw` the window; `seq` fixed lengths, outermost first, only with `tw`.
- With `value`: a list of numbers fills the declared shape row-major, or an array of several axes has the declared sizes in any order (moved into place); `ValueError` ("shape error") otherwise. Without `dim`, `seq` and `tw` take the value's axes of their sizes and the axes they leave are the dim, in order: all of them, with no window, when neither is given (§3).
- Without `value`: the declared sizes (omitted, the Parameter is one value of dim `(1,)`, no window), and `initializer` draws the value.
- `initializer` is any Keras initializer name or object. `draw`, a shape whose size divides the value's, fills the value with draws of that shape, each drawn as a tensor of its own (the scale of `glorot_uniform` then follows the fans of a piece); without it the value is drawn whole; ignored with `value`. The weights `Fir`, `Linear`, `PReLU` and `BatchNorm` make are plain Parameters drawn this way: one filter (`(T, features)`) or one matrix (the whole dim flattened, `(prod(D), features)`; with `axis`, `(in, out)`) at a time.
- After build: `.param` (a Keras variable), and `.value` is the current value (before build, the declared one), laid out as the value (`(*seq, tw, *dim)`, no window axis without `tw`).
- `p.freeze()` / `p.unfreeze()` (each returns `p`), or `p.trainable = False`, keep the value fixed through training or release it; `trainable=False` creates it frozen. Before or after build: the next `train()` follows. The flag is saved with the model. A Parameter shared by several models is frozen for all of them.
- At runtime it has a batch axis like any stream, the same value for every sample; one without a window or a sequence applies to every sample and step of any stream's, as any stream without them does (§3).
- `constraint=` keeps the value inside a set through training [verified]: a constraint of `nnodely.constraints` (`from nnodely import constraints as C`), or `(low, high)` for `C.Interval(low, high)`; a string or a Keras constraint raises `TypeError`. Elementwise: `Interval(low=None, high=None)` (bounds broadcast to dim, `±inf` for none), `Positive(eps=0.0)`. Along a dim axis (`axis` counted in dim, as for `Sum`; `None` all of dim): `Increasing(axis=-1)`, `Decreasing(axis=-1)`, `Simplex(total=1.0, axis=None)`, `UnitNorm(axis=None)`, `MaxNorm(max_value=1.0, axis=None)`. Matrices on the last two dim axes, the axes before them several matrices: `Symmetric()`, `PositiveDefinite(eps=0.0)`, `Inertia(eps=0.0)` (dim ending in 6, `(ixx, ixy, ixz, iyy, iyz, izz)`, or in `(3, 3)`), `Rotation(closed_form="auto")` (dim ending in `(2, 2)`, `(3, 3)` or `(4, 4)`, else "does not apply"; `closed_form=True` writes det and the Cayley transform out and runs everywhere, `False` uses the backend's `det` / `solve` and raises where they do not run: "compiles no det" (TensorFlow, `jit_compile=True`), "torch.compile fails on solve" (PyTorch, `jit_compile=True`), "exports no solve" (`export_onnx` on PyTorch and JAX); `"auto"` picks the faster that runs from how nnodely runs the model: the backend's on TensorFlow (det written out when compiled) and on JAX op by op, written out on PyTorch and on JAX compiled or exported), `SpectralNorm(max_value=1.0)`. A constraint acts on dim only: every sample of the window and every step of the sequence is a set of its own; a dim it has no meaning for raises at declaration ("out of bounds", "has nothing to relate", "needs the last two axes of dim equal"). `method=C.ConstraintMethod.PROJECT` (default; `ConstraintMethod` is also exported by `nnodely`) moves a value that left the set back into it after every optimizer step (to its nearest point; for `Inertia`, to the nearest Σ) (the variable is the value, the boundary is reached exactly); `C.ConstraintMethod.TRANSFORM` computes the value as `f(z)` of a free variable `z` (`.param` holds `z`, `.value` is `f(z)`; the boundary only in the limit; `SpectralNorm` refuses it). A `value` outside the set raises ("is outside the set"); with `TRANSFORM` one that no `z` gives raises too ("no z gives the value": on the boundary of the set, or a rotation by half a turn). A drawn value is projected into the set once at build. A constraint of your own (a subclass of `C.Constraint`) raises `TypeError` ("not supported"). Saved with the model; `model.parameters` shows a `constraint` column when one has a constraint.
- `p.assign(value)` sets the value of a built model and returns `p` [verified]: laid out as `.value`, or a flat list of as many numbers; checked against the constraint, and with `TRANSFORM` it sets the `z` of the value. Before build it raises ("build it first").

### Constant (fixed)
`Constant(name=None, *, value, tw=None, dim=None, seq=None)`: `value` is required (`ValueError` "requires a value"); `seq` / `tw` / `dim` declare the sizes and the value fills them, as for a Parameter (§3). It is a Parameter that training does not change. After build, `.value` reads the value the model holds, and `.assign(value)` sets it. Numbers in arithmetic become cached anonymous Constants.

### Layer calling convention
Configure first, then call on a stream or a list of streams:
- `Linear(features=4)([s])` and `Linear(features=4)(s)` are both accepted.
- Multi-input layers take a list: `Concatenate()([a, b])`.
- A layer whose constructor takes only `name` (`Sin Cos Tan Asin Acos Atan Atan2 Sinh Cosh Asinh Acosh Atanh Exp Log Log10 Log2 Sqrt Square Abs Floor Ceil Round Deg2Rad Rad2Deg Sign Negative Maximum Minimum MatMul Sigmoid Tanh Swish Softplus TimeConcatenate TimeReverse Flatten Skew QuatToRot RotToQuat RotVecToRot RpToTrans TransToRp TransInv Adjoint`) can be applied as it is created: `Sin(x)` is `Sin()(x)`, `Atan2([y, x])` is `Atan2()([y, x])`, `Maximum([a, b])` is `Maximum()([a, b])`; two streams go in a list, since a second positional argument is read as the name (`Maximum(a, b)` raises an obscure `AttributeError`). A string first argument is still the name: `Sin("s")` configures. For a named layer write `Sin(name="s")(x)`. Layers with settings (`ReLU`, `Softmax`, `Sum`, `Norm`, `Cross`, `Clamp`, `Linear`, `Transpose`, `EulerToRot`, ...) are always configured first.
- `LocalModel` takes the inputs and a list of activations: `LocalModel(...)(inputs, activations)`.
- Every setting is checked where the layer is configured, and a refusal reads `<Layer>: <setting> is <what it must be>, got <value>.`: a wrong type raises `TypeError`, a value out of range `ValueError`. An integer setting (`features`, `idx`, `axis`, `tw`, `substeps`, ...) takes an `int` or a NumPy integer, never a float, even `2.0`, nor a bool; a flag (`keep_dim`, `shared_kernel`, `normalize`, ...) takes `True` or `False` only; a number setting takes a Python or NumPy number, never nan. A `name` is a non-empty string without `/` [verified].

The weights of `Fir` and `Linear` are `Parameter`s, predecessors of the layer in the graph:
- Pass them as `kernel=` / `bias=`: a `Parameter` (of the weight's shape, axes of size 1 aside; a `Fir` kernel declares the window with `tw`); a `Constant`, a fixed weight that `model.parameters` does not list; the values the weight starts from, a number, a list or an array, made into a Parameter named `"<layer>_kernel"` / `"<layer>_bias"`; or a Keras initializer by name or object, from which the layer makes one named the same way. `bias=False` leaves the bias out; `kernel=False` raises `ValueError`. Anything else (a stream, a dict, a class, a function, `None`) raises `TypeError` where the layer is configured, naming the layer and the argument [verified]. Known weights are set when declaring, with no assign after build: `Fir(features=1, kernel=Parameter(value=K, tw=T), bias=False)`.
- Layers given the same Parameter share it. Freezing it (`p.freeze()`, or `model.freeze()`) fixes the layer; `model.parameters` lists the made ones too.
- `layer.weights` (on the layer and on every stream it returns, from its first call) is `{label: Parameter}` of its weights: `{"kernel", "bias"}` for `Fir`/`Linear` (no `"bias"` with `bias=False`), `{"alpha"}` for `PReLU`, `{"gamma", "beta"}` for `BatchNorm`; `{}` for a layer without weights. Read them as any Parameter: `.value`, `.assign(...)`, `.freeze()`.
- `Fir` kernel: the window of the input as `T`, dim `(*dim, features)`, its value laid out `(window, *dim, features)`; bias dim `(*dim, features)`, no window; without the `*dim` for a scalar input or `shared_kernel=True`. A `Parameter` or `Constant` given as kernel declares the window with `tw`: without it, or with another, `ValueError` ("declare it with tw=4"). Window rows are the samples of the window, oldest first: `Fir(features=2)([x])` with `x = Input("x", tw=4)` has kernel `Shape(T=4, D=(2,))`, value `(4, 2)`; on `D=(2, 3)` `Shape(T=4, D=(2, 3, 2))`, value `(4, 2, 3, 2)` [verified].
- `Linear` kernel `(*dim, features)`, bias `(features,)`. With `axis=k`: kernel `(*other_dim_axes, dim[k], features)`, bias `(*other_dim_axes, features)`, the other axes dropped with `shared_kernel=True`. On `D=(2, 3)`: `axis=1` gives `(2, 3, 5)` / `(2, 5)`, `axis=0` gives `(3, 2, 5)` / `(3, 5)` [verified].
- `LocalModel` cells with known weights: a factory giving each cell its Parameters, `LocalModel(lambda cell: Fir(features=1, kernel=Parameter(value=K[cell], tw=T)))`; `cell` is always a tuple of indices, one per activation (`(i,)` with one), so `K` is a NumPy array (a Python list raises `TypeError` on the tuple index); the returned stream has no `kernel`.

---

## 6. Layer reference

Legend: **in → out** gives semantic shapes `(*seq, tw, *dim)`. `d` = dim, `S` = the sequence axes, `T` = the window.

### 6.1 With weights
| Signature | in → out | Notes |
|---|---|---|
| `Linear(features=1, kernel="glorot_uniform", bias=True, axis=None, shared_kernel=False, name=None)` | `(*S, T, *d)` → `(*S, T, features)`; with `axis=k`, dim axis `k` becomes `features` | Per sample of the window and every step of the sequence. Without `axis` the whole dim is mapped (every feature feeds every output). With `axis=k` only that axis is mapped, with a matrix and bias per position of the other dim axes, or one for all with `shared_kernel=True` (which requires `axis`). `bias=True` starts the bias at zeros, as `keras.layers.Dense`. Weights: §5. |
| `Fir(features=1, kernel="glorot_uniform", bias=True, shared_kernel=False, name=None)` | `(*S, T, *d)` → `(*S, 1, *d, features)` | Each dim element is filtered alone over its window (elements never mixed), with a kernel of its own or one for all with `shared_kernel=True`; applied at every step of the sequence. The channels are a new last dim axis. `features=1`, the default, keeps the dim (`(*S, 1, *d)`); on a scalar the channels replace it (`(*S, 1, features)`). `bias=True` starts the bias at 0.01. Weights: §5. |
| `LocalModel(input_function=None, output_function=None, vectorized=False, name=None)` called as `(inputs, activations: list)` | `a_k: (T, n_k)`: dim `(n_k,)` and no sequence, T the cells' window or 1 → shape of one output cell | The activations are multiplied into `N = Π n_k` joint memberships `mu`, row-major (cell `(i1, i2)` is `i1*n2 + i2`), and a `_CellWeight` layer (`<name>_weighted`) weighs the cells with them: a 1-sample membership weighs every sample of a window. Activations with a sequence raise. Computes `Σ_i output_function_i(mu_i * input_function_i([x...]))`. Each function is: `None` (no function: one input weighted as it is / the weighted cells only summed); a weightless elementwise layer instance (`Sin()`, `Tanh()`, `ReLU()`, ...), applied once; any other `Layer` instance, applied to every cell with the same weights; or a callable, which is a factory `f((i1, i2, ...)) -> layer` called once per cell. With `vectorized=True` a callable or a layer (other than a weightless elementwise one) is instead called once on all cells and must return `(*cell, N)` (`(N,)` for scalar cells), e.g. `Fir(features=N)`: its N channels are the N cells. Functions receive a **list** of streams; all cells must have the same shape. Lists of functions are not accepted. |
| `EquationLearner(functions: list, *, linear_in: Linear \| None = None, linear_out: Linear \| None = None, threshold: float \| None = None, name=None)` called on `stream` or `[streams]` | `(*S, T, d)` → `(*S, T, n_functions)`, or `linear_out`'s output | `functions` items can be a name (`identity sin cos tan asin acos atan sinh cosh asinh acosh atanh exp log log10 log2 sqrt square abs sign floor ceil round relu leaky_relu elu prelu sigmoid tanh swish gelu softplus gaussian triangular rectangular`, and of two arguments `add subtract multiply divide power mod maximum minimum atan2`; the bumps are 1 at 0, of width 1; `log`/`sqrt` give NaN on negative arguments), a Layer class or instance, a callable over streams (arity inferred), or `(callable, arity)`. `linear_in` projects to Σarity arguments; its `features` must equal that sum. Inputs must have dim rank 1 (several inputs are concatenated). Internally it is a composed `Modely`. `threshold` (≥ 0, `None` = off) drops every kernel/bias coefficient of both projections with magnitude below it from what the model computes; the Parameters keep their values and still train with the gradient they would have if kept, so a dropped one counts again once it grows past the threshold. `learner.threshold = t` can be set at any time, on a built model too: it computes and trains with `t` from then on, no rebuild, and is saved with the model. Recommended: train without, then set it and fine-tune at a lower `lr`. `learner.plot(precision=4, ax=None)` draws the learned equation (as LaTeX, matplotlib mathtext, on `ax` or a new figure) and returns it as a sympy `Eq` (`y = ...`, a list of `y_k = ...` for several outputs, or of `f_j = ...` without `linear_out`), with the current coefficients less the dropped ones, expanded and rounded to `precision` significant digits; variables are the streams of the first call, named as they are now, `name_i` per feature of a vector; one variable per stream object (the same stream twice is one), a name another variable or a left side already has taking `_2`: two streams named `p` are `p` and `p_2`, an input named `y` keeps it and the left side reads `y_2` [verified]; raises `RuntimeError` before the model is built. |
| `BatchNorm(axis=None, momentum=0.99, epsilon=1e-3, center=True, scale=True, name=None)` | unchanged | Per-feature statistics, along the stream's first dim axis by default [verified]. An explicit `axis` is a raw tensor axis (batch 0, then the sequence, the window, the dims last). Uses the inference branch in `validate` and inference. Its scale and offset are `Parameter`s, `"<name>_gamma"` (ones, left out with `scale=False`) and `"<name>_beta"` (zeros, left out with `center=False`), listed in `model.parameters` and frozen by `freeze()` [verified]; the moving mean and variance are statistics the layer holds, which training keeps updating, frozen Parameters or not. |
| `Parameter(...)` | – | See §5. |

### 6.2 Fuzzy and lookup (no weights)
| Signature | in → out | Notes |
|---|---|---|
| `Fuzzify(centers, function, bounds=False, normalize=False, name=None)` called on a scalar stream | `(*S, T, 1)` → `(*S, T, n)` | One layer: its Keras layer (`FuzzifyImpl`) computes the bounds, every membership (the placed ones in one vectorized operation over all centers) and the normalization at once; its preds are `[x, *center streams, *Parameters of its function layers]`. `function` is required. `centers` are numbers (fixed, sorted), or move with the model: one stream of dim `(n,)` with one sample, `T=1`, such as a `Parameter` vector (trained) or a computed stream such as `Fir(features=n)` (every sample its own centers); or a list of scalar streams `(1,)` and numbers (kept fixed). Moving centers are not sorted, used in the order given (give them ascending); with a sequence they have the signal's. A matrix, a window longer than 1 or a non-scalar list item raises `ValueError`. `function` is one function for every center or a list of one per center (paired before the centers are sorted). A membership class `Triangular` / `Rectangular` / `Gaussian` (or its name as a string) is placed on each center and sized by its neighbors as computed: moving centers take their sets with them, widths included, and the gradient reaches them through both (a step, `Rectangular`, gives none). Triangles reach the neighboring centers (lopsided for uneven centers) and sum to 1 inside the center range, rectangles reach halfway to the neighboring centers, half-open, so exactly one holds every value between the centers, Gaussians have sigma = (left gap + right gap) / 6; the outer sets reuse the one gap they have, a lone center gets 1 on both sides; a gap at 0 or below (centers that meet or cross) is held at 1e-7, no NaN. Any other nnodely layer class (made anew per center, named `<name>_<Class>_<index>`) or instance (shared), `Triangular(radius=P)` among them, is applied to `x - center` inside the Fuzzify's Keras layer, the Parameters it reads becoming preds of the Fuzzify: `function=Sin` gives `sin(x - c)`. The memberships are put side by side as the functions give them: the output dim is the sum of their dims (`Linear(features=2)` gives 2 per center), its window theirs (a `Fir` on a window gives `T=1`); results that cannot be put side by side raise `ValueError`. So is a custom function, a `keras.layers.Layer` subclass (made anew per center) or instance (shared), wrapped in a `KerasFunction` so the model saves, loads and exports; its class is registered with Keras for this session; in another, define it (with `@keras.saving.register_keras_serializable()`) before loading. Its `call` reads one argument, `x - c`: a `call` needing more (those with a default, such as `training=None`, aside) raises `TypeError`, and so does calling a Fuzzify on more than one stream. Keras weights of a custom function are not Parameters: one Keras instance with weights shared between a Fuzzify and another layer does not load back. `bounds`: `False` (default) reads the signal as it is; `True` holds it between the lowest and the highest center (moving centers as computed, per sample), so a value beyond the centers is in the outer set instead of in none (triangles/rectangles all 0); `(left, right)` holds it between two numbers, `left <= right`; anything else raises `ValueError`. `normalize=False` (default) keeps the values of the functions; `normalize=True` divides each sample's memberships by their sum along the centers axis (per time step, per sequence step), so they add up to 1; an all-zero row stays 0, no NaN. It is meant for memberships that are not negative, not for values that can be (`Sin`, `Identity`, custom functions, `x - c`). A repeated call applies the same layers. `plot(x_range=None, points=401, ax=None)` draws the memberships with matplotlib as the layer computes them now (Parameters at their current values, the trained ones after training) over the centers and the outer gap beyond each end, on `ax` or a new figure, and returns the axes; it works on a Fuzzify not applied yet and on the stream it gives; centers computed from the inputs raise `ValueError`. |
| `KerasFunction(function, name=None)` called on `stream` or `[streams]` | shape read off the Keras layer's result | A custom function: `function` is a `keras.layers.Layer` subclass (made here, no arguments) or instance (its weights shared wherever it is used). The streams, laid out `(batch, *seq, tw, *dim)` (features on the last axis), are passed to `call` as separate arguments: `call(self, x, y)` takes two. Saves, loads and exports (the class is registered with Keras for this session; in another, define it with `@keras.saving.register_keras_serializable()` before loading). Its weights are Keras weights, trained with the model but not `Parameter`s: `model.freeze()` / `model.parameters` do not reach them: set the layer's `trainable`. `build(keep_weights=False)` initializes them again from a copy of the layer made from its config [verified]. |
| `Triangular(radius=1.0, name=None)` | unchanged | 1 at 0, linear down to 0 at `radius` from it, 0 beyond; the signal is shifted to center it, `Triangular(radius=r)([x - c])`. `radius` is a number `>= 0`, a `(left, right)` pair, or a `Parameter` of dim `(1,)` or `(2,)` without tw, a pred of the layer, trained with the model; anything else raises `ValueError`. A width at 0 or below is held at 1e-7: the set collapses, no NaN. Elementwise on any stream. |
| `Rectangular(radius=1.0, name=None)` | unchanged | 1 on `[-left, right)`, 0 elsewhere; `radius` as `Triangular`'s. A step has no gradient: a Parameter read by rectangles alone does not train (TF and torch warn "Gradients do not exist"), one read elsewhere too trains there, and the rectangles follow it [verified]. |
| `Gaussian(sigma=1.0, name=None)` | unchanged | `exp(-(x / sigma)^2 / 2)`; `sigma` a number `> 0` or a `Parameter` of dim `(1,)` without tw, held at 1e-7 if trained to 0 or below. |
| `Interpolation(x_points, y_points, mode="linear", name=None)` | elementwise | `mode` is `"linear"` (piecewise) or `"polynomial"` (the unique global polynomial). Queries are clamped to `[x_min, x_max]`. Not trainable. |

### 6.3 Activations (elementwise, no weights except PReLU's slopes)
`ReLU(max_value=None, negative_slope=0.0, threshold=0.0)`, `LeakyReLU(negative_slope=0.3)`, `ELU(alpha=1.0)`, `PReLU(shared_axes=None)` (trainable: one slope per feature, shared along the window and every sequence axis, a dynamic one included [verified]; the slopes are a `Parameter`, `"<name>_alpha"`, starting at 0 and laid out as Keras lays them out, a sample with the shared axes of size 1 [verified]; `shared_axes` counts raw tensor axes: batch 0, the sequence `1 … seq_rank`, the window, dims last), `Sigmoid()`, `Tanh()`, `Swish()`, `GELU(approximate=True)`, `Softplus()`, `Softmax(axis=None)` (the whole sample; `axis=-1` for the features, a raw tensor axis, §1.15). All accept `name=`. Called on a list of streams, an activation (or a math or trigonometric layer, `Clamp`, a membership function) is applied to each and returns a list, `Sin([a, b])` → `[sin(a), sin(b)]`; one with settings applied before it is configured, `ReLU(x)`, raises `TypeError`.

### 6.4 Math (elementwise)
`Sin Cos Tan Asin Acos Atan Sinh Cosh Asinh Acosh Atanh Exp Log Log10 Log2 Sqrt Square Abs Floor Ceil Round Deg2Rad Rad2Deg Sign Negative` take no arguments except `name=` (`Round` rounds a half to even). Neither does `Atan2`, called on `[y, x]`: `atan2(y, x)`, the angle of the point `(x, y)` in `[-pi, pi]`, with its quadrant; `y` and `x` broadcast as the arithmetic operators do (§3), e.g. a `Constant` against a sequence. `Maximum([a, b, ...])` / `Minimum([a, b, ...])`: elementwise, two or more streams broadcast the same way, so a bound can be a trainable `Parameter` (one stream raises: reducing one stream is `Max` / `Min`). `Clamp(min=None, max=None)`: fixed number bounds, a `None` bound is unbounded. `Sum(axis=None)` sums the dim axes and keeps them with length 1 (`axis=None` sums all dim axes, an int picks one); `Mean`, `Max`, `Min` and `Norm` (Euclidean, gradient 0 at the zero vector) take the same `axis`. `Cross(axis=-1)([a, b])`: the cross product along a dim axis of length 3 in both, broadcast along window and sequence (e.g. a `Parameter` `omega` against a window `r`). `Floor`, `Ceil`, `Round` and `Sign` have zero gradient.

### 6.5 Axis manipulation
| Signature | Effect |
|---|---|
| `Select(idx, axis=0, keep_dim=False)` | Picks one index on a dim axis, **the axis dropped**: `D=(4, 3)` → `D=(3,)`; `keep_dim=True` keeps it with length 1, `D=(1, 3)`. A stream always has a dim, so a vector gives `D=(1,)` either way. Negative idx allowed; an index out of range raises. |
| `Range(start, end, axis=0)` | Slice `[start, end)` on a dim axis. |
| `Concatenate(axis=0)([a, b, ...])` | Concatenates along a dim axis. The inputs must have the same sequence and window; a single sample (`T=1`) or a value without a window (a Parameter, a number) is repeated along those of the others; a stream without a window read from data does not join one with a window [verified]. |
| `Reshape(dim)` | The values of each sample in other dim axes, row by row; one size may be `-1`: `D=(2, 3)` → `Reshape((3, 2))`. No transpose. |
| `Flatten()` | `Reshape(-1)`: `D=(2, 3)` → `D=(6,)`. |
| `Transpose(axes=None)`, `x.T` | Swaps the last two dim axes, or orders them all as `axes`. A vector has none to swap and raises: `v @ A` and `A @ v` need no transpose. |
| `MatMul()([a, b])`, `a @ b` | The matrix product of the dim axes, as `numpy.matmul`; two vectors give `D=(1,)`. |
| `TimeSelect(idx, keep_tw=True)` | One sample of the window, **kept with length 1** (`-1` = newest sample): `T=5` → `T=1`. `keep_tw=False` drops the window, `T=None`, so the sample applies to every sample of a window it is combined with. Negative idx counts from the end. |
| `TimeRange(start, end)` | Slice `[start, end)` of the window, kept; `None` leaves a bound open, negative bounds count from the end. |
| `TimeConcatenate()([a, b, ...])` | Joins along the window: `T=2` + `T=3` → `T=5`; the sequence and dim must match. |
| `TimeReverse()` | Reverses the samples of the window, newest first. |
| `SeqSelect(idx, axis=0)` | One step of a sequence axis, **the axis removed**: `S=(5,), T=1` → `S=(), T=1`. Negative idx counts from the end of the data, also on a dynamic axis, so `SeqSelect(-1)` is the last step of the outermost rollout, of any length. |
| `SeqRange(start, end, axis=0)` | Slice `[start, end)` of a sequence axis; **removed when the range is one step long**. `None` leaves a bound open. On a dynamic axis a negative bound or an open end gives a dynamic axis. |
| `SeqConcatenate(axis=0)([a, b, ...])` | Joins along an existing sequence axis; the dim, the window and the other sequence axes must match. A dynamic input makes the axis dynamic. |
| `SeqStack(axis=0)([a, b, ...])` | Stacks equal-shape streams into a new sequence axis: 4 × `S=(), T=1` → `S=(4,), T=1`. `axis` is the new axis's position among the result's sequence axes: `0` the new outermost, `-1` the new innermost. To join samples into a window use `TimeConcatenate`: 3 × `S=(), T=1` → `S=(), T=3`. |
| `SeqReverse(axis=0)` | Reverses the steps of a sequence axis. |

The `Time*` layers act on the window, `T`, of which a stream has one: they take no `axis` and keep it, but for `TimeSelect(keep_tw=False)`, which drops it. The `Seq*` layers act on a sequence axis, their `axis` counted **outermost first**: `0`, the default, is the rollout of the outermost (last applied) `Loop`. On `s` with `S=(3, 5), T=1` [verified]: `SeqSelect(-1)` → `S=(5,), T=1`, `SeqSelect(0, axis=1)` → `S=(3,), T=1`, `SeqRange(1, 3)` → `S=(2, 5), T=1`, `SeqRange(1, 3, axis=1)` → `S=(3, 2), T=1`, `SeqRange(1, 2)` → `S=(5,), T=1`, `SeqStack()([s, s])` → `S=(2, 3, 5), T=1`, `SeqStack(axis=-1)([s, s])` → `S=(3, 5, 2), T=1`, `SeqConcatenate()([s, s])` → `S=(6, 5), T=1`, `TimeConcatenate()([s, s])` → `S=(3, 5), T=2`. A selected sample, `T=1`, does not broadcast along a longer window: `w - TimeSelect(-1)(w)` raises; without its window it does: `w - TimeSelect(-1, keep_tw=False)(w)` subtracts the newest sample from each. `SeqSelect(-1)` on a collected trajectory gives a stream that a `Loop` can feed back into an input without that sequence axis. There is no layer that reshapes or transposes. Write a custom layer (§16) if one is needed.

### 6.6 Rotations and rigid transforms
On the last dim axes: a stack `(k, ...)`, the window and the sequence are kept. No weights: feed them a `Parameter` to train one. Angles in radians.
| Signature | Effect |
|---|---|
| `EulerToRot(axes="xyz")` / `RotToEuler(axes="xyz")` | `(n,)` angles → `(3, 3)`, and back to `(3,)`. `axes` as in SciPy: lower case fixed axes, upper case those of the body, never mixed. `"xyz"` is roll, pitch, yaw, `Rz(yaw) Ry(pitch) Rx(roll)`. `EulerToRot("z")` takes one angle, `D=(1,)`; `RotToEuler` always three axes. At pitch ±90° the angles still give `R` back, but their gradient is not finite: train on `R` or on `RotToQuat`. |
| `QuatToRot()` / `RotToQuat()` | `(4,)` ↔ `(3, 3)`. The order is always **`w, x, y, z`**; reorder ROS/SciPy data with `Concatenate()([Select(3)(q), Range(0, 3)(q)])`. `QuatToRot` divides by the norm, so a trained quaternion needs no constraint (start from `[1, 0, 0, 0]`, never zeros); `RotToQuat` gives norm 1 and `w >= 0`. |
| `RotVecToRot()` | `(3,)` axis times angle → `(3, 3)`; gradient finite at zero. |
| `Skew()` | `(3,)` → `(3, 3)`, `Skew()(a) @ b` = `a × b`. |
| `RpToTrans()([R, p])` / `TransToRp()(T)` | `(3, 3)`, `(3,)` → `(4, 4)`; `R, p = TransToRp()(T)` returns two streams (`name="T"` names them `T_R`, `T_p`). |
| `TransInv()` | The inverse of a rigid `(4, 4)`; that of a rotation is `R.T`. |
| `Adjoint()` | `(4, 4)` pose of b in a → `(6, 6)`: `V_a = Ad @ V_b`, `F_b = Ad.T @ F_a`, linear part first. |

Compose with `@`: `T1 @ T2`, `R @ v`, `R.T @ v`.

### 6.7 Calculus and recurrence
See §10 (`Modely.loop` and `Input.feedback`, `Buffer`, `Loop`) and §11 (`Gradient`, `DerivativeStep`, `Derivative`, `IntegrateStep`, `Integrate`).

---

## 7. Modely API

`Modely(name: str, inputs: list[Input], outputs: list[Output])`
- `inputs` lists every Input the model reads: one its outputs read, one it gives a model it calls, and one a layer starts from (`Integrate(init=x0)`, `Derivative`, `Buffer`). One read without being listed raises `ValueError` when the model is declared ("which are not among its inputs: declare them there") [verified]. A fed-back Input is listed too (§10). Only hidden states (`x.feedback(stream, hidden=True)`, which cannot be listed, rule 25) and Inputs used only by objectives, such as targets, are not listed; targets are discovered at build. One listed that the outputs do not read, in one step or through the streams the model feeds back, raises `ValueError` when the model is declared ("which its outputs do not read"); a target listed among `inputs` raises too. After build, `print(model.inputs)` says in its `flags` column how each Input is fed: `required` (a declared input, inference reads it), `optional` (declared, zeros where left out), `target` (training and validation only) or `hidden` (the model's own memory, not in the data).
- `outputs` is a list of `Output` nodes.
- Both lists are copied: changing them afterwards, e.g. reusing one for another model, does not change the model [verified].

| Method | Purpose |
|---|---|
| `minimize(name, source, target=None, loss="mse", gain=1.0)` | Registers an objective (§8). Call before build. A model trains only on its own: the minimizers of the models it calls (blocks, Loop bodies) are ignored, each trained by the `train()` of its own model [verified]. |
| `minimizers[name].remove()` | Removes an objective, picked by name or by its index in `minimizers` (an unknown name raises `KeyError`, as in every table; a row set after its removal raises `ValueError`). |
| `parameters` (property) | Every `Parameter` the model computes with (relations, layer weights, called models, Loop bodies), in graph order: a tuple of the Parameter objects, picked by name (`model.parameters["Fir1_kernel"]`, a missing name raises `KeyError`, one several Parameters carry `ValueError` listing them with their index) or by index, the `idx` column of the table (`model.parameters[2]`, rule 9); `print(model.parameters)` shows a table of parameter (its name), seq, tw (`-` for none), dim, number of values and trainable, and a last `total` row with the values of all the Parameters and of the trainable ones: when the models it calls have Parameters, a `model` column tells whose each is and the rows of each model stand together between rules, a Parameter with the first model whose graph reaches it (a Parameter the model shares with a block is listed under the model; those of a `model.loop()` rollout are under its step, the model of the same name it rolls out, as `models` lists it) [verified]. Before or after build. A Parameter's current value is `.value` (a NumPy array; before build the value it was declared with), its Keras variable `.param`. A loaded model composed into a new one keeps its trained weights when the new one is built; only the new layers are initialized [verified]. |
| `inputs` (property) | Every Input the model reads (those it declares, those only an objective reads, and its hidden states, read as their `init`, inside the models it calls too) and every Input fed back in the step of a `Loop` it rolls out, as a `model.loop()` rollout does, as a tuple of the Input objects (the graph's own, which an outer model can declare and give a loaded block), also picked by name, `model.inputs["x"]` (rule 9); one row per Input object, so two of one name, renamed alike, are two rows (the model refuses them when built). `print(model.inputs)` shows a table of input (its name), seq, tw, dim, flags (`required`, `optional`, `target`, or `hidden` for a hidden state or a state of a Loop it rolls out) and update: `<- 'x'`, read from data at every step; `y0₀ = 'y0'`, read only as the initial value of a state; `<- w, s₀ = ...`, a state, with the stream it is fed back with and its initial value (`'name'` the data of an Input, its first step in a rollout, `or 0` when optional; a stream; a number; `0` without one). The one-step model shows the states as a rollout would. The seq is the Input's own: an outer Input of a rollout, one of `model.loop()` too, carries the horizon, `(dyn,)`; a state is read inside the step. A state of a `model.loop()` rollout is shown on the row of the Input it starts from (by object, so also after that Input is renamed, and in the loaded copy). A Loop over a step and `step.loop()` print the same rows [verified]. |
| `outputs` (property) | The outputs the model was declared with, in that order, as a tuple of the Output objects (`model.outputs[0]`, or by name `model.outputs["y"]`). `print(model.outputs)` shows a table of output (its name), seq, tw, dim, update, `-> s`, the Inputs a loop feeds the stream of the output back into (as `inputs` shows them with `<- w`), and the minimizers that read it, as `name (source)` or `name (target)` [verified]. |
| `minimizers` (property) | The minimizers of the model, those its `train()` minimizes, not those of the models it calls: a tuple of `Minimizer` objects, one per minimizer, with `name`, `source`, `target`, `loss`, `gain` and `model`, the Modely. Picked by name too, `model.minimizers["fit"]` (`KeyError` for none), and each read by its attributes (`m.source`; `m["source"]` raises `TypeError`). Setting `name`, `gain` or `loss` of one (`model.minimizers[0].gain = 0.1`) changes it in the model, checked as `minimize` checks it (a name another minimizer has raises), from the next `train()` without a new build. `model.minimizers["fit"].remove()` removes one, `model.minimizers.clear()` all; every table is a tuple, which does not change (compare it to a list as `list(model.parameters) == [...]`). Any other attribute raises `TypeError` rather than being lost (change what it compares with `minimize`) [verified]. `print(model.minimizers)` shows a table of minimizer (its name), source, target (the number for a numeric target), loss and gain [verified]. A minimizer prints on one line with the same fields, `Minimizer(name='fit', source='y', target='target', loss='mean_squared_error', gain=1.0, model='net')`: the objects by name, while its attributes give the objects. |
| Printed tables | The model itself (`print(model)`), `inputs`, `outputs`, `models`, `parameters`, `minimizers` and the loss table `train()` prints print (`print(...)`, or as the last expression of a notebook cell) as boxed tables: the table alone, no title or notes. Its first column, `idx`, is the index of each row, the position that picks it (`model.inputs[1]`); then comes one named after what it lists (`input`, `output`, `model`, `parameter`, `minimizer`); only `parameters` has a `total` row. They print in the nnodely colours when the standard output is a terminal or a notebook at the time the table is turned into text (`str()`, `print`, a cell's display), plain otherwise. `NO_COLOR` prints them plain (set it to write a table to a file or a log from a terminal session), and `FORCE_COLOR` colours them anyway. The colours never change the text: without its escape codes a coloured table is the plain one [verified]. **One rule for every structure**: a row of a printed table has the fields of the printed object it stands for. An object's `repr` is one line, `Class(field=value, ...)`, the same as `str` (declared streams `Input`/`Output`/`Parameter`/`Constant` print their class; a stream a call returns (of a layer, an operator, a model, a Loop) prints `Stream(name=..., shape=...)`; a layer as an object prints `Fir(name=..., kernel=<its Parameter, or initializer before the first call>, bias=..., shape=<of its last call or None>)`). A table's `repr` is the mapping `Inputs(\n  [0] 'x': Input(...),\n)`, `Inputs()` when empty; tables also have `keys()`, `values()`, `items()` returning lists and `in` by name or object. `Modely`, `DataLoader` and `Signal` have a one-line `repr` and a table as `str`. |
| `freeze(names=None)` / `unfreeze(names=None)` → self | Freezes or releases every `Parameter` the model computes with: its relations, the weights of its layers, the models it calls and the bodies of its Loops. `names`, a name or a list of names (rule 9), picks some: a Parameter by its name (as `model.parameters` lists it, e.g. `"Fir1_kernel"`), a model the graph reaches (a called block, a Loop body, the model of a `LocalModel`) by its name, for all its Parameters (a block's name reaches the blocks it calls) [verified]. Every name is checked first: one that matches nothing raises `ValueError` listing the Parameters and models, and nothing changes, nor is the warning of an ambiguous name given; a name several Parameters or models carry raises `ValueError` listing them (`(parameters[i])`, `(models[j])`), and nothing changes: freeze one by itself, `model.parameters[i].freeze()`, or rename one; a key that is not a string raises `TypeError`. Before or after build. The Keras weights of a `KerasFunction` are not Parameters and are not frozen: set `trainable` on its Keras layer; nor are the moving statistics of a `BatchNorm`, which training keeps updating. |
| `build(keep_weights=True)` → self | Creates the Keras models (private) and the weights. Can be called again (after a new `minimize`); the weights the graph holds are kept, a block's built before included. `keep_weights=False` gives every weight the model computes with its initial value again, in place: Parameters (their declared value, or a new draw; frozen ones too, still frozen), the blocks it calls, its Loop bodies, the Keras weights of a `KerasFunction` and the statistics of a `BatchNorm`; a model sharing them sees the new values [verified]. A build that raises leaves the model as it was [verified]. |
| `model(inputs)` on arrays | Inference. Takes `{input name or Input: array (batch, *seq, tw, *dim)}`, the batch axis always included (§1.24), or a list of one array per declared input in the order of `inputs`. Reads the Inputs its outputs read, ignores other keys, and raises `ValueError` when one is missing. Returns `{output_name: value}` for the declared outputs, float32: NumPy arrays when every input is a NumPy array, backend tensors when one input is a tensor (op by op, gradient kept). NumPy inputs run as `model.jit_compile` says, as `train` does; tensors run op by op, and with `jit_compile=True` raise `ValueError`. A compiled call traces on the first call of each shape [verified]. |
| `model(inputs)` on streams | Composition, in the same two forms: `{input name or Input: stream}` or a list of one stream per declared input, in order; every declared input needs one. Returns the outputs as streams of an outer graph (§12). Streams and arrays in one call raise `TypeError`. |
| `train(train_data, val_data=None, epochs=10, batch_size=1, optimizer=None, early_stopping=None, lr=1e-3, shuffle=True, optimizer_kwargs=None, verbose=True)` → `TrainResult` | The losses of every epoch (§8). The step runs as `model.jit_compile` says. |
| `validate(val_data, verbose=False)` → `ValidationResult` | Metrics (§13); `verbose=True` prints the table. Figures: `result.plot(out_dir=None, show=False, history=None)`. |
| `flatten()` → Modely | Inlines every block (a model called on streams), one copy per call; the flat model keeps the fed-back Inputs. Loop bodies are not inlined, objectives are not carried over, and declared Inputs no output reads are dropped. Flattened after `build()` it shares the original's weights (training one trains the other); before `build()` it draws its own. |
| `export_html(out_dir, filename=None, *, physics=True)` | Interactive vis-network graph, one page per sub-model (per call: a block called twice is two nodes and two pages; nodes are told apart by object, the page ids being its own (`n0`, `n1`, ...), and each is labelled with its own name, never changed, so two nodes of one name both read `name`; a state of a `model.loop()` rollout and the rollout Input made of it are one node, renamed or not) [verified], plus `<name>__flattened.html` with every sub-model spliced in, each body in a shaded region. Nodes are cards (name, then what it is) coloured by role: Input green, State (fed-back input) teal, Output rose, Body input/output tinted, Operation white, Parameter amber, Constant slate, Sub-model indigo, Loss/Target violet; a body input or output bound to the parent page has a dashed border (port). Arrows: data flow grey with its shape, port binding dashed indigo, feedback teal, loss violet. The legend under the graph and the panel highlight a role, a search, or what a node depends on / feeds; double-click a sub-model to open its page. Layout left to right (default) or force (`physics` simulates it, then freezes). |
| `save(path, weights=True)` (`False`: graph only; `"all"`: every block's own weights too), `Modely.load(path, weights=True)` | nnodely format: a folder with `model.json` and `model.weights.h5`, every called model and Loop body in a sub-folder of its own, saved the same way (§1.14). A file loads only in the format version it was saved in: one of another version, those of nnodely 2.0 included, raises `ValueError` [verified]. |
| `export_keras(path, filename=None)`, `Modely.import_keras(filename)` → `keras.Model` | Writes `path/<filename or model name>.keras`: a stand-alone copy for inference. A weight read from several Keras graphs (a body in two Loops, a Parameter inside and outside a body, a block also in a Loop, the sub-graphs of `Gradient`) is written once per graph with the same value, since Keras cannot rebuild a layer two graphs call: the imported model gives the same outputs, but further Keras training would untie the copies: use `save`/`load` for that [verified]. The imported object is a plain Keras model; call it with batched float32 dicts. |
| `export_onnx(path, filename=None, *, batch_size=1, seq=None, opset_version=None, verbose=False)` | Writes `path/<filename or model name>.onnx` with **every axis fixed**: the batch is `batch_size` (1 by default; `n` for MPPI candidates, filter particles, several agents), every sequence its declared length, a dynamic one (`seq=-1`, a `model.loop()` without `seq`) `seq` long, else `ValueError` ("give its length") [verified]. ONNX Runtime refuses another batch or length ("invalid dimensions"). `opset_version` sets the ONNX opset the file declares, for an older runtime; `None` takes the exporter's default (15 tf2onnx, 20 torch, 23 jax2onnx); tf2onnx stops at 18, and torch writes 18 when asked for less than 15 [verified]. Every backend; a missing converter (nnodely installed without its backend extra) raises `ImportError` naming the extra. A file with an operator ONNX does not define (a TensorFlow gradient tf2onnx cannot convert) is deleted and `NotImplementedError` names the operators (§13). |
| `Modely.run_onnx(filename, inputs, *, return_dict=False)` | Runs an exported ONNX file with onnxruntime. |

Properties: `built`, `inputs`, `outputs`, `minimizers` (a tuple of `Minimizer` objects, §7), `jit_compile` (settable, not saved: `"auto"` by default lets Keras decide, JAX compiling with XLA, TensorFlow tracing a graph with XLA only on a GPU, PyTorch running eagerly; `True` compiles with XLA, `torch.compile` on PyTorch; `False` runs op by op on every backend; anything else raises `ValueError`; `train` and calls on NumPy arrays both read it [verified]). The Keras models a build makes, and the Inputs each reads, are private (`_keras_model`, `_keras_inference_model`, `_train_inputs`, `_inference_inputs`). The Inputs the data may leave out, reading zeros (the fed-back Inputs a `model.loop()` rollout lists), are marked `optional` in the `flags` column of `print(model.inputs)`. `print(model)` prints a table headed `model | <name>` (`<name> (built)` once built), with a row each for the names of every Input it reads (as `inputs` lists them, an undeclared target included), of its outputs, the number of its Parameters and the names of its minimizers, `-` for none [verified]. `repr(model)` is one line: `Modely(name='net', inputs=[...], outputs=[...], parameters=5, built=True)`.

---

## 8. Objectives and training

`minimize(name, source, target=None, loss="mse", gain=1.0)`
- `source`: an `Output` (preferred), any stream, or the name of a stream of the model (a name several carry raises, listing them: pass the stream itself; rule 9).
- `target` follows §1.5. Common forms:
  - `TimeSelect(-1)(y)` with `y = Input("y", tw=(n, 1))`: one-step-ahead prediction of an input that is also read by the model (through `TimeRange(0, n)(y)`).
  - `Input("y_meas", tw=1)`: a separate measured column.
  - `Input("s_target", dim=2, seq=H, tw=1)`: a trajectory target for `Loop` (the shapes must match the source).
  - `Sin()(y)`: a target computed from the data.
  - `None`: residual.
- `loss`: any Keras loss (a name such as `"mse"`, `"mae"`, `"huber"`, `"log_cosh"`), a `keras.losses.Loss` instance, a serialized config, or a callable `loss(y_true, y_pred)`.
- `gain`: the weight of the objective in the total loss, `Σ gain_i · loss_i`. Its logged and validated loss stays unweighted. An array weighs each value: it broadcasts to a sample of the source, `(*seq, tw, *dim)` (a gain per step of a window of 5 is `(5, 1)`, not `(5,)`), and the weighted loss is `mean(gain * loss of each value)`. Along the last axis it can change only with `mse`, `mae`, `mape`, `msle`, `huber`, `log_cosh`, `hinge`, `squared_hinge`, `poisson` [verified].
- Shapes: a constant target (a number, a Constant) broadcasts to the source; a target read from data must have exactly the source's shape, or `train()` and `validate()` raise (e.g. a window of 3 against a one-sample source) [verified].

`train(...)`
- `optimizer`: a name (`sgd rmsprop adam adamw adagrad adadelta adamax adafactor nadam ftrl lion`; default `"adam"`), a config dict, or an instance. `lr` and `optimizer_kwargs` (e.g. `{"weight_decay": 1e-4, "global_clipnorm": 1.0}`) apply only to names; configure an instance yourself.
- `early_stopping`: the name of a logged quantity (`"loss"`, `"loss_<minimizer name>"`, or their `val_` versions with `val_data`), made into a `keras.callbacks.EarlyStopping` with its defaults; a dict of `EarlyStopping` arguments, the quantity as `monitor`; or any callback that sets `self.model.stop_training = True`. Typical: `early_stopping={"monitor": "val_loss", "patience": 10, "restore_best_weights": True}`. Monitoring a quantity that is not logged raises `ValueError`; the mode defaults to `"min"` (every logged quantity is a loss).
- `verbose=True` (default): a loss table drawn as the printed tables are, a row per sampled epoch (at most 20, the last always) and the training time as its last row; `verbose=False` prints nothing; anything else raises `TypeError`.
- Returns a `TrainResult`, read by its attributes (`r[...]` raises `TypeError` naming where the data is): `model`, `samples`, `epochs` (those run), `minimizers` (a snapshot `{name: {source, target, loss, gain}}`), `losses`: an array per epoch under the Keras keys, `loss` (the total) and `loss_<minimizer name>` for each objective, plus their `val_` versions with `val_data` (one objective named `one` gives `['loss', 'loss_one', 'val_loss', 'val_loss_one']`); `dict(r.losses)` is the Keras history. `print(r)` is a table, a row per minimizer with its last losses and the total; `repr(r)` lists the fields and the keys of each dict. Every dict of a result is a plain `dict`. The model does not keep it. Every logged loss is the mean over the dataset's samples, batches weighed by their size (a short last batch counts for its samples only) [verified].
- Each `train` call continues from the current weights.
- Padded rollout steps (`seq_length="full"`) are masked automatically, along the outermost sequence axis (tensor axis 1).
- To freeze a composed block, call `block.freeze()` before training the outer model, or `model.freeze("block_name")` from the outer model; `unfreeze` releases it. `p.freeze()` freezes one Parameter, `model.freeze(["k", "g"])` the Parameters of those names.

Reproducibility: call `set_seed(int)` before creating layers and data. It seeds Python, NumPy and the backend, and sets `NNODELY_SEED` so child processes inherit it; two runs with the same seed give identical results on each backend. `get_seed()` returns the current seed.

---

## 9. DataLoader

`DataLoader(model, source, format=None, csv_glob="*.csv", delimiter=",", header="infer", dtype=np.float32, seq_length=None, step=1, on_short="error", windowed=False)`. The model must be built.

**Sources**
- A dict `{input_name: array (T,) or (T, *dim)}`, or flat `(T, prod(dim))` in row-major order; another layout of as many values raises `ValueError` rather than being reordered (axes of size 1 aside). Keys are the model's Inputs or their names, including target-only inputs, resolved as calling the model resolves them: a name several Inputs carry, or an Input of another model, raises; a key naming no input is ignored [verified]. `format` is ignored for dicts.
- A `pd.DataFrame`, a `.csv` path, or a folder of CSVs matching `csv_glob`. CSV files are read with `pd.read_csv(sep=delimiter, header=header)`. `format={"input" or Input: "col" | int_index | ["c1","c2",...]}` maps inputs to columns, its keys resolved as a dict source's; a list is used for `dim>1`. Unmapped columns are ignored, and an input not listed in `format` is looked up by its own name. n/a cells are kept as NaN, with a warning.
- A list of dicts or DataFrames, or a folder with several files: several **simulations**. Windows never cross simulations, and lengths may differ.
- `windowed=True`: a dict (or list of dicts) of arrays or nested lists already laid out as the model's tensors, `{name: (N, *seq, tw, *dim)}`, used as given: no window is built, nothing aligned or dropped; the round trip `DataLoader(model, loader.as_dict(), windowed=True)` returns the same arrays [verified]. The last axis may be left out for `dim=1`. Dynamic lengths are read from the shape, so `seq_length` is not needed and an input may declare several, `seq=(-1, -1)` [verified]. The inputs whose outermost sequence axis is dynamic share one rollout; it may differ between simulations (padded, `loader.mask` of shape `(N, max_len)`, one row per sample), every other dynamic length must match [verified]. An optional input left out reads zeros over the shared rollout. DataFrames, CSV, `step>1` and `seq_length` raise. The flag is not inferred: a target `tw=(0, 1)` given as `(N, 1, 1)` is valid raw (shifted one sample ahead) and windowed (kept as given) [verified].
- An optional input (a fed-back Input the step of a `model.loop()` rollout declares, `optional` in the `flags` column of `model.inputs`) may be left out of a dict or a DataFrame: it reads zeros [verified]. The Inputs of a `model.loop()` rollout carry a dynamic horizon: pass `seq_length=H` or `"full"`.

**Windowing and alignment** [verified]
- Every input is aligned on a common current sample `t`. Within one simulation of length `T`:
  - `first = max_past - 1`, where `max_past` is the largest past over all inputs.
  - The number of samples is `T - max_future - first - max_seq_span`, where `max_seq_span = Σ(seq_len - 1)`. Sample i has current time `t_i = first + max_seq_span + i`.
  - `step=k` keeps every k-th sample.
- A sequence input, `Input("x", seq=L, tw=n)`, gives at sample i the L temporal windows ending at `t_i-L+1 … t_i`, shape `(L, n, *dim)`. **The last sequence element is aligned with the current sample of non-sequence inputs.** For example, `a` = 3 while `b` = [1,2,3] for `b = Input("b", seq=3, tw=1)`.
- An input with `tw=1` contributes its current sample, a window of one: `(N, 1, *dim)`; an input without a window the same sample without the tw axis: `(N, *dim)`.
- A too-short simulation raises. `on_short="skip"` drops it.
- Dynamic `seq=-1` needs `seq_length=int`, or `seq_length="full"` to get one sample per simulation over the whole length; `"full"` resolves only the **outermost** sequence axis (`seq=(3, -1)` raises). With `"full"`, simulations are padded along it (axis 1) by repeating the last step; `loader.mask` has shape `(n_sims, max_len)` and training masks the padded steps. `step>1` is not allowed with `"full"`.

**Access**: `len(loader)`, `loader[i]` → `{name: (*seq, tw, *dim)}` (no batch axis: add one with `v[None]` before calling the model), `iter(loader)`, `loader.as_dict()` → `{name: (N, *seq, tw, *dim)}` (e.g. `Input("c", dim=2, seq=3, tw=5)` gives `(N, 3, 5, 2)`, a `dim=2` input with `tw=1` `(N, 1, 2)`, without a window `(N, 2)` [verified]), `loader.get_samples(n, start=0, simulation=0)` → n consecutive samples of one simulation, batched like `as_dict()`, `loader.get_input(name)`, the loader's own arrays and views of them, no copy (`get_samples` copies); `loader.mask` is read only (writing raises `ValueError`) and cannot be reassigned, `repr(loader)` is one line, `DataLoader(model='net', samples=75, source='in-memory dict', inputs=[...])`; `print(loader)` (a table of input (its name), seq as the loader resolved it (`(H,)` for a `(dyn,)` the model declares), tw, dim and the shape of its array, under a row of the model's name, the number of samples and the source: `in-memory dict` (`, windowed`) or the number of files).

---

## 10. Recurrence: Loop, Modely.loop, Buffer

| Need | Use |
|---|---|
| A model declared one step at a time: states as Inputs fed back with their next value, coupled states, blocks with states of their own, every output a trajectory | `model.loop()` with `x.feedback(...)` (§10.2) |
| Simulation-error training over whole trajectories, returning every step; exogenous inputs change per step | `Loop` (recommended) |
| Several states integrated physically at each step | `Integrate(dt=dt, method=..., state=x)(rate)` per state, in `model.loop()` or the body of a `Loop` (§11.2b) |

### 10.1 `Loop(f, feedback=None, init=None, name=None, seq=None, collect=True)(inputs=None)`
- `f`: the body `Modely` (built automatically if needed). Its own objectives are ignored (§1.11).
- The states, the fed-back inputs, are **found in the graph of `f`**: every Input fed back with `x.feedback(...)`, inside the models it calls too (one per call), and the hidden state of `Integrate`, `Derivative` and `Buffer` [verified]. An update that is not an output of `f` is added to the body's outputs, `<input>_next`; an Input fed back that `f` does not declare is declared in the body. A model with none, and no `feedback`, raises ("has no fed-back Input").
- `feedback`: `{body_input: body_output}`, as objects or names, adds to the found ones: needed for a built or loaded model that feeds nothing back (`Loop(f=chunk, feedback={"x0": "last_x"})`), or to reuse one step with different feedbacks. Giving an Input the graph already feeds back with another stream raises ("fed back with one stream"); the same stream is accepted. The output dim must equal the input dim, and the output must have the input's sequence (an error mentions "the sequence must be the same"). Its window must be 1: with an input window of 1 the state is replaced, with a longer one the window is shifted, and after n steps it holds only predictions [verified]. The input window must read no future samples (`future == 0`: no `tw=(p, f)` with `f > 0`) [verified]. A fed-back input without a window takes an output without one, which replaces it.
- The seeds are configured with the loop, and the loop is bound by calling it on its exogenous inputs: `Loop(f, init={...})({...})`. `Loop(...)()` when there are none.
- `init`: `{state: stream | number}` seeding the states. A state missing from the dict starts at zero, or from the `init` of the layer that keeps it; a non-dict raises `TypeError`. A key that is an input of `f` but not fed back raises ("is not fed back: pass it among the inputs"); one that is not an input of `f`, such as an output or the hidden state of `Integrate`, raises ("is not an input of"): a hidden state starts from its layer's `init`. A state has **one** initial value: `init` for a state that has one already (the stream a call gives it) raises ("has one already") [verified].
  - A stream with **one more sequence axis** than the body input, the rollout as its outermost sequence axis (tensor axis 1), e.g. `Input("s0", dim=2, seq=H, tw=1)`, `S=(H,), T=1`, for body input `state = Input("state", dim=2, tw=1)`, `S=(), T=1`: step 0 reads its first step [verified].
  - A stream of the shape of the body input: used directly.
  - A number, or a value without a window: broadcast. A stream without a window read from data cannot seed a body input that has one.
  - For a feedback input with a window, seed it with that window along the rollout: `{x: x0}` with `x = Input("x", tw=3)` and `x0 = Input("x0", seq=H, tw=3)` [verified].
- `inputs`: `{body_input: outer_stream}` for exogenous signals, given in the call (`Loop(...)()` when there are none). Also a list, one stream per input of the loop (the inputs of `f` not fed back) in the order `f` declares them, `Loop(f=step)([u_seq, y0_outer])`, or the stream alone when there is one, `Loop(f=step)(u_seq)`; a list of another length raises ("called with a list it takes one stream for each"). A state passed here raises ("is fed back: give its initial value with init="). An Input of `f` that a layer's `init` reads, `Integrate(init=y0)`, is an input of the loop too: `Loop(f=step)({"u": u_seq, "y0": y0_outer})` starts the integral from `y0_outer` (its first step, with a rollout axis) [verified]. Every Input `f` reads, and nothing feeds back, is declared by `f`: `Modely` refuses one its outputs read (§7), and the Loop one only the stream of a feedback reads ("which nothing feeds back, without declaring them: list them among the inputs of"). The outer stream must match the body input's dim, and either have its sequence and window (held constant) or **one more sequence axis**, outermost (tensor axis 1, consumed one step per rollout step), e.g. `Input("F", seq=H, tw=1)` for body input `force = Input("force", tw=1)`. A stream of another sequence or window raises [verified].
- Body inputs that are neither fed back nor bound are held constant, and become inputs of the outer model under their own names. A body input its outputs never read, such as the target of the body's own objective, is not an input of the loop: neither fed nor required, and binding it raises ("is not an input the body model reads") [verified].
- Horizon: the outermost-sequence length of the exogenous rollout streams (of the `init` ones only when no input carries a rollout; an `init` is read at its first step only). Pass `seq=` (the number of steps) when the exogenous lengths differ, or when no stream carries a rollout [verified]. With rollout streams declared `seq=-1`, the rollout follows the length of the tensor given at call time (also in a TensorFlow ONNX export), so the Loop's `seq` is optional: without it the trajectory is declared with a dynamic rollout, `S=(dyn,)`.
- At least one source must derive from an `Input`, so that there is a batch axis.
- Timing: at step k (0-based) the body sees state `s_k` (with `s_0` from `init`) and exogenous `u_k`. Every body output at step k is computed from `s_k`, and the fed-back output becomes `s_{k+1}`. With `collect=True` the result gets steps `0..H-1` as a new **outermost sequence axis**, prepended: a body output `S=(), T=1, D=(2,)` with horizon H gives `S=(H,), T=1, D=(2,)`, arrays `(B, H, 1, 2)` [verified]. So the fed-back trajectory is `s_1..s_H`: with `initial` = states window `[t..t+H-1]`, the target must be states `[t+1..t+H]`, i.e. data `{"s_seq": S[:-1], "s_target": S[1:]}` (recipe R3). A non-fed-back output (for example a measurement `y(s_k)`) aligns with the unshifted window. `collect=False` returns only the last step.
- Multiple outputs: `a, b = Loop(...)(inputs)` yields one stream per output of `f`, in `f.outputs` order; `loop[i]`, or `loop[name]` with the name of an output of `f`, picks one. Used as one stream, a loop with several outputs raises (rule 21).
- Loops can be nested; the body of a Loop can itself contain a Loop. Each rollout is prepended: a body output carrying an inner rollout `S=(3,), T=1` gives `S=(H, 3), T=1` [verified]; feed back the inner trajectory's last step with `SeqSelect(-1)`.
- Supports `save` / `load`, `export_keras` and ONNX on every backend, with the length fixed (on TensorFlow the rollout is an ONNX `Loop` node).

### 10.2 `Modely(name, inputs, outputs).loop(seq=None)` and `Input.feedback(stream, *, init=None, hidden=False)`
- A model declared **one step at a time**. A state is an Input fed back with its next value, `x_next = x.feedback(stream)`: inside the step `x` holds the value at the end of the previous step, and `stream` the value at the end of this one. Every fed-back Input the outputs read (directly, through the stream another fed-back Input is fed back with, or inside the models the step calls, one per call) is fed back by **one** rollout, a single `Loop` over the model `loop()` is called on, the step: the rollout is a `Loop` over the step whose outer Inputs it creates itself [verified]. `step.loop(seq=None)` returns a **new** `Modely`, the rollout, of the name of the step, and leaves the step a one-step model; `rollout.models[0]` is the step itself when it declares every state and outputs every stream a state is fed back with (it is then built), else a `Modely` of its graph and name, its states among its inputs and an output added for each update, sharing its weights (as `Loop(f=step)` rolls out) [verified]. Objectives of the step are not those of the rollout. Coupled dynamics are written as they are:
```python
x, v = Input("x", tw=1), Input("v", tw=1)
a = (F - k * x - c * v) / m
v_next = v.feedback(IntegrateStep(dt=dt)(v, a), hidden=True)   # v starts from 0
x_next = x.feedback(IntegrateStep(dt=dt)(x, v_next))
msd = Modely("msd", inputs=[F, x], outputs=[Output("x", x_next)]).loop()
```
- `inputs`: every Input the step reads must be listed, its fed-back ones too, but its hidden states, else `ValueError`: "Model '<name>' reads the Inputs [...], which are not among its inputs" when the step is declared, for one the outputs read, a layer's `init` included (§7), and from `loop()` "which nothing feeds back, without declaring them: list them among its inputs" for one only the stream of a hidden state's feedback reads; a fed-back Input neither listed nor hidden raises, also one only the stream of another feedback reads [verified]. `loop()` on a model without a fed-back Input raises ("reads no fed-back Input"); a `seq` that is not a positive integer raises ("the seq of loop() is a positive integer").
- Horizon: every listed Input carries it as its **outermost sequence axis**, `Input("u", tw=1)` fed `(batch, H, 1, 1)`: `seq=None` follows the data (`S=(dyn,)`), `seq=N` fixes it (`S=(N,)`) [verified]. Every output is a trajectory, element k computed at step k: an output `S=(), T=1` of the step gives `S=(H,), T=1`.
- Where a fed-back Input starts: **declared**, from the first window of its own data, zeros where the data leaves it out (`optional` in the `flags` column of `model.inputs`); **hidden**, from its `init`, whatever the data holds. `total_next = total.feedback(total + rate)` gives `[11, 12, 13]` from data 10, and `[1, 2, 3]` left out; `total.feedback(total + rate, init=5.0, hidden=True)` gives `[6, 7, 8]` [verified]. The hidden state of `Integrate`, `Derivative` and `Buffer` starts from the layer's `init` (a number, a `Parameter` / `Constant`, or an `Input`, of which the first step is read; an init computed from Inputs raises). Declared **and** given another initial value (the stream a call gives it), it raises.
- `loop()` returns a plain `Modely` of the rollout (`type(msd) is Modely`). `minimize(name, source, target, ...)` takes its streams, as for any `Modely`: its outputs (`msd.outputs["x"]`, or the name), the trajectories, and targets declared with the horizon, `Input("x_meas", seq=-1, tw=1)` [verified]. Nothing is reshaped: a target of one step raises, naming the `seq` to declare ("Declare 'x_meas' with the sequence of 'x', seq=-1"). A stream of the step (an `Output` of the step, its stream, an Input or a state of the step, a stream inside a block the step calls) is of another graph and raises, naming the output that collects it ("model.outputs['x']"); a stream no output collects is declared among the outputs first [verified]. The same holds for the body of a `Loop`: minimize the stream the Loop returns.
- Data: `DataLoader(model, source, seq_length=H)` or `"full"`, the target one step ahead of the states (`x_next` at step k is the state at k+1): `{"F": F[:-1], "x": X[:-1], "x_meas": X[1:]}` with `x` listed (recipe R8).
- Blocks: a model called in the step keeps the feedback of its own fed-back Inputs, one state per call. A fed-back Input it **declares**, given a stream by the call, keeps its feedback and starts from that stream, read at the first step. A hidden state of the called model is its own: one per call, from its `init`. One that the calling graph reads too raises ("both in the graph that calls ... and inside it"): make it an output of the block to read the call's state, or declare an Input for it in the block and pass the caller's state [verified].
- The step, built itself, is the one-step model, sharing the weights of the rollout: a declared state is read from data at every step, and a hidden one reads its `init` [verified]. `print(model.inputs)` shows how every Input is fed.
- Supports `save` / `load` (§1.14), `export_keras` and ONNX on every backend [verified]; a horizon that follows the data is exported `seq` steps long.

### 10.3 `Buffer(tw: int, init=None, name=None)(signal)`
- The last `tw` values of a signal computed one sample per step, the current one included: `Buffer(tw=3)(u)` is `[u[k-2], u[k-1], u[k]]`, `S=(), T=3`; over `u` = 1, 2, 3, 4 the windows are `[0, 0, 1]`, `[0, 1, 2]`, `[1, 2, 3]`, `[2, 3, 4]` [verified]. Its newest sample is the value of this step, within the step; an Input fed back with the signal ends at the previous step instead.
- The past `tw - 1` values are a hidden Input, `<name>_<signal>` (`Buffer3_x`), fed back with the signal, so it needs `model.loop()` or a `Loop`; the result is named after the block. `init`, the values before the first step, follows the rule of `Derivative`'s `init`: a number, a `Parameter` / `Constant` or an `Input`, one sample repeated or `tw - 1` of them, oldest first, its dim a scalar or the signal's, its sequence none or the signal's; `None` for zeros; checked when the block is created. The signal is one sample, `T=1`, or has no window, and keeps its sequence. `tw=1` holds no past: an `init` with it raises ("nothing for init to start") [verified].
- Typical use: the window of forces a plant reads, computed step by step by a controller: `plant([x_init, Buffer(tw=10)(F_pid)])`.

---

## 11. Physics layers

### 11.1 `Gradient(order=1, *, wrt=<Input>, name=None)(stream)`, `DerivativeStep(dt=1.0, poly_order=1, name=None)(init, stream)` (or `(stream)`) and `Derivative(dt=1.0, poly_order=1, init=None, name=None)(stream)`
`Gradient` takes `order` 1 or 2. `DerivativeStep` and `Derivative` are first derivatives: the second is one applied to the other's result, `DerivativeStep(dt=dt)(DerivativeStep(dt=dt)(x))`, the outer one starting from a rate at rest unless given an `init` [verified]; they take no `order` or `window` (`TypeError`). Passing a number to `Gradient` raises `TypeError` pointing to `DerivativeStep` and `Derivative`; both take a positive `dt`, 1.0 by default. `wrt` is required and keyword-only.
- **`Gradient`, with respect to an Input** (autodiff, exact): the result is `d(Σ stream)/d(input window)` (a VJP), shaped like the window of the Input the stream reads. It includes the trainable weights, can be nested, and can be trained through. It takes no `init` or `poly_order`. The stream must depend on that Input. Typical use is a PINN residual: `minimize("physics", Gradient(wrt=t)(u) + u)`. For `u` with dim>1 the result is the gradient of the sum of the components; take `Select` first to get one component. ONNX export: TensorFlow only, with batch fixed to 1. Torch refuses, and JAX cannot export.
- **`DerivativeStep`, with respect to time** (`dt: float`, as in `IntegrateStep`): a causal finite difference along the stream's window that **keeps the window length**; the sequence is kept. A one-sample window is one step, `(x - init)/dt`.
  - `init`, **the first argument of the call**, `DerivativeStep(dt=dt)(init, x)`, is the sample(s) just before the window: a stream of 1 sample (reused for each) or `poly_order` samples, its dim a scalar or the stream's, its sequence none or the stream's [verified]; or a number. Called on `x` alone, it is zero.
  - `poly_order` (a positive integer, default 1) is the order of the backward difference: the slope of the polynomial through the `poly_order + 1` newest samples, exact on a polynomial of that degree [verified]. 1 is `(x[i] - x[i-1])/dt`, 2 `(3x[i] - 4x[i-1] + x[i-2])/(2dt)`, 3 `(11x[i] - 18x[i-1] + 9x[i-2] - 2x[i-3])/(6dt)`. Each order more reads one more sample and takes a power of `dt` off the error, but multiplies the noise of measured signals more: 1.4/dt, 2.5/dt, 3.8/dt for 1, 2, 3. No stencil smooths: filter a noisy signal before differentiating it.
  - With `poly_order=1` it is the exact inverse of `IntegrateStep` (Euler) with the same `init`: `IntegrateStep(dt=dt)(x0, DerivativeStep(dt=dt)(x0, x))` is `x`; a higher order is not inverted.
- **`Derivative`, with respect to time, one step at a time in a `model.loop()` rollout** (§10.2): `DerivativeStep`'s stencil across the steps. The signal is one sample of a step, `T=1` (`x = Input("x", tw=1)`, a sequence kept); the `poly_order` samples before it are a hidden Input, `<name>_<signal>` (`Derivative3_x`), fed back with the signal, which the rollout or the `Loop` feeds back with its other fed-back Inputs, with no `Loop` of its own. The result, named after the block (`Derivative(name="v")(x).name == "v"`), is the derivative at this step [verified]. A signal without a window ("has none") or with a longer one ("one sample per step") raises [verified]. The same samples give the same values as `DerivativeStep` on a window. Built as a `Modely`, the past samples are its `init` (zero without one), never read from data.
  - `init` is the value just before the first step, and the only one the state can have: one sample (reused for every sample of history a longer stencil reads) or the `poly_order` samples it reads, oldest first, along its window; its dim a scalar or the signal's, its sequence none or the signal's; a number, a `Parameter` / `Constant`, an `Input` (its first step), or `None` (zero: a signal at rest before the start). It is checked when the block is created (`TypeError` for anything else), as for `Integrate` and `Buffer`.
  - In a `model.loop()` rollout, `Integrate(dt=dt, init=x0)(Derivative(dt=dt, init=x0)(x))` is `x` (the default `poly_order=1`) [verified]. `DerivativeStep` on one sample per step is not this derivative: each step is a one-sample window, `(x_k - init)/dt`.

### 11.2 `IntegrateStep(dt=1.0, method=IntegrationMethod.EULER, name=None)(init, rate)` (or `(rate)`)
- Euler along the window, keeping its length: y[i] = y[i-1] + dt·r[i]. `init`, **the first argument of the call**, is the value just before the window: a stream of one sample (dim a scalar or the rate's, sequence none or the rate's) [verified], or a number or another value without a window; left out, it is 0. A stream without a window read from data raises. A third argument raises `TypeError` naming the ones accepted.
- `dt` is a positive number, or a stream of one sample and one feature (an `Input` read from data, a `Parameter`), which multiplies every sample [verified].
- On a one-sample window it is exactly one state update: `IntegrateStep(dt=dt)(v, a)` = `v + dt*a`.
- On an n-sample window it returns the whole running integral in one pass, with no rollout needed: `x = IntegrateStep(dt=dt)(IntegrateStep(dt=dt)(a))` with `a = Input("a", tw=n)`.
- The other methods (HEUN, BOGACKI_SHAMPINE, RUNGE_KUTTA_4, DORMAND_PRINCE_5) need the rate between the samples: on a window of more than one sample they raise ("by the Euler rule only"); on one sample they are the update of a state, whose stages a rollout runs (§11.2b).
- The rate needs a window; a stream without one raises.

### 11.2b `Integrate(dt=1.0, method=IntegrationMethod.EULER, init=None, state=None, hidden=False, substeps=1, name=None)(rate)`: one step at a time, in a `model.loop()` rollout or a `Loop` body
- **Without `state`**: `IntegrateStep`'s rule across the steps of a rollout (§10.2). The rate is one sample of a step, `T=1` (`acc = Input("acc", tw=1)`, a sequence kept); the integral is a hidden Input, `<name>_<rate>` (`Integrate3_acc`), fed back with the result by the rollout or the `Loop`, with no `Loop` of its own. The result, named after the block, is the value at the end of the step: `y[k] = y[k-1] + dt*r[k]` [verified]. `init` (the integral before the first step) is a number, a `Parameter` / `Constant`, or an `Input` of one sample whose first step is read; `None` is 0. Built as a `Modely`, the hidden Input is its init, never read from data. Chains: `position = Integrate(dt=dt)(Integrate(dt=dt, init=v0)(acc))`.
- **With `state=x`** (`x = Input("x", tw=1)`, created before the rate, which reads it): `Integrate` is `x.feedback(IntegrateStep(dt, method)(x, rate), init=init, hidden=hidden)` and returns the value at the end of the step. `hidden=False` (the default, as in `feedback`): `x` is declared among the inputs, read from the first step of its data or from the `init` of a `Loop`, and `init` raises. `hidden=True`: `x` starts from `init` (0 without one). One `Integrate` per state; a second call of the same object raises.
- **Methods** (`IntegrationMethod`, Simulink ode1-ode5): EULER (order 1, 1 stage), HEUN (2, 2), BOGACKI_SHAMPINE (3, 3), RUNGE_KUTTA_4 (4, 4), DORMAND_PRINCE_5 (5, 6). The rollout evaluates the step once per stage, with the integrated states at the stage and every input and discrete state held at its value of the step (zero-order hold), and combines the rates; states integrated by one method advance together. With the rate held for the step (no `state`), every method gives the Euler result [verified].
- **`substeps=n`**: each step in `n` equal parts, each a step of the method of `dt/n`, inputs held; the same result as `n` times the steps of `dt/n` [verified]. It keeps a fast equation stable at the step of the data (`x' = -50x`, `dt=0.1`: EULER and RUNGE_KUTTA_4 diverge, 4 substeps decay [verified]). States are grouped by method and substeps: a rate reading a state of other substeps raises, as for another method; a model of one step refuses substeps; `IntegrateStep(substeps>1)` on a window of more than one sample raises ("in one step per sample").
- **Rules** (each a `ValueError` naming what to do): every `Integrate` and `Derivative` of a rollout has the same `dt`, a number or one stream, which a method of several stages does not compute from an integrated state; the result of an `Integrate` of several stages is one `Output` and nothing else reads it (the rates read the state; by EULER any stream reads it); a rate integrated by a method of several stages reads no state integrated by another method (EULER may read the others); a state with `tw > 1` (a delay) is EULER only; a model of one step, not rolled out, refuses a method of several stages when called, validated, trained or exported. One-step training on measured states: `model.loop(seq=1)` (recipe R2) [verified].
- **Computing after the integration, and a digital controller** (the result of a multi-stage `Integrate` is an output only): integrate in a model of its own, `plant`, and use it in the model that computes with its values. *Post-processing* (readouts, losses, any function of the trajectory): roll it out and call it as a block, `p_traj, v_traj = plant.loop(seq=n)([push, p_start, v_start])`, then `0.5 * v_traj * v_traj` in the calling model; hidden states of the plant are fine [verified on TensorFlow]. *Digital controller* (a value computed from the end of the step goes back into the plant at the next step): roll the plant one step inside a model rolled out step by step, `step = Loop(f=plant, init={p: position, v: velocity}, seq=1, collect=False)({u: command})`, `p_end = step["p_next"]` an ordinary stream, `position.feedback(p_end)`, then `.loop()` [verified: values equal to hand RK4 on TensorFlow; ONNX and Gradient on the three backends; training and save/load on TensorFlow]. What the plant reads (`command`, computed from the states at the start of the step) is held through the stages: sampled and held [verified on TensorFlow]. In this form the plant's states must be declared: the one-step `Loop` starts each from `init` at every call, so a hidden state inside the plant (`hidden=True`, the past of `Derivative`/`Buffer`) restarts every step [verified on TensorFlow]; keep it in the outer model. Speed equals one model on TensorFlow/JAX and is ~2x on PyTorch with a heavy readout [verified]. `docs/guide/physics.rst` Step 6.
- Cost: a step evaluates the model once per stage and substep, and keeps that many values for the gradient.

### 11.3 Robotics (`nnodely.robotics`): a fixed-base arm whose physical parameters are weights
- **Imports**: every name of this section from `nnodely.robotics` (`from nnodely.robotics import Robot`), not from `nnodely`.
- **Description**: `d = RobotDef.from_urdf(path_or_text, joints=None)` (joints: the degrees of freedom, in the order of the joint streams; the other movable joints stay at zero) or `d = RobotDef.from_types("RRP", base=None, ee=None)` (R revolute, P prismatic, each about the z axis of its frame; frames `base`, `link1`..., `ee`; joints `joint1`...). `RobotDef(...)` itself raises `TypeError`. NumPy data only: `d.joints`, `d.links` (frames, root first), `d.bodies`, `d.types`, `d.ndof`, nominal `d.rotation (rows,3,3)`, `d.translation (rows,3)`, `d.mass (n,)`, `d.com (n,3)`, `d.inertia (n,6)` = `(ixx, ixy, ixz, iyy, iyz, izz)` about the centre of mass, `d.inertial_params (n,10)`. Rename with `d.links = [...]` / `d.joints = [...]` before any `Robot` is made of `d` (after: `ValueError`).
- **Parameters**: `robot = Robot(d, rotation=None, translation=None, mass=None, com=None, inertia=None, gravity=(0, 0, -9.81), name=None)`. Each one as the kernel of a `Fir`: a `Parameter`/`Constant` used as is, values start a Parameter `<name>_<label>` with the default constraint, `None` the default. Defaults: URDF geometry `Constant`, joint-types geometry `Parameter` (`C.Rotation()`) started a small random step away (seeded by `set_seed`); bodies `Parameter`s with `C.Positive(eps=1e-6)` masses and `C.Inertia()` inertias. `robot.nominal_mass` etc. are Constants (priors: `model.minimize("prior", robot.mass, robot.nominal_mass)`). `robot.inertial_params` is a stream `D=(n,10)`. Layers built on one robot share its parameters.
- **Layers** (joint streams `D=(ndof,)`, any window/sequence; a list in the order shown or a dict by name; every layer also takes `rotation=`, `translation=` and, for dynamics, `mass=`, `com=`, `inertia=` to override the robot's for that layer): `InverseDynamics(robot)([q, qd, qdd])` → torques; `ForwardDynamics(robot)([q, qd, tau])` → `qdd`; `MassMatrix(robot)(q)` `(n,n)`; `BiasForce(robot)([q, qd])`; `CoriolisTerm(robot)([q, qd])`; `GravityTerm(robot)(q)`; `Regressor(robot)([q, qd, qdd])` `(n,10n)` with `Y @ Flatten()(robot.inertial_params)` = torques; `CenterOfMass(robot)(q)` `(3,)`; `CenterOfMassJacobian(robot)(q)` `(3,n)`.
- **Frame layers** `(robot, frame, point=None, reference=None, ...)`: `ForwardKinematics` (`q` → `(4,4)`), `Jacobian` (`q` → `(6,n)`, linear rows first), `JacobianDot` (`[q, qd]` → `(6,n)`), `FrameVelocity` (`[q, qd]` → `(6,)`), `FrameAcceleration` (`[q, qd, qdd]` → `(6,)`, the point's acceleration, centripetal included), `Imu(robot, frame, point=None)` (`[q, qd, qdd]` → `(6,)`: gyro, then accelerometer = acceleration minus gravity, in the frame's axes). `point=`: values `(3,)` or `(k,3)` (a trainable Parameter `<layer>_point`), a Parameter or a Constant; a computed stream raises `TypeError` (compose `R @ r + p` instead); k points prefix `D` with `k`. `reference=`: the motion relative to another frame, in its axes. `axes=FrameAxes.FRAME` (`"frame"`) on `FrameVelocity`/`FrameAcceleration`: in the axes of the frame. An unknown frame raises `ValueError` listing `robot.links`.
- **Poses**: split them with `R, p = TransToRp()(ForwardKinematics(robot, "ee")(q))`, not by indexing (§6.6).
- **Identification**: minimize torques (`InverseDynamics`), poses (`ForwardKinematics` + `TransToRp`, gains `1/σ²`), or IMU readings; full batches with `keras.optimizers.schedules.CosineDecay` train in seconds. Combinations of parameters no measurement sees keep their start. `docs/packages/robotics/guide.rst`, `docs/packages/robotics/tutorial.ipynb`.

---

## 12. Model composition

- `block = Modely("b", inputs=[a, c], outputs=[o1, o2]).build()`. Then `o1s, o2s = block([stream_for_a, stream_for_c])`, or `block({a: stream_for_a, "c": stream_for_c})`, the forms inference takes arrays in (§1.12); a block with one input also takes its stream alone, `block(stream)`. A list holds one stream per input in the order of the `inputs` the block was declared with (another count raises `ValueError`); a dict is keyed by Input or input name, every declared input needs a stream (one left out raises `ValueError`), and other keys are ignored [verified]. A list pairs streams with the inputs by position, so it also calls a block whose inputs share a name [verified]. A single output returns a single stream.
- A block keeps its shapes: each stream must have the shape of the block's input (the same dim, sequence and window; a dynamic axis matches any length), else `ValueError` ("takes a stream of that shape"). Nothing is reshaped, so a block with input `Input("x", tw=1)` refuses `Input("a", seq=3, tw=1)` or `Input("a", tw=3)` [verified]. An `Input` of that shape is passed as it is, `block([a])` [verified].
- A model loaded with `Modely.load` can be used as a block: building the larger model keeps its trained weights and initializes only the new layers [verified]. Saved, the larger model keeps its blocks, each in a sub-folder; their trained weights are in the larger model's file [verified].
- The block brings its weights along (trained weights are reused while input shapes match), and training the outer model also trains the block. To freeze it: `block.freeze()`, or `outer.freeze("b")` by its name.
- Calling the same block twice shares its weights (§1.22 covers naming).
- `EquationLearner` and `LocalModel` use composition internally: each call declares a model of its own and calls it as a block, which `export_html` shows on a page of its own.
- `Gradient(wrt=Input)` inside a block follows each call: a fed-back Input of the block is one state per call in a Loop or a `loop()` rollout, each Gradient differentiating against the state of its call (Parameters stay one, shared by the calls) [verified]. Against an input of the block it raises once the block is called, even on an Input (`block([z, w])`): the call replaces it by its stream, and `x * y` read as `z * z` holds no partial derivative against `x`. Put the derivative in the model that declares the Input [verified].
- A block reads **only the Inputs it declares** (§7): to give it the data of an outer Input, the outer model declares that Input and passes it in the call; declared without, the block raises ("which are not among its inputs") [verified].
- A fed-back Input the block declares reads the stream given for it at every step in a `Modely`; in a `model.loop()` rollout it keeps its feedback, and the stream is its initial value (§10.2).
- `model.flatten()` returns an equivalent model with every block inlined, its fed-back Inputs kept (Loop bodies stay bodies; objectives are not carried; §7).

---

## 13. Inference, validation and export

**Inference arrays**: float32 NumPy, shape `(batch, *seq, tw, *dim)` as each Input is declared (`x.shape` is the per-sample shape); `(batch, *dim)` for an Input without a window. Results come back laid out the same. A single sample keeps a batch axis of 1.

**`validate(val_data, verbose=False)`**
- Scores every objective as training does: same forward pass (`training=False`), same target alignment, same padding mask. Returns a `ValidationResult`, read by its attributes like a `TrainResult`: `model`, `samples`, `minimizers` (snapshot), `losses` (`loss` the total weighted by the gains, `loss_<name>` each, unweighted: equal to `train()`'s `val_loss_<name>` on the same data, masking included [verified]), `signals` (a `Signal` per objective), `figures`. `print(result)` is a table, a row per minimizer and the total; `verbose=True` prints it.
- `Signal` (`result.signals[name]`): `source` and `target` are the whole arrays `(samples, *seq, tw, *dim)`, NaN where there is no target (the points with one: `~np.isnan(target)`); `scored` and `missing` count the points with and without a target, `non_finite` the predictions NaN or infinite where there is one; `shape`; the number of samples is the result's `samples`. Metrics are functions: `rmse mae max_error bias std_error nrmse_pct fit_pct r2 vaf_pct correlation`: without arguments a number over the whole signal; `seq=`, `tw=`, `dim=` keep those axes (`True` all of the group, a tuple of indices those positions along its first axis), samples always pooled. `repr(s)` is one line, `print(s)` the table of every metric.
  - With e = ŷ − y: `fit_pct` = 100(1 − ‖e‖/‖y−ȳ‖), `r2` = 1 − Σe²/Σ(y−ȳ)², `vaf_pct` = 100(1 − var(e)/var(y)), `nrmse_pct` = 100·RMSE/range(y); `rmse² = bias² + std_error²`, and `rmse()**2` is the mse loss.
  - Absolute metrics pool every point kept; relative ones are measured per channel (dim element) and averaged over the channels not kept: `r2() == r2(dim=True).mean()` [verified].
  - Relative metrics are NaN for a channel whose target is constant, and that channel is left out of the mean. Correlation is 0 for a constant prediction. A NaN/inf prediction is counted by `non_finite` and makes the metrics it is in NaN.
  - Padded rollout steps (`seq_length="full"`, simulations of different lengths) are left out of every metric, counted in `missing`. The loss keeps training's definition (padded steps add 0 but count in the mean). `rmse(seq=True)` is the error at each step of the rollout.
- `result.plot(out_dir=None, show=False, history=None)` writes PNGs to `out_dir` (prediction vs target over the scored points, error, parity, histogram, RMSE per step for a signal with a sequence, plus loss curves when `history`, a `TrainResult`, is given), and `result.figures` lists them.

**Export support**

| Model contains | `save`/`load` | `export_keras` | ONNX TF | ONNX Torch | ONNX JAX |
|---|---|---|---|---|---|
| Plain layers, `Parameter`, `Constant`, `Fir`, `Linear`, `LocalModel`, `EquationLearner`, `IntegrateStep`, `DerivativeStep`, every function and reduction (`Cross`, `Log2` included) | yes | yes | yes | yes | yes |
| `model.loop()` (fed-back Inputs, `Integrate`, `Derivative`, `Buffer`) | yes [verified] | yes [verified] | yes, `seq` steps [verified] | yes, `seq` steps [verified] | yes, `seq` steps [verified] |
| `Gradient(wrt=Input)` | yes | yes | not through `Tanh`, `Sigmoid`, `GELU`, `Swish` (2nd order), `ReLU`, `LeakyReLU`, `PReLU`, `Sqrt`, `Norm`, nor a 2nd order through `1/x` (`Log`, `Tan`, `Atan`, `Asin`, `Softplus`, `Softmax`, ...): `NotImplementedError` naming the `*Grad` operators [verified] | no (`NotImplementedError`) | yes, every function, orders 1 and 2 [verified] |
| `Loop` | yes | yes [verified] | yes [verified] | yes [verified] | yes [verified] |
| A weight read from several graphs (body in two Loops, Parameter inside and outside a body, block also in a Loop, several `Gradient`) | yes, shared | yes, as equal copies | yes | yes | yes |

Every axis of the file is fixed (Keras 3.15.1 exports through tf2onnx on TensorFlow, Dynamo on torch, jax2onnx on JAX): `batch_size=n`, `seq=n`. A Gradient model that one backend cannot export is saved, loaded on JAX and exported there: the save format is the same on every backend.

---

## 14. Common errors and fixes

| Error (substring) | Cause | Fix |
|---|---|---|
| `Model X is not built` / `Model is not built` | `DataLoader` / `train` / call before `build()` | Call `model.build()` first. |
| `nnodely runs on Keras, whose '<backend>' backend (set by KERAS_BACKEND) needs '...'` | The backend `KERAS_BACKEND` names is not installed (or none is installed at all) | `pip install "nnodely[<backend>]"`, or set `KERAS_BACKEND` to one the error lists as installed. |
| `NNODELY_DEVICE=gpu, but the '<backend>' backend has no GPU here` | No accelerator for that backend on this machine | Follow the hint of the message (a CUDA build, WSL2 on Windows, torch for the Apple GPU), or unset `NNODELY_DEVICE`. |
| `reads the inputs [...], which are missing from the data it was called with` | An input the outputs read is not in the dict (§1.12) | Add it. |
| `input 'x' takes shape (batch, ...), got (...)` at inference | An array laid out in the old `(batch, *dim, tw)` order, with an axis too few or too many, or without its batch axis, e.g. `loader[i]` (§1.24) | Lay it out `(batch, *seq, tw, *dim)`; add a batch axis: `v[None]`. |
| `called with a list it takes one value for each, in that order` | A model called with a list of more or fewer streams or arrays than its inputs | Pass one per input the model was declared with, or a dict. |
| `used as a block it takes a stream for each, and [...] have none` | A block called with a dict that leaves a declared input out | Give every declared input a stream. |
| `is given two values for its input` | A dict keys one input both by the Input and by its name | Key it once. |
| `is called with streams and arrays together` | One call mixes streams (composition) and arrays (inference) | Give streams to use the model as a block, arrays to run it. |
| `so used as a block it takes a stream of that shape` | A block called on a stream of another window, sequence or dim | Pass a stream of the shape the block reads (or the Input whole), or declare the block on the shape it is used with. |
| `... is missing required inputs: [...]` (DataLoader) | Data dict lacks an input, often a target-only one | Add the column, or map it with `format`. |
| `has only N samples, but the model requires at least M` | Simulation shorter than windows plus sequences | Shorter windows or seq, more data, or `on_short="skip"`. |
| `Some inputs have undefined sequence length` | `seq=-1` without `seq_length` | `DataLoader(..., seq_length=H)` or `"full"`, or data already windowed with `windowed=True`. |
| `declares more than one dynamic sequence length` | `seq=(-1, -1)` with raw data | Pass the data already windowed, `DataLoader(..., windowed=True)`. |
| `windowed data is laid out as its tensor, (N, ...)` | A `windowed=True` array of another shape | Lay it out `(N, *seq, tw, *dim)`; a dynamic axis takes any length. |
| `seq_length='full' only resolves the outermost one` | A dynamic length that is not the outermost sequence axis, e.g. `seq=(3, -1)` | Make the dynamic axis outermost, or pass `seq_length=H`. |
| `Loop cannot determine the rollout length` | No initial value or input has one more sequence axis than its body input | Pass `seq=H` to the Loop, or feed a rollout (`Input("x", seq=H, tw=1)`). |
| `Loop rollout inputs declare different lengths` | Exogenous rollout streams with different rollout lengths | Pass `seq=` to the Loop or make the lengths equal. |
| `Loop input '...' expects the sequence and window ..., or one more sequence axis for the rollout` | An exogenous stream whose shape is neither the body input's nor that with one sequence axis more | Declare it like the body input, with `seq=H` for a rollout. |
| `Model '...' reads no Input` at build | The model reads no Input, e.g. a Loop seeded and driven only by numbers | Seed or drive it from an `Input`. |
| `Loop init must be a dict` | Scalar or stream passed as `init` | `Loop(..., init={inp1: s1, inp2: s2})(...)`. |
| `the output must be a single sample, the next one of the input` | Loop feedback output with a window longer than 1 | Feed back one sample, e.g. `TimeSelect(-1)(...)` of the window. |
| `the input window reads ... future samples` | Loop fed-back input declared with future samples (`tw=(p, f)`, `f > 0`) | Declare the fed-back input only up to its current sample. |
| `the sequence must be the same` | Loop feedback output with another sequence than its input, e.g. a collected inner trajectory | Feed back `SeqSelect(-1)(...)`, or make the sequences equal. |
| `has two different outputs named ...` | A block called twice exposes same-named outputs | Wrap each call's output in a distinctly named `Output`. |
| `the differentiated relation does not depend on input ...` | `Gradient` w.r.t. an input of a block a call replaces by its stream, or no real dependency | Move the derivative to the model that declares the Input. |
| `Minimizer '...' compares '...' of shape ... with '...' of shape ...` in `train` / `validate` | The source and target of an objective have different shapes, e.g. a window target against a one-sample source | Make them match: use a window of the source's length as target. |
| `streams with windows of ... and ... cannot be combined` | Arithmetic between different windows, e.g. `Input("a", tw=3) + Input("b", tw=2)` | Select to the same window (`TimeRange`); a single sample, `T=1`, does not broadcast along a longer window, a stream without one does. |
| `streams with a different sequence cannot be combined` | Different sequences, e.g. `Input("s", seq=4, tw=1)` with `Input("q", seq=3, tw=1)` | Make the sequences equal, or select a single step. |
| `... acts on the window of its stream, and ... has none` | `Fir`, a `Time*` layer, `DerivativeStep`, `IntegrateStep` on a stream without a window | Declare the Input with `tw`. |
| `a sequence needs a window` | `Input(..., seq=N)` without `tw` | Add `tw=1` (one sample per step) or the window. |
| `tw is the window, ...` | `tw=0`, a negative count, or a pair that is not `(past, future)` | `tw=n` with `n >= 1`, or `tw=(past, future)` with at least one sample. |
| `dim ... and dim ... cannot be combined` | Dims neither equal nor one a scalar, e.g. `(3,)` with `(2, 3)` | Make them equal, or reduce one to a scalar. |
| `cannot be combined: each would be broadcast` | A one-sample non-scalar (e.g. a `(2, 3)` Constant) with the window of a scalar, or a sequence of one sample with a window without the sequence | Give the one-sample operand the window's tw, or the window the operand's dim. |
| `idx ... out of bounds for dim axis` (`the window`, `seq axis`) | `Select` (`TimeSelect`, `SeqSelect`) index out of range | Use an index within the axis size. |
| `reads the Inputs [...], which are not among its inputs: declare them there` | A `Modely` (a step to roll out with `loop()` too) reads an Input it does not declare: in its outputs, given to a model it calls, or as the `init` of `Integrate`, `Derivative` or `Buffer` | List it in `inputs`; a caller declares an Input it gives a block, and passes it in the call. |
| `declares the Inputs [...] among its inputs, which its outputs do not read` | A `Modely` lists an Input no output reads, in one step or through the streams it feeds back: a target, or an unused Input | Leave it out of `inputs`; a target is found from the objective that reads it. |
| `which nothing feeds back, without declaring them: list them among its inputs` / `... among the inputs of` | `loop()` on a step, or the body of a `Loop`, reads through the stream of a feedback an Input that is neither declared nor fed back | List it in `inputs` (declare it in the body), or feed it back with `x.feedback(stream)`. |
| `reads no fed-back Input, so it has nothing to roll out` | `loop()` on a model without a fed-back Input | Feed an Input back, or use the model as it is. |
| `has no fed-back Input: declare one with x.feedback(stream), or give feedback=` | A `Loop` over a body that feeds nothing back, without `feedback` | Give `feedback={input: output}`, or feed an Input back in the body. |
| `is fed back with ... in the graph of ..., and feedback= gives it ...` | `Loop(feedback=)` for an Input the body feeds back with another stream | Give the same stream, or leave the Input out of `feedback`. |
| `is fed back: give its initial value with init=` | A state passed among the inputs of a `Loop` call | Seed it with `init={state: stream}`. |
| `is not fed back: pass it among the inputs` / `is not an input of` | A `Loop` `init` key that is no state: an exogenous input, an output, or the hidden state of `Integrate` | Bind an exogenous input in the call; seed a hidden state with the layer's `init`. |
| `has one already` / `has two initial values` | A state given two initial values: `Loop(init=)` and the stream a call gives it | Give one of them. |
| `returns the N outputs [...] of ..., and is read as one stream` | A `Loop` over a body with several outputs used as one stream (`Output`, an operator, a layer) | Unpack it, `a, b = Loop(...)(inputs)`, or pick one, `loop[i]` or `loop[name]`. |
| `has an initial value ... and is among the inputs` | A fed-back Input the step of `loop()` declares and a call gives a stream | Leave it out of `inputs`, or give it no stream. |
| `is fed back with the value of one step` | `x.feedback(stream)` with a stream that is not one sample of `x` | Feed it back with one sample: `T=1`, `x`'s dim and sequence (`TimeSelect(-1)(...)` of a window). |
| `fed back, it holds values already computed` / `is already fed back with` | Feeding back an Input that reads future samples, or feeding it back twice | Declare it up to its current sample; feed it back once (give a `Loop` its `feedback=` to reuse the step). |
| `reads the fed-back Input ... both in the graph that calls ... and inside it` | A hidden state of a block that the model calling the block reads too | Make it an output of the block, or declare an Input for it in the block and pass the state in the call. |
| `reads the Inputs [...], which are not among its inputs` ... `The fed-back ones, [...], are states` | A fed-back Input the model neither declares nor hides | Declare it, to start it from data, or feed it back with `hidden=True`, to start it from its `init`. |
| `declares the hidden states [...] among its inputs` | A hidden state listed among a model's `inputs` | Leave it out, or feed it back without `hidden=True`. |
| `only a hidden state takes an init` | `x.feedback(stream, init=...)` without `hidden=True` | Pass `hidden=True`, or declare the state and seed it from data or `Loop(init=)`. |
| `reads two Inputs named ..., and one is a hidden state` (at build) | A hidden state the user named like another Input of the model | Give it a name of its own; only a layer's state is renamed. |
| `Minimizer ...: its source ... is a stream of the graph of '<name>'` | A side of `minimize` from the step `loop()` rolls out (named as the rollout), the body of a `Loop`, or a block | Minimize the output of the model that collects it, as the error names it. |
| `Minimizer ... compares ... They must have the same shape` | A target of another shape than its source, such as one step against a trajectory | Declare the target with the source's shape, `Input("x_meas", seq=-1, tw=1)` for a trajectory. |
| `was never called on a stream` | A layer object used as a stream: `b + Exp()`, `Output("y", Sin())` | Call it on its streams: `Exp()(b)`. |
| `reads one stream, got 2` | `Fir` / `Linear` given several streams | Apply one to each, or join them with `Concatenate` / `TimeConcatenate`. |
| `RecursionError` in Keras' `_build_map_helper` at `build()` | A graph about a thousand layers deep, e.g. a simulation unrolled in Python: Keras builds functional models recursively (nnodely's own walks do not) | Roll the repetition out with `Loop` / `model.loop()`, or raise `sys.setrecursionlimit` before `build()` (Python ≥ 3.11 keeps deep Python recursion off the C stack). |
| `is laid out (...) per timestep, but its dim=(...)` (DataLoader) | An array whose features are laid out neither as `dim` nor flat | Lay it out `(T, *dim)`, or flat `(T, prod(dim))` in row-major order. |
| `is not an input the body model reads` | A `Loop` bound on a body input its outputs never read | Leave it out of the call. |
| `is saved without the weights of [...]` (UserWarning at save) | A trained weight read only by the stream a fed-back Input is fed back with, which a `Modely` does not compute | Save the `Loop`, or the `model.loop()` rollout, that computes it, or declare that stream among the outputs. |
| Softmax output sums to one over the whole sample, not per feature vector | The default normalizes the whole sample (§1.15) | `Softmax(axis=-1)`. |

---

## 15. Recipes (all run as written; TensorFlow backend)

### R1. One-step ARX / FIR identification with train/val split
```python
import numpy as np
from nnodely import DataLoader, Fir, Input, Modely, Output, TimeRange, TimeSelect, set_seed
set_seed(0)
rng = np.random.default_rng(0)
N = 2000
u_data = rng.uniform(-1, 1, N); y_data = np.zeros(N)
for t in range(N - 1):
    y_data[t + 1] = 0.9 * y_data[t] - 0.2 * y_data[t - 1] + 0.5 * u_data[t]

y, u = Input("y", tw=(2, 1)), Input("u", tw=2)        # y: two past samples and the next one
y_next = Output("y_next", Fir(features=1)([TimeRange(0, 2)(y)]) + Fir(features=1)([u]))
model = Modely("arx", inputs=[y, u], outputs=[y_next])
model.minimize("one_step", y_next, TimeSelect(-1)(y), loss="mse")
model.build()

signals = {"y": y_data, "u": u_data}
split = int(0.8 * N)
train = DataLoader(model, source={k: v[:split] for k, v in signals.items()})
val = DataLoader(model, source={k: v[split:] for k, v in signals.items()})
trained = model.train(train, val_data=val, epochs=30, batch_size=64, lr=1e-2, verbose=False)
result = model.validate(val)
result.plot(out_dir="plots", history=trained)        # the PNGs
print(result.signals["one_step"].fit_pct())
pred = model({k: v[None] for k, v in val[0].items()})["y_next"]   # shape (1, 1, 1)
```

### R2. Gray-box parameter identification with an RK4 step (one-step objective)
```python
from nnodely import (DataLoader, Input, Integrate, IntegrationMethod, Modely, Output,
                     Parameter, Sin)
dt = 0.02
theta, omega, torque = Input("theta", tw=1), Input("omega", tw=1), Input("torque", tw=1)
g_over_l = Parameter("g_over_l", value=10.0)     # initial guesses
damping = Parameter("damping", value=0.0)
rk4 = IntegrationMethod.RUNGE_KUTTA_4
theta_next = Integrate(dt=dt, method=rk4, state=theta)(omega)
omega_next = Integrate(dt=dt, method=rk4, state=omega)(
    torque - g_over_l * Sin(theta) - damping * omega)
# a rollout of one step: the states are read from the data at every sample
pend = Modely("pendulum", inputs=[theta, omega, torque],
              outputs=[Output("theta_next", theta_next), Output("omega_next", omega_next)]
              ).loop(seq=1)
pend.minimize("theta_err", "theta_next", Input("theta_meas", seq=1, tw=1))
pend.minimize("omega_err", "omega_next", Input("omega_meas", seq=1, tw=1))
pend.build()
data = DataLoader(pend, source={"theta": th[:-1], "omega": om[:-1], "torque": tq[:-1],
                                "theta_meas": th[1:], "omega_meas": om[1:]})   # 1-D arrays
pend.train(data, epochs=60, batch_size=128, lr=5e-2, verbose=False)
print(g_over_l.value, damping.value)
```
`model.loop(seq=H)` with `H > 1` trains on the simulation error over `H` steps from the same declaration.

### R3. Multi-step (simulation-error) training with Loop
```python
from nnodely import Input, Linear, Loop, Modely, Output, DataLoader
H = 20
# 1) body: one step, no objectives
state, force = Input("state", dim=2, tw=1), Input("force", tw=1)
step_out = Output("state_next",
    Linear(features=2, bias=False)([state])
    + Linear(features=2, bias=False)([force]))
body = Modely("step", inputs=[state, force], outputs=[step_out]).build()
# 2) outer: sequences of H steps
s_seq, f_seq = Input("s_seq", dim=2, seq=H, tw=1), Input("f_seq", seq=H, tw=1)
traj = Output("traj", Loop(f=body, feedback={state: step_out}, init={state: s_seq})(
                           {force: f_seq}))      # traj: S=(H,), T=1, D=(2,)
sim = Modely("simulator", inputs=[s_seq, f_seq], outputs=[traj])
sim.minimize("sim_error", traj, Input("s_target", dim=2, seq=H, tw=1))
sim.build()
# 3) data: target is the state shifted one step ahead of the seed window
states = np.stack([th, om], axis=-1)             # (T, 2)
data = DataLoader(sim, source={"s_seq": states[:-1], "f_seq": tq[:-1], "s_target": states[1:]}, step=5)
sim.train(data, epochs=5, batch_size=32, lr=1e-2, verbose=False)
# body weights are trained too; body(...) can now be used for one-step prediction
```
To use a physical step inside the body, build the body from `Integrate(..., state=)` as in R2: `Integrate` feeds the states back, so the `Loop` takes only their `init` (`init={"theta": th_seq, "omega": om_seq}` with `th_seq = Input("th_seq", seq=H, tw=1)`). For whole simulations of different lengths use Inputs with `seq=-1, tw=1`, `Loop(...)` and `DataLoader(..., seq_length="full")`.

### R4. Physics-informed network (Gradient w.r.t. an Input + residual)
```python
from nnodely import Gradient, Input, Linear, Modely, Output, Tanh, DataLoader
t_in = Input("t")                                  # no window: a static coordinate
u_hat = Linear(features=1)([Tanh()([Linear(features=16)([t_in])])])
du_dt = Gradient(order=1, wrt=t_in)(u_hat)
u_out = Output("u", u_hat)
pinn = Modely("decay", inputs=[t_in], outputs=[u_out])
pinn.minimize("data", u_out, Input("u_meas"))
pinn.minimize("physics", du_dt + u_hat)             # enforce du/dt = -u
pinn.build()
times = np.linspace(0, 2, 200)
data = DataLoader(pinn, source={"t": times, "u_meas": np.exp(-times)})
pinn.train(data, epochs=20, batch_size=32, lr=1e-2, verbose=False)
pinn.validate(data)                                # scores the residual too
```

### R5. Gain scheduling with Fuzzify + LocalModel
```python
from nnodely import Fir, Fuzzify, Input, LocalModel, Modely, Output, Triangular
trq, gear = Input("trq", tw=10), Input("gear", tw=1)
mu = Fuzzify(centers=[1.0, 2.0, 3.0, 4.0], function="Triangular")([gear])   # S=(), T=1, D=(4,)
engine = LocalModel(lambda i: Fir(features=1))([trq], [mu])                     # S=(), T=1, D=(1,)
m = Modely("sched", inputs=[trq, gear], outputs=[Output("force", engine)]).build()
m({"trq": np.ones((1, 10, 1)), "gear": np.full((1, 1, 1), 2.5)})                 # (batch, tw, dim)
# one 10-tap FIR per gear cell, each with weights of its own
```

### R6. Composition (reuse a trained block)
```python
from nnodely import Fir, Input, Linear, Modely, Output, ReLU
sig = Input("sig", tw=10)
smoother = Modely("smoother", inputs=[sig], outputs=[Output("smooth", Fir(features=1)([sig]))]).build()
raw = Input("raw", tw=10)
cmd = Output("cmd", ReLU()([Linear(features=1)([smoother([raw])])]))
controller = Modely("controller", inputs=[raw], outputs=[cmd]).build()
controller({"raw": np.ones((1, 10, 1))})
```

### R7. Mechanical model: acceleration → velocity → position in one pass (no rollout)
```python
from nnodely import Input, IntegrateStep, Linear, Modely, Output
dt, n = 0.01, 50
F, v0, x0 = Input("F", tw=n), Input("v0", tw=1), Input("x0", tw=1)
acc = Linear(features=1)([F])                         # S=(), T=n, D=(1,): per-sample force -> acceleration
vel = IntegrateStep(dt=dt)(v0, acc)                    # S=(), T=n, D=(1,)
pos = IntegrateStep(dt=dt)(x0, vel)                    # S=(), T=n, D=(1,)
m = Modely("mech", inputs=[F, v0, x0], outputs=[Output("pos", pos)])
m.minimize("pos_err", m.outputs[0], Input("x_meas", tw=n))
m.build()
```
Caution: `v0` and `x0` are their current samples, at the **end** of the window of `F`. Provide their data columns shifted by `n` so that they hold the state just before the window.

### R8. Mass-spring-damper declared one step at a time (`model.loop()`, identification on trajectories)
```python
import numpy as np
from nnodely import DataLoader, Input, IntegrateStep, Modely, Output, Parameter
dt, m = 0.05, 1.0
rng = np.random.default_rng(0)
F_data = np.repeat(rng.uniform(-1.0, 1.0, 60), 50)        # 3000 samples
X, V = np.zeros(3000), np.zeros(3000)
for i in range(2999):                                      # true k = 2, c = 0.5
    V[i + 1] = V[i] + dt * (F_data[i] - 2.0 * X[i] - 0.5 * V[i]) / m
    X[i + 1] = X[i] + dt * V[i + 1]

F, x, v = Input("F", tw=1), Input("x", tw=1), Input("v", tw=1)
k, c = Parameter("k", value=1.0), Parameter("c", value=1.0)
v_next = v.feedback(IntegrateStep(dt=dt)(v, (F - k * x - c * v) / m))
x_next = x.feedback(IntegrateStep(dt=dt)(x, v_next))
msd_step = Modely("msd", inputs=[F, x, v], outputs=[Output("x_next", x_next)])   # x, v listed: start from data
msd = msd_step.loop()
msd.minimize("x", "x_next", Input("x_meas", seq=-1, tw=1))  # x_next at step k is the state at k+1
msd.build()
data = {"F": F_data[:-1], "x": X[:-1], "v": V[:-1], "x_meas": X[1:]}
msd.train(DataLoader(msd, source=data, seq_length=50, step=10), epochs=30, batch_size=32, lr=5e-2, verbose=False)
print(k.value, c.value)                         # about [2.] [0.5] [verified]
```
`msd_step.build()` is the one-step model, with the trained weights, reading `x` and `v` from data.

---

## 16. Custom layers

Pattern: a symbolic `Layer` subclass returns a serializable Keras layer from `build_layer()`. The output shape is inferred automatically by running the Keras layer on zeros laid out `(1, *seq, tw, *dim)` (`(1, *seq, *dim)` for an input without a window): the result keeps the inputs' number of sequence axes (at most), then a window if an input has one, and the remaining axes are its dim; a dynamic sequence axis (`seq=-1`) is probed with one step and declared dynamic again when the layer keeps the number of sequence axes. Override `output_shape(self, *inputs) -> Shape` (`nnodely.core.shape.Shape(dim=..., tw=..., seq=...)`) only when that cannot work (a layer that adds or removes sequence axes, value-dependent shapes). The saved config is derived from the arguments passed to `super().__init__`, so `get_config` needs no override unless an argument is not JSON-serializable as given (`Fir` and `Linear` save their weights as the Parameter nodes they are, so their config only says whether there is a bias).
```python
import keras
from nnodely.core.layer import Layer

@keras.saving.register_keras_serializable(package="my_project")
class SquashImpl(keras.layers.Layer):
    def __init__(self, gain=1.0, **kwargs):
        super().__init__(**kwargs); self.gain = float(gain)
    def call(self, x):                      # x: [batch, *seq, tw, *dim]; list of tensors if multi-input
        return keras.ops.tanh(self.gain * x)
    def get_config(self):
        return {**super().get_config(), "gain": self.gain}

class Squash(Layer):
    def __init__(self, gain=1.0, name=None):
        self._gain = float(gain)
        super().__init__(name=name, gain=self._gain)  # kwargs -> self._properties (re-used when called, and saved)
    def build_layer(self):
        return SquashImpl(gain=self._gain, name=self.name)

x = Input("x", tw=3)
y = Squash(gain=2.0)([x])
```
Rules:
- Every constructor argument must be passed to `super().__init__(name=name, **kwargs)`, because the node is re-instantiated as `cls(name=..., **properties)` when it is called, and saved as `{"name": ..., **properties}`.
- `get_config` and `from_config` cascade, as in Keras: the config holds the constructor's arguments, each class adding its own to its parent's (`Node` the name, `Layer` the properties), and `Node.from_config` makes the node with `cls(**config)`, `Layer.from_config` then calls it on its predecessors. An override starts from `config = super().get_config()` and replaces what is not JSON as given (a stream by name, a Keras layer serialized); a `from_config` override turns those back into arguments, then returns `super().from_config(config, preds=...)`.
- Use `keras.ops` only, never backend-specific ops.
- Register the Impl for `export_keras`.
- Weights go in the Impl's `build()` through `add_weight`. To expose them as Parameters that can be given, shared and frozen, follow `Fir` / `Linear` / `PReLU` / `BatchNorm`: subclass `Layer` (`nnodely.core.layer`), name the weights in `_weight_labels` (in the order the Impl reads them after its input, `weight[0]` each: a Parameter read only as a weight enters with a batch axis of one), their default initializers in `_weight_defaults`, pass the settings to `super().__init__(name, weights={label: setting}, ...)` (a Parameter, an initializer, `True` for the default, `False` for none) and give their shapes for an input in `_weight_shapes(x)`, a tuple for the dim of a weight without window, a `Shape` with `tw` for one that runs along the window, as the `Fir` kernel (optionally the draw shapes in `_draw_shapes`). The Parameters are made on the first call, `<name>_<label>`, and shared by every later call. State a layer holds itself, as BatchNorm its statistics, is given its initial value again by its `_reinitialize()`, for `build(keep_weights=False)`.
- A multi-input layer receives a list of tensors in `call`.
- Classes register themselves for `save` / `load` by class name, so class names must be unique.
- Example of a layer with its own `output_shape`: `Fir` in `nnodely/layers/fir.py`.

---

## 17. Checklist before returning code

- [ ] `KERAS_BACKEND` is set before the imports, if the user needs a specific backend.
- [ ] Every Input name is unique; every Output name is unique; data dict keys are exactly these names, including target-only Inputs.
- [ ] Every Input is declared once with the window it needs (`tw=n` or `tw=(past, future)`, `tw=1` for one sample, none for a value without tw); parts of it are taken with `TimeSelect` / `TimeRange`. Sequences are declared with `Input(..., seq=, tw=)`.
- [ ] The shape of every stream is written down (§3) as `(*seq, tw, *dim)`, `T=None` without a window. `Fir` returns one sample (`T=1`); `Linear` keeps the sequence and window and maps the whole dim; combined streams have the same sequence and window (or one has none) and equal or scalar dims, or dims one of which is the other with some axes left out.
- [ ] Objectives are declared before `build()`, each with its own name. Targets are Inputs or parts of their windows, streams computed from data, numbers or `None`.
- [ ] Physical constants are `Parameter(value=guess)` or `Constant`.
- [ ] `-stream` and `abs(stream)` work (`Negative`, `Abs`); there are no comparisons and no indexing on streams.
- [ ] Objectives go on the outer model, not on `Loop` bodies. Loop targets are shifted one step from the seed window.
- [ ] A model with fed-back Inputs (`x.feedback`, `Integrate`, `Derivative`, `Buffer`) is rolled out with `model.loop()`, whose model lists every Input the step reads, its states too unless they are hidden (`hidden=True`), or rolled out with `Loop(f=step)`, whose step declares them; its data carries the horizon (`seq_length=`), and its targets are declared with it (`seq=-1`) one step ahead of the states they are compared with. A state has one initial value, given where the feedback is applied (`Loop(init=)`, the data of a declared Input), or the `init` of a hidden state or of the layer that keeps it.
- [ ] Every layer is called on its streams (`Exp()(x)`, not `Exp()`); `Fir` and `Linear` on one stream each; `Fuzzify` is given its `function`.
- [ ] `train(...)` has explicit `epochs`, `batch_size` and `lr`; `verbose=False` for scripts and tests.
- [ ] Inference and data arrays are laid out `(batch, *seq, tw, *dim)`, features last, with a batch axis (`loader[i]` needs `v[None]`).
- [ ] Export format matches the model and backend (§13): ONNX has fixed shapes (`batch_size`, `seq`); a `Gradient` exports from JAX, from TensorFlow only through layers whose gradient tf2onnx converts, never from torch.
- [ ] Results are converted with `keras.ops.convert_to_numpy(...)` before NumPy or matplotlib use.

---

## 18. Internals and repository map (for editing the library itself)

```
src/nnodely/
  __init__.py            public exports (see §4), __version__, the backend choice (an installed one when KERAS_BACKEND is unset), the device (NNODELY_DEVICE, CPU by default), get_backend, get_device, the missing-backend error
  core/shape.py          Shape(dim, tw, seq), the only module that knows the layout (batch, *seq, tw, *dim): axes helpers,
                         Shape.broadcast and align (arithmetic), BATCH_AXIS, OUTER_AXIS = 1, tensor helpers
  core/stream.py         Node, Stream (operator overloads, literal→Constant cache), NODE_REGISTRY (by class_path, module.qualname; registered_class), NODE_NAMES
  core/layer.py          Layer base (call on streams → new node sharing its _source; call() on tensors → build_layer();
                         get_config/from_config cascading from Node's), Identity, _claim_keras_name
  core/modely.py         Modely (build, loop: one Loop over the model as its step (loop._Step finds the states) and the rolled Inputs,
                         minimize, train, validate, inputs, save/load, export wrappers), ModelCall
  core/minimizer.py      objectives: checks, resolution against the built graph, MinimizerModel (the training model)
  core/export.py         export_keras, import_keras, export_onnx, run_onnx
  core/dag.py            name registry (_next_name), flatten (inline ModelCalls per call scope: _Scope, _flatten_fed_back), _toposort, stream helpers;
                         _toposort and _flatten_node walk without recursion (an explicit stack; _flatten_node runs the steps of each
                         node, _flatten_steps, a generator, in the order a recursion would), so any depth;
                         picking by name or index (_by_name_or_index; _pick: a name among (object, index, where)
                         candidates in graph order, ambiguous -> ValueError listing them with the index that picks each;
                         _resolve: the one place a user's key (name, index or object) becomes an object, NameNotFound
                         for none; Table: the base tuple of every model table)
  core/dataloader.py     DataLoader (read → per-simulation arrays → sliding windows → alignment, mask)
  core/registry.py       ModelSerializer (format 22): the model's own graph, not flattened, in model.json (+ model.weights.h5) via
                         get_config/from_config; a ModelCall saves its model, and a Loop its body, in a sub-folder (one per model
                         object), loaded and called again; an IntermediateOutput its output index; _Saving/_Loading share ids for
                         layers, Inputs and models over the whole tree; each fed-back Input with its update and init ("feedback")
  core/results.py        TrainResult, ValidationResult (read by attributes)
  core/validation.py     validate, Signal (the compared signals, metrics as functions of the axes kept)
  layers/input.py        Input: declared once with dim, seq and its window tw (none: no window axis); its keras.Input;
                         feedback() (update; init and hidden: hidden states), _feed_back (update, init); _HiddenInit; Inputs, the Modely.inputs table
  layers/partitions.py   Select, Range, Concatenate (dim axes); TimeSelect, TimeRange, TimeConcatenate, TimeReverse (the window);
                         SeqSelect, SeqRange, SeqConcatenate, SeqStack, SeqReverse (sequence axes)
  layers/{linear,fir,localmodel,fuzzify,function,interpolation,equationlearner,batchnorm,activations,arithmetic,trigonometric}.py   function.py: KerasFunction
  layers/{parameter,output}.py   parameter.py: _Value, Parameter, Constant
  layers/arithmetic.py   the elementwise operations and reductions: UnaryOp (base of Exp, Log, Sin, ...; Keras layer UnaryOpImpl),
                         BinaryOp Add/Subtract/Multiply/Divide/Power/Mod (what a stream's operators make; BinaryOpImpl aligns the
                         operands), Maximum/Minimum, Cross, MatMul, Clamp, Sum/Mean/Max/Min/Norm; every Impl resolves its operation by name
                         once (_operation: _OPERATIONS for rad2deg and norm, else keras.ops), an unknown one refused there
  layers/reshape.py      Reshape, Flatten, Transpose (dim axes)
  layers/transforms.py   rotations and rigid transforms, and the private spatial algebra the robotics package computes with
  layers/gradient.py     Gradient (autodiff dispatch per backend; the relation's sub-graph re-evaluated as a keras.Model)
  layers/calculus.py     with respect to time: IntegrationMethod and the Butcher tableaux (_integration_step, which LoopImpl
                         runs per stage), IntegrateStep (cumulative Euler operator matrix; init added after it; dt a number or a
                         stream), Integrate (state.feedback(IntegrateStep(state, rate)), the state hidden <name>_<rate> or given),
                         _check_integration (the rules of a rollout of integrated states), DerivativeStep (backward-difference
                         banded operator), Derivative (the same stencil one step at a time: the past samples a hidden Input)
  layers/buffer.py       Buffer (the past samples a hidden Input fed back with the signal, the current one appended)
  layers/loop.py         Loop (_Step: the states found in the body's graph, the body rebuilt when it does not declare them),
                         LoopImpl (tf.while_loop on TensorFlow, keras.ops.scan elsewhere); the outputs of a Loop of
                         several are Outputs (Output._of_loop) with a _loop_index: the builder takes their tensor
                         from the list the rollout returns, with no Keras layer of their own
  robotics/              the domain package nnodely.robotics (rules in .agents/architecture.md): description (RobotDef), robot (Robot),
                         algorithms (Newton-Euler, articulated body, composite rigid body), base, dynamics, kinematics,
                         center_of_mass, sensors (Imu)
  utils/                 printers, html_export (+ templates/graph.html, logo.png), validation_plot,
                         random (set_seed), utils (loss/optimizer resolution, MaskedLoss)
tests/                   pytest; fast suite `-m "not slow"`; another backend with KERAS_BACKEND=torch or jax; KERAS_BACKEND defaults to tensorflow
docs/                    Sphinx user guide (getting_started, guide/*.rst, api/*.rst, packages/<name>/); tutorial/*.ipynb, 13 notebooks, and those of the packages,
                         rendered by myst-nb with their saved outputs (nb_execution_mode = "off": run them before committing)
```
Mechanics worth knowing:
- Symbolic call, the only one: `Layer.__call__(streams)` infers the output `Shape` (by probing `build_layer()` on zeros unless `output_shape` is overridden) and returns a *new* node of the same class with the same name and properties, and the same `_source`: the layer object it applies.
- `Modely.build()` flattens composed models, topologically sorts them, and calls each node's `_call()` on Keras tensors. Concrete Keras layers are keyed **by `_source`**, so the nodes of one layer object share its weights and separate objects never do, whatever their names; colliding Keras names get a suffix (`twin_2`).
- Fed-back Inputs: `Input.feedback` records `_update`, and `_init` with `hidden=True`, which sets `_hidden` and `_hidden_by_user` (a layer sets `_hidden` alone and calls `_feed_back`; both flags are saved). `Modely.__init__` refuses an undeclared state that is not hidden (`dag._undeclared_inputs`, which follows the updates too) a declared hidden one, and a declared Input that walk never reaches (its `read` set); `Modely._of` skips the last two for the bodies of Loops and loaded models, which declare their states. A one-step `Modely` reads a hidden state's `init` through `_HiddenInit`, broadcast to the state's shape. `_rename_hidden_states` gives a layer's state a free name on a clash and refuses one the user hid. `minimizer._check_sides` refuses a `minimize` side of another graph (`_graph_owners`, which walks the step a Loop was declared over with the blocks it calls) and a target of another shape. `loop._Step` inlines the body with `_Scope(pending=[], loop=True)`, then the stream that feeds back every fed-back Input reached (`_flatten_fed_back`), one copy per call (repeated names get a suffix); the body is `f` itself when it declares every state and outputs every update, else a Modely of the same name rebuilt on the copies. `Loop` rolls them all out; `Modely.loop` returns the `Modely` of one `Loop` over the model, its step; `Modely.build` reads the declared ones from data. A call scope starts from its bindings alone; Parameters, Constants and Inputs read from data are shared through `_Scope.values`.
- Parameters and Constants have no predecessors. They are called with an anchor tensor of the graph and broadcast their value to its batch, so arithmetic treats them as any stream. They and every relation of them alone are values (`Stream._is_value`), which combine with streams with or without a window; `Layer._needs_window` refuses a stream without one in the temporal layers.
- `build()` computes the graph, its checks and both Keras models aside, and the model takes them only once all succeed. With `keep_weights=False` it then calls `Layer._reinitialize()` on every layer the walk of `_nodes_and_models` reaches (Parameter: `ParameterImpl.reinitialize()`; BatchNorm: its statistics; KerasFunction: a copy from config), once per Keras layer.
- `build()` makes two Keras models over the same layers: `model._keras_model` for training (reading `model._train_inputs`), whose outputs include the sources and targets of every minimizer (targets computed from data by the graph itself), and `model._keras_inference_model`, with the declared outputs and only the inputs they read (`model._inference_inputs`). History and printers use the minimizer names.
