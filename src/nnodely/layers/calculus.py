from __future__ import annotations

import operator
from collections.abc import Callable
from enum import StrEnum
from functools import reduce
from typing import Any

import keras
import numpy as np

from nnodely.core.layer import Layer
from nnodely.core.shape import expand_to_rank, slice_axis
from nnodely.core.stream import Stream, _object_repr
from nnodely.layers.input import (
    Input,
    _check_history,
    _declared_seq,
    _validate_init,
)
from nnodely.layers.output import Output
from nnodely.layers.partitions import TimeSelect


# ======================================================================
# Integration
# ======================================================================
class IntegrationMethod(StrEnum):
    r"""The integration method of :class:`Integrate` and :class:`IntegrateStep`.

    A member is also the string of its value: ``IntegrationMethod.HEUN`` and
    ``"heun"`` are the same ``method``. Messages, reprs, printed tables and
    saved models write the string.

    Every method is an explicit Runge-Kutta method of fixed step, as the
    fixed-step solvers ode1 to ode5 of Simulink. A method of several stages
    evaluates the rate of a state again at states inside the step: a rollout
    does it for the state of an :class:`Integrate`.

    Attributes
    ----------
    EULER
        ``"euler"``: one stage, first order (ode1).
    HEUN
        ``"heun"``: two stages, second order (ode2).
    BOGACKI_SHAMPINE
        ``"bogacki_shampine"``: three stages, third order (ode3).
    RUNGE_KUTTA_4
        ``"runge_kutta_4"``: four stages, fourth order (ode4), the classical
        Runge-Kutta method.
    DORMAND_PRINCE_5
        ``"dormand_prince_5"``: six stages, fifth order (ode5).

    See Also
    --------
    Integrate : The integral of a rate, one step at a time.
    IntegrateStep : The integral of a rate along a window, or one step.

    Notes
    -----
    With the rate :math:`x' = f(x)` and the time step :math:`\Delta t`, a
    method of :math:`s` stages computes

    .. math::

        k_1 = f(x_n), \qquad
        k_i = f\left(x_n + \Delta t \sum_{j<i} a_{ij} k_j\right)

        x_{n+1} = x_n + \Delta t \sum_{i=1}^{s} b_i k_i

    with the coefficients :math:`a_{ij}` and :math:`b_i` of the method:

    * ``EULER``: :math:`b = (1)`.
    * ``HEUN``: :math:`a_{21} = 1`, :math:`b = (1/2, 1/2)`.
    * ``BOGACKI_SHAMPINE``: :math:`a_{21} = 1/2`, :math:`a_{32} = 3/4`,
      :math:`b = (2/9, 1/3, 4/9)`.
    * ``RUNGE_KUTTA_4``: :math:`a_{21} = a_{32} = 1/2`, :math:`a_{43} = 1`,
      :math:`b = (1/6, 1/3, 1/3, 1/6)`.
    * ``DORMAND_PRINCE_5``: the tableau of Dormand and Prince, the solution of
      fifth order of ode45.

    Basic Examples
    --------------
    >>> from nnodely import IntegrationMethod
    >>> IntegrationMethod.RUNGE_KUTTA_4 == "runge_kutta_4"
    True
    >>> [method.value for method in IntegrationMethod]
    ['euler', 'heun', 'bogacki_shampine', 'runge_kutta_4', 'dormand_prince_5']

    .. versionadded:: 2.0
    .. versionchanged:: 2.1
       The methods of several stages, which replace ``Ode``. ``"rectangular"``
       and ``"trapezoidal"`` are removed.
    """

    EULER = "euler"
    HEUN = "heun"
    BOGACKI_SHAMPINE = "bogacki_shampine"
    RUNGE_KUTTA_4 = "runge_kutta_4"
    DORMAND_PRINCE_5 = "dormand_prince_5"


#: The Butcher tableau of each method: one row of the coefficients a for
#: every stage after the first, then the weights b. Adding an explicit method
#: is one member of IntegrationMethod and one entry. BOGACKI_SHAMPINE and
#: DORMAND_PRINCE_5 are the solutions of order 3 and 5 of SciPy's RK23 and
#: RK45, the ode3 and ode5 of Simulink.
_TABLEAUX: dict[
    IntegrationMethod, tuple[tuple[tuple[float, ...], ...], tuple[float, ...]]
] = {
    IntegrationMethod.EULER: ((), (1.0,)),
    IntegrationMethod.HEUN: (((1.0,),), (1 / 2, 1 / 2)),
    IntegrationMethod.BOGACKI_SHAMPINE: (
        ((1 / 2,), (0.0, 3 / 4)),
        (2 / 9, 1 / 3, 4 / 9),
    ),
    IntegrationMethod.RUNGE_KUTTA_4: (
        ((1 / 2,), (0.0, 1 / 2), (0.0, 0.0, 1.0)),
        (1 / 6, 1 / 3, 1 / 3, 1 / 6),
    ),
    IntegrationMethod.DORMAND_PRINCE_5: (
        (
            (1 / 5,),
            (3 / 40, 9 / 40),
            (44 / 45, -56 / 15, 32 / 9),
            (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
            (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
        ),
        (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
    ),
}


def _stages(method: IntegrationMethod) -> int:
    """The number of times ``method`` evaluates the rate in a step."""
    return len(_TABLEAUX[method][1])


def _weighted_sum(coefficients, increments, index):
    """The ``index``-th increment of every stage, weighted, zero weights
    left out."""
    terms = [
        stage[index] if coefficient == 1.0 else coefficient * stage[index]
        for coefficient, stage in zip(coefficients, increments)
        if coefficient
    ]
    return reduce(operator.add, terms)


def _integration_step(
    method: IntegrationMethod,
    start: list,
    first: list,
    euler_update: Callable[[list], list],
    fraction: float = 1.0,
) -> list:
    """The states ``fraction`` of a step after ``start`` by ``method``.

    ``first`` is the Euler update of every state from ``start``, the stage
    the step model was already evaluated at; ``euler_update(states)`` is the
    same from other states, evaluating the step model again. The step model
    computes ``state + dt * rate``, so the increment of a stage, ``dt``
    times its rate, is its update minus the state it starts from: the step
    needs neither the rate nor ``dt``, which may be a stream. A substep of
    ``fraction * dt`` scales every increment by ``fraction``.
    """

    def increment(update, state):
        difference = update - state
        return difference if fraction == 1.0 else fraction * difference

    rows, weights = _TABLEAUX[method]
    increments = [[increment(update, state) for update, state in zip(first, start)]]
    for row in rows:
        stage = [
            state + _weighted_sum(row, increments, index)
            for index, state in enumerate(start)
        ]
        updates = euler_update(stage)
        increments.append(
            [increment(update, state) for update, state in zip(updates, stage)]
        )
    return [
        state + _weighted_sum(weights, increments, index)
        for index, state in enumerate(start)
    ]


def _validate_dt(dt, owner: str = "IntegrateStep") -> float:
    """The time step, a positive number."""
    if isinstance(dt, bool) or not isinstance(dt, (int, float)):
        raise TypeError(f"{owner}: dt must be a number, got {type(dt).__name__}.")
    if dt <= 0:
        raise ValueError(f"{owner}: dt must be positive, got {dt}.")
    return float(dt)


def _validate_step(dt, owner: str) -> float | Stream:
    """The time step of an integral: a positive number, or a stream."""
    if isinstance(dt, Stream):
        return dt
    if isinstance(dt, bool) or not isinstance(dt, (int, float)):
        raise TypeError(
            f"{owner}: dt must be a number or a stream, got {type(dt).__name__}."
        )
    return _validate_dt(dt, owner)


def _validate_method(method, owner: str) -> IntegrationMethod:
    """``method``, a member or its string, as the member."""
    if isinstance(method, Stream):
        raise TypeError(
            f"{owner} is configured first and called on the rate, like every "
            f"other layer: {owner}(dt=..., method=...)(rate)."
        )
    try:
        return IntegrationMethod(method)
    except ValueError:
        names = sorted(member.value for member in IntegrationMethod)
        raise ValueError(
            f"{owner}: method must be one of {names}, got {method!r}."
        ) from None


def _validate_substeps(substeps, owner: str) -> int:
    """The substeps a step is integrated in, a positive integer."""
    if (
        isinstance(substeps, bool)
        or not isinstance(substeps, (int, np.integer))
        or substeps < 1
    ):
        raise ValueError(
            f"{owner}: substeps is the number of equal parts a step is "
            f"integrated in, a positive integer; got {substeps!r}."
        )
    return int(substeps)


def _history_and_signal(owner: str, inputs, history: tuple[str, ...]) -> list:
    """The predecessors of a layer called as ``layer(signal)`` or
    ``layer(*history, signal)``: the signal, then what it starts from, up to
    the ``history`` it reads, in that order. A number is made a Constant."""
    if len(inputs) == 1 and isinstance(inputs[0], (list, tuple)):
        inputs = tuple(inputs[0])
    if not 1 <= len(inputs) <= len(history) + 1:
        given = ", ".join((*history, "signal"))
        raise TypeError(
            f"{owner} is called on the signal, or on {given} - the samples "
            f"before the first, then the signal - {owner}(...)({given}); got "
            f"{len(inputs)} arguments."
        )
    *before, signal = inputs
    values = []
    for value, name in zip(before, history):
        if not isinstance(value, Stream):
            value = Stream._coerce_operand(_validate_init(owner, value, name))
        values.append(value)
    return [signal, *values]


def _quadrature_matrix(window_length: int, dt: float) -> np.ndarray:
    """The running integral as the matrix that applies it to a whole window
    at once: entry ``(j, i)`` is the weight of rate sample ``j`` in the
    integral at sample ``i``, ``dt`` for every ``j`` up to ``i``. A single
    matmul, the same shape of operation as the derivative's banded stencil,
    which the exporters convert without a scan.

    Sample ``i`` of the rate is the rate *of the interval ending at* ``i``,
    the interval a backward difference produced it from.
    """
    return np.triu(np.full((window_length, window_length), dt, dtype=np.float32))


@keras.saving.register_keras_serializable(package="nnodely")
class IntegrateImpl(keras.layers.Layer):
    """Running integral of a window by the Euler rule, one integrated sample
    per rate sample.

    Called on the rate, then the initial condition if given, then the time
    step when it is a stream: ``dt`` is None then.
    """

    def __init__(self, dt, axis, name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.dt = None if dt is None else float(dt)
        self.axis = int(axis)

    def build(self, input_shape):
        shapes = (
            input_shape if isinstance(input_shape[0], (list, tuple)) else [input_shape]  # type: ignore[list-item]
        )
        window_length = int(shapes[0][self.axis])
        # A step given as a stream multiplies the sums in call.
        operator = _quadrature_matrix(
            window_length, 1.0 if self.dt is None else self.dt
        )
        self.operator = self.add_weight(
            name="operator",
            shape=operator.shape,
            initializer=keras.initializers.Constant(operator),  # type: ignore[arg-type]
            trainable=False,
            dtype="float32",
        )
        super().build(input_shape)

    def call(self, inputs):
        x, *history = inputs if isinstance(inputs, (list, tuple)) else [inputs]
        tw_axis = self.axis

        result = keras.ops.tensordot(x, self.operator, axes=[[tw_axis], [0]])  # type: ignore[arg-type]
        # tensordot appends the window axis; put it back where tw belongs.
        # The axis is addressed from the front because a negative index
        # survives tracing as a negative permutation, which ONNX rejects.
        last_axis = len(result.shape) - 1
        if last_axis != tw_axis:
            result = keras.ops.moveaxis(result, last_axis, tw_axis)

        # An initial condition or a step may leave out the sequence axes, and
        # a scalar one the dim size: they broadcast along both.
        rank = len(result.shape)
        if self.dt is None:
            result = result * expand_to_rank(history.pop(), rank)
        if history:
            result = result + expand_to_rank(history[0], rank)
        return result

    def compute_output_shape(self, input_shape):
        if isinstance(input_shape[0], (list, tuple)):
            return tuple(input_shape[0])
        return tuple(input_shape)

    def get_config(self):
        config = super().get_config()
        config.update({"dt": self.dt, "axis": self.axis})
        return config


class IntegrateStep(Layer):
    r"""Running integral of a rate along its window: one value per sample.

    Syntax
    ------
    ``IntegrateStep(dt=dt)(rate)``
        The integral of ``rate`` at every sample of its window, from zero.
    ``IntegrateStep(dt=dt)(init, rate)``
        The same, from ``init``, the value of the integral before the window.
    ``x.feedback(IntegrateStep(dt=dt, method=method)(x, rate))``
        One step of ``method`` for the state ``x`` of a rollout, of rate
        ``rate``: what :class:`Integrate` writes with ``state=x``.

    The window keeps its length: sample ``i`` of the result is the integral
    at the end of the interval of sample ``i`` of the rate. On a longer
    window, the layer gives the whole integrated trajectory in one pass, with
    no rollout. On a window of one sample, it is one integration step, the
    state update ``IntegrateStep(dt=dt)(v, a)``, :math:`v + \Delta t \, a`.

    For one rate sample per step of a rollout, :meth:`Modely.loop`, or a
    :class:`Loop` body, use :class:`Integrate`, which keeps the integral from
    one step to the next.

    Parameters
    ----------
    dt : float or Stream, default 1.0
        The time between two samples:

        * a positive number;
        * a stream of one sample and one feature, such as an Input with
          ``tw=1`` or a :class:`Parameter`, read from data or learned.

        Nothing infers it from the data. The integral is in the unit of
        ``rate`` times the unit of ``dt``.
    method : IntegrationMethod or str, default IntegrationMethod.EULER
        The integration method, a member of :class:`IntegrationMethod` or its
        string. Along a window the rate is known at the samples alone, so the
        layer integrates it by the Euler rule. A method of several stages
        evaluates the rate inside a step: it applies to a window of one
        sample, the update of the state ``x`` the layer is called on,
        ``x.feedback(IntegrateStep(dt=dt, method=method)(x, rate))``, which a
        rollout integrates by its stages.
    substeps : int, default 1
        The number of equal parts a rollout integrates the step of a state
        in, each one step of ``method`` of ``dt / substeps``. Like a method
        of several stages, it applies to a window of one sample, the update
        of a state.
    name : str, optional
        The name of the layer. The default is ``IntegrateStep`` followed by a
        number.

    Call arguments
    --------------
    init : Stream or float, optional
        The value of the integral before the window. It is zero when left
        out. It is one sample: a number, a :class:`Parameter` or a
        :class:`Constant` without a window, or a stream with ``T=1``. Its
        features are a scalar or those of ``rate``, and its sequence is none
        or that of ``rate``.
    rate : Stream
        A stream with a window, ``Shape(S, T, D)``.

    Returns
    -------
    Stream
        The shape of ``rate``: ``Shape(S, T, D)`` gives ``Shape(S, T, D)``.
        For example, ``Input("a", tw=50)`` gives
        ``Shape(S=(), T=50, D=(1,))``.

    Raises
    ------
    ValueError
        If ``method`` is not one of :class:`IntegrationMethod` ("method must
        be one of"), if ``dt`` is not positive ("dt must be positive"), if
        ``rate`` has no window ("acts on the window of its stream"), if a
        method of several stages is given a window of more than one sample
        ("by the Euler rule only"), if ``substeps`` is not a positive integer
        ("substeps is the number") or is given a window of more than one
        sample ("in one step per sample"), if ``init`` is not one sample of the
        features and sequence of ``rate`` ("init holds the samples before
        the first"), or if a stream ``dt`` is not one sample of one feature
        ("dt is one sample").
    TypeError
        If ``dt`` is not a number or a stream, if the layer is called before
        it is configured, ``IntegrateStep(rate)``, or if it is called on more
        than two streams ("is called on the signal, or on init, signal").

    See Also
    --------
    Integrate : The same integral, one step at a time.
    DerivativeStep : The time derivative along a window, its inverse.
    IntegrationMethod : The integration methods.

    Notes
    -----
    With :math:`r_0, \dots, r_{T-1}` the rate from the oldest sample to the
    newest and :math:`y_{-1}` = ``init``, sample :math:`i` of the result is

    .. math:: y_i = y_{i-1} + \Delta t \, r_i

    Sample :math:`r_i` is the rate of the interval that ends at sample
    :math:`i`, the interval the backward difference of
    :class:`DerivativeStep` computes it from. So the layer inverts
    ``DerivativeStep`` exactly, with the same ``init``. The integral is a
    linear map of the rate, of the initial value and of a stream ``dt``, so
    gradients flow through it to all of them.

    Basic Examples
    --------------
    The velocity of an acceleration sampled every 0.5 s, from rest:

    >>> import keras
    >>> import numpy as np
    >>> from nnodely import DerivativeStep, Input, IntegrateStep, Modely, Output
    >>> a = Input("a", tw=4)
    >>> v = IntegrateStep(dt=0.5)(a)
    >>> model = Modely("velocity", inputs=[a], outputs=[Output("v", v)]).build()
    >>> window = np.array([[[2.0], [4.0], [6.0], [8.0]]])
    >>> keras.ops.convert_to_numpy(model({"a": window})["v"]).ravel()
    array([ 1.,  3.,  6., 10.], dtype=float32)

    Scope
    -----
    Every feature and every step of a sequence is integrated along its own
    window:

    >>> IntegrateStep(dt=0.5)(Input("w", dim=3, seq=5, tw=4)).shape
    Shape(S=(5,), T=4, D=(3,))

    On a window of one sample, the layer is one state update,
    :math:`v + \Delta t \, a`:

    >>> velocity = Input("velocity", tw=1)
    >>> acceleration = Input("acceleration", tw=1)
    >>> IntegrateStep(dt=0.5)(velocity, acceleration).shape
    Shape(S=(), T=1, D=(1,))

    Options
    -------
    ``init`` is the value before the window:

    >>> model = Modely(
    ...     "from_one", inputs=[a], outputs=[Output("v", IntegrateStep(dt=0.5)(1.0, a))]
    ... ).build()
    >>> keras.ops.convert_to_numpy(model({"a": window})["v"]).ravel()
    array([ 2.,  4.,  7., 11.], dtype=float32)

    ``dt`` can be a stream, here read from data:

    >>> h = Input("h", tw=1)
    >>> model = Modely(
    ...     "step_size", inputs=[a, h], outputs=[Output("v", IntegrateStep(dt=h)(a))]
    ... ).build()
    >>> keras.ops.convert_to_numpy(model({"a": window, "h": np.array([[[0.25]]])})["v"]).ravel()
    array([0.5, 1.5, 3. , 5. ], dtype=float32)

    ``method`` integrates the update of a state by the stages of a rollout.
    The decay :math:`x' = -x` from 1, with 0.5 s steps of
    ``RUNGE_KUTTA_4``, follows :math:`e^{-t}` to five digits:

    >>> from nnodely import IntegrationMethod
    >>> x = Input("x", tw=1)
    >>> rk4 = IntegrationMethod.RUNGE_KUTTA_4
    >>> x_next = x.feedback(IntegrateStep(dt=0.5, method=rk4)(x, -1.0 * x))
    >>> decay = Modely("decay", inputs=[x], outputs=[Output("x", x_next)]).loop(seq=3).build()
    >>> np.round(keras.ops.convert_to_numpy(decay({"x": np.ones((1, 3, 1, 1))})["x"]).ravel(), 4)
    array([0.6068, 0.3682, 0.2234], dtype=float32)

    ``name`` names the layer:

    >>> IntegrateStep(dt=0.5, name="speed")(a).name
    'speed'

    Applications
    ------------
    The position of a body from a window of 50 accelerations, in one pass:

    >>> acceleration_window = Input("acceleration_window", tw=50)
    >>> v_window = IntegrateStep(dt=0.01)(acceleration_window)
    >>> x_window = IntegrateStep(dt=0.01)(v_window)
    >>> x_window.shape
    Shape(S=(), T=50, D=(1,))

    The state update of a model declared one step at a time, where
    ``velocity`` holds the value at the previous step:

    >>> v_next = velocity.feedback(IntegrateStep(dt=0.01)(velocity, acceleration))

    Properties & Relations
    ----------------------
    The layer inverts :class:`DerivativeStep` with the same ``init``:

    >>> y = Input("y", tw=4)
    >>> back = IntegrateStep(dt=0.5)(3.0, DerivativeStep(dt=0.5)(3.0, y))
    >>> model = Modely("inverse", inputs=[y], outputs=[Output("y", back)]).build()
    >>> samples = np.array([[[1.0], [2.0], [4.0], [7.0]]])
    >>> keras.ops.convert_to_numpy(model({"y": samples})["y"]).ravel()
    array([1., 2., 4., 7.], dtype=float32)

    Possible Issues
    ---------------
    The rate needs a window. Declare one on the Input:

    >>> IntegrateStep(dt=0.5)(Input("thrust"))
    Traceback (most recent call last):
        ...
    ValueError: ...acts on the window of its stream, and 'thrust' has none...
    >>> IntegrateStep(dt=0.5)(Input("thrust", tw=1)).shape
    Shape(S=(), T=1, D=(1,))

    A method of several stages integrates one sample per step:

    >>> IntegrateStep(dt=0.5, method=rk4)(a)
    Traceback (most recent call last):
        ...
    ValueError: ...integrates a window of 4 samples by the Euler rule only...

    .. versionadded:: 2.0
    .. versionchanged:: 2.1
       ``dt`` comes first and can be a stream. The methods of several stages,
       and ``substeps``, integrate the update of a state; ``"trapezoidal"`` and the rate before
       the window are removed.
    """

    def __init__(
        self,
        dt: float | Stream = 1.0,
        method: IntegrationMethod | str = IntegrationMethod.EULER,
        substeps: int = 1,
        name: str | None = None,
    ):
        self._method = _validate_method(method, "IntegrateStep")
        self._substeps = _validate_substeps(substeps, "IntegrateStep")
        # A step given as a stream is the last predecessor of every call, and
        # None in the settings: a node the layer makes, or loads, reads it
        # there.
        self._dt_stream = dt if isinstance(dt, Stream) else None
        self._dt = (
            None
            if dt is None or self._dt_stream is not None
            else _validate_step(dt, "IntegrateStep")
        )
        super().__init__(
            name=name, dt=self._dt, method=self._method.value, substeps=self._substeps
        )

    # ------------------------------------------------------------------
    # Symbolic graph logic
    # ------------------------------------------------------------------
    def __call__(self, *inputs):
        if self._dt is None and self._dt_stream is None:
            raise TypeError(f"{self.name}: dt must be a number or a stream, got None.")
        # What the integral starts from is a predecessor like any other,
        # after the rate and before a step given as a stream, so that it is
        # reconnected the same way when reloading.
        preds = _history_and_signal("IntegrateStep", inputs, ("init",))
        if self._dt_stream is not None:
            preds.append(self._dt_stream)
        return super().__call__(preds)

    # ------------------------------------------------------------------
    # Shape logic
    # ------------------------------------------------------------------
    def output_shape(self, *inputs):
        rate, *history = inputs
        if not isinstance(rate, Stream):
            raise TypeError(
                f"{self.name}: IntegrateStep expects a Stream input, got "
                f"{type(rate).__name__}."
            )
        self._needs_window(rate)
        if rate.tw != 1 and self._method != IntegrationMethod.EULER:
            raise ValueError(
                f"{self.name}: IntegrateStep integrates a window of {rate.tw} "
                "samples by the Euler rule only: the rate is known at the "
                f"samples, and {self._method.value!r} reads it inside a step. "
                "Use method='euler', or Integrate one sample per step "
                "of a rollout."
            )
        if rate.tw != 1 and self._substeps != 1:
            raise ValueError(
                f"{self.name}: IntegrateStep integrates a window of {rate.tw} "
                "samples in one step per sample: the rate is known at the "
                f"samples, and {self._substeps} substeps read it inside a step. "
                "Leave substeps out, or Integrate one sample per step of a "
                "rollout."
            )
        if self._dt_stream is not None:
            dt = history.pop()
            _check_history(self.name, dt, rate, 1, "dt")
            if tuple(dt.dim) != (1,):
                raise ValueError(
                    f"{self.name}: dt is one sample of one feature, the time "
                    f"step; {dt.name!r} has dim {tuple(dt.dim)}."
                )
        for value in history:
            _check_history(self.name, value, rate, 1)
        # One integrated sample per rate sample: the result stays aligned with
        # the signal it came from.
        return rate.shape

    # ------------------------------------------------------------------
    # Keras layer logic
    # ------------------------------------------------------------------
    def build_layer(self):
        return IntegrateImpl(dt=self._dt, axis=self.shape.tw_axis, name=self.name)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, config: dict, preds=None):
        # The predecessors were serialized as the layer reads them: the rate,
        # the value before the window, then a step given as a stream.
        config, preds = dict(config), list(preds or [])
        if config.get("dt") is None and preds:
            config["dt"] = preds.pop()
        layer = cls(**config)
        return layer(*preds[1:], *preds[:1]) if preds else layer


class Integrate:
    r"""Integral of a rate one step at a time, in a rollout or a Loop body.

    Syntax
    ------
    ``Integrate(dt)(rate)``
        The integral of ``rate`` at the end of each step, from zero.
    ``Integrate(dt, init=y0)(rate)``
        The same, from ``y0``, the integral before the first step.
    ``Integrate(dt, method=method, state=x)(rate)``
        The state ``x`` one step later, of rate ``rate``, which may read
        ``x``: the equation :math:`x' = f(x)`, integrated by ``method``.
    ``Integrate(dt, method=method, state=x, hidden=True, init=x0)(rate)``
        The same, ``x`` a hidden state that starts from ``x0``.

    The rate is one sample per step, ``T=1``. The integral is a state: an
    Input fed back with the result. The rollout of :meth:`Modely.loop`, or the
    :class:`Loop` whose body holds the layer, feeds it back with its other
    states, in one rollout.

    Without ``state``, the layer makes the state, a hidden Input named
    ``<name>_<rate>``: :attr:`Modely.inputs` lists it as not declared. With
    ``state=x``, the state is the Input ``x``, which the rate can read. The
    layer is then ``x.feedback(IntegrateStep(dt=dt, method=method)(x, rate),
    init=init, hidden=hidden)``: declared by default, as a feedback is.

    A method of several stages, such as ``RUNGE_KUTTA_4``, evaluates the
    rate inside the step. The rollout does it: at every stage it evaluates
    the step model with the states of these Integrates moved inside the
    step, then combines the stages.

    Parameters
    ----------
    dt : float or Stream, default 1.0
        The time between two steps:

        * a positive number;
        * a stream of one sample and one feature, such as an Input with
          ``tw=1`` or a :class:`Parameter`, read from data at every step or
          learned.

        Every Integrate and :class:`Derivative` of a rollout has the same
        ``dt``.
    method : IntegrationMethod or str, default IntegrationMethod.EULER
        The integration method, a member of :class:`IntegrationMethod` or its
        string.
    init : Stream or float, optional
        The integral before the first step, for a hidden state only. It is
        zero when left out. It can be a number, a :class:`Parameter`, a
        :class:`Constant`, or an Input of one sample, whose first step is
        read. Its features are a scalar or those of ``rate``, and its
        sequence is none or that of ``rate``. A Loop cannot give it another.
    state : Input, optional
        The Input the layer integrates, with the dim and the sequence of
        ``rate``. It has one sample, ``tw=1``. With ``EULER`` it may have a
        window, which the step shifts: the integral starts from its newest
        sample. Without it the layer makes a hidden state of its own.
    hidden : bool, default False
        With ``state`` only: whether ``state`` is a hidden state, the
        model's own memory, which starts from ``init``. ``False``: the model
        that reads it declares it, and it starts from its data, or from the
        ``init`` of a Loop.
    substeps : int, default 1
        The number of equal parts the rollout integrates each step in, each
        one step of ``method`` of ``dt / substeps``, with the inputs held. It
        keeps a fast equation stable at the step of the data. Every Integrate
        whose rate reads the state has the same ``substeps``.
    name : str, optional
        The name of the stream the layer returns. A state the layer makes is
        named after it. A second call of the same object, without ``state``,
        integrates with a state of its own: its result is named
        ``<name>_2``. The default name is ``Integrate`` followed by a number.

    Call arguments
    --------------
    rate : Stream
        One sample per step, ``Shape(S, 1, D)``. The call takes it alone or in
        a list of one.

    Returns
    -------
    Stream
        The shape of ``rate``, ``Shape(S, 1, D)``: the integral at the end of
        this step. For example, ``Input("a", tw=1)`` gives
        ``Shape(S=(), T=1, D=(1,))``. As an output of a rollout it is a
        trajectory, one value per step.

    Raises
    ------
    ValueError
        At the declaration or the call, if:

        * ``dt`` is not positive, or ``method`` not one of
          :class:`IntegrationMethod` ("method must be one of");
        * ``substeps`` is not a positive integer ("substeps is the number");
        * ``init`` is given to a declared state ("only a hidden state takes
          an init"), or ``hidden`` without ``state``;
        * ``state`` has a window of several samples and ``method`` several
          stages, or ``substeps`` ("evaluates the rate inside the step");
        * ``rate`` has no window ("acts on the window of its stream") or more
          than one sample ("takes one rate sample per step");
        * ``init`` is not one sample of the features and sequence of
          ``rate``;
        * the layer, with ``state``, is called again ("integrates its state
          once").

        At the rollout (:meth:`Modely.loop`, :class:`Loop`), if two Integrates
        or Derivatives have different ``dt`` ("advances every state by one
        time step"), or if, with a method of several stages or substeps:

        * the result is read in the step by another stream than an output
          ("exists only once every stage is computed");
        * the rate reads the state of an Integrate of another method, or
          other substeps ("keeps its value at the start of the step");
        * ``dt`` is computed from an integrated state.

        Called, trained, validated or exported without a rollout, a model
        whose step integrates by a method of several stages, or in substeps
        ("needs the stages of a rollout").
    TypeError
        If ``dt`` is not a number or a stream, if ``init`` is not a stream,
        a number or None, if ``state`` is not an Input, or if ``rate`` is
        not a stream.

    See Also
    --------
    IntegrateStep : The same integral along a window.
    IntegrationMethod : The integration methods.
    Derivative : The derivative one step at a time, its inverse.
    Modely.loop : The rollout of a model declared one step at a time.
    Loop : The rollout of a one-step model.

    Notes
    -----
    At step :math:`k`, with :math:`y_{-1}` = ``init``, the result is, with
    ``EULER``:

    .. math:: y_k = y_{k-1} + \Delta t \, r_k

    With ``state=x`` the rate is :math:`r = f(x)`, and a method of
    :math:`s` stages gives the step of :class:`IntegrationMethod`. The
    rollout evaluates the step model once per stage. During the stages:

    * the inputs keep their value of the step;
    * the states of a :meth:`Input.feedback`, of a :class:`Derivative` and
      of the Integrates of another method keep their value at the start of
      the step;
    * the outputs take their value at the first stage, the start of the
      step, but the result of an Integrate, which is its value at the end.

    With ``substeps=n`` the rollout takes :math:`n` steps of the method of
    :math:`\Delta t / n` each, the inputs held. With ``EULER`` alone and no
    substeps, there is one stage, and the step is the step model.

    Basic Examples
    --------------
    The velocity of an acceleration given one sample per step, every 0.5 s,
    from rest:

    >>> import keras
    >>> import numpy as np
    >>> from nnodely import (
    ...     Input, Integrate, IntegrateStep, IntegrationMethod, Loop, Modely, Output
    ... )
    >>> a = Input("a", tw=1)
    >>> v = Integrate(dt=0.5, name="v")(a)
    >>> model = Modely("velocity", inputs=[a], outputs=[Output("v", v)]).loop().build()
    >>> steps = np.array([2.0, 4.0, 6.0, 8.0]).reshape(1, 4, 1, 1)
    >>> keras.ops.convert_to_numpy(model({"a": steps})["v"]).ravel()
    array([ 1.,  3.,  6., 10.], dtype=float32)

    The state is an Input of the model, named after the layer and the rate:

    >>> model.inputs[1].name
    'v_a'

    Options
    -------
    ``init`` can be an Input of the step: its first step is read, here 1.0.

    >>> v0 = Input("v0", tw=1)
    >>> v = Integrate(dt=0.5, init=v0)(a)
    >>> model = Modely("from_v0", inputs=[a, v0], outputs=[Output("v", v)]).loop().build()
    >>> start = np.array([1.0, 9.0, 9.0, 9.0]).reshape(1, 4, 1, 1)
    >>> keras.ops.convert_to_numpy(model({"a": steps, "v0": start})["v"]).ravel()
    array([ 2.,  4.,  7., 11.], dtype=float32)

    ``state`` gives the Input to integrate, which the rate reads, and
    ``method`` the method. The decay :math:`x' = -x` by ``HEUN``, from the
    first step of the data of ``x``, 1.0:

    >>> x = Input("x", tw=1)
    >>> x_next = Integrate(dt=0.5, method=IntegrationMethod.HEUN, state=x)(-1.0 * x)
    >>> decay = Modely("decay", inputs=[x], outputs=[Output("x", x_next)]).loop(seq=3).build()
    >>> keras.ops.convert_to_numpy(decay({"x": np.ones((1, 3, 1, 1))})["x"]).ravel()
    array([0.625     , 0.390625  , 0.24414062], dtype=float32)

    ``hidden=True`` makes ``state`` the model's own, which starts from
    ``init``:

    >>> y, u = Input("y", tw=1), Input("u", tw=1)
    >>> y_next = Integrate(dt=0.5, state=y, hidden=True, init=2.0)(u)
    >>> model = Modely("hidden", inputs=[u], outputs=[Output("y", y_next)]).loop().build()
    >>> keras.ops.convert_to_numpy(model({"u": np.ones((1, 3, 1, 1))})["y"]).ravel()
    array([2.5, 3. , 3.5], dtype=float32)

    ``substeps`` integrates each step in equal parts. The fast decay
    :math:`q' = -30 q` by ``EULER`` in 0.1 s steps grows, -2, 4, -8; in
    2 substeps of 0.05 s it decays:

    >>> q = Input("q", tw=1)
    >>> q_next = Integrate(dt=0.1, substeps=2, state=q)(-30.0 * q)
    >>> fast = Modely("fast", inputs=[q], outputs=[Output("q", q_next)]).loop(seq=3).build()
    >>> keras.ops.convert_to_numpy(fast({"q": np.ones((1, 3, 1, 1))})["q"]).ravel()
    array([0.25    , 0.0625  , 0.015625], dtype=float32)

    ``dt`` can be a stream, here one step per sample of data:

    >>> h = Input("h", tw=1)
    >>> v = Integrate(dt=h)(a)
    >>> model = Modely("irregular", inputs=[a, h], outputs=[Output("v", v)]).loop().build()
    >>> times = np.array([0.5, 0.25, 0.5, 0.25]).reshape(1, 4, 1, 1)
    >>> keras.ops.convert_to_numpy(model({"a": steps, "h": times})["v"]).ravel()
    array([1., 2., 5., 7.], dtype=float32)

    ``name`` names the result:

    >>> Integrate(dt=0.5, name="speed")(a).name
    'speed'

    Applications
    ------------
    A mass pushed by a force, :math:`p' = v` and :math:`v' = F / m`, by
    ``RUNGE_KUTTA_4``: exact under a force constant over the step, where
    ``EULER`` lags one step behind on the position.

    >>> from nnodely import Parameter
    >>> force = Input("force", tw=1)
    >>> p, w = Input("p", tw=1), Input("w", tw=1)
    >>> mass = Parameter("mass", value=2.0)
    >>> rk4 = IntegrationMethod.RUNGE_KUTTA_4
    >>> p_next = Integrate(dt=0.5, method=rk4, state=p)(w)
    >>> w_next = Integrate(dt=0.5, method=rk4, state=w)(force / mass)
    >>> body = Modely(
    ...     "mass", inputs=[force, p, w], outputs=[Output("p", p_next), Output("w", w_next)]
    ... ).loop().build()
    >>> rest = np.zeros((1, 4, 1, 1))
    >>> result = body({"force": np.full((1, 4, 1, 1), 4.0), "p": rest, "w": rest})
    >>> np.round(keras.ops.convert_to_numpy(result["p"]).ravel(), 4)
    array([0.25, 1.  , 2.25, 4.  ], dtype=float32)

    The same mass in a one-step model rolled out by a :class:`Loop`. The Loop
    finds the state of the layer in its body, and needs no ``feedback``:

    >>> speed = Integrate(dt=0.5, name="speed")(force / 2.0)
    >>> body = Modely("push_step", inputs=[force], outputs=[Output("speed", speed)])
    >>> forces = Input("forces", seq=3, tw=1)
    >>> rollout = Modely(
    ...     "push", inputs=[forces], outputs=[Output("speed", Loop(f=body)(forces))]
    ... ).build()
    >>> pushes = np.array([4.0, 8.0, 12.0]).reshape(1, 3, 1, 1)
    >>> keras.ops.convert_to_numpy(rollout({"forces": pushes})["speed"]).ravel()
    array([1., 3., 6.], dtype=float32)

    Properties & Relations
    ----------------------
    The same samples give the same values as :class:`IntegrateStep` on a
    window:

    >>> window = Input("window", tw=4)
    >>> v_window = IntegrateStep(dt=0.5)(window)
    >>> model = Modely("window", inputs=[window], outputs=[Output("v", v_window)]).build()
    >>> keras.ops.convert_to_numpy(model({"window": steps.reshape(1, 4, 1)})["v"]).ravel()
    array([ 1.,  3.,  6., 10.], dtype=float32)

    Built as a plain :class:`Modely`, which has no steps, the layer reads
    ``init`` as the integral before it: :math:`1 + 0.5 \cdot 2`.

    >>> v = Integrate(dt=0.5, init=1.0)(a)
    >>> model = Modely("one_step", inputs=[a], outputs=[Output("v", v)]).build()
    >>> keras.ops.convert_to_numpy(model({"a": np.array([[[2.0]]])})["v"])
    array([[[2.]]], dtype=float32)

    Possible Issues
    ---------------
    The layer reads one sample per step. Integrate a window with
    :class:`IntegrateStep`:

    >>> Integrate(dt=0.5)(Input("long", tw=4))
    Traceback (most recent call last):
        ...
    ValueError: ...Integrate takes one rate sample per step, but the rate carries 4 time samples...

    A method of several stages needs a rollout to evaluate its stages:

    >>> model = Modely("one_rk4_step", inputs=[x], outputs=[Output("x", x_next)]).build()
    >>> model({"x": np.ones((1, 1, 1))})
    Traceback (most recent call last):
        ...
    ValueError: ...needs the stages of a rollout...

    Inside the step, the result of such an Integrate is only an output: read
    the state instead.

    >>> z = Input("z", tw=1)
    >>> z_next = Integrate(dt=0.5, method=rk4, state=z)(-1.0 * z)
    >>> Modely("doubled", inputs=[z], outputs=[Output("z", 2.0 * z_next)]).loop()
    Traceback (most recent call last):
        ...
    ValueError: ...exists only once every stage is computed...

    Only a hidden state takes an ``init``:

    >>> Integrate(dt=0.5, state=Input("q", tw=1), init=1.0)
    Traceback (most recent call last):
        ...
    ValueError: Integrate: only a hidden state takes an init...

    .. versionadded:: 2.0
    .. versionchanged:: 2.1
       ``state``, ``hidden``, ``substeps``, ``dt`` as a stream, and the
       methods of several stages, which replace ``Ode``. ``init_rate`` and the trapezoidal
       method are removed.
    """

    def __init__(
        self,
        dt: float | Stream = 1.0,
        method: IntegrationMethod | str = IntegrationMethod.EULER,
        init: Stream | float | None = None,
        state: Input | None = None,
        hidden: bool = False,
        substeps: int = 1,
        name: str | None = None,
    ):
        from nnodely.core.dag import _next_name

        self._dt = _validate_step(dt, "Integrate")
        self._method = _validate_method(method, "Integrate")
        self._substeps = _validate_substeps(substeps, "Integrate")
        self._init = _validate_init("Integrate", init)
        if state is not None and not isinstance(state, Input):
            got = (
                f"the computed stream {state.name!r}"
                if isinstance(state, Stream)
                else f"a {type(state).__name__}"
            )
            raise TypeError(
                f"Integrate: state must be the Input the rate reads and "
                f"Integrate feeds back, got {got}. Declare "
                "it, x = Input('x', tw=1), and give state=x; to integrate a "
                "rate that does not read its integral, leave state out."
            )
        if state is None and hidden:
            raise ValueError(
                "Integrate: hidden=True needs state=. hidden says whether the "
                "Input given as state is left out of the inputs of the model; "
                "without state, Integrate makes a hidden state of its own, "
                "which starts from init. Give state=x with hidden=True, or "
                "leave hidden out."
            )
        if state is not None and init is not None and not hidden:
            raise ValueError(
                f"Integrate: only a hidden state takes an init, and the state "
                f"{state.name!r} is declared (hidden=False, the default): it "
                "starts from its data, or from the init of a Loop. Give "
                "hidden=True to start it from init, "
                "Integrate(..., state=x, hidden=True, init=x0), or leave init "
                "out."
            )
        if state is not None and state.tw is None:
            raise ValueError(
                f"Integrate: the state {state.name!r} has no window, "
                f"{state.shape}, and a state holds its value at a step as one "
                "sample. Declare the Input with tw=1."
            )
        if (
            state is not None
            and state.tw != 1
            and _stages(self._method) * self._substeps > 1
        ):
            raise ValueError(
                f"Integrate: the state {state.name!r} has a window of "
                f"{state.tw} samples, and {_solver_name(self._method, self._substeps)} "
                "evaluates the rate inside the step, between the samples the "
                "window holds. Declare the Input with tw=1, or integrate it by "
                "method='euler' without substeps, which evaluates the "
                "rate once a step."
            )
        self._state = state
        self._hidden = hidden
        self.name = _next_name("Integrate") if name is None else name
        self._calls = 0

    def __repr__(self) -> str:
        return _object_repr(
            self,
            name=self.name,
            dt=self._dt,
            method=self._method.value,
            init=self._init,
            state=self._state,
            hidden=self._hidden,
            substeps=self._substeps,
        )

    def __call__(self, rate):
        if isinstance(rate, (list, tuple)):
            if len(rate) != 1:
                raise ValueError(
                    f"{self.name}: Integrate integrates one rate, got {len(rate)}."
                )
            rate = rate[0]
        if not isinstance(rate, Stream):
            raise TypeError(
                f"{self.name}: Integrate expects a Stream, got {type(rate).__name__}."
            )
        if rate.tw is None:
            raise ValueError(
                f"{self.name}: Integrate acts on the window of its stream, and "
                f"{rate.name!r} has none, {rate.shape}. Declare the Input with a "
                "window, tw=1 for one sample per step."
            )
        if rate.tw != 1:
            raise ValueError(
                f"{self.name}: Integrate takes one rate sample per step, but the "
                f"rate carries {rate.tw} time samples. Integrate a time window "
                "with IntegrateStep."
            )
        if isinstance(self._init, Stream):
            _check_history(self.name, self._init, rate, 1)

        if self._state is not None:
            if self._calls:
                raise ValueError(
                    f"{self.name}: Integrate integrates its state "
                    f"{self._state.name!r} once, and it is called again: a "
                    "state has one rate. Integrate another state with another "
                    "Integrate."
                )
            self._calls += 1
            state = self._state
            # A state with a window starts from its newest sample, and the
            # feedback shifts the result into the window.
            start = state if state.tw == 1 else TimeSelect(-1)(state)
            value = IntegrateStep(
                dt=self._dt,
                method=self._method,
                substeps=self._substeps,
                name=self.name,
            )(start, rate)
            return state.feedback(value, init=self._init, hidden=self._hidden)

        # Every call integrates a rate of its own, so each has its own state.
        self._calls += 1
        call_name = self.name if self._calls == 1 else f"{self.name}_{self._calls}"
        # Named after the rate it integrates, as the Input a hand-written
        # feedback would read it from.
        integral = Input(
            f"{call_name}_{rate.name}", dim=rate.dim, seq=_declared_seq(rate), tw=1
        )
        integral._hidden = True
        value = IntegrateStep(
            dt=self._dt, method=self._method, substeps=self._substeps, name=call_name
        )(integral, rate)
        return integral._feed_back(value, init=self._init)


def _method_of(node) -> IntegrationMethod:
    """The method of an IntegrateStep node, made by the layer or loaded."""
    return IntegrationMethod(node._properties["method"])


def _substeps_of(node) -> int:
    """The substeps of an IntegrateStep node; one for a node saved without."""
    return int(node._properties.get("substeps", 1))


def _evaluations(node) -> int:
    """How many times a rollout evaluates the step for an IntegrateStep
    node: the stages of its method in every substep."""
    return _stages(_method_of(node)) * _substeps_of(node)


def _solver_name(method: IntegrationMethod, substeps: int) -> str:
    """A method and its substeps, as the errors name them."""
    if substeps == 1:
        return repr(method.value)
    return f"{method.value!r} in {substeps} substeps"


def _step_dt(node) -> float | Stream:
    """The time step of a node of IntegrateStep or DerivativeStep: its number,
    or the stream it reads last."""
    dt = node._properties["dt"]
    return node._preds[-1] if dt is None else dt


def _integrated_solver(state, update) -> tuple[IntegrationMethod, int] | None:
    """The method and the substeps ``update`` integrates ``state`` with, when
    it is the step of an IntegrateStep called on ``state`` (or on its newest
    sample) as what it starts from: the state of an Integrate. None for any
    other update, a state of a feedback."""
    if not isinstance(update, IntegrateStep) or len(update._preds) < 2:
        return None
    start = update._preds[1]
    if start is state or (isinstance(start, TimeSelect) and start._preds[0] is state):
        return _method_of(update), _substeps_of(update)
    return None


def _reaches(roots, targets: dict[int, Any]):
    """The first node of ``targets``, keyed by id, that ``roots`` are
    computed from, walking their predecessors; None if none is."""
    seen: set[int] = set()
    stack = list(roots)
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if id(node) in targets:
            return targets[id(node)]
        stack.extend(node._preds)
    return None


def _check_integration(
    pairs: list,
    nodes: list,
    same: Callable[[Any, Any], bool],
    who: str,
) -> None:
    """Refuse a rollout whose integrated states cannot advance together.

    ``pairs`` are the states of the rollout with the stream each is fed back
    with, ``nodes`` the graph of its step model, ``same`` tells whether two
    streams of the step are one, and ``who`` names the rollout in the errors.
    """
    integrated = {
        id(state): (state, update, solver)
        for state, update in pairs
        if (solver := _integrated_solver(state, update)) is not None
    }

    # Every state advances by one time step: the step of an Integrate, or of
    # the DerivativeStep that reads the past a Derivative keeps.
    states = {id(state) for state, _ in pairs}
    steps = [(state, update) for state, update, _ in integrated.values()] + [
        (node._preds[1], node)
        for node in nodes
        if isinstance(node, DerivativeStep)
        and len(node._preds) > 1
        and id(node._preds[1]) in states
    ]
    for (state, step), (other, other_step) in zip(steps, steps[1:]):
        dt, other_dt = _step_dt(step), _step_dt(other_step)
        streams = isinstance(dt, Stream), isinstance(other_dt, Stream)
        if streams == (True, True) and same(dt, other_dt):
            continue
        if streams == (False, False) and dt == other_dt:
            continue
        shown = [
            value.name if isinstance(value, Stream) else value
            for value in (dt, other_dt)
        ]
        raise ValueError(
            f"{who} advances every state by one time step, and the step of "
            f"{state.name!r} is {shown[0]!r}, that of {other.name!r} "
            f"{shown[1]!r}. Give every Integrate and Derivative of the step "
            "the same dt."
        )

    staged = {
        key: (state, update, solver)
        for key, (state, update, solver) in integrated.items()
        if _evaluations(update) > 1
    }
    updates = {id(update) for _, update, _ in integrated.values()}

    # A method of several stages, or substeps, integrates only the update of
    # a state: an IntegrateStep of one elsewhere would take one Euler step.
    for node in nodes:
        if (
            isinstance(node, IntegrateStep)
            and _evaluations(node) > 1
            and id(node) not in updates
        ):
            raise ValueError(
                f"{who}: {node.name!r} integrates by "
                f"{_solver_name(_method_of(node), _substeps_of(node))}, which a "
                "rollout evaluates for the update of a state alone, "
                "Integrate(dt=..., method=..., state=x)(rate). Give it a state, "
                "or integrate it by method='euler' without substeps."
            )

    readers: dict[int, list] = {}
    for node in nodes:
        for pred in node._preds:
            readers.setdefault(id(pred), []).append(node)
    others = {key: (state, solver) for key, (state, _, solver) in integrated.items()}
    for state, update, solver in staged.values():
        shown_solver = _solver_name(*solver)
        # The result is the value at the end of the step: only the output the
        # rollout replaces with it reads it.
        reader = next(
            (
                node
                for node in readers.get(id(update), [])
                if not isinstance(node, Output)
            ),
            None,
        )
        if reader is not None:
            owner = next((s for s, u, _ in integrated.values() if u is reader), None)
            shown = (
                f"the Integrate of {owner.name!r}"
                if owner is not None
                else repr(reader.name)
            )
            raise ValueError(
                f"{who}: {shown} reads the result of the Integrate of "
                f"{state.name!r}, its value at the end of the step by "
                f"{shown_solver}, which exists only once every stage is "
                f"computed. Read the state {state.name!r} instead, or, to read "
                f"that value within the step, integrate {state.name!r} by "
                "method='euler' without substeps, as every Integrate "
                "whose rate reads it."
            )
        outputs = [
            node for node in readers.get(id(update), []) if isinstance(node, Output)
        ]
        if len(outputs) > 1:
            raise ValueError(
                f"{who}: the result of the Integrate of {state.name!r} is "
                f"given as {len(outputs)} outputs, "
                f"{sorted(node.name for node in outputs)}, and the rollout "
                f"gives its value at the end of the step by {shown_solver} "
                "to one only. Give it as one output."
            )
        rate = update._preds[0]
        found = _reaches(
            [rate],
            {key: value for key, value in others.items() if value[1] != solver},
        )
        if found is not None:
            other, other_solver = found
            raise ValueError(
                f"{who}: the rate of {state.name!r}, integrated by "
                f"{shown_solver}, reads {other.name!r}, integrated by "
                f"{_solver_name(*other_solver)}. During the stages of "
                f"{shown_solver}, {other.name!r} keeps its value at the "
                f"start of the step, so {state.name!r} would be integrated by "
                "the Euler rule. Integrate both by one method, in the same "
                "substeps."
            )
        dt = _step_dt(update)
        if isinstance(dt, Stream):
            found = _reaches([dt], others)
            if found is not None:
                raise ValueError(
                    f"{who}: the time step {dt.name!r} of {state.name!r} is "
                    f"computed from the integrated state {found[0].name!r}, "
                    "which moves during the stages of the step: compute it "
                    "from inputs and other states, or integrate by "
                    "method='euler' without substeps."
                )


# ======================================================================
# Differentiation
# ======================================================================
# ----------------------------------------------------------------------
# Finite-difference stencils
# ----------------------------------------------------------------------
def _stencil_coefficients(poly_order: int, dt: float) -> np.ndarray:
    """Weights of the backward difference of order ``poly_order``.

    They give the slope, at the newest sample, of the polynomial of degree
    ``poly_order`` through the ``poly_order + 1`` newest samples. This is the
    backward differentiation formula: ``(-1, 1)/dt`` for 1, ``(1, -4, 3)/(2
    dt)`` for 2, ``(-2, 9, -18, 11)/(6 dt)`` for 3, each exact on a polynomial
    of its degree. The weights are ordered oldest -> newest, as the samples of
    a window are.
    """
    offsets = np.arange(-poly_order, 1, dtype=np.float64)
    design = np.vander(offsets, poly_order + 1, increasing=True)
    # Row 1 of the inverse gives the polynomial's coefficient of t: its slope
    # at the newest sample, t = 0.
    return np.linalg.inv(design)[1] / float(dt)


def _difference_matrix(coefficients, window_length: int) -> np.ndarray:
    """The stencil as the matrix that applies it to a whole window at once.

    Sliding the stencil over a window is a banded matrix product, the
    discrete differentiation operator of the window. So the layer runs as a
    single matmul rather than a scan, and differentiates (and exports) like
    any other linear operation.
    """
    past = len(coefficients) - 1
    matrix = np.zeros((past + window_length, window_length), dtype=np.float32)
    for column in range(window_length):
        for offset, coefficient in enumerate(coefficients):
            matrix[column + offset, column] = coefficient
    return matrix


# ----------------------------------------------------------------------
# Finite difference with respect to time
# ----------------------------------------------------------------------
@keras.saving.register_keras_serializable(package="nnodely")
class TimeDerivativeImpl(keras.layers.Layer):
    """Causal finite difference of a whole window, one derivative per sample.

    The stencil needs ``len(coefficients) - 1`` samples of history to produce
    the oldest derivative of the window; they come from the initial condition
    (a second input) or are taken as zero. Prepending them and applying the
    banded operator matrix makes the layer a single matmul over the padded
    window.
    """

    def __init__(
        self,
        coefficients,
        axis: int,
        init_tw: int = 1,
        name=None,
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.coefficients = tuple(float(c) for c in coefficients)
        self.axis = int(axis)
        self.init_tw = int(init_tw)

    @property
    def past(self) -> int:
        """Samples of history the stencil reads before the window's first."""
        return len(self.coefficients) - 1

    def build(self, input_shape):
        shapes = (
            input_shape if isinstance(input_shape[0], (list, tuple)) else [input_shape]  # type: ignore[list-item]
        )
        window_length = int(shapes[0][self.axis])
        operator = _difference_matrix(self.coefficients, window_length)
        self.operator = self.add_weight(
            name="operator",
            shape=operator.shape,
            initializer=keras.initializers.Constant(operator),  # type: ignore[arg-type]
            trainable=False,
            dtype="float32",
        )
        super().build(input_shape)

    def call(self, inputs):
        if isinstance(inputs, (list, tuple)):
            x, init = inputs[0], inputs[1] if len(inputs) > 1 else None
        else:
            x, init = inputs, None
        tw_axis = self.axis

        # One sample of zeros shaped like the window's first: it both stands
        # in for a missing initial condition and gives a given one the axes it
        # may be broadcasting over: a scalar initial condition carries no dim
        # size, and one may leave out the sequence axes.
        reference = keras.ops.zeros_like(slice_axis(x, tw_axis, slice(0, 1)))
        if init is None:
            history = reference
        else:
            history = expand_to_rank(init, len(reference.shape)) + reference
        if self.init_tw != self.past:
            history = keras.ops.repeat(history, self.past, axis=tw_axis)

        padded = keras.ops.concatenate([history, x], axis=tw_axis)
        result = keras.ops.tensordot(padded, self.operator, axes=[[tw_axis], [0]])  # type: ignore[arg-type]
        # tensordot appends the window axis; put it back where tw belongs.
        # The axis is addressed from the front because a negative index
        # survives tracing as a negative permutation, which ONNX rejects.
        last_axis = len(result.shape) - 1
        if last_axis == tw_axis:  # nothing follows tw, so it already is
            return result
        return keras.ops.moveaxis(result, last_axis, tw_axis)

    def compute_output_shape(self, input_shape):
        if isinstance(input_shape[0], (list, tuple)):
            return tuple(input_shape[0])
        return tuple(input_shape)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "coefficients": self.coefficients,
                "axis": self.axis,
                "init_tw": self.init_tw,
            }
        )
        return config


# ----------------------------------------------------------------------
# Symbolic layers
# ----------------------------------------------------------------------
class _FiniteDifference(Layer):
    """What :class:`DerivativeStep` and :class:`Derivative` share: the time
    step ``dt``, the backward difference of order ``poly_order``, and the
    initial condition ``init``, the sample(s) just before the first one
    differentiated.
    """

    def __init__(
        self,
        dt: float = 1.0,
        poly_order: int = 1,
        name: str | None = None,
        **properties,
    ):
        layer = type(self).__name__
        self._dt = _validate_dt(dt, layer)
        if (
            isinstance(poly_order, bool)
            or not isinstance(poly_order, (int, np.integer))
            or poly_order < 1
        ):
            raise ValueError(
                f"{layer}: poly_order is the degree of the polynomial through "
                "the poly_order + 1 newest samples, a positive integer; got "
                f"{poly_order!r}."
            )
        self._poly_order = int(poly_order)
        super().__init__(
            name=name, dt=self._dt, poly_order=self._poly_order, **properties
        )

    # ------------------------------------------------------------------
    # Symbolic graph logic
    # ------------------------------------------------------------------
    @property
    def _past(self) -> int:
        """Samples of history the stencil needs before the first one."""
        return self._poly_order

    def _coefficients(self) -> np.ndarray:
        return _stencil_coefficients(self._poly_order, self._dt)

    # ------------------------------------------------------------------
    # Shape logic
    # ------------------------------------------------------------------
    def _check_function(self, function):
        if not isinstance(function, Stream):
            raise TypeError(
                f"{self.name}: {type(self).__name__} expects a Stream input, got "
                f"{type(function).__name__}."
            )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, config: dict, preds=None):
        # The initial condition was serialized after the signal, so it is
        # rebuilt with the rest of the graph: the layer is called on it, then
        # on the signal.
        layer = super().from_config(config)
        return layer(*preds[1:], *preds[:1]) if preds else layer


class DerivativeStep(_FiniteDifference):
    r"""Time derivative of a stream along its window: one derivative per sample.

    Syntax
    ------
    ``DerivativeStep(dt)(x)``
        The derivative of ``x`` at every sample of its window, with ``x``
        zero before the window.
    ``DerivativeStep(dt)(init, x)``
        The same, with ``init`` the value of ``x`` before the window.
    ``DerivativeStep(dt, poly_order=n)(x)``
        A backward difference that reads the ``n`` samples before each one.
    ``DerivativeStep(dt)(DerivativeStep(dt)(x))``
        The second derivative.

    Each sample of the result is a backward finite difference: it reads that
    sample of ``x`` and the ones before it, never a later one. The window
    keeps its length, so the result stays aligned with ``x``. The first
    samples of the window read ``init`` in place of the samples before it.

    For one sample per step of a rollout, :meth:`Modely.loop`, or a
    :class:`Loop` body, use :class:`Derivative`. For the derivative with
    respect to an Input, use :class:`Gradient`.

    Parameters
    ----------
    dt : float, default 1.0
        The time between two samples, a positive number. Nothing infers it
        from the data. The derivative is in the unit of ``x`` per unit of
        ``dt``.
    poly_order : int, default 1
        The degree of the polynomial through the ``poly_order + 1`` newest
        samples: each derivative is its slope at the newest one. Any positive
        integer is accepted. The common ones are:

        * ``1``: :math:`(x_i - x_{i-1}) / \Delta t`, exact on a line.
        * ``2``: exact on a parabola.
        * ``3``: exact on a cubic.

        A higher order is more accurate on smooth signals, but amplifies
        noise more. Keep ``1`` for measured signals.
    name : str, optional
        The name of the layer. The default is ``DerivativeStep`` followed by
        a number.

    Call arguments
    --------------
    init : Stream or float, optional
        The value of ``x`` before the window. It is zero when left out. It
        can be:

        * a number, or a :class:`Parameter` or :class:`Constant` without a
          window: one sample;
        * a stream of one sample, ``T=1``, repeated for every sample the
          stencil reads;
        * a stream of ``poly_order`` samples, oldest first.

        Its features are a scalar or those of ``x``, and its sequence is none
        or that of ``x``. An Input needs a window, ``tw=1`` for one sample.
    x : Stream
        A stream with a window, ``Shape(S, T, D)``.

    Returns
    -------
    Stream
        The shape of ``x``: ``Shape(S, T, D)`` gives ``Shape(S, T, D)``. For
        example, a window of 4 samples of 3 features in a sequence of 5,
        ``Shape(S=(5,), T=4, D=(3,))``, gives the same shape.

    Raises
    ------
    ValueError
        If ``dt`` is not positive ("dt must be positive"), if ``poly_order`` is not a positive integer, if ``x`` has
        no window ("acts on the window of its stream"), or if ``init`` has
        another number of samples, features or sequence ("init holds the
        samples before the first").
    TypeError
        If ``dt`` is not a number, if the layer is called before it is
        configured, ``DerivativeStep(x)``, or if it is called on more than
        two streams ("is called on the signal, or on init, signal").

    See Also
    --------
    Derivative : The same derivative, one step at a time.
    IntegrateStep : The running integral along a window, its inverse.
    Gradient : The derivative with respect to an Input.

    Notes
    -----
    With :math:`x_0, \dots, x_{T-1}` the window from the oldest sample to the
    newest, and :math:`p` = ``poly_order``, the samples
    :math:`x_{-p}, \dots, x_{-1}` come from ``init``. The three common
    orders, :math:`p` = 1, 2, 3, are:

    .. math::

        \dot x_i = \frac{x_i - x_{i-1}}{\Delta t}

        \dot x_i = \frac{3 x_i - 4 x_{i-1} + x_{i-2}}{2 \Delta t}

        \dot x_i = \frac{11 x_i - 18 x_{i-1} + 9 x_{i-2} - 2 x_{i-3}}{6 \Delta t}

    Order :math:`p` is the slope at :math:`x_i` of the polynomial of degree
    :math:`p` through :math:`x_{i-p}, \dots, x_i`, so it is exact on such a
    polynomial. White noise of standard deviation :math:`\sigma` on ``x``
    becomes noise of about :math:`1.4\sigma/\Delta t`,
    :math:`2.5\sigma/\Delta t` and :math:`3.8\sigma/\Delta t` on the
    derivative, for :math:`p` = 1, 2, 3. No order smooths: filter a noisy
    signal before differentiating it.

    The derivative is a linear map of ``x`` and ``init``, so gradients flow
    through it to both.

    Basic Examples
    --------------
    The velocity of a position sampled every 0.5 s. The first sample reads
    zero before the window:

    >>> import keras
    >>> import numpy as np
    >>> from nnodely import DerivativeStep, Input, IntegrateStep, Modely, Output
    >>> x = Input("x", tw=4)
    >>> v = DerivativeStep(dt=0.5)(x)
    >>> model = Modely("velocity", inputs=[x], outputs=[Output("v", v)]).build()
    >>> window = np.array([[[1.0], [2.0], [4.0], [7.0]]])
    >>> keras.ops.convert_to_numpy(model({"x": window})["v"]).ravel()
    array([2., 2., 4., 6.], dtype=float32)

    Scope
    -----
    Every feature and every step of a sequence is differentiated along its
    own window:

    >>> DerivativeStep(dt=0.5)(Input("w", dim=3, seq=5, tw=4)).shape
    Shape(S=(5,), T=4, D=(3,))

    ``init`` is a number, a stream of one sample, or a stream of
    ``poly_order`` samples, oldest first:

    >>> x0 = Input("x0", tw=1)
    >>> DerivativeStep(dt=0.5)(x0, x).shape
    Shape(S=(), T=4, D=(1,))

    Options
    -------
    ``init`` is the value before the window. From 1.0, the first derivative
    is :math:`(1 - 1) / 0.5`:

    >>> v = DerivativeStep(dt=0.5)(1.0, x)
    >>> model = Modely("from_one", inputs=[x], outputs=[Output("v", v)]).build()
    >>> keras.ops.convert_to_numpy(model({"x": window})["v"]).ravel()
    array([0., 2., 4., 6.], dtype=float32)

    ``poly_order=2`` reads two samples before each one. Here ``init`` holds
    both, oldest first: 0.0, then 0.5. The first derivative is
    :math:`(3 \cdot 1 - 4 \cdot 0.5 + 0) / 1`:

    >>> past = Input("past", tw=2)
    >>> v2 = DerivativeStep(dt=0.5, poly_order=2)(past, x)
    >>> model = Modely("second", inputs=[x, past], outputs=[Output("v", v2)]).build()
    >>> result = model({"x": window, "past": np.array([[[0.0], [0.5]]])})
    >>> keras.ops.convert_to_numpy(result["v"]).ravel()
    array([1. , 2.5, 5. , 7. ], dtype=float32)

    ``name`` names the layer:

    >>> DerivativeStep(dt=0.5, name="velocity")(x).name
    'velocity'

    Applications
    ------------
    The velocity and the acceleration of a measured position, over the same
    window of 10 samples:

    >>> position = Input("position", tw=10)
    >>> velocity = DerivativeStep(dt=0.01)(position)
    >>> acceleration = DerivativeStep(dt=0.01)(velocity)
    >>> acceleration.shape
    Shape(S=(), T=10, D=(1,))

    Properties & Relations
    ----------------------
    :class:`IntegrateStep` with the same ``init`` gives ``x`` back, with
    ``poly_order=1``:

    >>> back = IntegrateStep(dt=0.5)(3.0, DerivativeStep(dt=0.5)(3.0, x))
    >>> model = Modely("inverse", inputs=[x], outputs=[Output("x", back)]).build()
    >>> keras.ops.convert_to_numpy(model({"x": window})["x"]).ravel()
    array([1., 2., 4., 7.], dtype=float32)

    Possible Issues
    ---------------
    A stream without a window cannot be differentiated in time. Declare a
    window on the Input:

    >>> DerivativeStep(dt=0.5)(Input("speed"))
    Traceback (most recent call last):
        ...
    ValueError: ...acts on the window of its stream, and 'speed' has none...
    >>> DerivativeStep(dt=0.5)(Input("speed", tw=5)).shape
    Shape(S=(), T=5, D=(1,))

    ``init`` holds one sample, or the ``poly_order`` samples the stencil
    reads, and no other number:

    >>> DerivativeStep(dt=0.5)(Input("three", tw=3), x)
    Traceback (most recent call last):
        ...
    ValueError: ...init holds the samples before the first, a single sample; got 3.

    .. versionadded:: 2.0
    """

    def __init__(self, dt: float = 1.0, poly_order: int = 1, name: str | None = None):
        # Its own arguments only: one it does not take is refused, rather than
        # kept as a setting that changes nothing.
        super().__init__(dt=dt, poly_order=poly_order, name=name)

    def __call__(self, *inputs):
        # The initial condition is a predecessor like any other, after the
        # signal, so that it is reconnected the same way when reloading.
        return super().__call__(
            _history_and_signal("DerivativeStep", inputs, ("init",))
        )

    def output_shape(self, *inputs):
        function, *history = inputs
        self._check_function(function)
        self._needs_window(function)
        if history:
            _check_history(self.name, history[0], function, self._past)
        # One derivative per sample: the window is preserved, so the result
        # stays aligned with the signal it came from.
        return function.shape

    def build_layer(self):
        init_tw = 1
        if len(self._preds) > 1:
            init_node = self._preds[1]
            if isinstance(init_node, Stream):
                # A value without a window is one sample.
                init_tw = init_node.shape.tw or 1
        return TimeDerivativeImpl(
            coefficients=self._coefficients(),
            axis=self.shape.tw_axis,  # type: ignore[arg-type]
            init_tw=init_tw,
            name=self.name,
        )


class Derivative(_FiniteDifference):
    r"""Time derivative of a stream one step at a time, in a rollout or a Loop
    body.

    Syntax
    ------
    ``Derivative(dt)(x)``
        The derivative of ``x`` at each step, with ``x`` zero before the
        first step.
    ``Derivative(dt, init=x0)(x)``
        The same, with ``x0`` the value of ``x`` before the first step.
    ``Derivative(dt, poly_order=n)(x)``
        A backward difference that reads ``x`` at the ``n`` previous steps.
    ``Derivative(dt)(Derivative(dt)(x))``
        The second derivative.

    ``x`` is one sample per step, ``T=1``. The layer keeps the last
    ``poly_order`` samples of ``x`` from one step to the next. They are a
    state: an Input named ``<name>_<x>``, which the rollout of
    :meth:`Modely.loop` or the :class:`Loop` feeds back with its other
    states. It is not one of your Inputs: :attr:`Modely.inputs` lists it as
    not declared.

    The rule and the results are those of :class:`DerivativeStep` on a window
    of the same samples. Built as a plain :class:`Modely`, which has no steps,
    the layer reads ``init`` as the previous samples.

    Parameters
    ----------
    dt : float, default 1.0
        The time between two steps, a positive number.
    poly_order : int, default 1
        The degree of the backward difference, a positive integer, as in
        :class:`DerivativeStep`: ``1`` reads the previous step, ``2`` the
        two previous ones.
    init : Stream or float, optional
        The value of ``x`` before the first step. It is zero when left out,
        a signal at rest before the start. It can be:

        * a number, a :class:`Parameter` or a :class:`Constant`;
        * an Input of the step, whose first step is read: one sample,
          repeated, or ``poly_order`` samples, oldest first.

        Its features are a scalar or those of ``x``, and its sequence is none
        or that of ``x``. It is the only initial value of the state: a Loop
        cannot give it another.
    name : str, optional
        The name of the layer and of the stream it returns. The state is
        named ``<name>_<x>``. A second call of the same layer differentiates
        with a state of its own: its result is named ``<name>_2``, and its
        state ``<name>_2_<x>``. The default name is ``Derivative`` followed
        by a number.

    Call arguments
    --------------
    x : Stream
        One sample per step, ``Shape(S, 1, D)``. The call takes it alone or
        in a list of one.

    Returns
    -------
    Stream
        The shape of ``x``, ``Shape(S, 1, D)``: the derivative at this step.
        For example, ``Input("x", tw=1)`` gives ``Shape(S=(), T=1, D=(1,))``.
        As an output of a rollout it is a trajectory, one value per step.

    Raises
    ------
    ValueError
        If ``dt`` is not positive, if ``poly_order`` is not a
        positive integer, if ``x`` has no window ("acts on the window of its
        stream") or more than one sample ("takes one sample per step"), or if
        ``init`` has another number of samples, features or sequence ("init
        holds the samples before the first").
    TypeError
        If ``dt`` is not a number, if ``init`` is not a stream, a number or
        None, if ``x`` is not a stream, or if the layer is called before it
        is configured, ``Derivative(x)``.

    See Also
    --------
    DerivativeStep : The same derivative along a window.
    Integrate : The integral one step at a time, its inverse.
    Modely.loop : The rollout of a model declared one step at a time.
    Loop : The rollout of a one-step model.

    Notes
    -----
    At step :math:`k`, with :math:`p` = ``poly_order`` and
    :math:`x_{-p}, \dots, x_{-1}` from ``init``:

    .. math::

        \dot x_k = \frac{x_k - x_{k-1}}{\Delta t}

    for :math:`p = 1`. The higher orders are those of
    :class:`DerivativeStep`, with the step :math:`k` in place of the sample
    :math:`i`.

    Basic Examples
    --------------
    The velocity of a position given one sample per step, every 0.5 s. The
    first step reads zero before the start:

    >>> import keras
    >>> import numpy as np
    >>> from nnodely import (
    ...     Derivative, DerivativeStep, Input, Integrate, Modely, Output,
    ... )
    >>> x = Input("x", tw=1)
    >>> v = Derivative(dt=0.5, name="v")(x)
    >>> model = Modely("velocity", inputs=[x], outputs=[Output("v", v)]).loop().build()
    >>> steps = np.array([1.0, 2.0, 4.0, 7.0]).reshape(1, 4, 1, 1)
    >>> keras.ops.convert_to_numpy(model({"x": steps})["v"]).ravel()
    array([2., 2., 4., 6.], dtype=float32)

    The state is an Input of the model, named after the layer and ``x``:

    >>> model.inputs[1].name
    'v_x'

    Options
    -------
    ``init`` is the value before the first step, and ``poly_order=2`` reads
    two previous steps:

    >>> from_one = Derivative(dt=0.5, init=1.0, name="from_one")(x)
    >>> second = Derivative(dt=0.5, poly_order=2, name="second")(x)
    >>> model = Modely(
    ...     "options", inputs=[x],
    ...     outputs=[Output("from_one", from_one), Output("second", second)],
    ... ).loop().build()
    >>> result = model({"x": steps})
    >>> keras.ops.convert_to_numpy(result["from_one"]).ravel()
    array([0., 2., 4., 6.], dtype=float32)
    >>> keras.ops.convert_to_numpy(result["second"]).ravel()
    array([3., 2., 5., 7.], dtype=float32)

    ``init`` can be an Input of the step: its first step is read.

    >>> x0 = Input("x0", tw=1)
    >>> Derivative(dt=0.5, init=x0)(x).shape
    Shape(S=(), T=1, D=(1,))

    Applications
    ------------
    A damper force, :math:`F = -c\,\dot x`, in a model declared one step at a
    time:

    >>> damping = -0.8 * Derivative(dt=0.01)(Input("position", tw=1))

    Properties & Relations
    ----------------------
    The same samples give the same values as :class:`DerivativeStep` on a
    window:

    >>> w = Input("w", tw=4)
    >>> v_window = DerivativeStep(dt=0.5)(w)
    >>> model = Modely("window", inputs=[w], outputs=[Output("v", v_window)]).build()
    >>> keras.ops.convert_to_numpy(model({"w": steps.reshape(1, 4, 1)})["v"]).ravel()
    array([2., 2., 4., 6.], dtype=float32)

    :class:`Integrate` with the same ``init`` gives ``x`` back:

    >>> back = Integrate(dt=0.5, init=3.0)(Derivative(dt=0.5, init=3.0)(x))
    >>> model = Modely("inverse", inputs=[x], outputs=[Output("x", back)]).loop().build()
    >>> keras.ops.convert_to_numpy(model({"x": steps})["x"]).ravel()
    array([1., 2., 4., 7.], dtype=float32)

    Built as a plain :class:`Modely`, the step reads ``init`` as the previous
    sample: :math:`(3 - 1) / 0.5`.

    >>> model = Modely("one_step", inputs=[x], outputs=[Output("v", from_one)]).build()
    >>> keras.ops.convert_to_numpy(model({"x": np.array([[[3.0]]])})["v"])
    array([[[4.]]], dtype=float32)

    Possible Issues
    ---------------
    The layer reads one sample per step. Differentiate a window with
    :class:`DerivativeStep`:

    >>> Derivative(dt=0.5)(Input("long", tw=4))
    Traceback (most recent call last):
        ...
    ValueError: ...Derivative takes one sample per step, but the signal carries 4 time samples...
    >>> DerivativeStep(dt=0.5)(Input("long", tw=4)).shape
    Shape(S=(), T=4, D=(1,))

    .. versionadded:: 2.0
    """

    def __init__(
        self,
        dt: float = 1.0,
        poly_order: int = 1,
        init: Stream | float | None = None,
        name: str | None = None,
    ):
        self._init = _validate_init("Derivative", init)
        self._calls = 0
        super().__init__(
            dt=dt,
            poly_order=poly_order,
            name=name,
            init=self._init,
        )

    def __call__(self, function):
        if isinstance(function, (list, tuple)) and len(function) == 1:
            function = function[0]
        if not isinstance(function, Stream):
            raise TypeError(
                f"{self.name}: Derivative expects a Stream input, got "
                f"{type(function).__name__}."
            )
        self._needs_window(function)
        if function.tw != 1:
            raise ValueError(
                f"{self.name}: Derivative takes one sample per step, but the "
                f"signal carries {function.tw} time samples. Differentiate a "
                "time window with DerivativeStep."
            )
        if isinstance(self._init, Stream):
            _check_history(self.name, self._init, function, self._past)

        # Every call differentiates a signal of its own, so each has its own
        # past.
        self._calls += 1
        call_name = self.name if self._calls == 1 else f"{self.name}_{self._calls}"
        # Named after the signal whose past it holds.
        past = Input(
            f"{call_name}_{function.name}",
            dim=function.dim,
            seq=_declared_seq(function),
            tw=self._past,
        )
        past._hidden = True
        derivative = DerivativeStep(
            dt=self._dt, poly_order=self._poly_order, name=call_name
        )(past, function)
        past._feed_back(function, init=self._init)
        return derivative

    def build_layer(self):
        raise RuntimeError(
            f"{self.name}: a Derivative is the DerivativeStep it calls on an "
            "Input fed back with its signal, not a layer of its own."
        )
