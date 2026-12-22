"""Sets a :class:`~nnodely.Parameter` is kept inside while it is trained.

A constraint is given to a Parameter as ``Parameter(..., constraint=c)``. It
acts on the dim axes of the value: every sample of the window and every step
of the sequence is a set of its own. Its ``method`` says how training keeps
the value inside the set, see :class:`ConstraintMethod`.

The methods of a constraint take the value and ``dim_axes``. The value is
laid out as its Parameter holds it, ``(*S, T, *D)``. ``dim_axes`` are the
positions of the dim axes in the stream of the Parameter, whose batch is
axis 0: each is one more than in the value.

- ``dim=3`` gives ``(1,)``;
- ``dim=(3, 3)`` gives ``(1, 2)``;
- ``dim=(3, 3), tw=4`` gives ``(2, 3)``.

The Parameter passes them from its declaration: a constraint could not tell
them from the shape of the value alone. ``project`` and ``forward`` run in
the model, on float32 tensors, and are written with ``keras.ops``.
``inverse`` and ``contains`` run on the value the user gives, a NumPy array,
and are written with NumPy.
"""

import contextlib
import math
from enum import StrEnum
from typing import Literal

import keras
import numpy as np

from nnodely.core.shape import Shape

# The tolerance of ``contains`` on sums, norms and eigenvalues of values held
# as float32, relative to their scale.
_TOLERANCE = 1e-5
# Keeps a norm away from zero, where it has no gradient.
_TINY = 1e-12


def _tensor(x):
    """A NumPy constant as a float32 tensor: with Python operators a NumPy
    array does not combine with the tensors of every backend."""
    return keras.ops.convert_to_tensor(np.asarray(x, dtype=np.float32))


class ConstraintMethod(StrEnum):
    r"""How training keeps a Parameter inside the set of its constraint.

    A member is also the string of its value: ``ConstraintMethod.TRANSFORM``
    and ``"transform"`` are the same ``method``. Messages, reprs, printed
    tables and saved models write the string: the ``repr`` of a constraint
    and the table of ``model.parameters`` show ``method='transform'``.

    Attributes
    ----------
    PROJECT
        ``"project"``: the variable is the value. After every step of the
        optimizer, a value that left the set is moved back into it, to its
        nearest point (for :class:`Inertia`, to the nearest ``Σ``); a value
        inside is left as it is. The gradient does not
        know the constraint, and an optimum on the boundary is reached
        exactly.
    TRANSFORM
        ``"transform"``: the variable is a free ``z`` and the model uses
        ``w = f(z)``, smooth and always inside the set. Several ``z`` may
        give one value.
        The gradient flows through ``f``; an optimum on the boundary is
        reached only in the limit, as ``z`` grows without bound.

    See Also
    --------
    Constraint : The base of every constraint, and its methods.
    nnodely.Parameter : A trainable value, which takes a constraint.

    Basic Examples
    --------------
    >>> from nnodely import constraints as C
    >>> C.ConstraintMethod("transform") is C.ConstraintMethod.TRANSFORM
    True
    >>> C.Positive(1e-3, method=C.ConstraintMethod.TRANSFORM)
    Positive(eps=0.001, method='transform')
    >>> C.Positive(1e-3, method="transform")
    Positive(eps=0.001, method='transform')

    .. versionadded:: 2.1
    """

    PROJECT = "project"
    TRANSFORM = "transform"


def _validate_method(method, owner: str) -> ConstraintMethod:
    """``method``, a member or its string, as the member."""
    try:
        return ConstraintMethod(method)
    except ValueError:
        names = sorted(member.value for member in ConstraintMethod)
        raise ValueError(
            f"{owner}: method must be one of {names}, got {method!r}."
        ) from None


class Constraint:
    """The base of the constraints of :mod:`nnodely.constraints`: the
    methods they share.

    A Parameter takes the constraints of this module alone: a constraint of
    your own, a subclass of this one, is refused.

    Every constraint keeps the ``method`` it was given, and implements the
    methods it needs:

    - ``project``, for ``ConstraintMethod.PROJECT``;
    - ``forward`` and ``inverse``, for ``ConstraintMethod.TRANSFORM``;
    - ``contains``, which checks a value the user gives;
    - ``check``, which refuses a dim the set has no meaning for.

    ``project`` and ``forward`` are written with ``keras.ops``: they run in
    the model, on every backend. ``inverse`` and ``contains`` take a NumPy
    array, the value the user gives, and are written with NumPy.

    Parameters
    ----------
    method : ConstraintMethod or str, default ConstraintMethod.PROJECT
        How training keeps the value inside the set: the member or its
        string, ``"project"`` or ``"transform"``.

    Attributes
    ----------
    methods : tuple of ConstraintMethod
        The methods the constraint implements: both, but for
        :class:`SpectralNorm`, which only projects.
    method : ConstraintMethod
        The method it was given.

    Raises
    ------
    ValueError
        If ``method`` is not a :class:`ConstraintMethod` ("method must be
        one of"), or if the constraint does not implement it ("cannot keep
        a value inside its set").

    See Also
    --------
    ConstraintMethod : How training keeps the value inside the set.
    Interval : A constraint: every value between two bounds.
    nnodely.Parameter : A trainable value, which takes a constraint.

    Basic Examples
    --------------
    >>> from nnodely import constraints as C
    >>> transformed = C.Interval(0.0, 1.0, method=C.ConstraintMethod.TRANSFORM)
    >>> transformed.method
    <ConstraintMethod.TRANSFORM: 'transform'>
    >>> C.SpectralNorm().methods
    (<ConstraintMethod.PROJECT: 'project'>,)

    Possible Issues
    ---------------
    A ``method`` the constraint does not implement is refused:

    >>> C.SpectralNorm(method=C.ConstraintMethod.TRANSFORM)
    Traceback (most recent call last):
        ...
    ValueError: SpectralNorm cannot keep a value inside its set by method 'transform': use method='project'.

    A constraint of your own is refused by the Parameter:

    >>> import keras
    >>> from nnodely import Parameter
    >>> class AtMost(C.Constraint):
    ...     def project(self, w, dim_axes):
    ...         return keras.ops.minimum(w, 1.0)
    >>> Parameter("capped", value=0.5, constraint=AtMost())
    Traceback (most recent call last):
        ...
    TypeError: Parameter 'capped': constraint is a constraint of nnodely.constraints, ... A constraint of your own is not supported.

    .. versionadded:: 2.1
    """

    methods: tuple[ConstraintMethod, ...] = (
        ConstraintMethod.PROJECT,
        ConstraintMethod.TRANSFORM,
    )

    def __init__(self, method: ConstraintMethod | str = ConstraintMethod.PROJECT):
        name = type(self).__name__
        self.method = _validate_method(method, name)
        if self.method not in self.methods:
            supported = " or ".join(repr(m.value) for m in self.methods)
            raise ValueError(
                f"{name} cannot keep a value inside its set by method "
                f"{self.method.value!r}: use method={supported}."
            )

    def check(self, owner: str, shape: Shape) -> None:
        """Raise unless the set has a meaning for a Parameter of ``shape``.

        The Parameter calls it once, when it is declared. The base accepts
        every shape.

        Parameters
        ----------
        owner : str
            The Parameter, as the message names it: ``"Parameter 'k'"``.
        shape : Shape
            The shape of the Parameter. ``shape.dim`` is its dim, a tuple.

        Raises
        ------
        ValueError
            For a dim the set has no meaning for. The message starts with
            ``owner`` and says how to declare the dim.
        """

    def project(self, w, dim_axes: tuple[int, ...]):
        """``w`` moved back into the set, for ``ConstraintMethod.PROJECT``:
        to its nearest point, or near it (:class:`Inertia` takes the nearest
        ``Σ``). A value inside stays as it is.

        The optimizer calls it after every step of training.

        Parameters
        ----------
        w : float32 tensor
            The value, ``(*S, T, *D)``.
        dim_axes : tuple of int
            The positions of the dim axes, counted with the batch as axis 0.

        Returns
        -------
        float32 tensor
            The value inside the set, laid out as ``w``.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement project: use method='transform'."
        )

    def forward(self, z, dim_axes: tuple[int, ...]):
        """The value ``f(z)`` inside the set, for
        ``ConstraintMethod.TRANSFORM``.

        The model computes it at every call, so the gradient flows through
        it.

        Parameters
        ----------
        z : float32 tensor
            The free variable, laid out as the value.
        dim_axes : tuple of int
            The positions of the dim axes, counted with the batch as axis 0.

        Returns
        -------
        float32 tensor
            The value, laid out as ``z``.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement forward: use method='project'."
        )

    def inverse(self, w: np.ndarray, dim_axes: tuple[int, ...]) -> np.ndarray:
        """A ``z`` whose ``f(z)`` is ``w``, for
        ``ConstraintMethod.TRANSFORM``.

        The Parameter calls it on the value given, and
        ``assign`` on the value assigned.

        Parameters
        ----------
        w : numpy.ndarray
            The value.
        dim_axes : tuple of int
            The positions of the dim axes, counted with the batch as axis 0.

        Returns
        -------
        numpy.ndarray
            ``z``, laid out as ``w``. It is not finite for a value that no
            ``z`` gives: on the boundary of the set, or a rotation by half a
            turn.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement inverse: use method='project'."
        )

    def contains(self, w: np.ndarray, dim_axes: tuple[int, ...]) -> bool:
        """Whether ``w`` is inside the set.

        The Parameter checks the value given with it, and
        ``assign`` the value assigned.

        Parameters
        ----------
        w : numpy.ndarray
            The value.
        dim_axes : tuple of int
            The positions of the dim axes, counted with the batch as axis 0.

        Returns
        -------
        bool
            ``True`` when the value is inside the set.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement contains.")

    def get_config(self) -> dict:
        return {"method": str(self.method)}

    @classmethod
    def from_config(cls, config: dict):
        return cls(**config)

    def __repr__(self) -> str:
        config = self.get_config()
        method = ConstraintMethod(config.pop("method"))
        arguments = [f"{key}={value!r}" for key, value in config.items()]
        if method is not ConstraintMethod.PROJECT:
            arguments.append(f"method={method.value!r}")
        return f"{type(self).__name__}({', '.join(arguments)})"


def _saved(constraint: Constraint | None) -> dict | None:
    """A constraint as a saved config holds it: its class name and its
    config."""
    if constraint is None:
        return None
    return {"class_name": type(constraint).__name__, "config": constraint.get_config()}


def _loaded(saved: dict) -> Constraint:
    """The constraint a saved config holds."""
    return _CONSTRAINTS[saved["class_name"]].from_config(saved["config"])


# How nnodely runs the model it traces now, which the layers cannot tell:
# compiled, as jit_compile resolves, or exported to ONNX.
_compiled = False
_exporting_onnx = False


@contextlib.contextmanager
def _running(compiled: bool = False, exporting_onnx: bool = False):
    """Set, while Modely or export_onnx runs a model, how it runs it."""
    global _compiled, _exporting_onnx
    before = _compiled, _exporting_onnx
    _compiled, _exporting_onnx = compiled, exporting_onnx
    try:
        yield
    finally:
        _compiled, _exporting_onnx = before


def _unsupported(operation: str) -> str | None:
    """Why the backend cannot run ``operation``, ``"det"`` or ``"solve"``,
    as nnodely runs the model now; None when it can."""
    backend = keras.backend.backend()
    if operation == "solve" and backend in ("torch", "jax") and _exporting_onnx:
        return f"export_onnx exports no solve on the {backend} backend"
    if operation == "det" and backend == "tensorflow" and _compiled:
        return "TensorFlow compiles no det with jit_compile=True"
    if operation == "solve" and backend == "torch" and _compiled:
        # The meta kernel of linalg_solve gives the result other strides.
        return "torch.compile fails on solve with jit_compile=True"
    return None


def _square(owner: str, shape: Shape, name: str, what: str) -> int:
    """The size k of the last two dim axes, (k, k), checked."""
    dim = tuple(shape.dim)
    if len(dim) < 2 or dim[-1] != dim[-2]:
        raise ValueError(
            f"{owner}: {name} needs the last two axes of dim equal, (k, k), "
            f"got dim {dim}. Declare {what} last, as dim=(k, k), or "
            f"dim=(n, k, k) for n of them."
        )
    return dim[-1]


class _AlongAxis(Constraint):
    """A constraint relating the values along one dim axis, or along all of
    them with ``axis=None``."""

    # Whether the set relates several values: then an axis of one value
    # would leave nothing to constrain, or fix it.
    _relates = True

    def __init__(self, axis: int | None, method: ConstraintMethod | str):
        super().__init__(method)
        if axis is not None and (isinstance(axis, bool) or not isinstance(axis, int)):
            raise TypeError(
                f"{type(self).__name__}: axis is a dim axis, an int counted "
                f"from 0, or None for all of them; got {axis!r}."
            )
        self.axis = axis

    def check(self, owner, shape):
        dim = tuple(shape.dim)
        if self.axis is None:
            size, where = math.prod(dim), "dim"
        else:
            size = dim[shape.resolve_dim(self.axis, owner)]
            where = f"dim axis {self.axis}"
        if self._relates and size < 2:
            raise ValueError(
                f"{owner}: {type(self).__name__} along {where}, of 1 value, "
                f"has nothing to relate, got dim {dim}. Declare the values it "
                "relates along an axis of dim: the axes of the window and "
                "of the sequence are each a set of their own."
            )

    def _along(self, w, dim_axes, ops):
        """``w`` with the values the constraint relates on its last axis.
        The value has no batch: its axes are one less than ``dim_axes``."""
        if self.axis is None:
            return ops.reshape(w, (*tuple(w.shape)[: dim_axes[0] - 1], -1))
        return ops.moveaxis(w, dim_axes[self.axis] - 1, -1)

    def _back(self, v, shape, dim_axes, ops):
        """``v`` laid out as the value of ``shape`` again."""
        if self.axis is None:
            return ops.reshape(v, shape)
        return ops.moveaxis(v, -1, dim_axes[self.axis] - 1)

    def get_config(self):
        return {**super().get_config(), "axis": self.axis}


def _softplus_inverse(x: np.ndarray) -> np.ndarray:
    """The z whose softplus is x: -inf at 0, and exact for a large x, where
    log(expm1(x)) would overflow."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return x + np.log(-np.expm1(-x))


class Interval(Constraint):
    r"""Every value between ``low`` and ``high``.

    Syntax
    ------
    ``Interval(low, high)``
        Every value between the two bounds.
    ``Interval(low=a)``, ``Interval(high=b)``
        Bounded on one side.
    ``(low, high)``
        The same as ``Interval(low, high)``, given to ``constraint=``.

    The bounds are numbers or arrays that broadcast to the dim of the value,
    aligned from the last axis as NumPy does: an array of the shape of dim
    gives a bound for every value, a smaller one repeats along the axes it
    lacks, ``-inf`` and ``inf`` leave a value unbounded on that side. Every
    sample of the window and every step of the sequence has the same bounds.

    Parameters
    ----------
    low : float or array_like, optional
        The lower bound; unbounded below without it.
    high : float or array_like, optional
        The upper bound; unbounded above without it.
    method : ConstraintMethod or str, default ConstraintMethod.PROJECT
        ``ConstraintMethod.PROJECT`` clips the value to the bounds.
        ``ConstraintMethod.TRANSFORM`` maps a free value into them:
        ``low + (high - low) * sigmoid(z)`` between two bounds,
        ``low + softplus(z)`` and ``high - softplus(z)`` with one, ``z``
        without any.

    Raises
    ------
    ValueError
        If neither bound is given, if the bounds do not broadcast together,
        if ``low`` is not below ``high`` in some value, or, when it is
        given to a Parameter, if a bound does not broadcast to its dim
        ("does not broadcast to dim").

    See Also
    --------
    Positive : A lower bound alone.
    ConstraintMethod : How training keeps the value inside.
    nnodely.Parameter : A trainable value, which takes a constraint.

    Basic Examples
    --------------
    >>> from nnodely import Parameter
    >>> from nnodely import constraints as C
    >>> gain = Parameter("gain", value=[0.2, 0.9], constraint=C.Interval(0.0, 1.0))
    >>> gain.constraint
    Interval(low=0.0, high=1.0)

    The same, given as a pair:

    >>> Parameter("ratio", value=0.5, constraint=(0.0, 1.0)).constraint
    Interval(low=0.0, high=1.0)

    Scope
    -----
    A bound for each column of a matrix, the other side unbounded:

    >>> A = Parameter("A", dim=(3, 2), constraint=C.Interval(low=[0.0, -1.0]))
    >>> A.constraint
    Interval(low=[0.0, -1.0], high=None)

    Every sample of the window and every step of the sequence has the same
    bounds:

    >>> ratios = Parameter(
    ...     "ratios", value=[[[0.1, 0.9]], [[0.5, 0.5]]], seq=2, tw=1, constraint=(0.0, 1.0)
    ... )
    >>> ratios.shape
    Shape(S=(2,), T=1, D=(2,))

    Options
    -------
    Projected, the default, a value outside goes to the nearest bound.
    ``project`` takes the value and the positions of its dim axes, ``(1,)``
    for a vector:

    >>> import keras
    >>> w = keras.ops.array([-0.5, 0.25, 2.0])
    >>> keras.ops.convert_to_numpy(C.Interval(0.0, 1.0).project(w, (1,)))
    array([0.  , 0.25, 1.  ], dtype=float32)

    Transformed, a free ``z`` maps between the bounds, or above ``low``
    alone as ``low + softplus(z)``:

    >>> import numpy as np
    >>> between = C.Interval(0.0, 2.0, method=C.ConstraintMethod.TRANSFORM)
    >>> np.round(keras.ops.convert_to_numpy(between.forward(keras.ops.array([0.0]), (1,))), 4)
    array([1.], dtype=float32)
    >>> above = C.Interval(low=1.0, method=C.ConstraintMethod.TRANSFORM)
    >>> np.round(keras.ops.convert_to_numpy(above.forward(keras.ops.array([0.0]), (1,))), 4)
    array([1.6931], dtype=float32)

    Applications
    ------------
    An oscillator of known frequency, 2 rad/s, whose damping ratio stays
    between 0 and 1, so that it oscillates:

    >>> from nnodely import Input
    >>> position = Input("position", tw=1)
    >>> velocity = Input("velocity", tw=1)
    >>> zeta = Parameter("zeta", value=0.3, constraint=(0.0, 1.0))
    >>> acceleration = -4.0 * position - 4.0 * zeta * velocity
    >>> acceleration.shape
    Shape(S=(), T=1, D=(1,))

    Possible Issues
    ---------------
    The bounds broadcast to dim from its last axis, as in NumPy. A bound for
    each row of a ``(3, 4)`` matrix has shape ``(3, 1)``, not ``(3,)``:

    >>> Parameter("A", dim=(3, 4), constraint=C.Interval(low=[0.0, 1.0, 2.0]))
    Traceback (most recent call last):
        ...
    ValueError: Parameter 'A': low of shape (3,) does not broadcast to dim (3, 4). ...
    >>> Parameter("A", dim=(3, 4), constraint=C.Interval(low=[[0.0], [1.0], [2.0]])).constraint
    Interval(low=[[0.0], [1.0], [2.0]], high=None)

    .. versionadded:: 2.1
    """

    def __init__(
        self,
        low: float | np.ndarray | list | None = None,
        high: float | np.ndarray | list | None = None,
        method: ConstraintMethod | str = ConstraintMethod.PROJECT,
    ):
        super().__init__(method)
        name = type(self).__name__
        if low is None and high is None:
            raise ValueError(
                f"{name}: give low, high or both: without bounds there is "
                "nothing to keep the value inside."
            )
        # Kept as given for the config, where float32 would write 1e-3 as
        # 0.0010000000474974513.
        self.low = None if low is None else np.asarray(low, dtype=np.float64)
        self.high = None if high is None else np.asarray(high, dtype=np.float64)
        lower = -np.inf if self.low is None else self.low
        upper = np.inf if self.high is None else self.high
        try:
            lower, upper = np.broadcast_arrays(lower, upper)
        except ValueError:
            raise ValueError(
                f"{name}: low of shape {np.shape(lower)} and high of shape "
                f"{np.shape(upper)} do not broadcast together."
            ) from None
        if np.any(np.isnan(lower)) or np.any(np.isnan(upper)) or np.any(lower >= upper):
            raise ValueError(
                f"{name}: low must be below high for every value, got low "
                f"{lower.tolist()} and high {upper.tolist()}."
            )
        finite_low, finite_high = np.isfinite(lower), np.isfinite(upper)
        self._lower, self._upper = lower.astype(np.float32), upper.astype(np.float32)
        self._both = finite_low & finite_high
        self._only_low = finite_low & ~finite_high
        self._only_high = ~finite_low & finite_high
        # Finite stand-ins for the missing bounds: the branches ops.where
        # leaves out still run, and inf - inf would make their gradient NaN.
        self._safe_low = np.where(finite_low, lower, 0.0).astype(np.float32)
        self._safe_high = np.where(finite_high, upper, 1.0).astype(np.float32)

    # The arguments the bounds are given by, as the messages name them.
    _labels = ("low", "high")

    def check(self, owner, shape):
        dim = tuple(shape.dim)
        for label, bound in zip(self._labels, (self.low, self.high)):
            if bound is None:
                continue
            fits = bound.ndim <= len(dim)
            if fits:
                try:
                    fits = np.broadcast_shapes(bound.shape, dim) == dim
                except ValueError:
                    fits = False
            if not fits:
                raise ValueError(
                    f"{owner}: {label} of shape {bound.shape} does not "
                    f"broadcast to dim {dim}. Give a number, or an array of "
                    "the shape of dim or of its last axes, with 1 where a "
                    "bound repeats."
                )

    def project(self, w, dim_axes):
        return keras.ops.minimum(keras.ops.maximum(w, self._lower), self._upper)

    def forward(self, z, dim_axes):
        ops = keras.ops
        low, high = _tensor(self._safe_low), _tensor(self._safe_high)
        return ops.where(
            self._both,
            # In float32 the sum rounds above high once the sigmoid is 1.
            ops.minimum(low + (high - low) * ops.sigmoid(z), high),
            ops.where(
                self._only_low,
                low + ops.softplus(z),
                ops.where(self._only_high, high - ops.softplus(z), z),
            ),
        )

    def inverse(self, w, dim_axes):
        w = np.asarray(w, dtype=np.float64)
        low, high = self._safe_low, self._safe_high
        with np.errstate(divide="ignore", invalid="ignore"):
            share = (w - low) / (high - low)
            between = np.log(share) - np.log1p(-share)
        z = np.where(
            self._both,
            between,
            np.where(
                self._only_low,
                _softplus_inverse(w - low),
                np.where(self._only_high, _softplus_inverse(high - w), w),
            ),
        )
        return z.astype(np.float32)

    def contains(self, w, dim_axes):
        return bool(np.all((w >= self._lower) & (w <= self._upper)))

    def get_config(self):
        return {
            **super().get_config(),
            "low": None if self.low is None else self.low.tolist(),
            "high": None if self.high is None else self.high.tolist(),
        }


class Positive(Interval):
    r"""Every value at least ``eps``: ``Interval(low=eps)``.

    Syntax
    ------
    ``Positive()``
        Every value at least 0.
    ``Positive(eps)``
        Every value at least ``eps``.

    Parameters
    ----------
    eps : float or array_like, default 0.0
        The smallest value, at least 0: a number, or an array that
        broadcasts to the dim of the value, as the bounds of
        :class:`Interval`.
    method : ConstraintMethod or str, default ConstraintMethod.PROJECT
        ``ConstraintMethod.PROJECT`` takes ``max(w, eps)``;
        ``ConstraintMethod.TRANSFORM`` maps ``eps + softplus(z)``.

    Raises
    ------
    ValueError
        If ``eps`` is below 0 or not finite: for a lower bound below 0 use
        :class:`Interval`. When it is given to a Parameter, if ``eps`` does
        not broadcast to its dim ("does not broadcast to dim").

    See Also
    --------
    Interval : Bounds on both sides.
    ConstraintMethod : How training keeps the value inside.
    nnodely.Parameter : A trainable value, which takes a constraint.

    Basic Examples
    --------------
    >>> from nnodely import Parameter
    >>> from nnodely import constraints as C
    >>> masses = Parameter("masses", value=[1.0, 2.5], constraint=C.Positive(1e-3))
    >>> masses.constraint
    Positive(eps=0.001)

    Scope
    -----
    In a window, every value of every sample is bounded:

    >>> Parameter("rates", value=[[1.0, 2.0], [0.5, 3.0]], tw=2, constraint=C.Positive()).shape
    Shape(S=(), T=2, D=(2,))

    Options
    -------
    ``eps`` is the smallest value. ``project`` takes the value and the
    positions of its dim axes, ``(1,)`` for a vector:

    >>> import keras
    >>> keras.ops.convert_to_numpy(C.Positive(0.5).project(keras.ops.array([0.0, 1.0]), (1,)))
    array([0.5, 1. ], dtype=float32)

    Transformed, a free ``z`` maps to ``eps + softplus(z)``:

    >>> import numpy as np
    >>> transformed = C.Positive(method=C.ConstraintMethod.TRANSFORM)
    >>> z = keras.ops.array([-1.0, 0.0, 1.0])
    >>> np.round(keras.ops.convert_to_numpy(transformed.forward(z, (1,))), 4)
    array([0.3133, 0.6931, 1.3133], dtype=float32)

    Applications
    ------------
    The acceleration of a mass-spring-damper of mass 2, whose stiffness and
    damping never fall below 0:

    >>> from nnodely import Input
    >>> position = Input("position", tw=1)
    >>> velocity = Input("velocity", tw=1)
    >>> force = Input("force", tw=1)
    >>> stiffness = Parameter("stiffness", value=1.0, constraint=C.Positive())
    >>> damping = Parameter("damping", value=0.1, constraint=C.Positive())
    >>> acceleration = (force - stiffness * position - damping * velocity) / 2.0
    >>> acceleration.shape
    Shape(S=(), T=1, D=(1,))

    Possible Issues
    ---------------
    ``eps`` below 0 is refused: a lower bound below 0 is an :class:`Interval`.

    >>> C.Positive(-1.0)
    Traceback (most recent call last):
        ...
    ValueError: Positive: eps is the smallest value, finite and at least 0, got -1.0. For a lower bound below 0 use Interval(low=...).
    >>> C.Interval(low=-1.0)
    Interval(low=-1.0, high=None)

    .. versionadded:: 2.1
    """

    _labels = ("eps", "high")

    def __init__(
        self,
        eps: float | np.ndarray | list = 0.0,
        method: ConstraintMethod | str = ConstraintMethod.PROJECT,
    ):
        if not np.all(np.asarray(eps, dtype=np.float64) >= 0) or not np.all(
            np.isfinite(eps)
        ):
            raise ValueError(
                f"Positive: eps is the smallest value, finite and at least 0, "
                f"got {eps!r}. For a lower bound below 0 use Interval(low=...)."
            )
        super().__init__(low=eps, method=method)

    def get_config(self):
        assert self.low is not None
        return {"method": str(self.method), "eps": self.low.tolist()}


def _isotonic(v):
    """The nearest non-decreasing vector to each vector of the last axis of
    ``v``: w_i = max over j <= i of min over k >= i of mean(v_j ... v_k).
    Keras has no cumulative maximum, which the usual algorithm (pool
    adjacent violators, a loop that depends on the data) would need: this
    closed form takes n³ values for vectors of n."""
    ops = keras.ops
    n = int(v.shape[-1])
    index = np.arange(n)
    sums = ops.concatenate(
        [ops.zeros_like(v[..., :1]), ops.cumsum(v, axis=-1)], axis=-1
    )
    # The mean of v_j ... v_k at [..., j, k]; meaningless below the
    # diagonal, which the masks leave out.
    length = _tensor(np.maximum(index[None, :] - index[:, None] + 1, 1))
    means = (
        ops.expand_dims(sums[..., 1:], -2) - ops.expand_dims(sums[..., :-1], -1)
    ) / length
    after = index[None, :] >= index[:, None]  # [i, k]: k >= i
    upper = ops.min(ops.where(after, ops.expand_dims(means, -2), np.inf), axis=-1)
    before = index[:, None] <= index[None, :]  # [j, i]: j <= i
    return ops.max(ops.where(before, upper, -np.inf), axis=-2)


class Increasing(_AlongAxis):
    r"""Values that do not decrease along a dim axis.

    Syntax
    ------
    ``Increasing()``
        Along the last dim axis: ``w[0] <= w[1] <= ...``.
    ``Increasing(axis=k)``
        Along dim axis ``k``.

    Parameters
    ----------
    axis : int, default -1
        The dim axis, counted from 0; a negative one counts from the last.
    method : ConstraintMethod or str, default ConstraintMethod.PROJECT
        ``ConstraintMethod.PROJECT`` takes the nearest non-decreasing
        values (isotonic regression; it holds n³ numbers for an axis of n,
        fine for tens of values). ``ConstraintMethod.TRANSFORM`` maps
        ``z[0]`` plus the running sums of ``softplus(z[1:])``.

    Raises
    ------
    ValueError
        If ``axis`` is not a dim axis of the Parameter ("out of bounds"), or
        if that axis holds one value ("has nothing to relate").
    TypeError
        If ``axis`` is not an int ("the values are ordered along").

    See Also
    --------
    Decreasing : Values that do not increase.
    ConstraintMethod : How training keeps the value inside.
    nnodely.Parameter : A trainable value, which takes a constraint.

    Basic Examples
    --------------
    Breakpoints kept in increasing order:

    >>> from nnodely import Parameter
    >>> from nnodely import constraints as C
    >>> breakpoints = Parameter(
    ...     "breakpoints", value=[0.0, 0.5, 2.0], constraint=C.Increasing()
    ... )
    >>> breakpoints.constraint
    Increasing(axis=-1)

    Scope
    -----
    In a window, the values of every sample are in order on their own:

    >>> Parameter("tables", value=[[0.0, 1.0], [-1.0, 0.0]], tw=2, constraint=C.Increasing()).value
    array([[ 0.,  1.],
           [-1.,  0.]], dtype=float32)

    Options
    -------
    Projected, the values out of order become their mean. ``project`` takes the
    value and the positions of its dim axes, ``(1,)`` for a vector:

    >>> import keras
    >>> w = keras.ops.array([1.0, 3.0, 2.0, 4.0])
    >>> keras.ops.convert_to_numpy(C.Increasing().project(w, (1,)))
    array([1. , 2.5, 2.5, 4. ], dtype=float32)

    ``axis=0`` orders every column of a matrix, whose dim axes are ``(1, 2)``:

    >>> w = keras.ops.array([[2.0, 0.0], [1.0, 3.0]])
    >>> keras.ops.convert_to_numpy(C.Increasing(axis=0).project(w, (1, 2)))
    array([[1.5, 0. ],
           [1.5, 3. ]], dtype=float32)

    Transformed, any ``z`` gives values in order:

    >>> import numpy as np
    >>> transformed = C.Increasing(method=C.ConstraintMethod.TRANSFORM)
    >>> z = keras.ops.array([1.0, -5.0, 0.0])
    >>> np.round(keras.ops.convert_to_numpy(transformed.forward(z, (1,))), 4)
    array([1.    , 1.0067, 1.6999], dtype=float32)

    Applications
    ------------
    The gear of a vehicle, smoothed: the speeds of its three shifts, in
    increasing order, and gear 1 plus the shifts passed:

    >>> from nnodely import Input, Sigmoid, Sum
    >>> speed = Input("speed", tw=1)
    >>> shifts = Parameter(
    ...     "shifts", value=[[5.0, 15.0, 30.0]], tw=1, constraint=C.Increasing()
    ... )
    >>> gear = 1.0 + Sum()(Sigmoid(speed - shifts))
    >>> gear.shape
    Shape(S=(), T=1, D=(1,))

    Possible Issues
    ---------------
    A constraint orders the values of a dim axis, never those of the window.
    Along a dim axis of one value it has nothing to order:

    >>> from nnodely import Parameter
    >>> Parameter("h", dim=1, tw=5, constraint=C.Increasing())
    Traceback (most recent call last):
        ...
    ValueError: Parameter 'h': Increasing along dim axis -1, of 1 value, has nothing to relate, ...

    .. versionadded:: 2.1
    """

    _sign = 1.0

    def __init__(
        self,
        axis: int = -1,
        method: ConstraintMethod | str = ConstraintMethod.PROJECT,
    ):
        if axis is None:
            raise TypeError(
                f"{type(self).__name__}: axis is the dim axis the values are "
                "ordered along, an int; got None."
            )
        super().__init__(axis, method)

    def project(self, w, dim_axes):
        ops = keras.ops
        v = self._along(w, dim_axes, ops)
        return self._back(
            self._sign * _isotonic(self._sign * v), tuple(w.shape), dim_axes, ops
        )

    def forward(self, z, dim_axes):
        ops = keras.ops
        v = self._along(z, dim_axes, ops)
        first = v[..., :1]
        steps = ops.cumsum(ops.softplus(v[..., 1:]), axis=-1)
        return self._back(
            ops.concatenate([first, first + self._sign * steps], axis=-1),
            tuple(z.shape),
            dim_axes,
            ops,
        )

    def inverse(self, w, dim_axes):
        v = self._along(np.asarray(w, dtype=np.float64), dim_axes, np)
        steps = self._sign * np.diff(v, axis=-1)
        z = np.concatenate([v[..., :1], _softplus_inverse(steps)], axis=-1)
        return self._back(z, np.shape(w), dim_axes, np).astype(np.float32)

    def contains(self, w, dim_axes):
        v = self._along(np.asarray(w), dim_axes, np)
        return bool(np.all(self._sign * np.diff(v, axis=-1) >= 0))


class Decreasing(Increasing):
    r"""Values that do not increase along a dim axis.

    Syntax
    ------
    ``Decreasing()``
        Along the last dim axis: ``w[0] >= w[1] >= ...``.
    ``Decreasing(axis=k)``
        Along dim axis ``k``.

    Parameters
    ----------
    axis : int, default -1
        The dim axis, counted from 0; a negative one counts from the last.
    method : ConstraintMethod or str, default ConstraintMethod.PROJECT
        ``ConstraintMethod.PROJECT`` takes the nearest non-increasing
        values (isotonic regression; it holds n³ numbers for an axis of n,
        fine for tens of values). ``ConstraintMethod.TRANSFORM`` maps
        ``z[0]`` less the running sums of ``softplus(z[1:])``.

    Raises
    ------
    ValueError
        If ``axis`` is not a dim axis of the Parameter ("out of bounds"), or
        if that axis holds one value ("has nothing to relate").
    TypeError
        If ``axis`` is not an int ("the values are ordered along").

    See Also
    --------
    Increasing : Values that do not decrease.
    ConstraintMethod : How training keeps the value inside.
    nnodely.Parameter : A trainable value, which takes a constraint.

    Basic Examples
    --------------
    Gains kept in decreasing order:

    >>> from nnodely import Parameter
    >>> from nnodely import constraints as C
    >>> gains = Parameter("gains", value=[1.0, 0.6, 0.3], constraint=C.Decreasing())
    >>> gains.constraint
    Decreasing(axis=-1)

    Scope
    -----
    In a window, the values of every sample are in order on their own:

    >>> Parameter("tables", value=[[3.0, 1.0], [0.0, -2.0]], tw=2, constraint=C.Decreasing()).value
    array([[ 3.,  1.],
           [ 0., -2.]], dtype=float32)

    Options
    -------
    Projected, the values out of order become their mean. ``project`` takes the
    value and the positions of its dim axes, ``(1,)`` for a vector:

    >>> import keras
    >>> w = keras.ops.array([4.0, 2.0, 3.0, 1.0])
    >>> keras.ops.convert_to_numpy(C.Decreasing().project(w, (1,)))
    array([4. , 2.5, 2.5, 1. ], dtype=float32)

    ``axis=0`` orders every column of a matrix, whose dim axes are ``(1, 2)``:

    >>> w = keras.ops.array([[1.0, 3.0], [2.0, 1.0]])
    >>> keras.ops.convert_to_numpy(C.Decreasing(axis=0).project(w, (1, 2)))
    array([[1.5, 3. ],
           [1.5, 1. ]], dtype=float32)

    Transformed, any ``z`` gives values in order:

    >>> import numpy as np
    >>> transformed = C.Decreasing(method=C.ConstraintMethod.TRANSFORM)
    >>> z = keras.ops.array([1.0, -5.0, 0.0])
    >>> np.round(keras.ops.convert_to_numpy(transformed.forward(z, (1,))), 4)
    array([1.    , 0.9933, 0.3001], dtype=float32)

    Applications
    ------------
    The steering commands of a vehicle at 10, 20 and 30 m/s: the gain on
    the heading error falls as the speed grows:

    >>> from nnodely import Input
    >>> error = Input("error", tw=1)
    >>> steering = Parameter(
    ...     "steering", value=[[1.0, 0.6, 0.3]], tw=1, constraint=C.Decreasing()
    ... )
    >>> (steering * error).shape
    Shape(S=(), T=1, D=(3,))

    Possible Issues
    ---------------
    A constraint orders the values of a dim axis, never those of the window.
    Along a dim axis of one value it has nothing to order:

    >>> from nnodely import Parameter
    >>> Parameter("h", dim=1, tw=5, constraint=C.Decreasing())
    Traceback (most recent call last):
        ...
    ValueError: Parameter 'h': Decreasing along dim axis -1, of 1 value, has nothing to relate, ...

    .. versionadded:: 2.1
    """

    _sign = -1.0


class Simplex(_AlongAxis):
    r"""Values at least 0 that sum to ``total``.

    Syntax
    ------
    ``Simplex()``
        All the values of dim sum to 1.
    ``Simplex(total, axis=k)``
        The values along dim axis ``k`` sum to ``total``.

    Parameters
    ----------
    total : float, default 1.0
        The sum, above 0.
    axis : int or None, default None
        The dim axis, counted from 0; a negative one counts from the last.
        ``None`` takes all the dim axes together.
    method : ConstraintMethod or str, default ConstraintMethod.PROJECT
        ``ConstraintMethod.PROJECT`` takes the nearest point of the
        simplex; ``ConstraintMethod.TRANSFORM`` maps
        ``total * softmax(z)``.

    Raises
    ------
    ValueError
        If ``total`` is not above 0, if ``axis`` is not a dim axis of the
        Parameter, or if the values it sums are one.
    TypeError
        If ``axis`` is neither an int nor None ("axis is a dim axis").

    See Also
    --------
    Positive : Values at least a bound, without a sum.
    ConstraintMethod : How training keeps the value inside.
    nnodely.Parameter : A trainable value, which takes a constraint.

    Basic Examples
    --------------
    Weights that sum to 1:

    >>> from nnodely import Parameter
    >>> from nnodely import constraints as C
    >>> weights = Parameter("weights", value=[0.2, 0.3, 0.5], constraint=C.Simplex())
    >>> weights.constraint
    Simplex(total=1.0, axis=None)

    Scope
    -----
    In a window, the values of every sample sum to ``total`` on their own:

    >>> mix = Parameter("mix", value=[[0.2, 0.8], [0.6, 0.4]], tw=2, constraint=C.Simplex())
    >>> mix.value.sum(axis=-1)
    array([1., 1.], dtype=float32)

    Options
    -------
    Projected, the values move to the nearest point of the simplex.
    ``project`` takes the value and the positions of its dim axes, ``(1,)``
    for a vector:

    >>> import keras
    >>> keras.ops.convert_to_numpy(C.Simplex().project(keras.ops.array([0.5, 0.75, -0.5]), (1,)))
    array([0.375, 0.625, 0.   ], dtype=float32)

    ``total`` is the sum:

    >>> import numpy as np
    >>> w = keras.ops.array([1.0, 1.0, 1.0])
    >>> np.round(keras.ops.convert_to_numpy(C.Simplex(2.0).project(w, (1,))), 4)
    array([0.6667, 0.6667, 0.6667], dtype=float32)

    ``axis=-1`` makes every row of a matrix sum to ``total``, the dim axes of
    the matrix being ``(1, 2)``:

    >>> w = keras.ops.array([[1.0, 1.0], [2.0, 0.0]])
    >>> keras.ops.convert_to_numpy(C.Simplex(axis=-1).project(w, (1, 2)))
    array([[0.5, 0.5],
           [1. , 0. ]], dtype=float32)

    Transformed, a free ``z`` maps to ``total * softmax(z)``:

    >>> transformed = C.Simplex(method=C.ConstraintMethod.TRANSFORM)
    >>> keras.ops.convert_to_numpy(transformed.forward(keras.ops.array([0.0, 0.0, 0.0, 0.0]), (1,)))
    array([0.25, 0.25, 0.25, 0.25], dtype=float32)

    Applications
    ------------
    The blend of three local models of a vehicle, the mean of their outputs
    weighted by weights that sum to 1:

    >>> from nnodely import Input, Sum
    >>> outputs = Input("outputs", dim=3, tw=1)
    >>> blend = Parameter("blend", value=[0.2, 0.3, 0.5], constraint=C.Simplex())
    >>> Sum()(blend * outputs).shape
    Shape(S=(), T=1, D=(1,))

    Possible Issues
    ---------------
    Along a dim axis of one value the sum would fix the value, and the
    constraint is refused:

    >>> from nnodely import Parameter
    >>> Parameter("p", dim=(4, 1), constraint=C.Simplex(axis=1))
    Traceback (most recent call last):
        ...
    ValueError: Parameter 'p': Simplex along dim axis 1, of 1 value, has nothing to relate, ...

    .. versionadded:: 2.1
    """

    def __init__(
        self,
        total: float = 1.0,
        axis: int | None = None,
        method: ConstraintMethod | str = ConstraintMethod.PROJECT,
    ):
        super().__init__(axis, method)
        if not total > 0:
            raise ValueError(f"Simplex: total is the sum, above 0, got {total!r}.")
        self.total = float(total)

    def project(self, w, dim_axes):
        # Held and Duchi: the values above a threshold theta, less theta.
        ops = keras.ops
        v = self._along(w, dim_axes, ops)
        count = _tensor(np.arange(1, int(v.shape[-1]) + 1))
        ordered = -ops.sort(-v, axis=-1)
        sums = ops.cumsum(ordered, axis=-1)
        support = ops.sum(
            ops.cast(ordered - (sums - self.total) / count > 0, "float32"),
            axis=-1,
            keepdims=True,
        )
        kept = ops.sum(
            ops.where(ops.equal(count, support), sums, 0.0), axis=-1, keepdims=True
        )
        theta = (kept - self.total) / support
        return self._back(ops.maximum(v - theta, 0.0), tuple(w.shape), dim_axes, ops)

    def forward(self, z, dim_axes):
        ops = keras.ops
        v = self._along(z, dim_axes, ops)
        return self._back(
            self.total * ops.softmax(v, axis=-1), tuple(z.shape), dim_axes, ops
        )

    def inverse(self, w, dim_axes):
        v = self._along(np.asarray(w, dtype=np.float64), dim_axes, np)
        with np.errstate(divide="ignore", invalid="ignore"):
            logs = np.log(v / self.total)
            z = logs - np.mean(logs, axis=-1, keepdims=True)
        return self._back(z, np.shape(w), dim_axes, np).astype(np.float32)

    def contains(self, w, dim_axes):
        v = self._along(np.asarray(w), dim_axes, np)
        sums = np.sum(v, axis=-1)
        return bool(
            np.all(v >= 0)
            and np.all(np.abs(sums - self.total) <= _TOLERANCE * max(1.0, self.total))
        )

    def get_config(self):
        return {"total": self.total, **super().get_config()}


def _norm(v, ops):
    """The length of each vector of the last axis, kept as an axis of one,
    with a gradient at zero."""
    return ops.sqrt(ops.sum(ops.square(v), axis=-1, keepdims=True) + _TINY)


class UnitNorm(_AlongAxis):
    r"""Values whose Euclidean norm is 1.

    Syntax
    ------
    ``UnitNorm()``
        All the values of dim together have norm 1.
    ``UnitNorm(axis=k)``
        The vectors along dim axis ``k`` have norm 1.

    Parameters
    ----------
    axis : int or None, default None
        The dim axis, counted from 0; a negative one counts from the last.
        ``None`` takes all the dim axes together.
    method : ConstraintMethod or str, default ConstraintMethod.PROJECT
        ``ConstraintMethod.PROJECT`` divides by the norm after every
        step; ``ConstraintMethod.TRANSFORM`` maps ``z / ‖z‖``.

    Raises
    ------
    ValueError
        If ``axis`` is not a dim axis of the Parameter, or if the vectors
        are of one value.
    TypeError
        If ``axis`` is neither an int nor None ("axis is a dim axis").

    See Also
    --------
    MaxNorm : A norm at most a bound.
    ConstraintMethod : How training keeps the value inside.
    nnodely.Parameter : A trainable value, which takes a constraint.

    Basic Examples
    --------------
    A direction, of norm 1:

    >>> from nnodely import Parameter
    >>> from nnodely import constraints as C
    >>> direction = Parameter("direction", value=[0.6, 0.8], constraint=C.UnitNorm())
    >>> direction.constraint
    UnitNorm(axis=None)

    Scope
    -----
    In a window, every sample is a vector of norm 1 on its own:

    >>> import numpy as np
    >>> directions = Parameter(
    ...     "directions", value=[[0.6, 0.8], [0.0, 1.0]], tw=2, constraint=C.UnitNorm()
    ... )
    >>> np.linalg.norm(directions.value, axis=-1)
    array([1., 1.], dtype=float32)

    Options
    -------
    Projected, the value is divided by its norm. ``project`` takes the value
    and the positions of its dim axes, ``(1,)`` for a vector:

    >>> import keras
    >>> keras.ops.convert_to_numpy(C.UnitNorm().project(keras.ops.array([3.0, 4.0]), (1,)))
    array([0.6, 0.8], dtype=float32)

    ``axis=-1`` gives every row of a matrix norm 1, the dim axes of the matrix
    being ``(1, 2)``:

    >>> w = keras.ops.array([[3.0, 4.0], [0.0, 2.0]])
    >>> keras.ops.convert_to_numpy(C.UnitNorm(axis=-1).project(w, (1, 2)))
    array([[0.6, 0.8],
           [0. , 1. ]], dtype=float32)

    Transformed, a free ``z`` maps to ``z / ‖z‖``:

    >>> transformed = C.UnitNorm(method=C.ConstraintMethod.TRANSFORM)
    >>> keras.ops.convert_to_numpy(transformed.forward(keras.ops.array([3.0, 4.0]), (1,)))
    array([0.6, 0.8], dtype=float32)

    Applications
    ------------
    The angular velocity of a revolute joint: its rate about its axis, a
    vector of norm 1:

    >>> from nnodely import Input
    >>> rate = Input("rate", tw=1)
    >>> axis = Parameter("axis", value=[[0.0, 0.0, 1.0]], tw=1, constraint=C.UnitNorm())
    >>> (rate * axis).shape
    Shape(S=(), T=1, D=(3,))

    Possible Issues
    ---------------
    A vector of one value has norm 1 only as 1 or -1, and the constraint is
    refused:

    >>> from nnodely import Parameter
    >>> Parameter("u", dim=(3, 1), constraint=C.UnitNorm(axis=-1))
    Traceback (most recent call last):
        ...
    ValueError: Parameter 'u': UnitNorm along dim axis -1, of 1 value, has nothing to relate, ...

    .. versionadded:: 2.1
    """

    def __init__(
        self,
        axis: int | None = None,
        method: ConstraintMethod | str = ConstraintMethod.PROJECT,
    ):
        super().__init__(axis, method)

    def project(self, w, dim_axes):
        ops = keras.ops
        v = self._along(w, dim_axes, ops)
        return self._back(v / _norm(v, ops), tuple(w.shape), dim_axes, ops)

    def forward(self, z, dim_axes):
        return self.project(z, dim_axes)

    def inverse(self, w, dim_axes):
        # A unit vector is its own z.
        return np.asarray(w, dtype=np.float32)

    def contains(self, w, dim_axes):
        v = self._along(np.asarray(w), dim_axes, np)
        return bool(np.all(np.abs(np.linalg.norm(v, axis=-1) - 1.0) <= _TOLERANCE))


class MaxNorm(_AlongAxis):
    r"""Values whose Euclidean norm is at most ``max_value``.

    Syntax
    ------
    ``MaxNorm(max_value)``
        All the values of dim together have norm at most ``max_value``.
    ``MaxNorm(max_value, axis=k)``
        Each vector along dim axis ``k``.

    Parameters
    ----------
    max_value : float, default 1.0
        The largest norm, above 0.
    axis : int or None, default None
        The dim axis, counted from 0; a negative one counts from the last.
        ``None`` takes all the dim axes together.
    method : ConstraintMethod or str, default ConstraintMethod.PROJECT
        ``ConstraintMethod.PROJECT`` scales a longer vector down to
        ``max_value``; ``ConstraintMethod.TRANSFORM`` maps
        ``max_value * tanh(‖z‖) * z / ‖z‖``.

    Raises
    ------
    ValueError
        If ``max_value`` is not above 0, or if ``axis`` is not a dim axis of
        the Parameter.
    TypeError
        If ``axis`` is neither an int nor None ("axis is a dim axis").

    See Also
    --------
    UnitNorm : A norm of exactly 1.
    SpectralNorm : The norm of a matrix as an operator.
    nnodely.Parameter : A trainable value, which takes a constraint.

    Basic Examples
    --------------
    A force of norm at most 5:

    >>> from nnodely import Parameter
    >>> from nnodely import constraints as C
    >>> force = Parameter("force", value=[3.0, 4.0], constraint=C.MaxNorm(5.0))
    >>> force.constraint
    MaxNorm(max_value=5.0, axis=None)

    Scope
    -----
    In a window, every sample is bounded on its own:

    >>> Parameter("forces", value=[[3.0, 4.0], [0.3, 0.4]], tw=2, constraint=C.MaxNorm(5.0)).shape
    Shape(S=(), T=2, D=(2,))

    Options
    -------
    Projected, a longer vector is scaled down to ``max_value``. ``project``
    takes the value and the positions of its dim axes, ``(1,)`` for a vector:

    >>> import keras
    >>> keras.ops.convert_to_numpy(C.MaxNorm(1.0).project(keras.ops.array([3.0, 4.0]), (1,)))
    array([0.6, 0.8], dtype=float32)

    ``max_value`` is the largest norm; a shorter vector is left as it is:

    >>> keras.ops.convert_to_numpy(C.MaxNorm(10.0).project(keras.ops.array([3.0, 4.0]), (1,)))
    array([3., 4.], dtype=float32)

    ``axis=-1`` bounds every row of a matrix, the dim axes of the matrix being
    ``(1, 2)``:

    >>> w = keras.ops.array([[3.0, 4.0], [0.0, 0.5]])
    >>> keras.ops.convert_to_numpy(C.MaxNorm(1.0, axis=-1).project(w, (1, 2)))
    array([[0.6, 0.8],
           [0. , 0.5]], dtype=float32)

    Transformed, a free ``z`` maps to ``max_value * tanh(‖z‖) * z / ‖z‖``:

    >>> import numpy as np
    >>> transformed = C.MaxNorm(1.0, method=C.ConstraintMethod.TRANSFORM)
    >>> z = keras.ops.array([3.0, 4.0])
    >>> np.round(keras.ops.convert_to_numpy(transformed.forward(z, (1,))), 4)
    array([0.5999, 0.7999], dtype=float32)

    Applications
    ------------
    The feedback gains of a controller on the position and speed errors,
    bounded so that a unit error asks at most 5 N of the actuator:

    >>> from nnodely import Input, Linear
    >>> errors = Input("errors", dim=2, tw=1)
    >>> gains = Parameter("gains", value=[[2.0], [0.5]], constraint=C.MaxNorm(5.0))
    >>> Linear(features=1, kernel=gains, bias=False)(errors).shape
    Shape(S=(), T=1, D=(1,))

    Possible Issues
    ---------------
    ``axis`` counts the dim axes alone: a vector has one, axis 0.

    >>> from nnodely import Parameter
    >>> Parameter("W", dim=3, constraint=C.MaxNorm(axis=1))
    Traceback (most recent call last):
        ...
    ValueError: Parameter 'W': axis 1 out of bounds for dim rank 1.

    .. versionadded:: 2.1
    """

    _relates = False

    def __init__(
        self,
        max_value: float = 1.0,
        axis: int | None = None,
        method: ConstraintMethod | str = ConstraintMethod.PROJECT,
    ):
        super().__init__(axis, method)
        if not max_value > 0:
            raise ValueError(
                f"MaxNorm: max_value is the largest norm, above 0, got {max_value!r}."
            )
        self.max_value = float(max_value)

    def project(self, w, dim_axes):
        ops = keras.ops
        v = self._along(w, dim_axes, ops)
        scale = ops.minimum(1.0, self.max_value / _norm(v, ops))
        return self._back(v * scale, tuple(w.shape), dim_axes, ops)

    def forward(self, z, dim_axes):
        ops = keras.ops
        v = self._along(z, dim_axes, ops)
        norm = _norm(v, ops)
        return self._back(
            self.max_value * ops.tanh(norm) * v / norm, tuple(z.shape), dim_axes, ops
        )

    def inverse(self, w, dim_axes):
        v = self._along(np.asarray(w, dtype=np.float64), dim_axes, np)
        norm = np.linalg.norm(v, axis=-1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(norm > 0, np.arctanh(norm / self.max_value) / norm, 0.0)
        return self._back(v * scale, np.shape(w), dim_axes, np).astype(np.float32)

    def contains(self, w, dim_axes):
        v = self._along(np.asarray(w), dim_axes, np)
        return bool(
            np.all(np.linalg.norm(v, axis=-1) <= self.max_value * (1 + _TOLERANCE))
        )

    def get_config(self):
        return {"max_value": self.max_value, **super().get_config()}


def _transpose(m, ops):
    return ops.swapaxes(m, -1, -2)


def _lower(k: int) -> np.ndarray:
    """The mask of the lower triangle below the diagonal of a (k, k)."""
    return np.tril(np.ones((k, k), dtype=np.float32), -1)


def _symmetric(w: np.ndarray) -> bool:
    w = np.asarray(w)
    return bool(
        np.allclose(
            w,
            np.swapaxes(w, -1, -2),
            atol=_TOLERANCE * max(1.0, float(np.max(np.abs(w)))),
        )
    )


class Symmetric(Constraint):
    r"""Symmetric matrices on the last two dim axes.

    Syntax
    ------
    ``Symmetric()``
        ``w`` equals its transpose; the dim axes before the last two hold
        several matrices.

    Parameters
    ----------
    method : ConstraintMethod or str, default ConstraintMethod.PROJECT
        ``ConstraintMethod.PROJECT`` takes ``(w + wᵀ) / 2``;
        ``ConstraintMethod.TRANSFORM`` mirrors the lower triangle of
        ``z``.

    Raises
    ------
    ValueError
        If the last two dim axes are not equal ("needs the last two axes of
        dim equal").

    See Also
    --------
    PositiveDefinite : Symmetric, with eigenvalues at least a bound.
    ConstraintMethod : How training keeps the value inside.
    nnodely.Parameter : A trainable value, which takes a constraint.

    Basic Examples
    --------------
    A symmetric matrix:

    >>> from nnodely import Parameter
    >>> from nnodely import constraints as C
    >>> K = Parameter("K", value=[[2.0, -1.0], [-1.0, 2.0]], constraint=C.Symmetric())
    >>> K.constraint
    Symmetric()

    Scope
    -----
    In a window, every sample is a matrix of its own:

    >>> Ks = Parameter(
    ...     "Ks",
    ...     value=[[[1.0, 2.0], [2.0, 1.0]], [[3.0, 0.0], [0.0, 3.0]]],
    ...     tw=2,
    ...     constraint=C.Symmetric(),
    ... )
    >>> Ks.shape
    Shape(S=(), T=2, D=(2, 2))

    Options
    -------
    Projected, the matrix becomes the mean of itself and its transpose.
    ``project`` takes the value and the positions of its dim axes, ``(1, 2)``
    for a matrix:

    >>> import keras
    >>> w = keras.ops.array([[1.0, 2.0], [0.0, 1.0]])
    >>> keras.ops.convert_to_numpy(C.Symmetric().project(w, (1, 2)))
    array([[1., 1.],
           [1., 1.]], dtype=float32)

    Transformed, the lower triangle of a free ``z`` is mirrored:

    >>> transformed = C.Symmetric(method=C.ConstraintMethod.TRANSFORM)
    >>> z = keras.ops.array([[1.0, 2.0], [3.0, 4.0]])
    >>> keras.ops.convert_to_numpy(transformed.forward(z, (1, 2)))
    array([[1., 3.],
           [3., 4.]], dtype=float32)

    Applications
    ------------
    The forces of two masses joined by springs: their stiffness matrix is
    symmetric, as Maxwell's reciprocity requires:

    >>> from nnodely import Input, Linear
    >>> displacement = Input("displacement", dim=2, tw=1)
    >>> stiffness = Parameter(
    ...     "stiffness", value=[[2.0, -1.0], [-1.0, 2.0]], constraint=C.Symmetric()
    ... )
    >>> Linear(features=2, kernel=stiffness, bias=False)(displacement).shape
    Shape(S=(), T=1, D=(2,))

    Possible Issues
    ---------------
    The matrices are the last two dim axes, which must be equal:

    >>> from nnodely import Parameter
    >>> Parameter("S", dim=(3, 4), constraint=C.Symmetric())
    Traceback (most recent call last):
        ...
    ValueError: Parameter 'S': Symmetric needs the last two axes of dim equal, (k, k), got dim (3, 4). ...

    .. versionadded:: 2.1
    """

    def check(self, owner, shape):
        _square(owner, shape, type(self).__name__, "the matrices")

    def project(self, w, dim_axes):
        return 0.5 * (w + _transpose(w, keras.ops))

    def forward(self, z, dim_axes):
        lower = _tensor(_lower(int(z.shape[-1])))
        diagonal = _tensor(np.eye(int(z.shape[-1])))
        below = z * lower
        return below + _transpose(below, keras.ops) + z * diagonal

    def inverse(self, w, dim_axes):
        return np.asarray(w, dtype=np.float32)

    def contains(self, w, dim_axes):
        return _symmetric(w)


def _on_mps(x) -> bool:
    """Whether ``x`` is a torch tensor on Apple's GPU, where torch has no
    eigh nor svd."""
    if keras.backend.backend() != "torch":
        return False
    device = getattr(x, "device", None)
    return getattr(device, "type", None) == "mps"


def _eigh(x):
    """The eigenvalues, ascending, and eigenvectors of symmetric matrices.
    Torch has no eigh on MPS: there it runs on a copy on the CPU, faster
    than any eigh written with keras.ops (226 µs against 6 402 µs of a
    Jacobi method, for 7 matrices 3×3)."""
    x = keras.ops.convert_to_tensor(x)
    if _on_mps(x):
        import torch

        values, vectors = torch.linalg.eigh(x.cpu())
        return values.to(x.device), vectors.to(x.device)
    return keras.ops.eigh(x)


def _svd(x):
    """The singular value decomposition ``u, s, vh`` of matrices, reduced.
    Torch has no svd on MPS, and falls back to the CPU with a warning: here
    it runs on a copy on the CPU without one."""
    x = keras.ops.convert_to_tensor(x)
    if _on_mps(x):
        import torch

        u, s, vh = torch.linalg.svd(x.cpu(), full_matrices=False)
        return u.to(x.device), s.to(x.device), vh.to(x.device)
    return keras.ops.svd(x, full_matrices=False)


class PositiveDefinite(Constraint):
    r"""Symmetric matrices on the last two dim axes, with every eigenvalue at
    least ``eps``.

    Syntax
    ------
    ``PositiveDefinite()``
        Symmetric positive semidefinite matrices.
    ``PositiveDefinite(eps)``
        Every eigenvalue at least ``eps``.

    The dim axes before the last two hold several matrices.

    Parameters
    ----------
    eps : float, default 0.0
        The smallest eigenvalue, at least 0.
    method : ConstraintMethod or str, default ConstraintMethod.PROJECT
        ``ConstraintMethod.PROJECT`` symmetrizes the matrix and raises
        its eigenvalues below ``eps`` to ``eps``.
        ``ConstraintMethod.TRANSFORM`` maps ``L Lᵀ + eps I``, ``L``
        the lower triangle of ``z`` with ``softplus`` of its diagonal: the
        Cholesky factor.

    Raises
    ------
    ValueError
        If ``eps`` is below 0, or if the last two dim axes are not equal.

    See Also
    --------
    Symmetric : Symmetric matrices, any eigenvalues.
    Inertia : The inertia of a rigid body.
    nnodely.Parameter : A trainable value, which takes a constraint.

    Basic Examples
    --------------
    A positive definite matrix:

    >>> from nnodely import Parameter
    >>> from nnodely import constraints as C
    >>> M = Parameter("M", value=[[2.0, 0.5], [0.5, 1.0]], constraint=C.PositiveDefinite(1e-3))
    >>> M.constraint
    PositiveDefinite(eps=0.001)

    Scope
    -----
    In a window, every sample is a matrix of its own:

    >>> Ms = Parameter(
    ...     "Ms",
    ...     value=[[[2.0, 0.0], [0.0, 1.0]], [[1.0, 0.5], [0.5, 1.0]]],
    ...     tw=2,
    ...     constraint=C.PositiveDefinite(),
    ... )
    >>> Ms.shape
    Shape(S=(), T=2, D=(2, 2))

    Options
    -------
    Projected, the eigenvalues below ``eps`` rise to it. ``project`` takes the
    value and the positions of its dim axes, ``(1, 2)`` for a matrix:

    >>> import keras
    >>> import numpy as np
    >>> projected = C.PositiveDefinite().project(keras.ops.array([[1.0, 0.0], [0.0, -2.0]]), (1, 2))
    >>> np.round(keras.ops.convert_to_numpy(projected), 6) + 0.0
    array([[1., 0.],
           [0., 0.]], dtype=float32)

    ``eps`` is the smallest eigenvalue:

    >>> w = keras.ops.array([[1.0, 0.0], [0.0, -2.0]])
    >>> projected = C.PositiveDefinite(0.5).project(w, (1, 2))
    >>> np.round(keras.ops.convert_to_numpy(projected), 6) + 0.0
    array([[1. , 0. ],
           [0. , 0.5]], dtype=float32)

    Transformed, a free ``z`` maps to ``L Lᵀ + eps I``; ``z = 0`` gives a
    diagonal of ``softplus(0)²``:

    >>> transformed = C.PositiveDefinite(method=C.ConstraintMethod.TRANSFORM)
    >>> z = keras.ops.zeros((2, 2))
    >>> np.round(keras.ops.convert_to_numpy(transformed.forward(z, (1, 2))), 4) + 0.0
    array([[0.4805, 0.    ],
           [0.    , 0.4805]], dtype=float32)

    Applications
    ------------
    The force of a damper on two axes: a positive definite damping matrix
    always takes energy away:

    >>> from nnodely import Input, Linear
    >>> velocity = Input("velocity", dim=2, tw=1)
    >>> damping = Parameter(
    ...     "damping", value=[[1.0, 0.2], [0.2, 0.5]], constraint=C.PositiveDefinite(1e-3)
    ... )
    >>> (-Linear(features=2, kernel=damping, bias=False)(velocity)).shape
    Shape(S=(), T=1, D=(2,))

    Possible Issues
    ---------------
    The matrices are the last two dim axes: the axes before them count the
    matrices.

    >>> from nnodely import Parameter
    >>> Parameter("Q", dim=(3, 3, 4), constraint=C.PositiveDefinite())
    Traceback (most recent call last):
        ...
    ValueError: Parameter 'Q': PositiveDefinite needs the last two axes of dim equal, (k, k), got dim (3, 3, 4). Declare the matrices last, ...
    >>> Parameter("Q", dim=(4, 3, 3), constraint=C.PositiveDefinite()).constraint
    PositiveDefinite(eps=0.0)

    .. versionadded:: 2.1
    """

    def __init__(
        self,
        eps: float = 0.0,
        method: ConstraintMethod | str = ConstraintMethod.PROJECT,
    ):
        super().__init__(method)
        if not eps >= 0:
            raise ValueError(
                f"PositiveDefinite: eps is the smallest eigenvalue, at least 0, got {eps!r}."
            )
        self.eps = float(eps)

    def check(self, owner, shape):
        _square(owner, shape, type(self).__name__, "the matrices")

    def project(self, w, dim_axes):
        ops = keras.ops
        symmetric = 0.5 * (w + _transpose(w, ops))
        values, vectors = _eigh(symmetric)
        values = ops.maximum(values, self.eps)
        return ops.matmul(
            vectors * ops.expand_dims(values, -2), _transpose(vectors, ops)
        )

    def forward(self, z, dim_axes):
        ops = keras.ops
        k = int(z.shape[-1])
        diagonal = _tensor(np.eye(k))
        # softplus rather than exp: after a large step z is large, and
        # exp(z) overflows, its gradient with it.
        factor = z * _tensor(_lower(k)) + ops.softplus(z * diagonal) * diagonal
        return ops.matmul(factor, _transpose(factor, ops)) + self.eps * diagonal

    def inverse(self, w, dim_axes):
        w = np.asarray(w, dtype=np.float64)
        k = w.shape[-1]
        diagonal = np.eye(k, dtype=bool)
        try:
            factor = np.linalg.cholesky(
                0.5 * (w + np.swapaxes(w, -1, -2)) - self.eps * np.eye(k)
            )
        except np.linalg.LinAlgError:
            return np.full(w.shape, np.nan, dtype=np.float32)
        return np.where(diagonal, _softplus_inverse(factor), factor).astype(np.float32)

    def contains(self, w, dim_axes):
        w = np.asarray(w, dtype=np.float64)
        if not _symmetric(w):
            return False
        values = np.linalg.eigvalsh(w)
        scale = max(1.0, float(np.max(np.abs(values))))
        return bool(np.all(values >= self.eps - _TOLERANCE * scale))

    def get_config(self):
        return {**super().get_config(), "eps": self.eps}


def _matrix(v, ops):
    """The (3, 3) symmetric matrices of inertias held as six values, (ixx,
    ixy, ixz, iyy, iyz, izz)."""
    xx, xy, xz, yy, yz, zz = (v[..., i] for i in range(6))
    return ops.stack(
        [
            ops.stack([xx, xy, xz], -1),
            ops.stack([xy, yy, yz], -1),
            ops.stack([xz, yz, zz], -1),
        ],
        -2,
    )


def _six(m, ops):
    """The six values of (3, 3) matrices, read from the lower triangle."""
    return ops.stack(
        [
            m[..., 0, 0],
            m[..., 1, 0],
            m[..., 2, 0],
            m[..., 1, 1],
            m[..., 2, 1],
            m[..., 2, 2],
        ],
        -1,
    )


def _second_moment(inertia, ops):
    """Σ = ½·tr(I)·1 − I: its eigenvalues are ½(I_j + I_k − I_i)."""
    trace = ops.trace(inertia, axis1=-2, axis2=-1)
    return 0.5 * ops.expand_dims(ops.expand_dims(trace, -1), -1) * ops.eye(3) - inertia


def _inertia(sigma, ops):
    """I = tr(Σ)·1 − Σ, the inverse of :func:`_second_moment`."""
    trace = ops.trace(sigma, axis1=-2, axis2=-1)
    return ops.expand_dims(ops.expand_dims(trace, -1), -1) * ops.eye(3) - sigma


class Inertia(Constraint):
    r"""Inertia tensors of rigid bodies: positive definite, and their
    principal moments satisfy the triangle inequality.

    Syntax
    ------
    ``Inertia(eps)`` on a dim whose last axis is 6
        Inertias held as ``(ixx, ixy, ixz, iyy, iyz, izz)``.
    ``Inertia(eps)`` on a dim whose last two axes are (3, 3)
        Inertias held as matrices.

    The dim axes before hold several bodies. A positive definite matrix is
    not always the inertia of a body: principal moments (0.01, 0.01, 0.05)
    are positive, but 0.05 > 0.01 + 0.01. The set is that of the matrices
    whose second moment ``Σ = ½·tr(I)·1 − I`` has every eigenvalue at least
    ``eps``.

    Parameters
    ----------
    eps : float, default 0.0
        The smallest eigenvalue of ``Σ``, at least 0.
    method : ConstraintMethod or str, default ConstraintMethod.PROJECT
        ``ConstraintMethod.PROJECT`` projects ``Σ`` as
        :class:`PositiveDefinite` does: the nearest ``Σ``, which is not
        always the nearest ``I``. ``ConstraintMethod.TRANSFORM``
        maps ``Σ = L Lᵀ + eps I`` and ``I = tr(Σ)·1 − Σ``.

    Raises
    ------
    ValueError
        If ``eps`` is below 0, or if dim ends neither with 6 nor with (3, 3).

    See Also
    --------
    PositiveDefinite : Positive definite matrices of any size.
    ConstraintMethod : How training keeps the value inside.
    nnodely.Parameter : A trainable value, which takes a constraint.

    Basic Examples
    --------------
    A body as its six values, whose moments meet the triangle inequality:

    >>> from nnodely import Parameter
    >>> from nnodely import constraints as C
    >>> body = Parameter("body", value=[0.02, 0.0, 0.0, 0.03, 0.0, 0.04], constraint=C.Inertia())
    >>> body.constraint
    Inertia(eps=0.0)

    Scope
    -----
    The same body as a matrix:

    >>> import numpy as np
    >>> Parameter("body_matrix", value=np.diag([0.02, 0.03, 0.04]), constraint=C.Inertia()).shape
    Shape(S=(), T=None, D=(3, 3))

    In a window, every sample is a body of its own:

    >>> bodies = Parameter(
    ...     "bodies",
    ...     value=[[0.02, 0.0, 0.0, 0.02, 0.0, 0.02], [0.02, 0.0, 0.0, 0.03, 0.0, 0.04]],
    ...     tw=2,
    ...     constraint=C.Inertia(),
    ... )
    >>> bodies.shape
    Shape(S=(), T=2, D=(6,))

    Options
    -------
    A body whose moments break the triangle inequality is outside the set;
    projected, it is inside. ``(1,)`` are the dim axes of six values:

    >>> import keras
    >>> import numpy as np
    >>> body = np.float32([0.01, 0.0, 0.0, 0.01, 0.0, 0.05])  # 0.05 > 0.01 + 0.01
    >>> C.Inertia().contains(body, (1,))
    False
    >>> projected = keras.ops.convert_to_numpy(C.Inertia().project(keras.ops.array(body), (1,)))
    >>> C.Inertia().contains(projected, (1,))
    True

    ``eps`` is the smallest eigenvalue of ``Σ``. For this body they are all
    0.01:

    >>> sphere = np.float32([0.02, 0.0, 0.0, 0.02, 0.0, 0.02])
    >>> C.Inertia(1e-3).contains(sphere, (1,)), C.Inertia(0.05).contains(sphere, (1,))
    (True, False)

    Transformed, a free ``z`` maps to an inertia; ``z = 0`` gives a sphere:

    >>> transformed = C.Inertia(method=C.ConstraintMethod.TRANSFORM)
    >>> np.round(keras.ops.convert_to_numpy(transformed.forward(keras.ops.zeros(6), (1,))), 4) + 0.0
    array([0.9609, 0.    , 0.    , 0.9609, 0.    , 0.9609], dtype=float32)

    Applications
    ------------
    The torque that turns a rigid body at rest, ``I ω̇``, from its angular
    acceleration:

    >>> from nnodely import Input, Linear
    >>> angular_acceleration = Input("angular_acceleration", dim=3, tw=1)
    >>> inertia = Parameter("inertia", value=np.diag([0.02, 0.03, 0.04]), constraint=C.Inertia())
    >>> Linear(features=3, kernel=inertia, bias=False)(angular_acceleration).shape
    Shape(S=(), T=1, D=(3,))

    Possible Issues
    ---------------
    The layout is read from dim, which ends with 6 or with (3, 3):

    >>> from nnodely import Parameter
    >>> Parameter("I", dim=(7, 4), constraint=C.Inertia())
    Traceback (most recent call last):
        ...
    ValueError: Parameter 'I': Inertia needs the last axis of dim of 6, (ixx, ixy, ixz, iyy, iyz, izz), or the last two of (3, 3), got dim (7, 4). Declare dim ending in 6 or in (3, 3).

    .. versionadded:: 2.1
    """

    def __init__(
        self,
        eps: float = 0.0,
        method: ConstraintMethod | str = ConstraintMethod.PROJECT,
    ):
        super().__init__(method)
        if not eps >= 0:
            raise ValueError(
                f"Inertia: eps is the smallest eigenvalue of the second moment, at least 0, got {eps!r}."
            )
        self.eps = float(eps)
        self._moment = PositiveDefinite(eps)

    def check(self, owner, shape):
        dim = tuple(shape.dim)
        if dim[-1] != 6 and dim[-2:] != (3, 3):
            raise ValueError(
                f"{owner}: Inertia needs the last axis of dim of 6, (ixx, ixy, "
                f"ixz, iyy, iyz, izz), or the last two of (3, 3), got dim {dim}. "
                "Declare dim ending in 6 or in (3, 3)."
            )

    # The layout is read from the shape of the value, not kept: one
    # constraint can serve Parameters laid out either way.
    def project(self, w, dim_axes):
        ops = keras.ops
        six = int(w.shape[-1]) == 6
        inertia = _matrix(w, ops) if six else w
        moment = self._moment.project(_second_moment(inertia, ops), dim_axes)
        result = _inertia(moment, ops)
        return _six(result, ops) if six else result

    def forward(self, z, dim_axes):
        ops = keras.ops
        six = int(z.shape[-1]) == 6
        moment = self._moment.forward(_matrix(z, ops) if six else z, dim_axes)
        result = _inertia(moment, ops)
        return _six(result, ops) if six else result

    def inverse(self, w, dim_axes):
        w = np.asarray(w, dtype=np.float64)
        six = w.shape[-1] == 6
        inertia = _matrix(w, np) if six else w
        z = self._moment.inverse(_second_moment(inertia, np), dim_axes)
        return _six(z, np) if six else z

    def contains(self, w, dim_axes):
        w = np.asarray(w, dtype=np.float64)
        inertia = _matrix(w, np) if w.shape[-1] == 6 else w
        return self._moment.contains(_second_moment(inertia, np), dim_axes)

    def get_config(self):
        return {**super().get_config(), "eps": self.eps}


class Rotation(Constraint):
    r"""Rotation matrices on the last two dim axes: orthogonal, with
    determinant +1.

    Syntax
    ------
    ``Rotation()``
        ``Rᵀ R = 1`` and ``det R = +1``, for rotations of 2, 3 or 4 axes:
        dim ends in ``(2, 2)``, ``(3, 3)`` or ``(4, 4)``. The dim axes before
        the last two hold several rotations.
    ``Rotation(closed_form=True)``
        The same, with the determinant and the transform written out.

    Parameters
    ----------
    closed_form : bool or "auto", default "auto"
        How the model computes the sign of the determinant, for
        ``ConstraintMethod.PROJECT``, and the Cayley transform, for
        ``ConstraintMethod.TRANSFORM``:

        - ``True``: written out, with products and sums. It runs on every
          backend, compiled or exported to ONNX;
        - ``False``: by the ``det`` and ``solve`` of the backend. Where they
          do not run it raises: ``det`` compiled by TensorFlow, ``solve``
          compiled by PyTorch, ``solve`` exported to ONNX on PyTorch and
          JAX;
        - ``"auto"``: the faster that runs, as the model runs: compiled
          (``jit_compile`` of the model, as Keras resolves it) or not, or
          exported. ``det`` and ``solve`` on TensorFlow, but the
          determinant written out when compiled; on JAX, ``det`` and
          ``solve`` op by op, written out when compiled or exported;
          written out on PyTorch.

        The value is the same, up to the rounding of float32.
    method : ConstraintMethod or str, default ConstraintMethod.PROJECT
        ``ConstraintMethod.PROJECT`` takes the nearest rotation, from
        the singular value decomposition. ``ConstraintMethod.TRANSFORM``
        maps the Cayley transform ``(1 − A)⁻¹ (1 + A)`` of the
        antisymmetric ``A`` made of the lower triangle of ``z``: it reaches
        every rotation but those by half a turn.

    Raises
    ------
    ValueError
        If ``closed_form`` is not ``"auto"``, ``True`` or ``False``. If the
        last two dim axes are not equal, or not 2, 3 or 4. With
        ``ConstraintMethod.TRANSFORM``, if the value is a rotation by half
        a turn, which the transform cannot reach ("no z gives"). With
        ``closed_form=False``, where the backend cannot compute it: training
        with ``jit_compile=True`` on TensorFlow ("compiles no det"), a
        ``ConstraintMethod.TRANSFORM`` model with ``jit_compile=True`` on
        PyTorch ("torch.compile fails on solve"), or exported by
        ``export_onnx`` on PyTorch and JAX ("exports no solve").

    See Also
    --------
    Inertia : The inertia of a rigid body.
    ConstraintMethod : How training keeps the value inside.
    nnodely.Parameter : A trainable value, which takes a constraint.

    Basic Examples
    --------------
    A quarter turn about the third axis:

    >>> from nnodely import Parameter
    >>> from nnodely import constraints as C
    >>> turn = Parameter(
    ...     "turn",
    ...     value=[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    ...     constraint=C.Rotation(),
    ... )
    >>> turn.constraint
    Rotation(closed_form='auto')

    Scope
    -----
    In a window, every sample is a rotation of its own:

    >>> import numpy as np
    >>> turns = Parameter(
    ...     "turns", value=[np.eye(2), [[0.0, -1.0], [1.0, 0.0]]], tw=2, constraint=C.Rotation()
    ... )
    >>> turns.shape
    Shape(S=(), T=2, D=(2, 2))

    Options
    -------
    Projected, the default, a matrix moves to the nearest rotation.
    ``project`` takes the value and the positions of its dim axes,
    ``(1, 2)`` for a matrix:

    >>> import keras
    >>> nearly = keras.ops.array([[1.0, 0.1], [0.0, 1.0]])
    >>> R = keras.ops.convert_to_numpy(C.Rotation().project(nearly, (1, 2)))
    >>> C.Rotation().contains(R, (1, 2))
    True

    Transformed, a free ``z`` maps to a rotation; one below the diagonal
    gives a quarter turn:

    >>> transformed = C.Rotation(method=C.ConstraintMethod.TRANSFORM)
    >>> z = keras.ops.array([[0.0, 0.0], [1.0, 0.0]])
    >>> np.round(keras.ops.convert_to_numpy(transformed.forward(z, (1, 2))), 4) + 0.0
    array([[ 0., -1.],
           [ 1.,  0.]], dtype=float32)

    ``closed_form=False`` computes it by the ``solve`` of the backend, to
    the same value:

    >>> by_backend = C.Rotation(closed_form=False, method=C.ConstraintMethod.TRANSFORM)
    >>> np.round(keras.ops.convert_to_numpy(by_backend.forward(z, (1, 2))), 4) + 0.0
    array([[ 0., -1.],
           [ 1.,  0.]], dtype=float32)

    Applications
    ------------
    An accelerometer mounted at an unknown angle: its measure turned into
    the frame of the vehicle:

    >>> from nnodely import Input, Linear
    >>> measured = Input("measured", dim=3, tw=1)
    >>> mounting = Parameter("mounting", value=np.eye(3), constraint=C.Rotation())
    >>> Linear(features=3, kernel=mounting, bias=False)(measured).shape
    Shape(S=(), T=1, D=(3,))

    Possible Issues
    ---------------
    Transformed, a rotation by half a turn cannot be reached: use
    ``ConstraintMethod.PROJECT``.

    >>> from nnodely import Parameter
    >>> half_turn = np.diag([-1.0, -1.0, 1.0])
    >>> Parameter("R", value=half_turn, constraint=C.Rotation(method=C.ConstraintMethod.TRANSFORM))
    Traceback (most recent call last):
        ...
    ValueError: Parameter 'R': no z gives the value given as f(z) of its constraint, ...
    >>> Parameter("R", value=half_turn, constraint=C.Rotation()).constraint
    Rotation(closed_form='auto')

    A rotation has 2, 3 or 4 axes; a larger matrix is refused:

    >>> Parameter("R5", dim=(5, 5), constraint=C.Rotation())
    Traceback (most recent call last):
        ...
    ValueError: Parameter 'R5': Rotation does not apply to 5×5 matrices: it keeps rotations of 2, 3 or 4 axes. Declare dim ending in (2, 2), (3, 3) or (4, 4).

    .. versionadded:: 2.1
    """

    def __init__(
        self,
        closed_form: bool | Literal["auto"] = "auto",
        method: ConstraintMethod | str = ConstraintMethod.PROJECT,
    ):
        super().__init__(method)
        # 1 == True: compared by value, 1 and 0 would pass.
        if closed_form != "auto" and not isinstance(closed_form, bool):
            raise ValueError(
                f"Rotation: closed_form is 'auto', True or False, got "
                f"{closed_form!r}: True writes det and solve out, False uses "
                "those of the backend, 'auto' picks the faster that runs."
            )
        self.closed_form = closed_form

    def _closed(self, operation: str) -> bool:
        """Whether ``operation``, ``"det"`` or ``"solve"``, is written out
        rather than taken from the backend."""
        if self.closed_form is True:
            return True
        unsupported = _unsupported(operation)
        if unsupported is not None:
            if self.closed_form is False:
                raise ValueError(
                    f"{self!r}: {unsupported}. Use closed_form=True or 'auto'."
                )
            return True
        if self.closed_form is False:
            return False
        # Measured: those of the backend are the faster on TensorFlow and on
        # JAX op by op, the closed forms on PyTorch and on JAX compiled.
        backend = keras.backend.backend()
        return backend == "torch" or (backend == "jax" and _compiled)

    def check(self, owner, shape):
        k = _square(owner, shape, type(self).__name__, "the rotations")
        if not 2 <= k <= 4:
            raise ValueError(
                f"{owner}: Rotation does not apply to {k}×{k} matrices: it keeps "
                "rotations of 2, 3 or 4 axes. Declare dim ending in (2, 2), "
                "(3, 3) or (4, 4)."
            )

    def project(self, w, dim_axes):
        ops = keras.ops
        u, _, vh = _svd(w)
        # The nearest orthogonal matrix is u vh; turned by the last singular
        # vector, the least weighted, when that is a reflection.
        m = ops.matmul(u, vh)
        k = int(w.shape[-1])
        if not self._closed("det"):
            det = ops.det(m)
        elif k == 2:
            det = m[..., 0, 0] * m[..., 1, 1] - m[..., 0, 1] * m[..., 1, 0]
        elif k == 3:
            # Without axis, torch crosses along the first axis of 3, such
            # as a window of 3 before the matrix.
            det = ops.sum(
                m[..., 0, :] * ops.cross(m[..., 1, :], m[..., 2, :], axis=-1), axis=-1
            )
        else:
            # Laplace on the first two rows: their 2×2 minors on each pair
            # of columns, times those of the last two rows on the other two.
            def minor(row, i, j):
                return (
                    m[..., row, i] * m[..., row + 1, j]
                    - m[..., row, j] * m[..., row + 1, i]
                )

            det = (
                minor(0, 0, 1) * minor(2, 2, 3)
                - minor(0, 0, 2) * minor(2, 1, 3)
                + minor(0, 0, 3) * minor(2, 1, 2)
                + minor(0, 1, 2) * minor(2, 0, 3)
                - minor(0, 1, 3) * minor(2, 0, 2)
                + minor(0, 2, 3) * minor(2, 0, 1)
            )
        sign = ops.sign(det)
        flip = np.ones(k, dtype=np.float32)
        flip[-1] = 0.0
        last = np.zeros(k, dtype=np.float32)
        last[-1] = 1.0
        columns = _tensor(flip) + ops.expand_dims(
            ops.expand_dims(sign, -1), -1
        ) * _tensor(last)
        return ops.matmul(u * columns, vh)

    def forward(self, z, dim_axes):
        ops = keras.ops
        k = int(z.shape[-1])
        below = z * _tensor(_lower(k))
        antisymmetric = below - _transpose(below, ops)
        identity = ops.eye(k)
        if not self._closed("solve"):
            return ops.solve(identity - antisymmetric, identity + antisymmetric)
        # (1 − A)⁻¹ (1 + A) written out.
        norm = ops.sum(below * below, axis=(-2, -1), keepdims=True)
        squared = ops.matmul(antisymmetric, antisymmetric)
        if k < 4:
            return identity + 2.0 * (antisymmetric + squared) / (1.0 + norm)
        # In 4 axes A⁴ + p A² + q² = 0, with p the norm and q the Pfaffian.
        a = antisymmetric
        pfaffian = (
            a[..., 0:1, 1:2] * a[..., 2:3, 3:4]
            - a[..., 0:1, 2:3] * a[..., 1:2, 3:4]
            + a[..., 0:1, 3:4] * a[..., 1:2, 2:3]
        )
        q2 = pfaffian * pfaffian
        cubed = ops.matmul(squared, a)
        return (
            (1.0 + norm - q2) * identity
            + 2.0 * (1.0 + norm) * a
            + 2.0 * squared
            + 2.0 * cubed
        ) / (1.0 + norm + q2)

    def inverse(self, w, dim_axes):
        w = np.asarray(w, dtype=np.float64)
        k = w.shape[-1]
        identity = np.eye(k)
        plus = w + identity
        # By half a turn, R + 1 is singular: the transform cannot reach it.
        if np.any(np.abs(np.linalg.det(plus)) < 1e-6):
            return np.full(w.shape, np.nan, dtype=np.float32)
        antisymmetric = np.swapaxes(
            np.linalg.solve(
                np.swapaxes(plus, -1, -2), np.swapaxes(w - identity, -1, -2)
            ),
            -1,
            -2,
        )
        return (antisymmetric * _lower(k)).astype(np.float32)

    def contains(self, w, dim_axes):
        w = np.asarray(w, dtype=np.float64)
        identity = np.eye(w.shape[-1])
        orthogonal = np.allclose(np.swapaxes(w, -1, -2) @ w, identity, atol=1e-4)
        return bool(orthogonal and np.all(np.linalg.det(w) > 0))

    def get_config(self):
        return {"closed_form": self.closed_form, **super().get_config()}


class SpectralNorm(Constraint):
    r"""Matrices on the last two dim axes whose largest singular value is at
    most ``max_value``.

    Syntax
    ------
    ``SpectralNorm(max_value)``
        The norm of each matrix as an operator, its largest singular value,
        at most ``max_value``; the matrices need not be square.

    Parameters
    ----------
    max_value : float, default 1.0
        The largest singular value, above 0.
    method : ConstraintMethod or str, default ConstraintMethod.PROJECT
        Only ``ConstraintMethod.PROJECT``, which lowers the singular
        values above ``max_value`` to it. A transform would put the singular
        value decomposition in the model, whose gradient is unstable when
        two singular values are equal.

    Raises
    ------
    ValueError
        If ``max_value`` is not above 0, if ``method`` is
        ``ConstraintMethod.TRANSFORM``, or if dim has fewer than two
        axes.

    See Also
    --------
    MaxNorm : The Euclidean norm of vectors.
    PositiveDefinite : Symmetric matrices with eigenvalues at least a bound.
    nnodely.Parameter : A trainable value, which takes a constraint.

    Basic Examples
    --------------
    A matrix whose largest singular value is at most 0.99:

    >>> from nnodely import Parameter
    >>> from nnodely import constraints as C
    >>> A = Parameter("A", value=[[0.9, 0.1], [0.0, 0.8]], constraint=C.SpectralNorm(0.99))
    >>> A.constraint
    SpectralNorm(max_value=0.99)

    Scope
    -----
    In a window, every sample is a matrix of its own:

    >>> import numpy as np
    >>> As = Parameter(
    ...     "As",
    ...     value=[[[0.5, 0.0], [0.0, 0.5]], [[1.0, 0.0], [0.0, 0.2]]],
    ...     tw=2,
    ...     constraint=C.SpectralNorm(),
    ... )
    >>> np.linalg.svd(As.value, compute_uv=False)
    array([[0.5, 0.5],
           [1. , 0.2]], dtype=float32)

    Options
    -------
    Projected, the singular values above ``max_value`` fall to it.
    ``project`` takes the value and the positions of its dim axes, ``(1, 2)``
    for a matrix:

    >>> import keras
    >>> import numpy as np
    >>> projected = C.SpectralNorm(1.0).project(keras.ops.array([[2.0, 0.0], [0.0, 0.5]]), (1, 2))
    >>> np.round(keras.ops.convert_to_numpy(projected), 6) + 0.0
    array([[1. , 0. ],
           [0. , 0.5]], dtype=float32)

    ``max_value`` is the largest singular value:

    >>> projected = C.SpectralNorm(2.0).project(keras.ops.array([[3.0, 0.0], [0.0, 1.0]]), (1, 2))
    >>> np.round(keras.ops.convert_to_numpy(projected), 6) + 0.0
    array([[2., 0.],
           [0., 1.]], dtype=float32)

    Applications
    ------------
    A linear state update ``x[k+1] = A x[k]``: with every singular value of
    ``A`` below 1 the state contracts, and the model stays stable:

    >>> from nnodely import Input, Linear
    >>> state = Input("state", dim=2, tw=1)
    >>> update = Parameter("update", value=[[0.9, 0.1], [0.0, 0.8]], constraint=C.SpectralNorm(0.99))
    >>> Linear(features=2, kernel=update, bias=False)(state).shape
    Shape(S=(), T=1, D=(2,))

    Possible Issues
    ---------------
    It only projects:

    >>> C.SpectralNorm(method=C.ConstraintMethod.TRANSFORM)
    Traceback (most recent call last):
        ...
    ValueError: SpectralNorm cannot keep a value inside its set by method 'transform': use method='project'.

    .. versionadded:: 2.1
    """

    methods = (ConstraintMethod.PROJECT,)

    def __init__(
        self,
        max_value: float = 1.0,
        method: ConstraintMethod | str = ConstraintMethod.PROJECT,
    ):
        super().__init__(method)
        if not max_value > 0:
            raise ValueError(
                f"SpectralNorm: max_value is the largest singular value, above 0, got {max_value!r}."
            )
        self.max_value = float(max_value)

    def check(self, owner, shape):
        dim = tuple(shape.dim)
        if len(dim) < 2:
            raise ValueError(
                f"{owner}: SpectralNorm needs matrices on the last two axes of "
                f"dim, got dim {dim}. Declare them as dim=(m, n)."
            )

    def project(self, w, dim_axes):
        ops = keras.ops
        u, s, vh = _svd(w)
        return ops.matmul(u * ops.expand_dims(ops.minimum(s, self.max_value), -2), vh)

    def contains(self, w, dim_axes):
        largest = np.linalg.svd(np.asarray(w, dtype=np.float64), compute_uv=False)[
            ..., 0
        ]
        return bool(np.all(largest <= self.max_value * (1 + _TOLERANCE)))

    def get_config(self):
        return {**super().get_config(), "max_value": self.max_value}


#: The constraints a Parameter takes, by the class name a model saves.
_CONSTRAINTS: dict[str, type[Constraint]] = {
    cls.__name__: cls
    for cls in (
        Interval,
        Positive,
        Increasing,
        Decreasing,
        Simplex,
        UnitNorm,
        MaxNorm,
        Symmetric,
        PositiveDefinite,
        Inertia,
        Rotation,
        SpectralNorm,
    )
}

__all__ = [
    "ConstraintMethod",
    "Constraint",
    "Interval",
    "Positive",
    "Increasing",
    "Decreasing",
    "Simplex",
    "UnitNorm",
    "MaxNorm",
    "Symmetric",
    "PositiveDefinite",
    "Inertia",
    "Rotation",
    "SpectralNorm",
]
