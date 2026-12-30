import math
import random
from numbers import Integral
from typing import cast

import numpy as np
import keras

from nnodely.constraints import (
    _CONSTRAINTS,
    Constraint,
    ConstraintMethod,
    Interval,
    _loaded,
    _saved,
)
from nnodely.core.checks import _refuse
from nnodely.core.layer import Layer, _without_ones
from nnodely.core.dag import Table
from nnodely.core.shape import Shape
from nnodely.core.stream import _object_repr
from nnodely.layers.input import _dimension, _positive_sizes
from nnodely.utils.printers import _table
from nnodely.utils.utils import _per_slice_initializer, _serialized_initializer


@keras.saving.register_keras_serializable(package="nnodely")
class ParameterImpl(keras.layers.Layer):
    """A value of fixed shape, the same for every sample of the batch.

    It is called with a tensor of the graph, of which it reads only the batch
    size: the value, laid out as ``shape``, the Shape of its stream, comes
    out ``(batch, *shape)`` like every stream. Called with ``whole=True``, for
    layers that read it whole as one of their weights, it comes out with a
    batch axis of one, ``(1, *shape)``, rather than a copy for every sample.
    Without a value, the initializer fills it with draws of ``draw``, or
    draws it whole when ``draw`` is None.

    With a ``constraint``, the value stays inside its set: projected after
    every step of the optimizer, or the variable a free ``z`` and the value
    ``f(z)``, as its ``method`` says. The constraint acts on the dim axes of
    the value, which ``shape`` tells.
    """

    trainable_value = True

    def __init__(
        self,
        shape,
        value=None,
        initializer="random_normal",
        draw=None,
        constraint=None,
        name=None,
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)

        # A config when import_keras reads it back.
        self.shape = Shape(**shape) if isinstance(shape, dict) else shape
        self.value = (
            None
            if value is None
            else np.asarray(value, dtype=np.float32).reshape(self.shape.tuple)
        )
        self.initializer = initializer
        self.draw = None if draw is None else tuple(int(axis) for axis in draw)
        # A config when import_keras reads it back.
        self.constraint = (
            _loaded(constraint) if isinstance(constraint, dict) else constraint
        )

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "shape": self.shape.get_config(),
                "value": None if self.value is None else self.value.tolist(),
                "initializer": self.initializer,
                "draw": self.draw,
                "constraint": _saved(self.constraint),
            }
        )
        return config

    def _project(self, w):
        """The value back inside the set: what the optimizer calls after
        every step, with the value alone."""
        constraint = cast(Constraint, self.constraint)
        return constraint.project(keras.ops.convert_to_tensor(w), self.shape.dim_axes)

    def _initializer(self):
        """What the variable starts from: the value given, or else draws of
        the initializer, whole or of ``draw`` each. Transformed, the variable
        holds the z of the value given, and a drawn z is the z of f(z)."""
        if self.value is not None:
            start = self.value
            constraint = self.constraint
            if (
                constraint is not None
                and constraint.method is ConstraintMethod.TRANSFORM
            ):
                start = constraint.inverse(start, self.shape.dim_axes)
            return keras.initializers.Constant(value=np.asarray(start).tolist())
        if self.draw is not None:
            return _per_slice_initializer(self.initializer, self.draw)
        return keras.initializers.get(self.initializer)

    def _start_inside(self):
        # The initializer draws without knowing the set: projected once,
        # a drawn value starts inside it. A value given is inside already.
        # The variable has a constraint only when projected.
        if self.value is None and self.variable.constraint is not None:
            self.variable.assign(self._project(self.variable))

    def build(self, input_shape=None):
        constraint = self.constraint
        projected = (
            constraint is not None and constraint.method is ConstraintMethod.PROJECT
        )
        self.variable = self.add_weight(
            name="value",
            shape=self.shape.tuple,
            initializer=self._initializer(),
            trainable=self.trainable_value,
            dtype="float32",
            constraint=self._project if projected else None,
        )
        self._start_inside()
        super().build(input_shape)

    def reinitialize(self):
        """Give the variable an initial value again, as it was first given
        one."""
        initializer = cast(keras.initializers.Initializer, self._initializer())
        self.variable.assign(initializer(tuple(self.variable.shape), dtype="float32"))
        self._start_inside()

    def current(self):
        """The value: the variable, or f of it when transformed."""
        constraint = self.constraint
        if constraint is not None and constraint.method is ConstraintMethod.TRANSFORM:
            return constraint.forward(
                keras.ops.convert_to_tensor(self.variable), self.shape.dim_axes
            )
        return self.variable

    def call(self, anchor, whole=False):
        value = keras.ops.expand_dims(self.current(), 0)
        if anchor is None or whole:
            return value
        batch = keras.ops.shape(anchor)[0]
        return keras.ops.broadcast_to(value, (batch, *self.shape.tuple))


@keras.saving.register_keras_serializable(package="nnodely")
class ConstantImpl(ParameterImpl):
    trainable_value = False


def _declared_shape(owner: str, dim, tw, seq) -> Shape:
    """The shape ``dim``, ``tw`` and ``seq`` declare, the sizes of the axes
    as for an Input: ``dim`` one feature by default, each axis at least 1;
    ``tw`` the window, none by default; ``seq`` the sequence axes,
    outermost first, each of a fixed length since a value holds every step,
    and only with a window."""
    sequence = () if seq is None else _positive_sizes(seq)
    if sequence is None:
        raise ValueError(
            f"{owner}: seq is the length of each sequence axis, an integer or a "
            f"tuple of them, outermost first, each at least 1: a value holds "
            f"every step of its sequence, so none is dynamic; got {seq!r}."
        )
    if sequence and tw is None:
        raise ValueError(
            f"{owner}: a sequence needs a window: declare tw as well, tw=1 "
            "for one sample per step."
        )
    if tw is not None:
        window = _positive_sizes(tw) if isinstance(tw, Integral) else None
        if window is None:
            raise ValueError(
                f"{owner}: tw is the length of the window, an integer of at least "
                f"1, or None for no window; got {tw!r}."
            )
        tw = window[0]
    return Shape(dim=_dimension(owner, dim), tw=tw, seq=sequence)


def _take_axes(shape: tuple, sizes: tuple) -> tuple[int, ...] | None:
    """The axes of ``shape`` that have ``sizes``, in their order: each size
    takes the first axis of that size not taken yet, so axes of one size
    keep their order. None if a size finds none."""
    free, taken = list(range(len(shape))), []
    for size in sizes:
        axis = next((axis for axis in free if shape[axis] == size), None)
        if axis is None:
            return None
        free.remove(axis)
        taken.append(axis)
    return tuple(taken)


def _value_layout(owner: str, value, dim, tw, seq) -> tuple[np.ndarray, Shape]:
    """``value`` laid out ``(*seq, tw, *dim)``, as a tensor holds a sample,
    and the shape of its stream, declared as for an Input
    (:func:`_declared_shape`).

    Without ``dim``, ``seq`` and ``tw`` take the axes of the value of their
    sizes, and the axes they leave are its dim, in their order: all of them
    when neither is given. Like a number, the value then has no window and
    applies to every sample of any stream. A dim of one when they leave none.
    A value of one axis, a list of numbers, holds as many values as the
    shape, in its order, row-major. A value of several axes has the sizes the
    shape declares, in any order: its axes are moved into place, those of one
    size keeping their order.
    """
    array = np.atleast_1d(np.asarray(value, dtype=np.float32))
    if array.size == 0:
        raise ValueError(f"{owner}: value must not be empty.")
    shape = _declared_shape(owner, dim, tw, seq)
    if dim is None:
        # A value's sequence has fixed lengths: none is None.
        sequence = cast(tuple[int, ...], shape.seq)
        outer = (*sequence, *(() if shape.tw is None else (shape.tw,)))
        taken = _take_axes(array.shape, outer)
        if taken is not None:
            rest = tuple(axis for axis in range(array.ndim) if axis not in taken)
            dims = tuple(array.shape[axis] for axis in rest) or (1,)
            array = np.transpose(array, (*taken, *rest)).reshape(*outer, *dims)
            return array, shape.replace(dim=dims)
        if array.ndim > 1:
            raise ValueError(
                f"{owner}: shape error, a value of shape {array.shape} has no "
                f"axes of the sizes seq and tw declare, (*seq, tw) = "
                f"{outer}; the axes they leave are its dim."
            )

    declared = shape.tuple
    if array.ndim == 1:
        if array.size != math.prod(declared):
            raise ValueError(
                f"{owner}: shape error, {array.size} values given where the "
                f"declared shape (*seq, tw, *dim) = {declared} holds "
                f"{math.prod(declared)}."
            )
        return array.reshape(declared), shape
    order = _take_axes(array.shape, declared)
    if order is None or len(order) != array.ndim:
        raise ValueError(
            f"{owner}: shape error, a value of shape {array.shape} does not have "
            f"the sizes of the declared shape (*seq, tw, *dim) = {declared}, "
            f"in any order. Give a value of those sizes, or the "
            f"{math.prod(declared)} values as a list."
        )
    return np.transpose(array, order), shape


class _Value(Layer):
    """What a Parameter and a Constant share: a value the model holds rather
    than reads from data, laid out and batched like any other stream.

    The two differ only in whether training changes the value.
    """

    _impl: type[ParameterImpl] = ParameterImpl
    _trainable = True
    # The shape of the draws filling a value without one; None draws it whole.
    _draw: tuple[int, ...] | None = None
    # Not read from data: without a window it applies to any stream's.
    _is_value = True
    # Read by build_layer and assign, which a Constant shares: it never has one.
    _constraint: Constraint | None = None

    def __init__(self, name, value, initializer, dim, tw, seq):
        owner = type(self).__name__ + ("" if name is None else f" {name!r}")
        if value is None:
            shape = _declared_shape(owner, dim, tw, seq)
        else:
            value, shape = _value_layout(owner, value, dim, tw, seq)

        self._value = value
        self._initializer = initializer

        super().__init__(
            name=name,
            tw=shape.tw,
            dim=shape.dim,
            seq=shape.seq,
            value=None if value is None else value.tolist(),
            initializer=initializer,
        )

    def __repr__(self) -> str:
        # Declared by the user, it prints as its class.
        return _object_repr(self, name=self.name, shape=self.shape)

    def build_layer(self):
        return self._impl(
            shape=self.shape,
            value=self._value,
            initializer=self._initializer,
            draw=self._draw,
            constraint=self._constraint,
            trainable=self._trainable,
            name=self.name,
        )

    def _owner(self) -> str:
        return f"{type(self).__name__} {self.name!r}"

    def _check_inside(self, array: np.ndarray, what: str) -> None:
        """Raise unless ``array`` is inside the set of the constraint: with a
        transform, also unless some z gives it as f(z)."""
        constraint = self._constraint
        if constraint is None:
            return
        dim_axes = self.shape.dim_axes
        if not constraint.contains(array, dim_axes):
            raise ValueError(
                f"{self._owner()}: the {what} is outside the set of its "
                f"constraint, {constraint!r}. Give a value inside it."
            )
        transformed = constraint.method is ConstraintMethod.TRANSFORM
        if transformed and not np.all(np.isfinite(constraint.inverse(array, dim_axes))):
            raise ValueError(
                f"{self._owner()}: no z gives the {what} as f(z) of its "
                f"constraint, {constraint!r}: method 'transform' does not "
                "reach it. Give another value, or use method='project'."
            )

    def get_config(self):
        # Read from no stream, a value keeps its shape in its config rather
        # than taking it from its inputs as other layers do: the sizes of its
        # axes, and the value laid out (*seq, tw, *dim) as they declare it.
        config = super().get_config()
        config.update(self.shape.get_config())
        return config

    def _call(self, xs, whole: bool = False):
        # Read whole, as a layer reads one of its weights, the value keeps a
        # batch axis of one: see ParameterImpl.
        if self._layer is None:
            self._layer = self.build_layer()
        return self._layer(xs[0], whole=whole)

    @property
    def param(self):
        """The Keras variable that holds the current value, ``None`` before
        :meth:`Modely.build`.

        It is laid out as ``value``, ``(*S, T, *D)``, without ``T`` when there
        is no window. Training changes the one of a Parameter not frozen,
        never the one of a Constant. It holds the value itself, unless the
        Parameter has a constraint of method ``ConstraintMethod.TRANSFORM``:
        then it holds the free ``z`` whose ``f(z)`` is the value. ``value``
        reads the value as a NumPy array, and ``assign`` sets it.

        Examples
        --------
        >>> import keras
        >>> import numpy as np
        >>> from nnodely import Input, Modely, Output, Parameter
        >>> k = Parameter("k", value=[1.0, 2.0])
        >>> k.param is None
        True
        >>> v = Input("v", dim=2, tw=1)
        >>> model = Modely("param_demo", inputs=[v], outputs=[Output("y", k * v)]).build()
        >>> _ = k.assign([3.0, 4.0])
        >>> keras.ops.convert_to_numpy(k.param)
        array([3., 4.], dtype=float32)
        >>> k.value
        array([3., 4.], dtype=float32)
        """
        return getattr(self._layer, "variable", None)

    @property
    def value(self):
        """The value as a NumPy array, laid out as :attr:`param`: the one
        declared before :meth:`Modely.build` (``None`` without one), the one
        the model holds after."""
        if self.param is None:
            return self._value
        layer = cast(ParameterImpl, self._layer)
        return keras.ops.convert_to_numpy(layer.current())

    def assign(self, value: float | list | np.ndarray):
        """Set the value of a built model.

        The new value is laid out as the one it replaces, ``(*S, T, *D)``,
        or given as a flat list of as many numbers. With a constraint it
        must be inside the set. With ``ConstraintMethod.TRANSFORM`` it must
        also be the ``f(z)`` of some ``z``, which the variable takes: not on
        the boundary of the set, nor a rotation by half a turn.

        Parameters
        ----------
        value : float, list or numpy.ndarray
            The new value.

        Returns
        -------
        Parameter or Constant
            The object itself, so the call can be chained.

        Raises
        ------
        ValueError
            If the model is not built yet ("build it first"), if the value is
            not laid out as the one it replaces ("shape error"), if it holds
            nan or None, or if it is outside the set of the constraint.

        Examples
        --------
        >>> from nnodely import Input, Modely, Output, Parameter
        >>> from nnodely import constraints as C
        >>> gain = Parameter("gain", value=0.5, constraint=C.Interval(0.0, 1.0))
        >>> x = Input("x", tw=1)
        >>> model = Modely("assign_demo", inputs=[x], outputs=[Output("y", gain * x)]).build()
        >>> gain.assign(0.25).value
        array([0.25], dtype=float32)
        >>> gain.assign(2.0)
        Traceback (most recent call last):
            ...
        ValueError: Parameter 'gain': the value assigned is outside the set of its constraint, Interval(low=0.0, high=1.0). Give a value inside it.

        .. versionadded:: 2.1
        """
        param = self.param
        if param is None:
            raise ValueError(
                f"{self._owner()}: assign sets the value of a built model: "
                "build it first, or declare the value with value=."
            )
        array = np.asarray(value, dtype=np.float32)
        if np.isnan(array).any():  # None too is read as nan
            raise ValueError(
                f"{self._owner()}: the value assigned holds nan or None, which "
                "every output computed with it would be. Give numbers."
            )
        laid_out = self.shape.tuple
        held = math.prod(laid_out)
        if array.shape != laid_out and not (array.ndim <= 1 and array.size == held):
            raise ValueError(
                f"{self._owner()}: shape error, a value of shape {array.shape} "
                f"given where the value is laid out {laid_out}. Give "
                f"a value of that shape, or the {held} values as a list."
            )
        array = array.reshape(laid_out)
        self._check_inside(array, "value assigned")
        constraint = self._constraint
        if constraint is not None and constraint.method is ConstraintMethod.TRANSFORM:
            array = constraint.inverse(array, self.shape.dim_axes)
        param.assign(array)
        return self


def _check_initializer(owner: str, initializer) -> None:
    """Refuse an initializer Keras does not know where it is declared: Keras
    would refuse it at the build, without naming the Parameter."""
    if isinstance(initializer, dict):
        return  # of a saved model
    # Keras draws a seed for every initializer it makes: put back, so that the
    # check does not change the values drawn after keras.utils.set_random_seed.
    state = random.getstate()
    try:
        keras.initializers.get(initializer)
    except ValueError:
        error = ValueError if isinstance(initializer, str) else TypeError
        what = "the name of a Keras initializer or a keras.initializers.Initializer"
        hint = "Such as 'zeros', 'random_normal' or 'glorot_uniform'."
        _refuse(error, owner, "initializer", what, initializer, hint)
    finally:
        random.setstate(state)


class Parameter(_Value):
    r"""A trainable value of a fixed shape, the same for every sample of the
    batch.

    Syntax
    ------
    ``Parameter(name, value=v)``
        Starts from the value ``v``. Every axis of ``v`` is a feature axis.
    ``Parameter(name, dim=d, tw=t, seq=s)``
        Has the shape the sizes declare. ``initializer`` draws its value.
    ``Parameter(name, value=v, dim=d, tw=t, seq=s)``
        Has the declared shape, filled with ``v``.
    ``Parameter(name, ..., trainable=False)``
        Starts frozen: training keeps its value.
    ``Parameter(name, dim=d, initializer=i, draw=p)``
        Draws its value in pieces of shape ``p``, as a layer draws its
        weights.
    ``Parameter(name, ..., constraint=c)``
        Stays inside the set of the constraint ``c`` through training.

    A Parameter is a stream. Use it in arithmetic with other streams, or
    pass it to a layer as one of its weights, as in ``Fir(kernel=p)``.
    Training changes its value, unless it is frozen.

    ``dim``, ``tw`` and ``seq`` are sizes, declared as for an
    :class:`Input`. Without a window, a Parameter applies to every sample
    of the window of any stream it is combined with. The Notes say how a
    ``value`` fills the shape.

    Parameters
    ----------
    name : str, optional
        The name, under which :attr:`Modely.parameters` lists it. The
        default is ``Parameter`` followed by a number.
    value : float, list or numpy.ndarray, optional
        The initial value. Without it, ``initializer`` draws the initial
        value.
    initializer : str or keras.initializers.Initializer, default "random_normal"
        The Keras initializer, by name or object, that draws the initial
        value when ``value`` is not given. It is ignored otherwise.
    tw : int, optional
        The length of the window, ``T``, at least 1. Unlike the ``tw`` of an
        Input, it is one number, not a ``(past, future)`` pair. Without it
        the Parameter has no window.
    dim : int or tuple of int, optional
        The size of each feature axis, ``D``, each at least 1. Without it:

        - one feature, ``(1,)``, when there is no ``value``;
        - the axes of ``value`` that ``tw`` and ``seq`` leave, otherwise.
    seq : int or tuple of int, optional
        The length of each sequence axis, ``S``, outermost first, each at
        least 1. A sequence needs ``tw``. No length is dynamic: the value
        holds every step.
    trainable : bool, default True
        ``False`` keeps the value as it is through training, as
        :meth:`freeze` does.
    draw : tuple of int, optional
        The shape of the pieces ``initializer`` fills the value with, one
        after the other, each drawn as a tensor of its own. Their sizes
        divide the size of the value. Without it, the value is drawn whole.
        It is ignored when ``value`` is given.
    constraint : Constraint or tuple, optional
        The set training keeps the value inside, one of
        :mod:`nnodely.constraints`. It acts on the dim axes: every sample of
        the window and every step of the sequence is a set of its own. A
        tuple ``(low, high)`` is ``constraints.Interval(low, high)``. A
        ``value`` must be inside the set. A drawn value is moved into it once,
        when the model is built. Without it, the value is free.

    Attributes
    ----------
    value
        The value, a NumPy array laid out ``(*S, T, *D)``, without ``T``
        when there is no window. Before :meth:`Modely.build` it is the value
        declared, ``None`` without one; after, the value the model holds,
        which training changes.
    param
        The Keras variable that holds the value, laid out as ``value``.
        ``None`` before :meth:`Modely.build`. With a constraint of method
        ``ConstraintMethod.TRANSFORM`` it holds the free ``z`` whose ``f(z)``
        is the value.
    constraint
        The constraint, ``None`` without one.
    assign
        ``assign(value)`` sets the value of a built model and returns the
        Parameter. The value is laid out as ``value``, or given as a flat
        list of as many numbers, and must be inside the set of the
        constraint: ``ValueError`` otherwise. With
        ``ConstraintMethod.TRANSFORM`` it sets the ``z`` of the value.

    Returns
    -------
    Parameter
        A stream of ``Shape(S, T, D)``, as declared or read from ``value``.
        For example, ``Parameter("w", value=[1.0, 2.0, 3.0], tw=3)`` is
        ``Shape(S=(), T=3, D=(1,))``.

    Raises
    ------
    ValueError
        If a size is not allowed ("dim is the size of each feature axis",
        "tw is the length of the window", "seq is the length of each
        sequence axis"), if ``seq`` is given without ``tw`` ("a sequence
        needs a window"), if ``value`` is empty ("value must not be empty"),
        if ``value`` does not fill the shape ("shape error"), if the
        constraint has no meaning for ``dim``, if ``value`` is outside its
        set ("is outside the set"), or, with ``ConstraintMethod.TRANSFORM``,
        if no ``z`` gives it ("no z gives"). If Keras knows no initializer
        of the name given ("initializer is the name of").
    TypeError
        If ``initializer`` is neither a name nor an initializer. If
        ``constraint`` is neither a constraint of
        :mod:`nnodely.constraints` nor a ``(low, high)`` tuple ("A
        constraint of your own is not supported").

    See Also
    --------
    Constant : A value that training does not change.
    Input : A signal read from data.
    Modely.parameters : The Parameters of a model, as a table.
    Modely.freeze : Freezes Parameters of a model by name.
    Fir : A layer whose weights can be Parameters.

    Notes
    -----
    Like every stream, a Parameter is laid out ``(batch, *S, T, *D)``,
    without ``T`` when it has no window. Every sample of the batch holds the
    same value, ``(*S, T, *D)``.

    A ``value`` fills the shape by these rules:

    - With ``dim``, the shape is the declared one. A list of numbers holds
      exactly as many values as the shape, read in the order ``(*S, T, *D)``
      (row-major). An array of several axes has the declared sizes in any
      order: its axes are moved into place, and axes of one size keep their
      order.
    - Without ``dim``, ``tw`` and each length of ``seq`` take the first free
      axis of ``value`` of that size. The axes left are the features, in
      their order. A list whose length is no such axis fills ``(*S, T)``
      with one feature.
    - Without ``dim``, ``tw`` and ``seq``, every axis of ``value`` is a
      feature axis, and there is no window.

    ==================================================  ===========================
    Declaration                                         Shape
    ==================================================  ===========================
    ``value=2.0``                                       ``S=(), T=None, D=(1,)``
    ``value=[1.0, 2.0, 3.0]``                           ``S=(), T=None, D=(3,)``
    ``value=[[1.0, 2.0, 3.0]]``                         ``S=(), T=None, D=(1, 3)``
    ``value=[1.0, 2.0, 3.0], tw=3``                     ``S=(), T=3, D=(1,)``
    ``value=[1.0, 2.0, 3.0], tw=1, dim=3``              ``S=(), T=1, D=(3,)``
    ``value=np.ones((2, 4, 6)), tw=4``                  ``S=(), T=4, D=(2, 6)``
    ``value=np.ones((3, 2)), tw=2, dim=3``              ``S=(), T=2, D=(3,)``
    ``value=np.arange(6.0), seq=2, tw=3``               ``S=(2,), T=3, D=(1,)``
    ``dim=(3, 2), tw=4``                                ``S=(), T=4, D=(3, 2)``
    ==================================================  ===========================

    The variable the model trains is ``param``, and ``value`` reads it
    as a NumPy array. With a constraint of ``ConstraintMethod.TRANSFORM``
    the variable holds ``z``, and ``value`` is ``f(z)``.

    Basic Examples
    --------------
    A gain that multiplies every sample of a window:

    >>> import keras
    >>> import numpy as np
    >>> from nnodely import Constant, Fir, Input, Modely, Output, Parameter
    >>> gain = Parameter("gain", value=2.0)
    >>> gain.shape
    Shape(S=(), T=None, D=(1,))
    >>> x = Input("x", tw=2)
    >>> model = Modely("gain_demo", inputs=[x], outputs=[Output("y", gain * x)]).build()
    >>> result = model({"x": np.array([[[1.0], [3.0]]])})
    >>> keras.ops.convert_to_numpy(result["y"])
    array([[[2.],
            [6.]]], dtype=float32)
    >>> gain.value
    array([2.], dtype=float32)

    Scope
    -----
    Without ``dim``, ``tw`` and ``seq``, every axis of the value is a feature
    axis:

    >>> Parameter("row", value=[1.0, 2.0, 3.0]).shape
    Shape(S=(), T=None, D=(3,))
    >>> Parameter("matrix", value=[[1.0, 2.0, 3.0]]).shape
    Shape(S=(), T=None, D=(1, 3))

    ``tw`` takes the axis of its size as the window, and the axes left are
    the features:

    >>> Parameter("window", value=[1.0, 2.0, 3.0], tw=3).shape
    Shape(S=(), T=3, D=(1,))
    >>> Parameter("grid", value=np.ones((2, 4, 6)), tw=4).shape
    Shape(S=(), T=4, D=(2, 6))

    With ``dim``, a list fills the shape in row-major order, and an array has
    its axes moved into place:

    >>> Parameter("ramp", value=np.arange(6.0), tw=2, dim=3).value
    array([[0., 1., 2.],
           [3., 4., 5.]], dtype=float32)
    >>> Parameter("moved", value=np.arange(6.0).reshape(3, 2), tw=2, dim=3).value
    array([[0., 2., 4.],
           [1., 3., 5.]], dtype=float32)

    A sequence of windows, and a shape drawn by the initializer:

    >>> Parameter("path", value=np.arange(6.0), seq=2, tw=3).shape
    Shape(S=(2,), T=3, D=(1,))
    >>> Parameter("drawn", dim=(3, 2), tw=4).shape
    Shape(S=(), T=4, D=(3, 2))

    Options
    -------
    ``name`` is the key of the Parameter in the table of the model:

    >>> [p.name for p in model.parameters]
    ['gain']

    ``initializer`` draws the value when there is none:

    >>> ones = Parameter("ones", dim=3, initializer="ones")
    >>> v = Input("v", dim=3, tw=1)
    >>> scaled = Modely("ones_demo", inputs=[v], outputs=[Output("s", v * ones)]).build()
    >>> ones.value
    array([1., 1., 1.], dtype=float32)

    ``trainable=False`` creates the Parameter frozen, and :meth:`unfreeze`
    releases it:

    >>> fixed = Parameter("fixed", value=1.0, trainable=False)
    >>> fixed.trainable
    False
    >>> fixed.unfreeze().trainable
    True

    ``draw`` matters for initializers that scale with the shape they draw,
    as ``"glorot_uniform"`` does. A kernel of 40 filters of 5 samples, drawn
    in pieces of the shape of one filter, has the scale of a filter of 5
    inputs, up to 1.0. Drawn whole, its values stay below 0.18:

    >>> filters = Parameter("filters", tw=5, dim=(40, 1), initializer="glorot_uniform", draw=(5, 1))
    >>> whole = Parameter("whole", tw=5, dim=(40, 1), initializer="glorot_uniform")
    >>> w = Input("w", dim=40, tw=5)
    >>> fir = Fir(kernel=filters, bias=False)(w) + Fir(kernel=whole, bias=False)(w)
    >>> drawn = Modely("draw_demo", inputs=[w], outputs=[Output("f", fir)]).build()
    >>> bool(np.abs(filters.value).max() > 0.5), bool(np.abs(whole.value).max() > 0.5)
    (True, False)

    This is how :class:`Fir`, :class:`Linear`, :class:`PReLU` and
    :class:`BatchNorm` draw the Parameters they make for their weights.

    ``constraint`` keeps the value inside a set. Here a ratio stays between
    0 and 1 while training pushes it toward 3:

    >>> from nnodely import DataLoader
    >>> from nnodely import constraints as C
    >>> ratio = Parameter("ratio", value=0.5, tw=1, constraint=C.Interval(0.0, 1.0))
    >>> ratio.constraint
    Interval(low=0.0, high=1.0)
    >>> u = Input("u", tw=1)
    >>> r = Output("r", ratio * u)
    >>> bounded = Modely("ratio_demo", inputs=[u], outputs=[r])
    >>> _ = bounded.minimize("error", r, 3.0).build()
    >>> data = DataLoader(bounded, source={"u": np.ones(8)})
    >>> _ = bounded.train(data, epochs=20, batch_size=8, optimizer="sgd", lr=0.5, verbose=False)
    >>> ratio.value
    array([[1.]], dtype=float32)

    ``tw`` and ``seq`` are described in Scope, ``dim`` and ``value`` above.

    Applications
    ------------
    The acceleration of a mass-spring-damper, with a trained stiffness and
    damping and a known mass:

    >>> position = Input("position", tw=1)
    >>> velocity = Input("velocity", tw=1)
    >>> force = Input("force", tw=1)
    >>> stiffness = Parameter("stiffness", value=1.0)
    >>> damping = Parameter("damping", value=0.1)
    >>> acceleration = (force - stiffness * position - damping * velocity) / 2.0
    >>> acceleration.shape
    Shape(S=(), T=1, D=(1,))

    Properties & Relations
    ----------------------
    ``param`` is the variable the model trains, and ``value`` reads it
    (without a constraint of ``ConstraintMethod.TRANSFORM``, whose ``value``
    is ``f(param)``):

    >>> bool(np.all(keras.ops.convert_to_numpy(gain.param) == gain.value))
    True

    A :class:`Constant` of the same value has the same shape, but is not
    listed among the Parameters of a model:

    >>> Constant("same", value=2.0).shape
    Shape(S=(), T=None, D=(1,))

    Possible Issues
    ---------------
    A value of three numbers does not fill a window of one sample of one
    feature. Declare the features:

    >>> Parameter("bad", value=[1.0, 2.0, 3.0], tw=1)
    Traceback (most recent call last):
        ...
    ValueError: ...shape error, 3 values given where the declared shape (*seq, tw, *dim) = (1, 1) holds 1.
    >>> Parameter("good", value=[1.0, 2.0, 3.0], tw=1, dim=3).shape
    Shape(S=(), T=1, D=(3,))

    A sequence length cannot be dynamic, since the value holds every step:

    >>> Parameter("steps", seq=-1, tw=1)
    Traceback (most recent call last):
        ...
    ValueError: ...seq is the length of each sequence axis...

    The variable exists only once the model is built: before,
    ``param`` is ``None``.

    >>> Parameter("unbuilt", value=1.0).param is None
    True

    A value outside the set of the constraint is refused. Give one inside:

    >>> Parameter("outside", value=2.0, constraint=(0.0, 1.0))
    Traceback (most recent call last):
        ...
    ValueError: Parameter 'outside': the value given is outside the set of its constraint, Interval(low=0.0, high=1.0). Give a value inside it.

    .. versionadded:: 2.0
    .. versionchanged:: 2.1
       ``constraint``, and ``assign`` to set the value.
    """

    def __init__(
        self,
        name: str | None = None,
        *,
        value: float | list | np.ndarray | None = None,
        initializer: str | keras.initializers.Initializer = "random_normal",
        tw: int | None = None,
        dim: int | tuple[int, ...] | None = None,
        seq: int | tuple[int, ...] | None = None,
        trainable: bool = True,
        draw: tuple[int, ...] | None = None,
        constraint: Constraint | tuple | None = None,
    ):
        self._trainable = bool(trainable)
        super().__init__(name, value, initializer, dim, tw, seq)
        _check_initializer(self._owner(), initializer)
        if isinstance(constraint, tuple) and len(constraint) == 2:
            constraint = Interval(*constraint)
        if constraint is not None:
            if (
                not isinstance(constraint, Constraint)
                or type(constraint) not in _CONSTRAINTS.values()
            ):
                raise TypeError(
                    f"{self._owner()}: constraint is a constraint of "
                    "nnodely.constraints, such as constraints.Positive(), or a "
                    f"(low, high) tuple; got {constraint!r}. A constraint of "
                    "your own is not supported."
                )
            constraint.check(self._owner(), self.shape)
            self._constraint = constraint
            if self._value is not None:
                self._check_inside(self._value, "value given")
        if draw is not None:
            draw = tuple(int(axis) for axis in draw)
            held = math.prod(self.shape.tuple)
            if not draw or min(draw) < 1 or held % math.prod(draw):
                raise ValueError(
                    f"Parameter {self.name!r}: draw is the shape of the pieces "
                    f"the initializer fills the value with, so their sizes "
                    f"divide the {held} values of the shape {self.shape.tuple}; "
                    f"got {draw}."
                )
            self._draw = draw

    @property
    def constraint(self) -> Constraint | None:
        """The set training keeps the value inside, ``None`` without one.

        See Also
        --------
        nnodely.constraints : The constraints, and how they keep a value
            inside.
        """
        return self._constraint

    @property
    def trainable(self) -> bool:
        """Whether training changes the value, ``True`` unless frozen.

        Set it before the model is built or after: the next training follows
        it. A Parameter shared by several models is one value, frozen or
        trained for all of them. The flag is saved with the model.

        See Also
        --------
        Parameter.freeze : Sets it to ``False``.
        Parameter.unfreeze : Sets it to ``True``.
        """
        return self._trainable

    @trainable.setter
    def trainable(self, trainable: bool):
        self._trainable = bool(trainable)
        if self._layer is not None:
            self._layer.trainable = self._trainable

    def freeze(self):
        """Keep the value as it is through training.

        :meth:`unfreeze` undoes it. It sets :attr:`trainable` to ``False``,
        before the model is built or after.

        Returns
        -------
        Parameter
            The Parameter itself, so the call can be chained.

        See Also
        --------
        Parameter.unfreeze : Lets training change the value again.
        Modely.freeze : Freezes Parameters of a model by name.

        Examples
        --------
        >>> from nnodely import Parameter
        >>> k = Parameter("k", value=1.0)
        >>> k.freeze().trainable
        False
        >>> k.unfreeze().trainable
        True
        """
        self.trainable = False
        return self

    def unfreeze(self):
        """Let training change the value again.

        It sets :attr:`trainable` to ``True``, before the model is built or
        after.

        Returns
        -------
        Parameter
            The Parameter itself, so the call can be chained.

        See Also
        --------
        Parameter.freeze : Keeps the value through training.
        Modely.unfreeze : Releases Parameters of a model by name.
        """
        self.trainable = True
        return self

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "initializer": _serialized_initializer(self._initializer),
                "trainable": self._trainable,
            }
        )
        if self._draw is not None:
            config["draw"] = list(self._draw)
        if self._constraint is not None:
            config["constraint"] = _saved(self._constraint)
        return config

    @classmethod
    def from_config(cls, config, preds=None):
        if "constraint" in config:
            config = {**config, "constraint": _loaded(config["constraint"])}
        return super().from_config(config, preds)

    def _reinitialize(self) -> None:
        if self._layer is not None:
            self._layer.reinitialize()


class Parameters(Table):
    """The Parameters of a model, as :attr:`Modely.parameters` lists them.

    It is a list of the Parameter objects. Pick one by its name,
    ``parameters["k"]``, or by its index, ``parameters[0]``: the ``idx``
    column of the table. A name that several Parameters carry raises
    ``ValueError``.

    Printed, it is a table of their names, shapes, numbers of values and
    whether training changes them. A ``constraint`` column shows the
    constraint of each, when one has a constraint. When the models it calls have Parameters
    of their own, a ``model`` column tells whose each is, and the rows of
    each model stand together, between rules. The last row totals the
    values, all and trainable.

    ``groups`` pairs the name of each model with its Parameters, the model
    itself first."""

    _kind, _attr = "Parameter", "parameters"

    _groups: list[tuple[str, list]]
    _models: list

    def __new__(cls, groups: list[tuple[str, list]], title: str = ""):
        table = super().__new__(
            cls, (parameter for _, group in groups for parameter in group)
        )
        table._groups = groups
        table._title = title
        table._models = [model for model, group in groups for _ in group]
        return table

    def _where(self, index, item) -> str:
        return f"in {self._models[index]!r}"

    def __str__(self):
        # The model column only when the models it calls have Parameters.
        by_model = any(group for _, group in self._groups[1:])
        model_column = ("model",) if by_model else ()
        # The constraint column only when a Parameter has one.
        constrained = any(p.constraint is not None for p in self)
        constraint_column = ("constraint",) if constrained else ()
        header = (
            "parameter",
            *model_column,
            "seq",
            "tw",
            "dim",
            "values",
            "trainable",
            *constraint_column,
        )
        sections = []
        for model, group in self._groups:
            rows = [
                (
                    p.name,
                    *((model,) if by_model else ()),
                    str(tuple(p.shape.seq)),
                    "-" if p.shape.tw is None else str(p.shape.tw),
                    str(tuple(p.shape.dim)),
                    str(math.prod(p.shape.tuple)),
                    "yes" if p.trainable else "no",
                    *(
                        (repr(p.constraint) if p.constraint else "",)
                        if constrained
                        else ()
                    ),
                )
                for p in group
            ]
            if rows:
                sections.append(("", rows))
        values = [math.prod(p.shape.tuple) for p in self]
        trainable = sum(v for v, p in zip(values, self) if p.trainable)
        blank = ("",) * (len(model_column) + 3)
        total = (
            "total",
            *blank,
            str(sum(values)),
            str(trainable),
            *(("",) if constrained else ()),
        )
        return _table(header, sections, total, indexed=True)


class Constant(_Value):
    r"""A fixed value of a fixed shape, the same for every sample of the
    batch, which training does not change.

    Syntax
    ------
    ``Constant(name, value=v)``
        Holds the value ``v``. Every axis of ``v`` is a feature axis.
    ``Constant(name, value=v, dim=d, tw=t, seq=s)``
        Has the shape the sizes declare, filled with ``v``.
    ``x * 9.81``
        A number in arithmetic with a stream becomes a Constant without a
        window.

    A Constant is a stream, not a layer: use it in arithmetic with other
    streams, or pass it where a layer takes a value. It declares its shape
    and is filled by its value as a :class:`Parameter` is. Unlike a
    Parameter, it requires a ``value``, and :attr:`Modely.parameters` does
    not list it.

    Parameters
    ----------
    name : str, optional
        The name of the stream. The default is ``Constant`` followed by a
        number.
    value : float, list or numpy.ndarray
        The value. It is required. It fills the shape by the rules of
        :class:`Parameter`.
    tw : int, optional
        The length of the window, ``T``, at least 1. Without it the Constant
        has no window, and applies to every sample of any stream.
    dim : int or tuple of int, optional
        The size of each feature axis, ``D``, each at least 1. Without it,
        the axes of ``value`` that ``tw`` and ``seq`` leave.
    seq : int or tuple of int, optional
        The length of each sequence axis, ``S``, outermost first, each at
        least 1. A sequence needs ``tw``.

    Attributes
    ----------
    value
        The value, a NumPy array laid out ``(*S, T, *D)``, without ``T``
        when there is no window: the one declared before
        :meth:`Modely.build`, the one the model holds after.
    param
        The Keras variable that holds the value, laid out as ``value``.
        ``None`` before :meth:`Modely.build`. Training does not change it.
    assign
        ``assign(value)`` sets the value of a built model and returns the
        Constant. The value is laid out as ``value``, or given as a flat
        list of as many numbers: ``ValueError`` otherwise.

    Returns
    -------
    Constant
        A stream of ``Shape(S, T, D)``, as declared or read from ``value``.
        For example, ``Constant("c", value=[1.0, 2.0, 3.0])`` is
        ``Shape(S=(), T=None, D=(3,))``.

    Raises
    ------
    ValueError
        If ``value`` is ``None`` ("Constant requires a value"), if a size is
        not allowed, if ``seq`` is given without ``tw``, or if ``value``
        does not fill the shape ("shape error").
    TypeError
        If ``value`` is not given.

    See Also
    --------
    Parameter : A value that training changes.
    Input : A signal read from data.

    Notes
    -----
    Like every stream, a Constant is laid out ``(batch, *S, T, *D)``,
    without ``T`` when it has no window. Every sample of the batch holds the
    same value. The table of :class:`Parameter` lists how a value fills the
    shape.

    Basic Examples
    --------------
    An offset added to each feature of every sample:

    >>> import keras
    >>> import numpy as np
    >>> from nnodely import Constant, Input, Modely, Output, Parameter
    >>> offsets = Constant("offsets", value=[1.0, 2.0, 3.0])
    >>> offsets.shape
    Shape(S=(), T=None, D=(3,))
    >>> v = Input("v", dim=3, tw=1)
    >>> model = Modely("offset_demo", inputs=[v], outputs=[Output("y", v + offsets)]).build()
    >>> keras.ops.convert_to_numpy(model({"v": np.zeros((1, 1, 3))})["y"])
    array([[[1., 2., 3.]]], dtype=float32)

    Scope
    -----
    ``tw`` takes the axis of its size as the window:

    >>> Constant("weights", value=[1.0, 2.0, 3.0], tw=3).shape
    Shape(S=(), T=3, D=(1,))

    With ``dim``, the value fills the declared shape:

    >>> Constant("frame", value=[1.0, 2.0, 3.0], tw=1, dim=3).shape
    Shape(S=(), T=1, D=(3,))

    A sequence of windows:

    >>> Constant("steps", value=np.arange(6.0), seq=2, tw=3).shape
    Shape(S=(2,), T=3, D=(1,))

    Options
    -------
    ``name`` names the stream:

    >>> Constant("gravity", value=9.81).name
    'gravity'

    Applications
    ------------
    The weight of a mass of 2 kg, with the gravity a known constant:

    >>> gravity = Constant("g", value=9.81)
    >>> mass = Parameter("mass", value=2.0)
    >>> weight = mass * gravity
    >>> weight.shape
    Shape(S=(), T=None, D=(1,))

    Properties & Relations
    ----------------------
    A Constant is not among the Parameters of a model, and freezing does not
    concern it:

    >>> [p.name for p in model.parameters]
    []

    A number in arithmetic with a stream is a Constant of that value:

    >>> x = Input("x", tw=2)
    >>> same = Modely(
    ...     "same", inputs=[x], outputs=[Output("a", x * 3.0), Output("b", x * Constant("three", value=3.0))]
    ... ).build()
    >>> result = same({"x": np.array([[[1.0], [2.0]]])})
    >>> bool(np.all(keras.ops.convert_to_numpy(result["a"]) == keras.ops.convert_to_numpy(result["b"])))
    True

    Possible Issues
    ---------------
    A Constant has no initializer, so it requires a value:

    >>> Constant("empty", value=None)
    Traceback (most recent call last):
        ...
    ValueError: Constant requires a value.

    .. versionadded:: 2.0
    .. versionchanged:: 2.1
       ``assign``, to set the value.
    """

    _impl = ConstantImpl
    _trainable = False

    def __init__(
        self,
        name: str | None = None,
        *,
        value: float | list | np.ndarray,
        tw: int | None = None,
        dim: int | tuple[int, ...] | None = None,
        seq: int | tuple[int, ...] | None = None,
    ):
        if value is None:
            raise ValueError("Constant requires a value.")
        super().__init__(name, value, None, dim, tw, seq)

    def get_config(self):
        # A Constant is its value: it has no initializer.
        config = super().get_config()
        del config["initializer"]
        return config


def _check_weight_size(layer_name, label, weight_shape, expected):
    """Raise unless a weight tensor ``(batch, ...)`` has the axes of a weight
    of shape ``expected``, axes of size 1 aside: the same number of values
    laid out otherwise would be read as another weight."""
    axes = tuple(int(axis) for axis in weight_shape[1:])
    if _without_ones(axes) != _without_ones(expected):
        raise ValueError(
            f"{layer_name}: its {label} has the axes {axes} where the input asks "
            f"for {tuple(expected)}, axes of size 1 aside. The weights of a layer "
            "fit the input shape they were made for."
        )
