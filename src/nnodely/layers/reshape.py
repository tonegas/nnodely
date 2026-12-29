from math import prod
from typing import cast

import keras

from nnodely.core.checks import _checked_int, _is_int, _refuse
from nnodely.core.layer import Layer
from nnodely.core.shape import transpose


@keras.saving.register_keras_serializable(package="nnodely")
class ReshapeImpl(keras.layers.Layer):
    """Serializable reshape of the last ``dim_rank`` axes into ``dim``, the
    axes before them kept."""

    def __init__(self, dim, dim_rank: int, name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.dim = tuple(int(size) for size in dim)
        self.dim_rank = int(dim_rank)

    def call(self, x):
        # The axes before the dim are read from the tensor: the batch, and a
        # dynamic sequence, have no size before the data comes.
        shape = cast(tuple, keras.ops.shape(x))
        kept = shape[: len(shape) - self.dim_rank]
        return keras.ops.reshape(x, (*kept, *self.dim))

    def compute_output_shape(self, input_shape):
        return (*input_shape[: len(input_shape) - self.dim_rank], *self.dim)

    def get_config(self):
        return {**super().get_config(), "dim": self.dim, "dim_rank": self.dim_rank}


def _target_dim(owner: str, dim) -> tuple[int, ...]:
    """``dim``, the setting of a Reshape, as a tuple: sizes of at least 1,
    and -1 for at most one axis."""
    what = "an integer or a tuple of them, each at least 1, or -1 for one axis"
    sizes = (dim,) if _is_int(dim) else dim
    if not isinstance(sizes, (list, tuple)) or not sizes:
        _refuse(TypeError, owner, "dim", what, dim)
    if not all(_is_int(size) for size in sizes):
        _refuse(TypeError, owner, "dim", what, dim)
    if any(size < 1 and size != -1 for size in sizes) or list(sizes).count(-1) > 1:
        _refuse(ValueError, owner, "dim", what, dim)
    return tuple(int(size) for size in sizes)


class Reshape(Layer):
    r"""The values of a stream in other dim axes.

    Syntax
    ------
    ``Reshape(dim)(x)``
        The values of ``x``, in the dim axes ``dim``.
    ``Reshape((n, -1))(x)``
        The same, the length of the axis ``-1`` given by the others.

    The values are read and written row by row, the last axis fastest, as
    NumPy and Keras reshape them. The window and the sequence are kept: every
    sample is reshaped by itself. A reshape keeps the order of the values:
    to swap axes, such as to transpose a matrix, use :class:`Transpose`.

    Parameters
    ----------
    dim : int or tuple of int
        The dim axes of the result:

        - each at least 1, or ``-1`` for one axis, whose length the others
          and the size of ``x`` give;
        - they hold as many values as the dim of ``x``.
    name : str, optional
        The name of the layer. The default is ``Reshape`` followed by a
        number.

    Call arguments
    --------------
    x : Stream
        A stream of any shape. The call takes it alone or in a list of one.

    Returns
    -------
    Stream
        ``Shape(S, T, dim)``: the sequence and the window of ``x``, and the
        dim ``dim``. ``D=(7, 10)`` with ``dim=-1`` gives ``D=(70,)``; with
        ``dim=(2, -1)``, ``D=(2, 35)``.

    Raises
    ------
    ValueError
        If ``dim`` holds a different number of values than the dim of ``x``
        ("'x' holds 6 values, D=(2, 3), and the dim (4,) holds 4"), or if an axis
        is below 1 and not -1, or there are two -1.
    TypeError
        If ``dim`` is not an integer or a tuple of them, where the layer is
        configured.

    See Also
    --------
    Flatten : The dim of a stream in one axis, ``Reshape(-1)``.
    Transpose : The dim axes of a stream swapped.
    Select : One index of a dim axis.

    Notes
    -----
    Value :math:`k` of the dim, counted row by row, is value :math:`k` of
    the result. The gradient is the reshape back.

    Basic Examples
    --------------
    Six values, as a matrix of two rows:

    >>> import numpy as np
    >>> from nnodely import Input, Modely, Output, Reshape
    >>> x = Input("x", dim=6)
    >>> model = Modely("rows", inputs=[x], outputs=[Output("y", Reshape((2, 3))(x))]).build()
    >>> model({"x": np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])})["y"]
    array([[[1., 2., 3.],
            [4., 5., 6.]]], dtype=float32)

    Scope
    -----
    The window and the sequence are kept:

    >>> Reshape((2, 3))(Input("w", dim=6, seq=2, tw=4)).shape
    Shape(S=(2,), T=4, D=(2, 3))

    A dynamic sequence is kept too:

    >>> Reshape((2, 3))(Input("dynamic", dim=6, seq=-1, tw=4)).shape
    Shape(S=(dyn,), T=4, D=(2, 3))

    Options
    -------
    ``-1`` takes the length the other axes leave:

    >>> m = Input("m", dim=(4, 3))
    >>> Reshape((2, -1))(m).shape
    Shape(S=(), T=None, D=(2, 6))
    >>> Reshape(-1)(m).shape
    Shape(S=(), T=None, D=(12,))

    An axis of length 1 makes a vector a column:

    >>> Reshape((3, 1))(Input("v", dim=3)).shape
    Shape(S=(), T=None, D=(3, 1))

    ``name`` names the layer:

    >>> Reshape(-1, name="flat")(m).name
    'flat'

    Applications
    ------------
    A pose read from data as sixteen values, made a 4x4 matrix:

    >>> pose = Reshape((4, 4))(Input("pose", dim=16))
    >>> pose.shape
    Shape(S=(), T=None, D=(4, 4))

    Properties & Relations
    ----------------------
    ``Reshape(-1)`` is :class:`Flatten`:

    >>> from nnodely import Flatten
    >>> Flatten()(m).shape
    Shape(S=(), T=None, D=(12,))

    Possible Issues
    ---------------
    The dim must hold as many values as the stream:

    >>> Reshape((5, 2))(m)
    Traceback (most recent call last):
        ...
    ValueError: ...'m' holds 12 values, D=(4, 3), and the dim (5, 2) holds 10...

    A reshape does not transpose: the values keep their order.
    ``Reshape((3, 4))`` of a ``(4, 3)`` matrix is not its transpose; that is
    :class:`Transpose`.

    .. versionadded:: 2.1
    """

    def __init__(self, dim: int | tuple[int, ...], name: str | None = None):
        self._dim = _target_dim(type(self).__name__, dim)
        super().__init__(name=name)
        # Layer takes dim as the shape of the stream itself, so the setting is
        # recorded apart: a call and get_config give it back to the
        # constructor.
        self._properties["dim"] = self._dim

    def _reshaped(self, node) -> tuple[int, ...]:
        """The dim of the result for the stream ``node``, ``-1`` resolved."""
        shape = node.shape
        size = prod(shape.dim)
        known = prod(length for length in self._dim if length != -1)
        if -1 in self._dim and size % known == 0:
            return tuple(
                size // known if length == -1 else length for length in self._dim
            )
        if -1 not in self._dim and known == size:
            return self._dim
        holds = f"a multiple of {known}" if -1 in self._dim else str(known)
        raise ValueError(
            f"{self.name}: {node.name!r} holds {size} values, D={shape.dim}, and "
            f"the dim {self._dim} holds {holds}: give a dim of {size} values, or "
            "-1 for one of its axes."
        )

    def output_shape(self, *inputs):
        return inputs[0].shape.replace(dim=self._reshaped(inputs[0]))

    def build_layer(self):
        shape = self._preds[0].shape  # type: ignore[union-attr]
        return ReshapeImpl(
            dim=self._reshaped(self._preds[0]), dim_rank=shape.dim_rank, name=self.name
        )


class Flatten(Reshape):
    r"""The dim of a stream in one axis, ``Reshape(-1)``.

    Syntax
    ------
    ``Flatten()(x)``
        The values of the dim of ``x``, row by row, in one axis.
    ``Flatten(x)``
        The same: the layer has nothing to configure.

    The values are read row by row, the last axis fastest, as NumPy and
    Keras flatten them. The window and the sequence are kept: every sample
    is flattened by itself.

    Parameters
    ----------
    name : str, optional
        The name of the layer. The default is ``Flatten`` followed by a
        number.

    Call arguments
    --------------
    x : Stream
        A stream of any shape. The call takes it alone or in a list of one.

    Returns
    -------
    Stream
        ``Shape(S, T, (n,))``, with ``n`` the number of values of the dim of
        ``x``: ``D=(7, 10)`` gives ``D=(70,)``.

    See Also
    --------
    Reshape : The values of a stream in any dim axes.
    MatMul : The matrix product, ``a @ b``.

    Notes
    -----
    Value :math:`(i, j)` of a dim :math:`(n, m)` is value :math:`i m + j` of
    the result.

    Basic Examples
    --------------
    A matrix, row by row:

    >>> import numpy as np
    >>> from nnodely import Flatten, Input, Modely, Output
    >>> m = Input("m", dim=(2, 3))
    >>> model = Modely("flat", inputs=[m], outputs=[Output("y", Flatten(m))]).build()
    >>> model({"m": np.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])})["y"]
    array([[1., 2., 3., 4., 5., 6.]], dtype=float32)

    Scope
    -----
    The window and the sequence are kept:

    >>> Flatten()(Input("w", dim=(2, 3), seq=2, tw=4)).shape
    Shape(S=(2,), T=4, D=(6,))

    A dynamic sequence is kept too:

    >>> Flatten()(Input("dynamic", dim=(2, 3), seq=-1, tw=4)).shape
    Shape(S=(dyn,), T=4, D=(6,))

    Options
    -------
    ``name`` names the layer:

    >>> Flatten(name="row_by_row")(m).name
    'row_by_row'

    Applications
    ------------
    Two unit masses, coupled by springs of unit stiffness. Each row of
    ``state`` holds the position and the speed of one mass, and
    :math:`\dot x = A x` reads them as one vector:

    >>> state = Input("state", dim=(2, 2))
    >>> A = np.array([[0.0, 1.0, 0.0, 0.0], [-2.0, 0.0, 1.0, 0.0],
    ...               [0.0, 0.0, 0.0, 1.0], [1.0, 0.0, -2.0, 0.0]])
    >>> rate = A @ Flatten(state)
    >>> rate.shape
    Shape(S=(), T=None, D=(4,))

    Properties & Relations
    ----------------------
    ``Flatten()`` is ``Reshape(-1)``:

    >>> from nnodely import Reshape
    >>> Flatten()(m).shape, Reshape(-1)(m).shape
    (Shape(S=(), T=None, D=(6,)), Shape(S=(), T=None, D=(6,)))

    Possible Issues
    ---------------
    A vector is already flat: ``Flatten`` gives it back as it is.

    >>> Flatten()(Input("v", dim=3)).shape
    Shape(S=(), T=None, D=(3,))

    .. versionadded:: 2.1
    """

    def __init__(self, name: str | None = None):
        super().__init__(-1, name=name)
        # Reshape's setting is no setting of a Flatten.
        del self._properties["dim"]


@keras.saving.register_keras_serializable(package="nnodely")
class TransposeImpl(keras.layers.Layer):
    """Serializable permutation ``axes`` of the last ``len(axes)`` axes, the
    axes before them kept in place."""

    def __init__(self, axes, name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.axes = tuple(int(axis) for axis in axes)

    def call(self, x):
        kept = len(x.shape) - len(self.axes)
        return transpose(x, (*range(kept), *(kept + axis for axis in self.axes)))

    def compute_output_shape(self, input_shape):
        kept = len(input_shape) - len(self.axes)
        return (*input_shape[:kept], *(input_shape[kept + axis] for axis in self.axes))

    def get_config(self):
        return {**super().get_config(), "axes": self.axes}


class Transpose(Layer):
    r"""The dim axes of a stream swapped, or in any other order.

    Syntax
    ------
    ``Transpose()(x)``
        The last two dim axes of ``x`` swapped: every matrix transposed.
    ``x.T``
        The same.
    ``Transpose(axes)(x)``
        The dim axes of ``x`` in the order ``axes``, as
        ``numpy.transpose`` orders them.

    The window and the sequence are kept: every sample is transposed by
    itself. Dim axis ``k`` of the result is dim axis ``axes[k]`` of ``x``.

    Parameters
    ----------
    axes : tuple of int or None, default None
        A permutation of the dim axes of ``x``, counted from 0; a negative
        one counts from the last. ``None`` swaps the last two.
    name : str, optional
        The name of the layer. The default is ``Transpose`` followed by a
        number.

    Call arguments
    --------------
    x : Stream
        A stream of two dim axes at least, or as many as ``axes`` orders.
        The call takes it alone or in a list of one.

    Returns
    -------
    Stream
        ``Shape(S, T, D)`` with the dim axes in the new order: ``D=(6, 7)``
        gives ``D=(7, 6)``; ``D=(5, 2, 3)`` with ``axes=(1, 0, 2)`` gives
        ``D=(2, 5, 3)``.

    Raises
    ------
    ValueError
        If ``x`` has one dim axis and ``axes`` is None ("there is nothing to
        swap"), or if ``axes`` is not a permutation of the dim axes of ``x``.
    TypeError
        If ``axes`` is not None or a tuple of integers, where the layer is
        configured.

    See Also
    --------
    MatMul : The matrix product, ``a @ b``.
    Reshape : The values of a stream in other dim axes, in their order.

    Notes
    -----
    For a matrix, :math:`(A^T)_{ij} = A_{ji}`. The gradient is the
    transpose back.

    Basic Examples
    --------------
    A matrix of two rows, as one of two columns:

    >>> import numpy as np
    >>> from nnodely import Input, Modely, Output, Transpose
    >>> m = Input("m", dim=(2, 3))
    >>> model = Modely("transposed", inputs=[m], outputs=[Output("y", Transpose()(m))]).build()
    >>> model({"m": np.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])})["y"]
    array([[[1., 4.],
            [2., 5.],
            [3., 6.]]], dtype=float32)

    Scope
    -----
    ``x.T`` is the same, and the window and the sequence are kept:

    >>> m.T.shape
    Shape(S=(), T=None, D=(3, 2))
    >>> Input("w", dim=(2, 3), seq=2, tw=4).T.shape
    Shape(S=(2,), T=4, D=(3, 2))

    A dynamic sequence is kept too:

    >>> Input("dynamic", dim=(2, 3), seq=-1, tw=4).T.shape
    Shape(S=(dyn,), T=4, D=(3, 2))

    Of a stack of matrices, every matrix is transposed:

    >>> Input("stack", dim=(5, 2, 3)).T.shape
    Shape(S=(), T=None, D=(5, 3, 2))

    Options
    -------
    ``axes`` orders the dim axes:

    >>> Transpose((1, 0, 2))(Input("cube", dim=(5, 2, 3))).shape
    Shape(S=(), T=None, D=(2, 5, 3))

    ``name`` names the layer:

    >>> Transpose(name="flipped")(m).name
    'flipped'

    Applications
    ------------
    The rotation from the frame of ``R_a`` to that of ``R_b``,
    :math:`R_a^T R_b`:

    >>> R_a, R_b = Input("R_a", dim=(3, 3)), Input("R_b", dim=(3, 3))
    >>> (R_a.T @ R_b).shape
    Shape(S=(), T=None, D=(3, 3))

    Properties & Relations
    ----------------------
    A transpose is no reshape: both give ``D=(3, 2)``, with the values in
    another order.

    >>> from nnodely import Reshape
    >>> outputs = [Output("transposed", m.T), Output("reshaped", Reshape((3, 2))(m))]
    >>> model = Modely("orders", inputs=[m], outputs=outputs).build()
    >>> result = model({"m": np.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])})
    >>> result["transposed"][0].tolist(), result["reshaped"][0].tolist()
    ([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    Possible Issues
    ---------------
    A vector has one dim axis, and nothing to swap. It needs no transpose to
    be multiplied: it is a row on the left of ``@`` and a column on the
    right.

    >>> Input("v", dim=3).T
    Traceback (most recent call last):
        ...
    ValueError: ...'v' has one dim axis, D=(3,): there is nothing to swap...

    .. versionadded:: 2.1
    """

    def __init__(self, axes: tuple[int, ...] | None = None, name: str | None = None):
        if axes is not None:
            if not isinstance(axes, (list, tuple)):
                _refuse(
                    TypeError, "Transpose", "axes", "None or a tuple of integers", axes
                )
            axes = tuple(_checked_int("Transpose", "axes", axis) for axis in axes)
        self._axes = axes
        super().__init__(name=name, axes=axes)

    def _permutation(self, node) -> tuple[int, ...]:
        """The order of the dim axes of ``node`` in the result, checked."""
        shape = node.shape
        rank = shape.dim_rank
        if self._axes is None:
            if rank < 2:
                raise ValueError(
                    f"{self.name}: {node.name!r} has one dim axis, D={shape.dim}: "
                    "there is nothing to swap. A vector multiplies as a row on "
                    "the left of @, v @ A, and as a column on the right, A @ v; "
                    "to give it a second axis, use Reshape((n, 1))."
                )
            return (*range(rank - 2), rank - 1, rank - 2)
        order = tuple(axis + rank if axis < 0 else axis for axis in self._axes)
        if sorted(order) != list(range(rank)):
            raise ValueError(
                f"{self.name}: axes is a permutation of the dim axes of "
                f"{node.name!r}, D={shape.dim}, each of 0 to {rank - 1} once, "
                f"got {self._axes}."
            )
        return order

    def output_shape(self, *inputs):
        shape = inputs[0].shape
        order = self._permutation(inputs[0])
        return shape.replace(dim=tuple(shape.dim[axis] for axis in order))

    def build_layer(self):
        return TransposeImpl(axes=self._permutation(self._preds[0]), name=self.name)
