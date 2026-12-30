"""The checks of the settings a user gives: of a layer, a model, a DataLoader.

Each refuses a value of the wrong kind where it is given, rather than letting
it fail later, deep in Keras, or be read as another value: ``int(1.5)`` is 1
and ``bool("false")`` is True. Every refusal reads alike,
``<owner>: <label> is <what it must be>, got <what it is>.``, then how to fix
it when that is not plain. A wrong type is a TypeError, a value out of its
range a ValueError.
"""

import inspect
import math
import numbers
from typing import NoReturn, TypeGuard

import numpy as np


def _is_int(value) -> TypeGuard[int | np.integer]:
    """Whether ``value`` is an int, of Python or of NumPy, and no bool."""
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )


def _is_number(value) -> bool:
    """Whether ``value`` is a real number, of Python or of NumPy, and no bool."""
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def _shown(value) -> str:
    """``value`` as a message names what was given: a value by itself, a
    stream by its class and name, a class by its own, anything else by its
    kind."""
    from nnodely.core.stream import Stream

    if isinstance(value, Stream):
        return f"the {type(value).__name__} {value.name!r}"
    if inspect.isclass(value):
        return f"the class {value.__name__}"
    if value is None or isinstance(
        value, (str, numbers.Number, np.bool_, np.ndarray, list, tuple)
    ):
        return repr(value)
    return f"a {type(value).__name__}"


def _refuse(
    error: type[Exception], owner: str, label: str, what: str, value, hint: str = ""
) -> NoReturn:
    """Raise ``error``: ``label`` of ``owner`` is ``what``, and ``value`` is
    not; ``hint`` says how to fix it. Without an owner the message starts at
    the label."""
    prefix = f"{owner}: " if owner else ""
    raise error(
        f"{prefix}{label} is {what}, got {_shown(value)}."
        + (f" {hint}" if hint else "")
    )


def _checked_int(
    owner: str, label: str, value, minimum: int | None = None, what: str | None = None
) -> int:
    """``value``, the setting ``label`` of ``owner``, as an int: an int of
    Python or of NumPy, at least ``minimum``. A float, even 2.0, or a bool is
    refused rather than truncated. ``what`` says what it is, in place of its
    type."""
    what = what or (
        "an integer"
        if minimum is None
        else "a positive integer"
        if minimum == 1
        else f"an integer of at least {minimum}"
    )
    if not _is_int(value):
        _refuse(TypeError, owner, label, what, value)
    if minimum is not None and value < minimum:
        _refuse(ValueError, owner, label, what, value)
    return int(value)


def _checked_float(
    owner: str,
    label: str,
    value,
    minimum: float | None = None,
    what: str | None = None,
) -> float:
    """``value``, the setting ``label`` of ``owner``, as a float: a number of
    Python or of NumPy, at least ``minimum``, not nan. Kept as a float, it
    saves to JSON, which a NumPy number does not. ``what`` says what it is,
    in place of its type."""
    what = what or (
        "a number"
        if minimum is None
        else "a non-negative number"
        if minimum == 0
        else f"a number of at least {minimum:g}"
    )
    if not _is_number(value):
        _refuse(TypeError, owner, label, what, value)
    value = float(value)
    if math.isnan(value) or (minimum is not None and value < minimum):
        _refuse(ValueError, owner, label, what, value)
    return value


def _checked_bool(owner: str, label: str, value) -> bool:
    """``value``, the setting ``label`` of ``owner``: True or False."""
    if not isinstance(value, (bool, np.bool_)):
        _refuse(TypeError, owner, label, "True or False", value)
    return bool(value)


def _checked_name(owner: str, name) -> str:
    """``name``, the name of ``owner``, which Keras names a layer or an
    input after: Keras refuses a "/" in it, and TensorFlow a backslash."""
    if not isinstance(name, str):
        _refuse(TypeError, owner, "name", "a string", name)
    if not name or "/" in name or "\\" in name:
        what = "a non-empty string without '/' or '\\'"
        _refuse(ValueError, owner, "name", what, name)
    return name


def _check_loader(label: str, data) -> None:
    if not hasattr(data, "as_dict"):
        raise TypeError(
            f"{label} is a DataLoader, got {type(data).__name__}: "
            "DataLoader(model, source=...) lays the data out for the model."
        )
