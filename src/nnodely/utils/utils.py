# This file contains utility functions for the nnodely library.
import math

import keras
from typing import Any, Callable, Collection, cast

from nnodely.core.checks import _shown

_SUPPORTED_OPTIMIZERS = {
    "sgd",
    "rmsprop",
    "adam",
    "adamw",
    "adagrad",
    "adadelta",
    "adamax",
    "adafactor",
    "nadam",
    "ftrl",
    "lion",
}


def _serialized_initializer(initializer):
    """An initializer as a saved config can hold it: its name, or its config."""
    if isinstance(initializer, str):
        return initializer
    return keras.initializers.serialize(initializer)


# Initializers whose values do not depend on the shape they fill.
_SHAPELESS = (
    keras.initializers.Constant,
    keras.initializers.Zeros,
    keras.initializers.Ones,
    keras.initializers.RandomNormal,
    keras.initializers.RandomUniform,
    keras.initializers.TruncatedNormal,
)


def _per_slice_initializer(initializer, draw_shape):
    """Fill a tensor with draws of ``initializer`` of shape ``draw_shape``,
    each as if it owned its own tensor, laid out one after the other.

    Variance scaling reads the fans from the shape it draws, so initialising
    ``[cells, features, out_features]`` in one shot would divide the scale by
    the number of cells: a cell only ever sees ``features`` inputs. So it
    draws the whole tensor at once, its fans read from the axes of one slice,
    as does an initializer that ignores the shape; any other draws the slices
    one by one.
    """
    draw_shape = tuple(int(axis) for axis in draw_shape)
    base = cast(keras.initializers.Initializer, keras.initializers.get(initializer))
    whole = isinstance(base, _SHAPELESS)
    if isinstance(base, keras.initializers.VarianceScaling) and base.input_axes is None:
        # Drawn as (slices, *draw_shape), the fans read from the axes of one
        # slice as compute_fans reads them from draw_shape alone.
        axes = list(range(1, len(draw_shape) + 1))
        fans = {
            "input_axes": axes[:-1] if len(axes) > 1 else axes,
            "output_axes": axes[:-2] + axes[-1:],
        }
        base, whole = type(base).from_config({**base.get_config(), **fans}), True

    def initialize(shape, dtype=None):
        count = math.prod(shape) // math.prod(draw_shape)
        if whole:
            return keras.ops.reshape(base((count, *draw_shape), dtype=dtype), shape)
        # A random initializer draws its seed once and then repeats itself, so
        # reusing one instance would give every slice the same values.
        config = base.get_config()
        slices = []
        for index in range(count):
            slice_config = dict(config)
            if slice_config.get("seed") is not None:
                slice_config["seed"] = config["seed"] + index
            slices.append(type(base).from_config(slice_config)(draw_shape, dtype=dtype))
        return keras.ops.reshape(keras.ops.stack(slices, axis=0), shape)

    return initialize


def _resolve_loss(
    loss: str | dict[str, Any] | keras.losses.Loss | Callable,
) -> keras.losses.Loss | Callable:
    """Resolve any loss supported by the installed Keras version."""
    try:
        resolved = keras.losses.get(loss)
    except Exception as exc:
        raise ValueError(f"Unknown or invalid Keras loss {loss!r}.") from exc

    if not callable(resolved):
        raise TypeError("loss must resolve to a callable Keras loss.")
    return resolved


@keras.saving.register_keras_serializable(package="nnodely")
class MaskedLoss(keras.losses.Loss):
    """Drop the padded target steps, marked with NaN, from a wrapped loss.

    Both sides are zeroed on a padded step, so it contributes exactly zero
    whatever the wrapped loss is. Zeroing the prediction too is what keeps the
    loss finite: a rollout that runs past the end of its simulation is driven by
    the model alone and can overflow, and copying that into the target would
    make the loss ``inf - inf``. The reduction still divides by the padded
    width, so every real step weighs the same across simulations of different
    lengths.

    It is a registered Loss rather than a closure because ``compile`` keeps it
    in the model state, which has to survive an export/import round trip.
    """

    def __init__(self, loss, name="masked_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.loss = keras.losses.get(loss)

    def call(self, y_true, y_pred):
        valid = keras.ops.logical_not(keras.ops.isnan(y_true))
        zero = keras.ops.zeros_like(y_pred)
        y_true = keras.ops.where(valid, y_true, zero)
        y_pred = keras.ops.where(valid, y_pred, zero)
        # A Loss instance is called unreduced, like a loss function: this Loss
        # reduces.
        loss = self.loss.call if isinstance(self.loss, keras.losses.Loss) else self.loss
        if callable(loss):
            return loss(y_true, y_pred)
        else:
            raise TypeError("Wrapped loss must be callable.")

    def get_config(self):
        config = super().get_config()
        config["loss"] = keras.losses.serialize(self.loss)
        return config

    @classmethod
    def from_config(cls, config):
        config = dict(config)
        config["loss"] = keras.losses.deserialize(config["loss"])
        return cls(**config)


def _resolve_optimizer(
    optimizer: str | dict[str, Any] | keras.optimizers.Optimizer | None,
    learning_rate: float,
    optimizer_kwargs: dict[str, Any] | None,
) -> keras.optimizers.Optimizer:
    if optimizer is None:
        optimizer = "adam"

    if optimizer_kwargs and "learning_rate" in optimizer_kwargs:
        raise ValueError(
            "The learning rate is train()'s lr argument: optimizer_kwargs would "
            "be overridden by it, so it cannot hold 'learning_rate'."
        )

    if isinstance(optimizer, str):
        if optimizer.lower() not in _SUPPORTED_OPTIMIZERS:
            raise ValueError(
                f"Unknown or invalid Keras optimizer {optimizer!r}. The supported "
                f"optimizers are: {', '.join(sorted(_SUPPORTED_OPTIMIZERS))}."
            )
        config = keras.optimizers.serialize(keras.optimizers.get(optimizer))
        if type(config) is dict and "config" in config:
            config["config"].update(optimizer_kwargs or {})
            config["config"]["learning_rate"] = learning_rate
        return keras.optimizers.deserialize(config)

    if optimizer_kwargs:
        raise ValueError(
            "optimizer_kwargs can only be used when optimizer is a name. "
            "Configure optimizer instances or serialized configurations "
            "before passing them to train()."
        )

    try:
        resolved = keras.optimizers.get(optimizer)
    except Exception as exc:
        raise ValueError(
            "optimizer is the name of a Keras optimizer, such as 'adam', an "
            "instance, keras.optimizers.Adam(1e-3), or its serialized "
            f"configuration, got {_shown(optimizer)}."
        ) from exc

    if not isinstance(resolved, keras.optimizers.Optimizer):
        raise TypeError(
            "optimizer must resolve to an instance of keras.optimizers.Optimizer."
        )
    return resolved


def _resolve_early_stopping(
    early_stopping: str | dict[str, Any] | keras.callbacks.Callback | None,
    logged: Collection[str],
) -> keras.callbacks.Callback | None:
    """Turn the ``early_stopping`` argument of :meth:`train` into a callback.

    ``logged`` holds the quantities training logs, the ones a Keras
    ``EarlyStopping`` can monitor.
    """
    if early_stopping is None:
        return None

    if isinstance(early_stopping, str):
        callback = keras.callbacks.EarlyStopping(monitor=early_stopping)
    elif isinstance(early_stopping, dict):
        callback = keras.callbacks.EarlyStopping(**early_stopping)
    elif isinstance(early_stopping, keras.callbacks.Callback):
        callback = early_stopping
    else:
        raise TypeError(
            "early_stopping must be the name of a monitored quantity, a "
            "keras.callbacks.EarlyStopping configuration, or a "
            "keras.callbacks.Callback."
        )

    # Keras only warns, at every epoch, about a quantity that is never logged,
    # and never stops: a misspelled name, or a validation loss without val_data.
    if (
        isinstance(callback, keras.callbacks.EarlyStopping)
        and callback.monitor not in logged
    ):
        hint = (
            " Pass val_data to monitor a validation loss."
            if callback.monitor.startswith("val_")
            and not any(name.startswith("val_") for name in logged)
            else ""
        )
        raise ValueError(
            f"Early stopping monitors {callback.monitor!r}, which training "
            f"does not log: it logs {sorted(logged)}.{hint}"
        )
    # Every quantity training logs is a loss, but Keras infers a direction only
    # for the names "loss" and "val_loss": "loss_fit" would raise in "auto" mode.
    if isinstance(callback, keras.callbacks.EarlyStopping) and callback.mode == "auto":
        callback.mode = "min"
    return callback
