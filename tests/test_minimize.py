"""Minimizers: registration, removal, and the loss they actually train on.

A minimizer compares a ``source`` stream (the prediction, ``y_pred``) with a
``target`` stream (the reference, ``y_true``) through a Keras loss. Either side
can be a model Output, an intermediate Stream, an Input or one of its windows,
and the target can also be a number, turned into a Constant.

Loss values are checked against a numpy reference computed straight from the
CSV files in ``tests/datasets``, never from the DataLoader or the model, so a
minimizer wired to the wrong signal cannot agree with it. The loss the trainer
sees is read from one full-batch epoch at learning rate zero: the weights do
not move, so the epoch loss is exactly the loss at the initial weights.
"""

import glob
import os
import re
from typing import Any

import keras
import numpy as np
import pandas as pd
import pytest

from nnodely import (
    Constant,
    DataLoader,
    Input,
    Linear,
    Modely,
    Output,
    Parameter,
    Tanh,
)
from conftest import CONVERGED, to_numpy
from nnodely import TimeRange, TimeSelect
from nnodely.core.minimizer import MinimizerModel, _MinimizerTerm
from nnodely.core.stream import Stream
from nnodely.utils.utils import _resolve_loss


DATASETS = os.path.join(os.path.dirname(__file__), "datasets")
FORMAT = {
    "x": "data_1",
    "y": "data_3",
    "x2": ["data_1", "data_2"],
    "y2": ["data_3", "a"],
}


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _column(*names, past=1, future=0, shift=0):
    """CSV columns, one row per window the DataLoader keeps.

    ``past``/``future`` are the deepest windows of the whole model, which set
    the range of end samples every input is aligned to. ``shift=0`` reads the
    last sample of the window, ``shift=1`` the sample after it (``next()``).
    """
    first = max(past - 1, 0)
    chunks = []
    for path in sorted(glob.glob(os.path.join(DATASETS, "*.csv"))):
        frame = pd.read_csv(path)
        values = np.stack([frame[name].to_numpy(np.float32) for name in names], axis=-1)
        chunks.append(values[first + shift : len(values) - future + shift])
    values = np.concatenate(chunks)
    return values[:, 0] if len(names) == 1 else values


def _mse(y_true, y_pred):
    return float(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2))


def _mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_pred) - np.asarray(y_true))))


def _huber(y_true, y_pred, delta=1.0):
    error = np.abs(np.asarray(y_pred) - np.asarray(y_true))
    quadratic = 0.5 * error**2
    linear = delta * error - 0.5 * delta**2
    return float(np.mean(np.where(error <= delta, quadratic, linear)))


def _mean_error(y_true, y_pred):
    return float(np.mean(np.asarray(y_pred) - np.asarray(y_true)))


@keras.saving.register_keras_serializable(package="nnodely_test_minimize")
def signed_error_loss(y_true, y_pred):
    """Asymmetric loss: it tells the prediction from the reference."""
    return keras.ops.mean(y_pred - y_true, axis=-1)


def _load(model):
    return DataLoader(model, source=DATASETS, format=FORMAT)


def _training_loss(model, data):
    """Total loss the trainer computes at the current weights."""
    history = model.train(
        train_data=data,
        epochs=1,
        batch_size=len(data),
        optimizer="sgd",
        lr=0.0,
        shuffle=False,
        verbose=False,
    )
    return history.losses["loss"][0]


def _validation_losses(model, data):
    result = model.validate(data)
    return {name: result.losses[f"loss_{name}"] for name in result.signals}


def _fit(model, data, epochs, lr, **train_kwargs):
    return model.train(
        train_data=data,
        epochs=epochs,
        batch_size=len(data),
        optimizer="sgd",
        lr=lr,
        shuffle=False,
        verbose=False,
        **train_kwargs,
    )


def _f32(values):
    return np.asarray(values, dtype=np.float32)


def _value(parameter):
    return float(np.ravel(to_numpy(parameter.value))[0])


def _gain_model(gain=2.0):
    """``pred = gain * x``: a prediction whose value is known before training."""
    x = Input("x", tw=1)
    k = Parameter(value=[gain])
    pred = x * k
    out = Output("pred", pred)
    return x, k, pred, out


# -----------------------------------------------------------------------------
# Registration
# -----------------------------------------------------------------------------


def test_minimize_returns_the_model_for_chaining():
    x, _, _, out = _gain_model()
    model = Modely("model", inputs=[x], outputs=[out])

    returned = model.minimize("a", out, Input("y", tw=1)).minimize("b", out, 1.0)

    assert returned is model
    assert [m["name"] for m in model._minimizers] == ["a", "b"]


def test_minimize_stores_source_target_and_resolved_loss():
    x, _, _, out = _gain_model()
    target = Input("y", tw=1)
    model = Modely("model", inputs=[x], outputs=[out])

    model.minimize("error", out, target, loss="mae")

    [minimizer] = model._minimizers
    assert minimizer["name"] == "error"
    assert minimizer["source"] is out
    assert minimizer["target"] is target
    assert callable(minimizer["loss"])
    value = minimizer["loss"](_f32([[1.0]]), _f32([[4.0]]))
    np.testing.assert_allclose(to_numpy(value), [3.0])


def test_minimize_default_loss_is_mse():
    x, _, _, out = _gain_model()
    model = Modely("model", inputs=[x], outputs=[out])

    model.minimize("error", out, Input("y", tw=1))

    value = model._minimizers[0]["loss"](_f32([[1.0]]), _f32([[4.0]]))
    np.testing.assert_allclose(to_numpy(value), [9.0])


def test_minimize_without_target_compares_against_a_zero_constant():
    x, _, _, out = _gain_model()
    model = Modely("model", inputs=[x], outputs=[out])

    model.minimize("error", out)

    target = model._minimizers[0]["target"]
    assert isinstance(target, Constant)
    np.testing.assert_allclose(to_numpy(target.value), [0.0])


@pytest.mark.parametrize(
    "number",
    [3.0, 3, np.float32(3.0), np.float64(3.0)],
    ids=["float", "int", "numpy_float32", "numpy_float64"],
)
def test_minimize_numeric_target_becomes_a_constant(number):
    x, _, _, out = _gain_model()
    model = Modely("model", inputs=[x], outputs=[out])

    model.minimize("error", out, number)

    target = model._minimizers[0]["target"]
    assert isinstance(target, Constant)
    np.testing.assert_allclose(to_numpy(target.value), [3.0])


def test_minimize_keeps_an_explicit_constant_target():
    x, _, _, out = _gain_model()
    three = Constant("three", value=[3.0])
    model = Modely("model", inputs=[x], outputs=[out])

    model.minimize("error", out, three)

    assert model._minimizers[0]["target"] is three


@pytest.mark.filterwarnings("ignore:__array__ implementation")
def test_minimize_with_an_existing_name_replaces_it_and_warns():
    x, _, _, out = _gain_model()
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("error", out, Input("y", tw=1))
    model.minimize("other", out, 2.0)

    with pytest.warns(UserWarning, match="'error' already exists.*another name"):
        model.minimize("error", out, 1.0, loss="mae")

    assert [m["name"] for m in model._minimizers] == ["error", "other"]
    replaced = model._minimizers[0]
    np.testing.assert_allclose(replaced["target"].value, [1.0])
    value = replaced["loss"](_f32([[1.0]]), _f32([[4.0]]))
    np.testing.assert_allclose(to_numpy(value), [3.0])


@pytest.mark.filterwarnings("ignore:__array__ implementation")
def test_a_replaced_minimizer_is_the_one_trained():
    x, _, _, out = _gain_model()
    y = Input("y", tw=1)
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("error", out, y)
    with pytest.warns(UserWarning):
        model.minimize("error", out, 3.0)
    model.build()
    data = _load(model)

    X = _column("data_1")
    np.testing.assert_allclose(_training_loss(model, data), _mse(3.0, 2 * X), rtol=1e-5)
    np.testing.assert_allclose(
        _validation_losses(model, data)["error"], _mse(3.0, 2 * X), rtol=1e-5
    )


@pytest.mark.parametrize(
    "source", [3.0, None, [object()]], ids=["number", "none", "list"]
)
def test_minimize_rejects_a_source_that_is_not_a_stream_or_a_name(source):
    x, _, _, out = _gain_model()
    model = Modely("model", inputs=[x], outputs=[out])

    with pytest.raises(TypeError, match="source"):
        model.minimize("error", source, 1.0)
    assert model._minimizers == []


def test_minimize_rejects_a_target_that_is_not_a_stream_a_name_or_a_number():
    x, _, _, out = _gain_model()
    model = Modely("model", inputs=[x], outputs=[out])

    with pytest.raises(TypeError, match="target"):
        model.minimize("error", out, [object()])  # type: ignore
    assert model._minimizers == []


def test_minimize_resolves_the_names_of_the_model_streams():
    x, _, pred, out = _gain_model()
    y = Input("y", tw=1)
    reference = Output("y_ref", y)
    model = Modely("model", inputs=[x, y], outputs=[out, reference])

    model.minimize("outputs", "pred", "y_ref")
    model.minimize("stream_and_input", pred.name, "y")

    by_name = {m["name"]: m for m in model._minimizers}
    assert by_name["outputs"]["source"] is out
    assert by_name["outputs"]["target"] is reference
    assert by_name["stream_and_input"]["source"] is pred
    assert by_name["stream_and_input"]["target"] is y


def test_minimize_by_name_trains_on_the_named_streams():
    x, _, _, out = _gain_model()
    y = Input("y", tw=1)
    reference = Output("y_ref", y)
    model = Modely("model", inputs=[x, y], outputs=[out, reference])
    model.minimize("error", "pred", "y_ref")
    model.build()
    data = _load(model)

    X, Y = _column("data_1"), _column("data_3")
    np.testing.assert_allclose(_training_loss(model, data), _mse(Y, 2 * X), rtol=1e-5)


@pytest.mark.parametrize("side", ["source", "target"])
def test_minimize_rejects_a_name_the_model_does_not_have(side):
    x, _, _, out = _gain_model()
    model = Modely("model", inputs=[x], outputs=[out])

    arguments = {"source": out, "target": 1.0, side: "missing"}
    with pytest.raises(ValueError, match=f"{side} 'missing'"):
        model.minimize("error", **arguments)
    assert model._minimizers == []


def test_minimize_rejects_a_name_shared_by_several_streams():
    # One named layer applied twice gives two streams that carry its name.
    x = Input("x", tw=2)
    shared = Linear(features=1, name="shared_linear")
    first = Output("first", shared(TimeSelect(-1)(x)))
    second = Output("second", shared(x))
    model = Modely("model", inputs=[x], outputs=[first, second])

    with pytest.raises(ValueError, match="ambiguous"):
        model.minimize("error", "shared_linear", 1.0)
    assert model._minimizers == []

    # The Outputs keep distinct names, so they remain nameable.
    model.minimize("error", "first", 1.0)
    assert model._minimizers[0]["source"] is first


def test_minimize_rejects_an_unknown_loss():
    x, _, _, out = _gain_model()
    model = Modely("model", inputs=[x], outputs=[out])

    with pytest.raises(ValueError, match="loss"):
        model.minimize("error", out, 1.0, loss="not_a_keras_loss")
    assert model._minimizers == []


# -----------------------------------------------------------------------------
# Removal
# -----------------------------------------------------------------------------


def test_a_removed_minimizer_leaves_the_others_in_order():
    x, _, _, out = _gain_model()
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("a", out, 1.0)
    model.minimize("b", out, 2.0)
    model.minimize("c", out, 3.0)

    model.minimizers["b"].remove()

    assert [m["name"] for m in model._minimizers] == ["a", "c"]


def test_a_minimizer_is_removed_once_picked_and_is_then_gone():
    x, _, _, out = _gain_model()
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("a", out, 1.0)

    # An unknown name picks nothing, as in every table: nothing is removed.
    with pytest.raises(KeyError, match=r"no minimizer named 'missing'.*\['a'\]"):
        model.minimizers["missing"].remove()
    assert [m["name"] for m in model._minimizers] == ["a"]
    # Removed, the row picked before is no longer the model's: setting it
    # would be lost, so it raises.
    picked = model.minimizers["a"]
    picked.remove()
    assert list(model.minimizers) == []
    with pytest.raises(ValueError, match="'a' was removed from model 'model'"):
        picked.gain = 2.0


def test_a_removed_name_can_be_registered_again():
    x, _, _, out = _gain_model()
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("error", out, 1.0)

    model.minimizers["error"].remove()
    model.minimize("error", out, 2.0)

    [minimizer] = model._minimizers
    np.testing.assert_allclose(minimizer["target"].value, [2.0])


def test_train_after_removing_every_minimizer_raises():
    x, _, _, out = _gain_model()
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("error", out, Input("y", tw=1))
    model.build()
    data = _load(model)

    model.minimizers["error"].remove()

    with pytest.raises(ValueError, match="No minimizers"):
        model.train(train_data=data, epochs=1, verbose=False)


# -----------------------------------------------------------------------------
# Loss values: which signals a minimizer compares
#
# Every case returns the model and the loss each minimizer must report, from
# a model whose prediction is ``pred = 2 * x`` before training.
# -----------------------------------------------------------------------------


def _case_output_vs_input_window():
    x, _, _, out = _gain_model()
    y = Input("y", tw=1)
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("error", out, y)
    X, Y = _column("data_1"), _column("data_3")
    return model, {"error": _mse(Y, 2 * X)}


def _case_stream_vs_input_window():
    x, _, pred, out = _gain_model()
    y = Input("y", tw=1)
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("error", pred, y)
    X, Y = _column("data_1"), _column("data_3")
    return model, {"error": _mse(Y, 2 * X)}


def _case_output_vs_input():
    # The Input itself is read whole, without tw: so is the prediction.
    x, y = Input("x", tw=1), Input("y", tw=1)
    out = Output("pred", x * Parameter(value=[2.0]))
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("error", out, y)
    X, Y = _column("data_1"), _column("data_3")
    return model, {"error": _mse(Y, 2 * X)}


def _case_input_vs_output():
    # The Input itself is read whole, without tw: so is the prediction.
    x, y = Input("x", tw=1), Input("y", tw=1)
    out = Output("pred", x * Parameter(value=[2.0]))
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("error", y, out)
    X, Y = _column("data_1"), _column("data_3")
    return model, {"error": _mse(2 * X, Y)}


def _case_input_window_vs_output():
    # The orientation examples/mass_estimation uses: the measured signal first.
    x, _, _, out = _gain_model()
    y = Input("y", tw=1)
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("error", y, out)
    X, Y = _column("data_1"), _column("data_3")
    return model, {"error": _mse(2 * X, Y)}


def _case_input_window_vs_input_window():
    # No trainable weight on either side: a baseline between two measurements.
    x, _, _, out = _gain_model()
    y = Input("y", tw=1)
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("error", x, y)
    X, Y = _column("data_1"), _column("data_3")
    return model, {"error": _mse(Y, X)}


def _case_output_vs_float():
    x, _, _, out = _gain_model()
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("error", out, 3.0)
    X = _column("data_1")
    return model, {"error": _mse(3.0, 2 * X)}


def _case_output_vs_int():
    x, _, _, out = _gain_model()
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("error", out, 3)
    X = _column("data_1")
    return model, {"error": _mse(3.0, 2 * X)}


def _case_output_vs_none():
    x, _, _, out = _gain_model()
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("error", out)
    X = _column("data_1")
    return model, {"error": _mse(0.0, 2 * X)}


def _case_output_vs_constant():
    x, _, _, out = _gain_model()
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("error", out, Constant("three", value=[3.0]))
    X = _column("data_1")
    return model, {"error": _mse(3.0, 2 * X)}


def _case_stream_vs_float():
    x, _, pred, out = _gain_model()
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("error", pred, 3.0)
    X = _column("data_1")
    return model, {"error": _mse(3.0, 2 * X)}


def _case_output_vs_computed_stream():
    x, _, _, out = _gain_model()
    y = Input("y", tw=1)
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("error", out, y * 0.5)
    X, Y = _column("data_1"), _column("data_3")
    return model, {"error": _mse(0.5 * Y, 2 * X)}


def _case_output_vs_layer_of_one_input():
    # A single-input layer on the target: the target is tanh(y), not y.
    x, _, _, out = _gain_model()
    y = Input("y", tw=1)
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("error", out, Tanh()(y))
    X, Y = _column("data_1"), _column("data_3")
    return model, {"error": _mse(np.tanh(Y), 2 * X)}


def _case_output_vs_output():
    x, _, _, out = _gain_model()
    other = Output("pred_unit", x * Parameter(value=[1.0]))
    model = Modely("model", inputs=[x], outputs=[out, other])
    model.minimize("error", out, other)
    X = _column("data_1")
    return model, {"error": _mse(X, 2 * X)}


def _case_output_vs_output_of_an_input_window():
    x, _, _, out = _gain_model()
    y = Input("y", tw=1)
    reference = Output("y_ref", y)
    model = Modely("model", inputs=[x, y], outputs=[out, reference])
    model.minimize("error", out, reference)
    X, Y = _column("data_1"), _column("data_3")
    return model, {"error": _mse(Y, 2 * X)}


def _case_one_source_two_targets():
    x, _, _, out = _gain_model()
    y = Input("y", tw=1)
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("to_y", out, y)
    model.minimize("to_zero", out, 0.0)
    X, Y = _column("data_1"), _column("data_3")
    return model, {"to_y": _mse(Y, 2 * X), "to_zero": _mse(0.0, 2 * X)}


def _case_one_target_two_sources():
    x, _, _, out = _gain_model()
    y = Input("y", tw=1)
    target = y
    other = Output("pred_unit", x * Parameter(value=[1.0]))
    model = Modely("model", inputs=[x], outputs=[out, other])
    model.minimize("double", out, target)
    model.minimize("unit", other, target, loss="mae")
    X, Y = _column("data_1"), _column("data_3")
    return model, {"double": _mse(Y, 2 * X), "unit": _mae(Y, X)}


def _case_target_narrower_than_its_input():
    # y carries a 3-sample window elsewhere; the target is its last sample only.
    x, _, _, out = _gain_model()
    y = Input("y", tw=3)
    history = Output("y_history", y)
    model = Modely("model", inputs=[x, y], outputs=[out, history])
    model.minimize("error", out, TimeSelect(-1)(y))
    X, Y = _column("data_1", past=3), _column("data_3", past=3)
    return model, {"error": _mse(Y, 2 * X)}


def _case_next_target_with_a_past_window():
    # Autoregressive shape: y's past is an input, y's next sample the target.
    x, _, _, out = _gain_model()
    y = Input("y", tw=(2, 1))
    history = Output("y_history", TimeRange(0, 2)(y))
    model = Modely("model", inputs=[x, y], outputs=[out, history])
    model.minimize("error", out, TimeSelect(-1)(y))
    X = _column("data_1", past=2, future=1)
    Y_next = _column("data_3", past=2, future=1, shift=1)
    return model, {"error": _mse(Y_next, 2 * X)}


def _case_next_source_vs_output():
    # examples/mass_estimation: minimize(name, TimeSelect(-1)(signal), Output)
    x, _, _, out = _gain_model()
    y = Input("y", tw=(0, 1))
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("error", y, out)
    X = _column("data_1", future=1)
    Y_next = _column("data_3", future=1, shift=1)
    return model, {"error": _mse(2 * X, Y_next)}


def _case_multi_dimensional_signals():
    x2 = Input("x2", dim=2, tw=1)
    y2 = Input("y2", dim=2, tw=1)
    pred = x2 * Parameter(value=[2.0])
    out = Output("pred", pred)
    model = Modely("model", inputs=[x2], outputs=[out])
    model.minimize("to_y", out, y2)
    model.minimize("to_three", out, 3.0)
    X = _column("data_1", "data_2")
    Y = _column("data_3", "a")
    return model, {"to_y": _mse(Y, 2 * X), "to_three": _mse(3.0, 2 * X)}


LOSS_CASES = {
    "output_vs_input_window": _case_output_vs_input_window,
    "stream_vs_input_window": _case_stream_vs_input_window,
    "output_vs_input": _case_output_vs_input,
    "input_vs_output": _case_input_vs_output,
    "input_window_vs_output": _case_input_window_vs_output,
    "input_window_vs_input_window": _case_input_window_vs_input_window,
    "output_vs_float": _case_output_vs_float,
    "output_vs_int": _case_output_vs_int,
    "output_vs_none": _case_output_vs_none,
    "output_vs_constant": _case_output_vs_constant,
    "stream_vs_float": _case_stream_vs_float,
    "output_vs_computed_stream": _case_output_vs_computed_stream,
    "output_vs_layer_of_one_input": _case_output_vs_layer_of_one_input,
    "output_vs_output": _case_output_vs_output,
    "output_vs_output_of_an_input_window": _case_output_vs_output_of_an_input_window,
    "one_source_two_targets": _case_one_source_two_targets,
    "one_target_two_sources": _case_one_target_two_sources,
    "target_narrower_than_its_input": _case_target_narrower_than_its_input,
    "next_target_with_a_past_window": _case_next_target_with_a_past_window,
    "next_source_vs_output": _case_next_source_vs_output,
    "multi_dimensional_signals": _case_multi_dimensional_signals,
}


# Two measurements compared with each other can be scored, but not trained on.
TRAINING_CASES = {
    name: case
    for name, case in LOSS_CASES.items()
    if name != "input_window_vs_input_window"
}


@pytest.mark.extended
@pytest.mark.parametrize("case", TRAINING_CASES)
def test_training_loss_compares_the_declared_signals(case):
    model, expected = TRAINING_CASES[case]()
    model.build()
    data = _load(model)

    loss = _training_loss(model, data)

    np.testing.assert_allclose(loss, sum(expected.values()), rtol=1e-5)


@pytest.mark.extended
@pytest.mark.parametrize("case", LOSS_CASES)
def test_validation_loss_compares_the_declared_signals(case):
    model, expected = LOSS_CASES[case]()
    model.build()
    data = _load(model)

    losses = _validation_losses(model, data)

    assert set(losses) == set(expected)
    for name, value in expected.items():
        np.testing.assert_allclose(losses[name], value, rtol=1e-5, err_msg=name)


def test_training_on_no_trainable_weight_is_refused():
    """A network with weights, but no minimizer that reaches any of them."""
    model, _ = _case_input_window_vs_input_window()
    model.build()
    data = _load(model)

    with pytest.raises(ValueError, match="trainable weight"):
        _training_loss(model, data)


@pytest.mark.filterwarnings("ignore:__array__ implementation")
def test_a_minimizer_without_trainable_weights_warns_and_adds_a_constant():
    x, _, _, out = _gain_model()
    y = Input("y", tw=1)
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("fit", out, y)
    model.minimize("baseline", x, y)
    model.build()
    data = _load(model)

    with pytest.warns(
        UserWarning, match=r"no trainable weight.*\['baseline'\]\.remove"
    ):
        loss = _training_loss(model, data)

    X, Y = _column("data_1"), _column("data_3")
    np.testing.assert_allclose(loss, _mse(Y, 2 * X) + _mse(Y, X), rtol=1e-5)


# -----------------------------------------------------------------------------
# Loss types
# -----------------------------------------------------------------------------


LOSS_TYPES = {
    "mse_name": ("mse", _mse),
    "mae_name": ("mae", _mae),
    "huber_name": ("huber", _huber),
    "loss_instance": (keras.losses.MeanAbsoluteError(), _mae),
    "loss_config": ({"class_name": "MeanSquaredError", "config": {}}, _mse),
    "custom_callable": (signed_error_loss, _mean_error),
}


@pytest.mark.extended
@pytest.mark.parametrize("kind", LOSS_TYPES)
def test_each_loss_type_is_the_one_trained_and_validated(kind):
    loss, reference = LOSS_TYPES[kind]
    x, _, _, out = _gain_model()
    y = Input("y", tw=1)
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("error", out, y, loss=loss)
    model.build()
    data = _load(model)
    X, Y = _column("data_1"), _column("data_3")
    expected = reference(Y, 2 * X)

    np.testing.assert_allclose(_training_loss(model, data), expected, rtol=1e-5)
    np.testing.assert_allclose(
        _validation_losses(model, data)["error"], expected, rtol=1e-5
    )


@pytest.mark.extended
@pytest.mark.parametrize("swapped", [False, True], ids=["source_first", "target_first"])
def test_source_is_the_prediction_and_target_the_reference(swapped):
    """An asymmetric loss sees ``y_true = target`` and ``y_pred = source``."""
    x, _, _, out = _gain_model()
    y = Input("y", tw=1)
    model = Modely("model", inputs=[x], outputs=[out])
    if swapped:
        model.minimize("error", y, out, loss=signed_error_loss)
    else:
        model.minimize("error", out, y, loss=signed_error_loss)
    model.build()
    data = _load(model)
    X, Y = _column("data_1"), _column("data_3")
    expected = _mean_error(2 * X, Y) if swapped else _mean_error(Y, 2 * X)

    np.testing.assert_allclose(_training_loss(model, data), expected, rtol=1e-5)
    np.testing.assert_allclose(
        _validation_losses(model, data)["error"], expected, rtol=1e-5
    )


# -----------------------------------------------------------------------------
# Training: the gradient reaches the weights behind each side
# -----------------------------------------------------------------------------


def _proportional_data(model, gain=3.0, samples=8):
    x = np.linspace(0.5, 1.5, samples, dtype=np.float32)
    return DataLoader(model, source={"x": x, "y": gain * x})


@pytest.mark.extended
def test_float_target_drives_the_source_to_it():
    x = Input("x", tw=1)
    k = Parameter(value=[1.0])
    out = Output("pred", x * k)
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("error", out, 6.0)
    model.build()
    data = DataLoader(model, source={"x": np.full(8, 2.0, dtype=np.float32)})

    _fit(model, data, epochs=60, lr=0.05, **CONVERGED)

    np.testing.assert_allclose(_value(k), 3.0, atol=1e-3)


@pytest.mark.slow
@pytest.mark.parametrize("swapped", [False, True], ids=["source_first", "target_first"])
def test_output_is_trained_whichever_side_it_is_declared_on(swapped):
    x = Input("x", tw=1)
    y = Input("y", tw=1)
    k = Parameter(value=[1.0])
    out = Output("pred", x * k)
    model = Modely("model", inputs=[x], outputs=[out])
    if swapped:
        model.minimize("error", y, out)
    else:
        model.minimize("error", out, y)
    model.build()

    _fit(model, _proportional_data(model), epochs=300, lr=0.2, **CONVERGED)

    np.testing.assert_allclose(_value(k), 3.0, atol=1e-3)


@pytest.mark.slow
def test_computed_target_is_trained_against():
    x = Input("x", tw=1)
    y = Input("y", tw=1)
    k = Parameter(value=[1.0])
    out = Output("pred", x * k)
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("error", out, y * 0.5)
    model.build()

    _fit(model, _proportional_data(model, gain=6.0), epochs=300, lr=0.2, **CONVERGED)

    np.testing.assert_allclose(_value(k), 3.0, atol=1e-3)


@pytest.mark.slow
def test_output_vs_output_trains_both_sides():
    x = Input("x", tw=1)
    y = Input("y", tw=1)
    k_fit = Parameter(value=[1.0])
    k_follow = Parameter(value=[0.0])
    fit = Output("fit", x * k_fit)
    follow = Output("follow", x * k_follow)
    model = Modely("model", inputs=[x], outputs=[fit, follow])
    model.minimize("fit_error", fit, y)
    model.minimize("follow_error", follow, fit)
    model.build()
    data = DataLoader(
        model,
        source={
            "x": np.ones(8, dtype=np.float32),
            "y": np.full(8, 3.0, dtype=np.float32),
        },
    )

    _fit(model, data, epochs=300, lr=0.1, **CONVERGED)

    np.testing.assert_allclose(_value(k_fit), 3.0, atol=1e-3)
    np.testing.assert_allclose(_value(k_follow), 3.0, atol=1e-3)


@pytest.mark.slow
@pytest.mark.parametrize("rebuild", [True, False], ids=["rebuilt", "not_rebuilt"])
@pytest.mark.filterwarnings("ignore:Gradients do not exist")
def test_a_removed_minimizer_no_longer_trains_its_weights(rebuild):
    x = Input("x", tw=1)
    y = Input("y", tw=1)
    k_kept = Parameter(value=[1.0])
    k_removed = Parameter(value=[1.0])
    kept = Output("kept", x * k_kept)
    removed = Output("removed", x * k_removed)
    model = Modely("model", inputs=[x], outputs=[kept, removed])
    model.minimize("kept_error", kept, y)
    model.minimize("removed_error", removed, 10.0)
    model.build()

    model.minimizers["removed_error"].remove()
    if rebuild:
        model.build()
    _fit(model, _proportional_data(model), epochs=300, lr=0.2, **CONVERGED)

    np.testing.assert_allclose(_value(k_kept), 3.0, atol=1e-3)
    np.testing.assert_allclose(_value(k_removed), 1.0)


def test_removed_minimizer_is_not_validated():
    x, _, _, out = _gain_model()
    y = Input("y", tw=1)
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("kept", out, y)
    model.minimize("removed", out, 3.0)
    model.build()
    model.minimizers["removed"].remove()
    data = _load(model)

    losses = _validation_losses(model, data)

    X, Y = _column("data_1"), _column("data_3")
    assert set(losses) == {"kept"}
    np.testing.assert_allclose(losses["kept"], _mse(Y, 2 * X), rtol=1e-5)
    np.testing.assert_allclose(_training_loss(model, data), _mse(Y, 2 * X), rtol=1e-5)


def test_minimizer_added_after_build_is_trained_after_rebuilding():
    x, k, pred, out = _gain_model()
    y = Input("y", tw=1)
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("to_y", out, y)
    model.build()

    model.minimize("stream_to_three", pred, 3.0)
    model.build()
    data = _load(model)

    X, Y = _column("data_1"), _column("data_3")
    expected = _mse(Y, 2 * X) + _mse(3.0, 2 * X)
    np.testing.assert_allclose(_training_loss(model, data), expected, rtol=1e-5)


def test_training_a_minimizer_added_after_build_asks_for_a_rebuild():
    """A minimizer on a stream the built graph does not expose needs build()."""
    x, _, pred, out = _gain_model()
    y = Input("y", tw=1)
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("to_y", out, y)
    model.build()
    data = _load(model)

    model.minimize("stream_to_three", pred, 3.0)

    with pytest.raises(ValueError, match="build"):
        model.train(train_data=data, epochs=1, verbose=False)


def test_streams_of_different_shapes_are_not_broadcast():
    """One sample against a whole window is an error, not a broadcast loss:
    refused when the minimizer is declared, not once training runs."""
    x = Input("x", tw=3)
    y = Input("y", tw=1)
    window = Output("window", x * Parameter(value=[2.0]))
    model = Modely("model", inputs=[x], outputs=[window])

    with pytest.raises(ValueError, match="'window' of shape .* with 'y' .* same shape"):
        model.minimize("error", window, y)
    assert not model.minimizers


# -----------------------------------------------------------------------------
# Gains: the weight of each minimizer in the total loss
# -----------------------------------------------------------------------------


def test_minimize_default_gain_is_one():
    x, _, _, out = _gain_model()
    model = Modely("model", inputs=[x], outputs=[out])

    model.minimize("error", out, 1.0)

    assert model._minimizers[0]["gain"] == 1.0


def test_gains_weight_the_total_loss_but_not_the_logged_losses():
    """As Keras does with loss_weights: each minimizer logs its own loss."""
    x, _, _, out = _gain_model()
    y = Input("y", tw=1)
    unit = Output("pred_unit", x * Parameter(value=[1.0]))
    model = Modely("model", inputs=[x], outputs=[out, unit])
    model.minimize("half", out, y, gain=0.5)
    model.minimize("double", unit, 3.0, gain=2)
    model.build()
    data = _load(model)
    X, Y = _column("data_1"), _column("data_3")
    half, double = _mse(Y, 2 * X), _mse(3.0, X)

    history = model.train(
        train_data=data,
        epochs=1,
        batch_size=len(data),
        optimizer="sgd",
        lr=0.0,
        shuffle=False,
        verbose=False,
    )

    np.testing.assert_allclose(
        history.losses["loss"][0], 0.5 * half + 2 * double, rtol=1e-5
    )
    np.testing.assert_allclose(history.losses["loss_half"][0], half, rtol=1e-5)
    np.testing.assert_allclose(history.losses["loss_double"][0], double, rtol=1e-5)
    losses = _validation_losses(model, data)
    np.testing.assert_allclose(losses["half"], half, rtol=1e-5)
    np.testing.assert_allclose(losses["double"], double, rtol=1e-5)


def test_two_minimizers_on_one_source_each_log_their_own_loss():
    # Keyed by their source, both were once logged as "loss_pred": the history
    # kept one of the two, and the printer showed it in both columns.
    x, _, _, out = _gain_model()
    y = Input("y", tw=1)
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("squared", out, y, loss="mse")
    model.minimize("absolute", out, y, loss="mae")
    model.build()
    data = _load(model)
    X, Y = _column("data_1"), _column("data_3")
    squared, absolute = _mse(Y, 2 * X), float(np.mean(np.abs(Y - 2 * X)))

    history = model.train(
        train_data=data,
        epochs=1,
        batch_size=len(data),
        optimizer="sgd",
        lr=0.0,
        shuffle=False,
        verbose=False,
    )

    np.testing.assert_allclose(history.losses["loss_squared"][0], squared, rtol=1e-5)
    np.testing.assert_allclose(history.losses["loss_absolute"][0], absolute, rtol=1e-5)
    np.testing.assert_allclose(history.losses["loss"][0], squared + absolute, rtol=1e-5)


@pytest.mark.extended
def test_any_name_logs_a_loss_of_its_own_beside_the_totals():
    # A minimizer's loss is logged as loss_<name>, which no total of Keras
    # and no other name has: "val" once logged as val_loss, overwritten by
    # the total validation loss, and "val_fit" beside "fit" was refused.
    x, _, _, out = _gain_model()
    y = Input("y", tw=1)
    model = Modely("model", inputs=[x], outputs=[out])
    for name in ("fit", "val", "val_fit", "loss"):
        model.minimize(name, out, y, loss="mse")
    model.build()
    data = _load(model)
    squared = _mse(_column("data_3"), 2 * _column("data_1"))

    history = model.train(
        train_data=data,
        val_data=data,
        epochs=1,
        batch_size=len(data),
        optimizer="sgd",
        lr=0.0,
        shuffle=False,
        verbose=False,
    )

    for name in ("fit", "val", "val_fit", "loss"):
        np.testing.assert_allclose(
            history.losses[f"loss_{name}"][0], squared, rtol=1e-5
        )
        np.testing.assert_allclose(
            history.losses[f"val_loss_{name}"][0], squared, rtol=1e-5
        )
    np.testing.assert_allclose(history.losses["loss"][0], 4 * squared, rtol=1e-5)
    np.testing.assert_allclose(history.losses["val_loss"][0], 4 * squared, rtol=1e-5)


@pytest.mark.extended
@pytest.mark.parametrize("gain", [0.0, 0.5, 1.0, 2.0])
def test_a_gain_scales_the_step_its_minimizer_takes(gain):
    # loss = gain * (k - 3)^2 at x = 1: one SGD step moves k by 2 * lr * gain * 2
    x = Input("x", tw=1)
    k = Parameter(value=[1.0])
    out = Output("pred", x * k)
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("error", out, 3.0, gain=gain)
    model.build()
    data = DataLoader(model, source={"x": np.ones(4, dtype=np.float32)})

    _fit(model, data, epochs=1, lr=0.1)

    np.testing.assert_allclose(_value(k), 1.0 + 0.4 * gain, atol=1e-6)


@pytest.mark.extended
def test_gains_set_the_trade_off_between_conflicting_minimizers():
    # gain 1 pulls pred to 0, gain 2 pulls it to 3: the optimum is (0 + 2 * 3) / 3
    x = Input("x", tw=1)
    k = Parameter(value=[1.0])
    out = Output("pred", x * k)
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("to_zero", out, 0.0, gain=1)
    model.minimize("to_three", out, 3.0, gain=2)
    model.build()
    data = DataLoader(model, source={"x": np.ones(8, dtype=np.float32)})

    # No early stopping: the optimum loss is not zero, and float32 cannot show
    # the last 1e-4 of k in a loss of 6, so it would stop before k gets there.
    _fit(model, data, epochs=60, lr=0.1)

    np.testing.assert_allclose(_value(k), 2.0, atol=1e-4)


@pytest.mark.parametrize(
    "gain, error",
    [
        (-1.0, ValueError),
        (float("nan"), ValueError),
        (True, TypeError),
        ("2", TypeError),
        ([[-1.0]], ValueError),
        ([float("nan")], ValueError),
        ([True], TypeError),
        (["2"], TypeError),
        ([[1.0], [1.0, 2.0]], ValueError),
    ],
    ids=[
        "negative",
        "nan",
        "bool",
        "str",
        "negative array",
        "nan array",
        "bool array",
        "str array",
        "ragged",
    ],
)
def test_minimize_rejects_an_invalid_gain(gain, error):
    x, _, _, out = _gain_model()
    model = Modely("model", inputs=[x], outputs=[out])

    with pytest.raises(error, match="gain"):
        model.minimize("error", out, 1.0, gain=gain)
    assert model._minimizers == []


# A gain of an array weighs each value of the source by itself.

_VALUES = {
    "mse": lambda t, y: (t - y) ** 2,
    "mae": lambda t, y: np.abs(t - y),
    "huber": lambda t, y: np.where(
        np.abs(t - y) <= 1, 0.5 * (t - y) ** 2, np.abs(t - y) - 0.5
    ),
}


def _window_model(loss, gain):
    """``out = k * x`` on windows of 3 steps of 2 features, against ``t``."""
    x, t = Input("x", tw=3, dim=2), Input("t", tw=3, dim=2)
    k = Parameter("k", value=[1.0, 1.0])
    out = Output("out", x * k)
    model = Modely("model", inputs=[x], outputs=[out])
    model.minimize("fit", out, t, loss=loss, gain=gain).build()
    rng = np.random.default_rng(0)
    source = {"x": rng.normal(size=(10, 2)), "t": 2 * rng.normal(size=(10, 2))}
    return model, DataLoader(model, source=source), k


@pytest.mark.parametrize("loss", _VALUES)
@pytest.mark.parametrize(
    "gain",
    [[1.0, 0.1], [[1.0], [0.5], [0.0]], [[1, 2], [3, 4], [5, 6]], [[0.5]]],
    ids=["features", "steps", "values", "one"],
)
def test_an_array_of_gains_weighs_each_value(loss, gain):
    model, data, _ = _window_model(loss, gain)
    arrays = data.as_dict()
    values = _VALUES[loss](arrays["t"], arrays["x"])
    expected = np.mean(values), np.mean(values * np.asarray(gain))

    trained = model.train(data, epochs=1, batch_size=3, lr=0.0, verbose=False)
    validated = model.validate(data)
    for losses in (
        {key: value[0] for key, value in trained.losses.items()},
        validated.losses,
    ):
        found = losses["loss_fit"], losses["loss"]
        # The total of an epoch is the mean of its batches, of 3, 3 and 2.
        np.testing.assert_allclose(found, expected, rtol=1e-5)


def test_an_array_of_gains_scales_the_step_of_each_weight():
    gain = np.array([1.0, 0.25])
    model, data, k = _window_model("mse", gain)
    arrays = data.as_dict()
    x, t = arrays["x"], arrays["t"]
    options: dict[str, Any] = dict(optimizer="sgd", lr=0.1, batch_size=len(data))
    model.train(data, epochs=1, verbose=False, **options)
    # Half: each weight reads one of the two features the loss averages.
    gradient = gain * np.mean(2 * (x - t) * x, axis=(0, 1)) / 2
    np.testing.assert_allclose(to_numpy(k.value), 1.0 - 0.1 * gradient, rtol=1e-5)


def test_a_gain_of_equal_values_is_the_gain_of_their_number():
    totals = [
        model.validate(data).losses["loss"]
        for model, data, _ in (
            _window_model(loss, gain)
            for loss in ("cosine_similarity", keras.losses.Huber(reduction="sum"))
            for gain in (0.5, np.full((3, 2), 0.5))
        )
    ]
    np.testing.assert_allclose(totals[0::2], totals[1::2], rtol=1e-5)


def test_a_loss_of_the_user_takes_a_gain_per_step():
    def distance(y_true, y_pred):
        return keras.ops.sum(keras.ops.abs(y_true - y_pred), axis=-1)

    gain = [[1.0], [0.5], [0.1]]
    model, data, _ = _window_model(distance, gain)
    arrays = data.as_dict()
    values = np.abs(arrays["t"] - arrays["x"]).sum(axis=-1, keepdims=True)
    expected = np.mean(values * np.asarray(gain))
    np.testing.assert_allclose(model.validate(data).losses["loss"], expected, rtol=1e-5)

    model.minimizers["fit"].loss = lambda y_true, y_pred: keras.ops.mean(y_pred)
    with pytest.raises(ValueError, match="'fit': its gain is an array.*axis=-1"):
        model.validate(data)


def test_an_array_of_gains_leaves_the_padded_steps_out():
    # Two rollouts of 3 steps, the second padded after the first.
    source = np.arange(1.0, 13.0, dtype=np.float32).reshape(2, 3, 1, 2)
    target = np.zeros_like(source)
    mask = np.array([[1, 1, 1], [1, 0, 0]], np.float32)
    gain = np.array([1.0, 0.1], np.float32)
    for loss in ("mse", keras.losses.MeanSquaredError()):
        term = _MinimizerTerm("fit", "y", "t", False, _resolve_loss(loss), True, gain)
        found = MinimizerModel._term_loss(
            term, *(keras.ops.convert_to_tensor(a) for a in (source, target, mask))
        )
        kept = source**2 * mask[..., None, None]
        np.testing.assert_allclose(
            [float(keras.ops.convert_to_numpy(value)) for value in found],
            [kept.mean(), (kept * gain).mean()],
            rtol=1e-5,
        )


@pytest.mark.parametrize(
    "gain, message",
    [
        ([1.0, 2.0, 3.0], r"\(3,\).*sample of 'out', \(3, 2\).*reshape it to \(3, 1\)"),
        (np.ones((2, 3, 2)), r"shape \(2, 3, 2\), which does not broadcast"),
    ],
    ids=["window", "rank"],
)
def test_a_gain_of_another_shape_than_the_source_is_refused(gain, message):
    with pytest.raises(ValueError, match=message):
        _window_model("mse", gain)


def test_a_gain_per_step_of_a_window_has_the_axes_on_its_right():
    x = Input("x", tw=3, dim=2)
    out = Output("out", x * Parameter("k", value=[1.0, 1.0]))
    model = Modely("model", inputs=[x], outputs=[out])
    with pytest.raises(ValueError, match=r"of the window, .* to \(3, 1\)"):
        model.minimize("fit", out, 0.0, gain=[1.0, 0.5, 0.1])


def test_a_gain_per_step_of_a_sequence_has_the_axes_on_its_right():
    x = Input("x", seq=4, tw=3, dim=2)
    out = Output("out", x * Parameter("k", value=[1.0, 1.0]))
    model = Modely("model", inputs=[x], outputs=[out])
    with pytest.raises(ValueError, match=r"of the sequence, .* to \(4, 1, 1\)"):
        model.minimize("fit", out, 0.0, gain=[1.0, 0.5, 0.2, 0.1])
    with pytest.raises(ValueError, match="align from the right"):
        model.minimize("fit", out, 0.0, gain=np.ones((4, 1)))

    gain = np.reshape([1.0, 0.5, 0.2, 0.1], (4, 1, 1))
    model.minimize("fit", out, 0.0, gain=gain).build()
    values = np.random.default_rng(0).random((5, 4, 3, 2), np.float32)
    data = DataLoader(model, source={"x": values}, windowed=True)
    np.testing.assert_allclose(
        model.validate(data).losses["loss"], np.mean(gain * values**2), rtol=1e-5
    )


def test_a_gain_along_a_dynamic_sequence_has_size_one():
    x = Input("x", tw=1, seq=-1)
    out = Output("out", x * Parameter("k", value=[1.0]))
    model = Modely("model", inputs=[x], outputs=[out])
    with pytest.raises(ValueError, match="dynamic length, None, its size is 1"):
        model.minimize("fit", out, 0.0, gain=np.ones((4, 1, 1)))
    model.minimize("fit", out, 0.0, gain=np.ones((1, 1, 1)))


def test_a_gain_along_the_last_axis_needs_a_loss_of_each_value():
    message = "'cosine_similarity' gives one value for the whole axis"
    with pytest.raises(ValueError, match=message):
        _window_model("cosine_similarity", [1.0, 0.1])
    # Set later, the loss is checked against the gain, and the gain kept.
    model, _, _ = _window_model("mse", [1.0, 0.1])
    fit = model.minimizers["fit"]
    with pytest.raises(ValueError, match=message):
        fit.loss = "cosine_similarity"
    assert fit.loss is keras.losses.mean_squared_error


def test_an_array_of_gains_is_a_copy_printed_by_its_shape():
    gain = np.array([1.0, 0.1])
    model, data, _ = _window_model("mse", gain)
    gain[:] = 5.0
    fit = model.minimizers["fit"]
    np.testing.assert_allclose(fit.gain, [1.0, 0.1])
    with pytest.raises(ValueError, match="read-only"):
        fit.gain[0] = 5.0  # type: ignore[index]
    for shown in (repr(fit), str(model.minimizers), str(model.validate(data))):
        assert "array(2,)" in shown
    fit.gain = 0.5
    assert fit.gain == 0.5


def _cells(line):
    """The cells of a row of a printed table."""
    return [cell.strip() for cell in re.split("[│┃]", line)[1:-1]]


def test_minimizers_lists_only_those_of_the_model():
    u = Input("tab_min_u", tw=1)
    body_out = Output("tab_min_body_out", Linear(features=1)(u))
    body = Modely("tab_min_body", inputs=[u], outputs=[body_out])
    body.minimize("body_fit", body_out, Input("tab_min_target", tw=1), loss="mae")

    z = Input("tab_min_z", tw=1)
    top_out = Output("tab_min_top_out", body([z]))
    top = Modely("tab_min_top", inputs=[z], outputs=[top_out])
    top.minimize("fit", top_out, 3.0, gain=0.5)
    top.minimize("reg", "tab_min_z", None)

    # The model's own, not those of the block it calls.
    assert [(row.name, row.model) for row in top.minimizers] == [
        ("fit", top),
        ("reg", top),
    ]
    text = str(top.minimizers)
    assert repr(top.minimizers).startswith("Minimizers(\n  [0] 'fit': Minimizer(")
    # The table alone: its header, a row per minimizer and the box.
    lines = text.splitlines()
    assert len(lines) == 6 and lines[0].startswith("┏") and lines[-1].startswith("└")
    assert _cells(lines[1]) == ["idx", "minimizer", "source", "target", "loss", "gain"]
    # A number given as the target prints as that number.
    assert [_cells(line) for line in lines[3:5]] == [
        ["0", "fit", "tab_min_top_out", "3.0", "mean_squared_error", "0.5"],
        ["1", "reg", "tab_min_z", "0.0", "mean_squared_error", "1.0"],
    ]

    # The block lists its own.
    lines = str(body.minimizers).splitlines()
    assert _cells(lines[3]) == [
        "0",
        "body_fit",
        "tab_min_body_out",
        "tab_min_target",
        "mean_absolute_error",
        "1.0",
    ]
    bare = Modely("tab_min_bare", inputs=[u], outputs=[body_out])
    assert list(bare.minimizers) == [] and len(str(bare.minimizers).splitlines()) == 4


def _epoch_losses(model, source):
    """The losses train() logs at the initial weights: one full-batch epoch at
    learning rate zero."""
    model.build()
    data = DataLoader(model, source=source)
    return {
        key: values[0]
        for key, values in model.train(
            data, epochs=1, batch_size=1, optimizer="sgd", lr=0.0, verbose=False
        ).losses.items()
    }


def test_a_model_ignores_the_minimizers_of_a_block_it_calls():
    u = Input("ign_u", tw=1)
    body_out = Output("ign_body_out", u * Parameter("ign_gain", value=0.5) + 1.0)
    body = Modely("ign_body", inputs=[u], outputs=[body_out])
    body.minimize("fit", body_out, 10.0)
    body.minimize("track", body_out, Input("ign_ref", tw=1))

    z = Input("ign_z", tw=1)
    top_out = Output("ign_top_out", body([z * 2.0]))
    top = Modely("ign_top", inputs=[z], outputs=[top_out])
    top.minimize("top_fit", top_out, 3.0)

    # The call reads 2 z = 2, so the block's output is 2: the model trains on
    # its own minimizer alone, and does not read the target of the block's.
    losses = _epoch_losses(top, {"ign_z": np.ones((1, 1))})
    assert [key for key in losses if key.startswith("loss_")] == ["loss_top_fit"]
    assert losses["loss"] == pytest.approx(1.0)
    assert {row["input"].name: row["flags"] for row in top.inputs._rows} == {
        "ign_z": "required",
    }
    assert [row.name for row in top.minimizers] == ["top_fit"]
    (row,) = top.outputs._rows
    assert row["minimized by"] == ["top_fit (source)"]

    # The block keeps its own; the model has none of the block's to remove.
    assert [row.name for row in body.minimizers] == ["fit", "track"]
    with pytest.raises(KeyError, match="no minimizer named 'ign_body.fit'"):
        top.minimizers["ign_body.fit"].remove()


def test_setting_a_listed_minimizer_changes_it_in_the_model():
    w = Input("set_w", tw=1)
    v = Output("set_v", w * Parameter("set_r", value=0.3))
    wheel = Modely("set_wheel", inputs=[w], outputs=[v])
    wheel.minimize("fit", v, Input("set_v_meas", tw=1))
    z = Input("set_z", tw=1)
    car = Modely("set_car", inputs=[z], outputs=[Output("set_car_v", wheel([z]))])
    car.minimize("own", "set_car_v", 0.0)

    car.build()
    data = DataLoader(car, source={"set_z": np.ones((1, 1))})

    def total():
        return car.train(
            data, epochs=1, batch_size=1, optimizer="sgd", lr=0.0, verbose=False
        ).losses["loss"][0]

    # v = 0.3, compared with 0.
    assert total() == pytest.approx(0.3**2)

    rows = car.minimizers
    rows[0].gain = 0.5
    assert rows[0].gain == 0.5
    assert car._minimizers[0]["gain"] == 0.5
    # From the next train, without a build.
    assert total() == pytest.approx(0.5 * 0.3**2)

    # Set on the block, the block's own changes; the model does not train it.
    wheel.minimizers[0].loss = "mae"
    assert _cells(str(wheel.minimizers).splitlines()[3])[4] == "mean_absolute_error"
    assert total() == pytest.approx(0.5 * 0.3**2)

    # Checked as minimize() checks them.
    with pytest.raises(ValueError, match="gain is a finite non-negative number"):
        rows[0].gain = -1.0
    with pytest.raises(TypeError, match="minimize"):
        rows[0].source = "set_z"  # type: ignore[misc]
    assert car._minimizers[0]["gain"] == 0.5


# -----------------------------------------------------------------------------
# A model that rolls out a Loop: the streams of its body, and of other graphs
# -----------------------------------------------------------------------------
#
# The rollout of model.loop() is a Modely, minimized on its own outputs, its
# trajectories. Its step - and the body of any Loop a model rolls out - is
# another graph, refused as any other is: the error names the output that
# collects the stream. Nothing is reshaped: a target of another shape than
# its source is refused when the minimizer is declared.


def _lag(name, seq=None):
    """``x[k+1] = a x[k] + u[k]``, a = 0.5, rolled out by model.loop()."""
    x, u = Input(f"{name}_x", tw=1), Input(f"{name}_u", tw=1)
    a = Parameter(f"{name}_a", value=0.5)
    x_next = Output(f"{name}_next", x.feedback(a * x + u))
    model = Modely(name, inputs=[x, u], outputs=[x_next]).loop(seq=seq)
    return x, u, a, x_next, model


def _lag_data(name, target):
    """Four steps from x = 0 with u = 1: the trajectory is 1, 1.5, 1.75,
    1.875, and the loss against ``target`` is known."""
    shape = (3, 4, 1, 1)
    return {
        f"{name}_x": np.zeros(shape, np.float32),
        f"{name}_u": np.ones(shape, np.float32),
        target: np.ones(shape, np.float32),
    }


LAG_LOSS = _mse(np.ones(4), [1.0, 1.5, 1.75, 1.875])


def test_a_model_loop_is_a_modely_of_its_rollout():
    _, _, _, _, model = _lag("ml_type")
    assert type(model) is Modely
    # The one-step model the loop rolls out.
    assert [node.name for node in model.models[0]._inputs] == ["ml_type_x", "ml_type_u"]
    assert model.inputs["ml_type_u"].seq == (None,)


def test_loop_rolls_out_the_model_it_is_called_on():
    # The rollout is a new model of the name of the step, which stays a
    # one-step model; one that declares its states is the model rolled out.
    x, u = Input("ml_self_x", tw=1), Input("ml_self_u", tw=1)
    x_next = Output("ml_self_next", x.feedback(0.5 * x + u))
    step = Modely("ml_self", inputs=[x, u], outputs=[x_next])
    rollout = step.loop(seq=3)
    assert rollout is not step and rollout.name == "ml_self"
    assert rollout.models[0] is step
    assert step.inputs["ml_self_u"].seq == () and rollout.inputs["ml_self_u"].seq == (
        3,
    )
    assert step.loop().inputs["ml_self_u"].seq == (None,)
    # A hidden state is an input of the body rolled out: a model of the
    # graph and the name of the step.
    h = Input("ml_self_h", tw=1)
    h_next = Output("ml_self_h_next", h.feedback(0.5 * h + u, hidden=True))
    hidden = Modely("ml_hidden", inputs=[u], outputs=[h_next])
    body = hidden.loop().models[0]
    assert body is not hidden and body.name == "ml_hidden"
    assert sorted(node.name for node in body._inputs) == ["ml_self_h", "ml_self_u"]
    for seq, error in (
        (0, ValueError),
        (-1, ValueError),
        (2.0, TypeError),
        (True, TypeError),
    ):
        with pytest.raises(error, match=r"the seq of loop\(\) is a positive integer"):
            step.loop(seq=seq)  # type: ignore


def test_a_model_loop_is_minimized_on_its_outputs():
    _, _, a, _, model = _lag("ml_out")
    # Its output, by object or by name, against a target declared with the
    # horizon: compared as they are.
    target = Input("ml_out_meas", seq=-1, tw=1)
    model.minimize("fit", model.outputs["ml_out_next"], target)
    fit = model.minimizers["fit"]
    assert fit.source is model.outputs["ml_out_next"] and fit.target is target
    model.minimize("again", "ml_out_next", target)
    assert model.minimizers["again"].source is fit.source
    model.minimizers["again"].remove()
    # A Parameter of the step is a value: it is minimized as it is.
    model.minimize("small", a, 0.0)
    assert model.minimizers["small"].source is a
    model.minimizers["small"].remove()

    model.build()
    data = DataLoader(model, source=_lag_data("ml_out", "ml_out_meas"), windowed=True)
    assert data.as_dict()["ml_out_meas"].shape == (3, 4, 1, 1)
    # The whole trajectory against the target, not one step.
    assert _training_loss(model, data) == pytest.approx(LAG_LOSS, rel=1e-5)


@pytest.mark.extended
def test_a_loaded_model_loop_is_minimized_on_its_outputs_too(tmp_path):
    _, _, _, _, model = _lag("ml_loaded")
    model.build().save(tmp_path / "model")
    loaded = Modely.load(tmp_path / "model")

    loaded.minimize("fit", "ml_loaded_next", Input("ml_loaded_meas", seq=-1, tw=1))
    loaded.build()
    data = DataLoader(
        loaded, source=_lag_data("ml_loaded", "ml_loaded_meas"), windowed=True
    )
    assert _training_loss(loaded, data) == pytest.approx(LAG_LOSS, rel=1e-5)
    # The outputs table reads the stream of the body it collects, as it did
    # before the save.
    (row,) = loaded.outputs._rows
    assert row["update"] == ["ml_loaded_x"]


def test_the_streams_of_the_step_are_refused_naming_the_output_to_use():
    x, u, a, x_next, model = _lag("ml_step")
    meas = Input("ml_step_meas", seq=-1, tw=1)
    use = re.escape("model.outputs['ml_step_next']")
    # The Output given to model.loop(), and the stream it names, are of the
    # step: the model's output is the one that collects them.
    stream = x_next._preds[0]
    assert isinstance(stream, Stream)
    for side in (x_next, stream, stream * 2.0):
        # The step is the model rolled out, named as the rollout.
        with pytest.raises(ValueError, match=f"graph of 'ml_step'.*{use}"):
            model.minimize("bad", side, meas)
    # A state has no value in the model: the trajectory of what it is fed
    # back with has.
    with pytest.raises(ValueError, match=f"'ml_step_x' is fed back.*{use}"):
        model.minimize("bad", "ml_step_next", x)
    # An Input of the step is not the one the model reads.
    with pytest.raises(
        ValueError, match=r"not the Input 'ml_step_u' .*model\.inputs\['ml_step_u'\]"
    ):
        model.minimize("bad", "ml_step_next", u)
    # A stream no output collects is declared among them first.
    inner = stream._preds[0]  # a * x
    assert isinstance(inner, Stream)
    with pytest.raises(ValueError, match="declared among its outputs first"):
        model.minimize("bad", inner, meas)
    # A target of one step is not given the horizon.
    with pytest.raises(
        ValueError,
        match="Declare 'ml_step_once' with the sequence of 'ml_step_next', seq=-1",
    ):
        model.minimize("bad", "ml_step_next", Input("ml_step_once", tw=1))
    assert not model.minimizers


def _rolled_body(name, horizon=5):
    """``s[k+1] = s[k] + g v[k]``, g = 0.5, rolled out by an explicit Loop."""
    from nnodely import Loop

    s, v = Input(f"{name}_s", tw=1), Input(f"{name}_v", tw=1)
    g = Parameter(f"{name}_g", value=0.5)
    s_next = Output(f"{name}_s_next", s + g * v)
    body = Modely(f"{name}_body", inputs=[s, v], outputs=[s_next]).build()
    s0 = Input(f"{name}_s0", seq=horizon, tw=1)
    v_seq = Input(f"{name}_v_seq", seq=horizon, tw=1)
    loop = Loop(f=body, feedback={s: s_next}, init={s: s0}, name=f"{name}_sim")
    return s, v, s_next, s0, v_seq, loop


def test_a_loop_is_minimized_on_the_stream_it_returns():
    _, v, s_next, s0, v_seq, loop = _rolled_body("lb")
    traj = Output("lb_traj", loop({v: v_seq}))
    model = Modely("lb_model", inputs=[s0, v_seq], outputs=[traj])
    meas = Input("lb_meas", seq=5, tw=1)

    with pytest.raises(
        ValueError, match=r"graph of 'lb_body'.*model\.outputs\['lb_traj'\]"
    ):
        model.minimize("bad", s_next, meas)
    model.minimize("fit", traj, meas)
    model.build()
    shape = (2, 5, 1, 1)
    data = DataLoader(
        model,
        source={
            "lb_s0": np.zeros(shape, np.float32),
            "lb_v_seq": np.ones(shape, np.float32),
            "lb_meas": np.ones(shape, np.float32),
        },
        windowed=True,
    )
    expected = _mse(np.ones(5), [0.5, 1.0, 1.5, 2.0, 2.5])
    assert _training_loss(model, data) == pytest.approx(expected, rel=1e-5)


def test_a_body_rolled_out_twice_is_minimized_on_either_trajectory():
    _, v, s_next, s0, v_seq, loop = _rolled_body("lb_twice")
    model = Modely(
        "lb_twice_model",
        inputs=[s0, v_seq],
        outputs=[
            Output("lb_twice_a", loop({v: v_seq})),
            Output("lb_twice_b", loop({v: v_seq * 2.0})),
        ],
    )
    meas = Input("lb_twice_meas", seq=5, tw=1)
    with pytest.raises(
        ValueError, match=re.escape("one of model.outputs['lb_twice_a', 'lb_twice_b']")
    ):
        model.minimize("bad", s_next, meas)
    model.minimize("fit", "lb_twice_b", meas)


def test_a_stream_of_a_block_is_refused():
    w = Input("blk_w", tw=1)
    inner = Output("blk_inner", Linear(features=1)([w]))
    block = Modely("blk", inputs=[w], outputs=[inner])
    z = Input("blk_z", tw=1)
    model = Modely("blk_outer", inputs=[z], outputs=[Output("blk_out", block([z]))])

    # The output of the block itself reads w, not what the model calls it on.
    with pytest.raises(ValueError, match="a stream of the graph of 'blk'"):
        model.minimize("bad", inner, Input("blk_meas", tw=1))
    # Another Input of the name of the model's would read its data.
    with pytest.raises(
        ValueError, match="of the name of one model 'blk_outer' already reads"
    ):
        model.minimize("bad", "blk_out", Input("blk_z", tw=1))
    # A bare Input is a column of the data, whatever model declares it.
    model.minimize("fit", "blk_out", w)
    assert model.minimizers["fit"].target is w


def test_a_stream_of_a_block_that_holds_a_state_is_refused():
    # Called in a step, a block that holds a hidden state is copied once per
    # call, so its own streams are in no graph the model reads: they were
    # accepted, and the build then failed without naming the minimizer.
    w, s = Input("held_w", tw=1), Input("held_s", tw=1)
    s_next = s.feedback(0.5 * s + w, hidden=True)
    block = Modely("held_block", inputs=[w], outputs=[Output("held_out", s_next)])
    drive = Input("held_drive", tw=1)
    model = Modely(
        "held", inputs=[drive], outputs=[Output("held_y", block([drive]))]
    ).loop()
    with pytest.raises(ValueError, match="a stream of the graph of 'held_block'"):
        model.minimize("bad", s_next, 0.0)
    assert not model.minimizers
    model.minimize("fit", "held_y", 0.0).build()


def test_a_target_of_another_shape_is_refused_when_declared():
    x = Input("shape_x", seq=3, tw=1)
    out = Output("shape_out", x * Parameter("shape_k", value=[2.0]))
    model = Modely("shape_model", inputs=[x], outputs=[out])
    # Compared with a sequence that is no trajectory, one step is not rolled.
    with pytest.raises(
        ValueError,
        match="same shape. Declare 'shape_meas' with the sequence of "
        "'shape_out', seq=3",
    ):
        model.minimize("bad", out, Input("shape_meas", tw=1))
    # A value broadcasts.
    model.minimize("zero", out, 0.0)


def test_an_input_side_is_keyed_by_its_own_name():
    x, _, _, out = _gain_model()
    meas = Input("keyed_meas", tw=1)
    named_like = Output("keyed_meas", out * 1.0)
    model = Modely("keyed", inputs=[x], outputs=[out])
    model.minimize("fit", out, meas)
    model.build()
    assert model._minimizer_outputs[meas] == "keyed_meas"
    # An output of the same name keeps it: the Input is suffixed.
    model = Modely("keyed_2", inputs=[x], outputs=[out, named_like])
    model.minimize("fit", out, meas)
    model.build()
    assert model._minimizer_outputs[meas] == "keyed_meas_2"
