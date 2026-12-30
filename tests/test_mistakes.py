"""Mistakes a user makes, once told by Keras, a backend, NumPy or pandas:
nnodely names the object, says what is wrong and how to fix it."""

import random
import warnings

import keras
import numpy as np
import pytest

from nnodely import DataLoader, Fir, Input, KerasFunction, Modely, Output, Parameter
from nnodely.robotics import CenterOfMass, RobotDef


def _model(tw=2):
    x, t = Input("x", tw=tw), Input("t", tw=1)
    y = Output("y", Fir()(x) * Parameter("k", value=1.0) + t)
    model = Modely("model", inputs=[x, t], outputs=[y])
    return model.minimize("fit", y, 0.0).build()


def _loader(model):
    return DataLoader(model, source={"x": np.arange(9.0), "t": np.arange(9.0)})


@pytest.mark.parametrize(
    "stream, got",
    [(3.0, "got 3.0"), (np.ones(2), "got array"), ([1.0], r"got \[1.0\]")],
)
def test_an_output_takes_one_stream(stream, got):
    with pytest.raises(TypeError, match=f"Output 'y': stream is one stream, {got}"):
        Output("y", stream)


def test_the_inputs_and_outputs_of_a_model_are_lists():
    x = Input("x", tw=1)
    y = Output("y", x * 2.0)
    with pytest.raises(TypeError, match=r"inputs is a list, .* Write inputs=\[x\]"):
        Modely("model", inputs=x, outputs=[y])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"outputs is a list, .* Write outputs=\[y\]"):
        Modely("model", inputs=[x], outputs=y)  # type: ignore[arg-type]


def test_a_python_function_is_written_as_a_keras_layer():
    with pytest.raises(TypeError, match="as the call method of one"):
        KerasFunction(lambda x: x)  # type: ignore[arg-type]


@pytest.mark.parametrize("dtype", [object, str])
def test_a_model_called_on_an_array_of_no_numbers_names_the_input(dtype):
    x = np.ones((1, 2, 1)).astype(dtype)
    with pytest.raises(TypeError, match="input 'x' takes numbers, .*astype"):
        _model()({"x": x, "t": np.ones((1, 1, 1))})


def test_a_model_called_on_batches_of_different_sizes_lists_them():
    model = _model()
    with pytest.raises(ValueError, match=r"samples, \{'x': 2, 't': 3\}"):
        model({"x": np.ones((2, 2, 1)), "t": np.ones((3, 1, 1))})
    # One sample is not repeated for the others: it can be a mistake.
    with pytest.raises(ValueError, match=r"\{'x': 3, 't': 1\}.*np.repeat"):
        model({"x": np.ones((3, 2, 1)), "t": np.ones((1, 1, 1))})


def test_a_model_called_without_data_lists_its_inputs():
    with pytest.raises(ValueError, match=r"without data: .*inputs \['x', 't'\]"):
        _model()({})


@pytest.mark.parametrize("initializer, error", [("nope", ValueError), (3, TypeError)])
def test_an_unknown_initializer_is_refused_where_it_is_declared(initializer, error):
    with pytest.raises(error, match="Parameter 'k': initializer is the name of a"):
        Parameter("k", dim=1, initializer=initializer)


def test_checking_an_initializer_leaves_the_random_state_alone():
    random.seed(1)
    state = random.getstate()
    Parameter("k", dim=1, initializer="glorot_uniform")
    assert random.getstate() == state


def test_a_parameter_is_frozen_by_its_name():
    model = _model()
    with pytest.raises(TypeError, match=r"by name, .*freeze\(\); got Parameter"):
        model.freeze(model.parameters["k"])  # type: ignore[arg-type]


def test_a_loader_is_made_for_a_model():
    with pytest.raises(TypeError, match="model is the Modely .*, got None"):
        DataLoader(None, source={"x": np.ones(3)})  # type: ignore[arg-type]


@pytest.mark.parametrize("index", [slice(0, 3), "x", 1.5])
def test_a_loader_is_indexed_by_the_number_of_a_sample(index):
    with pytest.raises(TypeError, match=r"number of a sample, .*get_samples\(n, start"):
        _loader(_model())[index]


def test_an_empty_csv_is_named(tmp_path):
    (tmp_path / "empty.csv").touch()
    with pytest.raises(ValueError, match="'empty.csv' is empty"):
        DataLoader(_model(), source=tmp_path / "empty.csv")


def test_a_csv_without_a_header_says_how_to_read_it(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("1.0,2.0\n3.0,4.0\n5.0,6.0\n")
    with pytest.raises(ValueError, match=r"no header, give header=None"):
        DataLoader(_model(), source=path)
    # Read by index the columns are found, and the first sample is lost.
    columns = {"x": 0, "t": 1}
    with pytest.warns(UserWarning, match="first row is no sample.*header=None") as w:
        assert len(DataLoader(_model(), source=path, format=columns)) == 1
    assert [warning.filename for warning in w] == [__file__]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loader = DataLoader(_model(), source=path, header=None, format=columns)
        assert len(loader) == 2
        # A header of names is one, read by index too.
        path.write_text("a,b\n1.0,2.0\n3.0,4.0\n")
        assert len(DataLoader(_model(), source=path, format=columns)) == 1


def test_validation_data_is_a_loader():
    model = _model()
    with pytest.raises(TypeError, match="val_data is a DataLoader, got ndarray"):
        model.train(_loader(model), val_data=np.ones(3))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="val_data is a DataLoader, got ndarray"):
        model.validate(np.ones(3))  # type: ignore[arg-type]


def test_a_loader_of_a_model_with_another_window_is_refused():
    model = _model(tw=2)
    with pytest.raises(
        ValueError, match=r"'x' takes samples of shape \(2, 1\).*\(5, 1"
    ):
        model.train(_loader(_model(tw=5)))


def test_an_optimizer_is_a_name_or_an_instance():
    model = _model()
    with pytest.raises(ValueError, match="an instance, .*, got the class Adam"):
        model.train(_loader(model), optimizer=keras.optimizers.Adam)  # type: ignore[arg-type]


def test_a_malformed_urdf_is_refused():
    with pytest.raises(ValueError, match="no valid XML: mismatched tag"):
        RobotDef.from_urdf("<robot><link></robot>")


def test_a_robot_layer_takes_a_robot():
    with pytest.raises(TypeError, match="take a Robot, .*, got 'panda.urdf'"):
        CenterOfMass("panda.urdf")  # type: ignore[arg-type]


def test_a_second_target_of_the_name_of_another_says_to_use_the_same_input():
    x, reference = Input("x", tw=1), Input("t", tw=1)
    y, z = Output("y", Fir()(x)), Output("z", Fir()(x))
    model = Modely("model", inputs=[x], outputs=[y, z])
    model.minimize("first", y, reference)
    with pytest.raises(ValueError, match="another Input of the name.*the same Input"):
        model.minimize("second", z, Input("t", tw=1))
    model.minimize("second", z, reference)


def _numpy_loss(y_true, y_pred):
    return np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)


def _one_argument_loss(y_true):
    return y_true


def _no_value_loss(y_true, y_pred):
    keras.ops.mean(y_true - y_pred)


@pytest.mark.parametrize(
    "loss, what",
    [
        (_numpy_loss, "'_numpy_loss' fails: "),
        (_one_argument_loss, "'_one_argument_loss' fails: .*takes 1 positional"),
        (_no_value_loss, "'_no_value_loss' returns None"),
    ],
)
def test_a_loss_that_cannot_be_computed_names_its_minimizer(loss, what):
    x = Input("x", tw=2)
    y = Output("y", Fir()(x))
    model = Modely("model", inputs=[x], outputs=[y]).minimize("fit", y, 0.0, loss=loss)
    # What it returns is known at the build, an error when it is trained.
    with pytest.raises(
        ValueError, match=f"Minimizer 'fit': its loss {what}.*keras.ops"
    ):
        model.build()
        data = DataLoader(model, source={"x": np.arange(9.0)})
        model.train(data, epochs=1, verbose=False)


def _forgetful_loss(y_true, y_pred):
    return keras.ops.mean(y_true**2, axis=-1)


def _flat_loss(y_true, y_pred):
    # Zero on every value of the trial, and yet it reads the prediction.
    return keras.ops.maximum(keras.ops.abs(y_true - y_pred) - 5.0, 0.0)


def _branching_loss(y_true, y_pred):
    return y_pred**2 if keras.ops.mean(y_pred) > 0 else y_pred


def _losing_model(loss, flip=False):
    x = Input("x", tw=2)
    y = Output("y", Fir()(x))
    model = Modely("model", inputs=[x], outputs=[y])
    sides = (Input("t", tw=1), y) if flip else (y, Input("t", tw=1))
    return model.minimize("fit", *sides, loss=loss)


def test_a_loss_that_ignores_the_prediction_is_refused_at_the_build():
    match = "'fit': its loss '_forgetful_loss' depends neither on what the model"
    model = _losing_model(_forgetful_loss)
    with pytest.raises(ValueError, match=match):
        model.build()
    # One set after the build is refused by the training.
    model = _losing_model("mse").build()
    model.minimizers["fit"].loss = _forgetful_loss
    data = DataLoader(model, source={"x": np.arange(9.0), "t": np.arange(9.0)})
    with pytest.raises(ValueError, match=match):
        model.train(data, epochs=1, verbose=False)


def test_a_loss_that_reads_what_the_model_computes_is_built():
    for loss in (_flat_loss, _branching_loss, "mae", keras.losses.Huber()):
        assert _losing_model(loss).build().built
    # What the model computes is here the target, y_true.
    assert _losing_model(_forgetful_loss, flip=True).build().built


def test_a_loss_that_reads_a_weight_itself_trains_it():
    x = Input("x", tw=1)
    k = Parameter("k", value=[1.0])
    y = Output("y", k * x)
    model = Modely("model", inputs=[x], outputs=[y])
    model.minimize(
        "small", y, 0.0, loss=lambda y_true, y_pred: keras.ops.square(k.param)
    ).build()
    data = DataLoader(model, source={"x": np.arange(9.0)})
    model.train(data, epochs=1, lr=0.1, verbose=False)
    trained = np.array(k.value)
    assert 0 < trained[0] < 1
    # The check, made again on the weights in use, leaves them as they are.
    model.build()
    np.testing.assert_array_equal(np.array(k.value), trained)


def test_a_loss_that_reads_a_weight_training_does_not_change_is_refused():
    x = Input("x", tw=1)
    k, other = Parameter("k", value=[1.0]), Parameter("other", value=[1.0])
    y = Output("y", k * x)
    Modely("elsewhere", inputs=[x], outputs=[Output("z", other * x)]).build()
    model = Modely("model", inputs=[x], outputs=[y])
    model.minimize(
        "small", y, 0.0, loss=lambda y_true, y_pred: keras.ops.square(other.param)
    )
    with pytest.raises(ValueError, match="depends neither on what the model"):
        model.build()
