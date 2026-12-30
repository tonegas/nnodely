import os
import sys
from typing import Any

from nnodely import (
    Input,
    Output,
    Fir,
    Modely,
    DataLoader,
    Parameter,
    Constant,
    EquationLearner,
    Linear,
    Loop,
)

import pytest
import numpy as np
import keras
from conftest import CONVERGED, to_numpy
from nnodely.utils.utils import MaskedLoss, _resolve_loss, _resolve_optimizer
from nnodely import TimeRange, TimeSelect


@keras.saving.register_keras_serializable(package="nnodely_test")
class SimpleCustomOptimizer(keras.optimizers.Optimizer):
    """Minimal SGD-like optimizer used to verify custom optimizer support."""

    def update_step(self, gradient, variable, learning_rate):
        gradient = keras.ops.cast(gradient, variable.dtype)
        learning_rate = keras.ops.cast(learning_rate, variable.dtype)
        self.assign_sub(variable, learning_rate * gradient)

    def get_config(self):
        return super().get_config()


@keras.saving.register_keras_serializable(package="nnodely_test")
def custom_quartic_loss(y_true, y_pred):
    """Fourth-power error used to verify custom callable loss support."""
    error = y_pred - y_true
    return keras.ops.mean(keras.ops.square(keras.ops.square(error)), axis=-1)


@pytest.mark.slow
def test_train_basic():
    # ------- Model definition and training -------
    x = Input("x", dim=1, tw=5)
    y = Input("y", dim=1, tw=5)
    x_fir = Fir(features=1)([x])
    y_fir = Fir(features=1)([y])

    x_out = Output("fir_pred", x_fir + y_fir)
    model1 = Modely("linear_fit", inputs=[x, y], outputs=[x_out])

    # ------- Define loss and minimizer -------
    model1.minimize(
        "error", source=x_out, target=Input("x_target", dim=1, tw=1), loss="mse"
    )
    model1.build()

    dummy = {
        "x": np.ones((1, 5, 1), dtype=np.float32),
        "y": np.ones((1, 5, 1), dtype=np.float32),
        "x_target": np.ones((1, 1, 1), dtype=np.float32),
    }
    result = model1(dummy)
    assert result["fir_pred"].shape == (1, 1, 1)  # Check if the output shape is correct

    # ------ Load dataset -------
    data_train = DataLoader(
        model1,
        format={"x": "data_1", "y": "data_2", "x_target": "data_3"},
        source=os.path.join(os.path.dirname(__file__), "datasets"),
    )

    # ------ Train the model -------
    model1.train(train_data=data_train, epochs=60, batch_size=4, **CONVERGED)

    model1.validate(data_train)

    dummy = {
        "x": np.ones((1, 5, 1), dtype=np.float32),
        "y": np.ones((1, 5, 1), dtype=np.float32),
        "x_target": np.ones((1, 1, 1), dtype=np.float32),
    }
    result_trained = model1(dummy)
    assert result_trained["fir_pred"].shape == (
        1,
        1,
        1,
    )  # Check if the output shape is correct after training
    assert (
        result["fir_pred"] != result_trained["fir_pred"]
    )  # Check if the model output has changed after training, indicating that training had an effect

    # ------ Remove minimizer and retrain with multi loss -------
    model1.minimizers["error"].remove()
    model1.minimize(
        "error_fir_x",
        source=x_fir,
        target=Input("x_target", dim=1, tw=1),
        loss="mse",
    )
    model1.minimize(
        "error_fir_y", source=y_fir, target=None, loss="mse"
    )  ## with target=None, the loss will be minimized to zero

    model1.build()  # Rebuild the model after removing the minimizer otherwise the training model will still try to compute the loss and update the model based on it, even if it's not used for training anymore
    model1.train(train_data=data_train, epochs=60, batch_size=4, **CONVERGED)

    # ------ Remove one minimizer and retrain with a constant value -------
    model1.minimizers["error_fir_y"].remove()
    model1.minimize(
        "error_fir_y", source=y_fir, target=3.0, loss="mse"
    )  ## this will minimize the difference between y_fir and the constant value 3.0, effectively training the model to make y_fir close to 3.0
    model1.build()
    model1.train(train_data=data_train, epochs=60, batch_size=4, **CONVERGED)


@pytest.mark.slow
def test_train_with_parameters():
    # ------- Model definition with Parameters and Constants -------
    x = Input("x", dim=1, tw=1)
    param = Parameter("param1", value=[1.0])
    const = Constant("const1", value=[1.0])
    x_param = x * param + const
    x_out = Output("x_out", x_param)
    model = Modely("model", inputs=[x], outputs=[x_out])
    model.minimize(
        "error", source=x_out, target=Input("x_target", dim=1, tw=1), loss="mse"
    )
    model.build()

    dummy_input_x = np.ones((1, 1, 1), dtype=np.float32)

    # ------ Create a simple dataset and train the model -------
    true_param = np.array([3.5])  # The true parameter value we want to learn
    dataframe = {
        "x": np.ones((100, 1, 1), dtype=np.float32),
        "x_target": np.ones((100, 1, 1), dtype=np.float32) * true_param,
    }
    data_train = DataLoader(model, source=dataframe)

    model.train(train_data=data_train, epochs=100, batch_size=16, lr=0.01, **CONVERGED)
    assert np.isclose(
        a=np.array(param.value),
        b=np.array(true_param - const.value),
        atol=0.01,
    )
    assert np.isclose(const.value, np.array([1.0]), atol=0.01)  # type: ignore

    # ------ Inference after training -------
    result_after_training = model(
        {
            "x": dummy_input_x,
            "x_target": np.ones((1, 1, 1), dtype=np.float32) * true_param,
        }
    )
    np.testing.assert_allclose(
        to_numpy(result_after_training["x_out"]),
        np.ones((1, 1, 1), dtype=np.float32) * true_param,
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.extended
def test_training_values_fir_linear():
    input1 = Input("in1", tw=1)
    target = Input("target1", tw=1)

    fir_kernel = Parameter("fir_kernel", value=[1.0], tw=1)
    fir_out = Fir(features=1, kernel=fir_kernel, bias=False)(input1)
    linear_out = Linear(features=1, kernel="ones", bias="ones")(fir_out)

    output1 = Output("out1", fir_out)
    output2 = Output("out2", linear_out)

    model = Modely("test_model", inputs=[input1], outputs=[output1, output2])
    model.minimize("error", source=output2, target=target, loss="mse")
    model.build()

    assert linear_out.weights["kernel"].param is not None
    assert linear_out.weights["bias"].param is not None

    def reset_weights():
        fir_kernel.assign([1.0])
        linear_out.weights["kernel"].assign([[1.0]])
        linear_out.weights["bias"].assign([1.0])

    def assert_weights(fir_kernel, kernel, bias):
        np.testing.assert_allclose(
            to_numpy(fir_out.weights["kernel"].param).ravel(),
            fir_kernel,
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            to_numpy(linear_out.weights["kernel"].param), kernel, rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            to_numpy(linear_out.weights["bias"].param), bias, rtol=1e-5, atol=1e-5
        )

    reset_weights()
    result = model(
        {
            "in1": np.ones((1, 1, 1), dtype=np.float32),
            "target1": np.ones((1, 1, 1), dtype=np.float32) * 3,
        }
    )
    np.testing.assert_allclose(
        to_numpy(result["out1"]), [[[1.0]]], rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        to_numpy(result["out2"]), [[[2.0]]], rtol=1e-5, atol=1e-5
    )

    # ------- One sample, one epoch at a time -------
    dataset = {"in1": [1], "target1": [3]}
    data_train = DataLoader(model, source=dataset)

    assert_weights([1.0], [[1.0]], [1.0])
    model.train(train_data=data_train, epochs=1, batch_size=1, optimizer="sgd", lr=1.0)
    assert_weights([3.0], [[3.0]], [3.0])
    model.train(train_data=data_train, epochs=1, batch_size=1, optimizer="sgd", lr=1.0)
    assert_weights([-51.0], [[-51.0]], [-15.0])

    # ------- Same result training both epochs in a single call -------
    reset_weights()
    model.train(train_data=data_train, epochs=2, batch_size=1, optimizer="sgd", lr=1.0)
    assert_weights([-51.0], [[-51.0]], [-15.0])

    # ------- Two identical samples in one batch: the mean error gives the same step -------
    data_train2 = DataLoader(model, source={"in1": [1, 1], "target1": [3, 3]})

    reset_weights()
    model.train(train_data=data_train2, epochs=1, batch_size=2, optimizer="sgd", lr=1.0)
    assert_weights([3.0], [[3.0]], [3.0])

    reset_weights()
    model.train(train_data=data_train2, epochs=2, batch_size=2, optimizer="sgd", lr=1.0)
    assert_weights([-51.0], [[-51.0]], [-15.0])


@pytest.mark.extended
def test_training_values_fir_linear_only_model():
    ## The old test trained one sub-model at a time (`trainModel(models=...)`);
    ## the new API has a single model, so the other block is frozen instead
    input1 = Input("in1", tw=1)
    target = Input("target1", tw=1)

    fir_kernel = Parameter("fir_kernel", value=[1.0], tw=1)
    fir_out = Fir(features=1, kernel=fir_kernel, bias=False)(input1)
    linear_out = Linear(features=1, kernel="ones", bias="ones")(fir_out)

    output1 = Output("out1", fir_out)
    output2 = Output("out2", linear_out)

    model = Modely("test_model", inputs=[input1], outputs=[output1, output2])
    model.minimize("error", source=output2, target=target, loss="mse")
    model.build()

    assert linear_out.weights["kernel"].param is not None
    assert linear_out.weights["bias"].param is not None

    def reset_weights():
        fir_kernel.assign([1.0])
        linear_out.weights["kernel"].assign([[1.0]])
        linear_out.weights["bias"].assign([1.0])

    def assert_weights(fir_kernel, kernel, bias):
        np.testing.assert_allclose(
            to_numpy(fir_out.weights["kernel"].param).ravel(),
            fir_kernel,
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            to_numpy(linear_out.weights["kernel"].param), kernel, rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            to_numpy(linear_out.weights["bias"].param), bias, rtol=1e-5, atol=1e-5
        )

    reset_weights()
    result = model(
        {
            "in1": np.ones((1, 1, 1), dtype=np.float32),
            "target1": np.ones((1, 1, 1), dtype=np.float32) * 3,
        }
    )
    np.testing.assert_allclose(
        to_numpy(result["out1"]), [[[1.0]]], rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        to_numpy(result["out2"]), [[[2.0]]], rtol=1e-5, atol=1e-5
    )

    dataset = {"in1": [1], "target1": [3]}
    data_train = DataLoader(model, source=dataset)

    # ------- Both blocks trainable -------
    model.train(train_data=data_train, epochs=1, batch_size=1, optimizer="sgd", lr=1.0)
    assert_weights([3.0], [[3.0]], [3.0])
    model.train(train_data=data_train, epochs=1, batch_size=1, optimizer="sgd", lr=1.0)
    assert_weights([-51.0], [[-51.0]], [-15.0])

    def set_trainable(layer, trainable):
        # A layer's weights are the Parameters among its predecessors.
        for weight in layer._preds[1:]:
            assert isinstance(weight, Parameter) and weight._layer is not None
            weight._layer.trainable = trainable

    # ------- Only the Fir block trainable -------
    reset_weights()
    set_trainable(linear_out, False)
    model.train(train_data=data_train, epochs=1, batch_size=1, optimizer="sgd", lr=1.0)
    assert_weights([3.0], [[1.0]], [1.0])
    model.train(train_data=data_train, epochs=1, batch_size=1, optimizer="sgd", lr=1.0)
    assert_weights([1.0], [[1.0]], [1.0])

    # ------- Only the Linear block trainable -------
    reset_weights()
    set_trainable(linear_out, True)
    set_trainable(fir_out, False)
    model.train(train_data=data_train, epochs=1, batch_size=1, optimizer="sgd", lr=1.0)
    assert_weights([1.0], [[3.0]], [3.0])
    model.train(train_data=data_train, epochs=1, batch_size=1, optimizer="sgd", lr=1.0)
    assert_weights([1.0], [[-3.0]], [-3.0])


@pytest.mark.extended
def test_training_values_fir_linear_more_samples():
    input1 = Input("in1", tw=1)
    target = Input("out1", tw=1)

    fir_kernel = Parameter("fir_kernel", value=[1.0], tw=1)
    fir_out = Fir(features=1, kernel=fir_kernel, bias=False)(input1)
    linear_out = Linear(features=1, kernel="ones", bias="ones")(fir_out)

    output1 = Output("out1-net", fir_out)
    output2 = Output("out2-net", linear_out)

    model = Modely("test_model", inputs=[input1], outputs=[output1, output2])
    model.minimize("error", source=output2, target=target, loss="mse")
    model.build()

    assert linear_out.weights["kernel"].param is not None
    assert linear_out.weights["bias"].param is not None

    def reset_weights():
        fir_kernel.assign([1.0])
        linear_out.weights["kernel"].assign([[1.0]])
        linear_out.weights["bias"].assign([1.0])

    def assert_weights(fir_kernel, kernel, bias):
        np.testing.assert_allclose(
            to_numpy(fir_out.weights["kernel"].param).ravel(),
            fir_kernel,
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            to_numpy(linear_out.weights["kernel"].param), kernel, rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            to_numpy(linear_out.weights["bias"].param), bias, rtol=1e-5, atol=1e-5
        )

    reset_weights()
    result = model(
        {
            "in1": np.ones((1, 1, 1), dtype=np.float32),
            "out1": np.ones((1, 1, 1), dtype=np.float32) * 3,
        }
    )
    np.testing.assert_allclose(
        to_numpy(result["out1-net"]), [[[1.0]]], rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        to_numpy(result["out2-net"]), [[[2.0]]], rtol=1e-5, atol=1e-5
    )

    # ------- Four samples in a single batch -------
    dataset = {"in1": [0, 2, 7, 1], "out1": [3, 4, 5, 1]}
    data_train = DataLoader(model, source=dataset)
    assert len(data_train) == 4

    model.train(train_data=data_train, epochs=1, batch_size=4, optimizer="sgd", lr=1.0)
    assert_weights([-9.0], [[-9.0]], [0.5])

    # ------- The old prediction_samples=3 grouped four consecutive samples into a
    # block, and train_batch_size=2 put two overlapping blocks in the same batch -------
    in1 = [0, 2, 7, 1, 5, 0, 2]
    out1 = [1, 4, 8, 2, 6, 1, 1]
    order = [index for start in range(4) for index in range(start, start + 4)]
    data_train2 = DataLoader(
        model,
        source={"in1": [in1[i] for i in order], "out1": [out1[i] for i in order]},
    )
    assert len(data_train2) == 16

    reset_weights()
    model.train(
        train_data=data_train2,
        epochs=1,
        batch_size=8,
        optimizer="sgd",
        lr=1.0,
        shuffle=False,
    )
    assert_weights([-162.75], [[-162.75]], [-15.75])


@pytest.mark.extended
def test_training_values_linear_fir_window():
    input1 = Input("in1", dim=2, tw=2)
    target = Input("target", tw=1)

    lin_out = Linear(features=1)(input1)
    fir_kernel = Parameter("fir_kernel", value=[4.0, 5.0], tw=2)
    fir_out = Fir(features=1, kernel=fir_kernel, bias=False)(lin_out)

    output1 = Output("out1", lin_out)
    output2 = Output("out2", fir_out)

    model = Modely("test_model", inputs=[input1], outputs=[output1, output2])
    model.minimize("error2", source=output2, target=target, loss="mse")
    model.build()

    assert lin_out.weights["kernel"].param is not None
    assert lin_out.weights["bias"].param is not None

    def reset_weights():
        lin_out.weights["kernel"].assign([[-1.0], [-5.0]])
        lin_out.weights["bias"].assign([1.0])
        fir_kernel.assign([4.0, 5.0])

    def assert_weights(kernel, bias, fir_kernel):
        np.testing.assert_allclose(
            to_numpy(lin_out.weights["kernel"].param), kernel, rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            to_numpy(lin_out.weights["bias"].param), bias, rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            to_numpy(fir_out.weights["kernel"].param).ravel(),
            fir_kernel,
            rtol=1e-5,
            atol=1e-5,
        )

    reset_weights()
    dataset = {
        "in1": [[0, 1], [2, 3], [7, 4], [1, 3], [4, 2]],
        "target": [3, 4, 5, 1, 3],
    }
    data = DataLoader(model, source=dataset)
    assert len(data) == 4
    result = model(data.as_dict())
    np.testing.assert_allclose(
        to_numpy(result["out1"])[:, :, 0],
        [[-4.0, -16.0], [-16.0, -26.0], [-26.0, -15.0], [-15.0, -13.0]],
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        to_numpy(result["out2"]).reshape(-1),
        [-96.0, -194.0, -179.0, -125.0],
        rtol=1e-5,
        atol=1e-5,
    )

    # ------- One sample -------
    # The old state carried a window of five, so only the last window was left
    data_train = DataLoader(model, source={"in1": [[1, 3], [4, 2]], "target": [1, 3]})
    assert len(data_train) == 1

    assert_weights([[-1.0], [-5.0]], [1.0], [4.0, 5.0])
    model.train(train_data=data_train, epochs=1, batch_size=1, optimizer="sgd", lr=1.0)
    assert_weights([[6143.0], [5627.0]], [2305.0], [-3836.0, -3323.0])

    # ------- Four samples in a single batch -------
    dataset2 = {
        "in1": [[1, 3], [4, 2], [6, 5], [4, 5], [0, 0]],
        "target": [1, 3, 0, 1, 0],
    }
    data_train2 = DataLoader(model, source=dataset2)
    assert len(data_train2) == 4

    reset_weights()
    model.train(train_data=data_train2, epochs=1, batch_size=4, optimizer="sgd", lr=1.0)
    assert_weights([[12779.0], [11678.5]], [3142.0], [-7682.0, -7457.5])


@pytest.mark.slow
def test_training_values_fir_and_linear_closed_loop():
    input1 = Input("in1", tw=1)
    input2 = Input("in2", tw=1)
    target1 = Input("target1", tw=1)
    target2 = Input("target2", tw=1)

    fir_kernel = Parameter("fir_kernel", value=[1.0], tw=1)
    fir_out = Fir(features=1, kernel=fir_kernel, bias=False)(input1)
    lin_out = Linear(features=1, kernel="ones", bias="ones")(input2)
    output1 = Output("out1", fir_out)
    output2 = Output("out2", lin_out)

    ## Each relation is closed on its own input, so each one is its own Loop body
    body1 = Modely("body1", inputs=[input1], outputs=[output1]).build()
    body2 = Modely("body2", inputs=[input2], outputs=[output2]).build()

    assert lin_out.weights["kernel"].param is not None
    assert lin_out.weights["bias"].param is not None

    def reset_weights():
        fir_kernel.assign([1.0])
        lin_out.weights["kernel"].assign([[1.0]])
        lin_out.weights["bias"].assign([1.0])

    def assert_weights(fir_kernel, kernel, bias):
        np.testing.assert_allclose(
            to_numpy(fir_out.weights["kernel"].param).ravel(),
            fir_kernel,
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            to_numpy(lin_out.weights["kernel"].param), kernel, rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            to_numpy(lin_out.weights["bias"].param), bias, rtol=1e-5, atol=1e-5
        )

    reset_weights()

    # ------- Six closed loop steps from a zero state -------
    seed1 = Input("seed1", seq=6, tw=1)
    seed2 = Input("seed2", seq=6, tw=1)
    loop1 = Loop(
        f=body1,
        feedback={input1: output1},
        name="loop1",
        init={input1: seed1},
    )()
    loop2 = Loop(
        f=body2,
        feedback={input2: output2},
        name="loop2",
        init={input2: seed2},
    )()
    rollout = Modely(
        "rollout",
        inputs=[seed1, seed2],
        outputs=[Output("rollout1", loop1), Output("rollout2", loop2)],
    ).build()

    zeros = np.zeros((1, 6, 1, 1), dtype=np.float32)
    result = rollout({"seed1": zeros, "seed2": zeros})
    np.testing.assert_allclose(
        to_numpy(result["rollout1"]).reshape(-1), [0.0] * 6, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        to_numpy(result["rollout2"]).reshape(-1),
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        rtol=1e-5,
        atol=1e-5,
    )

    # ------- Training is a single step, so the loops are not rolled -------
    model = Modely("test_model", inputs=[input1, input2], outputs=[output1, output2])
    model.minimize("error1", source=output1, target=target1, loss="mse")
    model.minimize("error2", source=output2, target=target2, loss="mse")
    model.build()

    ones = np.ones((1, 1, 1), dtype=np.float32)
    reset_weights()  ## build() creates fresh layers, so the weights are set again
    result = model({"in1": ones, "in2": ones, "target1": ones * 3, "target2": ones * 3})
    np.testing.assert_allclose(
        to_numpy(result["out1"]), [[[1.0]]], rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        to_numpy(result["out2"]), [[[2.0]]], rtol=1e-5, atol=1e-5
    )

    dataset = {"in1": [1], "in2": [1.0], "target1": [3], "target2": [3]}
    data_train = DataLoader(model, source=dataset)

    assert_weights([1.0], [[1.0]], [1.0])
    model.train(train_data=data_train, epochs=1, batch_size=1, optimizer="sgd", lr=1.0)
    assert_weights([5.0], [[3.0]], [3.0])
    model.train(train_data=data_train, epochs=1, batch_size=1, optimizer="sgd", lr=1.0)
    assert_weights([1.0], [[-3.0]], [-3.0])

    reset_weights()
    model.train(train_data=data_train, epochs=2, batch_size=1, optimizer="sgd", lr=1.0)
    assert_weights([1.0], [[-3.0]], [-3.0])

    # ------- Two identical samples in one batch -------
    dataset2 = {
        "in1": [1.0, 1.0],
        "in2": [1.0, 1.0],
        "target1": [3.0, 3.0],
        "target2": [3.0, 3.0],
    }
    data_train2 = DataLoader(model, source=dataset2)

    reset_weights()
    model.train(train_data=data_train2, epochs=1, batch_size=2, optimizer="sgd", lr=1.0)
    assert_weights([5.0], [[3.0]], [3.0])

    reset_weights()
    model.train(train_data=data_train2, epochs=2, batch_size=2, optimizer="sgd", lr=1.0)
    assert_weights([1.0], [[-3.0]], [-3.0])


@pytest.mark.extended
def test_training_values_linear():
    input1 = Input("in1", tw=1)
    target = Input("out1", tw=1)
    linear_out = Linear(kernel="ones", bias="ones")(input1)
    output1 = Output("out", linear_out)

    model = Modely("test_model", inputs=[input1], outputs=[output1])
    model.minimize("error", source=output1, target=target, loss="mse")
    model.build()

    dataset = {"in1": [1], "out1": [3]}
    data_train = DataLoader(model, source=dataset)
    model.train(
        train_data=data_train,
        epochs=1,
        batch_size=1,
        optimizer="sgd",
        lr=1.0,
    )
    assert linear_out.weights["kernel"].param is not None
    assert linear_out.weights["bias"].param is not None

    np.testing.assert_allclose(
        to_numpy(linear_out.weights["kernel"].param), [[3.0]], rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        to_numpy(linear_out.weights["bias"].param), [3.0], rtol=1e-5, atol=1e-5
    )

    model.build()
    model.train(
        train_data=data_train,
        epochs=1,
        batch_size=1,
        optimizer="adam",
        lr=1.0,
    )

    np.testing.assert_allclose(
        to_numpy(linear_out.weights["kernel"].param), [[2.0]], rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        to_numpy(linear_out.weights["bias"].param), [2.0], rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize(
    "optimizer_name",
    [
        "sgd",
        "rmsprop",
        "adam",
        "adamw",
        "adadelta",
        "adagrad",
        "adamax",
        "adafactor",
        "nadam",
        "ftrl",
        "lion",
    ],
)
def test_resolve_builtin_optimizer(optimizer_name):
    optimizer = _resolve_optimizer(
        optimizer_name,
        learning_rate=0.123,
        optimizer_kwargs=None,
    )

    assert isinstance(optimizer, keras.optimizers.Optimizer)
    np.testing.assert_allclose(to_numpy(optimizer.learning_rate), 0.123)


def test_resolve_optimizer_instance_and_config():
    optimizer_with_kwargs = _resolve_optimizer(
        "sgd",
        learning_rate=0.1,
        optimizer_kwargs={"momentum": 0.9, "nesterov": True},
    )
    assert isinstance(optimizer_with_kwargs, keras.optimizers.SGD)
    assert optimizer_with_kwargs.momentum == 0.9
    assert optimizer_with_kwargs.nesterov is True

    optimizer_instance = keras.optimizers.SGD(learning_rate=0.25, momentum=0.5)
    assert _resolve_optimizer(optimizer_instance, 1.0, None) is optimizer_instance

    config = keras.optimizers.serialize(optimizer_instance)
    assert type(config) is dict
    optimizer_from_config = _resolve_optimizer(config, 1.0, None)
    assert isinstance(optimizer_from_config, keras.optimizers.SGD)
    np.testing.assert_allclose(to_numpy(optimizer_from_config.learning_rate), 0.25)
    assert optimizer_from_config.momentum == 0.5


def test_train_with_custom_optimizer():
    input_node = Input("custom_optimizer_input", tw=1)
    target = Input("custom_optimizer_target", tw=1)
    linear = Linear(kernel="ones", bias="ones")(input_node)

    model = Modely(
        "custom_optimizer_model",
        inputs=[input_node],
        outputs=[Output("custom_optimizer_output", linear)],
    )
    model.minimize("error", source=linear, target=target, loss="mse")
    model.build()

    data = DataLoader(
        model,
        source={"custom_optimizer_input": [1], "custom_optimizer_target": [3]},
    )
    optimizer = SimpleCustomOptimizer(learning_rate=0.25)
    model.train(
        train_data=data,
        epochs=1,
        batch_size=1,
        optimizer=optimizer,
    )

    assert model._keras_model is not None
    assert model._keras_model.optimizer is optimizer
    assert linear.weights["kernel"].param is not None
    assert linear.weights["bias"].param is not None
    # Initial prediction is 1 * 1 + 1 = 2. MSE gives a gradient of -2 for
    # both variables, so one custom update adds 0.25 * 2 = 0.5.
    np.testing.assert_allclose(
        to_numpy(linear.weights["kernel"].param), [[1.5]], atol=1e-5
    )
    np.testing.assert_allclose(to_numpy(linear.weights["bias"].param), [1.5], atol=1e-5)


def test_train_equation_learner_updates_symbolic_coefficients():
    input_node = Input("equation_train_input", tw=1)
    target = Input("equation_train_target", tw=1)
    equation = EquationLearner(
        functions=["identity"],
        linear_in=Linear(features=1, kernel="ones", bias=False),
        linear_out=Linear(features=1, kernel="ones", bias=False),
        name="train_equation",
    )
    prediction = equation(input_node)
    output = Output("equation_train_output", prediction)
    model = Modely("equation_train_model", inputs=[input_node], outputs=[output])
    model.minimize("error", source=output, target=target, loss="mse")
    model.build()

    data = DataLoader(
        model,
        source={"equation_train_input": [1.0], "equation_train_target": [3.0]},
    )
    history = model.train(
        train_data=data,
        epochs=1,
        batch_size=1,
        optimizer="sgd",
        lr=0.1,
    )

    assert equation._linear_in is not None
    assert equation._linear_out is not None
    assert equation._linear_in.weights["kernel"].param is not None
    assert equation._linear_out.weights["kernel"].param is not None
    assert np.isfinite(history.losses["loss"][-1])
    np.testing.assert_allclose(
        to_numpy(equation._linear_in.weights["kernel"].param),
        [[1.4]],
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        to_numpy(equation._linear_out.weights["kernel"].param),
        [[1.4]],
        rtol=1e-5,
        atol=1e-5,
    )


def test_train_equation_learner_trains_coefficients_below_the_threshold():
    # A dropped coefficient computes as zero, but trains with the gradient it
    # would have if kept: it is not stuck at zero, and counts again once it
    # grows past the threshold.
    input_node = Input("dropped_train_input", tw=1)
    target = Input("dropped_train_target", tw=1)
    equation = EquationLearner(
        functions=["identity"],
        linear_in=Linear(features=1, kernel="ones", bias=False),
        linear_out=Linear(
            features=1,
            kernel=Parameter("dropped_train_out", value=[[0.005]]),
            bias=False,
        ),
        threshold=0.01,
    )
    output = Output("dropped_train_output", equation(input_node))
    model = Modely("dropped_train_model", inputs=[input_node], outputs=[output])
    model.minimize("error", source=output, target=target, loss="mse")
    model.build()

    one = {"dropped_train_input": np.ones((1, 1, 1), dtype=np.float32)}
    np.testing.assert_allclose(to_numpy(model(one)["dropped_train_output"]), 0.0)

    data = DataLoader(
        model,
        source={"dropped_train_input": [1.0], "dropped_train_target": [3.0]},
    )
    model.train(
        train_data=data, epochs=1, batch_size=1, optimizer="sgd", lr=0.1, verbose=False
    )

    # The prediction 0 against 3 gives a gradient of -6 to the output
    # coefficient, which moves to 0.005 + 0.1 * 6. The input one is reached
    # through the dropped coefficient, as zero, and keeps its value.
    assert equation._linear_in is not None and equation._linear_out is not None
    np.testing.assert_allclose(
        to_numpy(equation._linear_out.weights["kernel"].param),
        [[0.605]],
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        to_numpy(equation._linear_in.weights["kernel"].param),
        [[1.0]],
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        to_numpy(model(one)["dropped_train_output"]).ravel(), [0.605], rtol=1e-5
    )


@pytest.mark.slow
def test_train_equation_learner_fine_tunes_with_a_threshold():
    # The use the EquationLearner recommends: train without a threshold, then
    # set one and fine-tune at a lower learning rate, without a rebuild.
    import sympy

    input_node = Input("law_input", tw=1)
    target = Input("law_target", tw=1)
    # Started from fixed projections, every argument x and every coefficient
    # zero, the fit is alike on every backend: from random ones it can stall
    # in a local minimum.
    learner = EquationLearner(
        ["identity", "sin", "cos"],
        linear_in=Linear(features=3, kernel="ones", bias="zeros"),
        linear_out=Linear(features=1, kernel="zeros", bias="zeros"),
        name="law",
    )
    output = Output("law_output", learner(input_node))
    model = Modely("law_model", inputs=[input_node], outputs=[output])
    model.minimize("error", source=output, target=target, loss="mse")
    model.build()

    xs = np.linspace(-2.0, 2.0, 100)
    data = DataLoader(
        model,
        source={"law_input": xs, "law_target": 2.0 * np.sin(xs) + 0.5 * xs},
    )
    history = model.train(
        train_data=data, epochs=60, batch_size=10, lr=0.02, verbose=False
    )
    assert history.losses["loss"][-1] < 1e-2

    learner.threshold = 0.05
    history = model.train(
        train_data=data, epochs=20, batch_size=10, lr=0.002, verbose=False
    )
    assert history.losses["loss"][-1] < 1e-2

    # The equation plot() returns is the one the model computes, less the
    # coefficients below the threshold.
    equation = learner.plot(precision=8)
    assert equation.free_symbols == {sympy.Symbol("law_input"), sympy.Symbol("y")}
    written = sympy.lambdify(sympy.Symbol("law_input"), equation.rhs, "numpy")
    predicted = model({"law_input": xs.reshape(-1, 1, 1).astype(np.float32)})
    np.testing.assert_allclose(
        to_numpy(predicted["law_output"]).ravel(), written(xs), atol=1e-4
    )


@pytest.mark.parametrize(
    "loss_name",
    [
        "binary_crossentropy",
        "binary_focal_crossentropy",
        "categorical_crossentropy",
        "categorical_focal_crossentropy",
        "sparse_categorical_crossentropy",
        "poisson",
        "ctc",
        "kl_divergence",
        "mean_squared_error",
        "mean_absolute_error",
        "mean_absolute_percentage_error",
        "mean_squared_logarithmic_error",
        "cosine_similarity",
        "huber",
        "log_cosh",
        "tversky",
        "dice",
        "hinge",
        "squared_hinge",
        "categorical_hinge",
        "circle",
    ],
)
def test_resolve_builtin_loss(loss_name):
    assert callable(_resolve_loss(loss_name))


def test_resolve_loss_instance_and_config():
    loss_instance = keras.losses.MeanSquaredError(reduction="sum")
    assert _resolve_loss(loss_instance) is loss_instance

    config = keras.losses.serialize(loss_instance)
    assert type(config) is dict
    loss_from_config = _resolve_loss(config)

    assert isinstance(loss_from_config, keras.losses.MeanSquaredError)
    np.testing.assert_allclose(
        to_numpy(
            loss_from_config(
                keras.ops.array([[0.0], [0.0]]),
                keras.ops.array([[1.0], [1.0]]),
            )
        ),
        2.0,
    )


@pytest.mark.extended
@pytest.mark.parametrize("loss_name", ["mse", "mae", "huber", "log_cosh"])
def test_train_with_named_loss(loss_name):
    input_node = Input(f"{loss_name}_input", tw=1)
    target = Input(f"{loss_name}_target", tw=1)
    linear = Linear(kernel="ones", bias="zeros")(input_node)
    output = Output(f"{loss_name}_output", linear)
    model = Modely(f"{loss_name}_model", inputs=[input_node], outputs=[output])
    model.minimize(f"{loss_name}_error", output, target, loss=loss_name)
    model.build()

    data = DataLoader(
        model,
        source={f"{loss_name}_input": [1], f"{loss_name}_target": [3]},
    )
    history = model.train(
        train_data=data,
        epochs=1,
        batch_size=1,
        optimizer="sgd",
        lr=0.1,
    )

    assert np.isfinite(history.losses["loss"][-1])
    assert linear.weights["kernel"].param is not None
    assert not np.allclose(to_numpy(linear.weights["kernel"].param), [[1.0]])


def test_train_with_multiple_minimizer_losses():
    input_node = Input("multi_loss_input", tw=1)
    mse_target = Input("mse_target", tw=1)
    mae_target = Input("mae_target", tw=1)
    mse_linear = Linear(kernel="ones", bias="zeros")(input_node)
    mae_linear = Linear(kernel="ones", bias="zeros")(input_node)
    mse_output = Output("mse_output", mse_linear)
    mae_output = Output("mae_output", mae_linear)

    model = Modely(
        "multiple_loss_model",
        inputs=[input_node],
        outputs=[mse_output, mae_output],
    )
    model.minimize("mse_error", mse_output, mse_target, loss="mse")
    model.minimize("mae_error", mae_output, mae_target, loss="mae")
    model.build()

    data = DataLoader(
        model,
        source={"multi_loss_input": [1], "mse_target": [3], "mae_target": [2]},
    )
    history = model.train(
        train_data=data,
        epochs=1,
        batch_size=1,
        optimizer="sgd",
        lr=0.1,
    )

    assert np.isfinite(history.losses["loss"][-1])
    assert mse_linear.weights["kernel"].param is not None
    assert mae_linear.weights["kernel"].param is not None
    assert not np.allclose(to_numpy(mse_linear.weights["kernel"].param), [[1.0]])
    assert not np.allclose(to_numpy(mae_linear.weights["kernel"].param), [[1.0]])


def test_train_with_custom_loss_function():
    input_node = Input("custom_loss_input", tw=1)
    target = Input("custom_loss_target", tw=1)
    linear = Linear(kernel="ones", bias="ones")(input_node)
    output = Output("custom_loss_output", linear)
    model = Modely("custom_loss_model", inputs=[input_node], outputs=[output])
    model.minimize("custom_error", output, target, loss=custom_quartic_loss)
    model.build()

    data = DataLoader(
        model,
        source={"custom_loss_input": [1], "custom_loss_target": [3]},
    )
    model.train(
        train_data=data,
        epochs=1,
        batch_size=1,
        optimizer="sgd",
        lr=0.1,
    )

    assert linear.weights["kernel"].param is not None
    assert linear.weights["bias"].param is not None
    # Initial prediction is 2 and d((prediction - 3)^4)/d prediction is -4.
    # With x=1 and SGD(lr=0.1), both variables increase by 0.4.
    np.testing.assert_allclose(
        to_numpy(linear.weights["kernel"].param), [[1.4]], atol=1e-5
    )
    np.testing.assert_allclose(to_numpy(linear.weights["bias"].param), [1.4], atol=1e-5)


@pytest.mark.extended
def test_train_with_loop():
    state = Input("state", tw=1)
    x = Input("x", seq=5, tw=1)
    target = Input("target", tw=1)
    relation = Linear(features=1, kernel="ones", bias="zeros")(state)
    output = Output("out", relation)
    body = Modely("body", inputs=[state], outputs=[output])
    body.build()
    # x carries the five rollout steps and seeds the state with x[0]
    loop = Loop(
        f=body,
        feedback={state: output},
        name="loop",
        collect=False,
        init={state: x},
    )()
    out_loop = Output("out_loop", loop)
    model = Modely("model", inputs=[x], outputs=[out_loop])
    model.minimize("error", source=out_loop, target=target, loss="mse")
    model.build()

    dataset = {
        "x": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
        "target": [
            21,
            22,
            23,
            24,
            25,
            26,
            27,
            28,
            29,
            30,
            31,
            32,
            33,
            34,
            35,
            36,
            37,
            38,
            39,
            40,
        ],
    }
    data = DataLoader(model, source=dataset)

    assert data._dataset["x"].shape == (16, 5, 1, 1)
    assert data._dataset["target"].shape == (16, 1, 1)
    np.testing.assert_array_equal(data._dataset["x"][0, :, 0, 0], [1, 2, 3, 4, 5])
    np.testing.assert_array_equal(data._dataset["x"][-1, :, 0, 0], [16, 17, 18, 19, 20])
    np.testing.assert_array_equal(data._dataset["target"][:, 0, 0], np.arange(25, 41))

    initial_prediction = model(data.as_dict())
    initial_error = np.mean(
        np.square(to_numpy(initial_prediction["out_loop"]) - data._dataset["target"])
    )
    history = model.train(
        train_data=data,
        epochs=10,
        batch_size=4,
        optimizer="adam",
        lr=0.01,
    )
    final_prediction = model(data.as_dict())
    final_error = np.mean(
        np.square(to_numpy(final_prediction["out_loop"]) - data._dataset["target"])
    )

    assert np.isfinite(final_error)
    assert final_error < initial_error
    assert history.losses["loss"][-1] < history.losses["loss"][0]


@pytest.mark.extended
@pytest.mark.skipif(
    keras.backend.backend() == "torch",
    reason="jit_compile on the torch backend is torch.compile, not XLA",
)
def test_train_with_loop_under_xla():
    # XLA compiles the gradient of the rollout loop only when its trip count is
    # bounded, which "auto" does not exercise on a CPU-only machine.
    state = Input("state", tw=1)
    x = Input("x", seq=5, tw=1)
    target = Input("target", seq=5, tw=1)
    relation = Linear(features=1, kernel="ones")(state)
    output = Output("out", relation)
    body = Modely("body", inputs=[state], outputs=[output]).build()
    loop = Loop(f=body, feedback={state: output}, name="loop", init={state: x})()
    out_loop = Output("out_loop", loop)
    model = Modely("model", inputs=[x], outputs=[out_loop])
    model.minimize("error", source=out_loop, target=target, loss="mse")
    model.build()

    values = np.linspace(0.0, 1.0, 20)
    data = DataLoader(model, source={"x": values, "target": 2.0 * values})
    model.jit_compile = True
    history = model.train(train_data=data, epochs=5, batch_size=4, lr=0.01)

    assert model._keras_model is not None
    assert model._keras_model.jit_compile
    assert np.all(np.isfinite(history.losses["loss"]))
    assert history.losses["loss"][-1] < history.losses["loss"][0]


@pytest.mark.slow
@pytest.mark.skipif(
    keras.backend.backend() == "torch" and sys.platform == "win32",
    reason="torch.compile needs a C++ compiler (cl.exe) on PATH on Windows",
)
def test_train_compiled_or_not_gives_the_same_losses():
    x, y = Input("jit_x", tw=1), Input("jit_y", tw=1)
    out = Output("jit_out", Linear(features=1, kernel="ones", bias=False)(x))
    model = Modely("jit_model", inputs=[x], outputs=[out])
    model.minimize("jit_fit", out, y)
    model.build()
    samples = np.arange(8.0)
    data = DataLoader(model, source={"jit_x": samples, "jit_y": 2.0 * samples})

    losses = {}
    for jit_compile in (True, False):
        model.build(keep_weights=False)
        model.jit_compile = jit_compile
        result = model.train(
            data,
            epochs=3,
            batch_size=4,
            optimizer="sgd",
            lr=0.01,
            shuffle=False,
            verbose=False,
        )
        assert model._keras_model is not None
        assert model._keras_model.jit_compile is jit_compile
        losses[jit_compile] = result.losses["loss"]

    np.testing.assert_allclose(losses[True], losses[False], rtol=1e-5)


def test_train_without_jit_compile_runs_op_by_op():
    # Without run_eagerly, Keras traces the step of TensorFlow into a graph
    # whatever jit_compile says.
    x, y = Input("eager_x", tw=1), Input("eager_y", tw=1)
    out = Output("eager_out", Linear(features=1, bias=False)(x))
    model = Modely("eager_model", inputs=[x], outputs=[out])
    model.minimize("eager_fit", out, y)
    model.build()
    data = DataLoader(model, source={"eager_x": [1.0, 2.0], "eager_y": [2.0, 4.0]})
    for jit_compile, eager in (("auto", False), (False, True)):
        model.jit_compile = jit_compile
        model.train(data, epochs=1, verbose=False)
        assert model._keras_model is not None
        assert model._keras_model.run_eagerly is eager


def test_masked_loss_ignores_padded_target_steps():
    loss = MaskedLoss(_resolve_loss("mse"))
    y_true = np.array([[1.0, 2.0, np.nan, np.nan]], dtype=np.float32)
    far = np.array([[1.5, 2.5, 100.0, -100.0]], dtype=np.float32)
    near = np.array([[1.5, 2.5, 0.0, 7.0]], dtype=np.float32)

    ## Whatever the model predicts on a padded step cannot change the loss
    np.testing.assert_allclose(
        to_numpy(loss(y_true, far)), to_numpy(loss(y_true, near)), rtol=1e-6
    )
    ## Only the two real steps contribute, averaged over the padded width
    np.testing.assert_allclose(
        to_numpy(loss(y_true, far)), [(0.25 + 0.25) / 4], rtol=1e-6
    )


@pytest.mark.slow
def test_train_on_simulations_of_different_lengths(tmp_path):
    ## x[t + 1] = w * x[t], rolled out over the whole simulation
    ratio = 0.8
    body_x = Input("pad_body_x", dim=1, tw=1)
    relation = Linear(features=1, kernel="ones", bias=False, name="pad_body_linear")(
        body_x
    )
    body_out = Output("pad_body_out", relation)
    body = Modely("pad_body", inputs=[body_x], outputs=[body_out]).build()

    seed = Input("pad_x", dim=1, seq=-1, tw=1)
    loop = Loop(
        f=body,
        feedback={body_x: body_out},
        seq=6,
        name="pad_loop",
        init={body_x: seed},
    )()
    output = Output("pad_out", loop)
    model = Modely("pad_loop_model", inputs=[seed], outputs=[output])
    model.minimize(
        "pad_error", output, Input("pad_target", dim=1, seq=-1, tw=1), loss="mse"
    )
    model.build()

    ## Three simulations of different lengths, the longest fixing the rollout
    signals = [
        start * ratio ** np.arange(length, dtype=np.float32)
        for start, length in ((1.0, 6), (2.0, 3), (-1.5, 5))
    ]
    data = DataLoader(
        model,
        source=[{"pad_x": signal, "pad_target": ratio * signal} for signal in signals],
        seq_length="full",
    )

    assert data._dataset["pad_x"].shape == (3, 6, 1, 1)
    assert data.mask is not None
    np.testing.assert_array_equal(data.mask.sum(axis=1), [6, 3, 5])

    history = model.train(
        train_data=data,
        epochs=300,
        batch_size=3,
        lr=0.02,
        optimizer="adam",
        **CONVERGED,
    )

    assert np.isfinite(history.losses["loss"][-1])
    assert history.losses["loss"][-1] < history.losses["loss"][0]
    assert relation.weights["kernel"].param is not None
    np.testing.assert_allclose(
        to_numpy(relation.weights["kernel"].param), [[ratio]], atol=1e-2
    )

    ## The export is the model as declared, without its minimizers: it reads the
    ## simulations only, not the target the loss compared them against
    export_path = os.path.join(tmp_path, "padded_loop_model.keras")
    model.export_keras(tmp_path, "padded_loop_model")
    reloaded = Modely.import_keras(export_path)
    assert [tensor.name for tensor in reloaded.inputs] == ["pad_x"]  # type: ignore
    inputs = {"pad_x": data.as_dict()["pad_x"]}
    np.testing.assert_allclose(
        to_numpy(reloaded(inputs)["pad_out"]),  # type: ignore
        to_numpy(model(inputs)["pad_out"]),
        atol=1e-5,
    )


def test_masked_loss_survives_a_diverging_padded_rollout():
    ## Past the end of its simulation a rollout is driven by the model alone and
    ## can overflow. Those steps must still cost nothing, not poison the loss.
    loss = MaskedLoss(_resolve_loss("mse"))
    y_true = np.array([[1.0, 2.0, np.nan, np.nan]], dtype=np.float32)
    exploded = np.array([[1.5, 2.5, np.inf, -np.inf]], dtype=np.float32)

    np.testing.assert_allclose(
        to_numpy(loss(y_true, exploded)), [(0.25 + 0.25) / 4], rtol=1e-6
    )


def test_train_with_val_data_reports_validation_loss():
    x = Input("val_data_x", tw=1)
    relation = Linear(features=1, kernel="ones", bias=False, name="val_data_linear")(x)
    output = Output("val_data_output", relation)
    model = Modely("val_data_model", inputs=[x], outputs=[output])
    model.minimize("val_data_error", output, Input("val_data_target", tw=1))
    model.build()

    train = DataLoader(
        model, source={"val_data_x": [1.0, 2.0], "val_data_target": [1.0, 2.0]}
    )
    val = DataLoader(
        model, source={"val_data_x": [1.0, 2.0], "val_data_target": [3.0, 3.0]}
    )
    # A zero learning rate keeps w=1, so the validation loss is known exactly:
    # predictions [1, 2] against [3, 3] give MSE (4 + 1) / 2.
    history = model.train(
        train_data=train,
        val_data=val,
        epochs=2,
        batch_size=2,
        optimizer=keras.optimizers.SGD(learning_rate=0.0),
        verbose=False,
    )

    np.testing.assert_allclose(history.losses["val_loss"], [2.5, 2.5], rtol=1e-6)
    np.testing.assert_allclose(history.losses["loss"], [0.0, 0.0], atol=1e-6)


def test_train_target_window_of_an_input_with_a_wider_window():
    # x feeds the model through sw(3) and is its own target through next(), so
    # the data column of x is four samples wide while the target is the last.
    x = Input("wide_target_x", tw=(3, 1))
    taps = Parameter("wide_target_taps", value=np.ones(3), tw=3)
    fir = Fir(features=1, kernel=taps, bias=False, name="wide_target_fir")(
        [TimeRange(0, 3)(x)]
    )
    output = Output("wide_target_output", fir)
    model = Modely("wide_target_model", inputs=[x], outputs=[output])
    model.minimize("wide_target_error", output, TimeSelect(-1)(x))
    model.build()

    data = DataLoader(model, source={"wide_target_x": np.arange(6.0)})
    # Windows end at t = 2, 3, 4: sums 3, 6, 9 against x[t+1] = 3, 4, 5, so the
    # errors are 0, 2, 4 and the MSE is 20 / 3.
    history = model.train(
        train_data=data,
        epochs=1,
        batch_size=3,
        optimizer=keras.optimizers.SGD(learning_rate=0.0),
        verbose=False,
    )

    np.testing.assert_allclose(history.losses["loss"], [20.0 / 3.0], rtol=1e-5)
    result = model.validate(data)
    np.testing.assert_allclose(
        result.losses["loss_wide_target_error"], 20.0 / 3.0, rtol=1e-5
    )


def test_train_refuses_arguments_it_cannot_use():
    x, y = Input("args_x", tw=1), Input("args_y", tw=1)
    out = Output("args_out", Linear(features=1)(x))
    model = Modely("args_model", inputs=[x], outputs=[out])
    model.minimize("args_fit", out, y)
    model.build()
    data = DataLoader(
        model,
        source={
            "args_x": np.ones((4, 1), np.float32),
            "args_y": np.ones((4, 1), np.float32),
        },
    )

    cases: list[tuple[dict[str, Any], type[Exception], str]] = [
        ({"epochs": 0}, ValueError, "epochs is a positive integer"),
        ({"batch_size": 0}, ValueError, "batch_size is a positive integer"),
        ({"lr": -1.0}, ValueError, "lr is a non-negative number"),
        ({"shuffle": "no"}, TypeError, "shuffle is True or False"),
        ({"optimizer_kwargs": {"learning_rate": 0.5}}, ValueError, "lr argument"),
    ]
    for kwargs, error, message in cases:
        with pytest.raises(error, match=message):
            model.train(data, verbose=False, **kwargs)
    with pytest.raises(TypeError, match="train_data is a DataLoader"):
        model.train({"args_x": np.ones((4, 1, 1))}, verbose=False)  # type: ignore[arg-type]

    # The validation loss of args_fit is logged as val_loss_args_fit, and the
    # training loss of a minimizer named val_args_fit as loss_val_args_fit:
    # the two names live together.
    model.minimize("val_args_fit", out, y)
    assert [m.name for m in model.minimizers][-1] == "val_args_fit"


@pytest.mark.parametrize("cause", ["learning rate", "data"])
def test_a_training_that_diverges_stops_and_puts_the_weights_back(cause):
    x, t = Input("x", tw=2), Input("t", tw=1)
    y = Output("y", Fir(kernel=[[0.5], [0.5]], bias=False)(x))
    model = Modely("model", inputs=[x], outputs=[y]).minimize("fit", y, t).build()
    signal = 10 * np.sin(np.arange(100.0))
    good = DataLoader(model, source={"x": signal, "t": signal})
    bad, lr = good, 10.0
    if cause == "data":
        signal[50], lr = np.nan, 1e-4
        with pytest.warns(UserWarning, match="n/a values"):
            bad = DataLoader(model, source={"x": signal, "t": signal})
    assert model._keras_model is not None
    before = model._keras_model.get_weights()

    options: dict[str, Any] = dict(batch_size=10, optimizer="sgd", verbose=False)
    with pytest.raises(RuntimeError, match="diverged at epoch 1, .*n/a values"):
        model.train(bad, epochs=50, lr=lr, **options)
    np.testing.assert_array_equal(model._keras_model.get_weights(), before)

    losses = model.train(good, epochs=2, lr=1e-4, **options).losses["loss"]
    assert np.isfinite(losses).all()
