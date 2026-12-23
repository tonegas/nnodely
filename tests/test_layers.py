from nnodely import (
    BatchNorm,
    Clamp,
    Cross,
    DataLoader,
    Derivative,
    EquationLearner,
    Fuzzify,
    Gaussian,
    Gradient,
    IntegrateStep,
    Linear,
    LocalModel,
    Constant,
    Concatenate,
    Input,
    Interpolation,
    Modely,
    Norm,
    Output,
    Parameter,
    Range,
    Rectangular,
    Select,
    SeqConcatenate,
    SeqRange,
    SeqReverse,
    SeqSelect,
    SeqStack,
    Sum,
    TimeConcatenate,
    TimeRange,
    TimeSelect,
    Triangular,
)
from nnodely.layers.trigonometric import Sin, Cos, Tan, Asin, Acos, Atan, Atan2
from nnodely.layers.fir import Fir
from nnodely.core.layer import Layer
import keras
from nnodely.layers.activations import (
    ReLU,
    Sigmoid,
    Tanh,
    LeakyReLU,
    ELU,
    GELU,
    PReLU,
    Softmax,
    Swish,
    Softplus,
)
import numpy as np
import pytest
from conftest import to_numpy


class DoubleFeaturesImpl(keras.layers.Layer):
    def call(self, x):
        return keras.ops.concatenate([x, x], axis=-1)


class DoubleFeatures(Layer):
    """Test layer relying entirely on Layer.output_shape()."""

    def build_layer(self):
        return DoubleFeaturesImpl(name=self.name)


def test_automatic_layer_output_shape():
    x = Input("automatic_shape_input", dim=2, tw=3)
    doubled = DoubleFeatures(name="double_features")(x)

    assert doubled.dim == (4,)
    assert doubled.shape.dimensions[:2] == ((), 3)
    assert doubled.shape.seq_rank == 0

    model = Modely(
        "automatic_shape_model",
        inputs=[x],
        outputs=[Output("automatic_shape_output", doubled)],
    ).build()
    values = np.arange(6, dtype=np.float32).reshape(1, 3, 2)
    result = to_numpy(
        model({"automatic_shape_input": values})["automatic_shape_output"]
    )

    assert result.shape == (1, 3, 4)
    np.testing.assert_allclose(result[..., :2], values)
    np.testing.assert_allclose(result[..., 2:], values)


def test_time_select():
    x = Input("time_select_input", tw=5)
    selected = TimeSelect(idx=3, name="time_select")(x)
    dropped = TimeSelect(idx=3, keep_tw=False, name="time_select_dropped")(x)

    assert selected.dim == (1,)
    assert selected.shape.dimensions[:2] == ((), 1)  # the window kept, one sample
    assert dropped.shape.dimensions[:2] == ((), None)  # or dropped
    assert selected.shape.seq_rank == 0
    assert dropped.get_config() == {
        "name": "time_select_dropped",
        "idx": 3,
        "keep_tw": False,
    }

    model = Modely(
        "time_select_model",
        inputs=[x],
        outputs=[
            Output("time_select_output", selected),
            Output("time_select_dropped", dropped),
        ],
    ).build()
    values = np.arange(5, dtype=np.float32).reshape((1, 5, 1))
    result = model({"time_select_input": values})

    assert result["time_select_output"].shape == (1, 1, 1)
    np.testing.assert_allclose(
        to_numpy(result["time_select_output"]),
        np.array([[[3.0]]], dtype=np.float32),
    )
    assert result["time_select_dropped"].shape == (1, 1)
    np.testing.assert_allclose(
        to_numpy(result["time_select_dropped"]),
        np.array([[3.0]], dtype=np.float32),
    )


def test_time_range():
    x = Input("time_range_input", tw=5)
    selected = TimeRange(start=1, end=4, name="time_range")(x)

    assert selected.dim == (1,)
    assert selected.shape.dimensions[:2] == ((), 3)
    assert selected.shape.seq_rank == 0

    model = Modely(
        "time_range_model",
        inputs=[x],
        outputs=[Output("time_range_output", selected)],
    ).build()
    values = np.arange(5, dtype=np.float32).reshape((1, 5, 1))
    result = model({"time_range_input": values})

    assert result["time_range_output"].shape == (1, 3, 1)
    np.testing.assert_allclose(
        to_numpy(result["time_range_output"]),
        np.array([[[1.0], [2.0], [3.0]]], dtype=np.float32),
    )


def test_range():
    x = Input("range_input", dim=4, tw=1)
    selected = Range(start=1, end=3, axis=0, name="range")(x)

    assert selected.dim == (2,)
    assert selected.shape.dimensions[:2] == ((), 1)
    assert selected.shape.seq_rank == 0

    model = Modely(
        "range_model",
        inputs=[x],
        outputs=[Output("range_output", selected)],
    ).build()
    values = np.arange(4, dtype=np.float32).reshape((1, 1, 4))
    result = model({"range_input": values})

    assert result["range_output"].shape == (1, 1, 2)
    np.testing.assert_allclose(
        to_numpy(result["range_output"]),
        np.array([[[1.0, 2.0]]], dtype=np.float32),
    )


def test_linear_interpolation():
    x = Input("interpolation_input", tw=5)
    interpolated = Interpolation(
        x_points=[2.0, 0.0, 1.0],
        y_points=[4.0, 0.0, 1.0],
        mode="linear",
        name="linear_interpolation",
    )(x)

    assert interpolated.shape.dimensions == ((), 5, (1,))
    model = Modely(
        "linear_interpolation_model",
        inputs=[x],
        outputs=[Output("interpolated", interpolated)],
    ).build()

    values = np.array([-1.0, 0.5, 1.0, 1.5, 3.0], dtype=np.float32).reshape(1, 5, 1)
    result = to_numpy(model({"interpolation_input": values})["interpolated"])
    expected = np.array([0.0, 0.5, 1.0, 2.5, 4.0], dtype=np.float32).reshape(1, 5, 1)

    assert result.shape == values.shape
    np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)


def test_polynomial_interpolation(tmp_path):
    x = Input("polynomial_input", tw=7)
    x_points = [-2.0, -1.0, 0.0, 1.0, 2.0]
    y_points = [value**2 + 2.0 * value + 3.0 for value in x_points]
    interpolated = Interpolation(
        x_points=x_points,
        y_points=y_points,
        mode="polynomial",
        name="polynomial_interpolation",
    )(x)
    model = Modely(
        "polynomial_interpolation_model",
        inputs=[x],
        outputs=[Output("interpolated", interpolated)],
    ).build()

    values = np.array([-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0], dtype=np.float32).reshape(
        1, 7, 1
    )
    clipped = np.clip(values, x_points[0], x_points[-1])
    expected = clipped**2 + 2.0 * clipped + 3.0
    result = to_numpy(model({"polynomial_input": values})["interpolated"])
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)

    export_path = tmp_path / "polynomial_interpolation.keras"
    model.export_keras(tmp_path, "polynomial_interpolation")
    restored = Modely.import_keras(export_path)
    restored_result = to_numpy(
        restored({"polynomial_input": values})["interpolated"]  # type: ignore
    )
    np.testing.assert_allclose(restored_result, expected, rtol=1e-5, atol=1e-5)


def test_interpolation_mode_is_a_member_or_its_string():
    from nnodely import InterpolationMode

    x = Input("mode_member_x", tw=1)
    modes = [InterpolationMode.POLYNOMIAL, "polynomial", "POLYNOMIAL"]
    layers = [
        Interpolation([0.0, 1.0, 2.0], [0.0, 1.0, 4.0], mode=mode) for mode in modes
    ]
    model = Modely(
        "mode_member",
        inputs=[x],
        outputs=[
            Output(f"mode_member_{i}", layer(x)) for i, layer in enumerate(layers)
        ],
    ).build()
    result = model({"mode_member_x": np.array([[[1.5]]], dtype=np.float32)})
    for index in range(len(modes)):
        np.testing.assert_allclose(
            to_numpy(result[f"mode_member_{index}"]).item(), 2.25, rtol=1e-6
        )
    assert all(type(layer.get_config()["mode"]) is str for layer in layers)


@pytest.mark.parametrize(
    ("x_points", "y_points", "mode"),
    [
        ([0.0], [1.0], "linear"),
        ([0.0, 1.0], [1.0], "linear"),
        ([[0.0, 1.0]], [[1.0, 2.0]], "linear"),
        ([0.0, 0.0], [1.0, 2.0], "linear"),
        ([0.0, 1.0], [1.0, 2.0], "cubic"),
    ],
)
def test_interpolation_validation(x_points, y_points, mode):
    with pytest.raises(ValueError):
        Interpolation(x_points=x_points, y_points=y_points, mode=mode)


def test_trigonometric():
    # ------- Test trigonometric layers -------
    x = Input("x", dim=1, tw=4)

    sin_out = Output("out_sin", Sin()([TimeSelect(-1)(x)]))
    cos_out = Output("out_cos", Cos()([TimeRange(1, 4)(x)]))
    tan_out = Output("out_tan", Tan()([TimeSelect(-1)(x)]))
    asin_out = Output("out_asin", Asin()([x]))
    acos_out = Output("out_acos", Acos()([TimeSelect(-1)(x)]))
    atan_out = Output("out_atan", Atan()([TimeRange(2, 4)(x)]))
    model = Modely(
        "trig_model",
        inputs=[x],
        outputs=[sin_out, cos_out, tan_out, asin_out, acos_out, atan_out],
    )
    model.build()

    # ------- Model inference -------
    batch_size = 1
    max_time = 4
    dummy_input_x = (
        np.random.rand(batch_size, max_time, 1) * 2 - 1
    )  # Random values in range [-1, 1]
    result = model({"x": dummy_input_x})
    assert "out_sin" in result
    assert result["out_sin"].shape == (batch_size, 1, 1)
    np.testing.assert_allclose(
        to_numpy(result["out_sin"]),
        np.sin(dummy_input_x[:, -1:]),
        rtol=1e-5,
        atol=1e-5,
    )
    assert "out_cos" in result
    assert result["out_cos"].shape == (batch_size, 3, 1)
    np.testing.assert_allclose(
        to_numpy(result["out_cos"]),
        np.cos(dummy_input_x[:, -3:]),
        rtol=1e-5,
        atol=1e-5,
    )
    assert "out_tan" in result
    assert result["out_tan"].shape == (batch_size, 1, 1)
    np.testing.assert_allclose(
        to_numpy(result["out_tan"]),
        np.tan(dummy_input_x[:, -1:]),
        rtol=1e-5,
        atol=1e-5,
    )
    assert "out_asin" in result
    assert result["out_asin"].shape == (batch_size, 4, 1)
    np.testing.assert_allclose(
        to_numpy(result["out_asin"]),
        np.arcsin(dummy_input_x[:, -4:]),
        rtol=1e-5,
        atol=1e-5,
    )
    assert "out_acos" in result
    assert result["out_acos"].shape == (batch_size, 1, 1)
    np.testing.assert_allclose(
        to_numpy(result["out_acos"]),
        np.arccos(dummy_input_x[:, -1:]),
        rtol=1e-5,
        atol=1e-5,
    )
    assert "out_atan" in result
    assert result["out_atan"].shape == (batch_size, 2, 1)
    np.testing.assert_allclose(
        to_numpy(result["out_atan"]),
        np.arctan(dummy_input_x[:, -2:]),
        rtol=1e-5,
        atol=1e-5,
    )


def test_atan2_broadcasts_as_the_operators_do():
    # A stream without tw applies to every sample and step of the other:
    # Keras once aligned the Constant from the right, so a batch of 3 against
    # a sequence of 4 gave (3, 4, 3, 1) where (3, 4, 1, 1) was declared.
    x = Input("atan2_seq_x", seq=4, tw=1)
    w, u = Input("atan2_w", dim=2, tw=3), Input("atan2_u", dim=2)
    by_constant = Atan2([x, Constant("atan2_one", value=[1.0])])
    by_whole = Atan2([w, u])  # u without a window: one pair per sample
    assert by_constant.shape.dimensions == ((4,), 1, (1,))
    assert by_whole.shape.dimensions == ((), 3, (2,))
    model = Modely(
        "atan2_broadcast",
        inputs=[x, w, u],
        outputs=[
            Output("atan2_by_constant", by_constant),
            Output("atan2_by_whole", by_whole),
        ],
    ).build()

    rng = np.random.default_rng(0)
    xs = rng.normal(size=(3, 4, 1, 1)).astype(np.float32)
    ws = rng.normal(size=(3, 3, 2)).astype(np.float32)
    us = rng.normal(size=(3, 2)).astype(np.float32)
    result = model({"atan2_seq_x": xs, "atan2_w": ws, "atan2_u": us})
    np.testing.assert_allclose(
        to_numpy(result["atan2_by_constant"]), np.arctan2(xs, 1.0), rtol=1e-6
    )
    np.testing.assert_allclose(
        to_numpy(result["atan2_by_whole"]),
        np.arctan2(ws, us[:, None]),
        rtol=1e-6,
    )

    # Like the operators: windows of different lengths are not combined, and
    # Atan2 reads two streams.
    with pytest.raises(ValueError, match="windows of 2 and 3"):
        Atan2([w, Input("atan2_v", dim=2, tw=2)])
    with pytest.raises(ValueError, match="reads two streams"):
        Atan2([w])


def test_atan2_gives_the_angle_of_the_point_in_every_quadrant(tmp_path):
    y = Input("atan2_y", tw=1)
    x = Input("atan2_x", tw=1)
    angle = Atan2([y, x])  # applied as it is created
    called = Atan2()([y, x])
    model = Modely(
        "atan2_model",
        inputs=[y, x],
        outputs=[Output("atan2_angle", angle), Output("atan2_called", called)],
    ).build()
    assert isinstance(angle, Atan2)

    # (x, y) = (1, 1), (-1, 1), (-1, -1), (1, -1), (-1, 0), (0, 1)
    ys = np.array([1.0, 1.0, -1.0, -1.0, 0.0, 1.0], dtype=np.float32)
    xs = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 0.0], dtype=np.float32)
    data = {"atan2_y": ys.reshape(6, 1, 1), "atan2_x": xs.reshape(6, 1, 1)}
    expected = np.pi * np.array([0.25, 0.75, -0.75, -0.25, 1.0, 0.5])
    result = model(data)
    for name in ("atan2_angle", "atan2_called"):
        np.testing.assert_allclose(to_numpy(result[name]).ravel(), expected, rtol=1e-6)

    # Saved and loaded, and exported to a Keras file.
    model.save(tmp_path / "atan2")
    restored = Modely.load(tmp_path / "atan2")
    np.testing.assert_allclose(
        to_numpy(restored(data)["atan2_angle"]).ravel(), expected, rtol=1e-6
    )
    model.export_keras(tmp_path, "atan2")
    imported = Modely.import_keras(tmp_path / "atan2.keras")
    np.testing.assert_allclose(
        to_numpy(imported(data)["atan2_angle"]).ravel(),  # type: ignore
        expected,
        rtol=1e-6,
    )


def test_activations():
    # ------- Test activation layers -------
    x = Input("x", dim=1, tw=5)
    relu_out = Output("out_relu", ReLU(max_value=1.0)([TimeSelect(-1)(x)]))
    elu_out = Output("out_elu", ELU(alpha=1.0)([TimeRange(3, 5)(x)]))
    leaky_relu_out = Output(
        "out_leaky_relu", LeakyReLU(negative_slope=0.3)([TimeSelect(-1)(x)])
    )
    prelu_out = Output("out_prelu", PReLU()([TimeSelect(-1)(x)]))
    sigmoid_out = Output("out_sigmoid", Sigmoid()([x]))
    tanh_out = Output("out_tanh", Tanh()([TimeSelect(-1)(x)]))
    softmax_out = Output("out_softmax", Softmax(axis=1)([TimeRange(2, 5)(x)]))
    swish_out = Output("out_swish", Swish()([TimeSelect(-1)(x)]))
    gelu_out = Output("out_gelu", GELU()([TimeSelect(-1)(x)]))
    softplus_out = Output("out_softplus", Softplus()([TimeSelect(-1)(x)]))
    model = Modely(
        "activation_model",
        inputs=[x],
        outputs=[
            relu_out,
            elu_out,
            leaky_relu_out,
            prelu_out,
            sigmoid_out,
            tanh_out,
            softmax_out,
            swish_out,
            gelu_out,
            softplus_out,
        ],
    )
    model.build()


def test_layers():
    x = Input("x", dim=1, tw=2)
    param = Parameter("param1", dim=1)
    const = Constant("const1", value=[1.0])

    add = param + const
    mul = param * const
    sub = param - const
    div = param / const

    Fir_out = Fir(features=1)([x])
    out_add = Output("out_add", add)
    out_mul = Output("out_mul", mul)
    out_sub = Output("out_sub", sub)
    out_div = Output("out_div", div)
    out_fir = Output("out_fir", Fir_out)
    out_concat = Output("out_concat", TimeConcatenate(name="time_concat")([x, Fir_out]))
    param2 = Parameter("param2", dim=(3, 2))
    param3 = Parameter("param3", dim=(1, 2))
    param4 = Parameter("param4", dim=(1, 2))
    out_concat2 = Output(
        "out_concat2", Concatenate(name="concat", axis=0)([param2, param3])
    )
    out_concat3 = Output(
        "out_concat3", Concatenate(name="concat2", axis=1)([param3, param4])
    )
    out_concat4 = Output(
        "out_concat4", Concatenate(name="concat3", axis=0)([param2, param3, param4])
    )
    model = Modely(
        "model",
        inputs=[x],
        outputs=[
            out_add,
            out_mul,
            out_sub,
            out_div,
            out_fir,
            out_concat,
            out_concat2,
            out_concat3,
            out_concat4,
        ],
    )
    model.build()


def test_concatenate_multiple_tensors_on_multidimensional_axis():
    x = Input("concat_x", dim=(2, 2), tw=2)
    y = Input("concat_y", dim=(1, 2), tw=2)
    z = Input("concat_z", dim=(3, 2), tw=2)
    concatenated = Concatenate(axis=0, name="dim_concat")([x, y, z])
    model = Modely(
        "dim_concatenate_model",
        inputs=[x, y, z],
        outputs=[Output("result", concatenated)],
    ).build()

    x_data = np.arange(8, dtype=np.float32).reshape((1, 2, 2, 2))
    y_data = (10 + np.arange(4, dtype=np.float32)).reshape((1, 2, 1, 2))
    z_data = (20 + np.arange(12, dtype=np.float32)).reshape((1, 2, 3, 2))
    result = to_numpy(
        model({"concat_x": x_data, "concat_y": y_data, "concat_z": z_data})["result"]
    )

    assert concatenated.dim == (6, 2)
    assert concatenated.shape.dimensions[:2] == ((), 2)
    assert result.shape == (1, 2, 6, 2)
    np.testing.assert_array_equal(
        result, np.concatenate([x_data, y_data, z_data], axis=2)
    )


def test_concatenate_supports_second_and_negative_dim_axes():
    x = Input("axis_x", dim=(2, 1), tw=1)
    y = Input("axis_y", dim=(2, 2), tw=1)
    z = Input("axis_z", dim=(2, 3), tw=1)
    positive = Concatenate(axis=1)([x, y, z])
    negative = Concatenate(axis=-1)([x, y, z])
    model = Modely(
        "axis_concatenate_model",
        inputs=[x, y, z],
        outputs=[Output("positive", positive), Output("negative", negative)],
    ).build()

    x_data = np.arange(2, dtype=np.float32).reshape((1, 1, 2, 1))
    y_data = (10 + np.arange(4, dtype=np.float32)).reshape((1, 1, 2, 2))
    z_data = (20 + np.arange(6, dtype=np.float32)).reshape((1, 1, 2, 3))
    result = model({"axis_x": x_data, "axis_y": y_data, "axis_z": z_data})
    expected = np.concatenate([x_data, y_data, z_data], axis=3)

    assert positive.dim == negative.dim == (2, 6)
    np.testing.assert_array_equal(to_numpy(result["positive"]), expected)
    np.testing.assert_array_equal(to_numpy(result["negative"]), expected)


def test_time_concatenate_multiple_tensors():
    x = Input("time_x", dim=2, tw=2)
    y = Input("time_y", dim=2, tw=1)
    z = Input("time_z", dim=2, tw=3)
    concatenated = TimeConcatenate(name="time_concat")([x, y, z])
    model = Modely(
        "time_concatenate_model",
        inputs=[x, y, z],
        outputs=[Output("result", concatenated)],
    ).build()

    x_data = np.arange(4, dtype=np.float32).reshape((1, 2, 2))
    y_data = (10 + np.arange(2, dtype=np.float32)).reshape((1, 1, 2))
    z_data = (20 + np.arange(6, dtype=np.float32)).reshape((1, 3, 2))
    result = to_numpy(
        model({"time_x": x_data, "time_y": y_data, "time_z": z_data})["result"]
    )

    assert concatenated.dim == (2,)
    assert concatenated.shape.dimensions[:2] == ((), 6)
    assert result.shape == (1, 6, 2)
    np.testing.assert_array_equal(
        result, np.concatenate([x_data, y_data, z_data], axis=1)
    )


def test_concatenate_rejects_incompatible_shapes():
    x = Input("invalid_concat_x", dim=(2, 2), tw=1)
    y = Input("invalid_concat_y", dim=(1, 3), tw=1)

    with pytest.raises(ValueError, match="matching dimensions"):
        Concatenate(axis=0)([x, y])

    with pytest.raises(ValueError, match="same sequence and dim"):
        TimeConcatenate()([x, y])

    with pytest.raises(ValueError, match="at least two inputs"):
        Concatenate()([x])


def test_fir_simple():
    input1 = Input("in1", tw=1)
    rel1 = Fir(features=1)([input1])
    fun = Output("out", rel1)

    test = Modely(name="test_model", inputs=[input1], outputs=[fun])
    test.build()


def test_double_fir_simple():
    input1 = Input("in1", tw=5)
    rel1 = Fir(features=1)([input1])
    rel2 = Fir(features=1)([TimeSelect(-1)(input1)])
    fun = Output("out", rel1 + rel2)

    test = Modely(name="test_model", inputs=[input1], outputs=[fun])
    test.build()


def test_fir_tw():
    input1 = Input("in1", tw=5)
    input2 = Input("in2", tw=(2, 2))
    rel1 = Fir(features=1)([input1])
    rel2 = Fir(features=1)([TimeSelect(-1)(input1)])
    rel3 = Fir(features=1)([TimeSelect(-3)(input2)])
    rel4 = Fir(features=1)([input2])
    fun = Output("out", rel1 + rel2 + rel3 + rel4)

    test = Modely(name="test_model", inputs=[input1, input2], outputs=[fun])
    test.build()


def test_fir_tw2():
    input1 = Input("in1", tw=(5, 3))
    rel3 = Fir(features=1)([TimeRange(0, 5)(input1)])
    rel4 = Fir(features=1)([TimeRange(3, 7)(input1)])
    rel5 = Fir(features=1)([TimeRange(2, 8)(input1)])
    rel6 = Fir(features=1)([TimeRange(2, 5)(input1)])
    rel7 = Fir(features=1)([TimeRange(2, 5)(input1)])
    fun = Output("out", rel3 + rel4 + rel5 + rel6 + rel7)

    test = Modely(name="test_model", inputs=[input1], outputs=[fun])
    test.build()


def test_fir_tw3():
    input1 = Input("in1", tw=(5, 3))
    rel3 = Fir(features=1)([TimeRange(0, 5)(input1)])
    rel4 = Fir(features=1)([TimeRange(4, 8)(input1)])
    rel5 = Fir(features=1)([TimeRange(1, 6)(input1)])
    fun = Output("out", rel3 + rel4 + rel5)

    test = Modely(name="test_model", inputs=[input1], outputs=[fun])
    test.build()


def test_batchnorm_inference_and_training():
    x = Input("batchnorm_input", dim=2, tw=3)
    normalized = BatchNorm(name="batchnorm")([x])

    assert normalized.dim == (2,)
    assert normalized.shape.dimensions[:2] == ((), 3)
    assert normalized.shape.seq_rank == 0

    model = Modely(
        "batchnorm_model",
        inputs=[x],
        outputs=[Output("out_batchnorm", normalized)],
    ).build()
    assert model._keras_model is not None
    values = np.random.rand(4, 3, 2).astype(np.float32) * 10.0

    # Untrained moving statistics (mean 0, variance 1) leave the input untouched.
    inference = to_numpy(
        model._keras_model({"batchnorm_input": values}, training=False)["out_batchnorm"]
    )
    assert inference.shape == (4, 3, 2)
    np.testing.assert_allclose(inference, values, rtol=1e-3, atol=1e-3)

    # In training mode each feature is normalized over the batch and tw axes.
    training = to_numpy(
        model._keras_model({"batchnorm_input": values}, training=True)["out_batchnorm"]
    )
    np.testing.assert_allclose(training.mean(axis=(0, 1)), np.zeros(2), atol=1e-5)
    np.testing.assert_allclose(training.std(axis=(0, 1)), np.ones(2), atol=1e-3)


def test_batchnorm_axis_and_moving_statistics():
    x = Input("batchnorm_axis_input", dim=2, tw=3)
    normalized = BatchNorm(axis=1, name="batchnorm_axis")([x])
    model = Modely(
        "batchnorm_axis_model",
        inputs=[x],
        outputs=[Output("out_batchnorm_axis", normalized)],
    ).build()
    assert model._keras_model is not None
    values = np.random.rand(4, 3, 2).astype(np.float32) * 10.0
    result = to_numpy(
        model._keras_model({"batchnorm_axis_input": values}, training=True)[
            "out_batchnorm_axis"
        ]
    )

    # Normalizing on the tw axis gives one statistic per time step instead.
    np.testing.assert_allclose(result.mean(axis=(0, 2)), np.zeros(3), atol=1e-5)

    moving_mean = to_numpy(normalized._layer.moving_mean)
    assert moving_mean.shape == (3,)
    assert np.any(moving_mean != 0.0)


# ---------------------------------------------------------------------------
# Linear takes the arguments it declares, and keeps them
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argument",
    [{"output_dimension": 4}, {"dim": 4}],
    ids=["misspelled", "shape_of_the_node"],
)
def test_linear_rejects_an_argument_it_does_not_declare(argument):
    # Once kept aside and ignored: output_dimension built one output, and dim
    # set the shape of the node rather than the size of the projection.
    with pytest.raises(TypeError, match=next(iter(argument))):
        Linear(**argument)


def test_a_frozen_linear_stays_frozen_through_a_keras_file(tmp_path):
    x = Input("frozen_x", dim=2, tw=1)
    model = Modely(
        "frozen",
        inputs=[x],
        outputs=[Output("frozen_out", Linear(features=3, name="frozen_linear")(x))],
    ).build()
    assert model._keras_inference_model is not None
    model._keras_inference_model.get_layer("frozen_linear").trainable = False

    model.export_keras(tmp_path, "frozen")
    restored = Modely.import_keras(tmp_path / "frozen.keras")

    assert restored.get_layer("frozen_linear").trainable is False  # type: ignore


def test_linear_initializers_are_saved_with_the_architecture(tmp_path):
    x = Input("initialized_x", dim=2, tw=1)
    linear = Linear(features=3, kernel="ones", bias="zeros", name="initialized_linear")(
        x
    )
    model = Modely(
        "initialized", inputs=[x], outputs=[Output("initialized_out", linear)]
    ).build()

    model.save(tmp_path / "initialized", weights=False)
    restored = {
        node.name: node for node in Modely.load(tmp_path / "initialized")._order
    }
    restored_linear = restored["initialized_linear"]

    assert isinstance(restored_linear, Linear)
    np.testing.assert_allclose(
        to_numpy(restored_linear.weights["kernel"].param), np.ones((2, 3))
    )
    np.testing.assert_allclose(
        to_numpy(restored_linear.weights["bias"].param), np.zeros(3)
    )


def test_linear_takes_its_kernel_and_bias_from_parameters():
    x = Input("linear_param_x", dim=3, tw=2)
    w = Parameter("linear_param_w", value=[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    b = Parameter("linear_param_b", value=[0.5, -1.0])
    linear = Linear(features=2, kernel=w, bias=b)([x])
    unbiased = Linear(features=2, kernel=w, bias=False)([x])
    model = Modely(
        "linear_param_model",
        inputs=[x],
        outputs=[
            Output("linear_param_out", linear),
            Output("linear_param_unbiased", unbiased),
        ],
    ).build()

    # The Parameters are predecessors of the Linear, and the only weights.
    assert linear._preds[1] is w and linear._preds[2] is b
    assert (
        linear.weights["kernel"].param is w.param
        and linear.weights["bias"].param is b.param
    )
    assert "bias" not in unbiased.weights
    assert model._keras_model is not None
    assert {id(weight) for weight in model._keras_model.trainable_weights} == {
        id(w.param),
        id(b.param),
    }

    values = np.array([[[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]], dtype=np.float32)
    result = model({"linear_param_x": values})
    # Each sample [a, b, c] -> [a + c, b + c], plus the bias.
    np.testing.assert_allclose(
        to_numpy(result["linear_param_unbiased"]), [[[6.0, 8.0], [8.0, 10.0]]]
    )
    np.testing.assert_allclose(
        to_numpy(result["linear_param_out"]), [[[6.5, 7.0], [8.5, 9.0]]]
    )


def test_linear_rejects_parameters_of_the_wrong_shape():
    x = Input("linear_bad_x", dim=3, tw=1)
    with pytest.raises(
        ValueError, match=r"kernel is a weight of Shape\(S=\(\), T=None, D=\(3, 2\)\)"
    ):
        Linear(features=2, kernel=Parameter("linear_bad_w", dim=(2, 3)))([x])
    with pytest.raises(
        ValueError, match=r"bias is a weight of Shape\(S=\(\), T=None, D=\(2,\)\)"
    ):
        Linear(features=2, bias=Parameter("linear_bad_b", dim=3))([x])


def test_linear_with_parameters_round_trips_through_save_and_keras(tmp_path):
    x = Input("linear_kept_x", dim=2, tw=1)
    w = Parameter("linear_kept_w", dim=(2, 3))
    linear = Linear(features=3, kernel=w, bias="ones", name="linear_kept")([x])
    model = Modely(
        "linear_kept", inputs=[x], outputs=[Output("linear_kept_out", linear)]
    ).build()
    values = np.random.default_rng(11).normal(size=(2, 1, 2)).astype(np.float32)
    before = to_numpy(model({"linear_kept_x": values})["linear_kept_out"])

    model.save(tmp_path / "linear_kept")
    restored = Modely.load(tmp_path / "linear_kept")
    restored_linear = {node.name: node for node in restored._order}["linear_kept"]
    assert isinstance(restored_linear, Linear)
    assert [pred.name for pred in restored_linear._preds[1:]] == [
        "linear_kept_w",
        "linear_kept_bias",
    ]
    np.testing.assert_allclose(
        to_numpy(restored({"linear_kept_x": values})["linear_kept_out"]),
        before,
        rtol=1e-5,
        atol=1e-5,
    )

    model.export_keras(tmp_path, "linear_kept")
    imported = Modely.import_keras(tmp_path / "linear_kept.keras")
    np.testing.assert_allclose(
        to_numpy(imported({"linear_kept_x": values})["linear_kept_out"]),  # type: ignore
        before,
        rtol=1e-5,
        atol=1e-5,
    )


# ---------------------------------------------------------------------------
# Linear on a multi-dimensional input: the whole dim, or one axis of it
# ---------------------------------------------------------------------------


def _linear_values(shape, seed):
    return np.random.default_rng(seed).normal(size=shape).astype(np.float32)


def test_linear_projects_the_whole_dim_by_default():
    # (batch, seq, tw, 2, 3) -> (batch, seq, tw, features): every one
    # of the 6 features of a sample feeds every output.
    x = Input("lin_dim_x", dim=(2, 3), seq=2, tw=4)
    summed = Linear(features=2, kernel="ones", bias=False, name="lin_dim_sum")(x)
    drawn = Linear(features=2, name="lin_dim_drawn")(x)
    model = Modely(
        "lin_dim_model",
        inputs=[x],
        outputs=[Output("lin_dim_sum", summed), Output("lin_dim_drawn", drawn)],
    ).build()
    assert summed.shape.dimensions == ((2,), 4, (2,))
    assert (
        drawn.weights["kernel"].param is not None
        and drawn.weights["bias"].param is not None
    )
    assert tuple(drawn.weights["kernel"].param.shape) == (2, 3, 2)
    assert tuple(drawn.weights["bias"].param.shape) == (2,)

    values = _linear_values((5, 2, 4, 2, 3), seed=12)
    result = model({"lin_dim_x": values})

    # With a kernel of ones, both outputs are the sum of the 6 features.
    total = values.sum(axis=(3, 4))
    np.testing.assert_allclose(
        to_numpy(result["lin_dim_sum"]), np.stack([total, total], axis=-1), rtol=1e-5
    )
    expected = np.einsum(
        "bstij,ijo->bsto", values, to_numpy(drawn.weights["kernel"].param)
    ) + to_numpy(drawn.weights["bias"].param).reshape(1, 1, 1, 2)
    np.testing.assert_allclose(
        to_numpy(result["lin_dim_drawn"]), expected, rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize(
    "axis, shared_kernel, kernel_shape, bias_shape, out_dim, subscripts, bias_terms",
    [
        # A matrix and a bias per position of the other axis, as the
        # elements of a Fir: the default.
        (0, False, (3, 2, 2), (3, 2), (2, 3), "bstij,jio->bstoj", "jo->oj"),
        (1, False, (2, 3, 2), (2, 2), (2, 2), "bstij,ijo->bstio", "io->io"),
        (-1, False, (2, 3, 2), (2, 2), (2, 2), "bstij,ijo->bstio", "io->io"),
        # One matrix and one bias for every position.
        (0, True, (2, 2), (2,), (2, 3), "bstij,io->bstoj", "o->o"),
        (1, True, (3, 2), (2,), (2, 2), "bstij,jo->bstio", "o->o"),
    ],
)
def test_linear_with_an_axis_projects_that_axis_alone(
    tmp_path,
    axis,
    shared_kernel,
    kernel_shape,
    bias_shape,
    out_dim,
    subscripts,
    bias_terms,
):
    # features takes the place of the axis.
    x = Input("lin_axis_x", dim=(2, 3), seq=2, tw=4)
    linear = Linear(
        features=2, axis=axis, shared_kernel=shared_kernel, name="lin_axis"
    )(x)
    model = Modely(
        "lin_axis_model", inputs=[x], outputs=[Output("lin_axis_out", linear)]
    ).build()
    assert linear.shape.dimensions == ((2,), 4, out_dim)
    assert (
        linear.weights["kernel"].param is not None
        and linear.weights["bias"].param is not None
    )
    assert tuple(linear.weights["kernel"].param.shape) == kernel_shape
    assert tuple(linear.weights["bias"].param.shape) == bias_shape

    values = _linear_values((5, 2, 4, 2, 3), seed=13)
    result = to_numpy(model({"lin_axis_x": values})["lin_axis_out"])
    bias = np.einsum(bias_terms, to_numpy(linear.weights["bias"].param))
    if shared_kernel:  # one bias per output, along the axis
        bias = bias.reshape([2 if index == axis % 2 else 1 for index in range(2)])
    expected = np.einsum(
        subscripts, values, to_numpy(linear.weights["kernel"].param)
    ) + bias.reshape(1, 1, 1, *bias.shape)
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)

    # The axis and the sharing are the architecture: saved and loaded with it.
    model.save(tmp_path / "lin_axis")
    restored = Modely.load(tmp_path / "lin_axis")
    np.testing.assert_allclose(
        to_numpy(restored({"lin_axis_x": values})["lin_axis_out"]),
        result,
        rtol=1e-5,
        atol=1e-5,
    )


def test_linear_shared_kernel_needs_an_axis():
    with pytest.raises(ValueError, match="needs an axis"):
        Linear(features=2, shared_kernel=True)


def test_linear_rejects_an_axis_its_input_does_not_have():
    x = Input("lin_bad_axis_x", dim=(2, 3), tw=1)
    for axis in (2, -3):
        with pytest.raises(ValueError, match=f"axis {axis} is not an axis"):
            Linear(features=2, axis=axis)(x)


def test_linear_draws_a_whole_dim_kernel_as_one_matrix():
    # fan_out of the (50, 2, 1) kernel is the 1 output, a bound of sqrt(3).
    # Read as a (2, 1) kernel of a 50-wide convolution, Keras would count
    # 50 outputs instead, a bound of about 0.24.
    x = Input("lin_draw_x", dim=(50, 2), tw=1)
    linear = Linear(
        features=1,
        kernel=keras.initializers.VarianceScaling(
            mode="fan_out", distribution="uniform"
        ),
        bias=False,
    )(x)
    Modely("lin_draw", inputs=[x], outputs=[Output("lin_draw_out", linear)]).build()

    kernel = np.abs(to_numpy(linear.weights["kernel"].param))
    assert kernel.max() <= np.sqrt(3.0)
    assert kernel.max() > 0.5


# ---------------------------------------------------------------------------
# Select only takes an index its dim axis has
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dim, axis, idx",
    [(3, 0, 3), (3, 0, 5), (3, 0, -4), ((4, 3), 1, 3), ((4, 3), 1, -4)],
    ids=["one_past", "far_past", "one_before", "second_axis", "second_axis_negative"],
)
def test_select_rejects_an_index_out_of_its_dim_axis(dim, axis, idx):
    # Once accepted: the stream came out with an empty dim axis.
    x = Input("select_bounds_x", dim=dim, tw=1)
    with pytest.raises(ValueError, match=f"idx {idx} out of bounds"):
        Select(idx=idx, axis=axis)([x])


def test_select_takes_every_index_of_its_dim_axis():
    x = Input("select_every_x", dim=3, tw=1)
    outputs = [
        Output(f"select_{index + 3}", Select(idx=index)([x])) for index in range(-3, 3)
    ]
    model = Modely("select_every", inputs=[x], outputs=outputs).build()

    result = model({"select_every_x": np.array([[[1.0, 2.0, 3.0]]], dtype=np.float32)})

    picked = [
        float(to_numpy(result[f"select_{index + 3}"]).ravel()[0])
        for index in range(-3, 3)
    ]
    assert picked == [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]


# ---------------------------------------------------------------------------
# Softmax normalizes the whole sample by default
# ---------------------------------------------------------------------------


def test_softmax_normalizes_every_value_of_each_sample():
    # Once over the last tensor axis only: on x that is the tw axis,
    # one value long, so every output was 1.
    x = Input("softmax_whole_x", dim=3, tw=1)
    y = Input("softmax_whole_y", dim=2, seq=2, tw=3)
    model = Modely(
        "softmax_whole",
        inputs=[x, y],
        outputs=[
            Output("softmax_dim", Softmax()([x])),
            Output("softmax_all", Softmax()([y])),
        ],
    ).build()
    rng = np.random.default_rng(0)
    x_values = rng.normal(size=(2, 1, 3)).astype(np.float32)
    y_values = rng.normal(size=(2, 2, 3, 2)).astype(np.float32)

    result = model({"softmax_whole_x": x_values, "softmax_whole_y": y_values})

    for name, values in (("softmax_dim", x_values), ("softmax_all", y_values)):
        flat = values.reshape(len(values), -1)
        expected = np.exp(flat) / np.exp(flat).sum(axis=1, keepdims=True)
        np.testing.assert_allclose(
            to_numpy(result[name]).reshape(len(values), -1), expected, rtol=1e-5
        )


# ---------------------------------------------------------------------------
# Fir filters the tw axis of every element alone, one sequence step at a time
# ---------------------------------------------------------------------------


def _fir_weights(fir, kernel_shape, bias_shape):
    kernel = np.arange(np.prod(kernel_shape), dtype=np.float32)
    kernel = kernel.reshape(kernel_shape) / 10.0
    fir.weights["kernel"].assign(kernel)
    fir.weights["bias"].assign(np.full(bias_shape, 0.5, dtype=np.float32))
    return kernel


def _fir_expected(values, kernel, bias=0.5):
    """``values [batch, tw, *dim]`` filtered by ``kernel [tw, *dim, out]``
    (or ``[tw, out]``, shared), as ``[batch, *dim, out]``."""
    dim = values.shape[2:]
    if kernel.ndim == 2:
        kernel = kernel.reshape(kernel.shape[0], *(1,) * len(dim), kernel.shape[1])
    kernel = np.broadcast_to(kernel, (values.shape[1], *dim, kernel.shape[-1]))
    return np.einsum("bt...,t...o->b...o", values, kernel) + bias


@pytest.mark.extended
@pytest.mark.parametrize(
    "dim, features, expected",
    [
        ((1,), 1, (1,)),
        ((1,), 4, (4,)),
        ((2,), 1, (2,)),
        ((2,), 3, (2, 3)),
        ((2, 3), 1, (2, 3)),
        ((2, 3), 4, (2, 3, 4)),
    ],
)
@pytest.mark.parametrize("shared_kernel", [False, True])
def test_fir_adds_a_channel_axis_after_the_dim(dim, features, expected, shared_kernel):
    x = Input("fir_dim_x", dim=dim, tw=3)
    fir = Fir(features=features, shared_kernel=shared_kernel)([x])
    model = Modely("fir_dim_model", inputs=[x], outputs=[Output("fir_dim_out", fir)])
    model.build()
    assert fir.shape.dimensions == ((), 1, expected)

    values = np.ones((2, 3, *dim), dtype=np.float32)
    result = to_numpy(model({"fir_dim_x": values})["fir_dim_out"])
    assert result.shape == (2, 1, *expected)


def test_fir_filters_every_element_with_its_own_kernel():
    x = Input("fir_own_x", dim=(2, 3), tw=5)
    fir = Fir(features=4, name="fir_own")([x])
    model = Modely("fir_own_model", inputs=[x], outputs=[Output("fir_own_out", fir)])
    model.build()
    assert (
        fir.weights["kernel"].param is not None
        and fir.weights["bias"].param is not None
    )
    assert tuple(fir.weights["kernel"].param.shape) == (5, 2, 3, 4)
    assert tuple(fir.weights["bias"].param.shape) == (2, 3, 4)

    kernel = _fir_weights(fir, (5, 2, 3, 4), (2, 3, 4))
    values = np.random.default_rng(3).normal(size=(2, 5, 2, 3)).astype(np.float32)
    result = to_numpy(model({"fir_own_x": values})["fir_own_out"])

    assert result.shape == (2, 1, 2, 3, 4)
    np.testing.assert_allclose(
        result[:, 0], _fir_expected(values, kernel), rtol=1e-5, atol=1e-5
    )
    # Elements are never mixed: element (0, 0) depends on its own window only.
    changed = values.copy()
    changed[:, :, 1, 2] += 1.0
    changed_result = to_numpy(model({"fir_own_x": changed})["fir_own_out"])
    np.testing.assert_allclose(changed_result[:, :, 0, 0], result[:, :, 0, 0])


def test_fir_with_a_shared_kernel_filters_every_element_alike():
    x = Input("fir_shared_x", dim=(2, 3), tw=5)
    fir = Fir(features=4, shared_kernel=True, name="fir_shared")([x])
    model = Modely(
        "fir_shared_model", inputs=[x], outputs=[Output("fir_shared_out", fir)]
    )
    model.build()
    assert (
        fir.weights["kernel"].param is not None
        and fir.weights["bias"].param is not None
    )
    assert tuple(fir.weights["kernel"].param.shape) == (5, 4)
    assert tuple(fir.weights["bias"].param.shape) == (4,)

    kernel = _fir_weights(fir, (5, 4), (4,))
    values = np.random.default_rng(4).normal(size=(2, 5, 2, 3)).astype(np.float32)
    result = to_numpy(model({"fir_shared_x": values})["fir_shared_out"])

    assert result.shape == (2, 1, 2, 3, 4)
    np.testing.assert_allclose(
        result[:, 0], _fir_expected(values, kernel), rtol=1e-5, atol=1e-5
    )


def test_fir_with_one_channel_keeps_the_dim():
    x = Input("fir_one_x", dim=(2, 3), tw=4)
    fir = Fir(features=1, name="fir_one")([x])
    model = Modely("fir_one_model", inputs=[x], outputs=[Output("fir_one_out", fir)])
    model.build()

    kernel = _fir_weights(fir, (4, 2, 3, 1), (2, 3, 1))
    values = np.random.default_rng(5).normal(size=(2, 4, 2, 3)).astype(np.float32)
    result = to_numpy(model({"fir_one_x": values})["fir_one_out"])

    assert result.shape == (2, 1, 2, 3)
    np.testing.assert_allclose(
        result[:, 0], _fir_expected(values, kernel)[..., 0], rtol=1e-5, atol=1e-5
    )


def test_fir_keeps_the_sequence_axes():
    # Once flattened into the projection: every output mixed every step of
    # the sequence, and the seq axis was gone from the result.
    x = Input("fir_seq_x", dim=2, seq=4, tw=3)
    fir = Fir(features=3, name="fir_seq")([x])
    model = Modely("fir_seq_model", inputs=[x], outputs=[Output("fir_seq_out", fir)])
    model.build()
    assert fir.shape.dimensions == ((4,), 1, (2, 3))

    kernel = _fir_weights(fir, (3, 2, 3), (2, 3))
    values = np.random.default_rng(1).normal(size=(2, 4, 3, 2)).astype(np.float32)
    result = to_numpy(model({"fir_seq_x": values})["fir_seq_out"])

    assert result.shape == (2, 4, 1, 2, 3)
    for step in range(4):
        np.testing.assert_allclose(
            result[:, step, 0],
            _fir_expected(values[:, step], kernel),
            rtol=1e-5,
            atol=1e-5,
        )


def test_fir_without_sequence_axes_filters_the_whole_window():
    x = Input("fir_plain_x", tw=3)
    fir = Fir(features=3, name="fir_plain")([x])
    model = Modely(
        "fir_plain_model", inputs=[x], outputs=[Output("fir_plain_out", fir)]
    )
    model.build()

    kernel = _fir_weights(fir, (3, 3), (3,))
    values = np.random.default_rng(2).normal(size=(2, 3, 1)).astype(np.float32)
    result = to_numpy(model({"fir_plain_x": values})["fir_plain_out"])

    assert result.shape == (2, 1, 3)
    np.testing.assert_allclose(
        result[:, 0], values.reshape(2, -1) @ kernel + 0.5, rtol=1e-5
    )


@pytest.mark.parametrize(
    "dim, features, expected",
    [((1,), 2, (2,)), ((2, 3), 2, (2, 3, 2)), ((2, 3), 1, (2, 3))],
)
def test_fir_follows_a_dynamic_sequence_length(dim, features, expected):
    x = Input("fir_dynamic_x", dim=dim, seq=-1, tw=2)
    fir = Fir(features=features, name="fir_dynamic")([x])
    model = Modely(
        "fir_dynamic_model", inputs=[x], outputs=[Output("fir_dynamic_out", fir)]
    )
    model.build()

    for length in (3, 5):
        values = np.ones((1, length, 2, *dim), dtype=np.float32)
        result = to_numpy(model({"fir_dynamic_x": values})["fir_dynamic_out"])
        assert result.shape == (1, length, 1, *expected)


def test_fir_shared_kernel_is_saved_with_the_architecture(tmp_path):
    x = Input("fir_saved_x", dim=(2, 3), tw=3)
    fir = Fir(features=4, shared_kernel=True, name="fir_saved")([x])
    model = Modely(
        "fir_saved", inputs=[x], outputs=[Output("fir_saved_out", fir)]
    ).build()
    values = np.random.default_rng(6).normal(size=(2, 3, 2, 3)).astype(np.float32)
    before = to_numpy(model({"fir_saved_x": values})["fir_saved_out"])

    model.save(tmp_path / "fir_saved")
    restored = Modely.load(tmp_path / "fir_saved")
    restored_fir = {node.name: node for node in restored._order}["fir_saved"]

    assert isinstance(restored_fir, Fir) and restored_fir._shared_kernel
    assert restored_fir.weights["kernel"].param is not None
    assert tuple(restored_fir.weights["kernel"].param.shape) == (3, 4)
    np.testing.assert_allclose(
        to_numpy(restored({"fir_saved_x": values})["fir_saved_out"]),
        before,
        rtol=1e-5,
        atol=1e-5,
    )


def test_fir_draws_the_filter_of_each_element_alone():
    # Glorot takes its fans from the (tw, features) filter of one
    # element: 4 + 2 here, a bound of 1. Drawn as one (10, 10, 4, 2) tensor,
    # the fans would count the 100 elements too, a bound of about 0.14.
    x = Input("fir_draw_x", dim=(10, 10), tw=4)
    fir = Fir(features=2, name="fir_draw")([x])
    Modely("fir_draw", inputs=[x], outputs=[Output("fir_draw_out", fir)]).build()

    kernel = to_numpy(fir.weights["kernel"].param)
    assert np.abs(kernel).max() <= 1.0
    assert np.abs(kernel).max() > 0.5
    assert not np.allclose(kernel[0, 0], kernel[0, 1])
    np.testing.assert_allclose(
        to_numpy(fir.weights["bias"].param), np.zeros((10, 10, 2))
    )


def test_fir_initializers_are_saved_with_the_architecture(tmp_path):
    x = Input("fir_init_x", dim=2, tw=4)
    fir = Fir(
        features=3,
        kernel="ones",
        bias=keras.initializers.Constant(0.5),
        name="fir_init",
    )([x])
    model = Modely(
        "fir_init", inputs=[x], outputs=[Output("fir_init_out", fir)]
    ).build()
    np.testing.assert_allclose(
        to_numpy(fir.weights["kernel"].param), np.ones((4, 2, 3))
    )
    np.testing.assert_allclose(
        to_numpy(fir.weights["bias"].param), np.full((2, 3), 0.5)
    )

    model.save(tmp_path / "fir_init", weights=False)
    restored = {node.name: node for node in Modely.load(tmp_path / "fir_init")._order}
    restored_fir = restored["fir_init"]

    assert isinstance(restored_fir, Fir)
    np.testing.assert_allclose(
        to_numpy(restored_fir.weights["kernel"].param), np.ones((4, 2, 3))
    )
    np.testing.assert_allclose(
        to_numpy(restored_fir.weights["bias"].param), np.full((2, 3), 0.5)
    )


# ---------------------------------------------------------------------------
# Fir with its kernel and bias given as Parameters
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shared_kernel, kernel_dim, bias_dim",
    [(False, (3, 4), (3, 4)), (True, (4,), (4,))],
)
def test_fir_takes_its_kernel_and_bias_from_parameters(
    shared_kernel, kernel_dim, bias_dim
):
    x = Input("fir_param_x", dim=3, tw=3)
    w = Parameter("fir_param_w", tw=3, dim=kernel_dim)
    b = Parameter("fir_param_b", dim=bias_dim)
    fir = Fir(features=4, kernel=w, bias=b, shared_kernel=shared_kernel)([x])
    model = Modely(
        "fir_param_model", inputs=[x], outputs=[Output("fir_param_out", fir)]
    ).build()

    # The Parameters are predecessors of the Fir, and the only weights.
    assert fir._preds[1] is w and fir._preds[2] is b
    assert (
        fir.weights["kernel"].param is w.param and fir.weights["bias"].param is b.param
    )
    assert model._keras_model is not None
    assert {id(weight) for weight in model._keras_model.trainable_weights} == {
        id(w.param),
        id(b.param),
    }

    # Assigning the Parameters sets the filter.
    kernel = np.arange(3 * np.prod(kernel_dim), dtype=np.float32)
    kernel = kernel.reshape(3, *kernel_dim)
    assert w.value is not None and b.value is not None
    w.assign(kernel.reshape(w.value.shape) / 10.0)
    b.assign(np.full(b.value.shape, 0.5, dtype=np.float32))
    values = np.random.default_rng(8).normal(size=(2, 3, 3)).astype(np.float32)
    result = to_numpy(model({"fir_param_x": values})["fir_param_out"])

    assert result.shape == (2, 1, 3, 4)
    np.testing.assert_allclose(
        result[:, 0], _fir_expected(values, kernel / 10.0), rtol=1e-5, atol=1e-5
    )


def test_fir_takes_a_parameter_whose_shape_differs_only_by_axes_of_size_one():
    x = Input("fir_ones_x", tw=3)
    # (tw, out), where the kernel is (tw, 1, out): the same, axes of size 1 aside.
    w = Parameter("fir_ones_w", value=[[1.0, 0.0], [0.0, 0.0], [0.0, 2.0]], tw=3)
    fir = Fir(features=2, kernel=w, bias=False)([x])
    model = Modely(
        "fir_ones_model", inputs=[x], outputs=[Output("fir_ones_out", fir)]
    ).build()
    assert "bias" not in fir.weights

    values = np.array([[[1.0], [2.0], [3.0]]], dtype=np.float32)
    result = to_numpy(model({"fir_ones_x": values})["fir_ones_out"])
    # Channel 0 reads the oldest sample, channel 1 twice the newest.
    np.testing.assert_allclose(result.ravel(), [1.0, 6.0], rtol=1e-5)


def test_firs_given_one_parameter_share_its_weight(tmp_path):
    x = Input("fir_twin_x", tw=3)
    y = Input("fir_twin_y", tw=3)
    w = Parameter("fir_twin_w", value=np.ones(3), tw=3)
    first = Fir(features=1, kernel=w, bias=False)([x])
    second = Fir(features=1, kernel=w, bias=False)([y])
    model = Modely(
        "fir_twin_model",
        inputs=[x, y],
        outputs=[Output("fir_twin_first", first), Output("fir_twin_second", second)],
    ).build()
    data = {
        "fir_twin_x": np.array([[[1.0], [2.0], [3.0]]], dtype=np.float32),
        "fir_twin_y": np.array([[[10.0], [20.0], [30.0]]], dtype=np.float32),
    }

    # One variable, held by the Parameter, behind both Firs.
    assert (
        first.weights["kernel"].param is w.param
        and second.weights["kernel"].param is w.param
    )
    assert (
        model._keras_model is not None
        and len(model._keras_model.trainable_weights) == 1
    )

    # Changed through one Fir, the kernel changes for the other as well.
    first.weights["kernel"].assign(np.array([0.0, 0.0, 2.0], dtype=np.float32))
    result = model(data)
    np.testing.assert_allclose(to_numpy(result["fir_twin_first"]).ravel(), [6.0])
    np.testing.assert_allclose(to_numpy(result["fir_twin_second"]).ravel(), [60.0])

    # Still one weight once saved and loaded.
    model.save(tmp_path / "fir_twin")
    restored = Modely.load(tmp_path / "fir_twin")
    assert restored._keras_model is not None
    assert len(restored._keras_model.trainable_weights) == 1
    restored_result = restored(data)
    for name in ("fir_twin_first", "fir_twin_second"):
        np.testing.assert_allclose(
            to_numpy(restored_result[name]), to_numpy(result[name])
        )


def test_fir_rejects_parameters_it_cannot_use():
    x = Input("fir_bad_x", dim=3, tw=3)
    # (tw, out) is the kernel shared by every element, not one per element.
    with pytest.raises(
        ValueError, match=r"kernel is a weight of Shape\(S=\(\), T=3, D=\(3, 4\)\)"
    ):
        Fir(features=4, kernel=Parameter("fir_bad_w", tw=3, dim=(4,)))([x])
    with pytest.raises(
        ValueError, match=r"bias is a weight of Shape\(S=\(\), T=None, D=\(3, 4\)\)"
    ):
        Fir(features=4, bias=Parameter("fir_bad_b", dim=(4,)))([x])


@pytest.mark.slow
def test_fir_trains_the_parameters_it_is_given():
    x = Input("fir_train_x", tw=3)
    w = Parameter("fir_train_w", value=np.zeros(3), tw=3)
    b = Parameter("fir_train_b", value=[0.0])
    fir = Fir(features=1, kernel=w, bias=b)([x])
    model = Modely(
        "fir_train_model", inputs=[x], outputs=[Output("fir_train_out", fir)]
    )
    model.minimize("fit", fir, Input("fir_train_y", tw=1))
    model.build()

    signal = np.random.default_rng(9).normal(size=100).astype(np.float32)
    data = DataLoader(model, source={"fir_train_x": signal, "fir_train_y": signal})
    model.train(data, epochs=1, batch_size=16, lr=1e-2, verbose=False)

    assert not np.allclose(to_numpy(w.param), 0.0)
    assert not np.allclose(to_numpy(b.param), 0.0)


@pytest.mark.extended
@pytest.mark.parametrize("given", [("kernel",), ("bias",), ("kernel", "bias")])
def test_fir_with_parameters_round_trips_through_save_and_keras(tmp_path, given):
    x = Input("fir_kept_x", dim=2, tw=3)
    w = Parameter("fir_kept_w", tw=3, dim=(2, 4)) if "kernel" in given else None
    b = Parameter("fir_kept_b", dim=(2, 4)) if "bias" in given else None
    fir = Fir(
        features=4,
        kernel="glorot_uniform" if w is None else w,
        bias=True if b is None else b,
        name="fir_kept",
    )([x])
    model = Modely(
        "fir_kept", inputs=[x], outputs=[Output("fir_kept_out", fir)]
    ).build()
    values = np.random.default_rng(10).normal(size=(2, 3, 2)).astype(np.float32)
    before = to_numpy(model({"fir_kept_x": values})["fir_kept_out"])

    model.save(tmp_path / "fir_kept")
    restored = Modely.load(tmp_path / "fir_kept")
    restored_fir = {node.name: node for node in restored._order}["fir_kept"]
    assert isinstance(restored_fir, Fir)
    assert [pred.name for pred in restored_fir._preds[1:]] == [
        pred.name for pred in fir._preds[1:]
    ]
    np.testing.assert_allclose(
        to_numpy(restored({"fir_kept_x": values})["fir_kept_out"]),
        before,
        rtol=1e-5,
        atol=1e-5,
    )

    model.export_keras(tmp_path, "fir_kept")
    imported = Modely.import_keras(tmp_path / "fir_kept.keras")
    np.testing.assert_allclose(
        to_numpy(imported({"fir_kept_x": values})["fir_kept_out"]),  # type: ignore
        before,
        rtol=1e-5,
        atol=1e-5,
    )


# ---------------------------------------------------------------------------
# The kernel of a Fir declares its window as T
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dim, features, shared_kernel, kernel_dim, bias_dim",
    [
        ((1,), 1, False, (1,), (1,)),
        ((1,), 2, False, (2,), (2,)),
        ((3,), 1, False, (3, 1), (3, 1)),
        ((3,), 2, False, (3, 2), (3, 2)),
        ((3,), 2, True, (2,), (2,)),
        ((2, 3), 2, False, (2, 3, 2), (2, 3, 2)),
    ],
)
def test_the_kernel_of_a_fir_declares_its_window_as_t(
    dim, features, shared_kernel, kernel_dim, bias_dim
):
    x = Input("window_t_x", dim=dim, tw=4)
    fir = Fir(features=features, shared_kernel=shared_kernel)(x)
    Modely("window_t", inputs=[x], outputs=[Output("window_t_out", fir)]).build()

    kernel, bias = fir.weights["kernel"], fir.weights["bias"]
    assert (kernel.shape.tw, kernel.shape.dim) == (4, kernel_dim)
    assert (bias.shape.tw, bias.shape.dim) == (None, bias_dim)
    assert tuple(to_numpy(kernel.param).shape) == (4, *kernel_dim)


@pytest.mark.parametrize(
    "make",
    [
        lambda: Parameter("no_window_k", value=[[0.5], [0.5]]),
        lambda: Constant("no_window_k", value=[[0.5], [0.5]]),
    ],
)
def test_a_kernel_without_its_window_is_refused(make):
    x = Input("no_window_x", tw=2)
    with pytest.raises(
        ValueError,
        match=r"no_window: kernel is a weight of Shape\(S=\(\), T=2, D=\(1,\)\), "
        r"axes of size 1 aside, got the (Parameter|Constant) 'no_window_k'\. "
        r"It is of Shape\(S=\(\), T=None, D=\(2, 1\)\): declare it with tw=2\.",
    ):
        Fir(kernel=make(), bias=False, name="no_window")(x)


def test_a_kernel_declared_with_the_window_among_its_dim_is_refused():
    # As 2.0 asked for it: (*dim, window, features), all of them dim.
    v = Input("old_layout_v", dim=3, tw=4)
    with pytest.raises(ValueError, match=r"declare it with tw=4"):
        Fir(features=2, kernel=Parameter("old_layout_k", dim=(3, 4, 2)))(v)


def test_a_kernel_of_another_window_is_refused():
    x = Input("other_window_x", tw=4)
    with pytest.raises(
        ValueError,
        match=r"kernel is a weight of Shape\(S=\(\), T=4, D=\(1,\)\), .*"
        r"It is of Shape\(S=\(\), T=3, D=\(1,\)\)\.$",
    ):
        Fir(kernel=Parameter("other_window_k", tw=3, dim=1))(x)


def test_the_values_of_a_kernel_are_laid_out_sample_first():
    v = Input("sample_first_v", dim=2, tw=3)
    # k[t, feature, channel]: 3 samples of 2 features, 2 channels each.
    k = np.arange(12, dtype=np.float32).reshape(3, 2, 2) / 10.0
    kernel = Parameter("sample_first_k", value=k, tw=3, dim=(2, 2))
    fir = Fir(features=2, kernel=kernel, bias=False)(v)
    model = Modely(
        "sample_first", inputs=[v], outputs=[Output("sample_first_out", fir)]
    ).build()

    values = np.random.default_rng(11).normal(size=(5, 3, 2)).astype(np.float32)
    result = to_numpy(model({"sample_first_v": values})["sample_first_out"])
    expected = np.einsum("bte,tec->bec", values, k)
    np.testing.assert_allclose(result[:, 0], expected, rtol=1e-5, atol=1e-5)


def test_values_given_as_a_kernel_make_a_parameter_with_its_window():
    x = Input("values_window_x", tw=3)
    fir = Fir(kernel=[[0.1], [0.2], [0.3]], bias=False, name="values_window")(x)
    kernel = fir.weights["kernel"]
    assert kernel.name == "values_window_kernel"
    assert (kernel.shape.tw, kernel.shape.dim) == (3, (1,))


def test_fir_impl_refuses_a_kernel_laid_out_otherwise():
    from nnodely.layers.fir import FirImpl

    # The kernel of 2.0, (dim, window, features), holds the values a
    # (window, dim, features) kernel does: it is refused rather than misread.
    with pytest.raises(ValueError, match=r"its kernel has the axes \(3, 4, 2\)"):
        FirImpl(features=2).build([(None, 4, 3), (1, 3, 4, 2), (1, 3, 2)])


# ---------------------------------------------------------------------------
# A layer with nothing to configure is applied as it is created: Sin(x)
# ---------------------------------------------------------------------------

import nnodely  # noqa: E402

_APPLIED_ON_CREATION = [
    "Abs", "Acos", "Acosh", "Asin", "Asinh", "Atan", "Atanh", "Ceil", "Cos",
    "Cosh", "Deg2Rad", "Exp", "Floor", "Log", "Log10", "Log2", "Negative",
    "Rad2Deg", "Round", "Sigmoid", "Sign", "Sin", "Sinh",
    "Softplus", "Sqrt", "Square", "Swish", "Tan", "Tanh",
]  # fmt: skip


@pytest.mark.parametrize("layer_name", _APPLIED_ON_CREATION)
def test_a_layer_without_configuration_is_applied_on_creation(layer_name):
    layer = getattr(nnodely, layer_name)
    x = Input(f"direct_{layer_name}_x", tw=4)
    window = x
    direct = layer(window)
    called = layer()(window)
    assert isinstance(direct, layer)
    assert direct._preds == [window]  # applied to the stream it was created with
    model = Modely(
        f"direct_{layer_name}",
        inputs=[x],
        outputs=[
            Output(f"direct_{layer_name}_out", direct),
            Output(f"called_{layer_name}_out", called),
        ],
    ).build()

    # in every domain
    values = np.array([[[0.1], [0.4], [0.6], [0.9]]], dtype=np.float32)
    result = model({f"direct_{layer_name}_x": values})
    np.testing.assert_allclose(
        to_numpy(result[f"direct_{layer_name}_out"]),
        to_numpy(result[f"called_{layer_name}_out"]),
    )


def test_a_name_passed_positionally_still_only_configures():
    configured = Sin("direct_named_sin")
    assert configured.name == "direct_named_sin"
    assert configured._preds == []
    x = Input("direct_named_x", tw=2)
    assert configured(x).name == "direct_named_sin"


@pytest.mark.parametrize(
    "layer",
    [
        ReLU,
        LeakyReLU,
        ELU,
        GELU,
        PReLU,
        Softmax,
        Linear,
        Fir,
        Concatenate,
        SeqConcatenate,
    ],
)
def test_a_layer_with_settings_is_configured_before_it_is_called(layer):
    assert layer._applied_on_creation is False


@pytest.mark.parametrize("layer", [ReLU, GELU, Softmax, Linear, nnodely.Clamp])
def test_a_layer_with_settings_called_on_a_stream_says_how_to_call_it(layer):
    # ReLU(x) once made a layer with x as its first setting, silently.
    x = Input(f"settings_{layer.__name__}_x", tw=1)
    with pytest.raises(TypeError, match="configured first"):
        layer(x)


def test_a_layer_that_reads_one_stream_is_applied_to_every_stream():
    # Given a list, Keras once stacked the streams on the batch axis:
    # Sin()([a, b]) was declared one sample and returned two. Each stream now
    # gets its own result, its shape kept.
    from nnodely import Triangular

    a, b = Input("every_a", tw=1), Input("every_b", dim=3, tw=2)
    streams = [a, b]
    results = {
        "sin": Sin(streams),  # applied on creation, to each
        "relu": ReLU(max_value=1.0)(streams),
        "triangle": Triangular(radius=0.5)([s - 0.5 for s in streams]),
    }
    for pair in results.values():
        assert [node.shape.dimensions for node in pair] == [
            ((), 1, (1,)),
            ((), 2, (3,)),
        ]
    # One PReLU object is one layer: its slopes are shared by both streams.
    c, d = Input("every_c", dim=2, tw=1), Input("every_d", dim=2, tw=1)
    slopes = PReLU()([c, d])
    model = Modely(
        "every",
        inputs=[a, b, c, d],
        outputs=[
            Output(f"every_{key}_{index}", node)
            for key, pair in {**results, "prelu": slopes}.items()
            for index, node in enumerate(pair)
        ],
    ).build()
    assert (
        model._keras_model is not None
        and len(model._keras_model.trainable_weights) == 1
    )

    av = np.array([[[0.3]]], dtype=np.float32)
    bv = np.array([[[-1.0, 2.0, 0.5], [0.4, 0.75, -0.2]]], dtype=np.float32)
    result = model(
        {
            "every_a": av,
            "every_b": bv,
            "every_c": np.ones((1, 1, 2), dtype=np.float32),
            "every_d": np.ones((1, 1, 2), dtype=np.float32),
        }
    )
    for index, values in enumerate((av, bv)):
        np.testing.assert_allclose(
            to_numpy(result[f"every_sin_{index}"]), np.sin(values), rtol=1e-6
        )
        np.testing.assert_allclose(
            to_numpy(result[f"every_relu_{index}"]), np.clip(values, 0.0, 1.0)
        )
        np.testing.assert_allclose(
            to_numpy(result[f"every_triangle_{index}"]),
            np.maximum(1.0 - np.abs(values - 0.5) / 0.5, 0.0),
            rtol=1e-6,
            atol=1e-7,
        )


@pytest.mark.slow
def test_elu_keeps_a_finite_gradient_for_large_inputs():
    # exp(x) of the branch ELU does not take overflowed, and its gradient made
    # the whole step NaN: d(w x)/dw at x = 100 is 100, so one SGD step at lr
    # 1e-4 against 0 moves w from 1 to 1 - 1e-4 * 2 * 100 * 100 = -1.
    x = Input("elu_large_x", tw=1)
    w = Parameter("elu_large_w", value=1.0)
    out = Output("elu_large_out", ELU()([w * x]))
    model = Modely("elu_large", inputs=[x], outputs=[out])
    model.minimize("elu_large_fit", out, 0.0)
    model.build()
    data = DataLoader(model, source={"elu_large_x": np.full((1, 1), 100.0, np.float32)})
    model.train(data, epochs=1, batch_size=1, optimizer="sgd", lr=1e-4, verbose=False)
    np.testing.assert_allclose(np.ravel(w.value), [-1.0], rtol=1e-5)  # type: ignore


def test_prelu_learns_one_slope_per_feature():
    # Its slopes once covered every tw and sequence step too, and a dynamic
    # sequence could not be built at all.
    x = Input("prelu_slope_x", dim=2, seq=-1, tw=3)
    out = Output("prelu_slope_out", PReLU()([x]))
    model = Modely("prelu_slope", inputs=[x], outputs=[out]).build()
    assert model._keras_model is not None
    assert [tuple(w.shape) for w in model._keras_model.trainable_weights] == [(1, 1, 2)]

    for steps in (2, 5):
        values = np.random.default_rng(steps).normal(size=(1, steps, 3, 2))
        result = to_numpy(
            model({"prelu_slope_x": values.astype(np.float32)})["prelu_slope_out"]
        )
        np.testing.assert_allclose(result, np.maximum(values, 0.0), rtol=1e-6)


def test_prelu_and_batchnorm_compute_with_parameters():
    # Their weights were once Keras weights, which Modely.parameters did not
    # list and freeze() did not reach.
    x = Input("as_parameters_x", dim=2, tw=3)
    slopes = PReLU(name="as_parameters_prelu")([x])
    normalized = BatchNorm(name="as_parameters_norm")([slopes])
    offset_only = BatchNorm(scale=False, name="as_parameters_offset")([x])
    model = Modely(
        "as_parameters",
        inputs=[x],
        outputs=[
            Output("as_parameters_out", normalized),
            Output("as_parameters_offset_out", offset_only),
        ],
    ).build()
    parameters = model.parameters
    assert [(p.name, tuple(p.param.shape)) for p in parameters] == [
        ("as_parameters_prelu_alpha", (1, 2)),
        ("as_parameters_norm_gamma", (2,)),
        ("as_parameters_norm_beta", (2,)),
        ("as_parameters_offset_beta", (2,)),
    ]

    # They compute as Keras does: x * alpha below zero, then the input
    # normalized by the moving statistics, mean 0 and variance 1, scaled
    # by gamma and offset by beta.
    parameters["as_parameters_prelu_alpha"].assign([[0.1, 0.2]])
    parameters["as_parameters_norm_gamma"].assign([2.0, 3.0])
    parameters["as_parameters_norm_beta"].assign([1.0, -1.0])
    values = -np.ones((1, 3, 2), dtype=np.float32)
    result = model({"as_parameters_x": values})
    expected = np.array([0.1, 0.2]) * -1.0 * np.array([2.0, 3.0]) / np.sqrt(
        1.0 + 1e-3
    ) + np.array([1.0, -1.0])
    np.testing.assert_allclose(
        to_numpy(result["as_parameters_out"]),
        np.broadcast_to(expected, (1, 3, 2)),
        rtol=1e-5,
    )

    model.freeze()
    assert model._keras_model is not None and model._keras_model.trainable_weights == []


def test_small_layer_messages_and_windows():
    with pytest.raises(ValueError, match="Clamp: min 1.0"):
        nnodely.Clamp(1.0, 0.0)
    # A window as a tuple, like a list.
    assert Input("tuple_window_x", tw=(2, 1)).shape.dimensions[:2] == ((), 3)


@pytest.mark.parametrize("layer", [Fir, Linear])
def test_fir_and_linear_read_one_stream(layer):
    # The streams after the first were dropped without a word.
    x, y = Input("one_stream_x", tw=3), Input("one_stream_y", tw=3)
    with pytest.raises(ValueError, match=r"reads one stream, got 2"):
        layer()([x, y])
    assert layer()([x])._preds[0] is x


@pytest.mark.parametrize("layer", [Fir, Linear])
def test_fir_and_linear_called_on_no_stream_are_refused(layer):
    # An empty list skipped the check meant for it, and failed further on.
    with pytest.raises(ValueError, match="reads one stream, got none"):
        layer()([])


def test_a_layer_is_applied_to_streams_only():
    # On an array, a layer applied its Keras layer as it stood, and a batch
    # of one lost its batch axis: Sin()(ones((1, 1, 1))) had the shape (1,).
    x = Input("streams_only_x", tw=1)
    array = np.ones((1, 1, 1), dtype=np.float32)
    for call, given in (
        (lambda: Sin()(array), "ndarray"),
        (lambda: Linear(2)(array), "ndarray"),
        (lambda: Atan2()([x, 1.0]), "float"),
        (lambda: nnodely.Triangular(1.0)(array), "ndarray"),
    ):
        with pytest.raises(TypeError, match=f"is called on streams, got {given}"):
            call()


def test_a_layer_never_called_on_a_stream_is_refused():
    # Read as a stream, it had no input, and the model ran it on one of its
    # own: b + Exp() gave 10 + e**10.
    a, b = Input("uncalled_a", tw=1), Input("uncalled_b", tw=1)
    with pytest.raises(ValueError, match=r"never called on a stream.*Sin\(\)\(x\)"):
        Modely("uncalled", inputs=[a, b], outputs=[Output("uncalled_y", b + Sin())])
    with pytest.raises(ValueError, match="never called on a stream"):
        Modely("uncalled_out", inputs=[a], outputs=[Output("uncalled_o", Sin())])
    with pytest.raises(ValueError, match="never called on a stream"):
        Fir()([Sin()])


def test_an_operation_of_one_stream_is_resolved_once_by_its_name():
    # Exp, Sin and the others are one Keras layer, UnaryOpImpl, whose
    # operation is resolved when it is made: an unknown one is refused there,
    # once only at the first call, as an AttributeError of keras.ops. The
    # binary operations and the reductions are resolved alike.
    from nnodely.layers.arithmetic import BinaryOpImpl, ReduceImpl, UnaryOpImpl

    with pytest.raises(
        ValueError, match="UnaryOpImpl 'bad_sin': unknown operation 'sinn'"
    ):
        UnaryOpImpl("sinn", name="bad_sin")
    with pytest.raises(ValueError, match="unknown operation 'plus'"):
        BinaryOpImpl("plus", name="bad_add")
    with pytest.raises(ValueError, match="unknown operation 'avg'"):
        ReduceImpl("avg", axes=(1,), name="bad_mean")
    # The ones keras.ops does not have are nnodely's own.
    pi = np.full((1, 1), np.pi)
    degrees = np.asarray(keras.ops.convert_to_numpy(UnaryOpImpl("rad2deg")(pi)))
    np.testing.assert_allclose(degrees, [[180.0]], rtol=1e-6)


def test_a_weight_given_as_values_starts_from_them_and_trains():
    x = Input("values_x", dim=1, tw=3)
    v = Input("values_v", dim=2)
    fir = Fir(kernel=[0.1, 0.2, 0.3], bias=0.5, name="values_fir")(x)
    linear = Linear(
        features=2,
        kernel=np.array([[1.0, 0.0], [0.0, 1.0]]),
        bias=[1.0, 2.0],
        name="values_linear",
    )(v)
    model = Modely(
        "values",
        inputs=[x, v],
        outputs=[Output("values_fir_out", fir), Output("values_linear_out", linear)],
    ).build()

    result = model(
        {
            "values_x": np.array([[[1.0], [2.0], [3.0]]]),
            "values_v": np.array([[3.0, 4.0]]),
        }
    )
    # 0.1 + 0.4 + 0.9 + 0.5; the identity of [3, 4], plus [1, 2].
    np.testing.assert_allclose(
        to_numpy(result["values_fir_out"]).ravel(), [1.9], rtol=1e-6
    )
    np.testing.assert_allclose(
        to_numpy(result["values_linear_out"]).ravel(), [4.0, 6.0], rtol=1e-6
    )
    # Named as the weights the layer draws, and trained as they are.
    assert sorted(p.name for p in model.parameters) == [
        "values_fir_bias",
        "values_fir_kernel",
        "values_linear_bias",
        "values_linear_kernel",
    ]
    assert all(p.trainable for p in model.parameters)


def test_a_weight_given_as_values_has_the_shape_of_the_weight():
    x = Input("values_shape_x", dim=1, tw=3)
    with pytest.raises(
        ValueError,
        match=r"values_shape: kernel is a weight of Shape\(S=\(\), T=3, D=\(2,\)\), "
        r"axes of size 1 aside, got \[0\.1, 0\.2, 0\.3\]\. It holds 3 values, not 6\.",
    ):
        Fir(features=2, kernel=[0.1, 0.2, 0.3], name="values_shape")(x)


def test_a_constant_weight_is_fixed_and_is_no_parameter(tmp_path):
    x = Input("fixed_x", dim=1, tw=3)
    k = Constant("fixed_k", value=[[1.0], [2.0], [3.0]], tw=3)
    b = Constant("fixed_b", value=[10.0])
    fir = Fir(kernel=k, bias=False, name="fixed_fir")
    linear = Linear(
        kernel=Constant("fixed_w", value=[[2.0]]), bias=b, name="fixed_linear"
    )
    y = fir(x)
    z = linear(Input("fixed_v", dim=1))
    model = Modely(
        "fixed",
        inputs=[x, z._preds[0]],
        outputs=[Output("fixed_y", y), Output("fixed_z", z)],
    ).build()
    data = {"fixed_x": np.array([[[1.0], [1.0], [2.0]]]), "fixed_v": np.array([[3.0]])}

    def results(m):
        out = m(data)
        return to_numpy(out["fixed_y"]).ravel(), to_numpy(out["fixed_z"]).ravel()

    # 1 + 2 + 6; 2 * 3 + 10.
    np.testing.assert_allclose(np.concatenate(results(model)), [9.0, 16.0])
    assert fir.weights["kernel"] is k and linear.weights["bias"] is b
    assert len(model.parameters) == 0
    model.save(tmp_path / "fixed")
    loaded = Modely.load(tmp_path / "fixed").build()
    np.testing.assert_allclose(np.concatenate(results(loaded)), [9.0, 16.0])


@pytest.mark.parametrize("layer", [Fir, Linear])
@pytest.mark.parametrize("label", ["kernel", "bias"])
@pytest.mark.parametrize(
    "setting, error, message",
    [
        (
            lambda: Sigmoid(name="weight_sigmoid")(Parameter("weight_z", dim=1, tw=3)),
            TypeError,
            r"got the Sigmoid 'weight_sigmoid'\. .*give a Parameter",
        ),
        (
            lambda: Input("weight_i", dim=1, tw=3),
            TypeError,
            "got the Input 'weight_i'",
        ),
        (lambda: "foo", ValueError, r"got 'foo'\. Keras knows no initializer 'foo'"),
        (lambda: {"class_name": "Zeros", "config": {}}, TypeError, "got a dict"),
        (
            lambda: keras.initializers.Zeros,
            TypeError,
            r"got the class Zeros\. Give an instance",
        ),
        (
            lambda: lambda shape, dtype=None: keras.ops.zeros(shape),
            TypeError,
            "got a function",
        ),
        (lambda: None, TypeError, "got None"),
        (lambda: [0.1, "a"], TypeError, r"got \[0\.1, 'a'\]\. Values are numbers"),
    ],
)
def test_a_weight_setting_of_no_kind_the_layer_takes_is_refused_at_construction(
    layer, label, setting, error, message
):
    with pytest.raises(
        error, match=rf"{layer.__name__}: {label} is a Parameter, .*{message}"
    ):
        layer(**{label: setting()})


@pytest.mark.parametrize("layer", [Fir, Linear])
def test_only_the_bias_of_a_layer_can_be_left_out(layer):
    with pytest.raises(
        ValueError,
        match=rf"{layer.__name__}: kernel is .*, got False\. Only bias can be left out",
    ):
        layer(kernel=False)
    assert "bias" not in layer(bias=False)(Input("left_out_x", tw=1)).weights


@pytest.mark.parametrize(
    "make, error, message",
    [
        (lambda: Select(idx=1.5), TypeError, r"Select: idx is an integer, got 1\.5\."),  # type: ignore[arg-type]
        (
            lambda: Select(idx=0, axis=True),
            TypeError,
            "Select: axis is an integer, got True",
        ),
        (
            lambda: Select(idx=0, keep_dim="false"),  # type: ignore[arg-type]
            TypeError,
            "Select: keep_dim is True or False, got 'false'",
        ),
        (
            lambda: TimeSelect(idx="a"),  # type: ignore[arg-type]
            TypeError,
            "TimeSelect: idx is an integer, got 'a'",
        ),
        (
            lambda: TimeSelect(idx=0, keep_tw=None),  # type: ignore[arg-type]
            TypeError,
            "TimeSelect: keep_tw is True or False",
        ),
        (
            lambda: TimeRange(start=0.5, end=2),  # type: ignore[arg-type]
            TypeError,
            "TimeRange: start is an integer",
        ),
        (
            lambda: Range(start=0, end=2.0),  # type: ignore[arg-type]
            TypeError,
            r"Range: end is an integer, got 2\.0",
        ),
        (
            lambda: Concatenate(axis=None),  # type: ignore[arg-type]
            TypeError,
            "Concatenate: axis is an integer, got None",
        ),
        (
            lambda: SeqSelect(idx=0, axis=1.5),  # type: ignore[arg-type]
            TypeError,
            "SeqSelect: axis is an integer",
        ),
        (
            lambda: SeqRange(start=None, end=2, axis="a"),  # type: ignore[arg-type]
            TypeError,
            "SeqRange: axis is an integer",
        ),
        (
            lambda: SeqConcatenate(axis=1.5),  # type: ignore[arg-type]
            TypeError,
            "SeqConcatenate: axis is an integer",
        ),
        (lambda: SeqStack(axis=1.5), TypeError, "SeqStack: axis is an integer"),  # type: ignore[arg-type]
        (lambda: SeqReverse(axis=True), TypeError, "SeqReverse: axis is an integer"),
        (lambda: Sum(axis="a"), TypeError, "Sum: axis is an integer"),  # type: ignore[arg-type]
        (lambda: Norm(axis=1.5), TypeError, "Norm: axis is an integer"),  # type: ignore[arg-type]
        (lambda: Cross(axis=1.5), TypeError, "Cross: axis is an integer"),  # type: ignore[arg-type]
        (lambda: Clamp(min="a"), TypeError, "Clamp: min is a number, got 'a'"),  # type: ignore[arg-type]
        (
            lambda: Clamp(max=float("nan")),
            ValueError,
            "Clamp: max is a number, got nan",
        ),
        (
            lambda: ReLU(max_value=-1.0),
            ValueError,
            "ReLU: max_value is a non-negative number, got -1.0",
        ),
        (
            lambda: ReLU(negative_slope=-1.0),
            ValueError,
            "ReLU: negative_slope is a non-negative number",
        ),
        (
            lambda: ReLU(threshold=None),  # type: ignore[arg-type]
            TypeError,
            "ReLU: threshold is a non-negative number, got None",
        ),
        (
            lambda: LeakyReLU(negative_slope=-0.1),
            ValueError,
            "LeakyReLU: negative_slope is a non-negative number",
        ),
        (lambda: ELU(alpha="a"), TypeError, "ELU: alpha is a number, got 'a'"),  # type: ignore[arg-type]
        (
            lambda: GELU(approximate="false"),  # type: ignore[arg-type]
            TypeError,
            "GELU: approximate is True or False",
        ),
        (lambda: Softmax(axis=1.5), TypeError, "Softmax: axis is an integer"),  # type: ignore[arg-type]
        (
            lambda: PReLU(shared_axes=1.5),  # type: ignore[arg-type]
            TypeError,
            "PReLU: shared_axes is an integer, a list of integers or None",
        ),
        (
            lambda: PReLU(shared_axes=[1, "a"]),  # type: ignore[arg-type]
            TypeError,
            "PReLU: shared_axes is an integer, a list of integers",
        ),
        (
            lambda: PReLU(shared_axes=True),
            TypeError,
            "PReLU: shared_axes is an integer, a list of integers",
        ),
        (lambda: BatchNorm(axis=1.5), TypeError, "BatchNorm: axis is an integer"),  # type: ignore[arg-type]
        (
            lambda: BatchNorm(epsilon=-1.0),
            ValueError,
            "BatchNorm: epsilon is a non-negative number, .*, got -1.0",
        ),
        (
            lambda: BatchNorm(momentum=2.0),
            ValueError,
            "BatchNorm: momentum is a number from 0 to 1",
        ),
        (
            lambda: BatchNorm(center="false"),  # type: ignore[arg-type]
            TypeError,
            "BatchNorm: center is True or False",
        ),
        (
            lambda: Fir(features=2.5),  # type: ignore[arg-type]
            TypeError,
            r"Fir: features is a positive integer, got 2\.5",
        ),
        (
            lambda: Fir(features=0),
            ValueError,
            "Fir: features is a positive integer, got 0",
        ),
        (
            lambda: Fir(shared_kernel="false"),  # type: ignore[arg-type]
            TypeError,
            "Fir: shared_kernel is True or False",
        ),
        (
            lambda: Linear(features=True),
            TypeError,
            "Linear: features is a positive integer, got True",
        ),
        (lambda: Linear(axis=1.5), TypeError, "Linear: axis is an integer"),  # type: ignore[arg-type]
        (
            lambda: Linear(axis=0, shared_kernel="false"),  # type: ignore[arg-type]
            TypeError,
            "Linear: shared_kernel is True or False",
        ),
        (
            lambda: Gradient(order=True, wrt=Input("order_w")),
            TypeError,
            "Gradient: order is an integer",
        ),
        (
            lambda: Derivative(dt=float("nan")),
            ValueError,
            "Derivative: dt is a positive number, got nan",
        ),
        (
            lambda: IntegrateStep(dt=float("nan")),
            ValueError,
            "IntegrateStep: dt is a positive number, got nan",
        ),
        (
            lambda: Triangular(radius="a"),  # type: ignore[arg-type]
            ValueError,
            r"Triangular: radius is a number or a \(left, right\) pair, got 'a'",
        ),
        (
            lambda: Triangular(radius=None),  # type: ignore[arg-type]
            ValueError,
            r"Triangular: radius is a number or a \(left, right\) pair",
        ),
        (
            lambda: Rectangular(radius=float("nan")),
            ValueError,
            "Rectangular: radius is a non-negative number, got nan",
        ),
        (
            lambda: Gaussian(sigma=float("nan")),
            ValueError,
            "Gaussian: sigma is a positive number, got nan",
        ),
        (
            lambda: Fuzzify(5, function="triangular"),  # type: ignore[arg-type]
            TypeError,
            r"Fuzzify\d*: centers is a stream, or a list of numbers and scalar streams, got 5",
        ),
        (
            lambda: Fuzzify([0.0, "a"], function="triangular"),  # type: ignore[arg-type]
            TypeError,
            r"Fuzzify\d*: center 1 is a number",
        ),
        (
            lambda: Fuzzify([0.0, 1.0], function="triangular", normalize="false"),  # type: ignore[arg-type]
            TypeError,
            r"Fuzzify\d*: normalize is True or False",
        ),
        (
            lambda: Interpolation(x_points=[0.0, "a", 2.0], y_points=[0.0, 1.0, 2.0]),  # type: ignore[arg-type]
            TypeError,
            "Interpolation: x_points is a list of numbers",
        ),
        (
            lambda: LocalModel(vectorized="false"),  # type: ignore[arg-type]
            TypeError,
            "LocalModel: vectorized is True or False",
        ),
        (
            lambda: EquationLearner(["sin"], linear_in=Sigmoid()),  # type: ignore[arg-type]
            TypeError,
            "EquationLearner: linear_in is a Linear",
        ),
        (
            lambda: EquationLearner(["sin"], linear_out="a"),  # type: ignore[arg-type]
            TypeError,
            "EquationLearner: linear_out is a Linear",
        ),
        (
            lambda: EquationLearner(["sin"], threshold="a"),  # type: ignore[arg-type]
            TypeError,
            "EquationLearner: threshold is a non-negative number, or None",
        ),
    ],
)
def test_a_wrong_setting_is_refused_at_construction_naming_the_layer_and_the_argument(
    make, error, message
):
    with pytest.raises(error, match=message):
        make()


@pytest.mark.parametrize(
    "make, message",
    [
        (
            lambda: BatchNorm(axis=5, name="axis_bn"),
            r"axis_bn: axis is an axis of 'axis_x', .*, got 5\.",
        ),
        (
            lambda: BatchNorm(axis=0, name="axis_bn"),
            r"axis_bn: axis is an axis of 'axis_x', .*, got 0\.",
        ),
        (
            lambda: Softmax(axis=5, name="axis_softmax"),
            r"axis_softmax: axis is an axis of 'axis_x', .*, got 5\.",
        ),
        (
            lambda: Softmax(axis=-4, name="axis_softmax"),
            r"axis_softmax: axis is an axis of 'axis_x', .*, got -4\.",
        ),
        (
            lambda: PReLU(shared_axes=5, name="axis_prelu"),
            r"axis_prelu: shared_axes is an axis of 'axis_x', .*, got 5\.",
        ),
        (
            lambda: PReLU(shared_axes=[1, 0], name="axis_prelu"),
            r"axis_prelu: shared_axes is an axis of 'axis_x', .*, got 0\.",
        ),
    ],
)
def test_a_tensor_axis_the_stream_does_not_have_is_refused_at_the_call(make, message):
    x = Input("axis_x", dim=3, tw=4)
    with pytest.raises(ValueError, match=message):
        make()(x)


def test_prelu_counts_a_negative_shared_axis_from_the_last():
    # x is (batch, 3, 2): -1 is the features, shared, so one slope per sample.
    layer = PReLU(shared_axes=-1)
    layer(Input("negative_axis_x", dim=2, tw=3))
    assert layer.weights["alpha"].shape.tuple == (3, 1)


def test_a_local_model_factory_returns_the_layer_of_each_cell():
    x, g = Input("factory_x", tw=1), Input("factory_g", tw=1)
    mu = Fuzzify([0.0, 1.0], function="triangular")(g)
    with pytest.raises(
        TypeError,
        match=r"factory_lm: what the input factory returns for the cell \(0,\) is a layer or a callable, got 5\.",
    ):
        LocalModel(input_function=lambda index: 5, name="factory_lm")(x, mu)
