from nnodely import (
    Adjoint,
    Gaussian,
    Rectangular,
    Triangular,
    Abs,
    Acos,
    BatchNorm,
    Asin,
    Atan,
    Ceil,
    Clamp,
    Constant,
    Concatenate,
    Cos,
    DataLoader,
    Deg2Rad,
    DerivativeStep,
    Gradient,
    ELU,
    EquationLearner,
    EulerToRot,
    Exp,
    Floor,
    Fuzzify,
    GELU,
    Integrate,
    IntegrateStep,
    IntegrationMethod,
    Interpolation,
    Log,
    Log10,
    Loop,
    Modely,
    Input,
    Negative,
    Output,
    Fir,
    Flatten,
    LeakyReLU,
    Linear,
    LocalModel,
    PReLU,
    Parameter,
    QuatToRot,
    Reshape,
    Range,
    ReLU,
    RotToEuler,
    RotToQuat,
    RotVecToRot,
    RpToTrans,
    TransInv,
    TimeConcatenate,
    TimeRange,
    TimeSelect,
    SeqConcatenate,
    SeqRange,
    SeqReverse,
    SeqSelect,
    SeqStack,
    Sigmoid,
    Sign,
    Sin,
    Softmax,
    Softplus,
    Sqrt,
    Sum,
    Swish,
    Tan,
    Tanh,
    Acosh,
    Asinh,
    Atanh,
    Cosh,
    Log2,
    Max,
    Maximum,
    Mean,
    Min,
    Minimum,
    Norm,
    Rad2Deg,
    Round,
    Sinh,
    Square,
)
from nnodely import constraints as C
from nnodely.core.layer import Identity, Layer
from nnodely.layers.partitions import Select
from conftest import to_numpy
import json
import nnodely as nn
import keras
import numpy as np
import pytest


def graph_signature(model):
    flat = model.flatten()

    return [
        {
            "name": node.name,
            "type": type(node).__name__,
            # A Loop with several outputs has none.
            "shape": repr(getattr(node, "shape", None)),
            "preds": [(p.name, repr(getattr(p, "shape", None))) for p in node._preds],
            "config": node.get_config(),
        }
        for node in flat._order
    ]


def test_save_load_simple_model(tmp_path):
    ## simple model
    x = Input(name="x", tw=5)
    y = Input(name="y", tw=5)
    x_fir = Fir(features=1, bias=True, name="fir_x")([x])
    y_fir = Fir(features=1, bias=True, name="fir_y")([y])
    out = Output("accelleration", x_fir + y_fir)
    model = Modely(name="vehicle", inputs=[x, y], outputs=[out])
    model.build()

    ## dummy input
    x_data = np.random.randn(1, 5, 1)
    y_data = np.random.randn(1, 5, 1)

    pred = model({"x": x_data, "y": y_data})
    assert pred["accelleration"].shape == (1, 1, 1)

    model.save(tmp_path / "simple_save")

    new_model = Modely.load(tmp_path / "simple_save")

    new_pred = new_model({"x": x_data, "y": y_data})
    assert new_pred["accelleration"].shape == (1, 1, 1)
    np.testing.assert_allclose(
        to_numpy(pred["accelleration"]),
        to_numpy(new_pred["accelleration"]),
        rtol=1e-5,
        atol=1e-5,
    )


def _single_input_model(name, transform, *, dim=1, tw=3):
    input_node = Input(f"{name}_input", dim=dim, tw=tw)
    stream = input_node
    output = Output(f"{name}_output", transform(stream))
    return Modely(name, inputs=[input_node], outputs=[output]).build()


def _arithmetic_model():
    parameter = Parameter("onnx_parameter", value=[2.0])
    constant = Constant("onnx_constant", value=[0.5])
    return _single_input_model(
        "onnx_arithmetic",
        lambda stream: (((stream * parameter) + constant - 0.25) / 2.0) ** 2,
        tw=1,
    )


def _activation_model():
    return _single_input_model(
        "onnx_activations",
        lambda stream: Softplus()(
            GELU()(
                Swish()(
                    Tanh()(
                        Sigmoid()(
                            Softmax(axis=1)(PReLU()(ELU()(LeakyReLU()(ReLU()(stream)))))
                        )
                    )
                )
            )
        ),
    )


def _trigonometric_model():
    return _single_input_model(
        "onnx_trigonometric",
        lambda stream: Atan()(Tan()(Acos()(Cos()(Asin()(Sin()(stream)))))),
        tw=1,
    )


def _interpolation_model(mode):
    return _single_input_model(
        f"export_interpolation_{mode}",
        lambda stream: Interpolation(
            x_points=[-2.0, -1.0, 0.0, 1.0, 2.0],
            y_points=[3.0, 2.0, 3.0, 6.0, 11.0],
            mode=mode,
            name=f"{mode}_interpolation",
        )(stream),
        tw=5,
    )


def _equation_learner_model():
    x = Input("equation_export_input", tw=1)
    equation = EquationLearner(
        functions=["identity", Sin, Cos],
        linear_in=Linear(
            features=3, kernel="ones", bias=False, name="equation_export_linear_in"
        ),
        linear_out=Linear(
            features=1,
            kernel=Parameter("equation_export_weights", value=[2.0, 3.0, 4.0]),
            bias=False,
            name="equation_export_linear_out",
        ),
        name="equation_export",
    )
    relation = equation(x)
    model = Modely(
        "onnx_equation_learner",
        inputs=[x],
        outputs=[Output("equation_export_output", relation)],
    ).build()
    return model


def _concatenate_model():
    x = Input("onnx_concat_x", dim=1, tw=2)
    y = Input("onnx_concat_y", dim=1, tw=2)
    concatenated = Concatenate(axis=0, name="export_dim_concatenate")([x, y])
    concatenated = TimeConcatenate(name="export_time_concatenate")(
        [concatenated, concatenated]
    )
    return Modely(
        "onnx_concatenate",
        inputs=[x, y],
        outputs=[Output("onnx_concatenate_output", concatenated)],
    ).build()


def _matrix_model():
    a = Input("onnx_matrix_a", dim=(2, 3), tw=2)
    v = Input("onnx_matrix_v", dim=3)
    rotation = Parameter(
        "onnx_matrix_rotation",
        dim=(3, 3),
        value=[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    )
    return Modely(
        "onnx_matrix",
        inputs=[a, v],
        # Declared in name order until the TODO in _set_onnx_io_names is done.
        outputs=[
            Output("onnx_matrix_flat", Flatten()(Reshape((3, -1))(a.T))),
            Output("onnx_matrix_product", a @ (rotation @ v) + v @ v),
        ],
    ).build()


def _rotation_model():
    rpy = Input("onnx_rotation_rpy", dim=3)
    R = EulerToRot()(rpy)
    T = RpToTrans()([R, rpy])
    return Modely(
        "onnx_rotation",
        inputs=[rpy],
        # Declared in name order until the TODO in _set_onnx_io_names is done.
        outputs=[
            Output("onnx_rotation_adjoint", Adjoint()(TransInv()(T))),
            Output("onnx_rotation_angles", RotToEuler("ZXZ")(R)),
            Output("onnx_rotation_matrix", R),
            Output("onnx_rotation_quaternion", RotToQuat()(RotVecToRot()(rpy))),
            Output("onnx_rotation_turned", QuatToRot()(RotToQuat()(R))),
        ],
    ).build()


def _local_model():
    x = Input("onnx_local_x", dim=1, tw=1)
    activation_input = Input("onnx_local_activation", dim=1, tw=1)
    activations = Fuzzify(centers=[0.0, 0.5, 1.0], function=Rectangular)(
        activation_input
    )
    result = LocalModel(name="onnx_local_function")([x], [activations])
    return Modely(
        "onnx_local_model",
        inputs=[x, activation_input],
        outputs=[Output("onnx_local_output", result)],
    ).build()


def _seq_ops_model():
    x = Input("seq_ops_x", dim=2, seq=(3, 4), tw=2)
    window = x
    return Modely(
        "seq_ops",
        inputs=[x],
        # Declared in name order until the TODO in _set_onnx_io_names is done.
        outputs=[
            Output(
                "seq_ops_joined",
                SeqConcatenate(axis=1, name="seq_ops_concat")(
                    [
                        SeqRange(1, 3, axis=1, name="seq_ops_range")([window]),
                        SeqReverse(axis=1, name="seq_ops_reverse")([window]),
                    ]
                ),
            ),
            Output(
                "seq_ops_last",
                SeqSelect(-1, name="seq_ops_select")([window]),
            ),
            Output(
                "seq_ops_stacked",
                SeqStack(axis=0, name="seq_ops_stack")(
                    [
                        SeqSelect(0)([window]),
                        SeqSelect(-1)([window]),
                    ]
                ),
            ),
        ],
    ).build()


@pytest.mark.parametrize(
    ("model_factory", "inputs"),
    [
        (_arithmetic_model, {"onnx_arithmetic_input": [[[1.0]]]}),
        (
            lambda: _single_input_model(
                "onnx_fir", lambda stream: Fir(features=2)(stream)
            ),
            {"onnx_fir_input": [[[1.0], [2.0], [3.0]]]},
        ),
        (
            lambda: _single_input_model(
                "onnx_linear", lambda stream: Linear(features=2)(stream)
            ),
            {"onnx_linear_input": [[[1.0], [2.0], [3.0]]]},
        ),
        (_activation_model, {"onnx_activations_input": [[[-0.5], [0.0], [0.5]]]}),
        (_trigonometric_model, {"onnx_trigonometric_input": [[[0.25]]]}),
        (
            lambda: _interpolation_model("linear"),
            {
                "export_interpolation_linear_input": [
                    [[-3.0], [-0.5], [0.0], [1.5], [3.0]]
                ]
            },
        ),
        (
            lambda: _interpolation_model("polynomial"),
            {
                "export_interpolation_polynomial_input": [
                    [[-3.0], [-0.5], [0.0], [1.5], [3.0]]
                ]
            },
        ),
        (
            lambda: _single_input_model(
                "onnx_fuzzify",
                lambda stream: Fuzzify(centers=[-1.0, 0.0, 1.0], function=Gaussian)(
                    stream
                ),
                tw=1,
            ),
            {"onnx_fuzzify_input": [[[0.25]]]},
        ),
        (
            lambda: _single_input_model(
                "onnx_select",
                lambda stream: Identity()(Select(idx=1, axis=0)(stream)),
                dim=3,
                tw=1,
            ),
            {"onnx_select_input": [[[1.0, 2.0, 3.0]]]},
        ),
        (
            _concatenate_model,
            {
                "onnx_concat_x": [[[1.0], [2.0]]],
                "onnx_concat_y": [[[3.0], [4.0]]],
            },
        ),
        (
            _equation_learner_model,
            {"equation_export_input": [[[0.25]]]},
        ),
        (
            _seq_ops_model,
            {
                "seq_ops_x": np.arange(48, dtype=np.float32)
                .reshape(1, 2, 2, 4, 3)
                .transpose(0, 4, 3, 2, 1)
            },
        ),
        (
            _matrix_model,
            {
                "onnx_matrix_a": np.arange(12, dtype=np.float32).reshape(1, 2, 2, 3),
                "onnx_matrix_v": [[1.0, -2.0, 0.5]],
            },
        ),
        (_rotation_model, {"onnx_rotation_rpy": [[0.3, -0.4, 1.2]]}),
        (
            _local_model,
            {
                "onnx_local_x": [[[2.0]]],
                "onnx_local_activation": [[[0.5]]],
            },
        ),
    ],
)
def test_export_onnx_feedforward_blocks(tmp_path, model_factory, inputs):
    pytest.importorskip("onnxruntime")
    model = model_factory()
    inputs = {
        name: np.asarray(value, dtype=np.float32) for name, value in inputs.items()
    }

    expected = model(inputs)
    model.export_onnx(tmp_path)
    path = tmp_path / f"{model.name}.onnx"
    actual = Modely.run_onnx(path, inputs, return_dict=True)

    assert path.is_file()
    assert list(actual) == list(expected)
    for name in expected:
        np.testing.assert_allclose(
            to_numpy(actual[name]),
            to_numpy(expected[name]),
            rtol=1e-5,
            atol=1e-5,
        )


def test_export_onnx_without_the_converter_names_the_backend_extra(
    tmp_path, monkeypatch
):
    # Once refused on jax altogether, and ONNX an extra of its own: every
    # backend extra brings the converter Keras exports with, and without it
    # the error says which extra to install.
    import importlib.util

    from nnodely.core.export import _CONVERTERS

    backend = keras.backend.backend()
    converter = _CONVERTERS[backend]
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *args: None if name == converter else find_spec(name, *args),
    )
    model = _single_input_model("onnx_converter", lambda stream: Identity()(stream))

    with pytest.raises(ImportError, match=rf"{converter}.*nnodely\[{backend}\]"):
        model.export_onnx(tmp_path, "onnx_converter")
    assert not (tmp_path / "onnx_converter.onnx").exists()


def test_export_onnx_fixes_the_batch_it_is_given(tmp_path):
    # Once dynamic on tensorflow and fixed to the traced batch of one on torch,
    # where any other batch failed: one sample by default, batch_size samples
    # on every backend, and ONNX Runtime refuses another.
    pytest.importorskip("onnxruntime")
    model = _single_input_model("onnx_batch", lambda stream: Fir(features=2)(stream))
    data = _random_inputs(model)
    one = {name: value[:1] for name, value in data.items()}
    three = {name: value[:3] for name, value in data.items()}

    model.export_onnx(tmp_path, "one")
    model.export_onnx(tmp_path, "three", batch_size=3)

    for name, inputs in (("one", one), ("three", three)):
        actual = Modely.run_onnx(tmp_path / f"{name}.onnx", inputs)[0]
        expected = to_numpy(model(inputs)["onnx_batch_output"])
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    with pytest.raises(Exception, match="dimensions"):
        Modely.run_onnx(tmp_path / "one.onnx", three)
    with pytest.raises(Exception, match="dimensions"):
        Modely.run_onnx(tmp_path / "three.onnx", one)
    with pytest.raises(ValueError, match="batch_size is a positive integer"):
        model.export_onnx(tmp_path, "wrong", batch_size=0)
    with pytest.raises(TypeError, match="batch_size is a positive integer"):
        model.export_onnx(tmp_path, "wrong", batch_size=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seq is a positive integer"):
        model.export_onnx(tmp_path, "wrong", seq=0)


def test_export_onnx_declares_the_opset_it_is_given(tmp_path):
    # The default opset differs by exporter (15 for tf2onnx, 20 for torch, 23
    # for jax2onnx): an older runtime needs a lower one.
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    model = _single_input_model("onnx_opset", lambda stream: Fir(features=2)(stream))
    inputs = {name: value[:1] for name, value in _random_inputs(model).items()}

    model.export_onnx(tmp_path, "opset", opset_version=17)

    opsets = {
        item.domain: item.version
        for item in onnx.load(tmp_path / "opset.onnx").opset_import
    }
    assert opsets[""] == 17
    actual = Modely.run_onnx(tmp_path / "opset.onnx", inputs)[0]
    expected = to_numpy(model(inputs)["onnx_opset_output"])
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_run_onnx_rejects_missing_input(tmp_path):
    pytest.importorskip("onnxruntime")
    model = _single_input_model("onnx_missing", lambda stream: Identity()(stream))
    model.export_onnx(tmp_path, "missing")
    path = tmp_path / "missing.onnx"

    with pytest.raises(ValueError, match="Missing ONNX inputs"):
        Modely.run_onnx(path, {})


@pytest.mark.parametrize("mode", ["linear", "polynomial"])
def test_interpolation_save_keras_and_html(tmp_path, mode):
    model = _interpolation_model(mode)
    input_name = f"export_interpolation_{mode}_input"
    output_name = f"export_interpolation_{mode}_output"
    inputs = {
        input_name: np.array([[[-3.0], [-0.5], [0.0], [1.5], [3.0]]], dtype=np.float32)
    }
    expected = model(inputs)[output_name]

    nnodely_path = tmp_path / f"interpolation_{mode}.nnodely"
    model.save(nnodely_path)
    restored = Modely.load(nnodely_path)
    np.testing.assert_allclose(
        to_numpy(restored(inputs)[output_name]),
        to_numpy(expected),
        rtol=1e-5,
        atol=1e-5,
    )
    restored_layer = next(
        node for node in restored.flatten()._order if isinstance(node, Interpolation)
    )
    assert restored_layer.get_config() == {
        "name": f"{mode}_interpolation",
        "x_points": [-2.0, -1.0, 0.0, 1.0, 2.0],
        "y_points": [3.0, 2.0, 3.0, 6.0, 11.0],
        "mode": mode,
    }

    keras_path = tmp_path / f"interpolation_{mode}.keras"
    model.export_keras(tmp_path, f"interpolation_{mode}")
    keras_model = Modely.import_keras(keras_path)
    keras_result = keras_model(inputs, training=False)  # type: ignore
    np.testing.assert_allclose(
        to_numpy(keras_result[output_name]),
        to_numpy(expected),
        rtol=1e-5,
        atol=1e-5,
    )

    model.export_html(
        tmp_path,
        filename=f"interpolation_{mode}.html",
        physics=False,
    )
    html = (tmp_path / f"interpolation_{mode}.html").read_text(encoding="utf-8")
    assert f"{mode}_interpolation" in html
    assert '"class": "Interpolation"' in html
    assert '"x_points"' in html
    assert f'"mode": "{mode}"' in html


def test_concatenate_save_keras_and_html(tmp_path):
    model = _concatenate_model()
    inputs = {
        "onnx_concat_x": np.array([[[1.0], [2.0]]], dtype=np.float32),
        "onnx_concat_y": np.array([[[3.0], [4.0]]], dtype=np.float32),
    }
    expected = model(inputs)["onnx_concatenate_output"]

    nnodely_path = tmp_path / "concatenate.nnodely"
    model.save(nnodely_path)
    restored = Modely.load(nnodely_path)
    np.testing.assert_allclose(
        to_numpy(restored(inputs)["onnx_concatenate_output"]),
        to_numpy(expected),
        rtol=1e-5,
        atol=1e-5,
    )

    keras_path = tmp_path / "concatenate.keras"
    model.export_keras(tmp_path, "concatenate")
    keras_model = Modely.import_keras(keras_path)
    keras_result = keras_model(inputs, training=False)  # type: ignore
    np.testing.assert_allclose(
        to_numpy(keras_result["onnx_concatenate_output"]),
        to_numpy(expected),
        rtol=1e-5,
        atol=1e-5,
    )

    model.export_html(
        tmp_path,
        filename="concatenate.html",
        physics=False,
    )
    html = (tmp_path / "concatenate.html").read_text(encoding="utf-8")
    assert "export_dim_concatenate" in html
    assert '"class": "Concatenate"' in html
    assert '"axis": 0' in html
    assert "export_time_concatenate" in html
    assert '"class": "TimeConcatenate"' in html


@pytest.mark.extended
def test_equation_learner_save_keras_and_html(tmp_path):
    model = _equation_learner_model()
    inputs = {
        "equation_export_input": np.array([[[0.25]]], dtype=np.float32),
    }
    expected = model(inputs)["equation_export_output"]

    nnodely_path = tmp_path / "equation_learner.nnodely"
    model.save(nnodely_path)
    restored = Modely.load(nnodely_path)
    np.testing.assert_allclose(
        to_numpy(restored(inputs)["equation_export_output"]),
        to_numpy(expected),
        rtol=1e-5,
        atol=1e-5,
    )

    keras_path = tmp_path / "equation_learner.keras"
    model.export_keras(tmp_path, "equation_learner")
    keras_model = Modely.import_keras(keras_path)
    keras_result = keras_model(inputs, training=False)  # type: ignore
    np.testing.assert_allclose(
        to_numpy(keras_result["equation_export_output"]),
        to_numpy(expected),
        rtol=1e-5,
        atol=1e-5,
    )

    model.export_html(
        tmp_path,
        filename="equation_learner",
        physics=False,
    )
    html = (tmp_path / "equation_learner.html").read_text(encoding="utf-8")
    assert '"label": "equation_export"' in html
    assert '"nested_model": "equation_export"' in html

    nested_pages = list(tmp_path.glob("onnx_equation_learner__equation_export.html"))
    assert len(nested_pages) == 1
    nested_html = nested_pages[0].read_text(encoding="utf-8")
    assert "equation_export_linear_in" in nested_html
    assert "equation_export_identity_0" in nested_html
    assert "equation_export_sin_1" in nested_html
    assert "equation_export_cos_2" in nested_html
    assert "equation_export_linear_out" in nested_html


def test_equation_learner_saves_its_threshold(tmp_path):
    x = Input("saved_threshold_x", tw=1)
    learner = EquationLearner(
        ["identity", "sin"],
        linear_in=Linear(features=2, kernel="ones", bias=False),
        linear_out=Linear(
            features=1,
            kernel=Parameter("saved_threshold_out", value=[[2.0], [0.005]]),
            bias=False,
        ),
        name="saved_threshold",
    )
    model = Modely(
        "saved_threshold_model",
        inputs=[x],
        outputs=[Output("saved_threshold_y", learner(x))],
    ).build()
    # Set after the build: the model is saved with the threshold it computes
    # with, which leaves 2 x.
    learner.threshold = 0.01
    inputs = {"saved_threshold_x": np.array([[[0.5]]], dtype=np.float32)}
    np.testing.assert_allclose(
        to_numpy(model(inputs)["saved_threshold_y"]).ravel(), [1.0], rtol=1e-6
    )

    model.save(tmp_path / "saved_threshold.nnodely")
    restored = Modely.load(tmp_path / "saved_threshold.nnodely")
    np.testing.assert_allclose(
        to_numpy(restored(inputs)["saved_threshold_y"]).ravel(), [1.0], rtol=1e-6
    )
    np.testing.assert_allclose(
        to_numpy(restored.parameters["saved_threshold_out"].param), [[2.0], [0.005]]
    )

    model.export_keras(tmp_path, "saved_threshold")
    keras_model = Modely.import_keras(tmp_path / "saved_threshold.keras")
    keras_result = keras_model(inputs, training=False)  # type: ignore
    np.testing.assert_allclose(
        to_numpy(keras_result["saved_threshold_y"]).ravel(), [1.0], rtol=1e-6
    )


def test_local_model_save_keras_and_html(tmp_path):
    model = _local_model()
    inputs = {
        "onnx_local_x": np.array([[[2.0]]], dtype=np.float32),
        "onnx_local_activation": np.array([[[0.5]]], dtype=np.float32),
    }
    expected = model(inputs)["onnx_local_output"]

    nnodely_path = tmp_path / "local_model.nnodely"
    model.save(nnodely_path)
    restored = Modely.load(nnodely_path)
    np.testing.assert_allclose(
        to_numpy(restored(inputs)["onnx_local_output"]),
        to_numpy(expected),
        rtol=1e-5,
        atol=1e-5,
    )

    keras_path = tmp_path / "local_model.keras"
    model.export_keras(tmp_path, "local_model")
    keras_model = Modely.import_keras(keras_path)
    keras_result = keras_model(inputs, training=False)  # type: ignore
    np.testing.assert_allclose(
        to_numpy(keras_result["onnx_local_output"]),
        to_numpy(expected),
        rtol=1e-5,
        atol=1e-5,
    )

    model.export_html(tmp_path, filename="local_model", physics=False)
    html = (tmp_path / "local_model.html").read_text(encoding="utf-8")
    assert "onnx_local_function" in html


@pytest.mark.extended
def test_local_model_with_fuzzy_product_round_trips(tmp_path):
    x = Input("save_local_x", dim=1, tw=3)
    j = Input("save_local_j", dim=1, tw=1)
    k = Input("save_local_k", dim=1, tw=1)
    activations = [
        Fuzzify(centers=[0.0, 1.0, 2.0], function=Triangular)([j]),
        Fuzzify(centers=[0.0, 1.0], function=Triangular)([k]),
    ]
    cloned = LocalModel(Fir(features=2), output_function=Tanh(), name="save_cloned")(
        [x], activations
    )
    factory = LocalModel(lambda index: Fir(features=2), name="save_factory")(
        [x], activations
    )
    vectorized = LocalModel(
        lambda streams: Fir(features=6)(streams),
        output_function=lambda streams: Tanh()(streams),
        vectorized=True,
        name="save_vectorized",
    )([x], activations)
    model = Modely(
        "save_local_model",
        inputs=[x, j, k],
        outputs=[
            Output("save_cloned_out", cloned),
            Output("save_factory_out", factory),
            Output("save_vectorized_out", vectorized),
        ],
    ).build()
    inputs = {
        "save_local_x": np.arange(12, dtype=np.float32).reshape(4, 3, 1) / 5.0,
        "save_local_j": np.linspace(0.0, 2.0, 4, dtype=np.float32).reshape(4, 1, 1),
        "save_local_k": np.linspace(0.2, 0.9, 4, dtype=np.float32).reshape(4, 1, 1),
    }
    expected = model(dict(inputs))

    path = tmp_path / "local_product.nnodely"
    model.save(path)
    restored = Modely.load(path)(dict(inputs))
    for name in ("save_cloned_out", "save_factory_out", "save_vectorized_out"):
        np.testing.assert_allclose(
            to_numpy(restored[name]), to_numpy(expected[name]), rtol=1e-5, atol=1e-5
        )


def test_save_load_batchnorm_model(tmp_path):
    x = Input(name="batchnorm_save_input", dim=2, tw=3)
    normalized = BatchNorm(name="batchnorm_save")([x])
    model = Modely(
        name="batchnorm_save_model",
        inputs=[x],
        outputs=[Output("batchnorm_save_output", normalized)],
    ).build()
    assert model._keras_model is not None
    # Move the moving statistics away from their initial values, so a wrong
    # weight roundtrip changes the prediction.
    values = np.random.rand(4, 3, 2).astype(np.float32) * 10.0
    model._keras_model({"batchnorm_save_input": values}, training=True)

    pred = model({"batchnorm_save_input": values})
    model.save(tmp_path / "batchnorm_save")

    new_model = Modely.load(tmp_path / "batchnorm_save")
    assert graph_signature(new_model) == graph_signature(model)

    new_pred = new_model({"batchnorm_save_input": values})
    np.testing.assert_allclose(
        to_numpy(pred["batchnorm_save_output"]),
        to_numpy(new_pred["batchnorm_save_output"]),
        rtol=1e-5,
        atol=1e-5,
    )


# ---------------------------------------------------------------------------
# Save/load round trips across the layer suite
#
# A reloaded model has to behave like the one that was saved: the same outputs
# on the same batch, the same graph, and it has to survive being saved again.
# ---------------------------------------------------------------------------

_BATCH = 3


def _randomize_trainable_weights(model):
    """Move every trainable weight off its initial value.

    A weight that is not restored then changes the prediction whatever its
    initializer, so a reload that only rebuilds the graph cannot pass.
    """
    assert model._keras_model is not None
    rng = np.random.default_rng(0)
    for weight in model._keras_model.trainable_weights:
        weight.assign(rng.uniform(-1.0, 1.0, size=weight.shape).astype(np.float32))
    return model


def _random_inputs(model):
    rng = np.random.default_rng(1)
    return {
        node.name: rng.uniform(0.1, 1.0, size=(_BATCH, *node.shape.tuple)).astype(
            np.float32
        )
        for node in model._train_inputs
    }


def _assert_same_outputs(actual, expected):
    assert sorted(actual) == sorted(expected)
    for name, value in expected.items():
        np.testing.assert_allclose(
            to_numpy(actual[name]), value, rtol=1e-5, atol=1e-5, err_msg=name
        )


def _assert_round_trip(model, inputs, path):
    """Save ``model``, load it back and check the copy behaves the same.

    The copy is saved and loaded once more: a reloaded model is saved again as
    soon as it is fine-tuned, so it has to be as serializable as the original.
    """
    expected = {name: to_numpy(value) for name, value in model(dict(inputs)).items()}

    model.save(path / "saved")
    restored = Modely.load(path / "saved")
    _assert_same_outputs(restored(dict(inputs)), expected)
    assert graph_signature(restored) == graph_signature(model)
    # A layer shared by several parts of the model is still one layer.
    assert restored._keras_inference_model is not None
    assert len(restored._keras_inference_model.weights) == len(
        model._keras_inference_model.weights
    )

    restored.save(path / "resaved")
    _assert_same_outputs(Modely.load(path / "resaved")(dict(inputs)), expected)


def _unary_arithmetic_model():
    x = Input("unary_x", dim=2, tw=3)
    window = x
    relations = {
        "unary_exp_log": Log()(Exp()(window)),
        "unary_log10_sqrt": Log10()(Sqrt()(window) + 1.0),
        "unary_rounding": Floor()(window * 10.0) + Ceil()(window * 10.0),
        "unary_sign_abs": Sign()(Negative()(window)) * Abs()(window - 0.5),
        "unary_deg2rad": Deg2Rad()(window),
        "unary_clamp": Clamp(min=0.3, max=0.7)(window),
        "unary_sum": Sum()(window),
        "unary_hyperbolic": Sinh(window)
        + Cosh(window)
        + Asinh(window)
        + Acosh(window + 1.0)
        + Atanh(window * 0.5),
        "unary_exp_logs": Exp(window) - 1.0 + Log(window + 1.0) + Log2(window),
        "unary_square_round": Square(window) + Round(window * 10.0),
        "unary_rad2deg": Rad2Deg(window),
        "unary_reductions": Mean()(window)
        + Max()(window)
        + Min()(window)
        + Norm()(window),
        "unary_extremum": Maximum([window, 1.0 - window])
        + Minimum([window, 0.5 - window]),
        "unary_operators": 2.0**window % 1.5 + abs(-window),
    }
    return Modely(
        "unary_arithmetic",
        inputs=[x],
        outputs=[Output(name, relation) for name, relation in relations.items()],
    ).build()


def _weighted_layers_model():
    x = Input("weighted_x", dim=1, tw=(4, 1))
    y = Input("weighted_y", dim=3, tw=2)
    # One Fir applied to two windows: both applications share its weights.
    shared_fir = Fir(features=2, name="weighted_shared_fir")
    past = shared_fir(TimeRange(0, 4)(x))
    around = shared_fir(TimeRange(1, 5)(x))
    projected = Linear(features=2, name="weighted_linear")(y)
    mixed = Fir(features=2, bias=False, name="weighted_fir")(projected)
    gain = Parameter("weighted_gain", dim=2)
    offset = Constant("weighted_offset", value=[1.0, 2.0])
    return Modely(
        "weighted_layers",
        inputs=[x, y],
        # The Fir of the projection has dim (2, 2), which a vector of dim (2,)
        # is never added to: it is an output of its own.
        outputs=[
            Output("weighted_out", (past - around) * gain + offset),
            Output("weighted_mixed", mixed),
            Output("weighted_projected", projected),
        ],
    ).build()


def _shared_activation_model():
    x = Input("shared_activation_x", dim=1, tw=2)
    y = Input("shared_activation_y", dim=1, tw=2)
    # Layers are shared by name, so both applications must keep one alpha.
    activation = PReLU(name="shared_activation_prelu")
    return Modely(
        "shared_activation",
        inputs=[x, y],
        outputs=[
            Output(
                "shared_activation_out",
                activation(x - 0.5) + activation(y - 0.5),
            )
        ],
    ).build()


def _time_ops_model():
    x = Input("time_ops_x", dim=3, tw=(3, 2))
    window = x
    newest = TimeSelect(idx=-1, name="time_ops_time_select")(window)
    middle = TimeRange(start=1, end=4, name="time_ops_time_range")(window)
    third = Select(idx=2, axis=0, name="time_ops_select")(window)
    first_two = Range(start=0, end=2, axis=0, name="time_ops_range")(window)
    return Modely(
        "time_ops",
        inputs=[x],
        outputs=[
            Output(
                "time_ops_dims",
                Concatenate(axis=0, name="time_ops_concat")([first_two, third]),
            ),
            Output(
                "time_ops_times",
                TimeConcatenate(name="time_ops_time_concat")([newest, middle]),
            ),
        ],
    ).build()


def _fuzzy_local_model():
    x = Input("fuzzy_x", dim=1, tw=3)
    gear = Input("fuzzy_gear", dim=1, tw=1)
    speed = Input("fuzzy_speed", dim=1, tw=1)
    triangular = Fuzzify(
        centers=[0.0, 0.5, 1.0], function=Triangular, name="fuzzy_triangular"
    )(gear)
    rectangular = Fuzzify(
        centers=[0.0, 0.5, 1.0], function=Rectangular, name="fuzzy_rectangular"
    )(speed)
    gaussian = Fuzzify(centers=[0.2, 0.8], function=Gaussian, name="fuzzy_gaussian")(
        speed
    )
    # Two fuzzifications combined into joint memberships, one Fir for every cell.
    affine = LocalModel(Fir(features=2), name="fuzzy_affine")(
        [x], [triangular, gaussian]
    )
    # One explicit cell per membership, built from ordinary layers.
    expanded = LocalModel(
        input_function=lambda index: Fir(features=1),
        output_function=lambda index: ReLU(),
        name="fuzzy_expanded",
    )([x], [rectangular])
    return Modely(
        "fuzzy_local",
        inputs=[x, gear, speed],
        outputs=[
            Output("fuzzy_affine_out", affine),
            Output("fuzzy_expanded_out", expanded),
            Output("fuzzy_triangular_out", triangular),
        ],
    ).build()


def _derivative_model():
    dt = 0.1
    x = Input("derivative_x", dim=2, tw=4)
    x0 = Input("derivative_x0", dim=2, tw=1)
    u = Input("derivative_u", dim=1, tw=3)
    window = x
    relation = Sin()(Linear(features=1, name="derivative_linear")(u))
    mixed = Linear(features=2, name="derivative_mix")(window)
    relations = {
        "d_init_stream": DerivativeStep(dt=dt)(x0, window),
        "d_init_number": DerivativeStep(dt=dt)(DerivativeStep(dt=dt)(0.5, window)),
        "d_smooth": DerivativeStep(dt=dt, poly_order=2)(window),
        "d_of_layer": DerivativeStep(dt=dt)(mixed),
        "d_wrt_input": Gradient(order=1, wrt=u)(relation),
        "d2_wrt_input": Gradient(order=2, wrt=u)(relation),
    }
    return Modely(
        "derivative_suite",
        inputs=[x, x0, u],
        outputs=[Output(name, relation) for name, relation in relations.items()],
    ).build()


def _integrate_model():
    dt = 0.1
    rate = Input("integrate_rate", dim=2, tw=3)
    state = Input("integrate_state", dim=2, tw=1)
    signal = Input("integrate_signal", dim=1, tw=4)
    x0 = Input("integrate_x0", dim=1, tw=1)
    acceleration = Input("integrate_acceleration", dim=1, tw=4)
    window = rate
    velocity = IntegrateStep(dt=dt)(0.2, acceleration)
    relations = {
        "i_euler": IntegrateStep(method="euler", dt=dt)(window),
        "i_half_dt": IntegrateStep(dt=dt / 2)(state, window),
        "i_init": IntegrateStep(dt=dt)(1.5, window),
        "i_position": IntegrateStep(dt=dt)(-0.3, velocity),
        "i_dt_stream": IntegrateStep(dt=x0)(state, window),
        # Integrating the backward difference with the same initial condition
        # gives the signal back.
        "i_inverse": IntegrateStep(dt=dt)(x0, DerivativeStep(dt=dt)(x0, signal)),
    }
    return Modely(
        "integrate_suite",
        inputs=[rate, state, signal, x0, acceleration],
        outputs=[Output(name, relation) for name, relation in relations.items()],
    ).build()


def _runge_kutta_rollout_model():
    position = Input("rk_rollout_p", dim=1, tw=1)
    velocity = Input("rk_rollout_v", dim=1, tw=1)
    stiffness = Parameter("rk_rollout_k", value=[2.0])
    damping = Constant("rk_rollout_c", value=[0.3])
    method = IntegrationMethod.RUNGE_KUTTA_4

    p_next = Integrate(dt=0.1, method=method, substeps=2, state=position)(velocity)
    v_next = Integrate(dt=0.1, method=method, substeps=2, state=velocity)(
        -1.0 * stiffness * position - damping * velocity
    )
    return (
        Modely(
            "rk_rollout",
            inputs=[position, velocity],
            outputs=[
                Output("rk_rollout_p_next", p_next),
                Output("rk_rollout_v_next", v_next),
            ],
        )
        .loop(seq=5)
        .build()
    )


def _composition_model():
    signal = Input("composition_signal", dim=1, tw=3)
    rate = Fir(features=1, name="composition_fir")(signal)
    block = Modely(
        "composition_block",
        inputs=[signal],
        outputs=[
            Output(
                "composition_state",
                IntegrateStep(dt=0.1)(TimeSelect(-1)(signal), rate),
            )
        ],
    ).build()

    a = Input("composition_a", dim=1, tw=3)
    b = Input("composition_b", dim=1, tw=3)
    # The block is called twice, and both calls run with the same weights.
    return Modely(
        "composition",
        inputs=[a, b],
        outputs=[
            Output("composition_first", block([a])),
            Output("composition_second", block([b])),
        ],
    ).build()


def _loop_final_state_model():
    state = Input("loop_final_state", dim=1, tw=1)
    force = Input("loop_final_force", dim=1, tw=1)
    next_state = Output(
        "loop_final_next",
        Linear(features=1, name="loop_final_linear")(state) + force,
    )
    body = Modely(
        "loop_final_body", inputs=[state, force], outputs=[next_state]
    ).build()

    seed = Input("loop_final_seed", dim=1, seq=4, tw=1)
    loop = Loop(
        f=body,
        feedback={state: next_state},
        collect=False,
        name="loop_final",
        init={state: seed},
    )()
    return Modely(
        "loop_final",
        inputs=[seed, force],
        outputs=[Output("loop_final_out", loop)],
    ).build()


def _loop_trajectory_model():
    dt, horizon = 0.1, 5
    position = Input("loop_traj_position", dim=1, tw=2)
    velocity = Input("loop_traj_velocity", dim=1, tw=1)
    force = Input("loop_traj_force", dim=1, tw=1)
    window = position
    acceleration = Fir(features=1, name="loop_traj_force_fir")(force) - Parameter(
        "loop_traj_damping", value=[0.5]
    ) * TimeSelect(idx=-1)(DerivativeStep(dt=dt)(window))
    velocity_step = IntegrateStep(dt=dt)(velocity, acceleration)
    position_step = IntegrateStep(dt=dt)(TimeSelect(idx=-1)(window), velocity_step)
    position_next = Output("loop_traj_position_next", position_step)
    velocity_next = Output("loop_traj_velocity_next", velocity_step)
    body = Modely(
        "loop_traj_body",
        inputs=[position, velocity, force],
        outputs=[position_next, velocity_next],
    ).build()

    # The position window is shifted, the velocity seeded by a constant and the
    # force read one step at a time from its own sequence.
    p0 = Input("loop_traj_p0", dim=1, seq=horizon, tw=2)
    force_sequence = Input("loop_traj_force_sequence", dim=1, seq=horizon, tw=1)
    position_trajectory, velocity_trajectory = Loop(
        f=body,
        feedback={position: position_next, velocity: velocity_next},
        name="loop_traj",
        init={position: p0, velocity: 0.25},
    )({force: force_sequence})
    return Modely(
        "loop_traj",
        inputs=[p0, force_sequence],
        outputs=[
            Output("loop_traj_positions", position_trajectory),
            Output("loop_traj_velocities", velocity_trajectory),
        ],
    ).build()


def _nested_loop_model():
    x = Input("nested_save_input", dim=1, seq=(3, 5), tw=1)
    gain = Constant("nested_save_gain", value=2.0)

    inner = Input("nested_save_inner", dim=1, seq=5, tw=1)
    first_output = Output("nested_save_first_out", inner * gain)
    first_body = Modely(
        "nested_save_first_body", inputs=[inner], outputs=[first_output]
    ).build()
    first_loop = Loop(
        f=first_body,
        feedback={inner: first_output},
        name="nested_save_first_loop",
        collect=False,
        init={inner: x},
    )()

    second = Input("nested_save_second", dim=1, tw=1)
    second_output = Output("nested_save_second_out", second * gain)
    second_body = Modely(
        "nested_save_second_body", inputs=[second], outputs=[second_output]
    ).build()
    second_loop = Loop(
        f=second_body,
        feedback={second: second_output},
        name="nested_save_second_loop",
        collect=False,
        init={second: first_loop},
    )()
    return Modely(
        "nested_save_loop",
        inputs=[x],
        outputs=[Output("nested_save_out", second_loop)],
    ).build()


def _shared_body_model():
    state = Input("shared_body_state", dim=1, tw=1)
    gain = Parameter("shared_body_gain", value=[0.5])
    next_state = Output(
        "shared_body_next",
        Linear(features=1, name="shared_body_linear")(state) * gain,
    )
    body = Modely("shared_body", inputs=[state], outputs=[next_state]).build()

    # One body rolled out by two loops, and its gain read outside it as well:
    # all three places use the same weights.
    short = Input("shared_body_short", dim=1, seq=3, tw=1)
    long = Input("shared_body_long", dim=1, seq=5, tw=1)
    first = Loop(
        f=body,
        feedback={state: next_state},
        collect=False,
        name="shared_body_first",
        init={state: short},
    )()
    second = Loop(
        f=body,
        feedback={state: next_state},
        collect=False,
        name="shared_body_second",
        init={state: long},
    )()
    return Modely(
        "shared_body_model",
        inputs=[short, long],
        outputs=[
            Output("shared_body_first_out", first),
            Output("shared_body_second_out", second + gain),
        ],
    ).build()


def _runge_kutta_loop_model():
    x = Input("rk_loop_x", dim=1, tw=1)
    rate = Parameter("rk_loop_rate", value=[1.0])
    body_output = Output(
        "rk_loop_next",
        Integrate(dt=0.05, method=IntegrationMethod.RUNGE_KUTTA_4, state=x)(
            -1.0 * rate * x
        ),
    )
    body = Modely("rk_loop_body", inputs=[x], outputs=[body_output])

    seed = Input("rk_loop_seed", dim=1, seq=6, tw=1)
    loop = Loop(f=body, name="rk_loop", init={x: seed})()
    return Modely(
        "rk_loop", inputs=[seed], outputs=[Output("rk_loop_out", loop)]
    ).build()


def _complete_vehicle_model():
    """Most layer families at once, wired like a real mechanical relation."""
    dt = 0.05
    speed = Input("vehicle_speed", dim=1, tw=3)
    throttle = Input("vehicle_throttle", dim=1, tw=5)
    gear = Input("vehicle_gear", dim=1, tw=1)
    wheels = Input("vehicle_wheels", dim=4, tw=1)

    gear_membership = Fuzzify(
        centers=[0.0, 0.5, 1.0], function=Triangular, name="vehicle_gear_fuzzy"
    )(gear)
    engine = LocalModel(Fir(features=1), name="vehicle_engine")(
        [throttle], [gear_membership]
    )
    grip = Sigmoid()(
        PReLU()(
            Linear(features=1, name="vehicle_grip")(
                BatchNorm(name="vehicle_wheels_norm")(wheels)
            )
        )
    )
    slope = Interpolation(
        x_points=[0.0, 0.5, 1.0], y_points=[0.0, 0.2, 0.1], name="vehicle_slope"
    )(TimeSelect(-1)(speed))
    drag = Parameter("vehicle_drag", value=[0.1]) * TimeSelect(-1)(speed) ** 2
    gravity = Constant("vehicle_gravity", value=[9.81])
    acceleration = (
        engine * grip
        - drag
        - gravity * Sin()(slope)
        + Fir(features=1, name="vehicle_throttle_fir")(TimeRange(2, 5)(throttle))
    )
    return Modely(
        "vehicle",
        inputs=[speed, throttle, gear, wheels],
        outputs=[
            Output(
                "vehicle_speed_next",
                IntegrateStep(dt=dt)(TimeSelect(-1)(speed), acceleration),
            ),
            Output(
                "vehicle_acceleration_estimate",
                DerivativeStep(dt=dt, poly_order=2)(speed),
            ),
            Output("vehicle_grip_out", grip),
        ],
    ).build()


_LAYER_SUITE = pytest.mark.parametrize(
    "model_factory",
    [
        _arithmetic_model,
        _unary_arithmetic_model,
        _activation_model,
        _trigonometric_model,
        _weighted_layers_model,
        _shared_activation_model,
        _time_ops_model,
        _seq_ops_model,
        _fuzzy_local_model,
        _derivative_model,
        _integrate_model,
        _runge_kutta_rollout_model,
        _composition_model,
        _loop_final_state_model,
        _loop_trajectory_model,
        _nested_loop_model,
        _shared_body_model,
        _runge_kutta_loop_model,
        _complete_vehicle_model,
    ],
    ids=lambda factory: factory.__name__.strip("_").removesuffix("_model"),
)


@pytest.mark.parametrize(
    "model_factory",
    [_loop_final_state_model, _loop_trajectory_model],
    ids=["loop_final_state", "loop_trajectory"],
)
def test_export_onnx_loop_model(tmp_path, model_factory):
    pytest.importorskip("onnxruntime")
    model = model_factory()
    # The file is exported for one sample.
    inputs = {name: value[:1] for name, value in _random_inputs(model).items()}

    expected = model(inputs)
    model.export_onnx(tmp_path)
    path = tmp_path / f"{model.name}.onnx"
    actual = Modely.run_onnx(path, inputs, return_dict=True)

    assert path.is_file()
    assert list(actual) == list(expected)
    for name in expected:
        np.testing.assert_allclose(
            to_numpy(actual[name]),
            to_numpy(expected[name]),
            rtol=1e-5,
            atol=1e-5,
        )


def test_export_onnx_dynamic_loop_takes_the_length_it_is_given(tmp_path):
    # Once exported with a dynamic length, which only tensorflow kept, while
    # torch baked in the traced one and silently computed wrong at another:
    # every backend now exports the length seq gives, and ONNX Runtime
    # refuses another.
    pytest.importorskip("onnxruntime")
    x, u = Input("dyn_onnx_x", dim=1, tw=1), Input("dyn_onnx_u", dim=1, tw=1)
    body_output = Output("dyn_onnx_next", x * 0.5 + u)
    body = Modely("dyn_onnx_body", inputs=[x, u], outputs=[body_output]).build()
    x_seq = Input("dyn_onnx_x_seq", dim=1, seq=-1, tw=1)
    u_seq = Input("dyn_onnx_u_seq", dim=1, seq=-1, tw=1)
    loop = Loop(f=body, feedback={x: body_output}, init={x: x_seq})({u: u_seq})
    model = Modely(
        "dyn_onnx_model",
        inputs=[x_seq, u_seq],
        outputs=[Output("dyn_onnx_out", loop)],
    ).build()
    with pytest.raises(ValueError, match="sequence of dynamic length.*seq=n"):
        model.export_onnx(tmp_path)
    assert not (tmp_path / f"{model.name}.onnx").exists()

    def inputs(steps):
        return {
            "dyn_onnx_x_seq": np.ones((1, steps, 1, 1), dtype=np.float32),
            "dyn_onnx_u_seq": np.arange(steps, dtype=np.float32).reshape(
                1, steps, 1, 1
            ),
        }

    for steps in (1, 7):
        model.export_onnx(tmp_path, f"dyn_onnx_{steps}", seq=steps)
        expected = to_numpy(model(inputs(steps))["dyn_onnx_out"])
        actual = Modely.run_onnx(
            tmp_path / f"dyn_onnx_{steps}.onnx", inputs(steps), return_dict=True
        )["dyn_onnx_out"]  # type: ignore
        assert expected.shape == (1, steps, 1, 1)
        np.testing.assert_allclose(to_numpy(actual), expected, rtol=1e-5, atol=1e-5)
    with pytest.raises(Exception, match="dimensions"):
        Modely.run_onnx(tmp_path / "dyn_onnx_7.onnx", inputs(3))


def test_export_onnx_seq_ops_take_the_length_they_are_given(tmp_path):
    # Counted from the end, the selected elements are those of the length
    # seq gives, not of the length the graph was declared with.
    pytest.importorskip("onnxruntime")
    x = Input("dyn_seq_ops_x", dim=1, seq=-1, tw=1)
    sequence = x
    model = Modely(
        "dyn_seq_ops",
        inputs=[x],
        outputs=[
            Output(
                "dyn_seq_ops_last",
                SeqSelect(-1)([sequence]),
            ),
            Output(
                "dyn_seq_ops_tail",
                SeqReverse()(SeqRange(-2, None)([sequence])),
            ),
        ],
    ).build()

    for steps in (2, 6):
        model.export_onnx(tmp_path, f"dyn_seq_ops_{steps}", seq=steps)
        inputs = {
            "dyn_seq_ops_x": np.arange(steps, dtype=np.float32).reshape(1, steps, 1, 1)
        }
        expected = model(inputs)
        actual = Modely.run_onnx(
            tmp_path / f"dyn_seq_ops_{steps}.onnx", inputs, return_dict=True
        )
        for name in expected:
            np.testing.assert_allclose(to_numpy(actual[name]), to_numpy(expected[name]))
        np.testing.assert_allclose(
            to_numpy(expected["dyn_seq_ops_tail"]).ravel(), [steps - 1, steps - 2]
        )


@pytest.mark.extended
@_LAYER_SUITE
def test_save_load_behaves_like_original(tmp_path, model_factory):
    model = _randomize_trainable_weights(model_factory())
    _assert_round_trip(model, _random_inputs(model), tmp_path)


def _target_for(output):
    """A dataset input shaped like ``output``, the way a user adds a target."""
    seq = tuple(-1 if size is None else size for size in output.shape.seq)
    return Input(f"{output.name}_target", dim=output.dim, seq=seq, tw=output.shape.tw)


@_LAYER_SUITE
def test_loaded_model_rebuilt_with_new_minimizers_keeps_its_weights(
    tmp_path, model_factory
):
    model = _randomize_trainable_weights(model_factory())
    inputs = _random_inputs(model)
    model.save(tmp_path / "pretrained")

    loaded = Modely.load(tmp_path / "pretrained")
    assert loaded._keras_inference_model is not None
    expected = {name: to_numpy(value) for name, value in loaded(dict(inputs)).items()}
    weight_count = len(loaded._keras_inference_model.weights)

    # The user's own minimizers bring new inputs and new graph nodes, so the
    # model is built again, around the blocks it loaded, not fresh ones.
    for output in loaded.outputs:
        loaded.minimize(f"{output.name}_fit", source=output, target=_target_for(output))
    loaded.build()

    assert loaded._keras_inference_model is not None
    assert len(loaded._keras_inference_model.weights) == weight_count
    _assert_same_outputs(loaded(dict(inputs)), expected)


@pytest.mark.extended
def test_fine_tune_a_loaded_model_with_its_own_minimizers(tmp_path):
    samples = np.linspace(0.0, 1.0, 64, dtype=np.float32)
    x = Input("fine_tune_x", dim=1, tw=3)
    prediction = Output("fine_tune_out", Fir(features=1, name="fine_tune_fir")(x))
    model = Modely("fine_tune", inputs=[x], outputs=[prediction])
    model.minimize(
        "pretrain", source=prediction, target=Input("pretrain_target", dim=1, tw=1)
    )
    model.build()
    model.train(
        train_data=DataLoader(
            model, source={"fine_tune_x": samples, "pretrain_target": 2.0 * samples}
        ),
        epochs=5,
        batch_size=8,
        lr=1e-2,
        verbose=False,
    )
    model.save(tmp_path / "pretrained")

    windows = np.random.default_rng(1).uniform(size=(_BATCH, 3, 1))
    inputs = {"fine_tune_x": windows.astype(np.float32)}
    pretrained = to_numpy(model(inputs)["fine_tune_out"])

    # A loaded model is known by the names of its streams, not by their nodes.
    loaded = Modely.load(tmp_path / "pretrained")
    loaded.minimize(
        "fine_tune",
        source="fine_tune_out",
        target=Input("fine_tune_target", dim=1, tw=1),
    )
    loaded.build()
    np.testing.assert_allclose(
        to_numpy(loaded(inputs)["fine_tune_out"]), pretrained, rtol=1e-6
    )

    # Fine-tuning starts from the loaded weights and moves them, and inference
    # runs with the weights the training left.
    loaded.train(
        train_data=DataLoader(
            loaded, source={"fine_tune_x": samples, "fine_tune_target": -samples}
        ),
        epochs=5,
        batch_size=8,
        lr=1e-2,
        verbose=False,
    )
    tuned = to_numpy(loaded(inputs)["fine_tune_out"])
    assert not np.allclose(tuned, pretrained)
    assert loaded._keras_model is not None
    trained = loaded._keras_model(
        {**inputs, "fine_tune_target": np.zeros((_BATCH, 1, 1), dtype=np.float32)},
        training=False,
    )
    np.testing.assert_allclose(tuned, to_numpy(trained["fine_tune_out"]), rtol=1e-6)


def _minimized_model():
    """A model whose minimizers read a target and a layer of their own."""
    x = Input("minimized_x", dim=1, tw=3)
    target = Input("minimized_target", dim=1, tw=1)
    prediction = Output("minimized_out", Fir(features=1, name="minimized_fir")(x))
    model = Modely("minimized", inputs=[x], outputs=[prediction])
    model.minimize("minimized_fit", source=prediction, target=target)
    # A stream only a minimizer reads, computed by a weight of its own.
    auxiliary = Linear(features=1, name="minimized_auxiliary")(TimeSelect(-1)(x))
    model.minimize("minimized_auxiliary_fit", source=auxiliary, target=target)
    return _randomize_trainable_weights(model.build())


def _minimized_inputs():
    # Only the model's own input: nothing exported or saved asks for the target.
    values = np.random.default_rng(1).uniform(size=(_BATCH, 3, 1))
    return {"minimized_x": values.astype(np.float32)}


def test_save_load_leaves_minimizers_out(tmp_path):
    model = _minimized_model()
    _assert_round_trip(model, _minimized_inputs(), tmp_path)

    restored = Modely.load(tmp_path / "saved")
    assert restored._minimizers == []
    assert [node.name for node in restored._train_inputs] == ["minimized_x"]
    saved = json.loads((tmp_path / "saved" / "model.json").read_text(encoding="utf-8"))
    saved_names = {node["config"]["name"] for node in saved["nodes"]}
    # The target is read only by a minimizer: it is not saved either.
    assert [node.name for node in restored._inputs] == ["minimized_x"]
    assert "minimized_target" not in saved_names
    assert "minimized_auxiliary" not in saved_names
    # The auxiliary layer trains with the model, but is not part of it.
    assert model._keras_model is not None and model._keras_inference_model is not None
    assert len(model._keras_model.weights) > len(model._keras_inference_model.weights)


def test_export_keras_leaves_minimizers_out(tmp_path):
    model = _minimized_model()
    inputs = _minimized_inputs()
    expected = model(dict(inputs))["minimized_out"]

    path = tmp_path / "minimized.keras"
    model.export_keras(tmp_path, "minimized")
    restored = Modely.import_keras(path)

    assert [tensor.name for tensor in restored.inputs] == ["minimized_x"]  # type: ignore
    result = restored(inputs, training=False)  # type: ignore
    assert set(result) == {"minimized_out"}
    np.testing.assert_allclose(
        to_numpy(result["minimized_out"]), to_numpy(expected), rtol=1e-5, atol=1e-5
    )


def _constrained_model():
    x = Input("constrained_x", dim=2, tw=1)
    bounded = Parameter(
        "bounded",
        value=[0.2, 0.7],
        constraint=C.Interval(0.0, 1.0, method=C.ConstraintMethod.TRANSFORM),
    )
    positive = Parameter("positive", dim=2, constraint=C.Positive(1e-3))
    out = Output("constrained_y", bounded * x + positive)
    return Modely("constrained", inputs=[x], outputs=[out]).build()


def test_a_constraint_is_saved_with_its_parameter(tmp_path):
    model = _constrained_model()
    model.save(tmp_path / "saved")
    restored = Modely.load(tmp_path / "saved")

    for name in ("bounded", "positive"):
        before, after = model.parameters[name], restored.parameters[name]
        assert repr(after.constraint) == repr(before.constraint)
        np.testing.assert_allclose(after.value, before.value, rtol=1e-6)
    # Transformed, the variable holds z: loaded, it gives the same value.
    np.testing.assert_allclose(
        restored.parameters["bounded"].value, [0.2, 0.7], rtol=1e-6
    )


def test_export_keras_computes_a_transformed_parameter_as_the_model_does(tmp_path):
    model = _constrained_model()
    inputs = {"constrained_x": np.ones((1, 1, 2), dtype=np.float32)}
    expected = model(dict(inputs))["constrained_y"]

    model.export_keras(tmp_path, "constrained")
    restored = Modely.import_keras(tmp_path / "constrained.keras")
    result = restored(inputs, training=False)  # type: ignore

    np.testing.assert_allclose(
        to_numpy(result["constrained_y"]), to_numpy(expected), rtol=1e-6
    )


@pytest.mark.parametrize("k", [2, 3, 4])
def test_a_transformed_rotation_exports_to_onnx(tmp_path, k):
    pytest.importorskip("onnxruntime")
    value, _ = np.linalg.qr(np.random.default_rng(k).normal(size=(k, k)))
    value[:, 0] *= np.linalg.det(value)  # a rotation, not a reflection
    x = Input("rotation_x", dim=(k, k), tw=1)
    rotation = Parameter(
        "rotation",
        value=value,
        constraint=C.Rotation(method=C.ConstraintMethod.TRANSFORM),
    )
    model = Modely(
        "rotation", inputs=[x], outputs=[Output("rotation_out", x * rotation)]
    ).build()
    inputs = {"rotation_x": np.ones((1, 1, k, k), dtype=np.float32)}
    expected = to_numpy(model(inputs)["rotation_out"])

    model.export_onnx(tmp_path, "rotation")
    result = Modely.run_onnx(tmp_path / "rotation.onnx", inputs, return_dict=True)

    assert isinstance(result, dict)
    np.testing.assert_allclose(expected[0, 0], value, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        to_numpy(result["rotation_out"]), expected, rtol=1e-5, atol=1e-5
    )


@pytest.mark.filterwarnings("ignore:You are using the legacy TorchScript")
@pytest.mark.filterwarnings("ignore:The feature will be removed")
@pytest.mark.filterwarnings("ignore:Converting a tensor to a Python integer")
@pytest.mark.filterwarnings("ignore:torch.as_tensor results are registered")
def test_a_transformed_rotation_by_the_backend_exports_to_onnx_on_tensorflow_alone(
    tmp_path,
):
    pytest.importorskip("onnxruntime")
    x = Input("rotation_x", dim=(3, 3), tw=1)
    rotation = Parameter(
        "rotation",
        value=np.eye(3),
        constraint=C.Rotation(closed_form=False, method=C.ConstraintMethod.TRANSFORM),
    )
    model = Modely(
        "rotation", inputs=[x], outputs=[Output("rotation_out", x * rotation)]
    ).build()

    if keras.backend.backend() == "tensorflow":
        model.export_onnx(tmp_path, "rotation")
        assert (tmp_path / "rotation.onnx").exists()
    else:
        with pytest.raises(ValueError, match="export_onnx exports no solve"):
            model.export_onnx(tmp_path, "rotation")
    # The model still runs by the backend's solve after the export.
    assert not C._exporting_onnx
    model({"rotation_x": np.ones((1, 1, 3, 3), dtype=np.float32)})


def test_export_onnx_leaves_minimizers_out(tmp_path):
    pytest.importorskip("onnxruntime")
    model = _minimized_model()
    # One sample: the exported graph is run one sample at a time.
    inputs = {name: value[:1] for name, value in _minimized_inputs().items()}
    expected = model(dict(inputs))["minimized_out"]

    model.export_onnx(tmp_path, "minimized")
    path = tmp_path / "minimized.onnx"
    # run_onnx feeds every input of the graph: the target is not one of them.
    result = Modely.run_onnx(path, inputs, return_dict=True)

    assert list(result) == ["minimized_out"]
    np.testing.assert_allclose(
        to_numpy(result["minimized_out"]),  # type: ignore
        to_numpy(expected),
        rtol=1e-5,
        atol=1e-5,  # type: ignore
    )


# ---------------------------------------------------------------------------
# Names and weights of a loaded model
# ---------------------------------------------------------------------------


def _fir_model(name, gain):
    """``out = Fir(x)``, ``x`` a window of 2, with every kernel entry equal to ``gain``."""
    x = Input(f"{name}_x", tw=2)
    fir = Fir(features=1, bias=False)(x)  # left unnamed
    model = Modely(name, inputs=[x], outputs=[Output(f"{name}_out", fir)]).build()
    fir.weights["kernel"].assign(np.full((2, 1), gain, dtype=np.float32))
    return model, fir


_WINDOW_OF_ONES = np.ones((1, 2, 1), dtype=np.float32)


def test_a_loaded_layer_keeps_its_name_and_its_own_weights(tmp_path):
    model, ours = _fir_model("apart", 3.0)
    model.save(tmp_path / "apart")

    loaded = Modely.load(tmp_path / "apart")
    loaded_fir = next(node for node in loaded._order if isinstance(node, Fir))
    # One name, two layers: a layer is told apart by the object it comes from.
    assert loaded_fir.name == ours.name
    ours.weights["kernel"].assign(np.ones((2, 1), dtype=np.float32))

    x = model._inputs[0]
    both = Modely(
        "apart_both", inputs=[x], outputs=[Output("apart_sum", ours + loaded([x]))]
    ).build()
    assert both._keras_inference_model is not None
    assert len(both._keras_inference_model.weights) == 2
    # Keras names the layers of one model uniquely, so one of them is suffixed.
    keras_names = [layer.name for layer in both._keras_inference_model.layers]
    assert len(keras_names) == len(set(keras_names))
    result = both({"apart_x": _WINDOW_OF_ONES})["apart_sum"]
    # Ours sums the window of ones, the loaded Fir keeps its 3.0 per sample.
    np.testing.assert_allclose(to_numpy(result), [[[2.0 + 6.0]]])


def test_a_reloaded_model_stays_apart_from_its_original(tmp_path):
    # Once tied by name: composed with its original, the copy computed with
    # the original's layer from then on, and saved the original's weights.
    original, fir = _fir_model("reload", 1.0)
    original.save(tmp_path / "reload")
    copy = Modely.load(tmp_path / "reload")
    fir.weights["kernel"].assign(np.full((2, 1), 2.0, dtype=np.float32))  # trained on

    z = Input("reload_z", tw=2)
    both = Modely(
        "reload_both",
        inputs=[z],
        outputs=[
            Output("reload_original", original([z])),
            Output("reload_copy", copy([z])),
        ],
    ).build()
    result = both({"reload_z": _WINDOW_OF_ONES})

    np.testing.assert_allclose(to_numpy(result["reload_original"]), [[[4.0]]])
    np.testing.assert_allclose(to_numpy(result["reload_copy"]), [[[2.0]]])
    np.testing.assert_allclose(
        to_numpy(copy({"reload_x": _WINDOW_OF_ONES})["reload_out"]), [[[2.0]]]
    )
    copy.build()
    np.testing.assert_allclose(
        to_numpy(copy({"reload_x": _WINDOW_OF_ONES})["reload_out"]), [[[2.0]]]
    )
    copy.save(tmp_path / "copy")
    again = Modely.load(tmp_path / "copy")
    np.testing.assert_allclose(
        to_numpy(again({"reload_x": _WINDOW_OF_ONES})["reload_out"]), [[[2.0]]]
    )


def test_one_file_loaded_twice_gives_two_models(tmp_path):
    model, _ = _fir_model("twice", 1.0)
    model.save(tmp_path / "twice")
    first, second = Modely.load(tmp_path / "twice"), Modely.load(tmp_path / "twice")
    second_fir = next(node for node in second._order if isinstance(node, Fir))
    second_fir.weights["kernel"].assign(np.full((2, 1), 5.0, dtype=np.float32))

    np.testing.assert_allclose(
        to_numpy(first({"twice_x": _WINDOW_OF_ONES})["twice_out"]), [[[2.0]]]
    )
    np.testing.assert_allclose(
        to_numpy(second({"twice_x": _WINDOW_OF_ONES})["twice_out"]), [[[10.0]]]
    )


def test_a_loop_closed_over_a_generated_layer_reloads_beside_its_original(tmp_path):
    # Once a failure: a load renamed the body's layer while the Loop still
    # named it as the output it feeds back.
    s = Input("bare_s", tw=1)
    gain = Parameter("bare_gain", value=[2.0], tw=1)
    # A body output, unnamed.
    bare = Fir(features=1, kernel=gain, bias=False)(s)
    body = Modely("bare_body", inputs=[s], outputs=[bare]).build()
    seed = Input("bare_seed", seq=4, tw=1)
    loop = Loop(f=body, feedback={s: bare}, collect=False, init={s: seed})()
    model = Modely(
        "bare_top", inputs=[seed], outputs=[Output("bare_out", loop)]
    ).build()
    seed_values = np.zeros((1, 4, 1, 1), dtype=np.float32)
    seed_values[:, 0] = 1.0
    expected = to_numpy(model({"bare_seed": seed_values})["bare_out"])
    model.save(tmp_path / "bare")

    restored = Modely.load(tmp_path / "bare")

    np.testing.assert_allclose(
        to_numpy(restored({"bare_seed": seed_values})["bare_out"]), expected
    )
    np.testing.assert_allclose(expected, [[[16.0]]])


def test_load_without_weights_initializes_the_saved_architecture(tmp_path):
    model, _ = _fir_model("fresh", 7.0)
    model.save(tmp_path / "fresh")

    restored = Modely.load(tmp_path / "fresh", weights=False)
    restored_fir = next(node for node in restored._order if isinstance(node, Fir))

    assert (tmp_path / "fresh" / "model.weights.h5").exists()
    assert not np.allclose(to_numpy(restored_fir.weights["kernel"].param), 7.0)
    reloaded = Modely.load(tmp_path / "fresh")
    reloaded_fir = next(node for node in reloaded._order if isinstance(node, Fir))
    np.testing.assert_allclose(to_numpy(reloaded_fir.weights["kernel"].param), 7.0)


def test_names_generated_after_a_load_avoid_the_loaded_ones(tmp_path):
    from nnodely.core import dag

    x = Input("upcoming_x", tw=2)
    fir = Fir(features=1, name="upcoming_fir")(x)
    model = Modely("upcoming", inputs=[x], outputs=[Output("upcoming_out", fir)])
    model.build().save(tmp_path / "upcoming")
    # Saved by a process that ran further: its Fir has the name this one makes next.
    upcoming = f"Fir{dag._node_counter + 1}"
    config = tmp_path / "upcoming" / "model.json"
    data = json.loads(config.read_text(encoding="utf-8"))
    for node in data["nodes"]:
        if node["config"]["name"] == "upcoming_fir":
            node["config"]["name"] = upcoming
    config.write_text(json.dumps(data), encoding="utf-8")

    loaded = Modely.load(tmp_path / "upcoming")

    assert upcoming in {node.name for node in loaded._order}
    assert Fir(features=1).name != upcoming


def test_a_model_saved_without_weights_loads_as_freshly_built(tmp_path):
    x = Input("architecture_x", tw=2)
    gain = Parameter("architecture_gain", value=[2.0])
    fir = Fir(features=1, bias=False, name="architecture_fir")(x)
    model = Modely(
        "architecture", inputs=[x], outputs=[Output("architecture_out", fir * gain)]
    ).build()
    fir.weights["kernel"].assign(
        np.full((2, 1), 5.0, dtype=np.float32)
    )  # as if trained
    gain.assign([7.0])

    path = tmp_path / "architecture"
    model.save(path)
    model.save(path, weights=False)  # the architecture alone, from now on
    assert not (path / "model.weights.h5").exists()

    restored = {node.name: node for node in Modely.load(path)._order}
    restored_gain, restored_fir = (
        restored["architecture_gain"],
        restored["architecture_fir"],
    )
    assert isinstance(restored_gain, Parameter) and isinstance(restored_fir, Fir)
    # As declared again: the parameter from its value, the Fir from a new draw.
    np.testing.assert_allclose(to_numpy(restored_gain.param), [2.0])
    assert not np.allclose(to_numpy(restored_fir.weights["kernel"].param), 5.0)


def test_a_linear_initializer_object_is_saved_as_its_config(tmp_path):
    x = Input("initializer_x", tw=1)
    linear = Linear(
        features=2,
        kernel=keras.initializers.Constant(0.5),
        bias=keras.initializers.Constant(-1.0),
        name="initializer_linear",
    )([x])
    model = Modely(
        "initializer", inputs=[x], outputs=[Output("initializer_out", linear)]
    ).build()
    model.save(tmp_path / "initializer", weights=False)

    restored = Modely.load(tmp_path / "initializer")
    restored_linear = next(node for node in restored._order if isinstance(node, Linear))

    np.testing.assert_allclose(
        to_numpy(restored_linear.weights["kernel"].param), np.full((1, 2), 0.5)
    )
    np.testing.assert_allclose(
        to_numpy(restored_linear.weights["bias"].param), [-1.0, -1.0]
    )


class _ScaledImpl(keras.layers.Layer):
    def __init__(self, factor, **kwargs):
        super().__init__(**kwargs)
        self.factor = factor

    def call(self, x):
        return x * keras.ops.convert_to_tensor(self.factor)


class _Scaled(Layer):
    """A custom layer whose setting, an array, is not JSON as given."""

    def __init__(self, factor, name=None):
        self._factor = np.asarray(factor, dtype=np.float32)
        super().__init__(name=name, factor=self._factor)

    def build_layer(self):
        return _ScaledImpl(self._factor.tolist(), name=self.name)

    def get_config(self):
        config = super().get_config()
        config["factor"] = self._factor.tolist()
        return config


def test_a_custom_layer_saves_through_the_configs_it_inherits(tmp_path):
    # The name comes from Node and the settings from Layer; the layer only
    # replaces the one that is not JSON, and loads with the from_config of
    # Layer and Node: made from its config, then called on its predecessor.
    x = Input("cascade_x", dim=2, tw=2)
    scaled = _Scaled([2.0, 3.0], name="cascade_scaled")(x)
    model = Modely(
        "cascade", inputs=[x], outputs=[Output("cascade_out", scaled)]
    ).build()
    assert scaled.get_config() == {"name": "cascade_scaled", "factor": [2.0, 3.0]}

    model.save(tmp_path / "cascade")
    restored = Modely.load(tmp_path / "cascade")
    values = {"cascade_x": np.arange(4.0, dtype=np.float32).reshape(1, 2, 2)}
    np.testing.assert_allclose(
        to_numpy(restored(values)["cascade_out"]), [[[0.0, 3.0], [4.0, 9.0]]]
    )


# ---------------------------------------------------------------------------
# Models saved in cascade: every model a model calls in a folder of its own
# ---------------------------------------------------------------------------


def _cascade_block(name):
    s = Input(f"{name}_s", tw=3)
    return Modely(
        name, inputs=[s], outputs=[Output(f"{name}_out", Fir(features=1)([s]))]
    )


def _window(seed=0):
    return np.random.default_rng(seed).normal(size=(2, 3, 1)).astype(np.float32)


def test_a_called_model_is_saved_in_a_folder_of_its_own(tmp_path):
    block = _cascade_block("cf_block").build()
    x = Input("cf_x", tw=3)
    gain = Parameter("cf_gain", value=[2.0])
    model = Modely(
        "cf_model", inputs=[x], outputs=[Output("cf_out", block([x]) * gain)]
    ).build()
    _randomize_trainable_weights(model)
    inputs = {"cf_x": _window()}
    _assert_round_trip(model, inputs, tmp_path)

    saved = tmp_path / "saved"
    assert sorted(p.name for p in (saved / "cf_block").iterdir()) == [
        "model.json",
        "model.weights.h5",
    ]
    loaded = Modely.load(saved)
    assert [m.name for m in loaded.models] == ["cf_block"]
    # The folder is the block, with the weights the model computes with.
    alone = Modely.load(saved / "cf_block")
    np.testing.assert_allclose(
        to_numpy(alone({"cf_block_s": inputs["cf_x"]})["cf_block_out"]),
        to_numpy(block({"cf_block_s": inputs["cf_x"]})["cf_block_out"]),
        rtol=1e-6,
    )
    # Reached by its name, as before saving.
    loaded.freeze("cf_block")
    assert [(p.name, p.trainable) for p in loaded.parameters] == [
        ("cf_gain", True),
        *((p.name, False) for p in block.parameters),
    ]


@pytest.mark.extended
def test_a_model_called_several_times_is_saved_once_and_loaded_as_one(tmp_path):
    block = _cascade_block("co_block").build()
    calls = [Input(f"co_x{i}", tw=3) for i in range(3)]
    total = block([calls[0]]) + block([calls[1]]) + block([calls[2]])
    model = Modely("co_model", inputs=calls, outputs=[Output("co_out", total)]).build()
    _randomize_trainable_weights(model)
    _assert_round_trip(model, {f"co_x{i}": _window(i) for i in range(3)}, tmp_path)

    saved = tmp_path / "saved"
    assert sorted(p.name for p in saved.iterdir() if p.is_dir()) == ["co_block"]
    loaded = Modely.load(saved)
    assert [m.name for m in loaded.models] == ["co_block"]


def test_a_called_model_built_only_by_its_caller_is_saved_with_its_weights(tmp_path):
    # Its weights are created by the caller's build, and saved in the
    # caller's file: the block is not built to be saved, its folder holds
    # its graph. Saved itself, it is built, keeping them.
    block = _cascade_block("cb_block")
    x = Input("cb_x", tw=3)
    model = Modely("cb_model", inputs=[x], outputs=[Output("cb_out", block([x]))])
    _randomize_trainable_weights(model.build())
    model.save(tmp_path / "cb_model")
    assert not block.built
    loaded = Modely.load(tmp_path / "cb_model")
    np.testing.assert_allclose(
        to_numpy(loaded({"cb_x": _window()})["cb_out"]),
        to_numpy(model({"cb_x": _window()})["cb_out"]),
        rtol=1e-6,
    )

    block.save(tmp_path / "cb_block")
    alone = Modely.load(tmp_path / "cb_block")
    np.testing.assert_allclose(
        to_numpy(alone({"cb_block_s": _window()})["cb_block_out"]),
        to_numpy(model({"cb_x": _window()})["cb_out"]),
        rtol=1e-6,
    )


def test_an_input_a_model_reads_and_gives_its_block_is_one_input_once_loaded(tmp_path):
    # The caller gives z to the block, which declares it, and reads it too:
    # saved in both folders it has to come back as one Input.
    z, s = Input("cu_z", tw=1), Input("cu_s", tw=3)
    block = Modely(
        "cu_block", inputs=[s, z], outputs=[Output("cu_bo", Fir(features=1)([s]) + z)]
    ).build()
    x = Input("cu_x", tw=3)
    model = Modely(
        "cu_model", inputs=[x, z], outputs=[Output("cu_out", block([x, z]) * z)]
    ).build()
    _randomize_trainable_weights(model)
    inputs = {"cu_x": _window(), "cu_z": _window(1)[:, :1]}
    _assert_round_trip(model, inputs, tmp_path)
    loaded = Modely.load(tmp_path / "saved")
    assert [node.name for node in loaded._train_inputs] == ["cu_x", "cu_z"]


def test_parameters_of_one_name_keep_their_order_once_loaded(tmp_path):
    # Inlined, a block's Parameters used to come back in another order, and
    # parameters[name] picked another one of that name.
    xi, ki = Input("x", tw=3), Parameter("k", value=[2.0])
    inner = Modely(
        "cn_inner", inputs=[xi], outputs=[Output("y", Fir(features=1)([xi]) * ki)]
    ).build()
    xo, ko = Input("x", tw=3), Parameter("k", value=[10.0])
    model = Modely(
        "cn_model",
        inputs=[xo],
        outputs=[Output("total", inner([xo]) + TimeSelect(-1)(xo) * ko)],
    ).build()
    model.save(tmp_path / "cn_model")
    loaded = Modely.load(tmp_path / "cn_model")

    assert [p.name for p in loaded.parameters] == [p.name for p in model.parameters]
    # Two Parameters of one name are picked by their index, the same once
    # loaded.
    for parameters in (model.parameters, loaded.parameters):
        first, second = [i for i, p in enumerate(parameters) if p.name == "k"]
        np.testing.assert_allclose(to_numpy(parameters[first].param), [10.0])
        np.testing.assert_allclose(to_numpy(parameters[second].param), [2.0])


def test_a_model_called_in_a_loop_body_and_outside_is_one_model_once_loaded(tmp_path):
    gain = Parameter("cl_gain", value=[0.5])
    f = Input("cl_f", tw=1)
    scaled = Modely("cl_scaled", inputs=[f], outputs=[Output("cl_so", f * gain)])
    state, push = Input("cl_state", tw=1), Input("cl_push", tw=1)
    next_state = Output("cl_next", state + scaled([push]))
    body = Modely("cl_body", inputs=[state, push], outputs=[next_state]).build()
    start, pushes = Input("cl_start", tw=1), Input("cl_pushes", seq=4, tw=1)
    rollout = Loop(f=body, feedback={state: next_state}, init={state: start})(
        {push: pushes}
    )
    model = Modely(
        "cl_model",
        inputs=[start, pushes],
        outputs=[Output("cl_roll", rollout), Output("cl_once", scaled([start]))],
    ).build()
    inputs = {
        "cl_start": np.ones((2, 1, 1), np.float32),
        "cl_pushes": np.ones((2, 4, 1, 1), np.float32),
    }
    _assert_round_trip(model, inputs, tmp_path)

    saved = tmp_path / "saved"
    folders = sorted(str(p.relative_to(saved)) for p in saved.rglob("*") if p.is_dir())
    assert len(folders) == 3 and "cl_scaled" in folders
    loaded = Modely.load(saved)
    assert [m.name for m in loaded.models] == [m.name for m in model.models]
    # One model, so one gain: changing it changes both of its calls.
    loaded.models["cl_scaled"].parameters["cl_gain"].assign([1.0])
    result = loaded(dict(inputs))
    np.testing.assert_allclose(to_numpy(result["cl_once"]).ravel(), [1.0, 1.0])
    np.testing.assert_allclose(
        to_numpy(result["cl_roll"])[0].ravel(), [2.0, 3.0, 4.0, 5.0]
    )


# ---------------------------------------------------------------------------
# Fir and Linear computing with Parameters as kernel and bias
# ---------------------------------------------------------------------------


def _parameter_weights_model():
    """A Fir and a Linear whose kernels and biases are all Parameters."""
    x = Input("weights_x", dim=2, tw=3)
    parameters = [
        Parameter(
            "weights_fir_kernel", value=[[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]], tw=3
        ),
        Parameter("weights_fir_bias", value=[0.1, -0.2]),
        Parameter("weights_linear_kernel", value=[[1.0, 2.0], [3.0, 4.0]]),
        Parameter("weights_linear_bias", value=[0.5, -0.5]),
    ]
    fir = Fir(features=1, kernel=parameters[0], bias=parameters[1], name="weights_fir")(
        [x]
    )
    linear = Linear(
        features=2,
        kernel=parameters[2],
        bias=parameters[3],
        name="weights_linear",
    )([fir])
    model = Modely(
        "weights_model", inputs=[x], outputs=[Output("weights_out", linear)]
    ).build()
    return model, parameters


# Two elements of three samples each: [[0, 0.25, 0.5], [0.75, 1, 1.25]].
_WEIGHTS_INPUTS = {
    "weights_x": np.arange(6, dtype=np.float32).reshape(1, 2, 3).transpose(0, 2, 1)
    / 4.0
}


def _as_if_trained(parameters):
    """Move every Parameter away from its declared value, as training would."""
    for parameter in parameters:
        assert parameter.param is not None
        parameter.param.assign(to_numpy(parameter.param) * 2.0 + 0.1)  # type: ignore


def test_fir_and_linear_computing_with_parameters_save_load_and_export(tmp_path):
    model, parameters = _parameter_weights_model()
    declared = to_numpy(model(_WEIGHTS_INPUTS)["weights_out"])
    # Fir: [2.0 + 0.1, 2.25 - 0.2]; Linear: [2.1, 2.05] @ [[1, 2], [3, 4]] + bias.
    np.testing.assert_allclose(declared, [[[8.75, 11.9]]], rtol=1e-5)
    _as_if_trained(parameters)
    trained = to_numpy(model(_WEIGHTS_INPUTS)["weights_out"])
    assert not np.allclose(trained, declared)

    model.save(tmp_path / "weights")
    restored = Modely.load(tmp_path / "weights")
    assert graph_signature(restored) == graph_signature(model)
    np.testing.assert_allclose(
        to_numpy(restored(_WEIGHTS_INPUTS)["weights_out"]),
        trained,
        rtol=1e-5,
        atol=1e-5,
    )

    # Saved as the architecture alone, the Parameters come back as declared.
    model.save(tmp_path / "weights_architecture", weights=False)
    fresh = Modely.load(tmp_path / "weights_architecture")
    np.testing.assert_allclose(
        to_numpy(fresh(_WEIGHTS_INPUTS)["weights_out"]),
        declared,
        rtol=1e-5,
        atol=1e-5,
    )

    model.export_keras(tmp_path, "weights")
    imported = Modely.import_keras(tmp_path / "weights.keras")
    np.testing.assert_allclose(
        to_numpy(imported(_WEIGHTS_INPUTS)["weights_out"]),  # type: ignore
        trained,
        rtol=1e-5,
        atol=1e-5,
    )


def test_fir_and_linear_computing_with_parameters_export_to_onnx(tmp_path):
    pytest.importorskip("onnxruntime")
    model, parameters = _parameter_weights_model()
    _as_if_trained(parameters)
    expected = to_numpy(model(_WEIGHTS_INPUTS)["weights_out"])

    model.export_onnx(tmp_path, "weights")
    result = Modely.run_onnx(
        tmp_path / "weights.onnx", _WEIGHTS_INPUTS, return_dict=True
    )

    assert isinstance(result, dict)
    np.testing.assert_allclose(
        to_numpy(result["weights_out"]), expected, rtol=1e-5, atol=1e-5
    )


# ---------------------------------------------------------------------------
# Fuzzify with any layer, and the membership functions on their own
# ---------------------------------------------------------------------------


def _generalized_fuzzify_model():
    # Custom functions defined here, as a user would, not registered by hand.
    class Square(keras.layers.Layer):
        def call(self, x):
            return x * x

    x = Input("general_fuzzy_x", tw=1)
    squares = Fuzzify([0.0, 1.0], function=Square, name="general_fuzzy_square")([x])
    mixed = Fuzzify(
        [0.0, 0.5, 1.0],
        function=[Rectangular, Triangular, Gaussian],
        bounds=True,
        name="general_fuzzy_mixed",
    )([x])
    waves = Fuzzify([0.0, 1.0], function=Sin, name="general_fuzzy_sin")([x])
    bell = Gaussian(sigma=0.3, name="general_bell")([x - 0.2])
    leaning = Triangular(radius=(0.5, 1.0), name="general_leaning")([x - 0.5])
    return Modely(
        "general_fuzzy",
        inputs=[x],
        outputs=[
            Output("general_mixed", mixed),
            Output("general_waves", waves),
            Output("general_bell_out", bell),
            Output("general_leaning_out", leaning),
            Output("general_square", squares),
        ],
    ).build()


_GENERAL_OUTPUTS = (
    "general_mixed",
    "general_waves",
    "general_bell_out",
    "general_leaning_out",
    "general_square",
)


def test_generalized_fuzzify_saves_loads_and_exports_to_keras(tmp_path):
    model = _generalized_fuzzify_model()
    data = {
        "general_fuzzy_x": np.linspace(-0.5, 1.5, 9, dtype=np.float32).reshape(
            -1, 1, 1
        ),
    }
    before = model(data)

    model.save(tmp_path / "general_fuzzy")
    restored = Modely.load(tmp_path / "general_fuzzy")
    assert graph_signature(restored) == graph_signature(model)
    after = restored(data)
    model.export_keras(tmp_path, "general_fuzzy")
    imported = Modely.import_keras(tmp_path / "general_fuzzy.keras")
    exported = imported(data)  # type: ignore
    for name in _GENERAL_OUTPUTS:
        for result in (after, exported):
            np.testing.assert_allclose(
                to_numpy(result[name]), to_numpy(before[name]), rtol=1e-6, atol=1e-7
            )


def test_generalized_fuzzify_exports_to_onnx(tmp_path):
    pytest.importorskip("onnxruntime")
    model = _generalized_fuzzify_model()
    data = {
        "general_fuzzy_x": np.full((1, 1, 1), 0.8, dtype=np.float32),
    }
    before = model(data)

    model.export_onnx(tmp_path, "general_fuzzy")
    result = Modely.run_onnx(tmp_path / "general_fuzzy.onnx", data, return_dict=True)

    assert isinstance(result, dict)
    for name in _GENERAL_OUTPUTS:
        np.testing.assert_allclose(
            to_numpy(result[name]), to_numpy(before[name]), rtol=1e-5, atol=1e-6
        )


def test_fuzzify_sharing_a_keras_layer_saves_and_loads(tmp_path):
    # The instance was wrapped once per center, and the saved model could not
    # be loaded: "expected 1 variables, but received 0".
    class Scaled(keras.layers.Layer):
        def build(self, input_shape):
            self.gain = self.add_weight(shape=(), initializer="ones", name="gain")

        def call(self, x):
            return self.gain * x

    x = Input("scaled_fuzzy_x", tw=1)
    scaled = Scaled()
    model = Modely(
        "scaled_fuzzy",
        inputs=[x],
        outputs=[
            Output(
                "scaled_fuzzy_out",
                Fuzzify([0.0, 1.0, 2.0], function=scaled, normalize=False)([x]),
            )
        ],
    ).build()
    scaled.gain.assign(3.0)
    data = {"scaled_fuzzy_x": np.full((1, 1, 1), 2.0, dtype=np.float32)}

    model.save(tmp_path / "scaled_fuzzy")
    restored = Modely.load(tmp_path / "scaled_fuzzy")
    np.testing.assert_allclose(
        to_numpy(restored(data)["scaled_fuzzy_out"]).ravel(), [6.0, 3.0, 0.0]
    )


def _moving_centers_model():
    x = Input("moving_x", tw=1)
    u = Input("moving_u", tw=2)
    centers = Parameter("moving_centers", value=[0.0, 0.5, 1.0])
    computed = Fir(features=3, bias=False)(u)  # each sample its own
    middle = Parameter("moving_middle", value=[0.4])
    # Widths trained with the model, as Parameters.
    width = Parameter("moving_width", value=[0.3, 0.6])
    sigma = Parameter("moving_sigma", value=[0.4])
    model = Modely(
        "moving",
        inputs=[x, u],
        outputs=[
            Output("moving_triangles", Fuzzify(centers, function=Triangular)([x])),
            Output("moving_bells", Fuzzify(centers, function=Gaussian)([x])),
            Output("moving_waves", Fuzzify(computed, function=Sin)([x])),
            Output(
                "moving_listed", Fuzzify([0.0, middle, 1.0], function=Triangular)([x])
            ),
            Output(
                "moving_bounded",
                Fuzzify(computed, function=Triangular, bounds=True)([x]),
            ),
            Output(
                "moving_inner",
                Fuzzify([0.0, middle, 1.0], function=Gaussian, bounds=(0.2, 0.9))([x]),
            ),
            Output(
                "moving_widths",
                Fuzzify(centers, function=Triangular(radius=width))([x]),
            ),
            Output("moving_sigma_out", Gaussian(sigma=sigma)([x - 0.5])),
        ],
    ).build()
    # As if trained: the centers and the widths moved from where they started.
    centers.assign(np.array([-0.2, 0.6, 1.3], dtype=np.float32))
    width.assign(np.array([0.5, 0.8], dtype=np.float32))
    sigma.assign(np.array([0.7], dtype=np.float32))
    return model


_MOVING_OUTPUTS = (
    "moving_triangles",
    "moving_bells",
    "moving_waves",
    "moving_listed",
    "moving_bounded",
    "moving_inner",
    "moving_widths",
    "moving_sigma_out",
)
_MOVING_DATA = {
    "moving_x": np.linspace(-0.5, 1.5, 5, dtype=np.float32).reshape(-1, 1, 1),
    "moving_u": np.linspace(-1.0, 1.0, 10, dtype=np.float32).reshape(5, 2, 1),
}


def test_moving_fuzzify_centers_save_load_and_export_to_keras(tmp_path):
    model = _moving_centers_model()
    before = model(_MOVING_DATA)

    model.save(tmp_path / "moving")
    restored = Modely.load(tmp_path / "moving")
    assert graph_signature(restored) == graph_signature(model)
    model.export_keras(tmp_path, "moving")
    imported = Modely.import_keras(tmp_path / "moving.keras")
    for result in (restored(_MOVING_DATA), imported(_MOVING_DATA)):  # type: ignore
        for name in _MOVING_OUTPUTS:
            np.testing.assert_allclose(
                to_numpy(result[name]), to_numpy(before[name]), rtol=1e-6, atol=1e-7
            )


@pytest.mark.slow
def test_moving_fuzzify_centers_export_to_onnx(tmp_path):
    pytest.importorskip("onnxruntime")
    model = _moving_centers_model()
    data = {name: values[1:2] for name, values in _MOVING_DATA.items()}
    before = model(data)

    model.export_onnx(tmp_path, "moving")
    result = Modely.run_onnx(tmp_path / "moving.onnx", data, return_dict=True)

    assert isinstance(result, dict)
    for name in _MOVING_OUTPUTS:
        np.testing.assert_allclose(
            to_numpy(result[name]), to_numpy(before[name]), rtol=1e-5, atol=1e-6
        )


def test_onnx_outputs_of_one_shape_keep_their_names(tmp_path):
    # Once swapped on torch: its exporter drops the names and writes the
    # outputs in the order of their names, which were paired off in the order
    # they were declared.
    pytest.importorskip("onnxruntime")
    x = Input("same_shape_x", tw=1)
    names = ["zeta", "alpha", "mid", "beta"]
    model = Modely(
        "same_shape",
        inputs=[x],
        outputs=[
            Output(name, x * float(index + 1)) for index, name in enumerate(names)
        ],
    ).build()

    model.export_onnx(tmp_path, "same_shape")
    result = Modely.run_onnx(
        tmp_path / "same_shape.onnx",
        {"same_shape_x": np.ones((1, 1, 1), dtype=np.float32)},
        return_dict=True,
    )

    assert isinstance(result, dict)
    for index, name in enumerate(names):
        np.testing.assert_allclose(to_numpy(result[name]).ravel(), [index + 1.0])

    # Listed as model.outputs lists them: the exporters sort them by name.
    listed = Modely.run_onnx(
        tmp_path / "same_shape.onnx",
        {"same_shape_x": np.ones((1, 1, 1), dtype=np.float32)},
    )
    assert [float(to_numpy(value).ravel()[0]) for value in listed] == [
        1.0,
        2.0,
        3.0,
        4.0,
    ]


def test_a_loaded_model_reads_the_window_the_saved_one_read(tmp_path):
    # The saved graph has the outputs alone, which read 3 samples; the model
    # was built reading 5 for its minimizer, and the loaded one reads the same
    # data as it did.
    x = Input("saved_window_x", tw=5)
    out = Output("saved_window_out", Fir(features=1)(TimeRange(2, 5)(x)))
    model = Modely("saved_window", inputs=[x], outputs=[out])
    model.minimize("fit", out, Fir(features=1)(x))
    model.build()
    data = {
        "saved_window_x": np.random.default_rng(0)
        .normal(size=(2, 5, 1))
        .astype(np.float32)
    }

    model.save(tmp_path / "saved_window")
    restored = Modely.load(tmp_path / "saved_window")
    assert restored._train_inputs[0].past == 5
    np.testing.assert_allclose(
        to_numpy(restored(data)["saved_window_out"]),
        to_numpy(model(data)["saved_window_out"]),
        rtol=1e-6,
    )


@pytest.mark.extended
def test_a_parameter_read_by_several_models_loads_as_one(tmp_path):
    # Read by a Loop body, by a block and by the outer model, the gain (and
    # the kernel of the Fir both use) is one object, written in the file of
    # each model; it was loaded as one object per file.
    gain = Parameter("one_gain", value=2.0)
    fir = Fir(features=1, bias=False, name="one_fir")
    s = Input("one_s", tw=1)
    body = Modely(
        "one_body",
        inputs=[s],
        outputs=[Output("one_next", s * gain + fir(s))],
    ).build()
    a, c = Input("one_a", seq=3, tw=1), Input("one_c", tw=1)
    loop = Loop(f=body, feedback={s: "one_next"}, init={s: a})()
    model = Modely(
        "one_model",
        inputs=[a, c],
        outputs=[
            Output("one_loop", loop),
            Output("one_block", body([c])),
            Output("one_out", c * gain + fir(c)),
        ],
    ).build()
    assert [p.name for p in model.parameters] == ["one_gain", "one_fir_kernel"]
    data = {
        "one_a": np.full((2, 3, 1, 1), 0.5, dtype=np.float32),
        "one_c": np.full((2, 1, 1), 1.5, dtype=np.float32),
    }

    model.save(tmp_path / "one")
    restored = Modely.load(tmp_path / "one")
    assert [p.name for p in restored.parameters] == ["one_gain", "one_fir_kernel"]
    loaded_gain = restored.parameters[0]
    loaded_loop = next(node for node in restored._order if isinstance(node, Loop))
    assert any(node is loaded_gain for node in loaded_loop._model._order)
    for name in ("one_loop", "one_block", "one_out"):
        np.testing.assert_allclose(
            to_numpy(restored(data)[name]), to_numpy(model(data)[name]), rtol=1e-6
        )

    # Frozen once, it is frozen everywhere, and saved so.
    loaded_gain.freeze()
    restored.save(tmp_path / "two")
    again = Modely.load(tmp_path / "two")
    assert [p.trainable for p in again.parameters] == [False, True]


# ---------------------------------------------------------------------------
# Keras export of models whose weights are reached from several Keras graphs
# ---------------------------------------------------------------------------


def _keras_two_loops():
    s = Input("ks2_s", tw=1)
    nxt = Output("ks2_next", Linear(features=1, name="ks2_lin")(s))
    body = Modely("ks2_body", inputs=[s], outputs=[nxt]).build()
    a = Input("ks2_a", seq=3, tw=1)
    rolled = Loop(f=body, feedback={s: nxt}, collect=False, init={s: a})()
    fixed = Loop(f=body, feedback={s: nxt}, collect=False, init={s: a}, seq=2)()
    model = Modely(
        "ks2", inputs=[a], outputs=[Output("ks2_o1", rolled), Output("ks2_o2", fixed)]
    ).build()
    return model, {"ks2_a": (2, 3, 1, 1)}


def _keras_parameter_inside_and_outside():
    gain = Parameter("ksp_gain", value=1.5)
    s = Input("ksp_s", tw=1)
    body = Modely(
        "ksp_body", inputs=[s], outputs=[Output("ksp_next", s * gain)]
    ).build()
    a = Input("ksp_a", seq=3, tw=1)
    loop = Loop(f=body, feedback={s: "ksp_next"}, init={s: a})()
    model = Modely(
        "ksp",
        inputs=[a],
        outputs=[Output("ksp_loop", loop), Output("ksp_out", a * gain)],
    ).build()
    return model, {"ksp_a": (2, 3, 1, 1)}


def _keras_block_and_loop():
    s = Input("ksb_s", tw=1)
    nxt = Output("ksb_next", Linear(features=1, name="ksb_lin")(s))
    body = Modely("ksb_body", inputs=[s], outputs=[nxt]).build()
    a, c = Input("ksb_a", seq=3, tw=1), Input("ksb_c", tw=1)
    loop = Loop(f=body, feedback={s: nxt}, init={s: a})()
    model = Modely(
        "ksb",
        inputs=[a, c],
        outputs=[Output("ksb_loop", loop), Output("ksb_block", body([c]))],
    ).build()
    return model, {"ksb_a": (2, 3, 1, 1), "ksb_c": (2, 1, 1)}


def _keras_two_differentiate():
    x = Input("ksd_x", tw=1)
    relation = Linear(features=1, name="ksd_lin")(x) ** 2
    model = Modely(
        "ksd",
        inputs=[x],
        outputs=[
            Output("ksd_first", Gradient(wrt=x)(relation)),
            Output("ksd_second", Gradient(order=2, wrt=x)(relation)),
        ],
    ).build()
    return model, {"ksd_x": (2, 1, 1)}


def _keras_loop_in_a_body():
    gain = Parameter("ksn_gain", value=0.9)
    si = Input("ksn_si", tw=1)
    inner = Modely(
        "ksn_inner", inputs=[si], outputs=[Output("ksn_inner_next", si * gain)]
    ).build()
    m = Input("ksn_m", tw=1)
    inner_loop = Loop(
        f=inner,
        feedback={si: "ksn_inner_next"},
        collect=False,
        init={si: m},
        seq=3,
    )()
    mid = Modely(
        "ksn_mid", inputs=[m], outputs=[Output("ksn_mid_out", inner_loop)]
    ).build()
    m0 = Input("ksn_m0", tw=1)
    outer = Loop(f=mid, feedback={m: "ksn_mid_out"}, init={m: m0}, seq=2)()
    model = Modely(
        "ksn",
        inputs=[m0],
        outputs=[Output("ksn_out", outer), Output("ksn_direct", m0 * gain)],
    ).build()
    return model, {"ksn_m0": (2, 1, 1)}


def _keras_stateful_and_custom_body():
    from nnodely import KerasFunction

    class Scale(keras.layers.Layer):
        def build(self, input_shape):
            self.k = self.add_weight(shape=(), initializer="ones", name="k")

        def call(self, x):
            return self.k * x

    scale = Scale()
    s, u = Input("ksk_s", tw=1), Input("ksk_u", tw=1)
    body = Modely(
        "ksk_body",
        inputs=[s, u],
        outputs=[
            Output(
                "ksk_next",
                KerasFunction(scale)([BatchNorm()(s)]) + u,
            )
        ],
    ).build()
    s0, us = Input("ksk_s0", tw=1), Input("ksk_us", seq=4, tw=1)
    loop = Loop(f=body, feedback={s: "ksk_next"}, init={s: s0})({u: us})
    model = Modely(
        "ksk",
        inputs=[s0, us],
        outputs=[
            Output("ksk_loop", loop),
            Output("ksk_scaled", KerasFunction(scale)([s0])),
        ],
    ).build()
    return model, {"ksk_s0": (2, 1, 1), "ksk_us": (2, 4, 1, 1)}


@pytest.mark.parametrize(
    "make",
    [
        _keras_two_loops,
        _keras_parameter_inside_and_outside,
        _keras_block_and_loop,
        _keras_two_differentiate,
        _keras_loop_in_a_body,
        _keras_stateful_and_custom_body,
    ],
)
def test_keras_export_of_weights_reached_from_several_graphs(make, tmp_path):
    # A Keras file once saved such a weight once but could not rebuild it:
    # "expected 1 variables, but received 0", or a broken graph at the call.
    model, shapes = make()
    rng = np.random.default_rng(0)
    # Values unlike any initializer (moving statistics included), so a
    # weight left at its initial value after the import would show. Constants
    # are left alone: a number's Constant is shared by every model.
    assert model._keras_inference_model is not None
    for weight in model._keras_inference_model.weights:
        if weight.trainable or "moving" in weight.name:
            weight.assign(rng.uniform(0.5, 1.5, size=weight.shape).astype("float32"))
    data = {
        name: rng.normal(size=shape).astype(np.float32)
        for name, shape in shapes.items()
    }
    before = model(data)

    model.export_keras(tmp_path, "shared")
    imported = Modely.import_keras(tmp_path / "shared.keras")
    after = imported(data)  # type: ignore[operator]
    for name, value in before.items():
        np.testing.assert_allclose(
            to_numpy(after[name]), to_numpy(value), rtol=1e-5, atol=1e-6
        )

    # Exported again from its nnodely save, it gives the same file back.
    model.save(tmp_path / "saved")
    Modely.load(tmp_path / "saved").export_keras(tmp_path, "reloaded")
    again = Modely.import_keras(tmp_path / "reloaded.keras")(data)  # type: ignore[operator]
    for name, value in before.items():
        np.testing.assert_allclose(
            to_numpy(again[name]), to_numpy(value), rtol=1e-5, atol=1e-6
        )


def test_keras_export_follows_a_dynamic_rollout(tmp_path):
    s, u = Input("ksdyn_s", tw=1), Input("ksdyn_u", tw=1)
    body = Modely(
        "ksdyn_body",
        inputs=[s, u],
        outputs=[Output("ksdyn_next", s * 0.5 + u)],
    ).build()
    s0, us = Input("ksdyn_s0", tw=1), Input("ksdyn_us", seq=-1, tw=1)
    loop = Loop(f=body, feedback={s: "ksdyn_next"}, init={s: s0})({u: us})
    model = Modely(
        "ksdyn", inputs=[s0, us], outputs=[Output("ksdyn_out", loop)]
    ).build()

    model.export_keras(tmp_path, "ksdyn")
    imported = Modely.import_keras(tmp_path / "ksdyn.keras")
    for steps in (2, 7):
        data = {
            "ksdyn_s0": np.ones((1, 1, 1), dtype=np.float32),
            "ksdyn_us": np.ones((1, steps, 1, 1), dtype=np.float32),
        }
        expected = to_numpy(model(data)["ksdyn_out"])
        assert expected.shape == (1, steps, 1, 1)
        np.testing.assert_allclose(
            to_numpy(imported(data)["ksdyn_out"]),  # type: ignore[operator]
            expected,
            rtol=1e-6,
        )


def test_an_input_read_directly_and_through_a_window_round_trips(tmp_path):
    ## Read directly x is its newest sample, whatever window the data holds
    x = Input("rt_direct_x", tw=3)
    taps = Parameter("rt_direct_taps", value=[[1.0], [10.0], [100.0]], tw=3)
    filtered = Fir(features=1, kernel=taps, bias=False)([x])
    model = Modely(
        "rt_direct",
        inputs=[x],
        outputs=[Output("rt_direct_out", TimeSelect(-1)(x) * 2.0 + filtered)],
    ).build()
    data = {"rt_direct_x": np.array([[[1.0], [2.0], [3.0]]], dtype=np.float32)}
    expected = [[[3.0 * 2.0 + 1.0 + 20.0 + 300.0]]]
    np.testing.assert_allclose(to_numpy(model(data)["rt_direct_out"]), expected)

    model.save(tmp_path / "saved")
    loaded = Modely.load(tmp_path / "saved")
    np.testing.assert_allclose(to_numpy(loaded(data)["rt_direct_out"]), expected)

    model.export_keras(tmp_path, "rt_direct")
    imported = Modely.import_keras(str(tmp_path / "rt_direct.keras"))
    np.testing.assert_allclose(
        to_numpy(imported(data)["rt_direct_out"]),  # type: ignore[index]
        expected,
    )


def test_a_parameter_declared_by_its_sizes_round_trips(tmp_path):
    ## Without tw, its variable holds the value as declared, (2, 3)
    x = Input("rt_sizes_x")
    gain = Parameter("rt_sizes_gain", dim=(2, 3))
    model = Modely(
        "rt_sizes", inputs=[x], outputs=[Output("rt_sizes_out", x * gain)]
    ).build()
    assert gain.shape.dimensions == ((), None, (2, 3))
    assert gain.param is not None and tuple(gain.param.shape) == (2, 3)

    model.save(tmp_path / "saved")
    loaded = Modely.load(tmp_path / "saved")
    data = {"rt_sizes_x": np.full((2, 1), 3.0, dtype=np.float32)}
    np.testing.assert_allclose(
        to_numpy(loaded(data)["rt_sizes_out"]),
        to_numpy(model(data)["rt_sizes_out"]),
    )


def test_options_given_as_members_save_as_their_strings(tmp_path):
    # Every option enum is a StrEnum: a model declared with its members saves
    # the strings a model declared with the strings saves, and loads back.
    x, g = nn.Input("opt_x", tw=4), nn.Input("opt_g", tw=1)
    integral = nn.IntegrateStep(method=nn.IntegrationMethod.EULER, dt=0.1)(x)
    curve = nn.Interpolation(
        [0.0, 1.0, 2.0], [0.0, 1.0, 4.0], mode=nn.InterpolationMode.POLYNOMIAL
    )(g)
    sets = nn.Fuzzify([0.0, 1.0], function=nn.MembershipName.GAUSSIAN)(g)
    model = nn.Modely(
        "options",
        inputs=[x, g],
        outputs=[
            nn.Output("opt_integral", integral),
            nn.Output("opt_curve", curve),
            nn.Output("opt_sets", sets),
        ],
    ).build()
    model.save(tmp_path / "options")
    saved = (tmp_path / "options" / "model.json").read_text()
    assert '"method": "euler"' in saved
    assert '"mode": "polynomial"' in saved
    for enum in ("IntegrationMethod", "InterpolationMode", "MembershipName"):
        assert enum not in saved

    data = {
        "opt_x": np.arange(4.0, dtype=np.float32).reshape(1, 4, 1),
        "opt_g": np.array([[[1.5]]], dtype=np.float32),
    }
    loaded = Modely.load(tmp_path / "options")
    _assert_same_outputs(
        {k: to_numpy(v) for k, v in loaded(data).items()},
        {k: to_numpy(v) for k, v in model(data).items()},
    )


# -----------------------------------------------------------------------------
# ONNX coverage: one model per block family, exported on the current backend
# -----------------------------------------------------------------------------
#
# Each is exported for 3 samples, its rollouts 4 steps long, and run by ONNX
# Runtime against the model. The batch of one is every other ONNX test's. A
# Gradient records the backward pass: torch refuses it, and tensorflow when
# tf2onnx has no ONNX operator for the gradient of a layer it differentiates.

_COVERAGE_STEPS = 4


@keras.saving.register_keras_serializable(package="nnodely_tests")
class CoverageSquarePlusOne(keras.layers.Layer):
    def call(self, x):
        return x * x + 1.0


def _cov_single(label, make, x=None):
    def build():
        node = x() if x is not None else nn.Input(f"{label}_x", dim=3, tw=2)
        return nn.Modely(
            label, inputs=[node], outputs=[nn.Output(f"{label}_y", make(node))]
        )

    return pytest.param(build, id=label)


def _cov_operators():
    x = nn.Input("cov_ops_x", dim=3, tw=2)
    p, c = (
        nn.Parameter("cov_ops_p", dim=3),
        nn.Constant("cov_ops_c", value=[1.0, 2.0, 3.0]),
    )
    a = (x * p + c - x / (c + 1.0)) ** 2.0 % 1.5
    return nn.Modely(
        "cov_ops",
        inputs=[x],
        outputs=[nn.Output("cov_ops_a", a), nn.Output("cov_ops_b", -x + abs(x - 0.5))],
    )


def _cov_eql_threshold():
    x = nn.Input("cov_eqlt_x", dim=3, tw=1)
    learner = nn.EquationLearner(
        ["sin", "multiply"], linear_out=nn.Linear(features=1), threshold=0.05
    )
    return nn.Modely(
        "cov_eqlt", inputs=[x], outputs=[nn.Output("cov_eqlt_y", learner(x))]
    )


def _cov_local_model():
    torque, gear = nn.Input("cov_lm_t", tw=4), nn.Input("cov_lm_g", tw=1)
    gears = nn.Fuzzify([0.0, 0.5, 1.0], function=nn.Triangular)(gear)
    out = nn.LocalModel(lambda cell: nn.Fir())(torque, gears)
    return nn.Modely(
        "cov_lm", inputs=[torque, gear], outputs=[nn.Output("cov_lm_y", out)]
    )


def _cov_runge_kutta_rollout():
    th, om = nn.Input("cov_rk_th", tw=1), nn.Input("cov_rk_om", tw=1)
    g = nn.Parameter("cov_rk_g", value=5.0)
    method = nn.IntegrationMethod.RUNGE_KUTTA_4
    th1 = nn.Integrate(dt=0.05, method=method, state=th)(om)
    om1 = nn.Integrate(dt=0.05, method=method, state=om)(-g * nn.Sin(th))
    return nn.Modely(
        "cov_rk",
        inputs=[th, om],
        outputs=[nn.Output("cov_rk_th1", th1), nn.Output("cov_rk_om1", om1)],
    ).loop()


def _cov_gradient(kind):
    def build():
        t = nn.Input(f"cov_grad_{kind}_t")
        hidden = nn.Linear(features=8)(t)
        if kind == "order2":
            u = nn.Sin(nn.Linear(features=1)(t))
            return nn.Modely(
                "cov_grad_order2",
                inputs=[t],
                outputs=[
                    nn.Output("cov_grad_order2_d2", nn.Gradient(order=2, wrt=t)(u))
                ],
            )
        activation = nn.Tanh if kind == "tanh" else nn.Sin
        u = nn.Linear(features=1)(activation(hidden))
        return nn.Modely(
            f"cov_grad_{kind}",
            inputs=[t],
            outputs=[
                nn.Output(f"cov_grad_{kind}_u", u),
                nn.Output(f"cov_grad_{kind}_du", nn.Gradient(wrt=t)(u)),
            ],
        )

    return pytest.param(build, id=f"gradient_{kind}")


def _cov_loop(kind):
    def build():
        s, u = nn.Input(f"cov_{kind}_s", tw=1), nn.Input(f"cov_{kind}_u", tw=1)
        body = nn.Modely(
            f"cov_{kind}_body",
            inputs=[s, u],
            outputs=[
                nn.Output(f"cov_{kind}_next", 0.9 * s + nn.Linear(features=1)(u)),
                nn.Output(f"cov_{kind}_obs", s * 2.0),
            ],
        ).build()
        seq = -1 if kind == "loop_dynamic" else _COVERAGE_STEPS
        s0 = nn.Input(f"cov_{kind}_s0", seq=seq, tw=1)
        us = nn.Input(f"cov_{kind}_us", seq=seq, tw=1)
        a, b = nn.Loop(
            f=body,
            feedback={s: f"cov_{kind}_next"},
            init={s: s0},
            collect=kind != "loop_last",
        )({u: us})
        return nn.Modely(
            f"cov_{kind}",
            inputs=[s0, us],
            outputs=[nn.Output(f"cov_{kind}_a", a), nn.Output(f"cov_{kind}_b", b)],
        )

    return pytest.param(build, id=kind)


def _cov_runge_kutta_loop():
    th, om = nn.Input("cov_ol_th", tw=1), nn.Input("cov_ol_om", tw=1)
    method = nn.IntegrationMethod.RUNGE_KUTTA_4
    th1 = nn.Integrate(dt=0.05, method=method, state=th)(om)
    om1 = nn.Integrate(dt=0.05, method=method, state=om)(-5.0 * nn.Sin(th))
    step = nn.Modely(
        "cov_ol_step",
        inputs=[th, om],
        outputs=[nn.Output("cov_ol_th1", th1), nn.Output("cov_ol_om1", om1)],
    )
    t0 = nn.Input("cov_ol_t0", seq=_COVERAGE_STEPS, tw=1)
    o0 = nn.Input("cov_ol_o0", seq=_COVERAGE_STEPS, tw=1)
    a, b = nn.Loop(f=step, init={"cov_ol_th": t0, "cov_ol_om": o0})()
    return nn.Modely(
        "cov_ol",
        inputs=[t0, o0],
        outputs=[nn.Output("cov_ol_a", a), nn.Output("cov_ol_b", b)],
    )


def _cov_rollout():
    acc, pos, vel = (nn.Input(f"cov_ml_{name}", tw=1) for name in ("acc", "pos", "vel"))
    vel_next = vel.feedback(nn.IntegrateStep(dt=0.1)(vel, acc))
    pos_next = pos.feedback(nn.IntegrateStep(dt=0.1)(pos, vel_next))
    return nn.Modely(
        "cov_ml",
        inputs=[acc, pos, vel],
        outputs=[nn.Output("cov_ml_p", pos_next), nn.Output("cov_ml_v", vel_next)],
    ).loop()


def _cov_rollout_layer_states():
    acc = nn.Input("cov_mls_acc", tw=1)
    v = nn.Integrate(dt=0.1, method=nn.IntegrationMethod.HEUN)(acc)
    d = nn.Derivative(dt=0.1)(acc)
    f = nn.Fir()(nn.Buffer(tw=3)(acc))
    outputs = [
        nn.Output("cov_mls_v", v),
        nn.Output("cov_mls_d", d),
        nn.Output("cov_mls_f", f),
    ]
    return nn.Modely("cov_mls", inputs=[acc], outputs=outputs).loop()


def _cov_block_called_twice():
    x = nn.Input("cov_bc_x", tw=3)
    block = nn.Modely(
        "cov_bc_block", inputs=[x], outputs=[nn.Output("cov_bc_f", nn.Fir()(x))]
    )
    y = nn.Input("cov_bc_y", tw=3)
    out = nn.Linear(features=2)(block(y)) + block(y * 2.0)
    return nn.Modely("cov_bc", inputs=[y], outputs=[nn.Output("cov_bc_out", out)])


_ELEMENTWISE = {
    "sin": nn.Sin,
    "cos": nn.Cos,
    "tan": nn.Tan,
    "asin": lambda x: nn.Asin(x * 0.5),
    "acos": lambda x: nn.Acos(x * 0.5),
    "atan": nn.Atan,
    "sinh": nn.Sinh,
    "cosh": nn.Cosh,
    "asinh": nn.Asinh,
    "acosh": lambda x: nn.Acosh(x + 1.5),
    "atanh": lambda x: nn.Atanh(x * 0.5),
    "exp": nn.Exp,
    "log": nn.Log,
    "log10": nn.Log10,
    "log2": nn.Log2,
    "sqrt": nn.Sqrt,
    "square": nn.Square,
    "floor": nn.Floor,
    "ceil": nn.Ceil,
    "round": nn.Round,
    "sign": lambda x: nn.Sign(x - 0.5),
    "deg2rad": nn.Deg2Rad,
    "rad2deg": nn.Rad2Deg,
    "negative": nn.Negative,
    "clamp": lambda x: nn.Clamp(min=0.3, max=0.7)(x),
    "maximum": lambda x: nn.Maximum([x, x * 0.0 + 0.5]),
    "minimum": lambda x: nn.Minimum([x, x * 0.0 + 0.5]),
    "atan2": lambda x: nn.Atan2([x, x + 1.0]),
    "relu": lambda x: nn.ReLU()(x - 0.5),
    "leaky_relu": lambda x: nn.LeakyReLU()(x - 0.5),
    "elu": lambda x: nn.ELU()(x - 0.5),
    "gelu": lambda x: nn.GELU()(x),
    "sigmoid": nn.Sigmoid,
    "tanh": nn.Tanh,
    "softplus": lambda x: nn.Softplus()(x),
    "swish": nn.Swish,
    "softmax": lambda x: nn.Softmax()(x),
    "softmax_last": lambda x: nn.Softmax(axis=-1)(x),
}

_ONNX_COVERAGE = [
    # Weights.
    _cov_single("cov_linear", lambda x: nn.Linear(features=2)(x)),
    _cov_single(
        "cov_linear_axis",
        lambda x: nn.Linear(features=4, axis=1)(x),
        lambda: nn.Input("cov_linear_axis_x", dim=(2, 3), tw=1),
    ),
    _cov_single(
        "cov_fir",
        lambda x: nn.Fir(features=2)(x),
        lambda: nn.Input("cov_fir_x", dim=2, tw=4),
    ),
    _cov_single(
        "cov_fir_shared",
        lambda x: nn.Fir(shared_kernel=True)(x),
        lambda: nn.Input("cov_fir_shared_x", dim=2, tw=4),
    ),
    _cov_single("cov_batchnorm", lambda x: nn.BatchNorm()(x)),
    _cov_single("cov_prelu", lambda x: nn.PReLU()(x - 0.5)),
    _cov_single(
        "cov_keras_function", lambda x: nn.KerasFunction(CoverageSquarePlusOne)(x)
    ),
    _cov_single(
        "cov_eql",
        lambda x: nn.EquationLearner(
            ["sin", "multiply", "exp"], linear_out=nn.Linear(features=1)
        )(x),
    ),
    pytest.param(_cov_eql_threshold, id="cov_eql_threshold"),
    # Values, operators and elementwise functions.
    pytest.param(_cov_operators, id="cov_operators"),
    *(_cov_single(f"cov_{name}", make) for name, make in _ELEMENTWISE.items()),
    # Reductions.
    _cov_single("cov_sum", lambda x: nn.Sum()(x)),
    _cov_single("cov_mean", lambda x: nn.Mean()(x)),
    _cov_single("cov_max", lambda x: nn.Max()(x)),
    _cov_single("cov_min", lambda x: nn.Min()(x)),
    _cov_single("cov_norm", lambda x: nn.Norm()(x)),
    _cov_single("cov_cross", lambda x: nn.Cross()([x, x * 2.0 + 1.0])),
    # Selecting and joining.
    _cov_single("cov_select", lambda x: Select(0)(x)),
    _cov_single("cov_range", lambda x: nn.Range(0, 2)(x)),
    _cov_single("cov_concatenate", lambda x: nn.Concatenate()([x, x])),
    _cov_single("cov_time_select", lambda x: nn.TimeSelect(-1)(x)),
    _cov_single(
        "cov_time_select_flat", lambda x: x - nn.TimeSelect(0, keep_tw=False)(x)
    ),
    _cov_single("cov_time_range", lambda x: nn.TimeRange(0, 1)(x)),
    _cov_single("cov_time_concatenate", lambda x: nn.TimeConcatenate()([x, x])),
    _cov_single("cov_time_reverse", lambda x: nn.TimeReverse(x)),
    *(
        _cov_single(
            f"cov_{name}",
            make,
            lambda name=name: nn.Input(f"cov_{name}_x", seq=4, tw=1),
        )
        for name, make in {
            "seq_select": lambda s: nn.SeqSelect(-1)(s),
            "seq_range": lambda s: nn.SeqRange(1, 3)(s),
            "seq_concatenate": lambda s: nn.SeqConcatenate()([s, s]),
            "seq_stack": lambda s: nn.SeqStack()([s, s]),
            "seq_reverse": lambda s: nn.SeqReverse()(s),
        }.items()
    ),
    # Fuzzy and lookup.
    *(
        _cov_single(
            f"cov_{name}", make, lambda name=name: nn.Input(f"cov_{name}_g", tw=1)
        )
        for name, make in {
            "fuzzify_triangular": lambda g: nn.Fuzzify(
                [0.0, 0.5, 1.0], function=nn.Triangular
            )(g),
            "fuzzify_gaussian": lambda g: nn.Fuzzify(
                [0.0, 0.5, 1.0], function=nn.Gaussian, normalize=True
            )(g),
            "fuzzify_rectangular": lambda g: nn.Fuzzify(
                [0.0, 0.5, 1.0], function=nn.Rectangular, bounds=True
            )(g),
            "fuzzify_moving": lambda g: nn.Fuzzify(
                nn.Parameter("cov_fuzzify_moving_c", value=[0.0, 0.5, 1.0]),
                function=nn.Triangular,
            )(g),
            "interpolation_linear": lambda g: nn.Interpolation(
                [0.0, 0.5, 1.0], [0.0, 2.0, 1.0]
            )(g),
            "interpolation_polynomial": lambda g: nn.Interpolation(
                [0.0, 0.5, 1.0], [0.0, 2.0, 1.0], mode="polynomial"
            )(g),
        }.items()
    ),
    pytest.param(_cov_local_model, id="cov_local_model"),
    # Calculus.
    *(
        _cov_single(
            f"cov_{name}", make, lambda name=name: nn.Input(f"cov_{name}_x", tw=5)
        )
        for name, make in {
            "derivative_step": lambda x: nn.DerivativeStep(dt=0.1)(0.0, x),
            "derivative_step_order2": lambda x: nn.DerivativeStep(dt=0.1, poly_order=2)(
                x
            ),
            "integrate_step": lambda x: nn.IntegrateStep(dt=0.1)(1.0, x),
            "integrate_step_dt_stream": lambda x: nn.IntegrateStep(
                dt=nn.TimeSelect(-1)(x)
            )(0.0, x),
        }.items()
    ),
    pytest.param(_cov_runge_kutta_rollout, id="cov_runge_kutta_rollout"),
    _cov_gradient("sin"),
    _cov_gradient("tanh"),
    _cov_gradient("order2"),
    # Recurrence.
    _cov_loop("loop_fixed"),
    _cov_loop("loop_last"),
    _cov_loop("loop_dynamic"),
    pytest.param(_cov_runge_kutta_loop, id="cov_runge_kutta_in_loop"),
    pytest.param(_cov_rollout, id="cov_rollout"),
    pytest.param(
        _cov_rollout_layer_states, id="cov_rollout_integrate_derivative_buffer"
    ),
    pytest.param(_cov_block_called_twice, id="cov_block_called_twice"),
]


@pytest.mark.slow
@pytest.mark.parametrize("build", _ONNX_COVERAGE)
def test_every_block_family_exports_to_onnx_on_this_backend(tmp_path, build, request):
    pytest.importorskip("onnxruntime")
    case = request.node.callspec.id
    model = build()
    if not model.built:
        model.build()
    backend = keras.backend.backend()
    if case.startswith("gradient") and backend == "torch":
        with pytest.raises(NotImplementedError, match="'torch' backend"):
            model.export_onnx(tmp_path, batch_size=3)
        return
    if case == "gradient_tanh" and backend == "tensorflow":
        with pytest.raises(NotImplementedError, match=r"\['TanhGrad'\]"):
            model.export_onnx(tmp_path, batch_size=3)
        assert not (tmp_path / f"{model.name}.onnx").exists()
        return

    dynamic = any(
        axis is None
        for tensor in model._keras_inference_model.inputs
        for axis in tensor.shape[1:]
    )
    model.export_onnx(tmp_path, batch_size=3, seq=_COVERAGE_STEPS if dynamic else None)
    rng = np.random.default_rng(0)
    data = {
        tensor.name: rng.uniform(
            0.1,
            0.9,
            (
                3,
                *(
                    _COVERAGE_STEPS if axis is None else axis
                    for axis in tensor.shape[1:]
                ),
            ),
        ).astype(np.float32)
        for tensor in model._keras_inference_model.inputs
    }
    actual = Modely.run_onnx(tmp_path / f"{model.name}.onnx", data, return_dict=True)
    expected = model(data)
    assert list(actual) == list(expected)
    for name in expected:
        np.testing.assert_allclose(
            actual[name],
            to_numpy(expected[name]),
            rtol=1e-4,
            atol=1e-4,  # type: ignore[index]
        )


def test_a_layer_set_with_numpy_numbers_saves_and_loads(tmp_path):
    # A NumPy number, as np.max(data) gives, is a number like a float or an
    # int: kept as one, it saves to JSON.
    x = nn.Input("numpy_x", dim=1, tw=3)
    streams = {
        "clamp": nn.Clamp(min=np.float32(0.0), max=np.float64(0.5))(x),  # type: ignore[arg-type]
        "relu": nn.ReLU(max_value=np.float32(0.5))(x),  # type: ignore[arg-type]
        "triangle": nn.Triangular(radius=np.float32(0.5))(x),  # type: ignore[arg-type]
        "select": nn.TimeSelect(idx=np.int64(-1))(x),  # type: ignore[arg-type]
        "fir": nn.Fir(features=np.int64(2), kernel="ones", bias=False)(x),  # type: ignore[arg-type]
        "integral": nn.IntegrateStep(dt=np.float32(0.5))(x),  # type: ignore[arg-type]
    }
    model = nn.Modely(
        "numpy_numbers",
        inputs=[x],
        outputs=[nn.Output(f"numpy_{key}", stream) for key, stream in streams.items()],
    ).build()
    data = {"numpy_x": np.array([[[0.25], [0.5], [1.0]]], dtype=np.float32)}
    before = {key: to_numpy(value) for key, value in model(data).items()}
    np.testing.assert_allclose(before["numpy_clamp"].ravel(), [0.25, 0.5, 0.5])
    np.testing.assert_allclose(before["numpy_fir"].ravel(), [1.75, 1.75])

    model.save(tmp_path / "numpy_numbers")
    after = nn.Modely.load(tmp_path / "numpy_numbers").build()(data)
    for key, value in before.items():
        np.testing.assert_allclose(to_numpy(after[key]), value)
