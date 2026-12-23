"""Every stream is laid out ``(batch, *tw, *dim)``.

A Parameter or a Constant is no exception: its value is repeated for every
sample of the batch, so the layers that slice, project or combine streams
read it the way they read an Input.
"""

import numpy as np

from conftest import to_numpy
from nnodely import (
    Concatenate,
    Constant,
    Exp,
    Fir,
    Input,
    Linear,
    Modely,
    Output,
    Parameter,
    Range,
    Select,
    Sum,
    TimeConcatenate,
    TimeRange,
    TimeSelect,
)

BATCH = 3


def _evaluate(name, streams, x):
    """The streams of a model over a batch of three samples of ``x``, which
    gives the model its batch even where a stream does not read it."""
    outputs = [Output(f"{name}_x", x)]
    outputs += [Output(key, stream) for key, stream in streams.items()]
    model = Modely(name, inputs=[x], outputs=outputs).build()
    values = np.arange(BATCH, dtype=np.float32).reshape(BATCH, 1, 1)
    result = model({x.name: values})
    return model, {key: to_numpy(result[key]) for key in streams}


def _repeated(sample):
    """``sample`` once per sample of the batch."""
    sample = np.asarray(sample, dtype=np.float32)
    return np.broadcast_to(sample, (BATCH, *sample.shape))


def test_a_parameter_and_a_constant_are_repeated_for_every_sample():
    x = Input("repeat_x", tw=1)
    parameter = Parameter("repeat_parameter", value=[1.0, 2.0, 3.0])
    constant = Constant("repeat_constant", value=[4.0, 5.0], tw=2)

    _, result = _evaluate("repeat", {"parameter": parameter, "constant": constant}, x)

    ## Without tw of its own, a value has no window
    np.testing.assert_allclose(result["parameter"], _repeated([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(result["constant"], _repeated([[4.0], [5.0]]))


def test_dim_slicing_of_a_parameter_selects_along_its_dim_axis():
    x = Input("dim_slice_x", tw=1)
    parameter = Parameter("dim_slice_parameter", value=[1.0, 2.0, 3.0])

    _, result = _evaluate(
        "dim_slice",
        {
            "select": Select(idx=1)([parameter]),
            "range": Range(start=0, end=2)([parameter]),
            "sum": Sum()([parameter]),
        },
        x,
    )

    np.testing.assert_allclose(result["select"], _repeated([2.0]))
    np.testing.assert_allclose(result["range"], _repeated([1.0, 2.0]))
    np.testing.assert_allclose(result["sum"], _repeated([6.0]))


def test_time_slicing_of_a_constant_selects_along_its_tw_axis():
    x = Input("time_slice_x", tw=1)
    constant = Constant("time_slice_constant", value=[1.0, 2.0, 3.0, 4.0], tw=4)

    _, result = _evaluate(
        "time_slice",
        {
            "last": TimeSelect(idx=-1)([constant]),
            "middle": TimeRange(start=1, end=3)([constant]),
        },
        x,
    )

    np.testing.assert_allclose(result["last"], _repeated([[4.0]]))
    np.testing.assert_allclose(result["middle"], _repeated([[2.0], [3.0]]))


def test_concatenation_joins_a_parameter_with_an_input_sample_by_sample():
    x = Input("join_x", tw=1)
    parameter = Parameter("join_parameter", value=[1.0, 2.0])
    window = Constant("join_window", value=[5.0, 6.0], tw=2)

    _, result = _evaluate(
        "join",
        {
            "dim": Concatenate()([x, parameter]),
            "tw": TimeConcatenate()([x, window]),
        },
        x,
    )

    samples = np.arange(BATCH, dtype=np.float32)
    np.testing.assert_allclose(
        result["dim"], [[[value, 1.0, 2.0]] for value in samples]
    )
    np.testing.assert_allclose(
        result["tw"], [[[value], [5.0], [6.0]] for value in samples]
    )


def test_linear_and_fir_project_a_parameter_like_an_input():
    x = Input("project_x", tw=1)
    vector = Parameter("project_vector", value=[1.0, 2.0, 3.0])
    window = Parameter("project_window", value=[1.0, 2.0, 3.0, 4.0], tw=4)
    matrix = Parameter("project_matrix", value=[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    linear = Linear(features=2, kernel=matrix, bias=False, name="project_linear")(
        [vector]
    )
    taps = Parameter("project_taps", value=np.ones(4), tw=4)
    fir = Fir(features=1, kernel=taps, bias=False, name="project_fir")([window])
    exp = Exp()([vector])

    model, _ = _evaluate("project", {"linear": linear, "fir": fir, "exp": exp}, x)
    values = np.zeros((BATCH, 1, 1), dtype=np.float32)
    result = {
        key: to_numpy(value) for key, value in model({"project_x": values}).items()
    }

    # [1, 2, 3] -> [1 + 3, 2 + 3]; the window sums to 10.
    np.testing.assert_allclose(result["linear"], _repeated([4.0, 5.0]))
    np.testing.assert_allclose(result["fir"], _repeated([[10.0]]))
    np.testing.assert_allclose(result["exp"], _repeated(np.exp([1.0, 2.0, 3.0])))


def test_division_and_power_keep_the_samples_apart():
    a = Input("apart_a", seq=4, tw=1)
    b = Input("apart_b", tw=1)
    # b, one sample, broadcasts along the sequence of a: one
    # value per sample.
    quotient = a / b
    power = a**b
    halved = a / 2.0
    model = Modely(
        "apart",
        inputs=[a, b],
        outputs=[
            Output("quotient", quotient),
            Output("power", power),
            Output("halved", halved),
        ],
    ).build()

    a_values = np.arange(1, 1 + BATCH * 4, dtype=np.float32).reshape(BATCH, 4, 1, 1)
    b_values = np.array([1.0, 2.0, 4.0], dtype=np.float32).reshape(BATCH, 1, 1)
    result = model({"apart_a": a_values, "apart_b": b_values})

    divisor = b_values.reshape(BATCH, 1, 1, 1)  # one per sample, along its sequence
    for name, expected in (
        ("quotient", a_values / divisor),
        ("power", a_values**divisor),
        ("halved", a_values / 2.0),
    ):
        value = to_numpy(result[name])
        assert value.shape == (BATCH, 4, 1, 1), name
        np.testing.assert_allclose(value, expected, rtol=1e-5, err_msg=name)


def test_a_dynamic_sequence_axis_survives_shape_inference():
    # A layer whose shape is probed with dummy zeros (elementwise, arithmetic,
    # a Parameter, a projection) keeps a dynamic sequence axis dynamic.
    x = Input("dynamic_shape_x", dim=2, seq=-1, tw=1)
    sample = x
    gain = Parameter("dynamic_shape_gain", value=2.0)
    streams = {
        "scaled": sample * 3.0,
        "gained": sample * gain,
        "squashed": Exp()([sample]),
        "projected": Linear(features=4)([sample]),
    }
    for stream in streams.values():
        assert stream.shape.dimensions[:2] == ((None,), 1)
    model = Modely(
        "dynamic_shape",
        inputs=[x],
        outputs=[
            Output(f"dynamic_shape_{name}", stream) for name, stream in streams.items()
        ],
    ).build()

    for steps in (2, 5):
        values = np.full((1, steps, 1, 2), 0.5, dtype=np.float32)
        result = model({"dynamic_shape_x": values})
        np.testing.assert_allclose(
            to_numpy(result["dynamic_shape_scaled"]), 1.5 * np.ones_like(values)
        )
        np.testing.assert_allclose(
            to_numpy(result["dynamic_shape_gained"]), np.ones_like(values)
        )
        np.testing.assert_allclose(
            to_numpy(result["dynamic_shape_squashed"]), np.exp(values), rtol=1e-6
        )
        assert to_numpy(result["dynamic_shape_projected"]).shape == (1, steps, 1, 4)


def test_only_the_dynamic_sequence_axes_become_dynamic_again():
    # A fixed sequence axis next to a dynamic one keeps its size.
    x = Input("mixed_seq_x", seq=(-1, 3), tw=1)
    doubled = x * 2.0
    assert doubled.shape.dimensions[:2] == ((None, 3), 1)
    fixed = Input("fixed_seq_x", seq=4, tw=1) * 2.0
    assert fixed.shape.dimensions[:2] == ((4,), 1)


def test_a_shape_prints_its_named_axes():
    # Once a bare (3, 10): three features of ten samples, or the other way round?
    assert repr(Input("named_x", dim=3, tw=10).shape) == "Shape(S=(), T=10, D=(3,))"
    assert (
        repr(Input("named_m", dim=(3, 2), seq=(-1, 4), tw=1).shape)
        == "Shape(S=(dyn, 4), T=1, D=(3, 2))"
    )
    window = Input("named_w", dim=2, tw=5)
    assert "shape=Shape(S=(), T=5, D=(2,))" in repr(window)


def test_a_stream_prints_its_class_name_and_shape():
    # Once ``name='rp_b', shape=Shape(...), )``: no class, a stray comma.
    assert (
        repr(Input("rp_b", tw=5))
        == "Input(name='rp_b', shape=Shape(S=(), T=5, D=(1,)))"
    )
    assert repr(Output("rp_o", Input("rp_c", dim=2))).startswith("Output(name='rp_o', ")


def test_concatenation_repeats_a_single_sample_along_a_window():
    x = Input("repeat_join_x", tw=3)
    parameter = Parameter("repeat_join_parameter", value=[7.0])
    joined = Concatenate()([x, parameter])
    assert joined.shape.dimensions == ((), 3, (2,))

    model = Modely(
        "repeat_join", inputs=[x], outputs=[Output("repeat_join_out", joined)]
    ).build()
    values = np.arange(6, dtype=np.float32).reshape(2, 3, 1)
    result = to_numpy(model({"repeat_join_x": values})["repeat_join_out"])
    np.testing.assert_allclose(
        result, np.concatenate([values, np.full((2, 3, 1), 7.0)], axis=-1)
    )
