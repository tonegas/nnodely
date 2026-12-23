import tempfile

import keras
import numpy as np
import pytest

from conftest import CONVERGED, to_numpy
from nnodely import (
    Buffer,
    Cos,
    DataLoader,
    Derivative,
    DerivativeStep,
    Gradient,
    Fir,
    Input,
    Integrate,
    IntegrateStep,
    IntegrationMethod,
    Linear,
    Loop,
    Modely,
    Output,
    Parameter,
    Sin,
    TimeConcatenate,
)
from nnodely.core.export import _traces_backward_pass
from nnodely import TimeRange, TimeSelect


@pytest.mark.extended
def test_derivate_wrt_input_and_time():
    x = Input("x", dim=1, tw=1)
    y = Input("y", dim=1, tw=1)
    x_last, y_last = x, y
    fun = Sin()(x_last) + y_last**2
    out_der_x = Gradient(order=1, wrt=x)(fun)
    out_der_y = Gradient(order=1, wrt=y)(fun)
    out_der_time = DerivativeStep(dt=0.1)(fun)

    out = Output("out", fun)
    outx = Output("outx", out_der_x)
    outy = Output("outy", out_der_y)
    out_time = Output("out_time", out_der_time)

    m = Modely(name="test", inputs=[x, y], outputs=[out, outx, outy, out_time])
    m.build()

    result = m(
        {
            "x": np.full((1, 1, 1), np.pi / 2, dtype=np.float32),
            "y": np.full((1, 1, 1), 3.0, dtype=np.float32),
        }
    )
    np.testing.assert_allclose(
        to_numpy(result["out"]),
        np.array(10.0, dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        to_numpy(result["outx"]),
        np.array(0.0, dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        to_numpy(result["outy"]),
        np.array(6.0, dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        to_numpy(result["out_time"]),
        np.array(100.0, dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
    )


def test_derivative_wrt_input_matches_analytic_over_a_batch():
    """Every sample of the batch is differentiated on its own: reverse mode
    sums over a relation's own axes, never across independent samples."""
    x = Input("batch_x", dim=1, tw=1)
    y = Input("batch_y", dim=1, tw=1)
    fun = Sin()(x) + y**2

    model = Modely(
        "derivative_batch_model",
        inputs=[x, y],
        outputs=[
            Output("fun", fun),
            Output("dx", Gradient(order=1, wrt=x)(fun)),
            Output("dy", Gradient(order=1, wrt=y)(fun)),
        ],
    ).build()

    x_values = np.array([0.0, np.pi / 2, 1.0, -2.0], dtype=np.float32).reshape(4, 1, 1)
    y_values = np.array([3.0, -1.0, 0.5, 2.0], dtype=np.float32).reshape(4, 1, 1)
    result = model({"batch_x": x_values, "batch_y": y_values})

    np.testing.assert_allclose(
        to_numpy(result["fun"]), np.sin(x_values) + y_values**2, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        to_numpy(result["dx"]), np.cos(x_values), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        to_numpy(result["dy"]), 2.0 * y_values, rtol=1e-5, atol=1e-5
    )


def test_derivative_wrt_input_second_order():
    x = Input("second_x", dim=1, tw=1)
    fun = Sin()(x) + x**3

    model = Modely(
        "derivative_second_order_model",
        inputs=[x],
        outputs=[
            Output("first", Gradient(order=1, wrt=x)(fun)),
            Output("second", Gradient(order=2, wrt=x)(fun)),
        ],
    ).build()

    values = np.array([0.5, 1.5, -1.0], dtype=np.float32).reshape(3, 1, 1)
    result = model({"second_x": values})

    np.testing.assert_allclose(
        to_numpy(result["first"]),
        np.cos(values) + 3.0 * values**2,
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        to_numpy(result["second"]),
        -np.sin(values) + 6.0 * values,
        rtol=1e-4,
        atol=1e-4,
    )


def test_derivative_wrt_input_nested_equals_second_order():
    """A derivative is itself a differentiable relation, so it can be fed
    back into another Gradient."""
    x = Input("nested_x", dim=1, tw=1)
    fun = x**3
    first = Gradient(order=1, wrt=x)(fun)

    model = Modely(
        "derivative_nested_model",
        inputs=[x],
        outputs=[
            Output("nested", Gradient(order=1, wrt=x)(first)),
            Output("direct", Gradient(order=2, wrt=x)(fun)),
        ],
    ).build()

    values = np.array([[[2.0]]], dtype=np.float32)
    result = model({"nested_x": values})

    np.testing.assert_allclose(
        to_numpy(result["nested"]), np.full((1, 1, 1), 12.0), rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(
        to_numpy(result["nested"]), to_numpy(result["direct"]), rtol=1e-4, atol=1e-4
    )


def test_derivative_wrt_input_through_a_trainable_layer():
    """Differentiation goes through the weights, not around them: a Fir over
    a window is a weighted sum, so its derivative is the weight of each sample
    and the result has the shape of the input's window."""
    x = Input("fir_x", dim=1, tw=3)
    fun = Fir(features=1)([x])
    derivative = Gradient(order=1, wrt=x)(fun)

    assert derivative.shape.tuple == (3, 1)

    model = Modely(
        "derivative_through_fir_model",
        inputs=[x],
        outputs=[Output("dx", derivative)],
    ).build()

    values = np.array([[[1.0], [2.0], [3.0]]], dtype=np.float32)
    result = to_numpy(model({"fir_x": values})["dx"])
    weights = to_numpy(fun.weights["kernel"].param).reshape(1, 3, 1)

    assert result.shape == (1, 3, 1)
    np.testing.assert_allclose(result, weights, rtol=1e-5, atol=1e-5)


def test_differentiate_through_a_linear_with_parameter_weights():
    # z = W^T s + b, so d(z0 + z1)/ds is the sum of each row of W.
    s = Input("dlin_s", dim=3, tw=1)
    W = Parameter("dlin_W", value=[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    b = Parameter("dlin_b", value=[5.0, 6.0])
    z = Linear(features=2, kernel=W, bias=b)(s)
    derivative = Gradient(wrt=s)(z)
    model = Modely(
        "dlin_model", inputs=[s], outputs=[Output("dlin_dz", derivative)]
    ).build()

    assert derivative.shape.tuple == (1, 3)
    values = np.array([1.0, 2.0, 3.0], dtype=np.float32).reshape(1, 1, 3)
    result = to_numpy(model({"dlin_s": values})["dlin_dz"])
    np.testing.assert_allclose(result.ravel(), [1.0, 1.0, 2.0], rtol=1e-5)


@pytest.mark.parametrize("block_first", [True, False])
def test_differentiate_in_a_block_differentiates_the_relation_of_each_call(
    block_first,
):
    # The function model was built once, in the first graph, and fed the
    # sources of every later relation: the call on 2c gave 3c, 21 where 42.
    a, b = Input("dcall_a", tw=1), Input("dcall_b", tw=1)
    weight = Parameter("dcall_w", value=[[3.0]])
    relation = Linear(features=1, kernel=weight, bias=False)(a) * b  # d/da = 3b
    derivative = Gradient(wrt=a)(relation)
    block = Modely(
        "dcall_block", inputs=[a, b], outputs=[Output("dcall_d", derivative)]
    )
    c = Input("dcall_c", tw=1)
    outer = Modely(
        "dcall_outer",
        inputs=[a, c],
        outputs=[
            Output("dcall_once", block([a, c])),
            Output("dcall_twice", block([a, c * 2.0])),
        ],
    )
    for model in (block, outer) if block_first else (outer, block):
        model.build()

    one = np.ones((1, 1, 1), np.float32)
    inner = block({"dcall_a": one, "dcall_b": one * 5.0})["dcall_d"]
    np.testing.assert_allclose(to_numpy(inner).ravel(), [15.0])
    result = outer({"dcall_a": one, "dcall_c": one * 7.0})
    np.testing.assert_allclose(to_numpy(result["dcall_once"]).ravel(), [21.0])
    np.testing.assert_allclose(to_numpy(result["dcall_twice"]).ravel(), [42.0])


@pytest.mark.slow
def test_differentiate_trains_a_parameter_kernel():
    # The derivative of k * x is k: one SGD step on (k - 3)^2 at lr 0.25 moves
    # the Parameter from 1 to 1 - 0.25 * 2 * (1 - 3) = 2.
    x = Input("dk_x", tw=1)
    k = Parameter("dk_k", value=[1.0], tw=1)
    derivative = Output(
        "dk_dx",
        Gradient(wrt=x)(Fir(features=1, kernel=k, bias=False)(x)),
    )
    model = Modely("dk_model", inputs=[x], outputs=[derivative])
    model.minimize("dk_slope", derivative, 3.0, loss="mse")
    model.build()

    data = DataLoader(model, source={"dk_x": np.ones((1, 1), dtype=np.float32)})
    model.train(data, epochs=1, batch_size=1, optimizer="sgd", lr=0.25, verbose=False)

    assert k.param is not None
    np.testing.assert_allclose(to_numpy(k.param).ravel(), [2.0], rtol=1e-5)


def test_derivative_between_layers_with_parameter_weights():
    # A Linear with Parameter weights before the derivative, a Fir after it:
    # 2x + 1 on [0, 1, 3, 6] is [1, 3, 7, 13], its slope over dt = 0.5 from a
    # zero start [2, 4, 8, 12], and the Fir keeps the newest slope.
    x = Input("dlay_x", tw=4)
    gain = Parameter("dlay_gain", value=[2.0])
    offset = Parameter("dlay_offset", value=[1.0])
    line = Linear(features=1, kernel=gain, bias=offset)(x)
    slope = DerivativeStep(dt=0.5)(line)
    newest = Parameter("dlay_newest", value=[0.0, 0.0, 0.0, 1.0], tw=4)
    last_slope = Fir(features=1, kernel=newest, bias=False)(slope)
    model = Modely(
        "dlay_model",
        inputs=[x],
        outputs=[Output("dlay_slope", slope), Output("dlay_last", last_slope)],
    ).build()

    result = model({"dlay_x": np.array([0.0, 1.0, 3.0, 6.0]).reshape(1, 4, 1)})
    np.testing.assert_allclose(
        to_numpy(result["dlay_slope"]).ravel(), [2.0, 4.0, 8.0, 12.0], rtol=1e-5
    )
    np.testing.assert_allclose(to_numpy(result["dlay_last"]).ravel(), [12.0])


def test_a_gradient_in_a_block_called_twice_in_a_loop_reads_the_state_of_its_call():
    # Each call keeps a state of its own, s and its copy s_2: the Gradient of
    # each call differentiates against the state of that call. P is one
    # Parameter, shared by both calls.
    u, s = Input("gl_u", tw=1), Input("gl_s", tw=1)
    p = Parameter("gl_p", value=[0.5])
    s.feedback(s + u + p, hidden=True)
    block = Modely(
        "gl_block", inputs=[u], outputs=[Output("gl_d", Gradient(wrt=s)(s * s))]
    )
    a, b = Input("gl_a", tw=1), Input("gl_b", tw=1)
    step = Modely(
        "gl_step",
        inputs=[a, b],
        outputs=[Output("gl_da", block([a])), Output("gl_db", block([b]))],
    )
    a_seq, b_seq = Input("gl_a_seq", seq=-1, tw=1), Input("gl_b_seq", seq=-1, tw=1)
    da, db = Loop(f=step)({a: a_seq, b: b_seq})
    model = Modely(
        "gl_model",
        inputs=[a_seq, b_seq],
        outputs=[Output("gl_oa", da), Output("gl_ob", db)],
    ).build()
    data = {"gl_a_seq": np.ones((1, 3, 1, 1)), "gl_b_seq": np.full((1, 3, 1, 1), 2.0)}

    # d(s^2)/ds = 2 s, s adding up a + p, and b + p.
    result = model(data)
    np.testing.assert_allclose(to_numpy(result["gl_oa"]).ravel(), [0.0, 3.0, 6.0])
    np.testing.assert_allclose(to_numpy(result["gl_ob"]).ravel(), [0.0, 5.0, 10.0])
    assert [parameter.name for parameter in model.parameters] == ["gl_p"]
    p.assign([1.0])
    result = model(data)
    np.testing.assert_allclose(to_numpy(result["gl_oa"]).ravel(), [0.0, 4.0, 8.0])
    np.testing.assert_allclose(to_numpy(result["gl_ob"]).ravel(), [0.0, 6.0, 12.0])


def test_a_gradient_in_a_block_called_twice_in_a_model_loop_reads_its_state():
    u, s = Input("gm_u", tw=1), Input("gm_s", tw=1)
    s.feedback(s + u, hidden=True)
    block = Modely(
        "gm_block", inputs=[u], outputs=[Output("gm_d", Gradient(wrt=s)(s * s))]
    )
    a, b = Input("gm_a", tw=1), Input("gm_b", tw=1)
    loop = (
        Modely(
            "gm_loop",
            inputs=[a, b],
            outputs=[Output("gm_da", block([a])), Output("gm_db", block([b]))],
        )
        .loop()
        .build()
    )
    result = loop({"gm_a": np.ones((1, 3, 1, 1)), "gm_b": np.full((1, 3, 1, 1), 2.0)})
    np.testing.assert_allclose(to_numpy(result["gm_da"]).ravel(), [0.0, 2.0, 4.0])
    np.testing.assert_allclose(to_numpy(result["gm_db"]).ravel(), [0.0, 4.0, 8.0])


def test_a_gradient_against_an_input_of_a_block_bound_by_a_call_raises():
    # Bound to z, x is no longer an input of the relation: z * z holds no
    # partial derivative against x, d/dx (x * y) = y, and none is guessed.
    x, y = Input("gb_x", tw=1), Input("gb_y", tw=1)
    block = Modely(
        "gb_block", inputs=[x, y], outputs=[Output("gb_d", Gradient(wrt=x)(x * y))]
    )
    z, w = Input("gb_z", tw=1), Input("gb_w", tw=1)
    for name, streams, inputs in (
        ("gb_zw", [z, w], [z, w]),
        ("gb_zz", [z, z], [z]),
        ("gb_e", [z + 1.0, w], [z, w]),
    ):
        model = Modely(
            name, inputs=inputs, outputs=[Output(f"{name}_o", block(streams))]
        )
        with pytest.raises(ValueError, match="does not depend on input 'gb_x'"):
            model.build()


def test_derivative_wrt_input_the_relation_does_not_read_raises():
    x = Input("unrelated_x", dim=1, tw=1)
    y = Input("unrelated_y", dim=1, tw=1)
    fun = Sin()(x)

    with pytest.raises(ValueError, match="does not depend on input"):
        Modely(
            "derivative_unrelated_model",
            inputs=[x],
            outputs=[Output("dy", Gradient(order=1, wrt=y)(fun))],
        ).build()


def test_derivative_wrt_time_keeps_the_window_length():
    """One derivative per sample of the window, each read from the samples up
    to it, so the result stays aligned with the signal."""
    dt = 0.1
    v = Input("time_window_v", dim=1, tw=4)
    fun = v
    derivative = DerivativeStep(dt=dt)(fun)

    assert derivative.shape.tuple == (4, 1)

    model = Modely(
        "derivative_time_window_model",
        inputs=[v],
        outputs=[Output("dt", derivative)],
    ).build()

    samples = np.array([1.0, 4.0, 9.0, 16.0], dtype=np.float32)
    result = to_numpy(model({"time_window_v": samples.reshape(1, 4, 1)})["dt"])

    expected = np.diff(np.concatenate([[0.0], samples])) / dt
    assert result.shape == (1, 4, 1)
    np.testing.assert_allclose(result, expected.reshape(1, 4, 1), rtol=1e-5)


def test_derivative_wrt_time_over_a_relation_and_a_batch():
    """f is any Stream, and every sample of the batch is differentiated on
    its own timeline."""
    dt = 0.5
    v = Input("time_batch_v", dim=1, tw=3)
    fun = v * 2.0

    model = Modely(
        "derivative_time_batch_model",
        inputs=[v],
        outputs=[Output("dt", DerivativeStep(dt=dt)(fun))],
    ).build()

    samples = np.array([[1.0, 2.0, 4.0], [0.0, -1.0, -3.0]], dtype=np.float32)
    values = samples.reshape(2, 3, 1)
    result = to_numpy(model({"time_batch_v": values})["dt"])

    scaled = 2.0 * samples
    expected = np.diff(np.pad(scaled, ((0, 0), (1, 0))), axis=1) / dt
    np.testing.assert_allclose(result, expected.reshape(2, 3, 1), rtol=1e-5)


def test_derivative_wrt_time_takes_a_missing_past_as_zero():
    """With no initial condition the sample before the window is zero, so a
    single-sample relation differentiates to f / dt."""
    dt = 0.1
    v = Input("time_single_v", dim=1, tw=1)

    model = Modely(
        "derivative_time_single_model",
        inputs=[v],
        outputs=[Output("dt", DerivativeStep(dt=dt)(v))],
    ).build()

    values = np.array([[[2.0]]], dtype=np.float32)
    result = to_numpy(model({"time_single_v": values})["dt"])
    np.testing.assert_allclose(result, np.full((1, 1, 1), 20.0), rtol=1e-5)


def test_derivative_wrt_time_reads_a_number_as_the_initial_condition():
    dt = 0.1
    v = Input("time_init_number_v", dim=1, tw=3)

    model = Modely(
        "derivative_time_init_number_model",
        inputs=[v],
        outputs=[
            Output("dt", DerivativeStep(dt=dt)(1.5, v)),
        ],
    ).build()

    samples = np.array([2.0, 3.0, 5.0], dtype=np.float32)
    result = to_numpy(model({"time_init_number_v": samples.reshape(1, 3, 1)})["dt"])

    expected = np.diff(np.concatenate([[1.5], samples])) / dt
    np.testing.assert_allclose(result, expected.reshape(1, 3, 1), rtol=1e-5)


def test_derivative_wrt_time_reads_a_stream_as_the_initial_condition():
    """The initial condition is a Stream like any other: here the state the
    window continues, so consecutive chunks of a trajectory join up instead
    of restarting from zero."""
    dt = 0.1
    v = Input("time_init_v", dim=1, tw=3)
    previous = Input("time_init_previous", dim=1, tw=1)

    model = Modely(
        "derivative_time_init_stream_model",
        inputs=[v, previous],
        outputs=[
            Output(
                "dt",
                DerivativeStep(dt=dt)(previous, v),
            )
        ],
    ).build()

    samples = np.array([[2.0, 3.0, 5.0], [1.0, 1.0, 0.0]], dtype=np.float32)
    initial = np.array([[1.0], [4.0]], dtype=np.float32)
    result = to_numpy(
        model(
            {
                "time_init_v": samples.reshape(2, 3, 1),
                "time_init_previous": initial.reshape(2, 1, 1),
            }
        )["dt"]
    )

    expected = np.diff(np.concatenate([initial, samples], axis=1), axis=1) / dt
    np.testing.assert_allclose(result, expected.reshape(2, 3, 1), rtol=1e-5)


def test_derivative_wrt_time_second_order():
    dt = 0.1
    v = Input("time_second_v", dim=1, tw=3)

    model = Modely(
        "derivative_time_second_model",
        inputs=[v],
        outputs=[Output("dt2", DerivativeStep(dt=dt)(DerivativeStep(dt=dt)(v)))],
    ).build()

    samples = np.array([1.0, 3.0, 8.0], dtype=np.float32)
    result = to_numpy(model({"time_second_v": samples.reshape(1, 3, 1)})["dt2"])

    padded = np.concatenate([[0.0, 0.0], samples])
    expected = (
        np.array([padded[i] - 2.0 * padded[i + 1] + padded[i + 2] for i in range(3)])
        / dt**2
    )
    np.testing.assert_allclose(result, expected.reshape(1, 3, 1), rtol=1e-5)


def test_derivative_wrt_time_second_order_repeats_a_single_init_sample():
    """Two first derivatives make the second: the inner one starts from the
    initial condition and the outer one from a rate at rest, which is the
    second difference reading the initial condition as both samples before the
    window."""
    dt = 0.1
    v = Input("time_second_init_v", dim=1, tw=2)

    model = Modely(
        "derivative_time_second_init_model",
        inputs=[v],
        outputs=[
            Output("dt2", DerivativeStep(dt=dt)(DerivativeStep(dt=dt)(2.0, v))),
        ],
    ).build()

    samples = np.array([2.0, 5.0], dtype=np.float32)
    result = to_numpy(model({"time_second_init_v": samples.reshape(1, 2, 1)})["dt2"])

    padded = np.concatenate([[2.0, 2.0], samples])
    expected = (
        np.array([padded[i] - 2.0 * padded[i + 1] + padded[i + 2] for i in range(2)])
        / dt**2
    )
    np.testing.assert_allclose(result, expected.reshape(1, 2, 1), rtol=1e-5)


def test_derivative_wrt_time_a_higher_poly_order_is_more_accurate():
    """poly_order=2 fits a parabola instead of a line, so it differentiates a
    quadratic trajectory exactly where the two-sample difference lags by half
    a step, with the same causality and one more sample of history."""
    dt = 0.1
    v = Input("time_accuracy_v", dim=1, tw=4)

    model = Modely(
        "derivative_time_accuracy_model",
        inputs=[v],
        outputs=[
            Output("two", DerivativeStep(dt=dt)(v)),
            Output(
                "bdf2",
                DerivativeStep(dt=dt, poly_order=2)(v),
            ),
        ],
    ).build()

    # x(t) = t^2 on the window, so the exact derivative is 2t.
    times = np.arange(4, dtype=np.float32) * dt
    samples = times**2
    result = model({"time_accuracy_v": samples.reshape(1, 4, 1)})

    exact = 2.0 * times
    two = to_numpy(result["two"]).reshape(4)
    bdf2 = to_numpy(result["bdf2"]).reshape(4)

    # Only the samples with a full history are comparable; the first ones read
    # the zero initial condition.
    np.testing.assert_allclose(bdf2[2:], exact[2:], rtol=1e-4, atol=1e-4)
    assert np.abs(two[2:] - exact[2:]).max() > 0.09  # a half step of lag


@pytest.mark.parametrize(
    "poly_order, weights",
    [(1, [-1.0, 1.0]), (2, [1.0, -4.0, 3.0]), (3, [-2.0, 9.0, -18.0, 11.0])],
)
def test_derivative_wrt_time_poly_order_is_the_backward_difference_of_that_order(
    poly_order, weights
):
    """poly_order is the degree of the polynomial through the poly_order + 1
    newest samples: the backward difference of that order, exact on a
    polynomial of that degree once the window holds its history."""
    dt = 0.1
    v = Input(f"time_bdf{poly_order}_v", dim=1, tw=6)
    model = Modely(
        f"derivative_time_bdf{poly_order}_model",
        inputs=[v],
        outputs=[Output("d", DerivativeStep(dt=dt, poly_order=poly_order)(v))],
    ).build()

    times = np.arange(6, dtype=np.float32) * dt
    samples = times**poly_order
    result = to_numpy(
        model({f"time_bdf{poly_order}_v": samples.reshape(1, 6, 1)})["d"]
    ).reshape(6)

    # The textbook weights, oldest first: (-1, 1), (1, -4, 3) / 2 and
    # (-2, 9, -18, 11) / 6, over dt.
    weights = np.array(weights) / np.array([1.0, 2.0, 6.0])[poly_order - 1]
    by_hand = [
        np.dot(weights, samples[i - poly_order : i + 1]) / dt
        for i in range(poly_order, 6)
    ]
    exact = poly_order * times[poly_order:] ** (poly_order - 1)
    np.testing.assert_allclose(result[poly_order:], by_hand, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(result[poly_order:], exact, rtol=1e-3, atol=1e-3)


def test_derivative_wrt_time_inverts_the_integral():
    """Differentiating and integrating are exact inverses on a window: the
    Euler rule sums exactly the increments the backward difference
    produced, so a physics residual written with both stays consistent. Both
    layers default their initial condition to zero, so the round trip returns
    the signal itself."""
    dt = 0.1
    v = Input("time_inverse_v", dim=1, tw=5)
    window = v
    derivative = DerivativeStep(dt=dt)(window)

    model = Modely(
        "derivative_time_inverse_model",
        inputs=[v],
        outputs=[Output("roundtrip", IntegrateStep(dt=dt)(derivative))],
    ).build()

    samples = np.array([2.0, 3.5, 3.0, 7.0, 11.0], dtype=np.float32)
    result = to_numpy(model({"time_inverse_v": samples.reshape(1, 5, 1)})["roundtrip"])
    np.testing.assert_allclose(result, samples.reshape(1, 5, 1), rtol=1e-4, atol=1e-4)


def test_derivative_step_one_sample_window_is_one_step():
    """A one-sample window differentiates a single interval, the step a
    recurrence takes: without an initial condition it reads zero before the
    sample, with one it reads the previous state; the second-order stencil
    reads the two samples before it."""
    dt = 0.1
    v = Input("step_v", dim=1, tw=1)
    state = Input("step_state", dim=1, tw=2)

    model = Modely(
        "derivative_step_model",
        inputs=[v, state],
        outputs=[
            Output("from_zero", DerivativeStep(dt=dt)(v)),
            Output("from_state", DerivativeStep(dt=dt)(TimeSelect(-1)(state), v)),
            Output("second", DerivativeStep(dt=dt, poly_order=2)(state, v)),
        ],
    ).build()

    result = model(
        {
            "step_v": np.full((1, 1, 1), 3.0, dtype=np.float32),
            "step_state": np.array([0.5, 1.0], dtype=np.float32).reshape(1, 2, 1),
        }
    )
    np.testing.assert_allclose(
        to_numpy(result["from_zero"]), np.full((1, 1, 1), 3.0 / dt), rtol=1e-5
    )
    # Read directly, the state is its newest sample, 1.0.
    np.testing.assert_allclose(
        to_numpy(result["from_state"]), np.full((1, 1, 1), (3.0 - 1.0) / dt), rtol=1e-5
    )
    np.testing.assert_allclose(
        to_numpy(result["second"]),
        np.full((1, 1, 1), (3 * 3.0 - 4 * 1.0 + 0.5) / (2 * dt)),
        rtol=1e-5,
    )


def test_derivative_wrt_time():
    v = Input("time_ignored_v", dim=1, tw=2)

    model = Modely(
        "derivative_time_explicit_model",
        inputs=[v],
        outputs=[Output("dt", DerivativeStep(dt=0.1)(v))],
    ).build()

    values = np.array([[[1.0], [2.0]]], dtype=np.float32)
    result = to_numpy(model({"time_ignored_v": values})["dt"])
    np.testing.assert_allclose(
        result, np.array([[[10.0], [10.0]]], dtype=np.float32), rtol=1e-5
    )


def test_derivative_wrt_time_in_a_multi_dimensional_relation():
    """Each feature is differentiated along its own tw axis, and a scalar
    initial condition applies to all of them."""
    dt = 0.1
    x = Input("time_multi_x", dim=3, tw=2)

    model = Modely(
        "derivative_time_multi_model",
        inputs=[x],
        outputs=[Output("dt", DerivativeStep(dt=dt)(1.0, x))],
    ).build()

    samples = np.array([[1.0, 2.0], [3.0, 3.0], [-1.0, 0.0]], dtype=np.float32)
    result = to_numpy(model({"time_multi_x": samples.T.reshape(1, 2, 3)})["dt"])

    expected = np.diff(np.pad(samples, ((0, 0), (1, 0)), constant_values=1.0), axis=1)
    assert result.shape == (1, 2, 3)
    np.testing.assert_allclose(result, expected.T.reshape(1, 2, 3) / dt, rtol=1e-5)


def test_derivative_wrt_time_rejects_invalid_arguments():
    dt = 0.1
    v = Input("time_invalid_v", dim=1, tw=3)
    x = Input("time_invalid_x", dim=1, tw=1)

    with pytest.raises(ValueError, match="poly_order"):
        DerivativeStep(dt=dt, poly_order=0)
    with pytest.raises(TypeError, match="poly_order"):
        DerivativeStep(dt=dt, poly_order=1.5)  # type: ignore[arg-type]
    # A second derivative is two first ones, and poly_order sets the samples.
    with pytest.raises(TypeError, match="unexpected keyword argument 'order'"):
        DerivativeStep(order=2, dt=dt)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="unexpected keyword argument 'window'"):
        DerivativeStep(dt=dt, window=3)  # type: ignore[call-arg]
    # Time arguments are not arguments of a derivative with respect to an Input.
    with pytest.raises(TypeError, match="unexpected keyword argument 'init'"):
        Gradient(order=1, wrt=x, init=0.0)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="unexpected keyword argument 'window'"):
        Gradient(order=1, wrt=x, window=3)  # type: ignore[call-arg]

    with pytest.raises(ValueError, match="init holds the samples before the first"):
        DerivativeStep(dt=dt)(TimeRange(1, 3)(v), v)
    with pytest.raises(ValueError, match="init has dim"):
        DerivativeStep(dt=dt)(Input("time_invalid_i", dim=2, tw=1), v)


def test_each_derivative_takes_only_its_own_kind_of_variable():
    # One class per variable: an Input for Gradient, the time step for DerivativeStep.
    x = Input("split_x", dim=1, tw=1)
    with pytest.raises(TypeError, match="use Derivative"):
        Gradient(order=1, wrt=0.1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="wrt"):
        Gradient(order=1)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="dt is a positive number"):
        DerivativeStep(dt=0.0)
    with pytest.raises(TypeError, match="dt is a positive number"):
        DerivativeStep(dt=x)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"order is an integer in \[1, 2\]"):
        Gradient(order=3, wrt=x)


def test_derivative_wrt_input_in_a_multi_dimensional_relation():
    """dim > 1 inputs keep their own axis: one derivative per feature."""
    x = Input("multi_x", dim=3, tw=1)
    fun = x**2

    model = Modely(
        "derivative_multi_dim_model",
        inputs=[x],
        outputs=[Output("dx", Gradient(order=1, wrt=x)(fun))],
    ).build()

    values = np.array([[[1.0, 2.0, 3.0]]], dtype=np.float32)
    result = to_numpy(model({"multi_x": values})["dx"])

    assert result.shape == (1, 1, 3)
    np.testing.assert_allclose(result, 2.0 * values, rtol=1e-5, atol=1e-5)


def _build_mixed_derivative_model(name):
    """One model exercising both modes at once, including the tw
    derivative's configuration (init, window, poly_order), which has to
    survive a round trip like any other layer state."""
    x = Input(f"{name}_x", dim=1, tw=2)
    init = Input(f"{name}_init", dim=1, tw=1)
    fir = Fir(features=1, name=f"{name}_fir")
    # Different times are never multiplied: the Fir's one-sample output is
    # repeated along the two-sample window, as it used to be broadcast.
    filtered = fir([x])
    fun = Sin()(TimeConcatenate()([filtered, filtered]) * x)
    return (
        x,
        fir,
        Modely(
            name,
            inputs=[x, init],
            outputs=[
                Output("fun", fun),
                Output("dx", Gradient(order=1, wrt=x)(fun)),
                Output("dx2", Gradient(order=2, wrt=x)(fun)),
                Output(
                    "dt",
                    DerivativeStep(dt=0.1)(init, fun),
                ),
                Output(
                    "dt_smooth",
                    DerivativeStep(dt=0.1, poly_order=1)(fun),
                ),
            ],
        ),
    )


def test_derivative_save_load_round_trip(tmp_path):
    _, _, model = _build_mixed_derivative_model("derivative_save_model")
    model.build()

    values = np.array([[[0.4], [1.3]]], dtype=np.float32)
    inputs = {
        "derivative_save_model_x": values,
        "derivative_save_model_init": np.array([[[0.7]]], dtype=np.float32),
    }
    expected = {name: to_numpy(value) for name, value in model(inputs).items()}

    path = tmp_path / "derivative_model"
    model.save(path)
    restored = Modely.load(path)

    result = restored(inputs)
    for name, value in expected.items():
        np.testing.assert_allclose(to_numpy(result[name]), value, rtol=1e-5, atol=1e-5)


@pytest.mark.extended
def test_derivative_export_keras_round_trip(tmp_path):
    _, _, model = _build_mixed_derivative_model("derivative_keras_model")
    model.build()

    values = np.array([[[0.4], [1.3]]], dtype=np.float32)
    inputs = {
        "derivative_keras_model_x": values,
        "derivative_keras_model_init": np.array([[[0.7]]], dtype=np.float32),
    }
    expected = {name: to_numpy(value) for name, value in model(inputs).items()}

    path = tmp_path / "derivative_export.keras"
    model.export_keras(tmp_path, "derivative_export")
    restored = Modely.import_keras(path)

    result = restored(inputs, training=False)  # type: ignore
    for name, value in expected.items():
        np.testing.assert_allclose(to_numpy(result[name]), value, rtol=1e-5, atol=1e-5)


def test_derivative_export_onnx(tmp_path):
    """A differentiated graph carries its backward pass into ONNX."""
    _, _, model = _build_mixed_derivative_model("derivative_onnx_model")
    model.build()

    values = np.array([[[0.4], [1.3]]], dtype=np.float32)
    inputs = {
        "derivative_onnx_model_x": values,
        "derivative_onnx_model_init": np.array([[[0.7]]], dtype=np.float32),
    }
    expected = {name: to_numpy(value) for name, value in model(inputs).items()}

    if keras.backend.backend() == "torch":
        # Torch traces a forward pass only, so it cannot record the backward
        # pass this graph evaluates, and says so instead of writing a model
        # whose gradient operators no runtime implements.
        with pytest.raises(NotImplementedError, match="torch"):
            model.export_onnx(tmp_path, "derivative_export")
        return

    model.export_onnx(tmp_path, "derivative_export")
    path = tmp_path / "derivative_export.onnx"
    result = Modely.run_onnx(str(path), inputs, return_dict=True)
    for name, value in expected.items():
        np.testing.assert_allclose(result[name], value, rtol=1e-4, atol=1e-4)  # type: ignore


def test_derivative_wrt_time_exports_as_ordinary_arithmetic():
    """Only automatic differentiation records a backward pass: the finite
    difference is ordinary arithmetic, which every backend exports."""
    v = Input("onnx_time_v", dim=1, tw=2)
    time_model = Modely(
        "derivative_time_onnx_model",
        inputs=[v],
        outputs=[Output("dt", DerivativeStep(dt=0.1)(v))],
    ).build()

    x = Input("onnx_grad_x", dim=1, tw=1)
    fun = Sin()(x)
    gradient_model = Modely(
        "derivative_grad_onnx_model",
        inputs=[x],
        outputs=[Output("dx", Gradient(order=1, wrt=x)(fun))],
    ).build()

    assert not _traces_backward_pass(time_model._keras_model)
    assert _traces_backward_pass(gradient_model._keras_model)

    with tempfile.TemporaryDirectory() as folder:
        time_model.export_onnx(folder, "derivative_time")
        path = f"{folder}/derivative_time.onnx"
        values = np.array([[[1.0], [2.0]]], dtype=np.float32)
        result = Modely.run_onnx(str(path), {"onnx_time_v": values}, return_dict=True)
        np.testing.assert_allclose(
            result["dt"],  # type: ignore
            np.array([[[10.0], [10.0]]], dtype=np.float32),
            rtol=1e-5,
        )


@pytest.mark.slow
def test_train_through_a_derivative():
    """Gradients reach the weights through the differentiation itself: the
    loss is written on d fun / d x, and only the Fir weight can move it.
    For a single-sample Fir the derivative *is* the weight, so it must
    converge to the target."""
    x = Input("dtrain_x", dim=1, tw=1)
    fun = Fir(features=1, bias=False, name="dtrain_fir")([x])
    derivative = Output("dx", Gradient(order=1, wrt=x)(fun))

    model = Modely("derivative_train_model", inputs=[x], outputs=[derivative])
    model.minimize("slope", source=derivative, target=3.0, loss="mse")
    model.build()

    values = np.array([[[1.0]]], dtype=np.float32)
    before = float(to_numpy(model({"dtrain_x": values})["dx"]).ravel()[0])
    assert abs(before - 3.0) > 1e-3

    data = DataLoader(model, source={"dtrain_x": np.ones((16, 1), dtype=np.float32)})
    history = model.train(
        train_data=data, epochs=40, batch_size=4, lr=0.1, verbose=False, **CONVERGED
    )

    after = float(to_numpy(model({"dtrain_x": values})["dx"]).ravel()[0])
    assert abs(after - 3.0) < abs(before - 3.0)
    np.testing.assert_allclose(after, 3.0, rtol=1e-2, atol=1e-2)
    assert history.losses["loss"][-1] < history.losses["loss"][0]


def _build_pos_vel_integrators(name_suffix, dt, mass):
    """F=ma -> integrate once for velocity, again for position, entirely as
    blocks of one model: no separate rate Modely, no state input needed.

    A one-sample rate window is one integration step, so with init set to the
    current state each IntegrateStep *is* the state update, with no '+' around it.
    """
    force = Input(f"force_{name_suffix}", dim=1, tw=1)
    vel = Input(f"vel_{name_suffix}", dim=1, tw=1)
    pos = Input(f"pos_{name_suffix}", dim=1, tw=1)

    acc_rate = force / mass
    vel_next = IntegrateStep(method="euler", dt=dt, name=f"vel_next_{name_suffix}")(
        vel, acc_rate
    )

    # d(pos)/dt = vel (the current velocity, before this step's own update -
    # explicit Euler, not semi-implicit).
    pos_next = IntegrateStep(method="euler", dt=dt, name=f"pos_next_{name_suffix}")(
        pos, vel
    )

    return force, vel, pos, vel_next, pos_next


def test_integrate_pos_vel():
    """A single Euler step of both integrators against hand-computed values."""
    dt, mass = 0.1, 2.0
    force, vel, pos, vel_next, pos_next = _build_pos_vel_integrators("single", dt, mass)

    model = Modely(
        "pos_vel_model",
        inputs=[vel, pos, force],
        outputs=[Output("vel_out", vel_next), Output("pos_out", pos_next)],
    ).build()

    vel0, pos0, force0 = 1.0, 0.0, 4.0
    result = model(
        {
            vel.name: np.full((1, 1, 1), vel0, dtype=np.float32),
            pos.name: np.full((1, 1, 1), pos0, dtype=np.float32),
            force.name: np.full((1, 1, 1), force0, dtype=np.float32),
        }
    )

    acc0 = force0 / mass
    expected_vel = vel0 + dt * acc0
    expected_pos = pos0 + dt * vel0  # uses vel0 (old vel), matching explicit Euler

    np.testing.assert_allclose(
        to_numpy(result["vel_out"]),
        np.full((1, 1, 1), expected_vel, dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        to_numpy(result["pos_out"]),
        np.full((1, 1, 1), expected_pos, dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
    )


def _integrated(rate, dt, init=0.0):
    """The recurrence the layer implements: every sample integrates the
    interval that *ends* at it, starting from the value before the window."""
    return init + dt * np.cumsum(rate)


def test_integrate_one_sample_window_is_one_step():
    """A one-sample window integrates a single interval, which is the step a
    recurrence takes: without an initial condition it is the bare increment,
    with one it is the updated state."""
    dt = 0.1
    v = Input("v", dim=1, tw=1)
    state = Input("v_state", dim=1, tw=1)

    model = Modely(
        "integrate_euler_model",
        inputs=[v, state],
        outputs=[
            Output("increment", IntegrateStep(method="euler", dt=dt)(v)),
            Output(
                "updated",
                IntegrateStep(method="euler", dt=dt)(state, v),
            ),
        ],
    ).build()

    result = model(
        {
            "v": np.full((1, 1, 1), 3.0, dtype=np.float32),
            "v_state": np.full((1, 1, 1), 1.0, dtype=np.float32),
        }
    )
    np.testing.assert_allclose(
        to_numpy(result["increment"]), np.full((1, 1, 1), dt * 3.0), rtol=1e-5
    )
    np.testing.assert_allclose(
        to_numpy(result["updated"]), np.full((1, 1, 1), 1.0 + dt * 3.0), rtol=1e-5
    )


def test_integrate_a_window_by_the_euler_rule_only():
    """Over a window the rate is known at the samples only, and the stages of
    the other methods need it between them."""
    v = Input("v", dim=1, tw=2)
    with pytest.raises(ValueError, match="by the Euler rule only"):
        IntegrateStep(dt=0.1, method=IntegrationMethod.RUNGE_KUTTA_4)(v)
    one = IntegrateStep(dt=0.1, method=IntegrationMethod.RUNGE_KUTTA_4)(
        TimeSelect(-1)(v)
    )
    assert one.shape.tuple == (1, 1)


def test_integrate_over_arbitrary_layer_output():
    """The rate is any Stream, not only a raw Input window: e.g. a relation
    computed over one."""
    dt = 0.1
    v = Input("v", dim=1, tw=2)
    scaled = v * 2.0
    model = Modely(
        "integrate_arbitrary_layer_model",
        inputs=[v],
        outputs=[Output("integral", IntegrateStep(dt=dt)(scaled))],
    ).build()

    samples = np.array([2.0, 4.0], dtype=np.float32)
    result = to_numpy(model({"v": samples.reshape(1, 2, 1)})["integral"])
    np.testing.assert_allclose(
        result,
        _integrated(2.0 * samples, dt).reshape(1, 2, 1),
        rtol=1e-5,
        atol=1e-5,
    )


def test_integrate_accepts_any_window_length():
    """The rule is a property of the quadrature, not of the window: no length
    is required, and one sample is the bare Euler increment."""
    dt = 0.1
    v = Input("v", dim=1, tw=5)
    model = Modely(
        "integrate_any_window_model",
        inputs=[v],
        outputs=[
            Output("one", IntegrateStep(dt=dt)(TimeSelect(-1)(v))),
            Output("five", IntegrateStep(dt=dt)(v)),
        ],
    ).build()

    samples = np.array([1.0, 2.0, 3.0, 5.0, 8.0], dtype=np.float32)
    result = model({"v": samples.reshape(1, 5, 1)})

    assert to_numpy(result["five"]).shape == (1, 5, 1)
    np.testing.assert_allclose(to_numpy(result["one"]).ravel(), [dt * 8.0], rtol=1e-6)


def test_integrate_unknown_solver_raises():
    """The trapezoid and the rectangle are no methods any more: the rollout
    integrates a rate by its explicit Runge-Kutta methods."""
    for solver in ("trapezoidal", "rectangular", "rk4"):
        with pytest.raises(ValueError, match="method"):
            IntegrateStep(method=solver, dt=0.1)


def test_calculus_layers_default_dt_to_one():
    assert IntegrateStep()._dt == 1.0
    assert Integrate()._dt == 1.0
    assert DerivativeStep()._dt == 1.0
    assert Derivative()._dt == 1.0


def test_integrate_with_explicit_dt():
    v = Input("v", dim=1, tw=1)

    model = Modely(
        "integrate_explicit_dt_model",
        inputs=[v],
        outputs=[Output("integral", IntegrateStep(method="euler", dt=0.5)(v))],
    ).build()

    result = to_numpy(model({"v": np.array([[[2.0]]], dtype=np.float32)})["integral"])
    np.testing.assert_allclose(result, np.array([[[1.0]]], dtype=np.float32))


def test_integrate_rejects_the_rate_as_a_constructor_argument():
    """IntegrateStep is configured first and called on the rate, like every other
    layer."""
    v = Input("v", dim=1, tw=1)
    with pytest.raises(TypeError, match="configured first"):
        IntegrateStep(v, dt=0.1)  # type: ignore[arg-type]


def test_integrate_save_load_round_trip(tmp_path):
    dt = 0.1
    v = Input("v", dim=1, tw=2)
    model = Modely(
        "integrate_save_model",
        inputs=[v],
        outputs=[Output("integral", IntegrateStep(dt=dt)(v))],
    ).build()

    values = np.array([[[2.0], [4.0]]], dtype=np.float32)
    expected = model({"v": values})["integral"]

    path = tmp_path / "integrate_model"
    model.save(path)
    restored = Modely.load(path)

    np.testing.assert_allclose(
        to_numpy(restored({"v": values})["integral"]),
        to_numpy(expected),
        rtol=1e-5,
        atol=1e-5,
    )


def _integrate_export_model():
    dt = 0.1
    v = Input("v", dim=1, tw=1)
    model = Modely(
        "integrate_export_model",
        inputs=[v],
        outputs=[Output("integral", IntegrateStep(method="euler", dt=dt)(v))],
    ).build()
    return model, {"v": np.array([[[3.0]]], dtype=np.float32)}


def test_integrate_export_keras(tmp_path):
    model, inputs = _integrate_export_model()
    expected = model(inputs)["integral"]

    keras_path = tmp_path / "integrate_export.keras"
    model.export_keras(tmp_path, "integrate_export")
    restored = Modely.import_keras(keras_path)
    np.testing.assert_allclose(
        to_numpy(restored(inputs, training=False)["integral"]),  # type: ignore
        to_numpy(expected),
        rtol=1e-5,
        atol=1e-5,
    )


def test_integrate_export_onnx(tmp_path):
    model, inputs = _integrate_export_model()
    expected = model(inputs)["integral"]

    model.export_onnx(tmp_path, "integrate_export")
    onnx_path = tmp_path / "integrate_export.onnx"
    onnx_result = Modely.run_onnx(str(onnx_path), inputs, return_dict=True)
    np.testing.assert_allclose(
        onnx_result["integral"],  # type: ignore
        to_numpy(expected),
        rtol=1e-5,
        atol=1e-5,
    )


def test_integrate_running_integral_over_a_window():
    dt = 0.1
    v = Input("v", dim=1, tw=4)
    model = Modely(
        "integrate_running_model",
        inputs=[v],
        outputs=[Output("integral", IntegrateStep(dt=dt)(v))],
    ).build()

    samples = np.array([1.0, 2.0, 3.0, 5.0], dtype=np.float32)
    result = to_numpy(model({"v": samples.reshape(1, 4, 1)})["integral"])
    np.testing.assert_allclose(
        result,
        _integrated(samples, dt).reshape(1, 4, 1),
        rtol=1e-5,
        atol=1e-5,
    )


def test_integrate_init_number():
    """Without init the window starts at zero; with it the whole integral is
    offset, which is what makes the result an absolute quantity."""
    dt = 0.1
    v = Input("cum_init_v", dim=1, tw=4)
    window = v

    model = Modely(
        "integrate_cum_init_model",
        inputs=[v],
        outputs=[
            Output("relative", IntegrateStep(method="euler", dt=dt)(window)),
            Output("absolute", IntegrateStep(method="euler", dt=dt)(2.5, window)),
        ],
    ).build()

    samples = np.array([1.0, 2.0, 3.0, 5.0], dtype=np.float32)
    result = model({"cum_init_v": samples.reshape(1, 4, 1)})

    relative = to_numpy(result["relative"]).reshape(4)
    absolute = to_numpy(result["absolute"]).reshape(4)

    np.testing.assert_allclose(
        absolute,
        _integrated(samples, dt, 2.5),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        absolute, relative + np.array([2.5]), rtol=1e-5, atol=1e-5
    )


def test_integrate_init_stream_per_sample_of_the_batch():
    """init is a Stream like any other, typically the state the window starts
    from, so each trajectory of the batch integrates from its own."""
    dt = 0.1
    rate = Input("cum_init_rate", dim=1, tw=4)
    state = Input("cum_init_state", dim=1, tw=1)

    model = Modely(
        "integrate_cum_init_stream_model",
        inputs=[rate, state],
        outputs=[
            Output(
                "trajectory",
                IntegrateStep(dt=dt)(state, rate),
            )
        ],
    ).build()

    samples = np.array(
        [[1.0, 2.0, 3.0, 5.0], [0.0, -1.0, -2.0, -2.0]], dtype=np.float32
    )
    initial = np.array([[2.0], [-0.5]], dtype=np.float32)
    result = to_numpy(
        model(
            {
                "cum_init_rate": samples.reshape(2, 4, 1),
                "cum_init_state": initial.reshape(2, 1, 1),
            }
        )["trajectory"]
    )

    expected = np.stack(
        [_integrated(row, dt, start) for row, start in zip(samples, initial[:, 0])],
        axis=0,
    )

    assert result.shape == (2, 4, 1)
    np.testing.assert_allclose(result, expected.reshape(2, 4, 1), rtol=1e-5, atol=1e-5)


def test_integrate_init_over_a_one_sample_window_is_one_step():
    """The one-sample case reads as the recurrence it stands for: the value
    before the window plus the interval that ends at the sample."""
    dt = 0.1
    v = Input("cum_one_v", dim=1, tw=1)

    model = Modely(
        "integrate_cum_one_model",
        inputs=[v],
        outputs=[
            Output("without", IntegrateStep(method="euler", dt=dt)(v)),
            Output("with", IntegrateStep(method="euler", dt=dt)(3.0, v)),
        ],
    ).build()

    result = model({"cum_one_v": np.array([[[7.0]]], dtype=np.float32)})
    np.testing.assert_allclose(
        to_numpy(result["without"]), np.full((1, 1, 1), dt * 7.0), rtol=1e-5
    )
    np.testing.assert_allclose(
        to_numpy(result["with"]), np.full((1, 1, 1), 3.0 + dt * 7.0), rtol=1e-5
    )


def test_integrate_init_broadcasts_a_scalar_over_dim():
    dt = 0.1
    x = Input("cum_multi_x", dim=3, tw=3)

    model = Modely(
        "integrate_cum_multi_model",
        inputs=[x],
        outputs=[Output("cum", IntegrateStep(method="euler", dt=dt)(1.0, x))],
    ).build()

    samples = np.array([[1.0, 2.0, 3.0], [0.0, 1.0, 1.0], [2.0, 2.0, 2.0]], np.float32)
    result = to_numpy(model({"cum_multi_x": samples.T.reshape(1, 3, 3)})["cum"])

    expected = np.stack([_integrated(row, dt, 1.0) for row in samples], axis=0)
    assert result.shape == (1, 3, 3)
    np.testing.assert_allclose(
        result, expected.T.reshape(1, 3, 3), rtol=1e-5, atol=1e-5
    )


def test_integrate_step_init_returns_the_updated_state():
    """The step form with init is the state update itself: the same graph the
    caller used to write with '+'."""
    dt, mass = 0.1, 2.0
    force = Input("step_init_force", dim=1, tw=1)
    vel = Input("step_init_vel", dim=1, tw=1)
    acceleration = force / mass

    model = Modely(
        "integrate_step_init_model",
        inputs=[force, vel],
        outputs=[
            Output(
                "with_init",
                IntegrateStep(method="euler", dt=dt)(vel, acceleration),
            ),
            Output(
                "by_hand",
                vel + IntegrateStep(method="euler", dt=dt)(acceleration),
            ),
        ],
    ).build()

    result = model(
        {
            "step_init_force": np.full((1, 1, 1), 4.0, dtype=np.float32),
            "step_init_vel": np.full((1, 1, 1), 1.0, dtype=np.float32),
        }
    )
    expected = 1.0 + dt * (4.0 / mass)

    np.testing.assert_allclose(
        to_numpy(result["with_init"]), np.full((1, 1, 1), expected), rtol=1e-5
    )
    np.testing.assert_allclose(
        to_numpy(result["with_init"]), to_numpy(result["by_hand"]), rtol=1e-6
    )


def test_integrate_predicts_a_trajectory_in_one_pass():
    """The point of init: a window of accelerations integrates to velocity and
    again to position in a single forward pass, so a multi-step loss needs no
    rollout to unroll it."""
    dt, steps = 0.05, 8
    acceleration = Input("traj_acc", dim=1, tw=8)
    v0 = Input("traj_v0", dim=1, tw=1)
    x0 = Input("traj_x0", dim=1, tw=1)

    velocity = IntegrateStep(method="euler", dt=dt)(v0, acceleration)
    position = IntegrateStep(method="euler", dt=dt)(x0, velocity)

    model = Modely(
        "integrate_trajectory_model",
        inputs=[acceleration, v0, x0],
        outputs=[Output("velocity", velocity), Output("position", position)],
    ).build()

    samples = np.linspace(1.0, 3.0, steps, dtype=np.float32)
    result = model(
        {
            "traj_acc": samples.reshape(1, steps, 1),
            "traj_v0": np.array([[[0.5]]], dtype=np.float32),
            "traj_x0": np.array([[[-1.0]]], dtype=np.float32),
        }
    )

    expected_velocity = _integrated(samples, dt, 0.5)
    expected_position = _integrated(expected_velocity, dt, -1.0)

    np.testing.assert_allclose(
        to_numpy(result["velocity"]).reshape(steps),
        expected_velocity,
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        to_numpy(result["position"]).reshape(steps),
        expected_position,
        rtol=1e-4,
        atol=1e-4,
    )


def test_integrate_with_init_inverts_the_derivative_exactly():
    """The pair composes: both layers read init at the same instant (the
    sample just before the window), so integrating a derivative back with the
    initial condition it differenced against returns the signal itself."""
    dt = 0.1
    v = Input("inverse_v", dim=1, tw=5)
    previous = Input("inverse_previous", dim=1, tw=1)
    window = v

    derivative = DerivativeStep(dt=dt)(previous, window)
    roundtrip = IntegrateStep(dt=dt)(previous, derivative)

    model = Modely(
        "integrate_inverse_model",
        inputs=[v, previous],
        outputs=[Output("roundtrip", roundtrip)],
    ).build()

    samples = np.array([2.0, 3.5, 3.0, 7.0, 11.0], dtype=np.float32)
    result = to_numpy(
        model(
            {
                "inverse_v": samples.reshape(1, 5, 1),
                "inverse_previous": np.array([[[1.0]]], dtype=np.float32),
            }
        )["roundtrip"]
    )

    np.testing.assert_allclose(result, samples.reshape(1, 5, 1), rtol=1e-4, atol=1e-4)


def test_integrate_init_validation():
    dt = 0.1
    v = Input("init_invalid_v", dim=1, tw=3)
    wide = Input("init_invalid_wide", dim=2, tw=1)

    with pytest.raises(TypeError, match="init is"):
        IntegrateStep(method="euler", dt=dt)("zero", v)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="single sample"):
        IntegrateStep(method="euler", dt=dt)(TimeRange(1, 3)(v), v)
    with pytest.raises(ValueError, match="init has dim"):
        IntegrateStep(method="euler", dt=dt)(wide, v)


def test_integrate_init_save_load_round_trip(tmp_path):
    """The initial condition is a predecessor of the node, so it is rebuilt
    with the graph, in both forms at once."""
    dt = 0.1
    rate = Input("init_save_rate", dim=1, tw=4)
    state = Input("init_save_state", dim=1, tw=1)

    model = Modely(
        "integrate_init_save_model",
        inputs=[rate, state],
        outputs=[
            Output(
                "trajectory",
                IntegrateStep(dt=dt)(state, rate),
            ),
            Output(
                "step",
                IntegrateStep(method="euler", dt=dt)(state, TimeSelect(-1)(rate)),
            ),
            Output(
                "constant_init",
                IntegrateStep(method="euler", dt=dt)(1.5, rate),
            ),
        ],
    ).build()

    inputs = {
        "init_save_rate": np.array([[[1.0], [2.0], [3.0], [5.0]]], dtype=np.float32),
        "init_save_state": np.array([[[2.0]]], dtype=np.float32),
    }
    expected = {name: to_numpy(value) for name, value in model(inputs).items()}

    path = tmp_path / "integrate_init_model"
    model.save(path)
    restored = Modely.load(path)

    result = restored(inputs)
    for name, value in expected.items():
        np.testing.assert_allclose(to_numpy(result[name]), value, rtol=1e-5, atol=1e-5)


def _integrate_init_export_model():
    dt = 0.1
    rate = Input("init_export_rate", dim=1, tw=4)
    state = Input("init_export_state", dim=1, tw=1)

    model = Modely(
        "integrate_init_export_model",
        inputs=[rate, state],
        outputs=[
            Output(
                "trajectory",
                IntegrateStep(dt=dt)(state, rate),
            ),
            Output(
                "step",
                IntegrateStep(method="euler", dt=dt)(state, TimeSelect(-1)(rate)),
            ),
        ],
    ).build()

    inputs = {
        "init_export_rate": np.array([[[1.0], [2.0], [3.0], [5.0]]], dtype=np.float32),
        "init_export_state": np.array([[[2.0]]], dtype=np.float32),
    }
    return model, inputs


def test_integrate_init_export_keras(tmp_path):
    model, inputs = _integrate_init_export_model()
    expected = {name: to_numpy(value) for name, value in model(inputs).items()}

    keras_path = tmp_path / "integrate_init_export.keras"
    model.export_keras(tmp_path, "integrate_init_export")
    restored = Modely.import_keras(keras_path)
    keras_result = restored(inputs, training=False)  # type: ignore
    for name, value in expected.items():
        np.testing.assert_allclose(
            to_numpy(keras_result[name]), value, rtol=1e-5, atol=1e-5
        )


def test_integrate_init_export_onnx(tmp_path):
    model, inputs = _integrate_init_export_model()
    expected = {name: to_numpy(value) for name, value in model(inputs).items()}

    model.export_onnx(tmp_path, "integrate_init_export")
    onnx_path = tmp_path / "integrate_init_export.onnx"
    onnx_result = Modely.run_onnx(str(onnx_path), inputs, return_dict=True)
    for name, value in expected.items():
        np.testing.assert_allclose(onnx_result[name], value, rtol=1e-4, atol=1e-4)  # type: ignore


@pytest.mark.slow
def test_train_a_rate_through_an_integrated_trajectory():
    """The multi-step payoff: the loss is written on the integrated trajectory
    and reaches the rate network through every sample of the window in one
    pass, with no rollout unrolling.

    The rate is a constant w of the one trainable weight, so the trajectory is
    dt*w*i and the least-squares fit against a constant target c is known in
    closed form, which checks that the gradient through the integral is
    right, not merely non-zero.
    """
    dt, steps, target_value = 0.1, 4, 0.5
    u = Input("traj_train_u", dim=1, tw=4)
    v0 = Input("traj_train_v0", dim=1, tw=1)
    target = Input("traj_train_target", dim=1, tw=4)

    # Linear projects along dim, so the rate keeps one sample per step.
    rate = Linear(features=1, bias=False)([u])
    trajectory = Output("trajectory", IntegrateStep(method="euler", dt=dt)(v0, rate))

    model = Modely("integrate_train_model", inputs=[u, v0], outputs=[trajectory])
    model.minimize("trajectory_error", source=trajectory, target=target)
    model.build()

    samples = 32
    data = DataLoader(
        model,
        source={
            "traj_train_u": np.ones((samples, 1), dtype=np.float32),
            "traj_train_v0": np.zeros((samples, 1), dtype=np.float32),
            "traj_train_target": np.full((samples, 1), target_value, dtype=np.float32),
        },
    )
    history = model.train(
        train_data=data, epochs=200, batch_size=8, lr=0.1, verbose=False, **CONVERGED
    )

    # y[i] = dt*w*(i+1), so argmin_w sum_i (dt*w*(i+1) - c)^2 gives
    # w = c * sum(i+1) / (dt * sum((i+1)^2))
    index = np.arange(1, steps + 1)
    optimum = target_value * index.sum() / (dt * (index**2).sum())

    assert history.losses["loss"][-1] < history.losses["loss"][0]
    np.testing.assert_allclose(
        to_numpy(rate.weights["kernel"].param).ravel()[0], optimum, rtol=1e-2, atol=1e-2
    )
    np.testing.assert_allclose(
        to_numpy(
            model(
                {
                    "traj_train_u": np.ones((1, steps, 1), dtype=np.float32),
                    "traj_train_v0": np.zeros((1, 1, 1), dtype=np.float32),
                    "traj_train_target": np.full(
                        (1, steps, 1), target_value, dtype=np.float32
                    ),
                }
            )["trajectory"]
        ).ravel(),
        dt * optimum * index,
        rtol=1e-2,
        atol=1e-2,
    )


def test_differentiate_has_the_shape_of_its_input():
    # The derivative is taken with respect to the whole window x is declared
    # with: a Fir over its last 3 samples has its weights there, and zeros for
    # the 2 samples it does not read.
    x = Input("own_window_dx", dim=1, tw=5)
    fun = Fir(features=1)([TimeRange(2, 5)(x)])
    derivative = Gradient(order=1, wrt=x)(fun)
    assert derivative.shape.tuple == (5, 1)
    model = Modely(
        "own_window_d",
        inputs=[x],
        outputs=[
            Output("own_window_d_out", derivative),
            Output("own_window_d_wide", Fir(features=1)([x])),
        ],
    ).build()
    assert x.shape.dimensions[:2] == ((), 5)

    values = np.arange(5.0, dtype=np.float32).reshape(1, 5, 1)
    result = to_numpy(model({"own_window_dx": values})["own_window_d_out"])
    assert result.shape == (1, 5, 1)
    np.testing.assert_allclose(result[:, :2], 0.0, atol=1e-6)
    np.testing.assert_allclose(
        result[:, 2:],
        to_numpy(fun.weights["kernel"].param).reshape(1, 3, 1),
        rtol=1e-5,
        atol=1e-5,
    )


def test_integrate_derivative_and_buffer_take_their_signal_and_init_alike():
    """Each keeps the past of its signal in hidden Inputs named after the
    block and the signal, returns a result named after the block, and takes
    the same signals and initial values: a sequence, a scalar init for any
    dim."""
    signal = Input("alike_s", dim=2, seq=3, tw=1)
    scalar = Input("alike_init", seq=3, tw=1)
    integral = Integrate(dt=1.0, init=scalar, name="alike_int")(signal)
    derivative = Derivative(dt=1.0, init=scalar, name="alike_der")(signal)
    window = Buffer(tw=3, init=scalar, name="alike_buf")(signal)
    assert (integral.name, derivative.name, window.name) == (
        "alike_int",
        "alike_der",
        "alike_buf",
    )
    model = Modely(
        "alike",
        inputs=[signal, scalar],
        outputs=[
            Output("alike_i", integral),
            Output("alike_d", derivative),
            Output("alike_b", window),
        ],
    ).loop()
    hidden = {
        row["input"].name: row["input"].seq
        for row in model.inputs._rows
        if row["flags"] == "hidden"
    }
    assert hidden == {
        "alike_int_alike_s": (3,),
        "alike_der_alike_s": (3,),
        "alike_buf_alike_s": (3,),
    }
    model.build()
    values = np.arange(1.0, 13.0, dtype=np.float32).reshape(1, 2, 3, 1, 2)
    result = model(
        {"alike_s": values, "alike_init": np.full((1, 2, 3, 1, 1), 0.5, np.float32)}
    )
    first = values[:, 0]
    np.testing.assert_allclose(to_numpy(result["alike_i"])[:, 0], 0.5 + first)
    np.testing.assert_allclose(to_numpy(result["alike_d"])[:, 0], first - 0.5)
    np.testing.assert_allclose(to_numpy(result["alike_b"])[:, 0, :, :2], 0.5)

    with pytest.raises(ValueError, match="nothing for init to start"):
        Buffer(tw=1, init=0.5)


def _decay(method, steps, horizon=1.0):
    """x' = -x from x(0) = 1 over `horizon` in `steps` steps of the method, its
    exact value exp(-horizon)."""
    x = Input(f"decay_{method.name}_{steps}", tw=1)
    x_next = Integrate(dt=horizon / steps, method=method, state=x)(-1.0 * x)
    model = (
        Modely(
            f"decay_{method.name}_{steps}_model",
            inputs=[x],
            outputs=[Output(f"decay_{method.name}_{steps}_out", x_next)],
        )
        .loop()
        .build()
    )
    start = np.zeros((1, steps, 1, 1), dtype=np.float32)
    start[:, 0] = 1.0
    result = model({x.name: start})[f"decay_{method.name}_{steps}_out"]
    return float(to_numpy(result).ravel()[-1])


@pytest.mark.extended
@pytest.mark.parametrize(
    "method, order",
    [
        (IntegrationMethod.EULER, 1),
        (IntegrationMethod.HEUN, 2),
        (IntegrationMethod.BOGACKI_SHAMPINE, 3),
    ],
)
def test_halving_the_step_shrinks_the_error_by_the_order_of_the_method(method, order):
    # What pins each tableau to the method it claims to be.
    coarse = abs(_decay(method, 10) - np.exp(-1.0))
    fine = abs(_decay(method, 20) - np.exp(-1.0))
    assert np.log2(coarse / fine) == pytest.approx(order, abs=0.2)


@pytest.mark.extended
@pytest.mark.parametrize(
    "method", [IntegrationMethod.RUNGE_KUTTA_4, IntegrationMethod.DORMAND_PRINCE_5]
)
def test_the_high_order_methods_reach_float32_precision_in_ten_steps(method):
    # At the float32 noise floor the order estimate means nothing: the
    # absolute error is the check.
    assert _decay(method, 10) == pytest.approx(np.exp(-1.0), abs=1e-5)


@pytest.mark.slow
def test_runge_kutta_4_matches_its_stages_written_by_hand():
    pos, vel = Input("Xpos", tw=1), Input("Xvelocity", tw=1)
    angle, ang_vel = Input("Xangle", tw=1), Input("Xangular_velocity", tw=1)
    force = Input("action", tw=1)
    g, dt = 9.81, 0.02
    gear, m1, m2, length, b, d, inertia = (
        Parameter(name, value=[value])
        for name, value in zip(
            "gear m1 m2 l b d I".split(), [1.3, 0.9, 0.4, 0.6, 0.15, 0.05, 0.08]
        )
    )

    def inverted_pendulum(p, v, alpha, omega):
        sin, cos = Sin()(alpha), Cos()(alpha)
        i_eff = inertia + m2 * length**2
        denom = (m1 + m2) * i_eff - (m2 * length * cos) ** 2
        f = gear * force
        omega_dot = (
            (m1 + m2) * m2 * g * length * sin
            - m2**2 * length**2 * omega**2 * sin * cos
            - (m1 + m2) * d * omega
            + m2 * length * b * v * cos
            - m2 * length * cos * f
        ) / denom
        v_dot = (
            i_eff * m2 * length * omega**2 * sin
            - i_eff * b * v
            - m2**2 * length**2 * g * sin * cos
            + m2 * length * d * omega * cos
            + f * i_eff
        ) / denom
        return [v, v_dot, omega, omega_dot]

    # The four stages spelled out, as an application wrote them before.
    states = (pos, vel, angle, ang_vel)
    k1 = inverted_pendulum(*states)
    k2 = inverted_pendulum(*(s + k * dt / 2 for s, k in zip(states, k1)))
    k3 = inverted_pendulum(*(s + k * dt / 2 for s, k in zip(states, k2)))
    k4 = inverted_pendulum(*(s + k * dt for s, k in zip(states, k3)))
    hand = [
        s + (dt / 6) * (a + 2 * b2 + 2 * c + e)
        for s, a, b2, c, e in zip(states, k1, k2, k3, k4)
    ]
    # The same by Integrate: the rollout evaluates the rates at each stage.
    rates = inverted_pendulum(*states)
    auto = [
        Integrate(dt=dt, method=IntegrationMethod.RUNGE_KUTTA_4, state=s)(r)
        for s, r in zip(states, rates)
    ]

    names = ["pos", "vel", "angle", "ang_vel"]
    model = (
        Modely(
            "inv_pend_rk4",
            inputs=[*states, force],
            outputs=[Output(f"hand_{n}", s) for n, s in zip(names, hand)]
            + [Output(f"auto_{n}", s) for n, s in zip(names, auto)],
        )
        .loop()
        .build()
    )
    rng = np.random.default_rng(0)
    feed = {
        node.name: rng.normal(size=(4, 1, 1, 1)).astype(np.float32)
        for node in (*states, force)
    }
    result = model(feed)
    for name in names:
        np.testing.assert_allclose(
            to_numpy(result[f"auto_{name}"]),
            to_numpy(result[f"hand_{name}"]),
            atol=1e-6,
        )


def test_a_loop_integrates_its_body_by_runge_kutta_4():
    steps, dt = 10, 0.05
    x = Input("rk_body_x", tw=1)
    x_next = Integrate(dt=dt, method=IntegrationMethod.RUNGE_KUTTA_4, state=x)(-1.0 * x)
    body = Modely("rk_body", inputs=[x], outputs=[Output("rk_body_next", x_next)])
    seed = Input("rk_body_seed", seq=steps, tw=1)
    loop = Loop(f=body, collect=False, init={x: seed})()
    model = Modely("rk_body_loop", inputs=[seed], outputs=[Output("rk_end", loop)])
    model.build()

    seed_values = np.zeros((1, steps, 1, 1), dtype=np.float32)
    seed_values[:, 0] = 1.0
    result = to_numpy(model({"rk_body_seed": seed_values})["rk_end"])
    assert result.shape == (1, 1, 1)
    assert float(result.ravel()[0]) == pytest.approx(np.exp(-steps * dt), abs=1e-5)


def _decay_in_substeps(method, rate, dt, steps, substeps):
    """x' = rate * x from x(0) = 1, `steps` steps of `dt` in `substeps`."""
    name = f"sub_{method.name}_{steps}_{substeps}"
    x = Input(name, tw=1)
    x_next = Integrate(dt=dt, method=method, substeps=substeps, state=x)(rate * x)
    model = (
        Modely(f"{name}_model", inputs=[x], outputs=[Output(f"{name}_out", x_next)])
        .loop()
        .build()
    )
    start = np.zeros((1, steps, 1, 1), dtype=np.float32)
    start[:, 0] = 1.0
    return to_numpy(model({name: start})[f"{name}_out"]).ravel()


@pytest.mark.parametrize(
    "method", [IntegrationMethod.EULER, IntegrationMethod.RUNGE_KUTTA_4]
)
def test_substeps_integrate_a_step_as_that_many_shorter_steps(method):
    in_substeps = _decay_in_substeps(method, -3.0, 0.1, 5, substeps=4)
    shorter = _decay_in_substeps(method, -3.0, 0.025, 20, substeps=1)
    np.testing.assert_allclose(in_substeps, shorter[3::4], rtol=1e-5)


@pytest.mark.parametrize(
    "method", [IntegrationMethod.EULER, IntegrationMethod.RUNGE_KUTTA_4]
)
def test_substeps_keep_a_fast_decay_stable(method):
    # dt * rate = -5 is outside the stability region of both methods; four
    # substeps bring it to -1.25, inside.
    assert abs(_decay_in_substeps(method, -50.0, 0.1, 4, substeps=1)[-1]) > 1.0
    assert abs(_decay_in_substeps(method, -50.0, 0.1, 4, substeps=4)[-1]) < 1e-2


def test_substeps_are_refused_where_a_step_is_not_integrated_in_parts():
    for substeps, error in ((0, ValueError), (1.5, TypeError), (True, TypeError)):
        with pytest.raises(error, match="substeps is the number of equal parts"):
            Integrate(dt=0.1, substeps=substeps)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="in one step per sample"):
        IntegrateStep(dt=0.1, substeps=2)(Input("sub_window", tw=4))

    x = Input("sub_one_step", tw=1)
    x_next = Integrate(dt=0.1, substeps=2, state=x)(-1.0 * x)
    model = Modely(
        "sub_one_step_model", inputs=[x], outputs=[Output("x", x_next)]
    ).build()
    with pytest.raises(ValueError, match="or in substeps, which needs the stages"):
        model({"sub_one_step": np.ones((1, 1, 1))})

    rk4 = IntegrationMethod.RUNGE_KUTTA_4
    p, v = Input("sub_mix_p", tw=1), Input("sub_mix_v", tw=1)
    p_next = Integrate(dt=0.1, method=rk4, state=p)(v)
    v_next = Integrate(dt=0.1, method=rk4, substeps=2, state=v)(-1.0 * p)
    mixed = Modely(
        "sub_mix",
        inputs=[p, v],
        outputs=[Output("sub_mix_p_next", p_next), Output("sub_mix_v_next", v_next)],
    )
    with pytest.raises(ValueError, match="'runge_kutta_4' in 2 substeps"):
        mixed.loop()


def test_a_loop_of_one_step_gives_the_value_at_the_end_of_the_step_to_any_stream():
    # The plant integrates by Runge-Kutta 4 in a model of its own; the outer
    # model reads its values at the end of the step, and holds the command.
    dt, steps, gain = 0.5, 6, 2.0
    u, p, v = Input("end_u", tw=1), Input("end_p", tw=1), Input("end_v", tw=1)
    rk4 = IntegrationMethod.RUNGE_KUTTA_4
    plant = Modely(
        "end_plant",
        inputs=[u, p, v],
        outputs=[
            Output("end_p_next", Integrate(dt=dt, method=rk4, state=p)(v)),
            Output("end_v_next", Integrate(dt=dt, method=rk4, state=v)(u)),
        ],
    )
    position, velocity = Input("end_pos", tw=1), Input("end_vel", tw=1)
    total = Input("end_total", tw=1)
    step = Loop(f=plant, init={p: position, v: velocity}, seq=1, collect=False)(
        {u: -gain * position}
    )
    p_end = step["end_p_next"]
    position.feedback(p_end)
    velocity.feedback(step["end_v_next"])
    total_next = total.feedback(total + p_end, init=0.0, hidden=True)
    model = (
        Modely(
            "end_outer",
            inputs=[position, velocity],
            outputs=[
                Output("end_twice", 2.0 * p_end),
                Output("end_sum", total_next),
            ],
        )
        .loop()
        .build()
    )
    start = np.zeros((1, steps, 1, 1), np.float32)
    start[:, 0] = 1.0
    result = model({"end_pos": start, "end_vel": np.zeros_like(start)})

    # The command is constant over the step, so Runge-Kutta 4 is exact.
    expected, position_value, velocity_value = [], 1.0, 0.0
    for _ in range(steps):
        command = -gain * position_value
        position_value, velocity_value = (
            position_value + velocity_value * dt + command * dt**2 / 2,
            velocity_value + command * dt,
        )
        expected.append(position_value)
    np.testing.assert_allclose(
        to_numpy(result["end_twice"]).ravel(), 2.0 * np.array(expected), rtol=1e-5
    )
    np.testing.assert_allclose(
        to_numpy(result["end_sum"]).ravel(), np.cumsum(expected), rtol=1e-5
    )


def test_an_euler_state_keeps_a_window_of_its_past():
    # x' = -x(t - 2 dt) + u: the rate reads the oldest sample of the window,
    # which Euler evaluates once per step, so no stage falls between samples.
    u, x = Input("delay_u", tw=1), Input("delay_x", tw=3)
    x_next = Integrate(dt=0.5, state=x, hidden=True, init=1.0)(
        -1.0 * TimeSelect(-3)(x) + u
    )
    model = (
        Modely("delay", inputs=[u], outputs=[Output("delay_out", x_next)])
        .loop()
        .build()
    )
    result = model({"delay_u": np.zeros((1, 5, 1, 1), dtype=np.float32)})
    np.testing.assert_allclose(
        to_numpy(result["delay_out"]).ravel(), [0.5, 0.0, -0.5, -0.75, -0.75]
    )
    with pytest.raises(ValueError, match="evaluates the rate inside the step"):
        Integrate(dt=0.5, method=IntegrationMethod.HEUN, state=x)


def test_a_time_step_read_from_the_data_advances_each_step_by_its_own():
    rate, dt = Input("dt_stream_rate", tw=1), Input("dt_stream_dt", tw=1)
    p, v = Input("dt_stream_p", tw=1), Input("dt_stream_v", tw=1)
    method = IntegrationMethod.RUNGE_KUTTA_4
    p_next = Integrate(dt=dt, method=method, state=p)(v)
    v_next = Integrate(dt=dt, method=method, state=v)(rate)
    model = (
        Modely(
            "dt_stream",
            inputs=[rate, dt, p, v],
            outputs=[
                Output("dt_stream_p_out", p_next),
                Output("dt_stream_v_out", v_next),
            ],
        )
        .loop()
        .build()
    )
    steps = np.array([0.5, 0.25, 1.0], dtype=np.float32)
    zeros = np.zeros((1, 3, 1, 1), dtype=np.float32)
    result = model(
        {
            "dt_stream_rate": np.full((1, 3, 1, 1), 2.0, np.float32),
            "dt_stream_dt": steps.reshape(1, 3, 1, 1),
            "dt_stream_p": zeros,
            "dt_stream_v": zeros,
        }
    )
    # Constant acceleration 2: exact, v = 2 t and p = t**2 at the summed times.
    times = np.cumsum(steps)
    np.testing.assert_allclose(
        to_numpy(result["dt_stream_v_out"]).ravel(), 2.0 * times, rtol=1e-6
    )
    np.testing.assert_allclose(
        to_numpy(result["dt_stream_p_out"]).ravel(), times**2, rtol=1e-6
    )


def test_methods_mix_in_a_rollout_when_euler_reads_the_others():
    # The position integrates the velocity by Euler: it reads its start value,
    # as it would alone, while the velocity takes its four stages.
    force, p, v = (Input(f"mix_{name}", tw=1) for name in ("force", "p", "v"))
    p_next = Integrate(dt=0.5, state=p)(v)
    v_next = Integrate(dt=0.5, method=IntegrationMethod.RUNGE_KUTTA_4, state=v)(
        force / 2.0
    )
    model = (
        Modely(
            "mix",
            inputs=[force, p, v],
            outputs=[Output("mix_p_out", p_next), Output("mix_v_out", v_next)],
        )
        .loop()
        .build()
    )
    zeros = np.zeros((1, 4, 1, 1), dtype=np.float32)
    result = model({"mix_force": zeros + 4.0, "mix_p": zeros, "mix_v": zeros})
    np.testing.assert_allclose(to_numpy(result["mix_v_out"]).ravel(), [1, 2, 3, 4])
    np.testing.assert_allclose(to_numpy(result["mix_p_out"]).ravel(), [0, 0.5, 1.5, 3])


def _mass(name, p_method=IntegrationMethod.RUNGE_KUTTA_4, p_rate=None, dt=0.5):
    force, p, v = (Input(f"{name}_{n}", tw=1) for n in ("force", "p", "v"))
    v_next = Integrate(dt=0.5, method=IntegrationMethod.RUNGE_KUTTA_4, state=v)(
        force / 2.0
    )
    rate = v if p_rate is None else p_rate(v, v_next)
    p_next = Integrate(dt=dt, method=p_method, state=p)(rate)
    return [force, p, v], p_next, v_next


def test_a_rollout_refuses_states_that_cannot_advance_together():
    def rollout(name, inputs, outputs):
        return Modely(name, inputs=inputs, outputs=outputs).loop()

    inputs, p_next, v_next = _mass("bad_dt", dt=0.1)
    with pytest.raises(ValueError, match="the same dt"):
        rollout(
            "bad_dt", inputs, [Output("bad_dt_p", p_next), Output("bad_dt_v", v_next)]
        )

    inputs, p_next, v_next = _mass("bad_read", p_rate=lambda v, v_next: v_next)
    with pytest.raises(
        ValueError, match="Integrate of 'bad_read_p' reads the result of the Integrate"
    ) as error:
        rollout("bad_read", inputs, [Output("bad_read_p", p_next)])
    assert "exists only once every stage is computed" in str(error.value)
    assert "integrate 'bad_read_v' by method='euler'" in str(error.value)

    inputs, p_next, v_next = _mass("bad_twice")
    with pytest.raises(ValueError, match="given as 2 outputs"):
        rollout(
            "bad_twice",
            inputs,
            [
                Output("bad_twice_p", p_next),
                Output("bad_twice_v", v_next),
                Output("bad_twice_v_again", v_next),
            ],
        )

    inputs, p_next, v_next = _mass("bad_mix", p_method=IntegrationMethod.HEUN)
    with pytest.raises(ValueError, match="keeps its value at the start of the step"):
        rollout(
            "bad_mix",
            inputs,
            [Output("bad_mix_p", p_next), Output("bad_mix_v", v_next)],
        )

    x = Input("bad_dt_state_x", tw=1)
    x_next = Integrate(dt=x, method=IntegrationMethod.HEUN, state=x)(-1.0 * x)
    with pytest.raises(ValueError, match="computed from the integrated state"):
        rollout("bad_dt_state", [x], [Output("bad_dt_state_out", x_next)])
    # Euler evaluates the step once: nothing moves while dt is read.
    y = Input("euler_dt_state_y", tw=1)
    y_next = Integrate(dt=y, state=y)(-1.0 * y)
    rollout("euler_dt_state", [y], [Output("euler_dt_state_out", y_next)])


def test_a_model_of_one_step_refuses_a_method_of_several_stages(tmp_path):
    x = Input("one_step_rk_x", tw=1)
    x_next = Integrate(dt=0.5, method=IntegrationMethod.HEUN, state=x)(-1.0 * x)
    model = Modely(
        "one_step_rk", inputs=[x], outputs=[Output("one_step_rk_out", x_next)]
    ).build()
    with pytest.raises(ValueError, match="needs the stages of a rollout"):
        model({"one_step_rk_x": np.ones((1, 1, 1), np.float32)})
    with pytest.raises(ValueError, match="needs the stages of a rollout"):
        model.export_keras(tmp_path, "one_step_rk")


def test_a_loop_in_the_body_runs_again_at_every_stage():
    # The inner Loop halves x three times, so the rate is -x + x/8 = -0.875 x:
    # one step of Runge-Kutta 4 multiplies x by its polynomial of z = -0.875 dt.
    y = Input("nested_y", tw=1)
    inner = Modely(
        "nested_halve",
        inputs=[y],
        outputs=[Output("nested_y_next", y.feedback(0.5 * y))],
    )
    x = Input("nested_x", tw=1)
    eighth = Loop(f=inner, init={y: x}, seq=3, collect=False)()
    x_next = Integrate(dt=0.5, method=IntegrationMethod.RUNGE_KUTTA_4, state=x)(
        -1.0 * x + eighth
    )
    model = (
        Modely("nested", inputs=[x], outputs=[Output("nested_out", x_next)])
        .loop()
        .build()
    )
    start = np.zeros((1, 4, 1, 1), np.float32)
    start[:, 0] = 1.0
    z = -0.875 * 0.5
    factor = 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24
    np.testing.assert_allclose(
        to_numpy(model({"nested_x": start})["nested_out"]).ravel(),
        factor ** np.arange(1, 5),
        rtol=1e-6,
    )
