import sys
import warnings

import keras
import numpy as np
import pytest
from conftest import to_numpy

from nnodely import DataLoader, Fir, Input, Modely, Output, Parameter
from nnodely import constraints as C
from nnodely.core.shape import Shape

PROJECT = C.ConstraintMethod.PROJECT
TRANSFORM = C.ConstraintMethod.TRANSFORM

# Every constraint, made for a method, with a dim it has a meaning for.
CASES = {
    "interval": (lambda m: C.Interval(0.0, 1.0, method=m), (3,)),
    "interval_by_column": (lambda m: C.Interval(low=[0.0, -1.0], method=m), (3, 2)),
    "interval_above": (lambda m: C.Interval(high=2.0, method=m), (3,)),
    "positive": (lambda m: C.Positive(1e-3, method=m), (3,)),
    "increasing": (lambda m: C.Increasing(method=m), (5,)),
    "decreasing": (lambda m: C.Decreasing(axis=0, method=m), (4, 2)),
    "simplex": (lambda m: C.Simplex(method=m), (4,)),
    "simplex_by_row": (lambda m: C.Simplex(2.0, axis=-1, method=m), (3, 4)),
    "unit_norm": (lambda m: C.UnitNorm(axis=-1, method=m), (2, 3)),
    "max_norm": (lambda m: C.MaxNorm(2.0, axis=0, method=m), (3, 2)),
    "symmetric": (lambda m: C.Symmetric(method=m), (3, 3)),
    "positive_definite": (lambda m: C.PositiveDefinite(1e-3, method=m), (2, 3, 3)),
    "inertia_six": (lambda m: C.Inertia(1e-4, method=m), (2, 6)),
    "inertia_matrix": (lambda m: C.Inertia(1e-4, method=m), (3, 3)),
    "rotation_plane": (lambda m: C.Rotation(method=m), (2, 2)),
    "rotation": (lambda m: C.Rotation(method=m), (3, 3)),
    "rotation_four": (lambda m: C.Rotation(method=m), (4, 4)),
    "spectral_norm": (lambda m: C.SpectralNorm(1.0, method=m), (3, 2)),
}
TRANSFORMED = [name for name in CASES if name != "spectral_norm"]


def _tensor(array):
    return keras.ops.convert_to_tensor(np.asarray(array, dtype=np.float32))


@pytest.mark.parametrize("name", list(CASES))
def test_a_projected_value_is_inside_and_a_value_inside_does_not_move(name):
    make, dim = CASES[name]
    constraint = make(PROJECT)
    # A sequence and a window: every sample of each is a set of its own.
    shape = Shape(dim=dim, tw=2, seq=(2,))
    w = 3.0 * np.random.default_rng(0).standard_normal(shape.tuple)

    projected = to_numpy(constraint.project(_tensor(w), shape.dim_axes))
    again = to_numpy(constraint.project(_tensor(projected), shape.dim_axes))

    assert constraint.contains(projected, shape.dim_axes)
    np.testing.assert_allclose(again, projected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("name", TRANSFORMED)
def test_a_transformed_value_is_inside_and_its_inverse_gives_it_back(name):
    make, dim = CASES[name]
    constraint = make(TRANSFORM)
    shape = Shape(dim=dim, tw=2, seq=(2,))
    z = 0.5 * np.random.default_rng(1).standard_normal(shape.tuple)

    w = to_numpy(constraint.forward(_tensor(z), shape.dim_axes))
    back = to_numpy(
        constraint.forward(
            _tensor(constraint.inverse(w, shape.dim_axes)), shape.dim_axes
        )
    )

    assert constraint.contains(w, shape.dim_axes)
    np.testing.assert_allclose(back, w, rtol=1e-4, atol=1e-4)


def test_a_constraint_along_an_axis_acts_on_that_dim_axis_alone():
    shape = Shape(dim=(3, 2), tw=2)
    w = np.random.default_rng(2).standard_normal(shape.tuple)

    rows = to_numpy(C.Increasing(axis=0).project(_tensor(w), shape.dim_axes))
    columns = to_numpy(C.Increasing(axis=1).project(_tensor(w), shape.dim_axes))

    # (T, 3, 2): dim axis 0 is the axis of 3, dim axis 1 that of 2.
    assert np.all(np.diff(rows, axis=1) >= -1e-6)
    assert np.all(np.diff(columns, axis=2) >= -1e-6)
    assert not np.all(np.diff(rows, axis=2) >= 0)


def _apple_gpu() -> bool:
    if keras.backend.backend() != "torch":
        return False
    import torch

    return torch.backends.mps.is_available()


@pytest.mark.skipif(
    not _apple_gpu(), reason="only torch on Apple's GPU lacks eigh and svd"
)
def test_matrix_projections_on_apple_gpu_stay_there_without_a_warning():
    # Torch has no eigh nor svd on MPS: the constraints run them on a copy on
    # the CPU, where torch alone would warn.
    with keras.device("mps"), warnings.catch_warnings():
        warnings.simplefilter("error")
        w = _tensor(np.random.default_rng(0).normal(size=(2, 3, 3)))
        for constraint in (C.PositiveDefinite(), C.Rotation(), C.SpectralNorm()):
            projected = constraint.project(w, Shape(dim=(2, 3, 3)).dim_axes)
            assert projected.device.type == "mps"


def test_interval_projects_to_the_nearest_bound_and_transforms_into_them():
    interval = C.Interval(0.0, 1.0)
    projected = interval.project(_tensor([-0.5, 0.25, 2.0]), (1,))
    np.testing.assert_allclose(to_numpy(projected), [0.0, 0.25, 1.0])

    sigmoid = C.Interval(0.0, 2.0, method=TRANSFORM).forward(_tensor([0.0]), (1,))
    np.testing.assert_allclose(to_numpy(sigmoid), [1.0])


def test_a_transformed_interval_stays_below_high_where_the_sigmoid_is_one():
    # For these bounds, low + (high - low) rounds above high in float32.
    interval = C.Interval(-2.3264489147623313, 2.307702229625077, method=TRANSFORM)
    value = to_numpy(interval.forward(_tensor([40.0]), (1,)))
    assert interval.contains(value, (1,))


def _fit(
    parameter,
    target,
    dim=(1,),
    jit_compile: str | bool = "auto",
    optimizer="sgd",
    lr=0.5,
    optimizer_kwargs=None,
):
    """A model whose output is ``parameter``, trained toward ``target``."""
    x = Input("x", tw=1)
    out = Output("out", parameter * x)
    goal = Input("goal", dim=dim, tw=1)
    model = Modely("fit", inputs=[x], outputs=[out])
    model.minimize("error", out, goal)
    model.jit_compile = jit_compile
    model.build()
    data = DataLoader(
        model,
        source={
            "x": np.ones(16),
            "goal": np.broadcast_to(np.asarray(target), (16, *dim)).copy(),
        },
    )
    model.train(
        data,
        epochs=30,
        batch_size=16,
        optimizer=optimizer,
        lr=lr,
        optimizer_kwargs=optimizer_kwargs,
        verbose=False,
    )
    return model


@pytest.mark.parametrize(
    "jit_compile",
    [
        "auto",
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                keras.backend.backend() == "torch",
                reason="jit_compile on the torch backend is torch.compile, not XLA",
            ),
        ),
    ],
)
def test_projection_holds_a_trained_value_exactly_on_its_bound(jit_compile):
    gain = Parameter("gain", value=0.5, tw=1, constraint=C.Interval(0.0, 1.0))
    _fit(gain, 3.0, jit_compile=jit_compile)
    np.testing.assert_array_equal(gain.value, [[1.0]])


@pytest.mark.parametrize("method", [PROJECT, TRANSFORM])
@pytest.mark.parametrize(
    "make, target, dim",
    [
        (lambda method: C.Interval(0.0, 1.0, method=method), 3.0, (1,)),
        (lambda method: C.Rotation(method=method), np.eye(2)[::-1], (2, 2)),
    ],
    ids=["interval", "rotation"],
)
def test_a_moving_average_of_the_weights_stays_inside_the_set(
    method, make, target, dim
):
    # Keras writes the moving average of use_ema into the variables after
    # the last projection: train projects it as well.
    constraint = make(method)
    parameter = Parameter("averaged", dim=dim, tw=1, constraint=constraint)
    _fit(parameter, target, dim=dim, optimizer_kwargs={"use_ema": True})
    assert constraint.contains(parameter.value, parameter.shape.dim_axes)


@pytest.mark.skipif(
    keras.backend.backend() == "torch",
    reason="jit_compile on the torch backend is torch.compile, not XLA",
)
@pytest.mark.parametrize("k", [2, 3, 4])
def test_a_rotation_trains_compiled_by_xla(k):
    rotation = Parameter("rotation", dim=(k, k), tw=1, constraint=C.Rotation())
    # Pulled toward a reflection, the projection must keep det R = +1.
    _fit(rotation, np.eye(k)[::-1], dim=(k, k), jit_compile=True)
    assert rotation.value is not None
    assert C.Rotation().contains(rotation.value, rotation.shape.dim_axes)


@pytest.mark.parametrize("method", [PROJECT, TRANSFORM])
@pytest.mark.parametrize("k", [2, 3, 4])
def test_a_rotation_is_the_same_by_closed_forms_and_by_the_backend(k, method):
    # A window of 3 before the matrix, an axis the cross product must not take.
    z = keras.ops.array(np.random.default_rng(k).normal(size=(3, k, k)), "float32")
    run = "project" if method is PROJECT else "forward"
    closed, by_backend = (
        getattr(C.Rotation(closed_form=closed_form, method=method), run)(z, (2, 3))
        for closed_form in (True, False)
    )
    np.testing.assert_allclose(to_numpy(closed), to_numpy(by_backend), atol=1e-5)


@pytest.mark.parametrize("closed_form", [1, "yes", None])
def test_closed_form_is_auto_true_or_false(closed_form):
    with pytest.raises(ValueError, match="closed_form is 'auto', True or False"):
        C.Rotation(closed_form=closed_form)


@pytest.mark.slow
@pytest.mark.skipif(
    keras.backend.backend() == "torch" and sys.platform == "win32",
    reason="torch.compile needs a C++ compiler (cl.exe) on PATH on Windows",
)
@pytest.mark.parametrize("method", [PROJECT, TRANSFORM])
def test_a_rotation_by_the_backend_trains_compiled_where_the_backend_can(method):
    rotation = Parameter(
        "rotation",
        dim=(3, 3),
        tw=1,
        constraint=C.Rotation(closed_form=False, method=method),
    )
    refused = {
        ("tensorflow", PROJECT): "TensorFlow compiles no det",
        ("torch", TRANSFORM): "torch.compile fails on solve",
    }.get((keras.backend.backend(), method))
    if refused is not None:
        with pytest.raises(ValueError, match=refused):
            _fit(rotation, np.eye(3)[::-1], dim=(3, 3), jit_compile=True)
    else:
        _fit(rotation, np.eye(3)[::-1], dim=(3, 3), jit_compile=True)
        assert rotation.value is not None
        assert C.Rotation().contains(rotation.value, rotation.shape.dim_axes)


@pytest.mark.parametrize("compiled", [False, True])
def test_auto_writes_out_det_and_solve_where_it_is_faster_or_alone_runs(compiled):
    with C._running(compiled=compiled):
        det, solve = C.Rotation()._closed("det"), C.Rotation()._closed("solve")
    assert (det, solve) == {
        "tensorflow": (compiled, False),
        "torch": (True, True),
        "jax": (compiled, compiled),
    }[keras.backend.backend()]


def test_a_transform_approaches_the_bound_and_the_variable_holds_z():
    gain = Parameter(
        "gain", value=0.5, tw=1, constraint=C.Interval(0.0, 1.0, method=TRANSFORM)
    )
    _fit(gain, 3.0)
    z = to_numpy(gain.param)
    assert gain.value is not None
    assert 0.9 < gain.value[0, 0] < 1.0
    np.testing.assert_allclose(gain.value, 1.0 / (1.0 + np.exp(-z)), rtol=1e-6)


@pytest.mark.extended
@pytest.mark.parametrize("method", [PROJECT, TRANSFORM])
@pytest.mark.parametrize("name", list(CASES))
def test_training_keeps_every_constraint_inside_its_set(name, method):
    if name == "spectral_norm" and method is TRANSFORM:
        pytest.skip("SpectralNorm only projects")
    make, dim = CASES[name]
    constraint = make(method)
    parameter = Parameter("p", dim=dim, tw=1, constraint=constraint)
    target = 3.0 * np.random.default_rng(3).standard_normal(dim)

    # Adam: a transform such as L Lᵀ is quadratic in z, and a large step of
    # SGD on it diverges.
    _fit(parameter, target, dim=dim, optimizer="adam", lr=0.05)

    assert parameter.value is not None
    assert np.all(np.isfinite(parameter.value))
    assert constraint.contains(parameter.value, parameter.shape.dim_axes)


def test_a_drawn_value_starts_inside_its_set():
    positive = Parameter("positive", dim=50, tw=1, constraint=C.Positive(0.1))
    _fit(positive, 1.0, dim=(50,))
    # random_normal draws half of the values below 0.1: projected once,
    # then trained toward 1, none is below the bound.
    assert positive.value is not None
    assert np.all(positive.value >= 0.1)


def test_a_new_build_without_the_weights_starts_inside_the_set_again():
    drawn = Parameter("drawn", dim=50, tw=1, constraint=C.Positive(0.1))
    given = Parameter(
        "given", value=0.5, tw=1, constraint=C.Interval(0.0, 1.0, method=TRANSFORM)
    )
    x = Input("x", tw=1)
    out = Output("out", drawn * x * given)
    model = Modely("rebuilt", inputs=[x], outputs=[out]).build()
    first = drawn.value
    given.assign(0.9)

    model.build(keep_weights=False)

    assert first is not None
    assert drawn.value is not None and given.value is not None
    assert np.all(drawn.value >= 0.1)
    assert not np.array_equal(drawn.value, first)
    np.testing.assert_allclose(given.value, [[0.5]], rtol=1e-6)


def test_a_frozen_parameter_keeps_its_value():
    frozen = Parameter("frozen", value=0.5, tw=1, constraint=(0.0, 1.0))
    frozen.freeze()
    free = Parameter("free", value=0.0, tw=1)
    x = Input("x", tw=1)
    out = Output("out", (frozen + free) * x)
    goal = Input("goal", tw=1)
    model = Modely("frozen", inputs=[x], outputs=[out])
    model.minimize("error", out, goal)
    model.build()
    data = DataLoader(model, source={"x": np.ones(8), "goal": np.full(8, 3.0)})

    model.train(data, epochs=5, batch_size=8, verbose=False)

    np.testing.assert_array_equal(frozen.value, [[0.5]])
    assert free.value is not None
    assert free.value[0, 0] > 0.0


@pytest.mark.parametrize("method", [PROJECT, TRANSFORM])
def test_a_constrained_kernel_of_a_fir_stays_inside_its_set(method):
    kernel = Parameter("kernel", dim=1, tw=3, constraint=C.Positive(method=method))
    x = Input("x", tw=3)
    out = Output("out", Fir(kernel=kernel, bias=False)(x))
    goal = Input("goal", tw=1)
    model = Modely("fir", inputs=[x], outputs=[out])
    model.minimize("error", out, goal)
    model.build()
    data = DataLoader(model, source={"x": np.ones(20), "goal": np.full(20, -3.0)})

    model.train(data, epochs=30, batch_size=16, optimizer="sgd", lr=0.5, verbose=False)

    assert kernel.value is not None
    assert np.all(kernel.value >= 0.0)
    # The Fir reads the value, f(z) when transformed, not the variable.
    y = to_numpy(model({"x": np.ones((1, 3, 1))})["out"])
    np.testing.assert_allclose(y.ravel(), [kernel.value.sum()], rtol=1e-5, atol=1e-7)


def test_a_constraint_is_a_constraint_of_nnodely_or_a_low_high_tuple():
    assert repr(Parameter("p", value=0.5, constraint=(0.0, 1.0)).constraint) == (
        "Interval(low=0.0, high=1.0)"
    )
    with pytest.raises(TypeError, match="constraint is a constraint of nnodely"):
        Parameter("q", value=0.5, constraint="non_neg")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="constraint is a constraint of nnodely"):
        Parameter("r", value=0.5, constraint=keras.constraints.NonNeg())  # type: ignore[arg-type]


class _AtMost(C.Constraint):
    def project(self, w, dim_axes):
        return keras.ops.minimum(w, 1.0)


def test_a_constraint_of_your_own_is_refused():
    with pytest.raises(TypeError, match="A constraint of your own is not supported"):
        Parameter("capped", value=0.5, constraint=_AtMost())


def test_a_value_outside_its_set_is_refused():
    with pytest.raises(ValueError, match="the value given is outside the set"):
        Parameter("p", value=2.0, constraint=(0.0, 1.0))


def test_a_transformed_value_must_be_strictly_inside_its_set():
    Parameter("projected", value=0.0, constraint=C.Interval(0.0, 1.0))
    with pytest.raises(ValueError, match=r"no z gives the value given as f\(z\)"):
        Parameter(
            "transformed", value=0.0, constraint=C.Interval(0.0, 1.0, method=TRANSFORM)
        )


@pytest.mark.parametrize(
    "constraint, dim, message",
    [
        (C.Increasing(axis=2), (3,), "out of bounds"),
        (C.Increasing(), (1,), "has nothing to relate"),
        (C.Simplex(), (1,), "has nothing to relate"),
        (C.Symmetric(), (3, 2), "last two axes of dim equal"),
        (C.PositiveDefinite(), (3,), "last two axes of dim equal"),
        (C.Rotation(), (2, 3), "last two axes of dim equal"),
        (C.Rotation(), (1, 1), "does not apply to 1×1 matrices"),
        (C.Rotation(), (5, 5), "does not apply to 5×5 matrices"),
        (C.Inertia(), (4,), "Inertia needs the last axis of dim of 6"),
        (C.SpectralNorm(), (3,), "SpectralNorm needs matrices"),
        (C.Interval(low=[0.0, 1.0, 2.0]), (2,), "low of shape"),
        (C.Positive([0.0, 1.0, 2.0]), (2,), "eps of shape"),
    ],
)
def test_a_constraint_refuses_a_dim_it_has_no_meaning_for(constraint, dim, message):
    with pytest.raises(ValueError, match=message):
        Parameter("p", dim=dim, constraint=constraint)


@pytest.mark.parametrize(
    "make, error, message",
    [
        (lambda: C.Interval(), ValueError, "give low, high or both"),
        (lambda: C.Interval(1.0, 0.0), ValueError, "low must be below high"),
        (lambda: C.Positive(-1.0), ValueError, "use Interval"),
        (lambda: C.Positive(np.inf), ValueError, "finite and at least 0"),
        (lambda: C.Simplex(0.0), ValueError, "total is the sum, above 0"),
        (lambda: C.MaxNorm(0.0), ValueError, "max_value is the largest norm"),
        (lambda: C.PositiveDefinite(-1.0), ValueError, "eps is the smallest"),
        (lambda: C.Inertia(-1.0), ValueError, "eps is the smallest"),
        (
            lambda: C.SpectralNorm(method=TRANSFORM),
            ValueError,
            "use method='project'",
        ),
        (lambda: C.Positive(method="clip"), ValueError, "method must be one of"),
        (lambda: C.Increasing(axis=None), TypeError, "an integer; got None"),  # type: ignore[arg-type]
        (lambda: C.Simplex(axis=1.5), TypeError, "axis is a dim axis"),  # type: ignore[arg-type]
    ],
)
def test_a_constraint_checks_its_arguments(make, error, message):
    with pytest.raises(error, match=message):
        make()


def test_a_method_is_a_member_or_its_string():
    assert C.Positive(method="transform").method is TRANSFORM
    assert repr(C.Positive(1e-3, method=TRANSFORM)) == (
        "Positive(eps=0.001, method='transform')"
    )


def _built(parameter):
    x = Input("x", tw=1)
    Modely("assign_model", inputs=[x], outputs=[Output("y", parameter * x)]).build()
    return parameter


def test_assign_refuses_a_value_outside_the_set_and_keeps_the_old_one():
    gain = _built(Parameter("gain", value=0.5, constraint=C.Interval(0.0, 1.0)))
    gain.assign(0.25)
    with pytest.raises(ValueError, match="the value assigned is outside the set"):
        gain.assign(2.0)
    assert gain.value is not None
    np.testing.assert_allclose(gain.value, [0.25])


def test_assign_of_a_transformed_parameter_sets_the_z_of_the_value():
    gain = _built(
        Parameter("gain", value=0.5, constraint=C.Interval(0.0, 1.0, method=TRANSFORM))
    )
    gain.assign(0.25)
    assert gain.value is not None
    np.testing.assert_allclose(gain.value, [0.25], rtol=1e-6)
    np.testing.assert_allclose(to_numpy(gain.param), [np.log(0.25 / 0.75)], rtol=1e-5)


def test_model_parameters_shows_a_constraint_column_only_with_a_constraint():
    x = Input("x", tw=1)
    free = Parameter("free", value=1.0)
    plain = Modely("plain", inputs=[x], outputs=[Output("y", free * x)])
    assert "constraint" not in str(plain.parameters)

    bounded = Parameter("bounded", value=0.5, constraint=C.Interval(0.0, 1.0))
    both = Modely("both", inputs=[x], outputs=[Output("z", free * bounded * x)])
    table = str(both.parameters)
    assert "constraint" in table
    assert "Interval(low=0.0, high=1.0)" in table
