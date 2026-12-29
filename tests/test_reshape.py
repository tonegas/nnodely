from nnodely import Flatten, Input, Modely, Output, Reshape, Transpose
from conftest import to_numpy
import numpy as np
import pytest


@pytest.mark.parametrize(
    "dim, target, expected",
    [
        ((6,), (2, 3), (2, 3)),
        ((4, 3), -1, (12,)),
        ((4, 3), (2, -1), (2, 6)),
        ((4, 3), (-1, 2, 1), (6, 2, 1)),
        ((3,), (3, 1), (3, 1)),
    ],
)
def test_reshape_gives_the_values_row_by_row_as_numpy(dim, target, expected):
    # ------- Every sample reshaped by itself, the window kept -------
    x = Input("x", dim=dim, tw=2)
    reshaped = Reshape(target)(x)
    assert reshaped.shape.dimensions == ((), 2, expected)
    model = Modely(
        "reshape_values_model", inputs=[x], outputs=[Output("y", reshaped)]
    ).build()
    data = np.random.default_rng(0).normal(size=(3, 2, *dim))
    np.testing.assert_allclose(
        to_numpy(model({"x": data})["y"]), data.reshape(3, 2, *expected), rtol=1e-6
    )


def test_reshape_and_transpose_keep_a_dynamic_sequence():
    # ------- The length of the sequence is known only with the data -------
    x = Input("x", dim=(2, 3), seq=-1, tw=2)
    relations = {"flat": Flatten()(x), "transposed": x.T}
    model = Modely(
        "reshape_sequence_model",
        inputs=[x],
        outputs=[Output(name, relation) for name, relation in relations.items()],
    ).build()
    for steps in (1, 4):
        data = np.random.default_rng(steps).normal(size=(3, steps, 2, 2, 3))
        result = model({"x": data})
        np.testing.assert_allclose(
            to_numpy(result["flat"]), data.reshape(3, steps, 2, 6), rtol=1e-6
        )
        np.testing.assert_allclose(
            to_numpy(result["transposed"]), np.swapaxes(data, -1, -2), rtol=1e-6
        )


def test_flatten_is_reshape_to_one_axis():
    # ------- Flatten() is Reshape(-1), and needs no configuration -------
    m = Input("m", dim=(2, 3, 2))
    assert Flatten()(m).shape.dimensions == Reshape(-1)(m).shape.dimensions
    assert Flatten(m).shape.dimensions == ((), None, (12,))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "dim, axes, expected",
    [
        ((2, 3), None, (1, 0)),
        ((5, 2, 3), None, (0, 2, 1)),
        ((5, 2, 3), (1, 0, 2), (1, 0, 2)),
        ((5, 2, 3), (-1, 0, 1), (2, 0, 1)),
    ],
)
def test_transpose_orders_the_dim_axes_as_numpy(dim, axes, expected):
    # ------- Dim axis k of the result is dim axis axes[k] of x -------
    x = Input("x", dim=dim, tw=2)
    transposed = Transpose(axes)(x)
    model = Modely(
        "transpose_values_model", inputs=[x], outputs=[Output("y", transposed)]
    ).build()
    data = np.random.default_rng(0).normal(size=(3, 2, *dim))
    reference = np.transpose(data, (0, 1, *(2 + axis for axis in expected)))
    assert transposed.shape.dim == reference.shape[2:]
    np.testing.assert_allclose(to_numpy(model({"x": data})["y"]), reference, rtol=1e-6)


def test_dot_t_is_transpose_of_the_last_two_axes():
    m = Input("m", dim=(4, 2, 3))
    assert m.T.shape.dimensions == Transpose()(m).shape.dimensions
    assert m.T.shape.dim == (4, 3, 2)


def test_reshape_and_transpose_refuse_what_they_cannot_do():
    # ------- The messages name the stream and the fix -------
    m = Input("m", dim=(4, 3))
    with pytest.raises(
        ValueError,
        match=r"'m' holds 12 values, D=\(4, 3\), and the dim \(5, 2\) holds 10: "
        "give a dim of 12 values",
    ):
        Reshape((5, 2))(m)
    with pytest.raises(ValueError, match=r"holds a multiple of 5"):
        Reshape((5, -1))(m)
    for dim in ((2, -1, -1), (0, 12), (-2,)):
        with pytest.raises(ValueError, match="Reshape: dim is an integer or a tuple"):
            Reshape(dim)
    for dim in ((2.0, 6), "12", None, ()):
        with pytest.raises(TypeError, match="Reshape: dim is an integer or a tuple"):
            Reshape(dim)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="'v' has one dim axis.*nothing to swap"):
        Input("v", dim=3).T
    with pytest.raises(ValueError, match=r"a permutation of the dim axes of 'm'"):
        Transpose((0, 0))(m)
    with pytest.raises(ValueError, match=r"a permutation of the dim axes of 'm'"):
        Transpose((0, 1, 2))(m)
    with pytest.raises(TypeError, match="Transpose: axes is"):
        Transpose(1)  # type: ignore[arg-type]


def test_reshape_flatten_and_transpose_save_load_and_export(tmp_path):
    # ------- They come back from a file and from Keras, settings and all -------
    x = Input("x", dim=(2, 3), tw=2)
    relations = {
        "reshaped": Reshape((3, -1), name="reshape_layer")(x),
        "flat": Flatten(name="flatten_layer")(x),
        "transposed": Transpose((1, 0), name="transpose_layer")(x),
        "swapped": x.T,
    }
    model = Modely(
        "reshape_save_model",
        inputs=[x],
        outputs=[Output(name, relation) for name, relation in relations.items()],
    ).build()
    inputs = {
        "x": np.random.default_rng(1).normal(size=(3, 2, 2, 3)).astype(np.float32)
    }
    expected = model(inputs)

    model.save(tmp_path / "reshape")
    restored = Modely.load(tmp_path / "reshape")
    model.export_keras(tmp_path, "reshape")
    imported = Modely.import_keras(tmp_path / "reshape.keras")
    for result in (restored(inputs), imported(inputs)):  # type: ignore
        for name, value in expected.items():
            np.testing.assert_allclose(
                to_numpy(result[name]), to_numpy(value), rtol=1e-6, err_msg=name
            )
    nodes = {node.name: node for node in restored.flatten()._order}
    assert nodes["reshape_layer"].get_config() == {
        "name": "reshape_layer",
        "dim": (3, -1),
    }
    assert nodes["flatten_layer"].get_config() == {"name": "flatten_layer"}
    assert nodes["transpose_layer"].get_config() == {
        "name": "transpose_layer",
        "axes": (1, 0),
    }
