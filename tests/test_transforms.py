import itertools

import numpy as np
import pytest

from nnodely import (
    Adjoint,
    Constant,
    Cross,
    DataLoader,
    EulerToRot,
    Input,
    Modely,
    Output,
    Parameter,
    QuatToRot,
    RotToEuler,
    RotToQuat,
    RotVecToRot,
    RpToTrans,
    Skew,
    TransInv,
    TransToRp,
)

from conftest import CONVERGED, to_numpy


def _rotations(count, seed=0):
    """Random rotations, (count, 3, 3)."""
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(count, 3, 3)))
    return (q * np.sign(np.linalg.det(q))[:, None, None]).astype(np.float32)


def test_skew_multiplies_as_the_cross_product():
    a, b = Input("a", dim=3, tw=2), Input("b", dim=3, tw=2)
    S = Skew()(a)
    assert S.shape.dimensions == ((), 2, (3, 3))
    model = Modely(
        "skew_model",
        inputs=[a, b],
        outputs=[Output("Sb", S @ b), Output("cross", Cross()([a, b])), Output("S", S)],
    ).build()
    rng = np.random.default_rng(0)
    data = {k: rng.normal(size=(4, 2, 3)).astype(np.float32) for k in ("a", "b")}
    result = {k: to_numpy(v) for k, v in model(data).items()}
    np.testing.assert_allclose(result["Sb"], result["cross"], atol=1e-6)
    np.testing.assert_allclose(result["S"], -np.swapaxes(result["S"], -1, -2))


def test_trans_to_rp_takes_apart_what_rp_to_trans_builds():
    # ------- A stack of k transforms in a window, element by element -------
    R, p = Input("R", dim=(2, 3, 3), tw=2), Input("p", dim=(2, 3), tw=2)
    T = RpToTrans()([R, p])
    assert T.shape.dimensions == ((), 2, (2, 4, 4))
    R_back, p_back = TransToRp(name="parts")(T)
    assert (R_back.name, p_back.name) == ("parts_R", "parts_p")
    model = Modely(
        "pose_model",
        inputs=[R, p],
        outputs=[Output("T", T), Output("R_back", R_back), Output("p_back", p_back)],
    ).build()
    data = {
        "R": _rotations(12).reshape(3, 2, 2, 3, 3),
        "p": np.random.default_rng(1).normal(size=(3, 2, 2, 3)).astype(np.float32),
    }
    result = {k: to_numpy(v) for k, v in model(data).items()}
    np.testing.assert_allclose(result["T"][..., :3, :3], data["R"])
    np.testing.assert_allclose(result["T"][..., :3, 3], data["p"])
    np.testing.assert_allclose(
        result["T"][..., 3, :], np.broadcast_to([0, 0, 0, 1], (3, 2, 2, 4))
    )
    np.testing.assert_allclose(result["R_back"], data["R"])
    np.testing.assert_allclose(result["p_back"], data["p"])


def test_rp_to_trans_broadcasts_a_constant_translation_over_a_window():
    R = Input("R", dim=(3, 3), tw=3)
    p = Constant("p", value=[1.0, 2.0, 3.0])
    T = RpToTrans()([R, p])
    assert T.shape.dimensions == ((), 3, (4, 4))
    model = Modely("broadcast_model", inputs=[R], outputs=[Output("T", T)]).build()
    rotations = _rotations(6).reshape(2, 3, 3, 3)
    result = to_numpy(model({"R": rotations})["T"])
    np.testing.assert_allclose(result[..., :3, :3], rotations)
    np.testing.assert_allclose(
        result[..., :3, 3], np.broadcast_to([1, 2, 3], (2, 3, 3))
    )


def test_transform_layers_refuse_streams_of_the_wrong_shape():
    v, m, T = Input("v", dim=2), Input("m", dim=(3, 3)), Input("T", dim=(3, 4))
    with pytest.raises(
        ValueError, match=r"3-vectors along its last dim axis.*D=\(2,\)"
    ):
        Skew()(v)
    with pytest.raises(ValueError, match="the translation p, 3-vectors"):
        RpToTrans()([m, v])
    with pytest.raises(ValueError, match="the rotation R, 3x3 matrices"):
        RpToTrans()([v, m])
    with pytest.raises(ValueError, match=r"reads two streams, \[R, p\], got 1"):
        RpToTrans()(m)
    with pytest.raises(ValueError, match=r"4x4 matrices.*D=\(3, 4\)"):
        TransToRp()(T)


@pytest.mark.slow
def test_transform_layers_save_load_and_export(tmp_path):
    v = Input("v", dim=3, tw=1)
    R, p = Input("R", dim=(3, 3), tw=1), Input("p", dim=3, tw=1)
    T = RpToTrans(name="pose")([R, p])
    R_back, p_back = TransToRp(name="parts")(T)
    model = Modely(
        "transforms_save_model",
        inputs=[v, R, p],
        outputs=[
            Output("S", Skew(name="skew")(v)),
            Output("T", T),
            Output("R_back", R_back),
            Output("p_back", p_back),
            Output("angles", RotToEuler("ZXZ", name="angles_of")(R)),
            Output("turn", EulerToRot("ZYX", name="turn_of")(v)),
            Output("quat", RotToQuat(name="quat_of")(R)),
            Output("back", QuatToRot(name="quat_back")(RotToQuat()(R))),
            Output("vector", RotVecToRot(name="vector_of")(v)),
            Output("inverse", TransInv(name="inverse_of")(T)),
            Output("adjoint", Adjoint(name="adjoint_of")(T)),
        ],
    ).build()
    rng = np.random.default_rng(2)
    inputs = {
        "v": rng.normal(size=(3, 1, 3)).astype(np.float32),
        "R": _rotations(3)[:, None],
        "p": rng.normal(size=(3, 1, 3)).astype(np.float32),
    }
    expected = model(inputs)

    model.save(tmp_path / "transforms")
    restored = Modely.load(tmp_path / "transforms")
    model.export_keras(tmp_path, "transforms")
    imported = Modely.import_keras(tmp_path / "transforms.keras")
    for result in (restored(inputs), imported(inputs)):  # type: ignore
        for name, value in expected.items():
            np.testing.assert_allclose(
                to_numpy(result[name]), to_numpy(value), rtol=1e-6, err_msg=name
            )


EULER_AXES = [
    "".join(axes)
    for letters in ("xyz", "XYZ")
    for axes in itertools.product(letters, repeat=3)
    if axes[0] != axes[1] != axes[2]
]


def _turn(axis, angles):
    """The rotations about x, y or z by the angles (n,), (n, 3, 3)."""
    c, s, o, i = np.cos(angles), np.sin(angles), 0 * angles, 0 * angles + 1
    rows = {
        "x": [[i, o, o], [o, c, -s], [o, s, c]],
        "y": [[c, o, s], [o, i, o], [-s, o, c]],
        "z": [[c, -s, o], [s, c, o], [o, o, i]],
    }[axis]
    return np.moveaxis(np.array(rows), -1, 0)


def _euler_rotations(axes, angles):
    """The product of the rotations about ``axes``, computed by NumPy: on the
    left about the fixed axes, on the right about those of the body."""
    R = np.eye(3)
    for k, axis in enumerate(axes):
        turn = _turn(axis.lower(), angles[:, k])
        R = turn @ R if axes.islower() else R @ turn
    return R


def test_euler_to_rot_multiplies_the_rotations_about_its_axes():
    angles = np.random.default_rng(3).uniform(-3, 3, (5, 3))
    sequences = ["x", "y", "z", "xy", "ZX", *EULER_AXES]
    streams = {n: Input(f"angles{n}", dim=n) for n in (1, 2, 3)}
    model = Modely(
        "euler_model",
        inputs=list(streams.values()),
        outputs=[
            Output(f"R_{k}", EulerToRot(axes)(streams[len(axes)]))
            for k, axes in enumerate(sequences)
        ],
    ).build()
    result = model({f"angles{n}": angles[:, :n].astype(np.float32) for n in streams})
    for k, axes in enumerate(sequences):
        np.testing.assert_allclose(
            to_numpy(result[f"R_{k}"]),
            _euler_rotations(axes, angles),
            atol=1e-5,
            err_msg=axes,
        )


def test_rot_to_euler_gives_the_angles_of_the_rotation():
    # ------- The second angle in the range the layer gives, off its ends -------
    rng = np.random.default_rng(4)
    angles, inputs, outputs = {}, [], []
    for k, axes in enumerate(EULER_AXES):
        a = rng.uniform(-3, 3, (5, 3))
        a[:, 1] = rng.uniform(*((0.1, 3) if axes[0] == axes[2] else (-1.4, 1.4)), 5)
        angles[axes] = a
        inputs.append(Input(f"R_{k}", dim=(3, 3)))
        outputs.append(Output(f"angles_{k}", RotToEuler(axes)(inputs[-1])))
    model = Modely("angles_model", inputs=inputs, outputs=outputs).build()
    result = model(
        {
            f"R_{k}": _euler_rotations(axes, angles[axes]).astype(np.float32)
            for k, axes in enumerate(EULER_AXES)
        }
    )
    for k, axes in enumerate(EULER_AXES):
        np.testing.assert_allclose(
            to_numpy(result[f"angles_{k}"]), angles[axes], atol=1e-4, err_msg=axes
        )


def test_rot_to_euler_gives_back_the_rotation_where_its_axes_line_up():
    # The first and the third angle are not determined there, their sum is.
    R = Input("R", dim=(3, 3))
    model = Modely(
        "aligned_model",
        inputs=[R],
        outputs=[
            Output(f"R_{k}", EulerToRot(axes)(RotToEuler(axes)(R)))
            for k, axes in enumerate(EULER_AXES)
        ],
    ).build()
    for k, axes in enumerate(EULER_AXES):
        ends = (0.0, np.pi) if axes[0] == axes[2] else (-np.pi / 2, np.pi / 2)
        angles = np.array([[0.4, end, -1.1] for end in ends])
        rotations = _euler_rotations(axes, angles)
        result = model({"R": rotations.astype(np.float32)})
        np.testing.assert_allclose(
            to_numpy(result[f"R_{k}"]), rotations, atol=1e-5, err_msg=axes
        )


def test_euler_layers_keep_the_stack_the_window_and_the_sequence():
    angles = Input("angles", dim=(2, 3), tw=4, seq=5)
    R = EulerToRot()(angles)
    assert R.shape.dimensions == ((5,), 4, (2, 3, 3))
    back = RotToEuler()(R)
    assert back.shape.dimensions == ((5,), 4, (2, 3))
    model = Modely("shapes_model", inputs=[angles], outputs=[Output("a", back)]).build()
    data = np.random.default_rng(5).uniform(-1, 1, (3, 5, 4, 2, 3)).astype(np.float32)
    np.testing.assert_allclose(to_numpy(model({"angles": data})["a"]), data, atol=1e-5)


def test_the_angles_of_a_mounting_are_learned_through_both_euler_layers():
    # ------- The gradient of both: the angles of R(rpy) R(mount) -------
    rng = np.random.default_rng(6)
    mount = np.array([0.2, -0.1, 0.3])
    rpy = rng.uniform(-0.5, 0.5, (64, 3))
    rotations = _euler_rotations("xyz", rpy) @ _euler_rotations("xyz", mount[None])
    read = np.stack(
        [
            np.arctan2(rotations[:, 2, 1], rotations[:, 2, 2]),
            -np.arcsin(rotations[:, 2, 0]),
            np.arctan2(rotations[:, 1, 0], rotations[:, 0, 0]),
        ],
        -1,
    )
    angles, target = Input("rpy", dim=3, tw=1), Input("read", dim=3, tw=1)
    learned = Parameter("mount", value=np.zeros(3))
    seen = RotToEuler()(EulerToRot()(angles) @ EulerToRot()(learned))
    model = Modely("mount_model", inputs=[angles], outputs=[Output("seen", seen)])
    model.minimize("angles", source=seen, target=target)
    model.build()
    data = DataLoader(model, source={"rpy": rpy, "read": read})
    model.train(train_data=data, epochs=100, batch_size=16, lr=0.02, **CONVERGED)
    np.testing.assert_allclose(to_numpy(learned.value), mount, atol=1e-2)


@pytest.mark.parametrize("axes", ["", "xyzx", "xYz", "xxy", "abc"])
@pytest.mark.parametrize("layer", [EulerToRot, RotToEuler])
def test_euler_layers_refuse_what_is_no_sequence_of_axes(layer, axes):
    with pytest.raises(ValueError, match=f"{layer.__name__}: axes is .* rotation axes"):
        layer(axes)


def test_euler_layers_refuse_other_types_counts_and_shapes():
    with pytest.raises(TypeError, match="axes is one to three rotation axes"):
        EulerToRot(3)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="axes is three rotation axes"):
        RotToEuler("xy")
    with pytest.raises(ValueError, match=r"the angles about 'z', 1 along.*D=\(3,\)"):
        EulerToRot("z")(Input("rpy", dim=3))
    with pytest.raises(ValueError, match=r"3x3 matrices.*D=\(4, 4\)"):
        RotToEuler()(Input("T", dim=(4, 4)))


def _axis_turns(axes, angles):
    """The rotations about unit ``axes`` (n, 3) by ``angles`` (n,), as turns
    about z in a frame whose z is the axis."""
    frames = []
    for axis in axes:
        x = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
        x /= np.linalg.norm(x)
        frames.append(np.stack([x, np.cross(axis, x), axis], -1))
    F = np.array(frames)
    return F @ _turn("z", angles) @ np.swapaxes(F, -1, -2)


def _axes_and_angles():
    """Random turns, then the half turns and those next to none."""
    rng = np.random.default_rng(7)
    axes = np.concatenate(
        [rng.normal(size=(12, 3)), np.eye(3), rng.normal(size=(4, 3))]
    )
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    angles = np.concatenate(
        [rng.uniform(0, 3.1, 12), np.full(3, np.pi), [0.0, 1e-4, 9e-3, 2e-2]]
    )
    return axes, angles


def test_quaternions_and_rotation_vectors_give_the_turn_about_their_axis():
    axes, angles = _axes_and_angles()
    xyz, w = axes * np.sin(angles / 2)[:, None], np.cos(angles / 2)[:, None]
    q, v = Input("q", dim=4), Input("v", dim=3)
    model = Modely(
        "turn_model",
        inputs=[q, v],
        outputs=[
            Output("R_q", QuatToRot()(q)),
            Output("R_opposite", QuatToRot()(-3 * q)),
            Output("R_v", RotVecToRot()(v)),
        ],
    ).build()
    # A quaternion of any length, and its opposite, are the same rotation.
    result = model(
        {
            "q": np.concatenate([w, xyz], -1),
            "v": axes * angles[:, None],
        }
    )
    for name, value in result.items():
        np.testing.assert_allclose(
            to_numpy(value), _axis_turns(axes, angles), atol=1e-6, err_msg=name
        )


def test_rot_to_quat_gives_the_unit_quaternion_of_positive_w():
    axes, angles = _axes_and_angles()
    xyz, w = axes * np.sin(angles / 2)[:, None], np.cos(angles / 2)[:, None]
    R = Input("R", dim=(3, 3))
    model = Modely(
        "quaternion_model", inputs=[R], outputs=[Output("q", RotToQuat()(R))]
    ).build()
    q = to_numpy(model({"R": _axis_turns(axes, angles)})["q"])
    # At a half turn w is 0, and both signs are right.
    half = angles == np.pi
    expected = np.concatenate([w, xyz], -1)
    np.testing.assert_allclose(q[~half], expected[~half], atol=1e-6)
    np.testing.assert_allclose(np.abs(q[half]), np.abs(expected[half]), atol=1e-6)


def _poses(count, seed):
    """Random homogeneous transforms, (count, 4, 4)."""
    T = np.tile(np.eye(4), (count, 1, 1))
    T[:, :3, :3] = _rotations(count, seed)
    T[:, :3, 3] = np.random.default_rng(seed).normal(size=(count, 3))
    return T.astype(np.float32)


def test_trans_inv_is_the_inverse_matrix():
    T = Input("T", dim=(2, 4, 4), tw=2)
    inverse = TransInv()(T)
    assert inverse.shape == T.shape
    model = Modely("inverse_model", inputs=[T], outputs=[Output("inv", inverse)])
    data = _poses(12, seed=8).reshape(3, 2, 2, 4, 4)
    np.testing.assert_allclose(
        to_numpy(model.build()({"T": data})["inv"]), np.linalg.inv(data), atol=1e-5
    )


def test_adjoint_moves_velocities_and_forces_between_the_frames_of_a_body():
    T, V_b, F_a = Input("T", dim=(4, 4)), Input("V_b", dim=6), Input("F_a", dim=6)
    Ad = Adjoint()(T)
    model = Modely(
        "adjoint_model",
        inputs=[T, V_b, F_a],
        outputs=[Output("V_a", Ad @ V_b), Output("F_b", Ad.T @ F_a)],
    ).build()
    rng = np.random.default_rng(9)
    data = {
        "T": _poses(5, seed=9),
        "V_b": rng.normal(size=(5, 6)).astype(np.float32),
        "F_a": rng.normal(size=(5, 6)).astype(np.float32),
    }
    result = {k: to_numpy(v) for k, v in model(data).items()}

    # ------- The velocity of the body at a: v + w x (a - b), in the axes of a -------
    R, p = data["T"][:, :3, :3], data["T"][:, :3, 3]
    v, w = (np.einsum("nij,nj->ni", R, part) for part in np.split(data["V_b"], 2, -1))
    expected = np.concatenate([v + np.cross(w, -p), w], -1)
    np.testing.assert_allclose(result["V_a"], expected, atol=1e-5)
    # ------- The power of the force does not depend on the frame -------
    np.testing.assert_allclose(
        np.sum(result["F_b"] * data["V_b"], -1),
        np.sum(data["F_a"] * result["V_a"], -1),
        atol=1e-5,
    )


def test_a_rotation_is_learned_as_a_vector_from_zero_and_as_a_quaternion():
    # The gradient of RotVecToRot at zero, and those of both quaternion layers.
    turn = _axis_turns(np.array([[0.6, 0.0, 0.8]]), np.array([0.5]))[0]
    x = np.random.default_rng(10).normal(size=(64, 3))
    R = Input("R", dim=(3, 3), tw=1)
    point, seen = Input("x", dim=3, tw=1), Input("y", dim=3, tw=1)
    v = Parameter("v", value=np.zeros(3))
    q = Parameter("q", value=[1.0, 0.0, 0.0, 0.0])
    by_vector = RotVecToRot()(v) @ point
    by_quaternion = QuatToRot()(RotToQuat()(R @ QuatToRot()(q))) @ point
    model = Modely(
        "learn_model",
        inputs=[R, point],
        outputs=[Output("a", by_vector), Output("b", by_quaternion)],
    )
    model.minimize("vector", source=by_vector, target=seen)
    model.minimize("quaternion", source=by_quaternion, target=seen)
    model.build()
    data = DataLoader(
        model,
        source={"R": np.tile(np.eye(3), (64, 1, 1)), "x": x, "y": x @ turn.T},
    )
    model.train(train_data=data, epochs=100, batch_size=16, lr=0.02, **CONVERGED)
    np.testing.assert_allclose(to_numpy(v.value), [0.3, 0.0, 0.4], atol=1e-2)
    learned = to_numpy(q.value)
    np.testing.assert_allclose(
        learned / np.linalg.norm(learned),
        [np.cos(0.25), 0.6 * np.sin(0.25), 0.0, 0.8 * np.sin(0.25)],
        atol=1e-2,
    )


def test_quaternion_vector_and_transform_layers_refuse_what_they_cannot_read():
    v, m = Input("v", dim=3), Input("m", dim=(3, 3))
    with pytest.raises(ValueError, match=r"quaternions, 4 values.*D=\(3,\)"):
        QuatToRot()(v)
    with pytest.raises(ValueError, match=r"rotations, 3x3 matrices.*D=\(3,\)"):
        RotToQuat()(v)
    with pytest.raises(ValueError, match=r"rotation vectors, 3 values.*D=\(4,\)"):
        RotVecToRot()(Input("q", dim=4))
    for layer in (TransInv, Adjoint):
        with pytest.raises(ValueError, match=r"transforms, 4x4 matrices.*D=\(3, 3\)"):
            layer()(m)
