import numpy as np
import pytest

from nnodely import DataLoader, Input, Modely, Output, Parameter
from nnodely.layers.robotics import (
    BiasForce,
    CoriolisTerm,
    ForwardDynamics,
    ForwardKinematics,
    GravityTerm,
    InverseDynamics,
    Jacobian,
    MassMatrix,
    Regressor,
    Robot,
)

from conftest import CONVERGED, to_numpy

# A planar arm of two links in the x-y plane, the gravity along -y, with a
# massless tip link fixed at the end of the second.
L1, L2, M1, M2, C1, C2, I1, I2 = 1.0, 0.8, 2.0, 1.5, 0.5, 0.35, 0.1, 0.05
PLANAR = f"""<robot name="planar">
  <link name="base"/>
  <link name="l1"><inertial><origin xyz="{C1} 0 0"/><mass value="{M1}"/>
    <inertia ixx="0.06" ixy="0" ixz="0" iyy="0.06" iyz="0" izz="{I1}"/></inertial></link>
  <link name="l2"><inertial><origin xyz="{C2} 0 0"/><mass value="{M2}"/>
    <inertia ixx="0.03" ixy="0" ixz="0" iyy="0.03" iyz="0" izz="{I2}"/></inertial></link>
  <link name="tip"/>
  <joint name="j1" type="revolute"><parent link="base"/><child link="l1"/>
    <axis xyz="0 0 1"/></joint>
  <joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/>
    <origin xyz="{L1} 0 0"/><axis xyz="0 0 1"/></joint>
  <joint name="tip_joint" type="fixed"><parent link="l2"/><child link="tip"/>
    <origin xyz="{L2} 0 0"/></joint>
</robot>"""

# A spatial arm: a revolute joint, a fixed bracket with an inertia of its
# own, a prismatic joint and a revolute one, inertias rotated by their rpy.
SPATIAL = """<robot name="spatial">
  <link name="world"/>
  <link name="a"><inertial><origin xyz="0.1 0.02 0.3" rpy="0.1 0.2 0.3"/><mass value="3"/>
    <inertia ixx="0.05" ixy="0.001" ixz="0.002" iyy="0.04" iyz="0.003" izz="0.03"/></inertial></link>
  <link name="bracket"><inertial><origin xyz="0 0.1 0"/><mass value="0.5"/>
    <inertia ixx="0.002" ixy="0" ixz="0" iyy="0.003" iyz="0" izz="0.004"/></inertial></link>
  <link name="b"><inertial><origin xyz="0 0 0.2" rpy="0.3 0 0.1"/><mass value="2"/>
    <inertia ixx="0.025" ixy="0" ixz="0.001" iyy="0.02" iyz="0" izz="0.01"/></inertial></link>
  <link name="c"><inertial><origin xyz="0.15 0 0.05"/><mass value="1"/>
    <inertia ixx="0.01" ixy="0.0005" ixz="0" iyy="0.012" iyz="0" izz="0.008"/></inertial></link>
  <joint name="q1" type="revolute"><parent link="world"/><child link="a"/>
    <origin xyz="0 0 0.1"/><axis xyz="0 0 1"/></joint>
  <joint name="fix" type="fixed"><parent link="a"/><child link="bracket"/>
    <origin xyz="0 0 0.5" rpy="0 0.4 0"/></joint>
  <joint name="q2" type="prismatic"><parent link="bracket"/><child link="b"/>
    <origin xyz="0.1 0 0" rpy="0.2 0 0"/><axis xyz="1 0 0"/></joint>
  <joint name="q3" type="continuous"><parent link="b"/><child link="c"/>
    <origin xyz="0 0 0.4"/><axis xyz="0 1 1"/></joint>
</robot>"""


def _planar_reference(q, qd, qdd, g=9.81):
    """The closed-form mass matrix, Coriolis and gravity torques of PLANAR."""
    a, b = q
    da, db = qd
    m11 = I1 + I2 + M1 * C1**2 + M2 * (L1**2 + C2**2 + 2 * L1 * C2 * np.cos(b))
    m12 = I2 + M2 * (C2**2 + L1 * C2 * np.cos(b))
    M = np.array([[m11, m12], [m12, I2 + M2 * C2**2]])
    h = M2 * L1 * C2 * np.sin(b)
    C = np.array([-h * db * (2 * da + db), h * da**2])
    G = np.array(
        [
            (M1 * C1 + M2 * L1) * g * np.cos(a) + M2 * C2 * g * np.cos(a + b),
            M2 * C2 * g * np.cos(a + b),
        ]
    )
    return M, C, G, M @ qdd + C + G


def _run(robot, outputs, **data):
    streams = {k: Input(k, dim=robot.ndof, tw=1) for k in data}
    built = outputs(robot, *streams.values())
    model = Modely(
        "robot",
        inputs=list(streams.values()),
        outputs=[Output(k, v) for k, v in built.items()],
    ).build()
    return {
        k: to_numpy(v)[:, 0]
        for k, v in model({k: v[:, None] for k, v in data.items()}).items()
    }


def _samples(n, count=4, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.uniform(-2, 2, (count, n)).astype(np.float32) for _ in range(3)]


def _values(robot, *streams):
    """The values of streams computed from the parameters of ``robot``."""
    q = Input("q", dim=robot.ndof, tw=1)
    model = Modely(
        "values",
        inputs=[q],
        outputs=[Output("q_out", q)] + [Output(s.name, s) for s in streams],
    ).build()
    result = model({"q": np.zeros((1, 1, robot.ndof), np.float32)})
    return [to_numpy(result[s.name])[0] for s in streams]


def test_robot_reads_joints_bodies_and_parameters_from_the_urdf():
    robot = Robot.from_urdf(SPATIAL)
    assert robot.joints == ["q1", "q2", "q3"]
    # The bracket is fixed to a: they are one body.
    assert robot.bodies == [["a", "bracket"], ["b"], ["c"]]
    assert (robot.params.shape.dim, robot.mass.shape.dim) == ((3, 10), (3,))
    assert (robot.com.shape.dim, robot.inertia.shape.dim) == ((3, 3), (3, 6))
    np.testing.assert_allclose(robot.urdf_mass.value, [3.5, 2.0, 1.0], rtol=1e-6)
    # A body of one link without rpy has the inertia of the URDF, (ixx, ixy,
    # ixz, iyy, iyz, izz), and its centre of mass.
    np.testing.assert_allclose(
        robot.urdf_inertia.value[2], [0.01, 0.0005, 0, 0.012, 0, 0.008], atol=1e-7
    )
    np.testing.assert_allclose(robot.urdf_com.value[2], [0.15, 0, 0.05], atol=1e-7)


def test_the_parameters_of_the_robot_give_back_the_urdf_values():
    robot = Robot.from_urdf(SPATIAL)
    params, mass, inertia = _values(robot, robot.params, robot.mass, robot.inertia)
    np.testing.assert_allclose(params, robot.urdf_params.value, atol=1e-6)
    np.testing.assert_allclose(mass, robot.urdf_mass.value, rtol=1e-5)
    np.testing.assert_allclose(inertia, robot.urdf_inertia.value, atol=1e-6)
    np.testing.assert_allclose(robot.com.value, robot.urdf_com.value, atol=1e-7)
    # alpha is half the log of the mass.
    np.testing.assert_allclose(np.exp(2 * params[:, 0]), mass, rtol=1e-5)


def test_the_inertial_parameters_follow_the_parameters_of_the_robot():
    robot = Robot.from_urdf(SPATIAL)
    (pi,) = _values(robot, robot.inertial_params)
    assert robot.inertial_params.shape.dim == (3, 10)
    np.testing.assert_allclose(pi, robot.urdf_inertial_params.value, atol=1e-6)
    # The body of joint q3, one link: its mass, its first moment and its
    # inertia moved from the centre of mass to the origin of its frame.
    m, c = 1.0, np.array([0.15, 0.0, 0.05])
    inertia = np.array([[0.01, 0.0005, 0], [0.0005, 0.012, 0], [0, 0, 0.008]])
    origin = inertia + m * (c @ c * np.eye(3) - np.outer(c, c))
    expected = [m, *(m * c), *origin[[0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]]
    np.testing.assert_allclose(pi[2], expected, atol=1e-6)


def test_any_parameters_are_a_physical_body():
    robot = Robot.from_urdf(SPATIAL)
    rng = np.random.default_rng(0)
    alpha = Parameter("alpha", value=rng.normal(size=(3, 1)))
    shape = Parameter("shape", value=rng.normal(size=(3, 6)))
    other = Robot.from_urdf(SPATIAL, alpha=alpha, shape=shape)
    mass, inertia = _values(other, other.mass, other.inertia)
    assert np.all(mass > 0)
    matrices = inertia[:, [0, 1, 2, 1, 3, 4, 2, 4, 5]].reshape(-1, 3, 3)
    moments = np.linalg.eigvalsh(matrices)
    assert np.all(moments > 0)
    # The triangle inequality: each principal moment below the sum of the others.
    assert np.all(moments.sum(-1, keepdims=True) - 2 * moments > 0)
    assert robot.joints == other.joints


def test_robot_reads_a_urdf_file(tmp_path):
    path = tmp_path / "planar.urdf"
    path.write_text(PLANAR)
    robot = Robot.from_urdf(path)
    assert (robot.name, robot.joints, robot.bodies) == (
        "planar",
        ["j1", "j2"],
        [["l1"], ["l2", "tip"]],
    )


def test_robot_keeps_the_joints_asked_for_in_their_order():
    robot = Robot.from_urdf(SPATIAL, joints=["q3", "q1"])
    assert robot.joints == ["q3", "q1"]
    # q2 stays at zero: b and c move with q3 and q1 only.
    q, _, _ = _samples(2)
    full = Robot.from_urdf(SPATIAL)
    three = np.stack([q[:, 1], np.zeros(4, np.float32), q[:, 0]], -1)
    mass = _run(robot, lambda r, q: {"M": MassMatrix(r)(q)}, q=q)["M"]
    reference = _run(full, lambda r, q: {"M": MassMatrix(r)(q)}, q=three)["M"]
    np.testing.assert_allclose(
        mass, reference[:, [2, 0]][:, :, [2, 0]], rtol=1e-5, atol=1e-6
    )


def test_dynamics_of_a_planar_arm_match_the_closed_form():
    robot = Robot.from_urdf(PLANAR, gravity=(0.0, -9.81, 0.0))
    q, qd, qdd = _samples(2)
    result = _run(
        robot,
        lambda r, q, qd, qdd: {
            "M": MassMatrix(r)(q),
            "tau": InverseDynamics(r)([q, qd, qdd]),
            "bias": BiasForce(r)([q, qd]),
            "coriolis": CoriolisTerm(r)([q, qd]),
            "gravity": GravityTerm(r)(q),
        },
        q=q,
        qd=qd,
        qdd=qdd,
    )
    for s in range(len(q)):
        M, C, G, tau = _planar_reference(q[s], qd[s], qdd[s])
        np.testing.assert_allclose(result["M"][s], M, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(result["tau"][s], tau, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(result["bias"][s], C + G, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(result["coriolis"][s], C, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(result["gravity"][s], G, rtol=1e-5, atol=1e-4)


def test_kinematics_of_a_planar_arm_match_the_closed_form():
    robot = Robot.from_urdf(PLANAR)
    q, _, _ = _samples(2)
    result = _run(
        robot,
        lambda r, q: {
            "pose": ForwardKinematics(r, "tip")(q),
            "J": Jacobian(r, "tip")(q),
        },
        q=q,
    )
    a, b = q[:, 0], q[:, 1]
    x = L1 * np.cos(a) + L2 * np.cos(a + b)
    y = L1 * np.sin(a) + L2 * np.sin(a + b)
    np.testing.assert_allclose(
        result["pose"][:, :3, 3], np.stack([x, y, 0 * x], -1), atol=1e-5
    )
    np.testing.assert_allclose(result["pose"][:, 3], np.tile([0, 0, 0, 1], (4, 1)))
    np.testing.assert_allclose(result["pose"][:, 0, 0], np.cos(a + b), atol=1e-6)
    J = np.zeros((4, 6, 2))
    J[:, 0] = np.stack([-y, -L2 * np.sin(a + b)], -1)
    J[:, 1] = np.stack([x, L2 * np.cos(a + b)], -1)
    J[:, 5] = 1.0
    np.testing.assert_allclose(result["J"], J, atol=1e-5)


def test_forward_dynamics_inverts_inverse_dynamics_on_a_spatial_arm():
    robot = Robot.from_urdf(SPATIAL)
    q, qd, qdd = _samples(3)
    result = _run(
        robot,
        lambda r, q, qd, qdd: {
            "back": ForwardDynamics(r)([q, qd, InverseDynamics(r)([q, qd, qdd])])
        },
        q=q,
        qd=qd,
        qdd=qdd,
    )
    np.testing.assert_allclose(result["back"], qdd, rtol=1e-3, atol=1e-3)


def test_inverse_dynamics_is_the_mass_matrix_times_the_acceleration_plus_the_bias():
    robot = Robot.from_urdf(SPATIAL)
    q, qd, qdd = _samples(3)
    result = _run(
        robot,
        lambda r, q, qd, qdd: {
            "tau": InverseDynamics(r)([q, qd, qdd]),
            "M": MassMatrix(r)(q),
            "bias": BiasForce(r)([q, qd]),
            "split": CoriolisTerm(r)([q, qd]) + GravityTerm(r)(q),
        },
        q=q,
        qd=qd,
        qdd=qdd,
    )
    expected = np.einsum("sij,sj->si", result["M"], qdd) + result["bias"]
    np.testing.assert_allclose(result["tau"], expected, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(result["split"], result["bias"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(result["M"], np.swapaxes(result["M"], 1, 2), atol=1e-6)
    assert np.all(np.linalg.eigvalsh(result["M"]) > 0)


def test_jacobian_maps_joint_velocities_to_the_velocity_of_the_frame():
    robot = Robot.from_urdf(SPATIAL)
    q, qd, _ = _samples(3, count=1)
    step = 1e-3
    result = _run(
        robot,
        lambda r, q: {"pose": ForwardKinematics(r, "c")(q), "J": Jacobian(r, "c")(q)},
        q=np.concatenate([q - step * qd, q, q + step * qd]).astype(np.float32),
    )
    before, now, after = result["pose"]
    linear = (after[:3, 3] - before[:3, 3]) / (2 * step)
    skew = (after[:3, :3] - before[:3, :3]) / (2 * step) @ now[:3, :3].T
    angular = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
    np.testing.assert_allclose(
        result["J"][1] @ qd[0], np.r_[linear, angular], atol=2e-3
    )


@pytest.mark.parametrize("urdf", [PLANAR, SPATIAL], ids=["planar", "spatial"])
def test_the_regressor_times_the_standard_parameters_is_the_inverse_dynamics(urdf):
    robot = Robot.from_urdf(urdf)
    q, qd, qdd = _samples(robot.ndof)
    result = _run(
        robot,
        lambda r, q, qd, qdd: {
            "Y": Regressor(r)([q, qd, qdd]),
            "tau": InverseDynamics(r)([q, qd, qdd]),
        },
        q=q,
        qd=qd,
        qdd=qdd,
    )
    assert result["Y"].shape == (4, robot.ndof, 10 * robot.ndof)
    pi = robot.urdf_inertial_params.value.reshape(-1)
    expected = np.einsum("sij,j->si", result["Y"], pi)
    np.testing.assert_allclose(expected, result["tau"], rtol=1e-4, atol=1e-4)
    # A body moves no joint after its own: the columns of the body of joint
    # j are zero on the rows of the joints that follow it in the chain.
    if urdf is PLANAR:
        np.testing.assert_allclose(result["Y"][:, 1, :10], 0.0, atol=1e-7)


def test_the_regressor_times_the_inertial_parameters_of_trained_bodies():
    urdf = Robot.from_urdf(SPATIAL)
    rng = np.random.default_rng(1)
    theta = urdf.urdf_params.value + rng.normal(0, 0.2, urdf.urdf_params.value.shape)
    robot = Robot.from_urdf(
        SPATIAL,
        alpha=Parameter("moved_alpha", value=theta[:, :1]),
        shape=Parameter("moved_shape", value=theta[:, 1:7]),
        com=Parameter("moved_com", value=theta[:, 7:]),
    )
    q, qd, qdd = _samples(robot.ndof)
    result = _run(
        robot,
        lambda r, q, qd, qdd: {
            "Y": Regressor(r)([q, qd, qdd]),
            "tau": InverseDynamics(r)([q, qd, qdd]),
        },
        q=q,
        qd=qd,
        qdd=qdd,
    )
    (pi,) = _values(robot, robot.inertial_params)
    expected = np.einsum("sij,j->si", result["Y"], pi.reshape(-1))
    np.testing.assert_allclose(expected, result["tau"], rtol=1e-4, atol=1e-4)


def test_robot_layers_keep_the_window_and_the_sequence():
    robot = Robot.from_urdf(SPATIAL)
    q = Input("q", dim=3, seq=4, tw=2)
    qd = Input("qd", dim=3, seq=4, tw=2)
    assert InverseDynamics(robot)([q, qd, qd]).shape.tuple == (4, 2, 3)
    assert Regressor(robot)([q, qd, qd]).shape.tuple == (4, 2, 3, 30)
    assert MassMatrix(robot)(q).shape.tuple == (4, 2, 3, 3)
    assert ForwardKinematics(robot, "c")(q).shape.tuple == (4, 2, 4, 4)
    assert Jacobian(robot, "c")(q).shape.tuple == (4, 2, 6, 3)


def test_dynamics_layers_of_one_robot_share_its_parameters():
    robot = Robot.from_urdf(SPATIAL)
    q, qd, tau = (Input(k, dim=3, tw=1) for k in ("q", "qd", "tau"))
    acc = ForwardDynamics(robot)([q, qd, tau])
    back = InverseDynamics(robot)([q, qd, acc])
    model = Modely("shared", inputs=[q, qd, tau], outputs=[Output("back", back)])
    assert [p.name for p in model.parameters] == [
        "spatial_alpha",
        "spatial_shape",
        "spatial_com",
    ]


def test_dynamics_layers_compute_with_the_parameters_given():
    robot = Robot.from_urdf(PLANAR, gravity=(0.0, -9.81, 0.0))
    # alpha is half the log of the mass: the double mass, the same shape.
    heavier = Parameter(
        "heavier", value=robot.urdf_params.value[:, :1] + 0.5 * np.log(2.0)
    )
    q = Input("q", dim=2, tw=1)
    model = Modely(
        "given",
        inputs=[q],
        outputs=[
            Output("own", GravityTerm(robot)(q)),
            Output("double", GravityTerm(robot, alpha=heavier)(q)),
        ],
    ).build()
    result = model({"q": np.array([[[0.3, -0.4]]], np.float32)})
    np.testing.assert_allclose(
        to_numpy(result["double"]), 2 * to_numpy(result["own"]), rtol=1e-5
    )


@pytest.mark.slow
def test_inverse_dynamics_learns_the_masses_from_torques():
    truth = Robot.from_urdf(PLANAR, gravity=(0.0, -9.81, 0.0))
    q, qd, qdd = _samples(2, count=256, seed=1)
    tau = _run(
        truth,
        lambda r, q, qd, qdd: {"tau": InverseDynamics(r)([q, qd, qdd])},
        q=q,
        qd=qd,
        qdd=qdd,
    )["tau"]

    # Masses of 1 kg, the shape of the mass of the URDF.
    start = Parameter("start", value=np.zeros((2, 1)))
    robot = Robot.from_urdf(PLANAR, gravity=(0.0, -9.81, 0.0), alpha=start)
    Q, QD, QDD = (Input(k, dim=2, tw=1) for k in ("q", "qd", "qdd"))
    predicted = Output("tau_hat", InverseDynamics(robot)([Q, QD, QDD]))
    model = Modely("identify", inputs=[Q, QD, QDD], outputs=[predicted])
    model.minimize("torque", source=predicted, target=Input("tau", dim=2, tw=1))
    model.freeze(["planar_com", "planar_shape"])
    model.build()
    data = DataLoader(model, source={"q": q, "qd": qd, "qdd": qdd, "tau": tau})
    model.train(train_data=data, epochs=300, lr=0.05, batch_size=64, **CONVERGED)
    np.testing.assert_allclose(np.exp(2 * start.value[:, 0]), [M1, M2], rtol=2e-2)


def test_robot_layers_save_load_and_export_keras(tmp_path):
    robot = Robot.from_urdf(SPATIAL)
    q, qd, tau = (Input(k, dim=3, tw=1) for k in ("q", "qd", "tau"))
    model = Modely(
        "robot_io",
        inputs=[q, qd, tau],
        outputs=[
            Output("acc", ForwardDynamics(robot)([q, qd, tau])),
            Output("J", Jacobian(robot, "c")(q)),
            Output("mass", robot.mass),
            Output("params", robot.params),
        ],
    ).build()
    alpha = model.parameters["spatial_alpha"]
    alpha.param.assign(alpha.value + 0.2)  # type: ignore[union-attr]
    data = dict(zip(("q", "qd", "tau"), (x[:, None] for x in _samples(3))))
    expected = {k: to_numpy(v) for k, v in model(data).items()}

    model.save(tmp_path / "robot")
    restored = Modely.load(tmp_path / "robot")
    for k, v in restored(data).items():
        np.testing.assert_allclose(to_numpy(v), expected[k], rtol=1e-5, atol=1e-5)

    model.export_keras(tmp_path, "robot")
    keras_model = Modely.import_keras(tmp_path / "robot.keras")
    for k, v in keras_model(data, training=False).items():  # type: ignore[union-attr]
        np.testing.assert_allclose(to_numpy(v), expected[k], rtol=1e-5, atol=1e-5)


def test_robot_layers_refuse_streams_of_the_wrong_size_or_number():
    robot = Robot.from_urdf(PLANAR)
    q = Input("q", dim=2, tw=1)
    with pytest.raises(ValueError, match=r"reads q with one feature per joint.*dim=2"):
        MassMatrix(robot)(Input("wrong", dim=3, tw=1))
    with pytest.raises(
        ValueError, match=r"called on the streams \[q, qd, qdd\], got 2"
    ):
        InverseDynamics(robot)([q, q])
    with pytest.raises(ValueError, match="same window"):
        BiasForce(robot)([q, Input("qd", dim=2, tw=3)])
    with pytest.raises(ValueError, match="frame 'hand' is no link"):
        ForwardKinematics(robot, "hand")
    with pytest.raises(
        ValueError, match=r"named \['q', 'qd', 'qdd'\], got \['q', 'qd'\]"
    ):
        InverseDynamics(robot)({"q": q, "qd": q})


def test_robot_layers_take_their_streams_by_name():
    robot = Robot.from_urdf(SPATIAL)
    q, qd, qdd = _samples(3)
    result = _run(
        robot,
        lambda r, q, qd, qdd: {
            "list": InverseDynamics(r)([q, qd, qdd]),
            "named": InverseDynamics(r)({"qdd": qdd, "q": q, "qd": qd}),
        },
        q=q,
        qd=qd,
        qdd=qdd,
    )
    np.testing.assert_allclose(result["named"], result["list"], rtol=1e-6)


@pytest.mark.slow
def test_the_prior_keeps_the_parameters_the_data_do_not_see_at_the_urdf():
    # The gravity torques of the planar arm see the masses, not the shapes.
    g = (0.0, -9.81, 0.0)
    heavier = Parameter(
        "heavier", value=Robot.from_urdf(PLANAR).urdf_params.value[:, :1] + 0.3
    )
    truth = Robot.from_urdf(PLANAR, gravity=g, alpha=heavier)
    q = np.random.default_rng(2).uniform(-2, 2, (256, 2)).astype(np.float32)
    tau = _run(truth, lambda r, q: {"g": GravityTerm(r)(q)}, q=q)["g"]

    robot = Robot.from_urdf(PLANAR, gravity=g)
    Q = Input("q", dim=2, tw=1)
    predicted = Output("g", GravityTerm(robot)(Q))
    model = Modely("prior", inputs=[Q], outputs=[predicted])
    model.minimize("torque", source=predicted, target=Input("tau", dim=2, tw=1))
    model.minimize("prior", source=robot.params, target=robot.urdf_params, gain=1e-4)
    model.freeze(["planar_com"])
    model.build()
    shape = model.parameters["planar_shape"]
    shape.param.assign(shape.value + 0.3)  # type: ignore[union-attr]
    data = DataLoader(model, source={"q": q, "tau": tau})
    model.train(train_data=data, epochs=500, lr=0.01, batch_size=64, **CONVERGED)
    alpha = model.parameters["planar_alpha"]
    np.testing.assert_allclose(alpha.value, heavier.value, atol=1e-2)
    np.testing.assert_allclose(shape.value, robot.urdf_params.value[:, 1:7], atol=1e-2)


def test_robot_refuses_what_it_cannot_model():
    with pytest.raises(ValueError, match="only fixed bases"):
        Robot.from_urdf(PLANAR.replace('type="fixed"', 'type="floating"'))
    with pytest.raises(ValueError, match=r"\['j9'\] are no movable joints"):
        Robot.from_urdf(PLANAR, joints=["j1", "j9"])
    with pytest.raises(ValueError, match="gravity is the acceleration vector"):
        Robot.from_urdf(PLANAR, gravity=(0.0, 9.81))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"link 'l1' has an inertia no rigid body"):
        Robot.from_urdf(PLANAR.replace('ixx="0.06"', 'ixx="0.01"'))
    with pytest.raises(ValueError, match=r"link 'l1' has the mass 0.0"):
        Robot.from_urdf(PLANAR.replace(f'value="{M1}"', 'value="0"'))
    without = PLANAR.replace(f'<mass value="{M2}"/>', "").replace(
        'izz="0.05"', 'izz="0"'
    )
    with pytest.raises(ValueError, match=r"body of joint 'j2'.*has no mass"):
        Robot.from_urdf(
            without.replace('ixx="0.03"', 'ixx="0"').replace('iyy="0.03"', 'iyy="0"')
        )
