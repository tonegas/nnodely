import numpy as np
import pytest

from nnodely import (
    Constant,
    ConstraintMethod,
    DataLoader,
    Flatten,
    Input,
    Modely,
    Output,
    Parameter,
    set_seed,
)
from nnodely import constraints as C
from nnodely.robotics import (
    BiasForce,
    CenterOfMass,
    CenterOfMassJacobian,
    CoriolisTerm,
    ForwardDynamics,
    ForwardKinematics,
    FrameAcceleration,
    FrameVelocity,
    GravityTerm,
    Imu,
    InverseDynamics,
    Jacobian,
    JacobianDot,
    MassMatrix,
    Regressor,
    Robot,
    RobotDef,
)

from nnodely import TransToRp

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


def _robot(urdf, joints=None, **kwargs):
    """The robot of the URDF ``urdf``, its parameters ``kwargs``."""
    return Robot(RobotDef.from_urdf(urdf, joints), **kwargs)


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


def _value(value):
    """The value of a Parameter or a Constant that has one: ``value`` is
    ``None`` only for one declared without a value, before the build."""
    array = value.value
    assert array is not None
    return array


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
    robot = _robot(SPATIAL)
    assert robot.joints == ["q1", "q2", "q3"]
    assert robot.definition.types == "RPR"
    # The bracket is fixed to a: they are one body.
    assert robot.bodies == [["a", "bracket"], ["b"], ["c"]]
    assert robot.mass.shape.dim == (3,)
    assert (robot.com.shape.dim, robot.inertia.shape.dim) == ((3, 3), (3, 6))
    assert (robot.rotation.shape.dim, robot.translation.shape.dim) == (
        (3, 3, 3),
        (3, 3),
    )
    # The frame of q3 in its parent body: 0.4 m above b, without rotation.
    np.testing.assert_allclose(robot.definition.translation[2], [0, 0, 0.4], atol=1e-12)
    np.testing.assert_allclose(robot.definition.rotation[2], np.eye(3), atol=1e-12)
    np.testing.assert_allclose(_value(robot.nominal_mass), [3.5, 2.0, 1.0], rtol=1e-6)
    # A body of one link without rpy has the inertia of the URDF, (ixx, ixy,
    # ixz, iyy, iyz, izz), and its centre of mass.
    np.testing.assert_allclose(
        _value(robot.nominal_inertia)[2], [0.01, 0.0005, 0, 0.012, 0, 0.008], atol=1e-7
    )
    np.testing.assert_allclose(_value(robot.nominal_com)[2], [0.15, 0, 0.05], atol=1e-7)


def test_the_parameters_of_the_robot_start_from_the_urdf_values():
    robot = _robot(SPATIAL)
    mass, com, inertia = _values(robot, robot.mass, robot.com, robot.inertia)
    np.testing.assert_allclose(mass, _value(robot.nominal_mass), rtol=1e-5)
    np.testing.assert_allclose(com, _value(robot.nominal_com), atol=1e-6)
    np.testing.assert_allclose(inertia, _value(robot.nominal_inertia), atol=1e-6)
    method = ConstraintMethod.TRANSFORM
    assert isinstance(robot.mass, Parameter) and isinstance(robot.inertia, Parameter)
    assert isinstance(robot.com, Parameter)
    assert repr(robot.mass.constraint) == repr(C.Positive(1e-6, method=method))
    assert repr(robot.inertia.constraint) == repr(C.Inertia(1e-12, method=method))
    assert robot.com.constraint is None
    # The geometry of a URDF is that of its drawing: Constants.
    assert isinstance(robot.rotation, Constant)
    assert isinstance(robot.translation, Constant)


def test_the_inertial_parameters_follow_the_parameters_of_the_robot():
    robot = _robot(SPATIAL)
    (pi,) = _values(robot, robot.inertial_params)
    assert robot.inertial_params.shape.dim == (3, 10)
    np.testing.assert_allclose(pi, _value(robot.nominal_inertial_params), atol=1e-6)
    # The body of joint q3, one link: its mass, its first moment and its
    # inertia moved from the centre of mass to the origin of its frame.
    m, c = 1.0, np.array([0.15, 0.0, 0.05])
    inertia = np.array([[0.01, 0.0005, 0], [0.0005, 0.012, 0], [0, 0, 0.008]])
    origin = inertia + m * (c @ c * np.eye(3) - np.outer(c, c))
    expected = [m, *(m * c), *origin[[0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]]
    np.testing.assert_allclose(pi[2], expected, atol=1e-6)


def test_robot_reads_a_urdf_file(tmp_path):
    path = tmp_path / "planar.urdf"
    path.write_text(PLANAR)
    for source in (path, str(path)):
        robot = Robot(RobotDef.from_urdf(source))
        assert (robot.name, robot.joints, robot.bodies) == (
            "planar",
            ["j1", "j2"],
            [["l1"], ["l2", "tip"]],
        )


def test_robot_keeps_the_joints_asked_for_in_their_order():
    robot = _robot(SPATIAL, ["q3", "q1"])
    assert robot.joints == ["q3", "q1"]
    # q2 stays at zero: b and c move with q3 and q1 only.
    q, _, _ = _samples(2)
    full = _robot(SPATIAL)
    three = np.stack([q[:, 1], np.zeros(4, np.float32), q[:, 0]], -1)
    mass = _run(robot, lambda r, q: {"M": MassMatrix(r)(q)}, q=q)["M"]
    reference = _run(full, lambda r, q: {"M": MassMatrix(r)(q)}, q=three)["M"]
    np.testing.assert_allclose(
        mass, reference[:, [2, 0]][:, :, [2, 0]], rtol=1e-5, atol=1e-6
    )


@pytest.mark.slow
def test_dynamics_of_a_planar_arm_match_the_closed_form():
    robot = _robot(PLANAR, gravity=(0.0, -9.81, 0.0))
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
    robot = _robot(PLANAR)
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
    robot = _robot(SPATIAL)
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


@pytest.mark.slow
def test_inverse_dynamics_is_the_mass_matrix_times_the_acceleration_plus_the_bias():
    robot = _robot(SPATIAL)
    q, qd, qdd = _samples(3)
    result = _run(
        robot,
        lambda r, q, qd, qdd: {
            "tau": InverseDynamics(r)([q, qd, qdd]),
            "M": MassMatrix(r)(q),
            "bias": BiasForce(r)([q, qd]),
            "split": CoriolisTerm(r)([q, qd]) + GravityTerm(r)(q),
            "rebuilt": MassMatrix(r)(q) @ qdd + BiasForce(r)([q, qd]),
        },
        q=q,
        qd=qd,
        qdd=qdd,
    )
    np.testing.assert_allclose(result["tau"], result["rebuilt"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(result["split"], result["bias"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(result["M"], np.swapaxes(result["M"], 1, 2), atol=1e-6)
    assert np.all(np.linalg.eigvalsh(result["M"]) > 0)


def test_jacobian_maps_joint_velocities_to_the_velocity_of_the_frame():
    robot = _robot(SPATIAL)
    q, qd, _ = _samples(3, count=1)
    step = 1e-3
    result = _run(
        robot,
        lambda r, q, qd: {
            "pose": ForwardKinematics(r, "c")(q),
            "twist": Jacobian(r, "c")(q) @ qd,
        },
        q=np.concatenate([q - step * qd, q, q + step * qd]).astype(np.float32),
        qd=np.repeat(qd, 3, axis=0),
    )
    before, now, after = result["pose"]
    linear = (after[:3, 3] - before[:3, 3]) / (2 * step)
    skew = (after[:3, :3] - before[:3, :3]) / (2 * step) @ now[:3, :3].T
    angular = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
    np.testing.assert_allclose(result["twist"][1], np.r_[linear, angular], atol=2e-3)


@pytest.mark.parametrize(
    "urdf",
    [
        pytest.param(PLANAR, id="planar"),
        pytest.param(SPATIAL, id="spatial", marks=pytest.mark.slow),
    ],
)
def test_the_regressor_times_the_inertial_parameters_is_the_inverse_dynamics(urdf):
    robot = _robot(urdf)
    q, qd, qdd = _samples(robot.ndof)
    result = _run(
        robot,
        lambda r, q, qd, qdd: {
            "Y": Regressor(r)([q, qd, qdd]),
            "linear": Regressor(r)([q, qd, qdd]) @ Flatten()(r.nominal_inertial_params),
            "tau": InverseDynamics(r)([q, qd, qdd]),
        },
        q=q,
        qd=qd,
        qdd=qdd,
    )
    assert result["Y"].shape == (4, robot.ndof, 10 * robot.ndof)
    np.testing.assert_allclose(result["linear"], result["tau"], rtol=1e-4, atol=1e-4)
    # A body moves no joint after its own: the columns of the body of joint
    # j are zero on the rows of the joints that follow it in the chain.
    if urdf is PLANAR:
        np.testing.assert_allclose(result["Y"][:, 1, :10], 0.0, atol=1e-7)


def test_the_regressor_times_the_inertial_parameters_of_trained_bodies():
    urdf = _robot(SPATIAL)
    rng = np.random.default_rng(1)
    # Scaled by positive factors and moved, the bodies stay physical.
    robot = _robot(
        SPATIAL,
        mass=Parameter("moved_mass", value=_value(urdf.nominal_mass) * [0.7, 1.2, 1.5]),
        com=Parameter(
            "moved_com", value=_value(urdf.nominal_com) + rng.normal(0, 0.05, (3, 3))
        ),
        inertia=Parameter("moved_inertia", value=_value(urdf.nominal_inertia) * 1.3),
    )
    q, qd, qdd = _samples(robot.ndof)
    result = _run(
        robot,
        lambda r, q, qd, qdd: {
            "linear": Regressor(r)([q, qd, qdd]) @ Flatten()(r.inertial_params),
            "tau": InverseDynamics(r)([q, qd, qdd]),
        },
        q=q,
        qd=qd,
        qdd=qdd,
    )
    np.testing.assert_allclose(result["linear"], result["tau"], rtol=1e-4, atol=1e-4)


def test_robot_layers_keep_the_window_and_the_sequence():
    robot = _robot(SPATIAL)
    q = Input("q", dim=3, seq=4, tw=2)
    qd = Input("qd", dim=3, seq=4, tw=2)
    assert InverseDynamics(robot)([q, qd, qd]).shape.tuple == (4, 2, 3)
    assert Regressor(robot)([q, qd, qd]).shape.tuple == (4, 2, 3, 30)
    assert MassMatrix(robot)(q).shape.tuple == (4, 2, 3, 3)
    assert ForwardKinematics(robot, "c")(q).shape.tuple == (4, 2, 4, 4)
    assert Jacobian(robot, "c")(q).shape.tuple == (4, 2, 6, 3)


def test_dynamics_layers_of_one_robot_share_its_parameters():
    robot = _robot(SPATIAL)
    q, qd, tau = (Input(k, dim=3, tw=1) for k in ("q", "qd", "tau"))
    acc = ForwardDynamics(robot)([q, qd, tau])
    back = InverseDynamics(robot)([q, qd, acc])
    model = Modely("shared", inputs=[q, qd, tau], outputs=[Output("back", back)])
    assert [p.name for p in model.parameters] == [
        "spatial_mass",
        "spatial_com",
        "spatial_inertia",
    ]


def test_dynamics_layers_compute_with_the_parameters_given():
    robot = _robot(PLANAR, gravity=(0.0, -9.81, 0.0))
    heavier = Parameter("heavier", value=2 * _value(robot.nominal_mass))
    q = Input("q", dim=2, tw=1)
    model = Modely(
        "given",
        inputs=[q],
        outputs=[
            Output("own", GravityTerm(robot)(q)),
            Output("double", GravityTerm(robot, mass=heavier)(q)),
        ],
    ).build()
    result = model({"q": np.array([[[0.3, -0.4]]], np.float32)})
    np.testing.assert_allclose(
        to_numpy(result["double"]), 2 * to_numpy(result["own"]), rtol=1e-5
    )


@pytest.mark.slow
@pytest.mark.parametrize("method", list(ConstraintMethod))
def test_inverse_dynamics_learns_the_masses_from_torques(method):
    truth = _robot(PLANAR, gravity=(0.0, -9.81, 0.0))
    q, qd, qdd = _samples(2, count=256, seed=1)
    tau = _run(
        truth,
        lambda r, q, qd, qdd: {"tau": InverseDynamics(r)([q, qd, qdd])},
        q=q,
        qd=qd,
        qdd=qdd,
    )["tau"]

    # Masses of 1 kg, the centres of mass and the inertias of the URDF.
    mass = Parameter(
        "planar_mass", value=[1.0, 1.0], constraint=C.Positive(method=method)
    )
    robot = _robot(PLANAR, gravity=(0.0, -9.81, 0.0), mass=mass)
    Q, QD, QDD = (Input(k, dim=2, tw=1) for k in ("q", "qd", "qdd"))
    predicted = Output("tau_hat", InverseDynamics(robot)([Q, QD, QDD]))
    model = Modely("identify", inputs=[Q, QD, QDD], outputs=[predicted])
    model.minimize("torque", source=predicted, target=Input("tau", dim=2, tw=1))
    model.freeze(["planar_com", "planar_inertia"])
    model.build()
    data = DataLoader(model, source={"q": q, "qd": qd, "qdd": qdd, "tau": tau})
    model.train(train_data=data, epochs=300, lr=0.05, batch_size=64, **CONVERGED)
    np.testing.assert_allclose(_value(robot.mass), [M1, M2], rtol=2e-2)


@pytest.mark.slow
def test_robot_layers_save_load_and_export_keras(tmp_path):
    robot = _robot(SPATIAL)
    q, qd, tau = (Input(k, dim=3, tw=1) for k in ("q", "qd", "tau"))
    model = Modely(
        "robot_io",
        inputs=[q, qd, tau],
        outputs=[
            Output("acc", ForwardDynamics(robot)([q, qd, tau])),
            Output("J", Jacobian(robot, "c")(q)),
            Output("pi", robot.inertial_params),
        ],
    ).build()
    robot.mass.assign(_value(robot.mass) * 1.2)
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


@pytest.mark.slow
def test_every_robot_layer_exports_to_onnx(tmp_path):
    pytest.importorskip("onnxruntime")
    robot = _robot(SPATIAL)
    q, qd, qdd, tau = (Input(k, dim=3, tw=1) for k in ("q", "qd", "qdd", "tau"))
    streams = {
        "BiasForce": BiasForce(robot)([q, qd]),
        "CenterOfMass": CenterOfMass(robot)(q),
        "CenterOfMassJacobian": CenterOfMassJacobian(robot)(q),
        "CoriolisTerm": CoriolisTerm(robot)([q, qd]),
        "ForwardDynamics": ForwardDynamics(robot)([q, qd, tau]),
        "ForwardKinematics": ForwardKinematics(robot, "c")(q),
        "FrameAcceleration": FrameAcceleration(robot, "c")([q, qd, qdd]),
        "FrameVelocity": FrameVelocity(robot, "c", axes="frame")([q, qd]),
        "GravityTerm": GravityTerm(robot)(q),
        "Imu": Imu(robot, "c")([q, qd, qdd]),
        "InverseDynamics": InverseDynamics(robot)([q, qd, qdd]),
        "Jacobian": Jacobian(robot, "c")(q),
        "JacobianDot": JacobianDot(robot, "c")([q, qd]),
        "MassMatrix": MassMatrix(robot)(q),
        "Regressor": Regressor(robot)([q, qd, qdd]),
    }
    model = Modely(
        "robot_onnx",
        inputs=[q, qd, qdd, tau],
        outputs=[Output(f"{name}_out", stream) for name, stream in streams.items()],
    ).build()
    sample = np.array([[[0.3, -0.1, 0.5]]], np.float32)
    data = {"q": sample, "qd": -sample, "qdd": 2 * sample, "tau": 3 * sample}
    expected = model(data)

    model.export_onnx(tmp_path)
    result = Modely.run_onnx(tmp_path / "robot_onnx.onnx", data, return_dict=True)
    for name, value in expected.items():
        np.testing.assert_allclose(
            to_numpy(result[name]),
            to_numpy(value),
            rtol=1e-4,
            atol=1e-4,
            err_msg=name,
        )


def test_robot_layers_refuse_streams_of_the_wrong_size_or_number():
    robot = _robot(PLANAR)
    q = Input("q", dim=2, tw=1)
    with pytest.raises(ValueError, match=r"reads q with one feature per joint.*dim=2"):
        MassMatrix(robot)(Input("wrong", dim=3, tw=1))
    with pytest.raises(
        ValueError, match=r"called on the streams \[q, qd, qdd\], got 2"
    ):
        InverseDynamics(robot)([q, q])
    with pytest.raises(ValueError, match="same window"):
        BiasForce(robot)([q, Input("qd", dim=2, tw=3)])
    with pytest.raises(ValueError, match="frame 'hand' is no frame"):
        ForwardKinematics(robot, "hand")
    with pytest.raises(
        ValueError, match=r"named \['q', 'qd', 'qdd'\], got \['q', 'qd'\]"
    ):
        InverseDynamics(robot)({"q": q, "qd": q})


def test_robot_layers_take_their_streams_by_name():
    robot = _robot(SPATIAL)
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
    # The gravity torques of the planar arm see the masses, not the inertias.
    g = (0.0, -9.81, 0.0)
    heavier = Parameter("heavier", value=1.35 * RobotDef.from_urdf(PLANAR).mass)
    truth = _robot(PLANAR, gravity=g, mass=heavier)
    q = np.random.default_rng(2).uniform(-2, 2, (256, 2)).astype(np.float32)
    tau = _run(truth, lambda r, q: {"g": GravityTerm(r)(q)}, q=q)["g"]

    robot = _robot(PLANAR, gravity=g)
    Q = Input("q", dim=2, tw=1)
    predicted = Output("g", GravityTerm(robot)(Q))
    model = Modely("prior", inputs=[Q], outputs=[predicted])
    model.minimize("torque", source=predicted, target=Input("tau", dim=2, tw=1))
    model.minimize(
        "prior", source=robot.inertia, target=robot.nominal_inertia, gain=1.0
    )
    model.freeze(["planar_com"])
    model.build()
    robot.inertia.assign(_value(robot.inertia) * 1.5)
    data = DataLoader(model, source={"q": q, "tau": tau})
    model.train(train_data=data, epochs=500, lr=0.01, batch_size=64, **CONVERGED)
    np.testing.assert_allclose(_value(robot.mass), _value(heavier), rtol=1e-2)
    np.testing.assert_allclose(
        _value(robot.inertia), _value(robot.nominal_inertia), atol=1e-3
    )


def test_robot_refuses_what_it_cannot_model():
    with pytest.raises(ValueError, match="only fixed bases"):
        RobotDef.from_urdf(PLANAR.replace('type="fixed"', 'type="floating"'))
    # Once a revolute joint, whatever the type.
    with pytest.raises(ValueError, match="has the type 'prismtic', which is none"):
        RobotDef.from_urdf(PLANAR.replace('type="fixed"', 'type="prismtic"'))
    with pytest.raises(ValueError, match=r"root links \['base', 'floor'\]. Join"):
        RobotDef.from_urdf(
            PLANAR.replace(
                '<link name="base"/>', '<link name="base"/><link name="floor"/>'
            )
        )
    with pytest.raises(ValueError, match=r"\['j9'\] are no movable joints"):
        RobotDef.from_urdf(PLANAR, joints=["j1", "j9"])
    with pytest.raises(ValueError, match="gravity is the acceleration vector"):
        _robot(PLANAR, gravity=(0.0, 9.81))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"link 'l1' has an inertia no rigid body"):
        RobotDef.from_urdf(PLANAR.replace('ixx="0.06"', 'ixx="0.01"'))
    with pytest.raises(ValueError, match=r"link 'l1' has the mass 0.0"):
        RobotDef.from_urdf(PLANAR.replace(f'value="{M1}"', 'value="0"'))
    without = PLANAR.replace(f'<mass value="{M2}"/>', "").replace(
        'izz="0.05"', 'izz="0"'
    )
    with pytest.raises(ValueError, match=r"body of joint 'j2'.*has no mass"):
        RobotDef.from_urdf(
            without.replace('ixx="0.03"', 'ixx="0"').replace('iyy="0.03"', 'iyy="0"')
        )


def _pose(xyz, rpy=(0.0, 0.0, 0.0)):
    """The homogeneous transform of a translation and roll, pitch, yaw."""
    (cr, cp, cy), (sr, sp, sy) = np.cos(rpy), np.sin(rpy)
    T = np.eye(4)
    T[:3, :3] = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    T[:3, 3] = xyz
    return T


def _frame_poses(robot, frame, q):
    """The pose of ``frame`` of ``robot`` at every row of ``q``."""
    return _run(robot, lambda r, q: {"T": ForwardKinematics(r, frame)(q)}, q=q)["T"]


def test_a_robot_of_joint_types_has_its_frames_and_generic_bodies():
    base, ee = _pose([0.1, 0.2, 0.3], [0.3, 0.0, 0.0]), _pose([0.0, 0.0, 0.2])
    d = RobotDef.from_types("RPR", base=base, ee=ee)
    assert (d.name, d.types, d.ndof) == ("robot", "RPR", 3)
    assert d.joints == ["joint1", "joint2", "joint3"]
    assert d.links == ["base", "link1", "link2", "link3", "ee"]
    assert d.bodies == [["link1"], ["link2"], ["link3", "ee"]]
    # One row per joint, then the end effector: the first at the base.
    np.testing.assert_allclose(d.rotation[0], base[:3, :3])
    np.testing.assert_allclose(d.translation[[0, 3]], [base[:3, 3], ee[:3, 3]])
    np.testing.assert_allclose(d.rotation[1:3], np.tile(np.eye(3), (2, 1, 1)))
    np.testing.assert_allclose(d.mass, [1.0, 1.0, 1.0])
    np.testing.assert_allclose(
        d.inertial_params[0], [1, 0, 0, 0, 0.01, 0, 0, 0.01, 0, 0.01]
    )
    # Everything of a robot of joint types trains; here from its nominal
    # frames.
    robot = Robot(d, rotation=d.rotation, translation=d.translation)
    assert isinstance(robot.rotation, Parameter) and isinstance(
        robot.translation, Parameter
    )
    assert repr(robot.rotation.constraint) == repr(C.Rotation())
    q = np.array([[0.0, 0.0, 0.0], [0.5, 0.2, -0.3]], np.float32)
    T = _frame_poses(robot, "ee", q)
    np.testing.assert_allclose(T[0], base @ ee, atol=1e-6)
    # The prismatic joint slides along the z axis of its frame, there that
    # of the base.
    np.testing.assert_allclose(
        _frame_poses(robot, "link2", q)[1][:3, 3],
        base[:3, 3] + 0.2 * base[:3, 2],
        atol=1e-6,
    )


def test_a_robot_of_joint_types_starts_its_joints_a_small_random_step_away():
    base, ee = _pose([0.1, 0.2, 0.3], [0.3, 0.0, 0.0]), _pose([0.0, 0.0, 0.2])
    d = RobotDef.from_types("RPRR", base=base, ee=ee)
    set_seed(3)
    robot = Robot(d)
    R, p = _value(robot.rotation), _value(robot.translation)
    # The first frame and ee stay where the description puts them.
    np.testing.assert_allclose(R[[0, 4]], d.rotation[[0, 4]], atol=1e-6)
    np.testing.assert_allclose(p[[0, 4]], d.translation[[0, 4]], atol=1e-6)
    # The joints between, which the description puts on one another, are
    # turned by a few degrees and moved by a few centimetres.
    np.testing.assert_allclose(
        R[1:4] @ np.swapaxes(R[1:4], 1, 2), np.tile(np.eye(3), (3, 1, 1)), atol=1e-6
    )
    cos = (np.trace(R[1:4], axis1=1, axis2=2) - 1.0) / 2.0
    angle = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    assert np.all(angle > 0.1) and np.all(angle < 30.0)
    assert np.all(np.linalg.norm(p[1:4], axis=1) > 1e-4)
    assert np.abs(p[1:4]).max() < 0.06
    # The same seed gives the same start, whichever frame is read first.
    set_seed(3)
    again = Robot(d, name="again")
    np.testing.assert_array_equal(_value(again.translation), p)
    np.testing.assert_array_equal(_value(again.rotation), R)


@pytest.mark.slow
def test_a_robot_of_joint_types_computes_as_the_urdf_of_the_same_arm():
    # The joints of PLANAR turn about z: its frames are those of the chain.
    urdf = RobotDef.from_urdf(PLANAR)
    tip = _pose([L2, 0.0, 0.0])
    robot = Robot(
        RobotDef.from_types("RR", ee=tip),
        rotation=Constant(
            "planar_rotation", value=np.concatenate([urdf.rotation, [tip[:3, :3]]])
        ),
        translation=Constant(
            "planar_translation", value=np.concatenate([urdf.translation, [tip[:3, 3]]])
        ),
        mass=urdf.mass,
        com=urdf.com,
        inertia=urdf.inertia,
        gravity=(0.0, -9.81, 0.0),
    )
    reference = Robot(urdf, gravity=(0.0, -9.81, 0.0))
    q, qd, qdd = _samples(2)
    results = [
        _run(
            r,
            lambda r, q, qd, qdd, frame=frame: {
                "pose": ForwardKinematics(r, frame)(q),
                "J": Jacobian(r, frame)(q),
                "tau": InverseDynamics(r)([q, qd, qdd]),
                "imu": Imu(r, frame)([q, qd, qdd]),
            },
            q=q,
            qd=qd,
            qdd=qdd,
        )
        for r, frame in ((robot, "ee"), (reference, "tip"))
    ]
    for key in ("pose", "J", "tau", "imu"):
        np.testing.assert_allclose(
            results[0][key], results[1][key], rtol=1e-5, atol=1e-5
        )


def test_imu_reads_the_rates_of_its_frame():
    robot = _robot(SPATIAL)
    # A smooth motion, and the pose of c by its finite differences: on a step
    # long enough for the rounding of float32.
    t, step = np.array([0.3, 0.7]), 1e-2
    amplitude, rate = np.array([0.8, 0.2, 1.1]), np.array([1.3, 2.1, 0.7])
    times = (t[:, None] + step * np.array([-1.0, 0.0, 1.0])).reshape(-1)[:, None]
    q = (amplitude * np.sin(rate * times)).astype(np.float32)
    qd = (amplitude * rate * np.cos(rate * times)).astype(np.float32)
    qdd = (-amplitude * rate**2 * np.sin(rate * times)).astype(np.float32)
    result = _run(
        robot,
        lambda r, q, qd, qdd: {
            "T": ForwardKinematics(r, "c")(q),
            "imu": Imu(r, "c")([q, qd, qdd]),
        },
        q=q,
        qd=qd,
        qdd=qdd,
    )
    poses = result["T"].astype(np.float64).reshape(2, 3, 4, 4)
    before, now, after = poses[:, 0], poses[:, 1], poses[:, 2]
    R = now[:, :3, :3]
    acceleration = (after[:, :3, 3] - 2 * now[:, :3, 3] + before[:, :3, 3]) / step**2
    skew = np.swapaxes(R, 1, 2) @ (after[:, :3, :3] - before[:, :3, :3]) / (2 * step)
    gyro = np.stack([skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]], -1)
    specific = np.einsum("nji,nj->ni", R, acceleration - [0.0, 0.0, -9.81])
    imu = result["imu"].reshape(2, 3, 6)[:, 1]
    np.testing.assert_allclose(imu[:, :3], gyro, atol=1e-3)
    np.testing.assert_allclose(imu[:, 3:], specific, atol=1e-2)
    # At the root, still, it reads the gravity reversed.
    root = _run(
        robot,
        lambda r, q, qd, qdd: {"imu": Imu(r, "world")([q, qd, qdd])},
        q=q,
        qd=qd,
        qdd=qdd,
    )
    np.testing.assert_allclose(
        root["imu"], np.tile([0, 0, 0, 0, 0, 9.81], (6, 1)), atol=1e-6
    )


@pytest.mark.slow
def test_the_frames_of_a_robot_train_on_the_positions_of_its_end():
    truth = Robot(RobotDef.from_urdf(PLANAR))
    q = np.random.default_rng(3).uniform(-2, 2, (256, 2)).astype(np.float32)
    positions = _frame_poses(truth, "tip", q)[:, :3, 3]

    # The URDF arm, its second joint 10 cm too far from the first.
    urdf = RobotDef.from_urdf(PLANAR)
    translation = Parameter(
        "planar_translation", value=urdf.translation + [[0, 0, 0], [0.1, 0, 0]]
    )
    robot = Robot(urdf, translation=translation)
    Q = Input("q", dim=2, tw=1)
    T = ForwardKinematics(robot, "tip")(Q)
    predicted = Output("p", TransToRp()(T)[1])
    model = Modely("calibrate", inputs=[Q], outputs=[predicted])
    model.minimize("position", source=predicted, target=Input("p_meas", dim=3, tw=1))
    model.build()
    data = DataLoader(model, source={"q": q, "p_meas": positions})
    model.train(train_data=data, epochs=300, lr=0.01, batch_size=64, **CONVERGED)
    np.testing.assert_allclose(_value(translation)[1], [L1, 0, 0], atol=1e-3)


def test_robot_refuses_a_definition_or_parameters_it_cannot_use(tmp_path):
    with pytest.raises(TypeError, match=r"RobotDef.from_urdf\('panda.urdf'\)"):
        RobotDef("RR")  # type: ignore[call-arg]
    for types in ("RXR", ""):
        with pytest.raises(ValueError, match="types is one letter per joint"):
            RobotDef.from_types(types)
    for source in ("RR", tmp_path / "missing.urdf"):
        with pytest.raises(ValueError, match="is no URDF. Give the URDF text"):
            RobotDef.from_urdf(source)
    with pytest.raises(ValueError, match="base is the pose of the first joint"):
        RobotDef.from_types("RR", base=2 * np.eye(4))
    with pytest.raises(TypeError, match="definition is the description of the robot"):
        Robot("RR")  # type: ignore[arg-type]
    d = RobotDef.from_types("RR")
    with pytest.raises(ValueError, match=r"mass of 'robot' has D=\(2,\).*got D=\(3,\)"):
        Robot(d, mass=[1.0, 2.0, 3.0])
    computed = Parameter("m", value=[1.0, 2.0]) * 2.0
    with pytest.raises(TypeError, match="a stream the model computes"):
        Robot(d, mass=computed)


@pytest.mark.slow
def test_a_robot_of_joint_types_saves_loads_and_exports_keras(tmp_path):
    d = RobotDef.from_types("RPR", ee=_pose([0.1, 0.0, 0.05], [0.2, 0.1, 0.0]))
    d.links = ["base", "upper", "slider", "wrist", "tool"]
    moved = np.random.default_rng(4).normal(0, 0.2, (4, 3))
    robot = Robot(d, translation=moved)
    marker = Parameter("marker", value=[[0.02, 0.0, 0.01], [0.0, -0.03, 0.0]])
    q, qd, qdd = (Input(k, dim=3, tw=1) for k in ("q", "qd", "qdd"))
    model = Modely(
        "chain_io",
        inputs=[q, qd, qdd],
        outputs=[
            Output("T", ForwardKinematics(robot, "tool")(q)),
            Output("imu", Imu(robot, "tool", point=[0.0, 0.0, 0.02])([q, qd, qdd])),
            Output("tau", InverseDynamics(robot)([q, qd, qdd])),
            Output(
                "a",
                FrameAcceleration(
                    robot, "tool", point=marker, reference="upper", axes="frame"
                )([q, qd, qdd]),
            ),
            Output("Jd", JacobianDot(robot, "wrist", point=marker)([q, qd])),
            Output("com", CenterOfMass(robot)(q)),
        ],
    ).build()
    data = dict(zip(("q", "qd", "qdd"), (x[:, None] for x in _samples(3))))
    expected = {k: to_numpy(v) for k, v in model(data).items()}

    model.save(tmp_path / "chain")
    restored = Modely.load(tmp_path / "chain")
    for k, v in restored(data).items():
        np.testing.assert_allclose(to_numpy(v), expected[k], rtol=1e-5, atol=1e-5)

    model.export_keras(tmp_path, "chain")
    keras_model = Modely.import_keras(tmp_path / "chain.keras")
    for k, v in keras_model(data, training=False).items():  # type: ignore[union-attr]
        np.testing.assert_allclose(to_numpy(v), expected[k], rtol=1e-5, atol=1e-5)


def _motion(n, step, t=(0.3, 0.7)):
    """A smooth motion of ``n`` joints at the times ``t``, each with the
    times ``step`` before and after it: q, qd and qdd, rows by time."""
    times = (np.array(t)[:, None] + step * np.array([-1.0, 0.0, 1.0])).reshape(-1)
    amplitude, rate = np.linspace(0.8, 1.1, n), np.linspace(1.3, 0.7, n)
    phase = rate * times[:, None]
    return [
        (amplitude * f).astype(np.float32)
        for f in (
            np.sin(phase),
            rate * np.cos(phase),
            -(rate**2) * np.sin(phase),
        )
    ]


def _angular(R_before, R_now, R_after, step):
    """The angular velocity of the rotations R(t), in the axes they are
    given in, from their central difference."""
    skew = (R_after - R_before) / (2 * step) @ np.swapaxes(R_now, -1, -2)
    return np.stack([skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]], -1)


@pytest.mark.slow
def test_the_motion_of_points_of_a_frame_seen_from_another_matches_its_differences():
    # Two points fixed to c, seen from a, which moves too: their positions,
    # their velocities and their accelerations as a observes them.
    robot = _robot(SPATIAL)
    points = Constant("points", value=[[0.05, 0.0, 0.02], [0.0, 0.1, -0.03]])
    step = 1e-2
    q, qd, qdd = _motion(3, step)
    result = _run(
        robot,
        lambda r, q, qd, qdd: {
            "T": ForwardKinematics(r, "c", point=points, reference="a")(q),
            "v": FrameVelocity(r, "c", point=points, reference="a")([q, qd]),
            "a": FrameAcceleration(r, "c", point=points, reference="a")([q, qd, qdd]),
            "v_c": FrameVelocity(r, "c", point=points, reference="a", axes="frame")(
                [q, qd]
            ),
            "a_c": FrameAcceleration(r, "c", point=points, reference="a", axes="frame")(
                [q, qd, qdd]
            ),
            "J": Jacobian(r, "c", point=points, reference="a")(q),
            "Jd": JacobianDot(r, "c", point=points, reference="a")([q, qd]),
        },
        q=q,
        qd=qd,
        qdd=qdd,
    )
    at = {
        k: v.astype(np.float64).reshape(2, 3, *v.shape[1:]) for k, v in result.items()
    }
    T, v, a = at["T"], at["v"], at["a"]
    assert T.shape[2:] == (2, 4, 4) and v.shape[2:] == (2, 6)
    before, now, after = (slice(None), 0), (slice(None), 1), (slice(None), 2)
    np.testing.assert_allclose(
        v[now][..., :3],
        (T[after][..., :3, 3] - T[before][..., :3, 3]) / (2 * step),
        atol=2e-3,
    )
    np.testing.assert_allclose(
        v[now][..., 3:],
        _angular(
            T[before][..., :3, :3], T[now][..., :3, :3], T[after][..., :3, :3], step
        ),
        atol=2e-3,
    )
    np.testing.assert_allclose(a[now], (v[after] - v[before]) / (2 * step), atol=1e-2)
    # In the axes of c, each the same motion turned.
    Rt = np.swapaxes(T[..., :3, :3], -1, -2)
    for local, motion in (("v_c", v), ("a_c", a)):
        turned = np.concatenate(
            [Rt @ motion[..., :3, None], Rt @ motion[..., 3:, None]], -2
        )[..., 0]
        np.testing.assert_allclose(at[local], turned, atol=1e-5)
    # The Jacobian and its derivative give the same motion.
    rates = {
        k: x.astype(np.float64).reshape(2, 3, 1, 3, 1)
        for k, x in (("qd", qd), ("qdd", qdd))
    }
    np.testing.assert_allclose((at["J"] @ rates["qd"])[..., 0], v, atol=1e-5)
    np.testing.assert_allclose(
        (at["J"] @ rates["qdd"] + at["Jd"] @ rates["qd"])[..., 0], a, atol=1e-4
    )
    np.testing.assert_allclose(
        at["Jd"][now], (at["J"][after] - at["J"][before]) / (2 * step), atol=1e-2
    )


def test_a_point_moves_its_frame_and_each_of_several_is_computed_alone():
    robot = _robot(SPATIAL)
    q, qd, qdd = _samples(3)
    r = [[0.05, 0.0, 0.02], [0.0, 0.1, -0.03]]
    result = _run(
        robot,
        lambda rb, q, qd, qdd: {
            "T": ForwardKinematics(rb, "c")(q),
            "T_both": ForwardKinematics(rb, "c", point=Constant("both", value=r))(q),
            "imu_both": Imu(rb, "c", point=Constant("imu_both", value=r))([q, qd, qdd]),
            **{
                f"imu_{i}": Imu(rb, "c", point=Constant(f"imu_{i}", value=p))(
                    [q, qd, qdd]
                )
                for i, p in enumerate(r)
            },
        },
        q=q,
        qd=qd,
        qdd=qdd,
    )
    T = result["T"]
    moved = T[:, None, :3, 3] + np.einsum("bij,kj->bki", T[:, :3, :3], r)
    np.testing.assert_allclose(result["T_both"][..., :3, 3], moved, atol=1e-5)
    np.testing.assert_allclose(
        result["T_both"][..., :3, :3], np.repeat(T[:, None, :3, :3], 2, 1), atol=1e-6
    )
    for i in range(2):
        np.testing.assert_allclose(
            result["imu_both"][:, i], result[f"imu_{i}"], atol=1e-5
        )


def test_the_centre_of_mass_moves_as_its_jacobian_says_and_gives_the_gravity():
    robot = _robot(SPATIAL)
    step = 1e-2
    q, qd, _ = _motion(3, step, t=(0.4,))
    result = _run(
        robot,
        lambda r, q: {
            "com": CenterOfMass(r)(q),
            "Jc": CenterOfMassJacobian(r)(q),
            "g": GravityTerm(r)(q),
        },
        q=q,
    )
    com = result["com"].astype(np.float64)
    np.testing.assert_allclose(
        result["Jc"][1] @ qd[1], (com[2] - com[0]) / (2 * step), atol=1e-3
    )
    # g(q) = -M J_com^T g: the weight of the whole robot at its centre.
    mass = RobotDef.from_urdf(SPATIAL).mass.sum()
    np.testing.assert_allclose(
        result["g"],
        -mass * result["Jc"].transpose(0, 2, 1) @ [0.0, 0.0, -9.81],
        rtol=1e-4,
        atol=1e-4,
    )


def test_frame_layers_refuse_points_references_and_axes_they_cannot_use():
    robot = _robot(SPATIAL)
    q = Input("q", dim=3, tw=1)
    with pytest.raises(ValueError, match=r"point is the point of the frame.*\(2,\)"):
        Jacobian(robot, "c", point=[1.0, 2.0])
    with pytest.raises(TypeError, match="a stream the model computes"):
        FrameVelocity(robot, "c", point=Input("r", dim=3))
    with pytest.raises(ValueError, match="reference 'nowhere' is no frame"):
        ForwardKinematics(robot, "c", reference="nowhere")
    with pytest.raises(
        ValueError, match=r"axes must be one of \['frame', 'reference'\]"
    ):
        FrameAcceleration(robot, "c", axes="world")
    # A point given as values is a Parameter, which training moves.
    tool = Jacobian(robot, "c", point=[0.0, 0.0, 0.1], name="tool_jacobian")
    tool(q)
    assert isinstance(tool.weights["point"], Parameter)


def test_the_names_of_a_description_change_until_a_robot_is_made():
    d = RobotDef.from_types("RR")
    d.links = ["base", "shoulder", "elbow", "tool"]
    d.joints = ["j_shoulder", "j_elbow"]
    assert d.links == ["base", "shoulder", "elbow", "tool"]
    assert d.bodies == [["shoulder"], ["elbow", "tool"]]
    with pytest.raises(ValueError, match=r"links are 4 different names"):
        d.links = ["base", "a", "a", "b"]
    with pytest.raises(ValueError, match=r"joints are 2 different names"):
        d.joints = ["only"]
    robot = Robot(d)
    assert (robot.links, robot.joints) == (d.links, d.joints)
    with pytest.raises(ValueError, match="Rename them before making the Robot"):
        d.links = ["a", "b", "c", "d"]
    with pytest.raises(ValueError, match="frame 'ee' is no frame"):
        ForwardKinematics(robot, "ee")
    ForwardKinematics(robot, "tool")
