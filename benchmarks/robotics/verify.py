"""Every public name of the robotics of nnodely, checked on four robots and
three backends against independent references in float64.

The results are saved in verification.json, next to this file, and the page
docs/packages/robotics/validation/accuracy.md of the documentation is written
from them:

    python benchmarks/robotics/verify.py             # the page, from the saved results
    uv run --with mujoco --with "adam-robotics<0.4" python benchmarks/robotics/verify.py --measure

Only --measure runs the checks again, and replaces the saved results.

The references:

- the dynamics, the centre of mass and its Jacobian: MuJoCo;
- the poses: ADAM;
- the rest of the kinematics (Jacobians, their derivatives, velocities and
  accelerations of points seen from another frame, the readings of an IMU):
  finite differences of the poses of ADAM along the motion, computed without
  the formulas of the layers;
- the transforms: NumPy.

nnodely computes in float32, which rounds at about 1e-7; the finite
differences add about 1e-7 more.
"""

import json
import os
import platform
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RESULTS = os.path.join(HERE, "verification.json")
PAGE = os.path.join(
    HERE, "..", "..", "docs", "packages", "robotics", "validation", "accuracy.md"
)

import numpy as np

import robots

GRAVITY = np.array([0.0, 0.0, -9.81])
SAMPLES = int(os.environ.get("SAMPLES", 200))
BACKENDS = ("tensorflow", "torch", "jax")
POINTS = np.array([[0.05, 0.02, -0.03], [0.0, 0.0, 0.1]])
REFERENCE = {
    "panda": "panda_link3",
    "iiwa14": "iiwa_link_3",
    "z1": "link03",
    "piper": "link3",
}

# key: (layer, what it is called with, reference)
CHECKS = {
    "M": ("MassMatrix", "q", "MuJoCo"),
    "inverse": ("InverseDynamics", "q, qd, qdd", "MuJoCo"),
    "forward": ("ForwardDynamics", "q, qd, tau", "MuJoCo"),
    "bias": ("BiasForce", "q, qd", "MuJoCo"),
    "coriolis": ("CoriolisTerm", "q, qd", "MuJoCo, bias less gravity"),
    "gravity": ("GravityTerm", "q", "MuJoCo"),
    "regressor": (
        "Regressor",
        "q, qd, qdd; `Y @ Flatten()(robot.inertial_params)`",
        "MuJoCo inverse dynamics",
    ),
    "com": ("CenterOfMass", "q", "MuJoCo"),
    "com_jacobian": ("CenterOfMassJacobian", "q", "MuJoCo `mj_jacBodyCom`"),
    "pose": ("ForwardKinematics", "q; end effector", "ADAM"),
    "pose_relative": ("ForwardKinematics", "q; 2 points, reference", "ADAM"),
    "jacobian": ("Jacobian", "q; end effector", "differences of ADAM"),
    "jacobian_relative": ("Jacobian", "q; 2 points, reference", "differences of ADAM"),
    "jacobian_dot": ("JacobianDot", "q, qd; end effector", "differences of ADAM"),
    "jacobian_dot_relative": (
        "JacobianDot",
        "q, qd; 2 points, reference",
        "differences of ADAM",
    ),
    "velocity": ("FrameVelocity", "q, qd; 2 points, reference", "differences of ADAM"),
    "velocity_frame": (
        "FrameVelocity",
        'q, qd; 2 points, reference, `axes="frame"`',
        "differences of ADAM",
    ),
    "acceleration": (
        "FrameAcceleration",
        "q, qd, qdd; 2 points, reference",
        "differences of ADAM",
    ),
    "acceleration_frame": (
        "FrameAcceleration",
        'q, qd, qdd; 2 points, reference, `axes="frame"`',
        "differences of ADAM",
    ),
    "imu": ("Imu", "q, qd, qdd; 2 points", "differences of ADAM, gravity"),
}
# The rows of the transforms, key: (layer, how it is checked, reference)
TRANSFORM_ROWS = {
    "skew": ("Skew", "`Skew()(v) @ w`", "`np.cross(v, w)`"),
    "rp_to_trans": ("RpToTrans", "`RpToTrans()([R, p])`", "the transform"),
    "trans_to_R": ("TransToRp", "its rotation", "R"),
    "trans_to_p": ("TransToRp", "its translation", "p"),
}
PACKAGES = ("nnodely", "keras", "tensorflow", "torch", "jax", "mujoco", "adam-robotics")


def samples(name):
    rng = np.random.default_rng(0)
    n = len(robots.joints(name))
    return {
        "q": rng.uniform(-np.pi, np.pi, (SAMPLES, n)),
        "qd": rng.uniform(-2.0, 2.0, (SAMPLES, n)),
        "qdd": rng.uniform(-5.0, 5.0, (SAMPLES, n)),
        "tau": rng.uniform(-10.0, 10.0, (SAMPLES, n)),
    }


def transform_samples():
    rng = np.random.default_rng(1)
    v = rng.normal(size=(SAMPLES, 3))
    w = rng.normal(size=(SAMPLES, 3))
    q, _ = np.linalg.qr(rng.normal(size=(SAMPLES, 3, 3)))
    q *= np.sign(np.linalg.det(q))[:, None, None]
    p = rng.normal(size=(SAMPLES, 3))
    T = np.tile(np.eye(4), (SAMPLES, 1, 1))
    T[:, :3, :3], T[:, :3, 3] = q, p
    return {"v": v, "w": w, "R": q, "p": p, "T": T}


# ----------------------------------------------------------------------
# nnodely, in a worker process for one backend
# ----------------------------------------------------------------------


def worker(path):
    import keras

    from nnodely import (
        Constant,
        Flatten,
        Input,
        Modely,
        Output,
        RpToTrans,
        Skew,
        TransToRp,
    )
    from nnodely.robotics import (
        CenterOfMass,
        CenterOfMassJacobian,
        CoriolisTerm,
        BiasForce,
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

    data = dict(np.load(path))
    report = {"backend": keras.backend.backend()}
    for name in robots.ROBOTS:
        robot = Robot(
            RobotDef.from_urdf(robots.urdf(name), robots.joints(name)),
            gravity=tuple(GRAVITY),
            name=name,
        )
        n, ee, ref = robot.ndof, robots.end_effector(name), REFERENCE[name]
        q, qd, qdd, tau = (Input(k, dim=n) for k in ("q", "qd", "qdd", "tau"))
        points = Constant(f"{name}_points", value=POINTS)
        relative = {"point": points, "reference": ref}
        streams = {
            "M": MassMatrix(robot)(q),
            "inverse": InverseDynamics(robot)([q, qd, qdd]),
            "forward": ForwardDynamics(robot)([q, qd, tau]),
            "bias": BiasForce(robot)([q, qd]),
            "coriolis": CoriolisTerm(robot)([q, qd]),
            "gravity": GravityTerm(robot)(q),
            "regressor": Regressor(robot)([q, qd, qdd])
            @ Flatten()(robot.inertial_params),
            "com": CenterOfMass(robot)(q),
            "com_jacobian": CenterOfMassJacobian(robot)(q),
            "pose": ForwardKinematics(robot, ee)(q),
            "pose_relative": ForwardKinematics(robot, ee, **relative)(q),
            "jacobian": Jacobian(robot, ee)(q),
            "jacobian_relative": Jacobian(robot, ee, **relative)(q),
            "jacobian_dot": JacobianDot(robot, ee)([q, qd]),
            "jacobian_dot_relative": JacobianDot(robot, ee, **relative)([q, qd]),
            "velocity": FrameVelocity(robot, ee, **relative)([q, qd]),
            "velocity_frame": FrameVelocity(robot, ee, axes="frame", **relative)(
                [q, qd]
            ),
            "acceleration": FrameAcceleration(robot, ee, **relative)([q, qd, qdd]),
            "acceleration_frame": FrameAcceleration(
                robot, ee, axes="frame", **relative
            )([q, qd, qdd]),
            "imu": Imu(robot, ee, point=points)([q, qd, qdd]),
        }
        model = Modely(
            name,
            inputs=[q, qd, qdd, tau],
            outputs=[Output(k, s) for k, s in streams.items()],
        ).build()
        given = {
            k: data[f"{name}_{k}"].astype(np.float32) for k in ("q", "qd", "qdd", "tau")
        }
        result = model(given)
        report[name] = {
            k: np.asarray(result[k], dtype=np.float64).tolist() for k in streams
        }

    v, w = Input("v", dim=3), Input("w", dim=3)
    R, p, T = Input("R", dim=(3, 3)), Input("p", dim=3), Input("T", dim=(4, 4))
    R_out, p_out = TransToRp()(T)
    model = Modely(
        "transforms",
        inputs=[v, w, R, p, T],
        outputs=[
            Output("skew", Skew()(v) @ w),
            Output("rp_to_trans", RpToTrans()([R, p])),
            Output("trans_to_R", R_out),
            Output("trans_to_p", p_out),
        ],
    ).build()
    result = model(
        {
            k: data[f"transforms_{k}"].astype(np.float32)
            for k in ("v", "w", "R", "p", "T")
        }
    )
    report["transforms"] = {
        k: np.asarray(x, dtype=np.float64).tolist() for k, x in result.items()
    }
    print(json.dumps(report))


# ----------------------------------------------------------------------
# The references, in float64
# ----------------------------------------------------------------------


def vee(S):
    return np.array([S[2, 1] - S[1, 2], S[0, 2] - S[2, 0], S[1, 0] - S[0, 1]]) / 2.0


class Poses:
    """The poses of ADAM, and their derivatives along the motion by central
    differences."""

    def __init__(self, name):
        from adam.numpy import KinDynComputations

        self.kd = KinDynComputations(robots.urdf(name), robots.joints(name))
        self.ee, self.ref = robots.end_effector(name), REFERENCE[name]

    def pose(self, frame, q):
        return np.asarray(
            self.kd.forward_kinematics(frame, np.eye(4), q), dtype=np.float64
        )

    def placed(self, q, reference):
        """The rotation of the end effector and the positions of the points,
        in the root frame, or relative to the reference and in its axes."""
        T = self.pose(self.ee, q)
        if reference:
            T = np.linalg.inv(self.pose(self.ref, q)) @ T
        return T[:3, :3], T[:3, 3] + POINTS @ T[:3, :3].T

    def motion(self, path, reference, t=0.0, h=1e-5):
        """The velocity of the points and the angular velocity at time t of
        the motion q = path(t), as the reference sees them, in its axes."""
        (R0, x0), (R1, x1), (Rm, _) = (
            self.placed(path(s), reference) for s in (t + h, t - h, t)
        )
        omega = vee((R0 - R1) / (2 * h) @ Rm.T)
        return (x0 - x1) / (2 * h), omega

    def jacobian(self, q, reference, h=1e-5):
        """The Jacobians of the points, (2, 6, n): the motion along every joint."""
        columns = []
        for j in range(len(q)):
            step = np.eye(len(q))[j]
            v, omega = self.motion(lambda s: q + s * step, reference, h=h)
            columns.append(
                np.concatenate([v, np.tile(omega, (len(POINTS), 1))], axis=1)
            )
        return np.stack(columns, axis=-1)


def references(name, data):
    import mujoco

    model, order = robots.mujoco_model(name, tuple(GRAVITY))
    d = mujoco.MjData(model)
    nv = model.nv
    moving = [b for b in range(1, model.nbody) if model.body_weldid[b] != 0]
    masses = model.body_mass[moving]
    poses = Poses(name)
    out = {k: [] for k in CHECKS}

    def put(s, velocity=True):
        d.qpos[:] = 0.0
        d.qvel[:] = 0.0
        d.qpos[order] = data["q"][s]
        if velocity:
            d.qvel[order] = data["qd"][s]
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)
        mujoco.mj_comVel(model, d)

    def rne(s, acceleration, velocity=True):
        put(s, velocity)
        d.qacc[:] = 0.0
        if acceleration:
            d.qacc[order] = data["qdd"][s]
        result = np.zeros(nv)
        mujoco.mj_rne(model, d, int(acceleration), result)
        return result[order]

    for s in range(SAMPLES):
        q, qd, qdd = data["q"][s], data["qd"][s], data["qdd"][s]
        put(s)
        full = np.zeros((nv, nv))
        mujoco.mj_crb(model, d)
        mujoco.mj_fullM(model, d, full)
        out["M"].append(full[np.ix_(order, order)])
        out["com"].append(masses @ d.xipos[moving] / masses.sum())
        jac = np.zeros((3, nv))
        total = np.zeros((3, len(order)))
        for b, m in zip(moving, masses):
            mujoco.mj_jacBodyCom(model, d, jac, None, b)
            total += m * jac[:, order]
        out["com_jacobian"].append(total / masses.sum())
        inverse = rne(s, True)
        out["inverse"].append(inverse)
        out["regressor"].append(inverse)
        bias = rne(s, False)
        gravity = rne(s, False, velocity=False)
        out["bias"].append(bias)
        out["gravity"].append(gravity)
        out["coriolis"].append(bias - gravity)
        put(s)
        d.qfrc_applied[:] = 0.0
        d.qfrc_applied[order] = data["tau"][s]
        mujoco.mj_forward(model, d)
        out["forward"].append(d.qacc[order].copy())

        # Kinematics, from the poses of ADAM.
        out["pose"].append(poses.pose(poses.ee, q))
        R, x = poses.placed(q, True)
        relative = np.tile(np.eye(4), (len(POINTS), 1, 1))
        relative[:, :3, :3], relative[:, :3, 3] = R, x
        out["pose_relative"].append(relative)
        out["jacobian"].append(
            np.asarray(poses.kd.jacobian(poses.ee, np.eye(4), q))[:, 6:]
        )
        out["jacobian_relative"].append(poses.jacobian(q, True))
        h = 1e-4
        plain = [
            np.asarray(poses.kd.jacobian(poses.ee, np.eye(4), q + sign * h * qd))[:, 6:]
            for sign in (1, -1)
        ]
        out["jacobian_dot"].append((plain[0] - plain[1]) / (2 * h))
        moved = [poses.jacobian(q + sign * h * qd, True, h=1e-6) for sign in (1, -1)]
        out["jacobian_dot_relative"].append((moved[0] - moved[1]) / (2 * h))

        def path(t):
            return q + qd * t + 0.5 * qdd * t * t

        v, omega = poses.motion(path, True)
        velocity = np.concatenate([v, np.tile(omega, (len(POINTS), 1))], axis=1)
        out["velocity"].append(velocity)
        R_rel, _ = poses.placed(q, True)
        out["velocity_frame"].append(
            np.concatenate([velocity[:, :3] @ R_rel, velocity[:, 3:] @ R_rel], axis=1)
        )
        h = 1e-3
        _, x_plus = poses.placed(path(h), True)
        _, x_zero = poses.placed(path(0.0), True)
        _, x_minus = poses.placed(path(-h), True)
        a = (x_plus - 2 * x_zero + x_minus) / h**2
        alpha = (
            poses.motion(path, True, t=h)[1] - poses.motion(path, True, t=-h)[1]
        ) / (2 * h)
        acceleration = np.concatenate([a, np.tile(alpha, (len(POINTS), 1))], axis=1)
        out["acceleration"].append(acceleration)
        out["acceleration_frame"].append(
            np.concatenate(
                [acceleration[:, :3] @ R_rel, acceleration[:, 3:] @ R_rel], axis=1
            )
        )
        # The IMU: in the root frame, then in the axes of the end effector.
        R_w, _ = poses.placed(q, False)
        _, xw_plus = poses.placed(path(h), False)
        _, xw_zero = poses.placed(path(0.0), False)
        _, xw_minus = poses.placed(path(-h), False)
        a_w = (xw_plus - 2 * xw_zero + xw_minus) / h**2
        _, omega_w = poses.motion(path, False)
        gyro = np.tile(R_w.T @ omega_w, (len(POINTS), 1))
        out["imu"].append(np.concatenate([gyro, (a_w - GRAVITY) @ R_w], axis=1))
    return {k: np.array(v) for k, v in out.items()}


def transform_references(data):
    return {
        "skew": np.cross(data["v"], data["w"]),
        "rp_to_trans": data["T"],
        "trans_to_R": data["R"],
        "trans_to_p": data["p"],
    }


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------


def relative(a, b):
    return float(np.abs(np.asarray(a) - b).max() / max(np.abs(b).max(), 1e-12))


def measure():
    """Run every check: the results that page() writes, to be saved."""
    import importlib.metadata as md

    from nnodely.robotics import RobotDef

    folder = tempfile.mkdtemp()
    path = os.path.join(folder, "samples.npz")
    data = {name: samples(name) for name in robots.ROBOTS}
    tdata = transform_samples()
    arrays = {f"{n}_{k}": v for n, d in data.items() for k, v in d.items()}
    arrays.update({f"transforms_{k}": v for k, v in tdata.items()})
    np.savez(path, **arrays)

    truth = {}
    for name in robots.ROBOTS:
        print(f"references of {name}", flush=True)
        truth[name] = references(name, data[name])
    truth["transforms"] = transform_references(tdata)

    ours = {}
    for backend in BACKENDS:
        print(f"nnodely on {backend}", flush=True)
        result = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--worker", path],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "KERAS_BACKEND": backend},
        )
        ours[backend] = json.loads(result.stdout.strip().splitlines()[-1])

    # errors[row][backend]: [error, robot] for every robot.
    errors = {}
    for key in CHECKS:
        for name in robots.ROBOTS:
            for backend in BACKENDS:
                error = relative(ours[backend][name][key], truth[name][key])
                errors.setdefault(key, {}).setdefault(backend, []).append([error, name])
    for key in TRANSFORM_ROWS:
        for backend in BACKENDS:
            error = relative(ours[backend]["transforms"][key], truth["transforms"][key])
            errors.setdefault(key, {}).setdefault(backend, []).append(
                [error, "transforms"]
            )

    masses = {}
    for name in robots.ROBOTS:
        definition = RobotDef.from_urdf(robots.urdf(name), robots.joints(name))
        model, _ = robots.mujoco_model(name)
        moving = [b for b in range(1, model.nbody) if model.body_weldid[b] != 0]
        masses[name] = {
            "joints": f"{definition.ndof} ({definition.types})",
            "nnodely": float(definition.mass.sum()),
            "mujoco": float(model.body_mass[moving].sum()),
        }

    setup = {
        "samples": SAMPLES,
        "python": platform.python_version(),
        "versions": {package: md.version(package) for package in PACKAGES},
    }
    return {"setup": setup, "errors": errors, "masses": masses}


def page(results):
    """Write the page of the documentation from the saved results."""
    setup, errors, masses = results["setup"], results["errors"], results["masses"]
    v = setup["versions"]
    lines = [
        "# Accuracy",
        "",
        "Generated by `benchmarks/robotics/verify.py`.",
        "",
        f"Every layer, on {setup['samples']} random states of four robots and on the three backends of Keras, "
        "against an independent reference in float64. The largest error over the states, relative "
        "to the largest value of the reference. nnodely computes in float32, which rounds at "
        "about 1e-7; the finite differences add about 1e-7 more.",
        "",
        f"- nnodely {v['nnodely']}, Keras {v['keras']}: TensorFlow "
        f"{v['tensorflow']}, PyTorch {v['torch']}, JAX {v['jax']}.",
        f"- MuJoCo {v['mujoco']} for the dynamics and the centre of mass; ADAM "
        f"{v['adam-robotics']} for the poses; Python {setup['python']}.",
        "- States: q uniform in [-pi, pi], qd in [-2, 2], qdd in [-5, 5], tau in [-10, 10].",
        f"- `point=`: the two points {POINTS.tolist()} of the end effector; `reference=`: "
        + ", ".join(f"`{r}` of {n}" for n, r in REFERENCE.items())
        + ".",
        "- The finite differences are taken along the motion `q + qd t + qdd t^2/2`, of the "
        "positions and rotations ADAM gives: the velocity seen from the reference is the "
        "derivative of the position in its frame, the angular velocity that of the relative "
        "rotation.",
    ]
    details = [
        "",
        "## Every robot and backend",
        "",
        "| Layer | Called on | Reference | "
        + " | ".join(f"{n} {b}" for n in robots.ROBOTS for b in BACKENDS)
        + " |",
        "| --- | --- | --- |" + " --- |" * (len(robots.ROBOTS) * len(BACKENDS)),
    ]
    for key, (layer, call, source) in CHECKS.items():
        cells = []
        for name in robots.ROBOTS:
            for backend in BACKENDS:
                error = {robot: e for e, robot in errors[key][backend]}[name]
                cells.append(f"{error:.0e}")
        details.append(f"| `{layer}` | {call} | {source} | " + " | ".join(cells) + " |")

    details += [
        "",
        "## Transforms",
        "",
        "| Layer | Checked as | Reference | " + " | ".join(BACKENDS) + " |",
        "| --- | --- | --- |" + " --- |" * len(BACKENDS),
    ]
    for key, (layer, how, source) in TRANSFORM_ROWS.items():
        cells = [f"{errors[key][backend][0][0]:.0e}" for backend in BACKENDS]
        details.append(f"| `{layer}` | {how} | {source} | " + " | ".join(cells) + " |")

    details += [
        "",
        "## Description",
        "",
        "`RobotDef.from_urdf` and `Robot` make every layer above: the rows check them too. "
        "The masses they read, against those of MuJoCo for the bodies the joints move:",
        "",
        "| Robot | Joints | Bodies, total mass (kg), nnodely | MuJoCo |",
        "| --- | --- | --- | --- |",
    ]
    for name in robots.ROBOTS:
        mass = masses[name]
        details.append(
            f"| {name} | {mass['joints']} | {mass['nnodely']:.6f} | {mass['mujoco']:.6f} |"
        )
    lines += [
        "",
        "## Summary",
        "",
        "Every row of the tables below, the errors averaged over the robots (the mean), and the "
        "largest of them with where it is.",
        "",
        "| Layer | Checked on | "
        + " | ".join(f"mean {b}" for b in BACKENDS)
        + " | mean | largest | where |",
        "| --- | --- |" + " --- |" * len(BACKENDS) + " --- | --- | --- |",
    ]
    rows = {k: (layer, call) for k, (layer, call, _) in CHECKS.items()}
    rows.update({k: (layer, how) for k, (layer, how, _) in TRANSFORM_ROWS.items()})
    every = []
    for key, (layer, call) in rows.items():
        by_backend = errors[key]
        flat = [(e, name, b) for b, found in by_backend.items() for e, name in found]
        every += flat
        error, name, backend = max(flat)
        means = [f"{np.mean([e for e, _ in by_backend[b]]):.0e}" for b in BACKENDS]
        lines.append(
            f"| `{layer}` | {call} | "
            + " | ".join(means)
            + f" | {np.mean([e for e, _, _ in flat]):.0e} | {error:.0e} | {name}, {backend} |"
        )
    worst, name, backend = max(every)
    means = [
        f"{np.mean([e for e, _, b in every if b == backend_]):.0e}"
        for backend_ in BACKENDS
    ]
    lines += [
        "| **all** | | "
        + " | ".join(f"**{m}**" for m in means)
        + f" | **{np.mean([e for e, _, _ in every]):.0e}** | **{worst:.0e}** | {name}, {backend} |",
        "",
        f"**Largest error of all: {worst:.1e}.**",
    ]
    lines += details
    with open(PAGE, "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    print("written", os.path.normpath(PAGE), "; largest error", worst)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
    else:
        if "--measure" in sys.argv:
            with open(RESULTS, "w", encoding="utf-8") as file:
                json.dump(measure(), file, indent=1)
        with open(RESULTS, encoding="utf-8") as file:
            page(json.load(file))
