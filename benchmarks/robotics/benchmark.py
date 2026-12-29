"""The speed of every robotics layer of nnodely (TensorFlow, PyTorch, JAX),
against MuJoCo and ADAM where they compute the same.

The results are saved in performance.json, next to this file, and the page
docs/packages/robotics/validation/speed.md of the documentation is written
from them:

    python benchmarks/robotics/benchmark.py          # the page, from the saved results
    uv run --with mujoco --with "adam-robotics<0.4" python benchmarks/robotics/benchmark.py --measure

Only --measure times the layers again, and replaces the saved results: they
were measured on the machine the page names.

Every backend of Keras runs in a process of its own, chosen when Keras is
imported. verify.py gives the accuracy of the same layers.
"""

import json
import os
import platform
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RESULTS = os.path.join(HERE, "performance.json")
PAGE = os.path.join(
    HERE, "..", "..", "docs", "packages", "robotics", "validation", "speed.md"
)

import numpy as np

import robots

GRAVITY = (0.0, 0.0, -9.81)
SAMPLES = 1000
BACKENDS = ("tensorflow", "torch", "jax")
PACKAGES = ("nnodely", "keras", "tensorflow", "torch", "jax", "mujoco", "adam-robotics")
# key: the layer, as the table names it
NAMES = {
    "M": "MassMatrix",
    "inverse": "InverseDynamics",
    "forward": "ForwardDynamics",
    "bias": "BiasForce",
    "coriolis": "CoriolisTerm",
    "gravity": "GravityTerm",
    "regressor": "Regressor",
    "com": "CenterOfMass",
    "com_jacobian": "CenterOfMassJacobian",
    "pose": "ForwardKinematics",
    "jacobian": "Jacobian",
    "jacobian_dot": "JacobianDot",
    "velocity": "FrameVelocity",
    "acceleration": "FrameAcceleration",
    "imu": "Imu",
}


def samples(name):
    rng = np.random.default_rng(0)
    n = len(robots.joints(name))
    return {
        "q": rng.uniform(-np.pi, np.pi, (SAMPLES, n)),
        "qd": rng.uniform(-2.0, 2.0, (SAMPLES, n)),
        "qdd": rng.uniform(-5.0, 5.0, (SAMPLES, n)),
        "tau": rng.uniform(-10.0, 10.0, (SAMPLES, n)),
    }


def median_time(function, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def worker(path):
    import keras

    from nnodely import (
        Input,
        Modely,
        Output,
    )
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

    data = dict(np.load(path))
    report = {"backend": keras.backend.backend()}
    for name in robots.ROBOTS:
        robot = Robot(
            RobotDef.from_urdf(robots.urdf(name), robots.joints(name)), gravity=GRAVITY
        )
        n, ee = robot.ndof, robots.end_effector(name)
        q, qd, qdd, tau = (Input(k, dim=n) for k in ("q", "qd", "qdd", "tau"))
        layers = {
            "M": ([q], lambda: MassMatrix(robot)(q)),
            "inverse": ([q, qd, qdd], lambda: InverseDynamics(robot)([q, qd, qdd])),
            "forward": ([q, qd, tau], lambda: ForwardDynamics(robot)([q, qd, tau])),
            "bias": ([q, qd], lambda: BiasForce(robot)([q, qd])),
            "coriolis": ([q, qd], lambda: CoriolisTerm(robot)([q, qd])),
            "gravity": ([q], lambda: GravityTerm(robot)(q)),
            "regressor": ([q, qd, qdd], lambda: Regressor(robot)([q, qd, qdd])),
            "com": ([q], lambda: CenterOfMass(robot)(q)),
            "com_jacobian": ([q], lambda: CenterOfMassJacobian(robot)(q)),
            "pose": ([q], lambda: ForwardKinematics(robot, ee)(q)),
            "jacobian": ([q], lambda: Jacobian(robot, ee)(q)),
            "jacobian_dot": ([q, qd], lambda: JacobianDot(robot, ee)([q, qd])),
            "velocity": ([q, qd], lambda: FrameVelocity(robot, ee)([q, qd])),
            "acceleration": (
                [q, qd, qdd],
                lambda: FrameAcceleration(robot, ee)([q, qd, qdd]),
            ),
            "imu": ([q, qd, qdd], lambda: Imu(robot, ee)([q, qd, qdd])),
        }
        timing = {}
        for key, (inputs, make) in layers.items():
            model = Modely(
                f"{name}_{key}", inputs=inputs, outputs=[Output("y", make())]
            ).build()
            given = {
                s.name: data[f"{name}_{s.name}"].astype(np.float32) for s in inputs
            }
            one = {k: v[:1] for k, v in given.items()}
            # The first call of a shape traces (TensorFlow) or compiles (JAX).
            first = median_time(lambda: model(one), 1)
            for _ in range(3):
                model(one)
                model(given)
            timing[key] = {
                "one": median_time(lambda: model(one), 30),
                "batch": median_time(lambda: model(given), 10) / SAMPLES,
                "first": first,
            }
        report[name] = timing
    print(json.dumps(report))


def mujoco_run(name, data):
    import mujoco

    model, order = robots.mujoco_model(name, GRAVITY)
    d = mujoco.MjData(model)
    nv, last = model.nv, model.nbody - 1
    full = np.zeros((nv, nv))
    jac = np.zeros((3, nv)), np.zeros((3, nv))
    result = np.zeros(nv)
    motion = np.zeros(6)

    def put(s, velocity=True):
        d.qpos[order] = data["q"][s]
        d.qvel[order] = data["qd"][s] if velocity else 0.0

    def mass(s):
        put(s)
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)
        mujoco.mj_crb(model, d)
        mujoco.mj_fullM(model, d, full)

    def rne(s, acceleration, velocity=True):
        put(s, velocity)
        d.qacc[order] = data["qdd"][s] if acceleration else 0.0
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)
        mujoco.mj_comVel(model, d)
        mujoco.mj_rne(model, d, int(acceleration), result)

    def forward(s):
        put(s)
        d.qfrc_applied[order] = data["tau"][s]
        mujoco.mj_forward(model, d)

    def pose(s):
        put(s)
        mujoco.mj_kinematics(model, d)

    def jacobian(s):
        pose(s)
        mujoco.mj_comPos(model, d)
        mujoco.mj_jacBody(model, d, jac[0], jac[1], last)

    def jacobian_dot(s):
        pose(s)
        mujoco.mj_comPos(model, d)
        mujoco.mj_comVel(model, d)
        mujoco.mj_jacDot(model, d, jac[0], jac[1], d.xpos[last], last)

    def velocity(s):
        pose(s)
        mujoco.mj_comPos(model, d)
        mujoco.mj_comVel(model, d)
        mujoco.mj_objectVelocity(model, d, mujoco.mjtObj.mjOBJ_BODY, last, motion, 0)

    def acceleration(s):
        rne(s, True)
        mujoco.mj_rnePostConstraint(model, d)
        mujoco.mj_objectAcceleration(
            model, d, mujoco.mjtObj.mjOBJ_BODY, last, motion, 0
        )

    def coriolis(s):
        rne(s, False)
        rne(s, False, velocity=False)

    calls = {
        "M": mass,
        "inverse": lambda s: rne(s, True),
        "forward": forward,
        "bias": lambda s: rne(s, False),
        "coriolis": coriolis,
        "gravity": lambda s: rne(s, False, velocity=False),
        "com": lambda s: (pose(s), mujoco.mj_comPos(model, d)),
        "pose": pose,
        "jacobian": jacobian,
        "jacobian_dot": jacobian_dot,
        "velocity": velocity,
        "acceleration": acceleration,
    }
    return {
        key: median_time(lambda: [call(s) for s in range(SAMPLES)], 3) / SAMPLES
        for key, call in calls.items()
    }


def adam_run(name, data):
    from adam.numpy import KinDynComputations

    kd = KinDynComputations(
        robots.urdf(name), robots.joints(name), gravity=np.array([*GRAVITY, 0, 0, 0])
    )
    H, zero, frame = np.eye(4), np.zeros(6), robots.end_effector(name)

    def mass(s):
        return np.asarray(kd.mass_matrix(H, data["q"][s]))

    def bias(s):
        return np.asarray(kd.bias_force(H, data["q"][s], zero, data["qd"][s]))

    calls = {
        "M": mass,
        # ADAM 0.3 has no RNEA nor ABA of its own for a fixed base: they are
        # its mass matrix and bias force combined.
        "inverse": lambda s: (
            mass(s) @ np.concatenate([zero, data["qdd"][s]]) + bias(s).reshape(-1)
        ),
        "forward": lambda s: np.linalg.solve(
            mass(s)[6:, 6:], data["tau"][s] - bias(s).reshape(-1)[6:]
        ),
        "bias": bias,
        "coriolis": lambda s: kd.coriolis_term(H, data["q"][s], zero, data["qd"][s]),
        "gravity": lambda s: kd.gravity_term(H, data["q"][s]),
        "com": lambda s: kd.CoM_position(H, data["q"][s]),
        "pose": lambda s: kd.forward_kinematics(frame, H, data["q"][s]),
        "jacobian": lambda s: kd.jacobian(frame, H, data["q"][s]),
        "jacobian_dot": lambda s: kd.jacobian_dot(
            frame, H, data["q"][s], zero, data["qd"][s]
        ),
    }
    count = 200  # ADAM is slow: timed on fewer samples
    timing = {}
    for key, call in calls.items():
        try:
            timing[key] = (
                median_time(lambda: [call(s) for s in range(count)], 1) / count
            )
        except Exception:  # a function this version of ADAM does not have
            pass
    return timing


def us(seconds):
    if seconds is None:
        return "–"
    value = seconds * 1e6
    return f"{value:.1f}" if value < 100 else f"{value:.0f}"


def cpu():
    try:
        return subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        return platform.processor()


def measure():
    """Time every layer: the results that page() writes, to be saved."""
    import importlib.metadata as md

    folder = tempfile.mkdtemp()
    path = os.path.join(folder, "samples.npz")
    data = {name: samples(name) for name in robots.ROBOTS}
    np.savez(path, **{f"{n}_{k}": v for n, d in data.items() for k, v in d.items()})

    reference = {}
    for name in robots.ROBOTS:
        print(f"MuJoCo and ADAM on {name}", flush=True)
        reference[name] = {
            "mujoco": mujoco_run(name, data[name]),
            "adam": adam_run(name, data[name]),
        }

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

    setup = {
        "machine": cpu(),
        "system": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "samples": SAMPLES,
        "versions": {package: md.version(package) for package in PACKAGES},
    }
    return {"setup": setup, "reference": reference, "nnodely": ours}


def page(results):
    """Write the page of the documentation from the saved results."""
    setup, reference, ours = results["setup"], results["reference"], results["nnodely"]
    v = setup["versions"]
    samples = setup["samples"]
    lines = [
        "# Speed",
        "",
        "Generated by `benchmarks/robotics/benchmark.py`.",
        "",
        f"- Machine: {setup['machine']}, {setup['system']}, Python "
        f"{setup['python']}, everything on the CPU.",
        f"- nnodely {v['nnodely']}, Keras {v['keras']}: TensorFlow "
        f"{v['tensorflow']}, PyTorch {v['torch']}, JAX {v['jax']}. Float32.",
        f"- MuJoCo {v['mujoco']}, its C functions called from Python one state at a time. "
        f"Float64. ADAM {v['adam-robotics']}, NumPy backend, one state at a time, float64 "
        "(ADAM 0.4 and 0.5 fail on NumPy 2.4).",
        f"- {samples} random states per robot. nnodely calls a built `Modely` on NumPy arrays, "
        'which runs it compiled (`model.jit_compile = "auto"`: a graph on TensorFlow, XLA on '
        "JAX, op by op on PyTorch), on one state (`1`, the time of the call) and on the "
        f"{samples} states at once (`batch`, the time of the call divided by the states), after "
        "a first call of each shape. MuJoCo and ADAM have no batch: one call per state.",
        "- MuJoCo computes the frame layers at the origin of the last body; `–` where a library "
        "has no such function.",
        "",
    ]
    details = [
        "",
        "## Every robot",
        "",
        "Microseconds per state.",
        "",
    ]
    header = (
        "| Robot | Layer | MuJoCo | ADAM | "
        + " | ".join(f"{b} 1 | {b} batch" for b in BACKENDS)
        + " |"
    )
    details += [header, "| --- | --- | --- | --- |" + " --- | --- |" * len(BACKENDS)]
    for name in robots.ROBOTS:
        for key, layer in NAMES.items():
            cells = [
                us(reference[name]["mujoco"].get(key)),
                us(reference[name]["adam"].get(key)),
            ]
            for b in BACKENDS:
                t = ours[b][name][key]
                cells += [us(t["one"]), us(t["batch"])]
            details.append(f"| {name} | `{layer}` | " + " | ".join(cells) + " |")

    details += [
        "",
        "## First call",
        "",
        "Milliseconds of the first call of a built model on one state: TensorFlow traces a "
        "graph, JAX compiles with XLA, PyTorch runs it as every other call. A new shape of the "
        "data, such as another batch size, is a first call again.",
        "",
        "| Robot | Layer | " + " | ".join(BACKENDS) + " |",
        "| --- | --- |" + " --- |" * len(BACKENDS),
    ]
    for name in robots.ROBOTS:
        for key, layer in NAMES.items():
            cells = [f"{ours[b][name][key]['first'] * 1e3:.0f}" for b in BACKENDS]
            details.append(f"| {name} | `{layer}` | " + " | ".join(cells) + " |")

    def mean(values):
        values = [v for v in values if v is not None]
        return float(np.mean(values)) if values else None

    lines += [
        "",
        "## Summary",
        "",
        'The microseconds per state of the table "Every robot", averaged over the four robots.',
        "",
        "| Layer | MuJoCo | ADAM | "
        + " | ".join(f"{b} 1 | {b} batch" for b in BACKENDS)
        + " |",
        "| --- | --- | --- |" + " --- | --- |" * len(BACKENDS),
    ]
    columns = {}
    for key, layer in NAMES.items():
        row = {
            "MuJoCo": mean([reference[n]["mujoco"].get(key) for n in robots.ROBOTS]),
            "ADAM": mean([reference[n]["adam"].get(key) for n in robots.ROBOTS]),
        }
        for b in BACKENDS:
            row[f"{b} 1"] = mean([ours[b][n][key]["one"] for n in robots.ROBOTS])
            row[f"{b} batch"] = mean([ours[b][n][key]["batch"] for n in robots.ROBOTS])
            row[f"{b} first"] = mean([ours[b][n][key]["first"] for n in robots.ROBOTS])
        for column, value in row.items():
            columns.setdefault(column, {})[key] = value
        lines.append(
            f"| `{layer}` | {us(row['MuJoCo'])} | {us(row['ADAM'])} | "
            + " | ".join(
                f"{us(row[f'{b} 1'])} | {us(row[f'{b} batch'])}" for b in BACKENDS
            )
            + " |"
        )
    lines.append(
        f"| **all** | **{us(mean(columns['MuJoCo'].values()))}** | **{us(mean(columns['ADAM'].values()))}** | "
        + " | ".join(
            f"**{us(mean(columns[f'{b} 1'].values()))}** | **{us(mean(columns[f'{b} batch'].values()))}**"
            for b in BACKENDS
        )
        + " |"
    )

    # The same layers for every library: those MuJoCo, or ADAM, has too.
    lines += [
        "",
        "Every library against nnodely on the layers it has too: the mean microseconds per state "
        "and how many times nnodely is faster (below 1, slower). The first call, in milliseconds, "
        "is the mean over all the layers.",
        "",
        "| nnodely on | first call (ms) | one state | batch | vs MuJoCo, one state | vs MuJoCo, batch "
        "| vs ADAM, one state | vs ADAM, batch |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for b in BACKENDS:
        cells = [
            f"{mean(columns[f'{b} first'].values()) * 1e3:.0f}",
            us(mean(columns[f"{b} 1"].values())),
            us(mean(columns[f"{b} batch"].values())),
        ]
        for library in ("MuJoCo", "ADAM"):
            keys = [k for k, v in columns[library].items() if v is not None]
            theirs = mean([columns[library][k] for k in keys])
            for mode in ("1", "batch"):
                cells.append(
                    f"{theirs / mean([columns[f'{b} {mode}'][k] for k in keys]):.2g}"
                )
        lines.append(f"| {b} | " + " | ".join(cells) + " |")
    lines += details

    def times(ratio):
        factor = ratio if ratio >= 1 else 1 / ratio
        factor = f"{factor:.2g}" if factor < 10 else f"{factor:.0f}"
        return f"{factor}× faster" if ratio >= 1 else f"{factor}× slower"

    # MuJoCo against nnodely on the layers it has too, as in the summary.
    keys = [k for k, value in columns["MuJoCo"].items() if value is not None]
    mujoco = mean([columns["MuJoCo"][k] for k in keys])
    lines += [
        "",
        "## At a glance",
        "",
        "nnodely on each backend, averaged over every layer and the four robots: the "
        "microseconds of a state computed alone and in a batch of "
        f"{samples}, how many times a state costs less in the batch, the first call, and how "
        f"many times nnodely is faster or slower than MuJoCo, which takes {us(mujoco)} µs per "
        "state on the layers it has.",
        "",
        "| Backend | One state (µs) | Batch (µs per state) | Batch speedup | First call (ms) "
        "| Against MuJoCo, one state | Against MuJoCo, batch |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for b in BACKENDS:
        one = mean(columns[f"{b} 1"].values())
        batch = mean(columns[f"{b} batch"].values())
        one_mujoco = mean([columns[f"{b} 1"][k] for k in keys])
        batch_mujoco = mean([columns[f"{b} batch"][k] for k in keys])
        lines.append(
            f"| {b} | {us(one)} | {us(batch)} | {one / batch:.0f}× "
            f"| {mean(columns[f'{b} first'].values()) * 1e3:.0f} "
            f"| {times(mujoco / one_mujoco)} | {times(mujoco / batch_mujoco)} |"
        )

    with open(PAGE, "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    print("written", os.path.normpath(PAGE))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
    else:
        if "--measure" in sys.argv:
            with open(RESULTS, "w", encoding="utf-8") as file:
                json.dump(measure(), file, indent=1)
        with open(RESULTS, encoding="utf-8") as file:
            page(json.load(file))
