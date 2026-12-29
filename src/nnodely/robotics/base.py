"""What the layers of a robot share: they compute with its parameters on
streams of its joints."""

from __future__ import annotations

import keras
import numpy as np

from nnodely.core.layer import Layer, _refuse_non_streams, _refuse_uncalled
from nnodely.core.stream import Stream
from nnodely.layers.parameter import Constant, Parameter
from nnodely.robotics.algorithms import _kinematics, _spatial_inertias
from nnodely.robotics.robot import Robot


class _RobotImpl(keras.layers.Layer):
    """A computation on the tree of a robot. It owns no weight: the
    parameters follow the joint streams, read whole: rotation and
    translation, then mass, com and inertia when it reads the bodies."""

    _streams = 1
    # Whether compute receives the spatial inertias of the bodies, or the
    # parameters of the bodies it reads as they are.
    _inertias = True

    def __init__(
        self,
        robot: dict,
        frame: str | None = None,
        reference: str | None = None,
        axes: str = "reference",
        point: int | None = None,
        name=None,
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.robot = dict(robot)
        self.frame = frame
        self.reference = reference
        self.axes = str(axes)
        # The axes of the points before their coordinates, None without
        # points.
        self.point = None if point is None else int(point)
        built = Robot._from_config(self.robot)
        self.tree = built.definition._tree
        self.gravity = built.gravity

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "robot": self.robot,
                "frame": self.frame,
                "reference": self.reference,
                "axes": self.axes,
                "point": self.point,
            }
        )
        return config

    def call(self, inputs):
        inputs = list(inputs) if isinstance(inputs, (list, tuple)) else [inputs]
        streams = inputs[: self._streams]
        # The weights are the same for every sample: the first is all of them.
        rotation, translation, *bodies = (w[0] for w in inputs[self._streams :])
        if self.point is not None:
            # The joint streams get an axis of 1 for every axis of the
            # points, so that every point is computed at the same state.
            point = bodies.pop()
            for _ in range(self.point):
                streams = [keras.ops.expand_dims(x, -2) for x in streams]
            streams = [*streams, point]
        # Made here, not in the constructor: the ONNX exporter of TensorFlow
        # takes a tensor from outside the call for an input of the model.
        self.tree.k = self.tree.constants()
        # The root accelerates upwards: the gravity of every body.
        self.base = keras.ops.convert_to_tensor(
            np.concatenate([np.zeros(3), -self.gravity]), "float32"
        )
        self.tree.k.update(_kinematics(self.tree, rotation, translation))
        if bodies and self._inertias:
            bodies = _spatial_inertias(self.tree, *bodies)
        return self.compute(bodies or None, streams, (rotation, translation))

    def compute(self, bodies, streams: list, rows: tuple):
        """The result from the spatial inertias of the bodies, or their
        parameters, None for a layer that reads none, the joint streams, then
        the points of the frame if the layer is given them, and the kinematic
        parameters, (rotation, translation)."""
        raise NotImplementedError


class _RobotLayer(Layer):
    """A layer computing on the tree of a robot, called on its joint streams,
    each ``D=(ndof,)`` and all of one shape, with the parameters of the
    robot as its weights. A weight given to the layer replaces that of the
    robot: None takes the robot's; True, as a saved layer is rebuilt, a
    weight its predecessors give."""

    _streams: tuple[str, ...] = ("q",)
    _impl: type[_RobotImpl]
    _weight_labels: tuple[str, ...] = ("rotation", "translation")
    # Read only before the weights are made: the robot gives them.
    _weight_defaults = dict.fromkeys(Robot._LABELS, "zeros")

    def __init__(
        self,
        robot: Robot | dict,
        rotation: Parameter | Constant | bool | None = None,
        translation: Parameter | Constant | bool | None = None,
        name: str | None = None,
        **settings,
    ):
        robot = robot if isinstance(robot, Robot) else Robot._from_config(robot)
        self._robot = robot
        given = {"rotation": rotation, "translation": translation, **settings}
        super().__init__(name, robot=robot, **given)
        self._weight_settings = {
            label: robot._stream(label) if given[label] is None else given[label]
            for label in self._weight_labels
        }

    def __call__(self, inputs):  # type: ignore[override]
        kind = type(self).__name__
        if isinstance(inputs, dict):
            if set(inputs) != set(self._streams):
                raise ValueError(
                    f"{self.name}: {kind} is called on the streams named "
                    f"{list(self._streams)}, got {list(inputs)}. Give each of "
                    "them once."
                )
            inputs = [inputs[label] for label in self._streams]
        inputs = list(inputs) if isinstance(inputs, (list, tuple)) else [inputs]
        _refuse_non_streams(self, inputs)
        _refuse_uncalled(inputs)
        if len(inputs) != len(self._streams):
            raise ValueError(
                f"{self.name}: {kind} is called on the streams "
                f"[{', '.join(self._streams)}], got {len(inputs)}."
            )
        ndof = self._robot.ndof
        for label, stream in zip(self._streams, inputs):
            if tuple(stream.dim) != (ndof,):
                raise ValueError(
                    f"{self.name}: {kind} reads {label} with one feature per joint "
                    f"of {self._robot.name!r}, D=({ndof},), and {stream.name!r} "
                    f"has D={tuple(stream.dim)}. Declare it with dim={ndof}."
                )
            if (stream.seq, stream.tw) != (inputs[0].seq, inputs[0].tw):
                raise ValueError(
                    f"{self.name}: {kind} reads streams of one shape, and "
                    f"{stream.name!r} is {stream.shape} where {inputs[0].name!r} is "
                    f"{inputs[0].shape}. Give them the same window and sequence."
                )
        weights = self._obtain_weights(inputs[0]) if self._weight_labels else []
        return self._apply([*inputs, *weights])

    @classmethod
    def from_config(cls, config: dict, preds=None):
        layer = cls(**config)
        if not preds:
            return layer
        count = len(cls._streams)
        for label, weight in zip(cls._weight_labels, preds[count:]):
            layer._weight_settings[label] = weight
        return layer(preds[:count])

    def get_config(self):
        config = super().get_config()
        config["robot"] = self._robot.get_config()
        return config

    def _weight_shapes(self, x):
        return tuple(self._robot._shape(label) for label in self._weight_labels)

    def _out_dim(self) -> tuple[int, ...]:
        return (self._robot.ndof,)

    def _point_of(self, inputs) -> Stream | None:
        """The weight of the points of the frame among the predecessors
        ``inputs``, the last one, or None: a layer without points has one
        weight less."""
        if "point" not in self._weight_labels:
            return None
        if len(inputs) < len(self._streams) + len(self._weight_labels):
            return None
        return inputs[-1]

    def output_shape(self, *inputs):
        point = self._point_of(inputs)
        # One result per point.
        points = () if point is None else tuple(point.dim[:-1])
        return inputs[0].shape.replace(dim=(*points, *self._out_dim()))

    def build_layer(self):
        settings = {
            label: self._properties[label]
            for label in ("frame", "reference", "axes")
            if label in self._properties
        }
        point = self._point_of(self._preds)
        if point is not None:
            settings["point"] = len(point.dim) - 1
        return self._impl(robot=self._robot.get_config(), name=self.name, **settings)


def _checked_point(owner: str, point):
    """``point``, the points of a frame layer: values of shape (3,) or
    (k, 3), a Parameter or a Constant of that dim, False for None, or True
    as a saved layer is rebuilt."""
    what = (
        "the point of the frame, its 3 coordinates in the axes of the frame, "
        "or k of them, (k, 3): values, a Parameter or a Constant"
    )
    if point is None or isinstance(point, bool):
        return bool(point)
    if isinstance(point, Stream):
        if not isinstance(point, (Parameter, Constant)):
            raise TypeError(
                f"{owner}: point is {what}; {point.name!r} is a stream the model "
                "computes. Give a Parameter or a Constant."
            )
        shape = tuple(point.dim)
    else:
        shape = np.shape(point)
    if len(shape) not in (1, 2) or shape[-1] != 3:
        raise ValueError(f"{owner}: point is {what}; got the shape {shape}.")
    return point


class _FrameLayer(_RobotLayer):
    """A kinematic layer about one frame of the robot, at its origin or at
    points fixed to it."""

    _weight_labels = ("rotation", "translation", "point")
    _weight_defaults = {**_RobotLayer._weight_defaults, "point": "zeros"}

    def __init__(
        self,
        robot: Robot | dict,
        frame: str,
        point=None,
        rotation: Parameter | Constant | bool | None = None,
        translation: Parameter | Constant | bool | None = None,
        name: str | None = None,
        **settings,
    ):
        robot = robot if isinstance(robot, Robot) else Robot._from_config(robot)
        kind = type(self).__name__
        for label, link in (("frame", frame), ("reference", settings.get("reference"))):
            if link is not None and link not in robot.links:
                raise ValueError(
                    f"{kind}: {label} {link!r} is no frame of {robot.name!r}; its "
                    f"frames are {robot.links}."
                )
        super().__init__(
            robot,
            rotation=rotation,
            translation=translation,
            name=name,
            frame=frame,
            point=_checked_point(kind, point),
            **settings,
        )

    def _weight_shapes(self, x):
        point = self._weight_settings["point"]
        if isinstance(point, Stream):
            shape = tuple(point.dim)
        elif isinstance(point, bool):
            shape = (3,)
        else:
            shape = np.shape(point)
        return (
            self._robot._shape("rotation"),
            self._robot._shape("translation"),
            shape,
        )
