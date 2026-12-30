import math
import warnings
from typing import TYPE_CHECKING, Any, TypeGuard

import keras
import numpy as np

from nnodely.core.checks import _checked_float, _refuse
from nnodely.core.dag import Table, _nodes_by_model, _resolve, _toposort
from nnodely.core.layer import Layer
from nnodely.core.shape import OUTER_AXIS, expand_to_rank, outer_view
from nnodely.core.results import _gain_label, _loss_name, _target_label
from nnodely.core.stream import Node, Stream, _object_repr
from nnodely.layers.input import Input
from nnodely.layers.output import Output
from nnodely.utils.printers import _table
from nnodely.utils.utils import MaskedLoss, _resolve_loss

if TYPE_CHECKING:
    from nnodely.core.modely import Modely
    from nnodely.layers.loop import Loop


def _depends_on_dynamic_input(node) -> bool:
    """True if a stream reads an Input whose sequence length is left dynamic.

    Those are the inputs a DataLoader pads when simulations differ in length,
    so they are the streams whose padded rollout steps the mask removes.
    """
    seen: set[int] = set()
    stack = [node]
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, Input) and any(n is None for n in current.seq):
            return True
        stack.extend(current._preds)
    return False


def _reads_input(node) -> bool:
    """False for a stream computed from Constants and Parameters alone."""
    seen: set[int] = set()
    stack = [node]
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, Input):
            return True
        stack.extend(current._preds)
    return False


def _reaches_trainable_weight(node) -> bool:
    """False only for a stream known to be computed without trainable weights.

    The walk enters the body of a called model as well. A layer not built yet
    cannot tell, and is taken to train: the check must never flag a minimizer
    that does.
    """
    from nnodely.core.modely import Modely

    seen: set[int] = set()
    stack = [node]
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, Layer):
            layer = current._layer
            if layer is None or layer.trainable_weights:
                return True
        inner = current._model
        if isinstance(inner, Modely):
            stack.extend(inner._outputs)
        stack.extend(current._preds)
    return False


#: The losses of Keras that compare each value by itself and average over the
#: last axis: on a last axis of size 1 they give the loss of each value.
_VALUE_LOSSES = (
    keras.losses.mean_squared_error,
    keras.losses.mean_absolute_error,
    keras.losses.mean_absolute_percentage_error,
    keras.losses.mean_squared_logarithmic_error,
    keras.losses.huber,
    keras.losses.log_cosh,
    keras.losses.hinge,
    keras.losses.squared_hinge,
    keras.losses.poisson,
)


def _validate_gain(gain, minimizer: str, source: Stream, loss) -> float | np.ndarray:
    """A minimizer's weight in the total loss: a finite number, not negative,
    or an array of them that broadcasts to a sample of ``source``.

    A negative gain would maximize the error it weighs.
    """
    owner = f"Minimizer {minimizer!r}"
    what = "a finite non-negative number, or an array of them"
    if isinstance(gain, np.ndarray) and gain.ndim == 0:
        gain = gain.item()
    if not isinstance(gain, (list, tuple, np.ndarray)):
        gain = _checked_float(owner, "gain", gain, minimum=0, what=what)
        if math.isinf(gain):
            _refuse(ValueError, owner, "gain", what, gain)
        return gain

    try:
        given = np.asarray(gain)
    except ValueError:  # rows of different lengths
        _refuse(ValueError, owner, "gain", what, gain)
    if given.dtype.kind not in "iuf":
        _refuse(TypeError, owner, "gain", what, gain)
    values = given.astype(np.float32)  # a copy: the caller's can change later
    if not np.isfinite(values).all() or (values < 0).any():
        _refuse(ValueError, owner, "gain", what, gain)

    sizes = source.shape.tuple
    if len(values.shape) > len(sizes) or any(
        size not in (1, axis) for size, axis in zip(values.shape[::-1], sizes[::-1])
    ):
        hint = " The axes align from the right, and one of size 1 broadcasts."
        # One gain per step, without the axes on its right.
        if values.shape == (source.tw,):
            shape = (source.tw, *(1 for _ in source.dim))
            hint = f" For a gain per step of the window, reshape it to {shape}."
        elif source.shape.seq_rank and values.shape == sizes[:1]:
            shape = (*values.shape, *(1 for _ in sizes[1:]))
            hint = f" For a gain per step of the sequence, reshape it to {shape}."
        elif None in sizes:
            hint = " Along an axis of dynamic length, None, its size is 1."
        raise ValueError(
            f"{owner}: gain has shape {values.shape}, which does not broadcast to "
            f"a sample of {source.name!r}, {sizes}.{hint}"
        )
    if (values != values[..., :1]).any() and not _compares_values(loss):
        raise ValueError(
            f"{owner}: its gain changes along the last axis, but its loss "
            f"{_loss_name(loss)!r} gives one value for the whole axis. Give a gain "
            "of size 1 there, or a loss that compares each value by itself, such "
            "as 'mse', 'mae' or 'huber'."
        )
    values.flags.writeable = False  # set another gain: a change here is not checked
    return values


def _compares_values(loss) -> bool:
    return getattr(loss, "fn", loss) in _VALUE_LOSSES


class _MinimizerTerm:
    """One minimizer, resolved against the outputs of the built graph."""

    def __init__(
        self,
        name,
        source,
        target,
        target_constant,
        loss,
        masked,
        gain: float | np.ndarray = 1.0,
    ):
        self.name = name
        # weight of this term in the total loss, or of each of its values
        self.gain = gain
        self.source = source  # name of the graph output holding the prediction
        self.target = target  # name of the graph output holding the reference
        # a target computed from constants alone, which broadcasts to its source
        self.target_constant = target_constant
        self.masked = masked
        self.loss = MaskedLoss(loss) if masked else loss
        # Logged under the minimizer's name: two minimizers can share a source.
        self.tracker = keras.metrics.Mean(name=f"loss_{name}")


def _rollout_mask(term, target, y):
    """The padding mask ``y`` laid out to broadcast against ``target``, or
    None when it does not apply to the minimizer.

    The mask is one row per sample, one column per rollout step, and the
    rollout is the outer step axis of every padded stream.
    """
    if not term.masked or y is None:
        return None
    if target.shape[OUTER_AXIS] not in (None, y.shape[-1]):
        return None
    return outer_view(keras.ops.cast(y, "bool"), len(target.shape))


def _loss_error(name: str, loss, what: str) -> ValueError:
    """The error of the minimizer ``name``, whose loss cannot be used."""
    if isinstance(loss, MaskedLoss):
        loss = loss.loss
    return ValueError(
        f"Minimizer {name!r}: its loss {_loss_name(loss)!r} "
        f"{what.splitlines()[0].rstrip('.')}. A loss of your own is a function "
        "loss(y_true, y_pred) that computes with keras.ops, not with NumPy, and "
        "returns a value per sample."
    )


class _MinimizerTerms:
    """Plain holder, so Keras does not track the terms as model state.

    The minimizers can change between two calls to train() without a new
    build(), and state tracked by the model could only ever grow.
    """

    def __init__(self, terms):
        self.terms = list(terms)


@keras.saving.register_keras_serializable(package="nnodely")
class MinimizerModel(keras.Model):
    """The built graph, trained on the minimizers of its Modely.

    Keras compiles one loss per output against a label fed from the dataset,
    but a minimizer compares two streams of the graph: its target can be an
    Output, a computed stream or a window narrower than the dataset column.
    Both sides are therefore read from the same forward pass, and the loss is
    computed here. The labels carry only the padding mask, when simulations of
    different lengths had to be padded to one rollout width.
    """

    def set_minimizers(self, terms):
        self._nnodely_minimizers = _MinimizerTerms(terms)

    def _minimizer_terms(self):
        holder = getattr(self, "_nnodely_minimizers", None)
        return holder.terms if holder is not None else []

    @property
    def metrics(self):
        return super().metrics + [term.tracker for term in self._minimizer_terms()]

    @staticmethod
    def _align_target(term, target, source):
        """Give a target built from constants the axes of its source.

        Only such a target is broadcast. Two streams read from the data that
        differ in shape are an error: a loss would broadcast one over the other
        and silently compare, say, one sample with a whole window.
        """
        broadcast = term.target_constant
        if broadcast:
            target = expand_to_rank(target, len(source.shape))

        source_axes, target_axes = tuple(source.shape[1:]), tuple(target.shape[1:])
        compatible = len(source_axes) == len(target_axes) and all(
            s is None or t is None or s == t or (broadcast and t == 1)
            for s, t in zip(source_axes, target_axes)
        )
        if not compatible:
            raise ValueError(
                f"Minimizer {term.name!r} compares {term.source!r} of shape "
                f"{source_axes} with {term.target!r} of shape {target_axes}. "
                "They must have the same shape."
            )
        if broadcast:
            target = keras.ops.broadcast_to(target, keras.ops.shape(source))
        return target

    @staticmethod
    def _term_loss(term, source, target, y):
        """One minimizer's loss, and the same weighted by its gain: ``source``
        against its aligned ``target``, with the padded rollout steps the mask
        ``y`` marks left out.

        Validation computes its loss here too, so a model is scored on its
        validation data exactly as it was trained.
        """
        valid = _rollout_mask(term, target, y)
        if valid is not None:
            target = keras.ops.where(valid, target, keras.ops.full_like(target, np.nan))
        weighs_values = isinstance(term.gain, np.ndarray)
        given = term.loss.loss if term.masked else term.loss
        by_value = weighs_values and _compares_values(given)
        try:
            if not weighs_values:
                loss = term.loss(target, source)
            else:
                # Unreduced, for the gain to weigh its values.
                unreduced = (
                    term.loss.call
                    if isinstance(term.loss, keras.losses.Loss)
                    else term.loss
                )
                loss = (
                    unreduced(target[..., None], source[..., None])
                    if by_value
                    else unreduced(target, source)
                )
        except Exception as error:  # of the backend, or of the function itself
            raise _loss_error(term.name, term.loss, f"fails: {error}") from error
        if loss is None:
            raise _loss_error(term.name, term.loss, "returns None")
        if not weighs_values:
            # A loss function returns one value per sample, a Loss instance the
            # reduced value: the mean is how compile() reduces either.
            loss = keras.ops.mean(loss)
            return loss, loss if term.gain == 1.0 else loss * term.gain

        gain = keras.ops.convert_to_tensor(term.gain, dtype=loss.dtype)
        if by_value:
            weighted = keras.ops.mean(loss * gain, axis=-1)
            loss = keras.ops.mean(loss, axis=-1)
        else:
            if len(loss.shape) != len(source.shape) - 1:
                raise ValueError(
                    f"Minimizer {term.name!r}: its gain is an array, so its loss "
                    f"{_loss_name(given)!r} returns a value for each sample and "
                    f"step, a tensor of {len(source.shape) - 1} axes, got "
                    f"{len(loss.shape)}. Average it over the last axis only, "
                    "axis=-1."
                )
            # The same along the last axis, which the loss has averaged.
            weighted = loss * gain[..., 0]
        # Reduced as the loss reduces itself.
        summed = getattr(term.loss, "reduction", None) == "sum"
        reduce = keras.ops.sum if summed else keras.ops.mean
        return reduce(loss), reduce(weighted)

    def compute_loss(
        self, x=None, y=None, y_pred=None, sample_weight=None, training=True
    ):
        terms = self._minimizer_terms()
        if not terms:
            return super().compute_loss(x, y, y_pred, sample_weight, training=training)

        total = None
        for term in terms:
            if y_pred is None:
                raise ValueError(
                    f"Minimizer {term.name!r} compares {term.source!r} with "
                    f"{term.target!r}, but the forward pass did not return "
                    "the graph outputs it needs. Call build() after adding a "
                    "minimizer, before train()."
                )
            source = y_pred[term.source]
            target = self._align_target(term, y_pred[term.target], source)
            value, weighted = self._term_loss(term, source, target, y)
            # Logged unweighted by the gain, as Keras logs a per-output loss
            # under loss_weights; only the total the optimizer sees is weighted.
            # Each batch weighs as many samples as it holds, as in Keras's own
            # loss: a short last batch would otherwise count as a full one.
            term.tracker.update_state(value, sample_weight=keras.ops.shape(source)[0])
            total = weighted if total is None else total + weighted
        if self.losses:
            total = total + keras.ops.sum(self.losses)
        return total


# ----------------------------------------------------------------------
# The minimizers of a model
# ----------------------------------------------------------------------


def _minimizer_stream(model, value, side: str, minimizer: str) -> Stream:
    """A minimizer side as a Stream, looking a name up in the model.

    A name can be any stream of the model's graph, one of its declared inputs,
    or a stream the registered minimizers already compare. A name several
    streams carry raises, listing them: the stream itself is passed then.
    """
    if isinstance(value, Stream):
        return value
    if not isinstance(value, str):
        raise TypeError(
            f"The {side} of minimizer {minimizer!r} must be a Stream or the "
            f"name of one, got {type(value).__name__}."
        )
    roots: list[Node] = [*model._outputs, *model._inputs]
    for registered in model._minimizers:
        roots.extend((registered["source"], registered["target"]))
    candidates = [
        (stream, None, _where(stream))
        for stream in _toposort(roots)
        if isinstance(stream, Stream)
    ]
    return _resolve(
        value,
        candidates,
        kind="stream",
        owner=f"The {side} of minimizer {minimizer!r} in model {model.name!r}",
        hint="Pass the stream itself, or give it a name of its own, "
        "stream.name = 'new_name'.",
        missing=lambda value: (
            f"The {side} {value!r} of minimizer {minimizer!r} "
            f"is not the name of a stream of model {model.name!r}. Its outputs are "
            f"{sorted(output.name for output in model._outputs)}."
        ),
    )


def _check_sides(model, source, target, minimizer: str) -> None:
    """Refuse a minimizer of ``model`` whose ``source`` and ``target``,
    given as streams, are not both computed from the graph of the model, from
    values, and from Inputs only minimizers read, such as targets; or whose
    target has another shape than its source.

    A side that reads the graph of another model (the step model.loop()
    rolls out, the body of a Loop, a block called) is refused: a trajectory
    is minimized as the output of the model that collects it. Nothing is
    reshaped, so a target compared with a trajectory is declared with its
    horizon."""
    nodes, known = _known_nodes(model)
    for side, value in (("source", source), ("target", target)):
        _refuse_foreign(model, nodes, known, value, side, minimizer)
    _check_shapes(source, target, minimizer)


def _is_loop(node) -> TypeGuard["Loop"]:
    # loop.py imports the module of Modely, which imports this one.
    from nnodely.layers.loop import Loop

    return isinstance(node, Loop)


def _known_nodes(model) -> tuple[list[Node], set[int]]:
    """Every node of the graph of ``model`` (its outputs, the inputs it
    declares and the minimizers it has) and their ids."""
    roots: list[Node] = [*model._outputs, *model._inputs]
    for registered in model._minimizers:
        roots.extend((registered["source"], registered["target"]))
    nodes = _toposort(roots)
    return nodes, {id(node) for node in nodes}


def _collected(model) -> dict[int, str]:
    """The outputs of ``model`` that collect each stream of a Loop body, as
    the error refusing that stream names them, by the id of the stream as
    the graph the body was declared over holds it, such as the step
    model.loop() rolls out. A body rolled out twice has two."""
    names: dict[int, list[str]] = {}
    for output in model._outputs:
        stream = model._output_stream(output)
        if stream is not output._preds[0]:
            names.setdefault(id(stream), []).append(output.name)
    return {
        key: f"model.outputs[{found[0]!r}]"
        if len(found) == 1
        else f"one of model.outputs{found}"
        for key, found in names.items()
    }


def _refuse_foreign(model, nodes, known: set[int], value, side: str, minimizer: str):
    """Refuse ``value`` if it reads the graph of another model: a stream
    another model computes, a fed-back Input the model does not read, or an
    Input of the name of one the model reads, since the data is fed by name.
    The error names the output of the model to minimize instead, when one
    collects the stream refused."""
    if id(value) in known:
        return
    inputs = {
        node.name: node
        for node in nodes
        if isinstance(node, Input) and not node._hidden
    }
    owners: dict[int, str] | None = None
    collected = _collected(model)
    stack, seen = [value], set()
    while stack:
        node = stack.pop()
        # A call to a block is a node, but no stream.
        if id(node) in seen or id(node) in known or getattr(node, "_is_value", False):
            continue
        seen.add(id(node))
        reads = (
            f"its {side} {value.name!r}"
            if node is value
            else f"its {side} {value.name!r} reads {node.name!r}, which"
        )
        if isinstance(node, Input):
            # A hidden state a side reads (the state of an Integrate, a
            # Derivative or a Buffer the side computes) starts from its init.
            if node._update is not None and (node is value or not node._hidden):
                output = collected.get(id(node._update))
                use = (
                    "Minimize a stream of the model: an output, or one it computes."
                    if output is None
                    else "Minimize the trajectory of the stream it is fed back "
                    f"with, the output {output}."
                )
                raise ValueError(
                    f"Minimizer {minimizer!r}: {reads} is fed back, and model "
                    f"{model.name!r} does not read it: a state of another graph "
                    "(the step model.loop() rolls out, the body of a Loop) has "
                    f"no value in it. {use}"
                )
            twin = inputs.get(node.name)
            if twin is not None and twin is not node:
                if id(node) not in _graph_owners(model):
                    raise ValueError(
                        f"Minimizer {minimizer!r}: {reads} is another Input of "
                        f"the name of one model {model.name!r} already reads, and "
                        "the data is fed by input name. Use the same Input for "
                        f"both, model.inputs[{node.name!r}], or give this one a "
                        "name of its own."
                    )
                raise ValueError(
                    f"Minimizer {minimizer!r}: {reads} is not the Input "
                    f"{node.name!r} model {model.name!r} reads, but another of "
                    "its name, of another graph such as the step model.loop() "
                    "rolls out, and the data is fed by input name. Use the "
                    f"model's own, model.inputs[{node.name!r}], or give the "
                    "Input a name of its own."
                )
            continue
        if owners is None:
            owners = _graph_owners(model)
        owner = owners.get(id(node))
        if owner is not None:
            output = collected.get(
                id(node._preds[0] if isinstance(node, Output) else node)
            )
            use = (
                "Minimize a stream of the model: one of its outputs, "
                f"{sorted(output.name for output in model._outputs)}, or a "
                "stream computed from them. A stream of the step model.loop() "
                "rolls out is declared among its outputs first."
                if output is None
                else "Minimize the output of the model that collects it, its "
                f"trajectory: {output}, or its name."
            )
            raise ValueError(
                f"Minimizer {minimizer!r}: {reads} is a stream of the graph of "
                f"{owner!r} (the step model.loop() rolls out, the body of a "
                f"Loop, a model called as a block), which model {model.name!r} "
                f"does not compute. {use}"
            )
        stack.extend(node._preds)


def _graph_owners(model) -> dict[int, str]:
    """The name of the model whose graph holds each node, by id, for every
    model ``model`` holds (the blocks it calls, the bodies of its Loops,
    theirs too) and every graph a Loop was declared over, with the blocks
    it calls: the step model.loop() rolls out, which its body copies."""
    owners: dict[int, str] = {}
    groups = _nodes_by_model(model)
    for held, nodes in groups[1:]:
        for node in nodes:
            owners.setdefault(id(node), held.name)
    for _, nodes in groups:
        for node in nodes:
            if _is_loop(node) and node._step.f is not node._model:
                # The body copies the blocks of the step that hold a state,
                # so only the step reaches the streams they were declared with.
                for declared, inner in _nodes_by_model(node._step.f):
                    for inner_node in inner:
                        owners.setdefault(id(inner_node), declared.name)
    return owners


def _check_shapes(source, target, minimizer: str) -> None:
    """Refuse a target of another shape than its source, but for a value,
    which broadcasts: a loss would broadcast one over the other and silently
    compare, say, one sample with a whole window."""
    from nnodely.core.modely import _same_sizes

    if not _reads_input(target) or _same_sizes(source.shape.tuple, target.shape.tuple):
        return
    hint = ""
    if isinstance(target, Input) and target.shape.seq_rank < source.shape.seq_rank:
        seq = [-1 if size is None else size for size in source.shape.seq]
        hint = (
            f" Declare {target.name!r} with the sequence of {source.name!r}, "
            f"seq={tuple(seq) if len(seq) > 1 else seq[0]}."
        )
    raise ValueError(
        f"Minimizer {minimizer!r} compares {source.name!r} of shape "
        f"{source.shape} with {target.name!r} of shape {target.shape}. They "
        f"must have the same shape.{hint}"
    )


def _where(stream: Stream) -> str:
    """What ``stream`` is, for the listing of a name several carry: its
    kind, and the call that returns it, for the output of a block."""
    call = getattr(stream, "_pred", None)
    returned = (
        f" returned by {call.name!r} on {[pred.name for pred in call._preds]}"
        if call is not None
        else ""
    )
    kind = type(stream).__name__
    return f"({'an' if kind[0] in 'AEIOU' else 'a'} {kind}{returned})"


def _resolve_minimizer_terms(model) -> list[_MinimizerTerm]:
    """Resolve every minimizer of ``model`` to the graph outputs of its build."""
    assert model._keras_model is not None

    def output_name(minimizer, side):
        # The key the forward pass returns the side under, given by build().
        node = minimizer[side]
        name = model._minimizer_outputs.get(node)
        if name is None:
            raise ValueError(
                f"The {side} {node.name!r} of minimizer {minimizer['name']!r} "
                "is not an output of the built model. Call build() after "
                "adding a minimizer, before train()."
            )
        return name

    return [
        _MinimizerTerm(
            name=minimizer["name"],
            source=output_name(minimizer, "source"),
            target=output_name(minimizer, "target"),
            target_constant=not _reads_input(minimizer["target"]),
            loss=_resolve_loss(minimizer["loss"]),
            masked=_depends_on_dynamic_input(minimizer["source"])
            or _depends_on_dynamic_input(minimizer["target"]),
            gain=minimizer.get("gain", 1.0),
        )
        for minimizer in model._minimizers
    ]


def _check_losses(model) -> None:
    """Refuse a loss function of the user that returns nothing, or the same
    value whatever the model computes and whatever its weights are, which
    would train nothing.

    It is tried on random values and on nan. One that ignores the prediction
    gives the same finite value every time, while one that is flat over some
    values, such as a hinge, still gives nan on nan. A loss that fails here is
    left to the training, which calls it on the real values.
    """
    for minimizer in model._minimizers:
        loss = _resolve_loss(minimizer["loss"])
        owner = type(loss) if isinstance(loss, keras.losses.Loss) else loss
        if getattr(owner, "__module__", "").startswith("keras."):
            continue
        sides = [minimizer["target"], minimizer["source"]]
        trained = [_reaches_trainable_weight(side) for side in sides]
        if not any(trained):
            continue  # _check_minimizers_train_weights says so
        shape = (2, *(size or 2 for size in minimizer["source"].shape.tuple))
        rng = np.random.default_rng(0)
        fixed = rng.random(shape, np.float32)

        def value(varied):
            given = [varied if train else fixed for train in trained]
            result = loss(*map(keras.ops.convert_to_tensor, given))
            return None if result is None else keras.ops.convert_to_numpy(result)

        try:
            first = value(rng.random(shape, np.float32))
            others = [
                value(rng.random(shape, np.float32)),
                value(np.full(shape, np.nan, np.float32)),
            ]
            if first is not None and _constant(first, others):
                others.append(_with_nan_weights(model, lambda: value(fixed)))
        except Exception:
            continue
        if first is None:
            raise _loss_error(minimizer["name"], loss, "returns None")
        if _constant(first, others):
            raise _loss_error(
                minimizer["name"],
                loss,
                "depends neither on what the model computes nor on its weights, "
                "so training could not change it: use y_pred",
            )


def _constant(first, others: list) -> bool:
    return bool(
        np.isfinite(first).all()
        and all(np.array_equal(first, other) for other in others)
    )


def _with_nan_weights(model, compute):
    """What ``compute`` gives while the trainable weights of ``model`` are nan:
    a loss can read a weight itself, as a penalty on it does."""
    km = model._keras_model
    weights = [] if km is None else km.trainable_variables
    held = [keras.ops.convert_to_numpy(weight).copy() for weight in weights]
    try:
        for weight, value in zip(weights, held):
            weight.assign(np.full_like(value, np.nan))
        return compute()
    finally:
        for weight, value in zip(weights, held):
            weight.assign(value)


def _check_minimizers_train_weights(model, km: keras.Model) -> None:
    """Every minimizer should compare something the network computes.

    A minimizer whose source and target reach no trainable weight adds a
    constant to the loss and trains nothing. Alongside minimizers that do
    train, it is only worth a warning; when none of them trains the
    network's weights, the training could not change anything.
    """
    if not km.trainable_weights:
        return  # Keras itself warns that the model has nothing to train
    weightless = [
        minimizer["name"]
        for minimizer in model._minimizers
        if not _reaches_trainable_weight(minimizer["source"])
        and not _reaches_trainable_weight(minimizer["target"])
    ]
    if len(weightless) == len(model._minimizers):
        raise ValueError(
            f"No minimizer of model {model.name!r} depends on a trainable "
            f"weight: {weightless} compare streams computed without any, so "
            "training could not change the network. Compare an output of "
            "the network with its reference."
        )
    for name in weightless:
        warnings.warn(
            f"Minimizer {name!r} of model {model.name!r} depends on no "
            "trainable weight: it adds a constant to the loss and trains "
            "nothing. Compare a stream computed with a trainable weight, or "
            f"remove it with model.minimizers[{name!r}].remove().",
            UserWarning,
            stacklevel=3,
        )


class Minimizer:
    """One objective of a model, as :attr:`~nnodely.Modely.minimizers` lists
    it.

    You do not create one yourself: :meth:`~nnodely.Modely.minimize`
    registers the objective, and ``model.minimizers["fit"]`` or
    ``model.minimizers[0]`` picks its row.

    It is read by its attributes, ``m.gain``. Setting ``name``, ``loss`` or
    ``gain`` changes the objective in its
    model, checked as :meth:`~nnodely.Modely.minimize` checks it, from the
    next :meth:`~nnodely.Modely.train`. Setting anything else raises
    ``TypeError``: register the objective again to change what it compares.
    :meth:`remove` removes it from its model.

    Attributes
    ----------
    name : str
        The name of the objective, the key of its loss, ``loss_<name>``.
    source : Stream
        The prediction it compares.
    target : Stream
        The reference it compares the prediction with. A number given as the
        target is a :class:`~nnodely.Constant`.
    loss : keras.losses.Loss or callable
        The loss function.
    gain : float or numpy.ndarray
        The weight of its loss in the total loss, or of each value of it.
    model : Modely
        The model it belongs to.

    Basic Examples
    --------------
    >>> from nnodely import Input, Modely, Output
    >>> x = Input("x", tw=1)
    >>> model = Modely("double", inputs=[x], outputs=[Output("y", 2.0 * x)])
    >>> model = model.minimize("fit", "y", Input("y_meas", tw=1))
    >>> fit = model.minimizers["fit"]
    >>> fit.name, fit.source.name, fit.target.name, fit.gain
    ('fit', 'y', 'y_meas', 1.0)
    >>> fit.gain = 2.0
    >>> model.minimizers[0].gain
    2.0

    Possible Issues
    ---------------
    What it compares is set by :meth:`~nnodely.Modely.minimize`:

    >>> fit.source = x
    Traceback (most recent call last):
        ...
    TypeError: Minimizer 'fit': its name, loss and gain can be set, not its 'source'; ...

    .. versionadded:: 2.0
    """

    _SETTABLE = ("name", "loss", "gain")
    # No attribute of its own to set: one set by mistake would be lost.
    __slots__ = ("_minimizer", "_model")

    def __init__(self, minimizer: dict, model: "Modely"):
        # The model's own entry, not a copy: what is set is set there.
        object.__setattr__(self, "_minimizer", minimizer)
        object.__setattr__(self, "_model", model)

    @property
    def name(self) -> str:
        return self._minimizer["name"]

    @name.setter
    def name(self, value: str) -> None:
        self._model._set_minimizer(self._minimizer, "name", value)

    @property
    def source(self) -> Stream:
        return self._minimizer["source"]

    @property
    def target(self) -> Stream:
        return self._minimizer["target"]

    @property
    def loss(self) -> Any:
        return self._minimizer["loss"]

    @loss.setter
    def loss(self, value: Any) -> None:
        self._model._set_minimizer(self._minimizer, "loss", value)

    @property
    def gain(self) -> float | np.ndarray:
        return self._minimizer["gain"]

    @gain.setter
    def gain(self, value: float | list | tuple | np.ndarray) -> None:
        self._model._set_minimizer(self._minimizer, "gain", value)

    @property
    def model(self) -> "Modely":
        return self._model

    def __setattr__(self, key, value):
        if key not in self._SETTABLE:
            raise TypeError(
                f"Minimizer {self._minimizer['name']!r}: its name, loss and gain "
                f"can be set, not its {key!r}; declare it again with minimize() "
                "to change what it compares."
            )
        object.__setattr__(self, key, value)

    def __repr__(self):
        return _object_repr(
            self,
            name=self.name,
            source=self.source,
            target=_target_label(self.target),
            loss=_loss_name(self.loss),
            gain=_gain_label(self.gain),
            model=self._model,
        )

    def remove(self) -> None:
        """Remove this objective from its model.

        Pick it first, by its name or by its index in
        :attr:`~nnodely.Modely.minimizers`. The next
        :meth:`~nnodely.Modely.train` and :meth:`~nnodely.Modely.validate`
        leave it out. The model needs no new build. The row stays readable,
        but no longer belongs to the model: setting it raises.

        Raises
        ------
        KeyError
            When it is picked, if no objective has that name. Nothing is
            removed.
        IndexError
            When it is picked, if the index is out of range.

        See Also
        --------
        nnodely.Modely.minimize : Register an objective.
        nnodely.Modely.minimizers : The objectives, as a table.

        Basic Examples
        --------------
        >>> from nnodely import Input, Modely, Output
        >>> x = Input("x", tw=1)
        >>> model = Modely("double", inputs=[x], outputs=[Output("y", 2.0 * x)])
        >>> model = model.minimize("a", "y", 1.0).minimize("b", "y", 2.0)
        >>> model.minimizers["a"].remove()
        >>> [m.name for m in model.minimizers]
        ['b']

        Options
        -------
        By index:

        >>> model.minimizers[0].remove()
        >>> len(model.minimizers)
        0

        Possible Issues
        ---------------
        A name no objective has raises, as in every table:

        >>> model.minimizers["c"].remove()
        Traceback (most recent call last):
            ...
        nnodely.core.dag.NameNotFound: ...no minimizer named 'c'...

        A row removed is no longer the model's:

        >>> fit = model.minimize("fit", "y", 1.0).minimizers["fit"]
        >>> fit.remove()
        >>> fit.gain = 2.0
        Traceback (most recent call last):
            ...
        ValueError: Minimizer 'fit' was removed from model 'double': declare it again with minimize().

        .. versionadded:: 2.0
        """
        model = self._model
        model._minimizers = [m for m in model._minimizers if m is not self._minimizer]


class Minimizers(Table):
    """The minimizers of a model, as :attr:`Modely.minimizers` lists them: a
    tuple of :class:`Minimizer`, printed as a table of the streams each
    compares, its loss and its gain."""

    _HEADER = ("minimizer", "source", "target", "loss", "gain")

    _kind, _attr = "minimizer", "minimizers"

    def clear(self) -> None:
        """Remove every objective from the model, as
        :meth:`Minimizer.remove` removes one."""
        for minimizer in self:
            minimizer.remove()

    def __str__(self):
        rows = [
            (
                m.name,
                m.source.name,
                str(_target_label(m.target)),
                _loss_name(m.loss),
                _gain_label(m.gain),
            )
            for m in self
        ]
        return _table(self._HEADER, [("", rows)], indexed=True)
