"""Early stopping in Modely.train: Keras's EarlyStopping, or a callback of one's own."""

import keras
import numpy as np
import pytest

from nnodely import DataLoader, Input, Linear, Modely, Output
from conftest import to_numpy

# With a min_delta this large only the first epoch is an improvement, so a
# Keras EarlyStopping stops after exactly 1 + patience epochs.
NEVER_BETTER = 1e9


def _fit():
    """y = 2x, to fit with one linear layer under the minimizer "fit"."""
    x = Input("es_x", tw=1)
    y = Output("es_y", Linear(features=1)(x))
    model = Modely("early_stopping", inputs=[x], outputs=[y])
    model.minimize("fit", y, Input("es_target", tw=1))
    model.build()
    values = np.linspace(-1.0, 1.0, 64, dtype=np.float32)
    data = DataLoader(model, source={"es_x": values, "es_target": 2.0 * values})
    return model, data


@pytest.mark.extended
def test_without_early_stopping_every_epoch_runs():
    model, data = _fit()

    history = model.train(data, epochs=4, batch_size=16, verbose=False)

    assert len(history.losses["loss"]) == 4


@pytest.mark.extended
def test_a_monitored_name_stops_with_keras_early_stopping():
    model, data = _fit()

    history = model.train(
        data,
        epochs=50,
        batch_size=16,
        verbose=False,
        early_stopping={"monitor": "loss", "patience": 2, "min_delta": NEVER_BETTER},
    )

    assert len(history.losses["loss"]) == 3


@pytest.mark.extended
def test_a_minimizer_validation_loss_can_be_monitored():
    model, data = _fit()

    history = model.train(
        data,
        val_data=data,
        epochs=50,
        batch_size=16,
        verbose=False,
        early_stopping={
            "monitor": "val_loss_fit",
            "patience": 1,
            "min_delta": NEVER_BETTER,
        },
    )

    assert len(history.losses["val_loss_fit"]) == 2


@pytest.mark.extended
def test_a_configuration_builds_keras_early_stopping():
    model, data = _fit()

    history = model.train(
        data,
        epochs=50,
        batch_size=16,
        verbose=False,
        early_stopping={
            "monitor": "loss_fit",
            "patience": 1,
            "min_delta": NEVER_BETTER,
        },
    )

    assert len(history.losses["loss"]) == 2


@pytest.mark.extended
def test_a_keras_early_stopping_instance_restores_the_best_weights():
    model, data = _fit()
    weights_per_epoch = []

    class RecordingStopper(keras.callbacks.EarlyStopping):
        # The weights of every epoch, before the stopper restores the best.
        def on_epoch_end(self, epoch, logs=None):
            weights_per_epoch.append(
                [to_numpy(w) for w in model._keras_model.get_weights()]  # type: ignore[union-attr]
            )
            super().on_epoch_end(epoch, logs)

    stopper = RecordingStopper(
        monitor="loss",
        patience=1,
        min_delta=NEVER_BETTER,  # type: ignore[arg-type]
        restore_best_weights=True,
    )

    history = model.train(
        data, epochs=50, batch_size=16, lr=0.1, verbose=False, early_stopping=stopper
    )

    # Only the first epoch counted as an improvement: its weights come back.
    assert len(history.losses["loss"]) == 2
    restored = [to_numpy(w) for w in model._keras_model.get_weights()]  # type: ignore[union-attr]
    for weight, best, last in zip(restored, *weights_per_epoch):
        np.testing.assert_allclose(weight, best)
        assert not np.allclose(best, last)


class StopBelow(keras.callbacks.Callback):
    """A custom early stopping: stop once a logged loss falls below a level."""

    def __init__(self, monitor: str, threshold: float):
        super().__init__()
        self.monitor = monitor
        self.threshold = threshold

    def on_epoch_end(self, epoch, logs=None):
        if (logs or {})[self.monitor] < self.threshold:
            assert self.model is not None
            self.model.stop_training = True


def test_a_custom_callback_stops_training_when_it_says_so():
    model, data = _fit()

    history = model.train(
        data,
        epochs=500,
        batch_size=16,
        lr=0.05,
        verbose=False,
        early_stopping=StopBelow("loss_fit", 1e-3),
    )

    losses = history.losses["loss_fit"]
    assert len(losses) < 500
    assert losses[-1] < 1e-3
    assert all(loss >= 1e-3 for loss in losses[:-1])


def test_the_loss_table_shows_the_epoch_training_stopped_at(capsys):
    model, data = _fit()

    model.train(
        data,
        epochs=100,  # a row every 5 epochs
        batch_size=16,
        early_stopping={"monitor": "loss", "patience": 1, "min_delta": NEVER_BETTER},
    )

    assert "2/100" in capsys.readouterr().out


@pytest.mark.parametrize(
    "early_stopping, error, message",
    [
        ("los", ValueError, "monitors 'los', which training does not log"),
        ("val_loss", ValueError, "Pass val_data to monitor a validation loss"),
        (
            keras.callbacks.EarlyStopping(),  # monitors val_loss by default
            ValueError,
            "Pass val_data",
        ),
        ({"monitor": "los"}, ValueError, "monitors 'los'"),
        (5, TypeError, "early_stopping must be"),
    ],
    ids=[
        "misspelled",
        "validation_without_val_data",
        "keras_default_without_val_data",
        "misspelled_in_a_configuration",
        "not_a_callback",
    ],
)
def test_an_early_stopping_that_could_never_work_is_refused(
    early_stopping, error, message
):
    # Keras itself only warns at every epoch about a quantity that is never
    # logged, and trains to the end.
    model, data = _fit()

    with pytest.raises(error, match=message):
        model.train(
            data,
            epochs=3,
            verbose=False,
            early_stopping=early_stopping,
        )
