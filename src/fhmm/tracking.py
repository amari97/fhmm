"""Experiment tracking with MLflow.

MLflow is an optional dependency (``pip install fhmm[tracking]``). Start a run, then
pass a `MlflowCallback` to `fhmm.model.FHMM.fit`::

    import mlflow
    from fhmm.tracking import MlflowCallback, log_model

    with mlflow.start_run():
        model.fit(data, callback=MlflowCallback(model, parameters_every=10))
        log_model(model)

The callback logs the configuration of the model once, the ELBO at every iteration
and, optionally, summaries of the parameters. `log_model` stores the fitted model as an
artifact (see `fhmm.model.FHMM.save`).
"""

import tempfile
from collections.abc import Collection
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from fhmm.model import FHMM

_EVENTS = ("elbo_e_step", "elbo_m_step", "vi_objective")


def _mlflow() -> ModuleType:
    try:
        import mlflow  # noqa: PLC0415
    except ImportError as error:
        msg = "MLflow is not installed: `pip install fhmm[tracking]`."
        raise ImportError(msg) from error
    return mlflow


def model_config(model: "FHMM") -> dict[str, str | int | float | bool]:
    """Configuration of a model, as a flat dictionary of MLflow-loggable values."""
    config: dict[str, str | int | float | bool] = {
        "n_chain": model.n_chain,
        "n_states": model.n_states,
        "dimension": model.dimension,
        "exact": model.exact,
        "vi_update": model.vi_update,
        "vi_damping": model.vi_damping,
        "vi_max_iter": model.vi_max_iter,
        "vi_tol": model.vi_tol,
        "horizon": model.horizon,
        "likelihood_weights": str(model.likelihood_weights),
        "time_sampler": type(model.time_sampler).__name__,
        "subsampling_batch_size": (
            "none" if model.subsampling is None else model.subsampling.batch_size
        ),
        "lmbda_initial": model.initial_step.lmbda,
        "lmbda_transition": model.transition_step.lmbda,
        "m_step_max_iter": model.initial_step.max_iter,
        "m_step_tol": model.initial_step.tol,
        "fit_initial": model.fit_initial,
        "fit_transition": model.fit_transition,
        "fit_emission": model.fit_emission,
        "store_best": model.store_best,
    }
    for i, emission in enumerate(model.emissions):
        prefix = f"emission_{i}"
        config[f"{prefix}.class"] = type(emission).__name__
        config[f"{prefix}.name"] = emission.name
        config[f"{prefix}.dimension"] = emission.dimension
        config[f"{prefix}.lmbda"] = emission.lmbda
        config[f"{prefix}.lmbda_l2"] = emission.lmbda_l2
        approximation = getattr(emission, "approximation", None)
        if approximation is not None:
            config[f"{prefix}.approximation"] = approximation
    return config


def parameter_summary(model: "FHMM") -> dict[str, float]:
    """Mean and Euclidean norm of every parameter block of the model."""
    blocks: dict[str, Any] = {}
    for part, variable in (
        ("initial", model.initial),
        ("transition", model.transition),
    ):
        for i, block in enumerate(variable.param):
            blocks[f"{part}/{i}"] = block
    for emission in model.emissions:
        for i, block in enumerate(emission.variable.param):
            blocks[f"emissions/{emission.name}/{i}"] = block
    summary: dict[str, float] = {}
    for name, block in blocks.items():
        values = np.asarray(block, dtype=np.float64)
        summary[f"{name}/mean"] = float(values.mean())
        summary[f"{name}/norm"] = float(np.linalg.norm(values))
    return summary


class MlflowCallback:
    """Callback for `FHMM.fit` that logs to the active MLflow run.

    Args:
        model: The model being fitted; its configuration and parameters are logged.
        log_config: Log `model_config` as run parameters at the first call.
        parameters_every: If set, log `parameter_summary` every this many iterations
            (at the M-steps). Parameters are not logged by default.
        events: Which events to log among ``"elbo_e_step"``, ``"elbo_m_step"`` and
            ``"vi_objective"`` (the change of the variational posterior, many per
            iteration). Default: the two ELBO events.
        prefix: Prefix of the metric names.
    """

    def __init__(
        self,
        model: "FHMM",
        *,
        log_config: bool = True,
        parameters_every: int | None = None,
        events: Collection[str] = ("elbo_e_step", "elbo_m_step"),
        prefix: str = "",
    ) -> None:
        unknown = set(events) - set(_EVENTS)
        if unknown:
            msg = f"Unknown events {sorted(unknown)}; choose among {_EVENTS}."
            raise ValueError(msg)
        if parameters_every is not None and parameters_every < 1:
            msg = f"`parameters_every` must be at least 1, got {parameters_every}."
            raise ValueError(msg)
        self._mlflow = _mlflow()
        self.model = model
        self.log_config = log_config
        self.parameters_every = parameters_every
        self.events = tuple(events)
        self.prefix = prefix
        self._config_logged = False

    def __call__(self, name: str, value: float, step: int) -> None:
        mlflow: Any = self._mlflow
        if self.log_config and not self._config_logged:
            mlflow.log_params(model_config(self.model))
            self._config_logged = True
        if name in self.events:
            mlflow.log_metric(f"{self.prefix}{name}", float(value), step=step)
        if (
            name == "elbo_m_step"
            and self.parameters_every is not None
            and step % self.parameters_every == 0
        ):
            mlflow.log_metrics(
                {
                    f"{self.prefix}{k}": v
                    for k, v in parameter_summary(self.model).items()
                },
                step=step,
            )


def log_model(
    model: "FHMM", artifact_path: str = "model", *, include_posterior: bool = False
) -> None:
    """Store the fitted model as an artifact of the active MLflow run.

    The artifact is the ``.npz`` file of `fhmm.model.FHMM.save`; load it with
    `fhmm.model.FHMM.load` into a model built with the same structure.
    """
    mlflow: Any = _mlflow()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "model.npz"
        model.save(path, include_posterior=include_posterior)
        mlflow.log_artifact(str(path), artifact_path)
