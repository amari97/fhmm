import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_model import PB, build, generating_model

from fhmm.convergence import RelativeDiff
from fhmm.model import FHMM
from fhmm.time_sampling import UniformTimes
from fhmm.tracking import MlflowCallback, log_model, model_config, parameter_summary

mlflow = pytest.importorskip("mlflow")


@pytest.fixture
def tracking(tmp_path: Path) -> Any:
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    experiment = mlflow.create_experiment(
        "fhmm-tests", artifact_location=str(tmp_path / "artifacts")
    )
    mlflow.set_experiment(experiment_id=experiment)
    return mlflow.MlflowClient(uri)


def data_for(model: FHMM) -> list[np.ndarray]:
    data, _ = model.sample([6] * 20, rng=np.random.default_rng(0))
    return data


def test_model_config_describes_the_model() -> None:
    model = build(2, time_sampler=UniformTimes(2), lmbda_transition=0.3)
    config = model_config(model)
    assert config["n_chain"] == 2
    assert config["exact"] is False
    assert config["time_sampler"] == "UniformTimes"
    assert config["lmbda_transition"] == 0.3
    assert config["emission_0.class"] == "BinaryEmission"
    assert config["emission_0.approximation"] == "tanh"
    assert "emission_1.approximation" not in config
    assert config["subsampling_batch_size"] == "none"


def test_parameter_summary_has_every_block() -> None:
    summary = parameter_summary(build(1))
    assert set(summary) >= {
        "initial/0/norm",
        "transition/0/mean",
        "emissions/bernoulli/0/norm",
        "emissions/normal/1/mean",
    }
    assert all(np.isfinite(v) for v in summary.values())


def test_fit_logs_config_metrics_and_parameters(tracking: Any) -> None:
    model = build(1)
    data = data_for(model)
    with mlflow.start_run() as run:
        model.fit(
            data,
            monitor=RelativeDiff(0.0, 6),
            callback=MlflowCallback(model, parameters_every=2),
        )
    finished = tracking.get_run(run.info.run_id)
    assert finished.data.params["n_chain"] == "1"
    assert finished.data.params["emission_0.class"] == "BinaryEmission"
    m_steps = tracking.get_metric_history(run.info.run_id, "elbo_m_step")
    assert len(m_steps) == model.n_iter_
    assert np.isclose(m_steps[-1].value, finished.data.metrics["elbo_m_step"])
    assert (
        len(tracking.get_metric_history(run.info.run_id, "elbo_e_step"))
        == model.n_iter_
    )
    norms = tracking.get_metric_history(run.info.run_id, "initial/0/norm")
    assert [m.step for m in norms] == [0, 2, 4]
    assert "vi_objective" not in finished.data.metrics


def test_events_prefix_and_no_config(tracking: Any) -> None:
    model = build(1)
    data = data_for(model)
    callback = MlflowCallback(
        model, log_config=False, events=("vi_objective",), prefix="run1/"
    )
    with mlflow.start_run() as run:
        model.fit(data, monitor=RelativeDiff(0.0, 2), callback=callback)
    finished = tracking.get_run(run.info.run_id)
    assert finished.data.params == {}
    assert "run1/vi_objective" in finished.data.metrics
    assert "run1/elbo_m_step" not in finished.data.metrics


def test_log_model_stores_a_loadable_artifact(tracking: Any, tmp_path: Path) -> None:
    model = build(1)
    model.fit(data_for(model), monitor=RelativeDiff(0.0, 3))
    with mlflow.start_run() as run:
        log_model(model, "saved")
    artifacts = [a.path for a in tracking.list_artifacts(run.info.run_id, "saved")]
    assert artifacts == ["saved/model.npz"]
    local = tracking.download_artifacts(
        run.info.run_id, "saved/model.npz", str(tmp_path)
    )
    restored = build(1, seed=4).load(local)
    assert restored.elbo_ == pytest.approx(model.elbo_)


def test_log_model_can_include_the_posterior(tracking: Any, tmp_path: Path) -> None:
    model = build(1)
    model.fit(data_for(model), monitor=RelativeDiff(0.0, 2))
    with mlflow.start_run() as run:
        log_model(model, include_posterior=True)
    local = tracking.download_artifacts(
        run.info.run_id, "model/model.npz", str(tmp_path)
    )
    assert build(1).load(local).posterior_state_ is not None


def test_validation_and_missing_mlflow(monkeypatch: pytest.MonkeyPatch) -> None:
    model = generating_model()
    with pytest.raises(ValueError, match="Unknown events"):
        MlflowCallback(model, events=("loss",))
    with pytest.raises(ValueError, match="parameters_every"):
        MlflowCallback(model, parameters_every=0)
    monkeypatch.setitem(sys.modules, "mlflow", None)
    with pytest.raises(ImportError, match=r"fhmm\[tracking\]"):
        MlflowCallback(model)
    assert PB == 4
