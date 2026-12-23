import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_model import K, build, covariate_model, generating_model

from fhmm.convergence import RelativeDiff
from fhmm.model import FHMM


def fitted(n_chain: int = 2, seed: int = 0) -> tuple[FHMM, list[np.ndarray]]:
    truth = generating_model()
    data, _ = truth.sample([8] * 40, rng=np.random.default_rng(1))
    model = build(1, seed=seed) if n_chain == 1 else build(n_chain, seed=seed)
    model.fit(data, monitor=RelativeDiff(0.0, 5))
    return model, data


def test_round_trip_restores_the_model(tmp_path: Path) -> None:
    model, data = fitted(1)
    path = tmp_path / "model.npz"
    model.save(path)
    other = build(1, seed=99)  # different initialization, same structure
    assert other.score(data) != pytest.approx(model.score(data))
    assert other.load(path) is other
    assert other.score(data) == pytest.approx(model.score(data), abs=1e-9)
    assert other.is_fitted
    assert other.elbo_ == pytest.approx(model.elbo_)
    assert other.n_iter_ == model.n_iter_
    for a, b in zip(model.emissions, other.emissions, strict=True):
        np.testing.assert_array_equal(a._flat(), b._flat())  # noqa: SLF001
    np.testing.assert_array_equal(
        other.infer(data).forecast(2).mean, model.infer(data).forecast(2).mean
    )


def test_two_chain_round_trip_keeps_the_gaussian_covariance(tmp_path: Path) -> None:
    model, data = fitted(2)
    chol: Any = model.emissions[1].variable
    assert not np.allclose(chol.chol, np.eye(2))
    model.save(tmp_path / "m.npz")
    other = build(2, seed=5).load(tmp_path / "m.npz")
    other_chol: Any = other.emissions[1].variable
    np.testing.assert_allclose(other_chol.chol, chol.chol)
    assert other.score(data) == pytest.approx(model.score(data), abs=1e-9)


def test_covariate_model_round_trip(tmp_path: Path) -> None:
    model = covariate_model()
    model.transition.param = tuple(np.asarray(b) + 0.3 for b in model.transition.param)
    model.save(tmp_path / "c.npz")
    other = covariate_model().load(tmp_path / "c.npz")
    for a, b in zip(model.transition.param, other.transition.param, strict=True):
        np.testing.assert_allclose(a, b)
    assert not other.is_fitted


def test_unfitted_model_round_trips_as_unfitted(tmp_path: Path) -> None:
    model = build(1)
    model.save(tmp_path / "u.npz")
    other = build(1, seed=3).load(tmp_path / "u.npz")
    assert not other.is_fitted
    assert other.elbo_ is None


def test_partial_loading_keeps_the_other_parts(tmp_path: Path) -> None:
    model, _ = fitted(1)
    model.save(tmp_path / "p.npz")
    other = build(1, seed=7)
    emissions_before = other.emissions[0]._flat().copy()  # noqa: SLF001
    other.load(tmp_path / "p.npz", parts=("initial", "transition"))
    np.testing.assert_array_equal(other.initial.param[0], model.initial.param[0])
    np.testing.assert_array_equal(other.transition.param[0], model.transition.param[0])
    np.testing.assert_array_equal(other.emissions[0]._flat(), emissions_before)  # noqa: SLF001
    assert not other.is_fitted  # partial loads do not restore the fit results
    other.load(tmp_path / "p.npz", parts=("emissions",))
    np.testing.assert_array_equal(
        other.emissions[0]._flat(),
        model.emissions[0]._flat(),  # noqa: SLF001
    )


def test_state_dict_is_a_copy() -> None:
    model = build(1)
    state = model.state_dict()
    state["initial.0"][...] = 123.0
    assert not np.any(model.initial.param[0] == 123.0)
    other = build(1, seed=2)
    other.load_state_dict(model.state_dict())
    np.testing.assert_array_equal(other.initial.param[0], model.initial.param[0])


def test_mismatched_structures_are_rejected_without_changes() -> None:
    model = build(1)
    before = model.state_dict()
    two = build(2).state_dict()
    with pytest.raises(ValueError, match="n_chain"):
        model.load_state_dict(two)
    bad = dict(before)
    bad["transition.0"] = np.zeros((1, K + 1, K + 1))
    with pytest.raises(ValueError, match="transition.0"):
        model.load_state_dict(bad)
    bad = dict(before)
    bad["emissions.1"] = np.zeros(3)
    with pytest.raises(ValueError, match="emissions.1"):
        model.load_state_dict(bad)
    # nothing was modified by the failed loads
    after = model.state_dict()
    for key in before:
        np.testing.assert_array_equal(before[key], after[key])


def test_invalid_states_are_rejected() -> None:
    model = build(1)
    good = model.state_dict()
    with pytest.raises(ValueError, match="format"):
        model.load_state_dict({**good, "format": np.array(99)})
    with pytest.raises(ValueError, match="format"):
        model.load_state_dict({k: v for k, v in good.items() if k != "format"})
    with pytest.raises(ValueError, match="emissions"):
        model.load_state_dict({**good, "emission_names": np.array(["a", "b"])})
    with pytest.raises(ValueError, match="lacks"):
        model.load_state_dict({k: v for k, v in good.items() if k != "initial.0"})
    with pytest.raises(ValueError, match="Unknown parts"):
        model.load_state_dict(good, parts=("initial", "bogus"))


def test_files_with_pickled_objects_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "evil.npz"
    np.savez(path, format=np.array([object()], dtype=object))
    with pytest.raises(ValueError, match="pickle"):
        build(1).load(path)


def test_loaded_model_can_continue_fitting(tmp_path: Path) -> None:
    model, data = fitted(1)
    model.save(tmp_path / "f.npz")
    other = build(1, seed=4).load(tmp_path / "f.npz")
    other.fit(data, monitor=RelativeDiff(0.0, 3))
    assert other.elbo_ is not None
    assert other.elbo_ >= model.elbo_ - 0.05  # type: ignore[operator]


# ------------------------------------------------------------ posterior, warm start


def first_e_step_elbo(model: FHMM, data: list[np.ndarray], **kwargs: Any) -> float:
    values: list[float] = []
    model.fit(
        data,
        monitor=RelativeDiff(0.0, 1),
        callback=lambda name, value, step: (
            values.append(value) if name == "elbo_e_step" else None
        ),
        **kwargs,
    )
    return values[0]


def test_warm_start_continues_from_the_previous_posterior() -> None:
    model, data = fitted(2)
    model.vi_max_iter = 1  # one VI step: the starting point matters
    warm = first_e_step_elbo(copy.deepcopy(model), data, warm_start=True)
    cold = first_e_step_elbo(copy.deepcopy(model), data)
    assert warm > cold + 0.1


def test_a_saved_posterior_warm_starts_like_the_in_session_one(tmp_path: Path) -> None:
    model, data = fitted(2)
    model.save(tmp_path / "w.npz", include_posterior=True)
    in_session = copy.deepcopy(model)
    in_session.vi_max_iter = 1
    loaded = build(2, seed=3).load(tmp_path / "w.npz")
    loaded.vi_max_iter = 1
    assert loaded.posterior_state_ is not None
    np.testing.assert_array_equal(
        loaded.posterior_state_.logh,
        model.posterior_state_.logh,  # type: ignore[union-attr]
    )
    assert first_e_step_elbo(loaded, data, warm_start=True) == pytest.approx(
        first_e_step_elbo(in_session, data, warm_start=True), abs=1e-9
    )


def test_posterior_is_only_saved_on_request(tmp_path: Path) -> None:
    model, _ = fitted(1)
    model.save(tmp_path / "no.npz")
    other = build(1).load(tmp_path / "no.npz")
    assert other.posterior_state_ is None
    with pytest.raises(ValueError, match="holds no posterior"):
        build(1).load(tmp_path / "no.npz", parts=("posterior",))
    model.save(tmp_path / "yes.npz", include_posterior=True)
    partial = build(1).load(tmp_path / "yes.npz", parts=("emissions",))
    assert partial.posterior_state_ is None


def test_warm_start_errors(tmp_path: Path) -> None:
    model, data = fitted(1)
    with pytest.raises(ValueError, match="No posterior"):
        build(1).fit(data, warm_start=True)
    with pytest.raises(ValueError, match="different layout"):
        model.fit(data[:-3], monitor=RelativeDiff(0.0, 1), warm_start=True)
    exact = copy.deepcopy(model)
    exact.exact = True
    with pytest.raises(ValueError, match="variational inference"):
        exact.fit(data, monitor=RelativeDiff(0.0, 1), warm_start=True)
    with pytest.raises(ValueError, match="no posterior to save"):
        build(1).save(tmp_path / "x.npz", include_posterior=True)


def test_exact_posterior_state_checks_the_mode() -> None:
    model = build(1, approximation="exact", exact=True)
    data, _ = generating_model().sample([5] * 6, rng=np.random.default_rng(0))
    model.fit(data, monitor=RelativeDiff(0.0, 2))
    assert model.posterior_state_ is not None
    assert model.posterior_state_.logh.shape == (sum(len(d) for d in data), K)
    variational = copy.deepcopy(model)
    variational.exact = False
    with pytest.raises(ValueError, match="exact inference"):
        variational.fit(data, monitor=RelativeDiff(0.0, 1), warm_start=True)
    model.fit(data, monitor=RelativeDiff(0.0, 1), warm_start=True)
