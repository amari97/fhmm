from typing import Any

import numpy as np
import pytest
from inference_models import C, K, make_model, make_sequences

import fhmm.inference.latent
from fhmm.inference.exact import forward_backward_exact, marginals, two_slice_exact
from fhmm.inference.forward_backward import forward_backward, two_slice
from fhmm.inference.latent import LatentPosterior


def build(exact: bool = False, seed: int = 0) -> tuple[LatentPosterior, Any]:
    rng = np.random.default_rng(seed)
    initial, transition = make_model(rng)
    seq = make_sequences(rng)
    shape = (seq.n_rows, *([K] * C)) if exact else (seq.n_rows, C, K)
    return LatentPosterior(
        rng.normal(size=shape), seq, initial, transition, exact=exact
    ), rng


def count_calls(monkeypatch: pytest.MonkeyPatch, name: str) -> list[int]:
    calls = [0]
    original = getattr(fhmm.inference.latent, name)

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        calls[0] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(fhmm.inference.latent, name, wrapper)
    return calls


def test_variational_queries_match_the_engine() -> None:
    latent, _ = build()
    post = forward_backward(
        latent.logh, latent.sequences, latent.initial, latent.transition
    )
    xi = two_slice(latent.logh, post, latent.sequences, latent.transition)
    np.testing.assert_array_equal(latent.gamma(), post.gamma)
    np.testing.assert_array_equal(latent.joint_gamma(), post.gamma)
    np.testing.assert_array_equal(latent.alpha(), post.alpha)
    np.testing.assert_array_equal(latent.xi(), xi)
    assert latent.log_norm() == post.log_norm


def test_exact_queries_match_the_engine() -> None:
    latent, _ = build(exact=True)
    args = (latent.sequences, latent.initial, latent.transition)
    post = forward_backward_exact(latent.logh, *args)
    xi = two_slice_exact(latent.logh, post, latent.sequences, latent.transition)
    np.testing.assert_array_equal(latent.gamma(), marginals(post.gamma))
    np.testing.assert_array_equal(latent.joint_gamma(), post.gamma)
    np.testing.assert_array_equal(latent.alpha(), marginals(post.alpha))
    np.testing.assert_array_equal(latent.xi(), xi)
    assert latent.log_norm() == post.log_norm
    assert latent.joint_gamma().shape == latent.logh.shape


@pytest.mark.parametrize(
    ("exact", "name"), [(False, "forward_backward"), (True, "forward_backward_exact")]
)
def test_the_recursion_runs_once_for_repeated_queries(
    monkeypatch: pytest.MonkeyPatch, exact: bool, name: str
) -> None:
    latent, _ = build(exact)
    calls = count_calls(monkeypatch, name)
    xi_calls = count_calls(monkeypatch, "two_slice_exact" if exact else "two_slice")
    for _ in range(3):
        latent.gamma()
        latent.joint_gamma()
        latent.alpha()
        latent.xi()
        latent.log_norm()
    assert calls[0] == 1
    assert xi_calls[0] == 1


def test_changes_trigger_a_recomputation(monkeypatch: pytest.MonkeyPatch) -> None:
    latent, rng = build()
    calls = count_calls(monkeypatch, "forward_backward")
    first = latent.gamma().copy()
    # new emission log-likelihoods
    latent.logh = rng.normal(size=latent.logh.shape)
    second = latent.gamma()
    assert calls[0] == 2
    assert not np.allclose(first, second)
    # new parameters of the transition, assigned on the same object
    latent.transition.param = tuple(p + 0.5 for p in latent.transition.param)
    latent.gamma()
    assert calls[0] == 3
    # new hyper-parameters
    latent.transition.hyper_param = {}
    latent.gamma()
    assert calls[0] == 4
    # another initial distribution object
    latent.initial = make_model(np.random.default_rng(5))[0]
    latent.gamma()
    assert calls[0] == 5
    other = make_model(np.random.default_rng(6))[1]
    latent.transition = other
    latent.gamma()
    assert calls[0] == 6
    latent.gamma()
    assert calls[0] == 6


def test_query_arguments_are_part_of_the_cache_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    latent, rng = build()
    calls = count_calls(monkeypatch, "forward_backward")
    n = latent.sequences.n_rows
    mask = rng.random(n) > 0.5
    latent.gamma(unobserved=mask)
    latent.gamma(unobserved=mask.copy())  # same content: reused
    assert calls[0] == 1
    latent.gamma(unobserved=~mask)
    assert calls[0] == 2
    latent.gamma(compute_transition=mask)
    latent.gamma(compute_transition=mask)
    assert calls[0] == 3
    latent.gamma(nb_iter=2)
    assert calls[0] == 4
    latent.gamma()
    assert calls[0] == 5


def test_unobserved_rows_are_ignored_without_touching_logh() -> None:
    latent, rng = build()
    before = latent.logh.copy()
    mask = rng.random(latent.sequences.n_rows) > 0.5
    zeroed = np.where(mask[:, None, None], 0.0, before)
    expected = forward_backward(
        zeroed, latent.sequences, latent.initial, latent.transition
    )
    np.testing.assert_array_equal(latent.gamma(unobserved=mask), expected.gamma)
    np.testing.assert_array_equal(latent.logh, before)
    assert latent.log_norm(unobserved=mask) == expected.log_norm


def test_compute_transition_is_forwarded() -> None:
    latent, rng = build()
    mask = rng.random(latent.sequences.n_rows) > 0.5
    expected = forward_backward(
        latent.logh,
        latent.sequences,
        latent.initial,
        latent.transition,
        compute_transition=mask,
    )
    np.testing.assert_array_equal(latent.gamma(compute_transition=mask), expected.gamma)
    xi = two_slice(
        latent.logh,
        expected,
        latent.sequences,
        latent.transition,
        compute_transition=mask,
    )
    np.testing.assert_array_equal(latent.xi(compute_transition=mask), xi)


def test_partial_update_overwrites_only_the_selected_rows() -> None:
    latent, rng = build()
    before = latent.logh.copy()
    new = rng.normal(size=before.shape)
    rows = rng.random(before.shape[0]) > 0.5
    latent.update(new, rows)
    np.testing.assert_array_equal(latent.logh[rows], new[rows])
    np.testing.assert_array_equal(latent.logh[~rows], before[~rows])
    latent.update(new)
    np.testing.assert_array_equal(latent.logh, new)


def test_logh_is_read_only_and_copied() -> None:
    latent, rng = build()
    with pytest.raises(ValueError, match="read-only"):
        latent.logh[0, 0, 0] = 1.0
    source = rng.normal(size=latent.logh.shape)
    latent.logh = source
    source[:] = 0
    assert np.any(latent.logh != 0)


def test_input_validation() -> None:
    latent, rng = build()
    with pytest.raises(ValueError, match="rows"):
        latent.logh = rng.normal(size=(3, C, K))
    with pytest.raises(ValueError, match="shape"):
        latent.update(
            rng.normal(size=(latent.sequences.n_rows, C, K + 1)),
            rows=np.ones(latent.sequences.n_rows, bool),
        )
    with pytest.raises(ValueError, match="row mask"):
        latent.gamma(unobserved=np.ones(3, bool))
