import itertools
from typing import Any

import jax
import numpy as np
import pytest

from fhmm.distributions import ConditionalCategorical
from fhmm.forward_backward import Sequences, forward_backward, two_slice

C, K = 2, 3


def logsumexp(x: np.ndarray) -> float:
    peak = x.max()
    return float(peak + np.log(np.exp(x - peak).sum()))


LENGTHS = [4, 2, 3, 1]


def initial_func(cov: Any, index: Any, param: Any, t: Any) -> Any:
    logits = param[0] + param[1] * cov  # (C, 1, K)
    return jax.nn.softmax(logits, axis=-1)


def transition_func(cov: Any, index: Any, param: Any, t: Any) -> Any:
    logits = param[0] + param[1] * cov  # (C, K, K)
    return jax.nn.softmax(logits, axis=-1)


def fixed_func(cov: Any, index: Any, param: Any, t: Any) -> Any:
    return param[0]


def make_model(rng: np.random.Generator) -> tuple[Any, Any]:
    initial = ConditionalCategorical(
        (rng.normal(size=(C, 1, K)), rng.normal(size=(C, 1, K))),
        initial_func,
        support_size=K,
        dimension=C,
        dep_dim=1,
    )
    transition = ConditionalCategorical(
        (rng.normal(size=(C, K, K)), rng.normal(size=(C, K, K))),
        transition_func,
        support_size=K,
        dimension=C,
        dep_dim=K,
    )
    return initial, transition


def make_sequences(rng: np.random.Generator, covariates: bool = True) -> Sequences:
    data = [np.zeros(n) for n in LENGTHS]
    n_rows = sum(LENGTHS)
    return Sequences.from_data(
        data,
        covariates_initial=rng.normal(size=len(LENGTHS)) if covariates else None,
        covariates_transition=rng.normal(size=n_rows) if covariates else None,
    )


def brute_force(
    logh: np.ndarray,
    seq: Sequences,
    initial: ConditionalCategorical,
    transition: ConditionalCategorical,
    compute: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Enumerate every path of every chain of every sequence.

    Returns the smoothing ``gamma`` (N, C, K), the pairwise ``xi`` of the rows that are
    not first in their sequence, and the sum of the log-normalizers.
    """
    gamma = np.zeros_like(logh)
    xi = np.zeros((seq.n_rows - seq.split_time[1], C, K, K))
    total = 0.0
    for i in range(len(LENGTHS)):
        rows = np.flatnonzero(seq.sequence_index == i)
        n = len(rows)
        cov0 = seq.covariates(0)
        pi = np.asarray(initial.conditional_probs(cov0["covariates"], cov0["index"]))[
            i, :, 0, :
        ]
        trans = []
        for t in range(1, n):
            cov = seq.covariates(t)
            pos = int(np.flatnonzero(seq.sequence_index[seq.rows(t)] == i)[0])
            tm = np.asarray(
                transition.conditional_probs(cov["covariates"], cov["index"])
            )[pos].copy()
            if compute is not None and not compute[rows[t]]:
                tm = np.broadcast_to(np.eye(K), tm.shape).copy()
            trans.append(tm)
        for c in range(C):
            paths = list(itertools.product(range(K), repeat=n))
            logw = np.zeros(len(paths))
            for p, path in enumerate(paths):
                lw = np.log(pi[c, path[0]]) + logh[rows[0], c, path[0]]
                for t in range(1, n):
                    lw += np.log(trans[t - 1][c, path[t - 1], path[t]] + 1e-300)
                    lw += logh[rows[t], c, path[t]]
                logw[p] = lw
            log_z = logsumexp(logw)
            total += log_z
            weights = np.exp(logw - log_z)
            for p, path in enumerate(paths):
                for t in range(n):
                    gamma[rows[t], c, path[t]] += weights[p]
                    if t > 0:
                        xi[rows[t] - seq.split_time[1], c, path[t - 1], path[t]] += (
                            weights[p]
                        )
    return gamma, xi, total


def random_logh(rng: np.random.Generator, seq: Sequences, scale: float = 1.0) -> Any:
    return scale * rng.normal(size=(seq.n_rows, C, K))


@pytest.mark.parametrize("covariates", [True, False])
def test_matches_brute_force_enumeration(covariates: bool) -> None:
    rng = np.random.default_rng(0)
    initial, transition = make_model(rng)
    seq = make_sequences(rng, covariates)
    logh = random_logh(rng, seq)
    post = forward_backward(logh, seq, initial, transition)
    xi = two_slice(logh, post, seq, transition)
    gamma_ref, xi_ref, log_z = brute_force(logh, seq, initial, transition)
    np.testing.assert_allclose(post.gamma, gamma_ref, atol=2e-6)
    np.testing.assert_allclose(xi, xi_ref, atol=2e-6)
    assert post.log_norm == pytest.approx(log_z, abs=2e-5)


def test_frozen_rows_use_identity_transitions() -> None:
    rng = np.random.default_rng(1)
    initial, transition = make_model(rng)
    seq = make_sequences(rng)
    logh = random_logh(rng, seq)
    compute = rng.random(seq.n_rows) > 0.4
    compute[: seq.split_time[1]] = True  # the first row of a sequence has no transition
    post = forward_backward(logh, seq, initial, transition, compute_transition=compute)
    xi = two_slice(logh, post, seq, transition, compute_transition=compute)
    gamma_ref, xi_ref, log_z = brute_force(logh, seq, initial, transition, compute)
    np.testing.assert_allclose(post.gamma, gamma_ref, atol=2e-6)
    np.testing.assert_allclose(xi, xi_ref, atol=2e-6)
    assert post.log_norm == pytest.approx(log_z, abs=2e-5)
    # a frozen transition cannot change state
    frozen = ~compute[seq.split_time[1] :]
    off_diagonal = xi[frozen] * (1 - np.eye(K))
    assert np.allclose(off_diagonal, 0)


def test_large_log_emissions_are_stable() -> None:
    rng = np.random.default_rng(2)
    initial, transition = make_model(rng)
    seq = make_sequences(rng)
    logh = random_logh(rng, seq, scale=400.0)  # exp(logh) over/underflows
    post = forward_backward(logh, seq, initial, transition)
    gamma_ref, _, log_z = brute_force(logh, seq, initial, transition)
    assert np.isfinite(post.log_norm)
    np.testing.assert_allclose(post.gamma, gamma_ref, atol=1e-5)
    assert post.log_norm == pytest.approx(log_z, rel=1e-6)


def test_minus_infinity_forbids_a_state() -> None:
    rng = np.random.default_rng(3)
    initial, transition = make_model(rng)
    seq = make_sequences(rng)
    logh = random_logh(rng, seq)
    logh[2, 0, 1] = -np.inf
    post = forward_backward(logh, seq, initial, transition)
    assert post.gamma[2, 0, 1] == 0
    gamma_ref, _, _ = brute_force(
        np.where(np.isinf(logh), -1e9, logh), seq, initial, transition
    )
    np.testing.assert_allclose(post.gamma, gamma_ref, atol=2e-6)


def test_zero_initial_probability_is_respected() -> None:
    rng = np.random.default_rng(4)
    probs = np.tile(np.array([0.0, 0.5, 0.5]), (C, 1, 1))
    initial = ConditionalCategorical(
        (probs,), fixed_func, support_size=K, dimension=C, dep_dim=1
    )
    _, transition = make_model(rng)
    seq = make_sequences(rng)
    logh = np.zeros((seq.n_rows, C, K))
    logh[:, :, 0] = 5.0  # the emission strongly favours the forbidden state
    post = forward_backward(logh, seq, initial, transition)
    n_first = seq.split_time[1]
    assert np.all(post.gamma[:n_first, :, 0] == 0)
    assert np.all(post.alpha[:n_first, :, 0] == 0)


def test_posterior_is_consistent() -> None:
    rng = np.random.default_rng(5)
    initial, transition = make_model(rng)
    seq = make_sequences(rng)
    logh = random_logh(rng, seq)
    post = forward_backward(logh, seq, initial, transition)
    xi = two_slice(logh, post, seq, transition)
    np.testing.assert_allclose(post.gamma.sum(-1), 1, atol=1e-12)
    np.testing.assert_allclose(post.alpha.sum(-1), 1, atol=1e-12)
    np.testing.assert_allclose(xi.sum((-1, -2)), 1, atol=1e-12)
    # xi marginalizes to gamma at both ends of the transition
    n_first = seq.split_time[1]
    for t in range(1, seq.max_time):
        rows = seq.rows(t)
        block = xi[rows.start - n_first : rows.stop - n_first]
        np.testing.assert_allclose(block.sum(-2), post.gamma[rows], atol=1e-10)
        previous = post.gamma[seq.rows(t - 1)][seq.continues(t)]
        np.testing.assert_allclose(block.sum(-1), previous, atol=1e-10)


def test_filtering_of_the_last_step_equals_smoothing() -> None:
    rng = np.random.default_rng(6)
    initial, transition = make_model(rng)
    seq = make_sequences(rng)
    post = forward_backward(random_logh(rng, seq), seq, initial, transition)
    last = [np.flatnonzero(seq.sequence_index == i)[-1] for i in range(len(LENGTHS))]
    np.testing.assert_allclose(post.alpha[last], post.gamma[last], atol=1e-10)


def test_single_time_step() -> None:
    rng = np.random.default_rng(7)
    initial, transition = make_model(rng)
    seq = Sequences.from_data([np.zeros(1)] * 3)
    logh = rng.normal(size=(3, C, K))
    post = forward_backward(logh, seq, initial, transition)
    gamma_ref, _, log_z = brute_force_single(logh, initial)
    np.testing.assert_allclose(post.gamma, gamma_ref, atol=2e-6)
    assert post.log_norm == pytest.approx(log_z, abs=2e-5)
    assert two_slice(logh, post, seq, transition).shape == (0, C, K, K)


def brute_force_single(logh: np.ndarray, initial: ConditionalCategorical) -> Any:
    n = logh.shape[0]
    pi = np.asarray(initial.conditional_probs(np.zeros(n), np.arange(n)))[:, :, 0, :]
    w = pi * np.exp(logh)
    return w / w.sum(-1, keepdims=True), None, float(np.log(w.sum(-1)).sum())


def test_input_validation() -> None:
    rng = np.random.default_rng(8)
    initial, transition = make_model(rng)
    seq = make_sequences(rng)
    good = random_logh(rng, seq)
    with pytest.raises(ValueError, match="shape"):
        forward_backward(good[:-1], seq, initial, transition)
    with pytest.raises(ValueError, match="chains"):
        forward_backward(good[:, :1], seq, initial, transition)
    bad = good.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        forward_backward(bad, seq, initial, transition)
    with pytest.raises(ValueError, match="one entry per row"):
        forward_backward(
            good, seq, initial, transition, compute_transition=np.ones(3, bool)
        )


def test_sequences_layout() -> None:
    seq = Sequences.from_data([np.zeros(n) for n in LENGTHS])
    assert seq.max_time == 4
    assert seq.n_rows == sum(LENGTHS)
    np.testing.assert_array_equal(seq.split_time, [0, 4, 7, 9, 10])
    np.testing.assert_array_equal(seq.sequence_index, [0, 1, 2, 3, 0, 1, 2, 0, 2, 0])
    assert list(seq.continues(1)) == [True, True, True, False]
    assert list(seq.continues(2)) == [True, False, True]
    assert list(seq.continues(3)) == [True, False]
