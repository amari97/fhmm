import itertools

import numpy as np
import pytest
from inference_models import (
    LENGTHS,
    C,
    K,
    fixed_func,
    initial_func,
    logsumexp,
    make_model,
    make_sequences,
    transition_func,
)

from fhmm.distributions import ConditionalCategorical
from fhmm.inference.exact import (
    forward_backward_exact,
    marginals,
    two_slice_exact,
)
from fhmm.inference.forward_backward import Sequences, forward_backward, two_slice

JOINT = (K,) * C


def joint_states() -> list[tuple[int, ...]]:
    return list(itertools.product(range(K), repeat=C))


def brute_force(
    loglik: np.ndarray,
    seq: Sequences,
    initial: ConditionalCategorical,
    transition: ConditionalCategorical,
    compute: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Enumerate every path of the joint state of every sequence.

    Returns the joint smoothing distribution ``(N, K, K)``, the per-chain pairwise
    distributions of the rows that are not first in their sequence, and the sum of the
    log marginal likelihoods.
    """
    states = joint_states()
    gamma = np.zeros_like(loglik)
    xi = np.zeros((seq.n_rows - seq.split_time[1], C, K, K))
    total = 0.0
    cov0 = seq.covariates(0)
    pi_all = np.asarray(initial.conditional_probs(cov0["covariates"], cov0["index"]))
    for i in range(len(LENGTHS)):
        rows = np.flatnonzero(seq.sequence_index == i)
        n = len(rows)
        pi = pi_all[i, :, 0, :]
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

        paths = list(itertools.product(range(len(states)), repeat=n))
        logw = np.zeros(len(paths))
        for p, path in enumerate(paths):
            first = states[path[0]]
            lw = sum(np.log(pi[c, first[c]]) for c in range(C)) + loglik[rows[0]][first]
            for t in range(1, n):
                prev, nxt = states[path[t - 1]], states[path[t]]
                lw += sum(
                    np.log(trans[t - 1][c, prev[c], nxt[c]] + 1e-300) for c in range(C)
                )
                lw += loglik[rows[t]][nxt]
            logw[p] = lw
        log_z = logsumexp(logw)
        total += log_z
        weights = np.exp(logw - log_z)
        for p, path in enumerate(paths):
            for t in range(n):
                gamma[(rows[t], *states[path[t]])] += weights[p]
                if t > 0:
                    prev, nxt = states[path[t - 1]], states[path[t]]
                    for c in range(C):
                        xi[rows[t] - seq.split_time[1], c, prev[c], nxt[c]] += weights[
                            p
                        ]
    return gamma, xi, total


def random_loglik(
    rng: np.random.Generator, seq: Sequences, scale: float = 1.0
) -> np.ndarray:
    return scale * rng.normal(size=(seq.n_rows, *JOINT))


@pytest.mark.parametrize("covariates", [True, False])
def test_matches_brute_force_enumeration(covariates: bool) -> None:
    rng = np.random.default_rng(0)
    initial, transition = make_model(rng)
    seq = make_sequences(rng, covariates)
    loglik = random_loglik(rng, seq)
    post = forward_backward_exact(loglik, seq, initial, transition)
    xi = two_slice_exact(loglik, post, seq, transition)
    gamma_ref, xi_ref, log_z = brute_force(loglik, seq, initial, transition)
    np.testing.assert_allclose(post.gamma, gamma_ref, atol=2e-6)
    np.testing.assert_allclose(xi, xi_ref, atol=2e-6)
    assert post.log_norm == pytest.approx(log_z, abs=2e-5)


def test_frozen_rows_use_identity_transitions() -> None:
    rng = np.random.default_rng(1)
    initial, transition = make_model(rng)
    seq = make_sequences(rng)
    loglik = random_loglik(rng, seq)
    compute = rng.random(seq.n_rows) > 0.4
    post = forward_backward_exact(
        loglik, seq, initial, transition, compute_transition=compute
    )
    xi = two_slice_exact(loglik, post, seq, transition, compute_transition=compute)
    gamma_ref, xi_ref, log_z = brute_force(loglik, seq, initial, transition, compute)
    np.testing.assert_allclose(post.gamma, gamma_ref, atol=2e-6)
    np.testing.assert_allclose(xi, xi_ref, atol=2e-6)
    assert post.log_norm == pytest.approx(log_z, abs=2e-5)


def test_large_log_emissions_are_stable() -> None:
    rng = np.random.default_rng(2)
    initial, transition = make_model(rng)
    seq = make_sequences(rng)
    loglik = random_loglik(rng, seq, scale=400.0)
    post = forward_backward_exact(loglik, seq, initial, transition)
    gamma_ref, _, log_z = brute_force(loglik, seq, initial, transition)
    np.testing.assert_allclose(post.gamma, gamma_ref, atol=1e-5)
    assert post.log_norm == pytest.approx(log_z, rel=1e-6)


def test_matches_variational_inference_when_the_emission_factorizes() -> None:
    # With an emission of the form prod_c exp(logh[c, h_c]) the chains stay independent
    # a posteriori, so exact and variational inference must agree.
    rng = np.random.default_rng(3)
    initial, transition = make_model(rng)
    seq = make_sequences(rng)
    logh = rng.normal(size=(seq.n_rows, C, K))
    loglik = logh[:, 0, :, None] + logh[:, 1, None, :]
    exact = forward_backward_exact(loglik, seq, initial, transition)
    vi = forward_backward(logh, seq, initial, transition)
    np.testing.assert_allclose(marginals(exact.gamma), vi.gamma, atol=1e-10)
    np.testing.assert_allclose(marginals(exact.alpha), vi.alpha, atol=1e-10)
    assert exact.log_norm == pytest.approx(vi.log_norm, abs=1e-8)
    np.testing.assert_allclose(
        two_slice_exact(loglik, exact, seq, transition),
        two_slice(logh, vi, seq, transition),
        atol=1e-10,
    )


def test_joint_posterior_is_consistent() -> None:
    rng = np.random.default_rng(4)
    initial, transition = make_model(rng)
    seq = make_sequences(rng)
    loglik = random_loglik(rng, seq)
    post = forward_backward_exact(loglik, seq, initial, transition)
    xi = two_slice_exact(loglik, post, seq, transition)
    axes = tuple(range(1, post.gamma.ndim))
    np.testing.assert_allclose(post.gamma.sum(axes), 1, atol=1e-12)
    np.testing.assert_allclose(post.alpha.sum(axes), 1, atol=1e-12)
    np.testing.assert_allclose(xi.sum((-1, -2)), 1, atol=1e-12)
    n_first = seq.split_time[1]
    gamma = marginals(post.gamma)
    for t in range(1, seq.max_time):
        rows = seq.rows(t)
        block = xi[rows.start - n_first : rows.stop - n_first]
        np.testing.assert_allclose(block.sum(-2), gamma[rows], atol=1e-10)
        np.testing.assert_allclose(
            block.sum(-1), gamma[seq.rows(t - 1)][seq.continues(t)], atol=1e-10
        )


def test_zero_initial_probability_is_respected() -> None:
    rng = np.random.default_rng(5)
    probs = np.tile(np.array([0.0, 0.5, 0.5]), (C, 1, 1))
    initial = ConditionalCategorical(
        (probs,), fixed_func, support_size=K, dimension=C, dep_dim=1
    )
    _, transition = make_model(rng)
    seq = make_sequences(rng)
    loglik = np.zeros((seq.n_rows, *JOINT))
    loglik[:, 0, :] = 5.0
    post = forward_backward_exact(loglik, seq, initial, transition)
    n_first = seq.split_time[1]
    assert np.all(post.gamma[:n_first, 0] == 0)
    assert np.all(post.gamma[:n_first, :, 0] == 0)


def test_marginals() -> None:
    joint = np.random.default_rng(6).random((5, K, K))
    joint /= joint.sum((1, 2), keepdims=True)
    out = marginals(joint)
    assert out.shape == (5, C, K)
    np.testing.assert_allclose(out[:, 0], joint.sum(2))
    np.testing.assert_allclose(out[:, 1], joint.sum(1))


def test_three_chains_match_variational_inference() -> None:
    # K^C = 8 joint states: a case where the Kronecker structure involves 3 axes.
    rng = np.random.default_rng(7)
    c3, k3 = 3, 2
    initial = ConditionalCategorical(
        (rng.normal(size=(c3, 1, k3)), rng.normal(size=(c3, 1, k3))),
        initial_func,
        support_size=k3,
        dimension=c3,
        dep_dim=1,
    )
    transition = ConditionalCategorical(
        (rng.normal(size=(c3, k3, k3)), rng.normal(size=(c3, k3, k3))),
        transition_func,
        support_size=k3,
        dimension=c3,
        dep_dim=k3,
    )
    seq = make_sequences(rng)
    logh = rng.normal(size=(seq.n_rows, c3, k3))
    loglik = (
        logh[:, 0, :, None, None]
        + logh[:, 1, None, :, None]
        + logh[:, 2, None, None, :]
    )
    exact = forward_backward_exact(loglik, seq, initial, transition)
    vi = forward_backward(logh, seq, initial, transition)
    np.testing.assert_allclose(marginals(exact.gamma), vi.gamma, atol=1e-10)
    assert exact.log_norm == pytest.approx(vi.log_norm, abs=1e-8)
    np.testing.assert_allclose(
        two_slice_exact(loglik, exact, seq, transition),
        two_slice(logh, vi, seq, transition),
        atol=1e-10,
    )


def test_input_validation() -> None:
    rng = np.random.default_rng(8)
    initial, transition = make_model(rng)
    seq = make_sequences(rng)
    good = random_loglik(rng, seq)
    with pytest.raises(ValueError, match="shape"):
        forward_backward_exact(good[:-1], seq, initial, transition)
    with pytest.raises(ValueError, match="shape"):
        forward_backward_exact(good[:, :, :2], seq, initial, transition)
    with pytest.raises(ValueError, match="chains"):
        forward_backward_exact(good[:, :, 0], seq, initial, transition)
    bad = good.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        forward_backward_exact(bad, seq, initial, transition)
    with pytest.raises(ValueError, match="one entry per row"):
        forward_backward_exact(
            good, seq, initial, transition, compute_transition=np.ones(3, bool)
        )
