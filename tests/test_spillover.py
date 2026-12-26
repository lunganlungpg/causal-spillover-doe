import numpy as np
import pytest

import spillover as S


@pytest.fixture
def rng():
    return np.random.default_rng(1)


def test_neighbour_matrix():
    f = S.Field(3, 3, side=1, end=0.5)
    assert f.W[4].tolist() == [0, 0.5, 0, 1, 0, 1, 0, 0.5, 0]
    assert np.allclose(f.W, f.W.T)
    assert f.full == 3


def test_design_matrix_counts_neighbours():
    f = S.Field(2, 2)
    Z = S.design_matrix([0, 1, 1, 0], f, 2)
    assert Z.tolist() == [[1, 0, 0, 2], [0, 1, 2, 0], [0, 1, 2, 0], [1, 0, 0, 2]]


def test_nuisance_is_removed(rng):
    blocks = np.repeat([0, 1], 18)
    f = S.Field(6, 6, blocks=blocks, rho=0.5, nugget=0.2)
    assert np.allclose(f.M @ np.eye(2)[blocks], 0, atol=1e-10)
    assert np.allclose(f.M @ f.W.sum(1), 0, atol=1e-10)
    C = S.information(S.random_layout(f, 3, rng), f, 3)
    null = np.repeat(np.eye(2), 3, axis=0)
    assert np.allclose(C @ null, 0, atol=1e-10)


def test_covariance_matches_pseudo_inverse(rng):
    f = S.Field(8, 8)
    d = S.random_layout(f, 4, rng)
    L = np.zeros(8)
    L[[0, 1, 4, 5]] = [1, -1, f.full, -f.full]
    C = S.information(d, f, 4)
    assert L @ S.covariance(d, f, 4) @ L == pytest.approx(L @ np.linalg.pinv(C, rcond=1e-10) @ L)


def test_objective_is_the_weighted_sum(rng):
    f = S.Field(7, 7, rho=0.4)
    d = S.random_layout(f, 3, rng)
    p = S.precision(d, f, 3)
    w = (0.3, 1.2, 0.5)
    expected = w[0] * p["direct"] + w[1] * p["spillover"] + w[2] * p["total"]
    assert S.objective(d, f, 3, w) == pytest.approx(expected)


def test_estimates_recover_effects_without_noise(rng):
    f = S.Field(9, 9)
    d = S.random_layout(f, 3, rng)
    tau, delta = np.array([0, 1.0, 2.0]), np.array([0.3, 0, -0.3])
    y = 5 + tau[d] + f.W @ delta[d]
    e = S.estimate(d, y, f, 3)
    assert np.allclose(e["direct"], tau - tau.mean())
    assert np.allclose(e["spillover"], delta)
    assert np.allclose(e["total"], tau - tau.mean() + 4 * delta)


def test_variance_by_simulation(rng):
    f = S.Field(8, 8, rho=0.5, nugget=0.3)
    d = S.random_layout(f, 3, rng)
    r, c = np.divmod(np.arange(64), 8)
    dist = np.abs(np.subtract.outer(r, r)) + np.abs(np.subtract.outer(c, c))
    root = np.linalg.cholesky(0.7 * 0.5**dist + 0.3 * np.eye(64))
    t = [S.estimate(d, root @ rng.normal(size=64), f, 3)["total"] for _ in range(4000)]
    v = np.mean(
        [np.var(np.array(t)[:, i] - np.array(t)[:, j]) for i, j in ((0, 1), (0, 2), (1, 2))]
    )
    assert v == pytest.approx(S.precision(d, f, 3)["total"], rel=0.06)


def test_bias_if_ignored_matches_noise_free_fit(rng):
    f = S.Field(8, 8)
    d = S.random_layout(f, 4, rng)
    delta = np.array([0.5, 0, 0, -0.5])
    X = np.eye(4)[d]
    y = f.W @ delta[d]
    b = np.linalg.lstsq(np.column_stack([X, f.W.sum(1)]), y, rcond=None)[0][:4]
    assert np.allclose(S.bias_if_ignored(d, f, 4, delta), b - b.mean())


def test_guarded_plots(rng):
    d, keep = S.guarded_layout(12, 12, 3, 4, rng)
    assert keep.sum() == 16
    f = S.Field(12, 12, harvested=keep)
    N = S.design_matrix(d, f, 4)
    assert np.allclose(N[:, 4:], 4 * N[:, :4])  # only own neighbours
    assert S.guarded_precision(d, f, 4) == pytest.approx(2 / 4)
    assert S.precision(d, f, 4)["direct"] == np.inf  # effects cannot be separated


def test_search_improves_its_target(rng):
    f = S.Field(8, 8)
    rnd = [S.precision(S.random_layout(f, 4, rng), f, 4) for _ in range(20)]
    for k, w in (("direct", (1, 0, 0)), ("spillover", (0, 1, 0)), ("total", (0, 0, 1))):
        d = S.anneal(f, 4, w, steps=3000, rng=rng)
        assert S.precision(d, f, 4)[k] < min(r[k] for r in rnd)
    assert S.self_neighbours(d, f) > 0.4  # total effects like clusters


def test_too_small_field_is_reported(rng):
    with pytest.raises(ValueError, match="too few"):
        S.anneal(S.Field(2, 2), 4, steps=10, rng=rng)


def test_a_lost_plot_is_left_out(rng):
    f = S.Field(8, 8)
    d = S.anneal(f, 3, steps=200, rng=rng)
    tau, delta = np.array([1.0, 0, -1]), np.array([0.2, -0.3, 0.1])
    y = S.design_matrix(d, f, 3) @ np.r_[tau, delta]
    y[[5, 40]] = np.nan
    e = S.estimate(d, y, f, 3)
    assert np.allclose(e["direct"], tau) and np.allclose(e["spillover"], delta)


def test_labels_must_be_treatments():
    for d in ([0, 1, 2, -1], [0, 1, 2, 3], [0, 1, 2]):
        with pytest.raises(ValueError, match="treatments from 0 to 2"):
            S.precision(np.array(d), S.Field(2, 2), 3)
