"""Search for layouts that estimate direct, spillover or total effects well."""

from __future__ import annotations

import numpy as np

from .model import Field, covariance, pair_variance


def objective(d, f: Field, v: int, weights: tuple[float, float, float]) -> float:
    """Weighted sum of the average pairwise variances of direct, spillover, total."""
    S = covariance(d, f, v)
    if S is None:
        return np.inf
    A, B, D, k = S[:v, :v], S[:v, v:], S[v:, v:], f.full
    a, s, t = weights
    # one matrix whose pair variance is the weighted sum
    return pair_variance((a + t) * A + t * k * (B + B.T) + (s + t * k * k) * D)


def random_layout(f: Field, v: int, rng: np.random.Generator) -> np.ndarray:
    """Replications as equal as possible over the whole field."""
    return rng.permutation(np.arange(f.n) % v)


def anneal(
    f: Field,
    v: int,
    weights: tuple[float, float, float] = (1, 0, 0),
    steps: int = 20_000,
    rng: np.random.Generator | None = None,
    start: np.ndarray | None = None,
    heat: float = 0.02,
) -> np.ndarray:
    """Simulated annealing with swaps of two plots and, for free plots, single changes.

    weights: importance of direct, spillover and total effects.
    """
    rng = np.random.default_rng() if rng is None else rng
    d = (random_layout(f, v, rng) if start is None else np.array(start).ravel()).copy()
    now = objective(d, f, v, weights)
    for _ in range(200):
        if np.isfinite(now):
            break
        d = random_layout(f, v, rng)
        now = objective(d, f, v, weights)
    else:
        raise ValueError(
            f"{int(f.keep.sum())} harvested plots are too few to estimate the direct and "
            f"spillover effects of {v} treatments"
        )
    best, best_value = d.copy(), now
    for t in range(steps):
        temperature = heat * (1 - t / steps) ** 2 + 1e-9
        i = rng.integers(f.n)
        old = d.copy()
        if rng.random() < 0.8:
            j = rng.integers(f.n)
            if d[i] == d[j]:
                continue
            d[i], d[j] = d[j], d[i]
        else:
            d[i] = rng.integers(v)
        new = objective(d, f, v, weights)
        if new < now or rng.random() < np.exp((np.log(now) - np.log(new)) / temperature):
            now = new
            if now < best_value:
                best, best_value = d.copy(), now
        else:
            d = old
    return best


def self_neighbours(d: np.ndarray, f: Field) -> float:
    """Share of neighbouring pairs that carry the same treatment."""
    d = np.asarray(d).ravel()
    i, j = np.nonzero(np.triu(f.W))
    return float(np.mean(d[i] == d[j]))
