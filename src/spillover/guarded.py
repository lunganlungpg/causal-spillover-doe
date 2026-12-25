"""The classical alternative: large plots of which only the inside is harvested."""

from __future__ import annotations

import numpy as np

from .model import Field, pair_variance


def guarded_layout(rows: int, cols: int, gross: int, v: int, rng, border: int = 1):
    """Square gross plots of `gross` x `gross` units, each with one treatment.

    Returns (layout, harvested): only units at least `border` away from the edge of
    their gross plot are harvested. Treatments are spread as evenly as possible.
    """
    if rows % gross or cols % gross:
        raise ValueError("the gross plots must fill the field")
    R, C = rows // gross, cols // gross
    big = rng.permutation(np.arange(R * C) % v).reshape(R, C)
    d = np.kron(big, np.ones((gross, gross), int))
    i = np.arange(rows) % gross
    j = np.arange(cols) % gross
    ok_i, ok_j = (np.minimum(k, gross - 1 - k) >= border for k in (i, j))
    return d.ravel(), np.outer(ok_i, ok_j).ravel()


def guarded_precision(d: np.ndarray, f: Field, v: int) -> float:
    """Average pairwise variance of total effects from the harvested inner units.

    All neighbours of a harvested unit carry its own treatment, so the treatment mean
    estimates the total effect directly.
    """
    X = np.eye(v)[d][f.keep]
    C = X.T @ f.M @ X + 1 / v
    if np.linalg.eigvalsh(C)[0] < 1e-8:
        return float("inf")
    return pair_variance(np.linalg.inv(C))
