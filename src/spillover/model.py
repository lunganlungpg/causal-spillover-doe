"""Plots that influence their neighbours: model, estimands and precision."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np


@dataclass(frozen=True)
class Field:
    """A rectangular field.

    harvested: True where the yield is measured. Other plots are sown but not measured
    (border plots); they only act on their neighbours.
    blocks: optional labels, one per plot of the field, with fixed effects.
    side, end: relative strength of the influence from left/right and up/down neighbours.
    rho, nugget: AR(1) x AR(1) error correlation; rho = 0 means independent errors.
    """

    rows: int
    cols: int
    harvested: np.ndarray | None = None
    blocks: np.ndarray | None = None
    side: float = 1.0
    end: float = 1.0
    rho: float = 0.0
    nugget: float = 0.0
    W: np.ndarray = field(init=False, repr=False)
    M: np.ndarray = field(init=False, repr=False)
    keep: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        n = self.rows * self.cols
        keep = (
            np.ones(n, bool) if self.harvested is None else np.asarray(self.harvested, bool).ravel()
        )
        r, c = np.divmod(np.arange(n), self.cols)
        dr, dc = np.abs(np.subtract.outer(r, r)), np.abs(np.subtract.outer(c, c))
        W = self.side * ((dr == 0) & (dc == 1)) + self.end * ((dr == 1) & (dc == 0))
        m = int(keep.sum())
        V = np.eye(m)
        if self.rho:
            near = float(self.rho) ** (dr + dc)[np.ix_(keep, keep)]
            V = (1 - self.nugget) * near + self.nugget * np.eye(m)
        labels = np.zeros(n) if self.blocks is None else np.ravel(self.blocks)
        labels = labels[keep]
        # nuisance: blocks, and the number of neighbours (plots at the edge have fewer)
        B = (labels[:, None] == np.unique(labels)[None]).astype(float)
        H = np.column_stack([B, W[keep].sum(1)])
        Vi = np.linalg.inv(V)
        M = Vi - Vi @ H @ np.linalg.pinv(H.T @ Vi @ H, rcond=1e-10) @ H.T @ Vi
        object.__setattr__(self, "W", W.astype(float))
        object.__setattr__(self, "M", (M + M.T) / 2)
        object.__setattr__(self, "keep", keep)

    @property
    def n(self) -> int:
        return self.rows * self.cols

    @property
    def full(self) -> float:
        """Total neighbour weight of a plot inside the field."""
        return 2 * (self.side + self.end)


def design_matrix(d: np.ndarray, f: Field, v: int) -> np.ndarray:
    """[X, N]: own treatment and summed weights of the neighbours' treatments."""
    d = np.asarray(d).ravel()
    if len(d) != f.n or d.min() < 0 or d.max() >= v:
        raise ValueError(f"the layout needs {f.n} treatments from 0 to {v - 1}")
    X = np.eye(v)[d]
    return np.hstack([X, f.W @ X])[f.keep]


def information(d: np.ndarray, f: Field, v: int) -> np.ndarray:
    """Joint 2v x 2v information matrix of direct and spillover effects."""
    Z = design_matrix(d, f, v)
    return Z.T @ f.M @ Z


def covariance(d: np.ndarray, f: Field, v: int) -> np.ndarray | None:
    """Covariance matrix (for contrasts) of (direct, spillover); None if not estimable."""
    C = information(d, f, v)
    C[:v, :v] += 1 / v
    C[v:, v:] += 1 / v
    if np.linalg.eigvalsh(C)[0] < 1e-8:
        return None
    return np.linalg.inv(C)


def pair_variance(S: np.ndarray) -> float:
    """Average variance of the pairwise differences, given a v x v covariance."""
    v = len(S)
    return float(2 * (np.trace(S) - S.sum() / v) / (v - 1))


def precision(d: np.ndarray, f: Field, v: int) -> dict[str, float]:
    """Average pairwise variances of the three kinds of effects.

    direct: own effect, neighbours held equal. spillover: effect on one neighbour of
    weight 1. total: direct + full * spillover, what a farmer sees who sows one variety
    on the whole field.
    """
    S = covariance(d, f, v)
    if S is None:
        return dict(direct=np.inf, spillover=np.inf, total=np.inf)
    A, B, D = S[:v, :v], S[:v, v:], S[v:, v:]
    k = f.full
    return dict(
        direct=pair_variance(A),
        spillover=pair_variance(D),
        total=pair_variance(A + k * (B + B.T) + k * k * D),
    )


def bias_if_ignored(d: np.ndarray, f: Field, v: int, delta: np.ndarray) -> np.ndarray:
    """Expected error of the estimated direct effects when spillover is left out.

    The model without spillover keeps the blocks and the edge term. Returns centred
    values: the error of a comparison is the difference of two of them.
    """
    Z = design_matrix(d, f, v)
    X, N = Z[:, :v], Z[:, v:]
    b = np.linalg.pinv(X.T @ f.M @ X, rcond=1e-10) @ X.T @ f.M @ N @ np.asarray(delta, float)
    return b - b.mean()


def estimate(d: np.ndarray, y: np.ndarray, f: Field, v: int) -> dict[str, np.ndarray]:
    """Generalised least squares estimates, centred (only differences are meaningful).

    Harvested plots without a yield (NaN) are treated as not harvested. They still influence
    their neighbours.
    """
    y = np.asarray(y, float).ravel()
    lost = f.keep & ~np.isfinite(y)
    if lost.any():
        f = replace(f, harvested=f.keep & ~lost)
    S = covariance(d, f, v)
    if S is None:
        raise ValueError("direct and spillover effects cannot both be estimated")
    b = S @ design_matrix(d, f, v).T @ f.M @ y[f.keep]
    t, s = b[:v] - b[:v].mean(), b[v:] - b[v:].mean()
    return dict(direct=t, spillover=s, total=t + f.full * s)
