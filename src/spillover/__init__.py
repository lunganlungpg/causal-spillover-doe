"""Designs for experiments in which plots influence their neighbours."""

from .guarded import guarded_layout, guarded_precision
from .model import (
    Field,
    bias_if_ignored,
    covariance,
    design_matrix,
    estimate,
    information,
    pair_variance,
    precision,
)
from .search import anneal, objective, random_layout, self_neighbours

__all__ = [
    "Field",
    "anneal",
    "bias_if_ignored",
    "covariance",
    "design_matrix",
    "estimate",
    "guarded_layout",
    "guarded_precision",
    "information",
    "objective",
    "pair_variance",
    "precision",
    "random_layout",
    "self_neighbours",
]
__version__ = "0.1.0"
