"""Optimization: solvers, M-steps of the hidden variables and the fitting loops."""

from fhmm.optimization.hidden import CategoricalMStep
from fhmm.optimization.learning import fit_em, fit_vi

__all__ = ["CategoricalMStep", "fit_em", "fit_vi"]
