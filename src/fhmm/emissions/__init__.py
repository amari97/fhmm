"""Emissions: the observation models, and the variables holding their parameters."""

from fhmm.emissions.base import BaseEmission
from fhmm.emissions.binary import BinaryEmission
from fhmm.emissions.gaussian import GaussianEmission
from fhmm.emissions.variables import (
    AdditiveMean,
    MultivariateNormal,
    ParametricBernoulli,
)

__all__ = [
    "AdditiveMean",
    "BaseEmission",
    "BinaryEmission",
    "GaussianEmission",
    "MultivariateNormal",
    "ParametricBernoulli",
]
