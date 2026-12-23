"""Factorial hidden Markov models with fast custom fitting.

The models are `FHMM` (with time dependence) and `FMM` (independent rows). Build them
from the emissions of `fhmm.emissions`, the parametrizations of `fhmm.parametrizations`
and the distributions of `fhmm.distributions`; the other public modules are
`penalties`, `convergence`, `time_sampling`, `subsampling`, `prediction`, `tracking`
and `plotting`.
"""

from importlib.metadata import version

from fhmm.mixture import FMM
from fhmm.model import FHMM

__version__ = version("fhmm")
__all__ = ["FHMM", "FMM", "__version__"]
