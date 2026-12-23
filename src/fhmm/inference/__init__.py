"""Inference of the hidden states: forward-backward recursions and their posterior."""

from fhmm.inference.forward_backward import Sequences
from fhmm.inference.latent import LatentPosterior

__all__ = ["LatentPosterior", "Sequences"]
