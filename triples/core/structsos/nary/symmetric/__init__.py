"""Structural certificates for permutation averages and products of moments."""
from .moment import prove_moments
from .monomial import MonomialBasis

__all__ = ['MonomialBasis', 'prove_moments']
