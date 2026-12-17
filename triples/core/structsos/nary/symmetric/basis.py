"""Certificates shared by exchangeable draws, with or without replacement.

The basis determines the tail weight and how to average a marked pair.
Dominance transfers have zero diagonal. More general bivariate forms may
have a surviving diagonal, which must be included for independent draws.
"""
from abc import ABC, abstractmethod
from functools import reduce
from itertools import combinations
from math import factorial
from typing import TYPE_CHECKING, Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from sympy import Add, S, prod
from sympy.utilities.iterables import partitions

from ..majorization import (
    difference_coordinates, project_hook, project_partition_chain, split_differences, unit_transfers,
)
from ...bivariate import homogenize_pair_squares, pair_coordinates
from ...univariate import adjacent_squares
from .....utils.expressions import SymmetricSum

if TYPE_CHECKING:
    from sympy import Expr
    from sympy.polys.rings import PolyElement, PolyRing

    from ..majorization import Differences, Move, Parts, Projection, Terms, Transfers
    from ...univariate import AdjacentSquares
    from .....utils.expressions import Coeff


def orbit_terms(orbits: "Coeff") -> Iterator[Tuple["Parts", Any]]:
    """Yield orbit exponents restricted to the slots with positive powers."""
    for powers, value in orbits.items():
        if powers and powers[-1] == 0:
            powers = powers[:powers.index(0)]
        yield powers, value


def orbit_coeffs(coeff: "Coeff") -> "Coeff":
    """Store each permutation average's coefficient under its sorted exponents.

    The exponent tuples keep one slot per generator. The resulting `Coeff`
    records a coefficient vector in the orbit basis. For nonsymmetric
    input this represents its permutation average.
    """
    result = coeff.ring.zero
    zero = coeff.domain.zero
    for powers, value in coeff.items():
        key = tuple(sorted(powers, reverse=True))
        result[key] = result.get(key, zero) + value
    result.strip_zero()
    return coeff.from_rep(result)


def elementary(ring: "PolyRing", monomials: Sequence["PolyElement"], degree: int) -> "PolyElement":
    """Build the elementary symmetric polynomial of the given unit monomials.

    >>> from sympy.polys.rings import ring
    >>> R, a, b, c, d = ring("a,b,c,d", "QQ")
    >>> elementary(R, (a, c, d), 2)
    a*c + a*d + c*d
    >>> elementary(R, (a*b, c*d), 2)
    a*b*c*d
    >>> elementary(R, (), 0) == R.one and elementary(R, (), 1) == R.zero
    True
    """
    if not 0 <= degree <= len(monomials):
        return ring.zero
    if degree == 0:
        return ring.one
    one = ring.domain.one
    terms: Dict[Parts, Any] = {}
    for subset in combinations((next(iter(monomial)) for monomial in monomials), degree):
        powers = reduce(ring.monomial_mul, subset)
        terms[powers] = terms.get(powers, ring.domain.zero) + one
    return ring.from_dict(terms)


def mean_power_counts(n: int, degree: int) -> Iterator[Tuple["Parts", int]]:
    """Count ordered draws for each orbit of (x_1 + ... + x_n)**degree."""
    n_factorial, degree_factorial = factorial(n), factorial(degree)
    for parts in partitions(degree, m=n):
        key = tuple(p for p in sorted(parts, reverse=True) for _ in range(parts[p]))
        orders = degree_factorial // prod(factorial(p)**count for p, count in parts.items())
        placements = n_factorial // (factorial(n-len(key))*prod(map(factorial, parts.values())))
        yield key+(0,)*(n-len(key)), orders*placements


def permutation_average(seed: "Expr", xs: Sequence["Expr"]) -> "Expr":
    # Avoid enumerating permutations to canonicalize a large sum.
    return SymmetricSum(seed, xs, evaluate=False)/factorial(len(xs))


def _pair_candidates(terms: "Terms") -> Iterator[Tuple[int, "Parts"]]:
    """An interior negative term determines two distinct positive parts.

    This sparse search can miss chains whose negative entries arise
    only after projection. Bound repeated matching on dense supports.
    """
    seen = set()
    for u, v in terms.items():
        if not v or not (-v >= 0):
            continue
        for i, j in combinations(range(len(u)), 2):
            m = u[i]+u[j]
            if m < 4 or u[i] == u[j]:
                continue
            tail = u[:i]+u[i+1:j]+u[j+1:]
            if (m, tail) not in seen:
                seen.add((m, tail))
                yield m, tail


def decompose_pairs(
    terms: "Terms", budget: int = 100000,
) -> Optional[Tuple["Projection[Parts]", int, "Parts", "AdjacentSquares"]]:
    """Try two-part chains from the axis to balance, keeping the other parts fixed.

    The projected sum is the coefficient on the diagonal a = b. Keep it
    in the bivariate form, since even a positive constant may be needed to
    complete a square. Return (projection, m, tail, squares) on success,
    with squares in the format of adjacent_squares.

    Use comparable coefficients supporting exact division for the square
    completion. Python integer inputs are also accepted.

    >>> terms = {(4,): 1, (3, 1): -4, (2, 2): 3}
    >>> (values, moves, remainder), m, tail, squares = decompose_pairs(terms)
    >>> values == [1, -4, 3] and (m, tail, moves, remainder) == (4, (), [], {})
    True
    >>> squares == (0, [(2, 1, 0)])
    True

    For example, the moments of X+Y for two independent uniform draws
    satisfy M4*M2 >= M3**2. The second summand accounts for X=Y indices.

    :: gens = [a,b,c,d,e], sym = "sym", ineqs = [a,b,c,d,e]

    => (4s((a+b)4)+s((2a)4))(4s((a+b)2)+s((2a)2))-(4s((a+b)3)+s((2a)3))2
    """
    # Charge the dense bipartite graph and the quadratic bivariate transform.
    for m, tail in _pair_candidates(terms):
        length = m//2+1
        budget -= (length+len(terms))**2
        if budget < 0:
            break
        chain = [tuple(sorted(tail+(m,), reverse=True))]
        chain.extend(tuple(sorted(tail+(m-j, j), reverse=True)) for j in range(1, length))
        projection = project_partition_chain(terms.items(), chain)
        if projection is None:
            continue
        residual, _, _ = projection
        values = pair_coordinates(residual, bool(m%2))
        squares = adjacent_squares(values)
        if squares is not None:
            return projection, m, tail, squares
    return None


class ExchangeableBasis(ABC):
    """Interpret formal partitions as averages of monomials in exchangeable slots."""

    def __init__(self, coeff: "Coeff"):
        self.coeff = coeff
        self.xs = coeff.gens
        self._terms: Optional["Terms"] = None
        self.lifted_hook: Optional[Tuple[int, "Differences", List["Move"], "Terms"]] = None

    @property
    def terms(self) -> "Terms":
        """Compute the standard coordinates once, only for a search in this basis."""
        if self._terms is None:
            self._terms = self.coordinates()
        return self._terms

    @abstractmethod
    def coordinates(self) -> "Terms":
        """Express the input orbit averages in this basis."""

    @abstractmethod
    def weight(self, parts: "Parts", start: int) -> "Expr":
        """Weight of the remaining exponents following start marked slots."""

    @abstractmethod
    def render_remainder(self, terms: "Terms") -> "Expr":
        """Average the unmatched terms."""

    @abstractmethod
    def pair_average(self, seed: "Expr", diagonal: "Expr") -> "Expr":
        """Average a two-slot seed and its value on equal indices.

        Both seeds already include the tail. Keeping the diagonal separate
        avoids substituting into symmetric factors such as the mean.
        """

    def render_dominance(
        self, transfers: "Transfers", remainder: "Terms",
    ) -> "Expr":
        """Average the remainder and collect pair squares from the transfers."""
        result = self.render_remainder(remainder) if remainder else S.Zero
        if transfers:
            a, b = self.xs[:2]
            pairs = []
            for (i, j, tail), value in transfers.items():
                m = i-j-2
                quotient = Add(*(a**k*b**(m-k) for k in range(m+1)))
                pairs.append(self.coeff.to_sympy(value)*self.weight(tail, 2)*(a*b)**j*quotient)
            result += self.pair_average((a-b)**2*Add(*pairs)/2, S.Zero)
        return result

    @staticmethod
    def needs_lifting(degree: int, differences: "Differences") -> bool:
        """Whether to postpone this certificate in favor of the original degree."""
        return False

    @abstractmethod
    def render_differences(self, degree: int, differences: "Differences") -> "Expr":
        """Certify hook differences of order at least two in this sampling model."""

    def render_hook(
        self, degree: int, differences: "Differences",
        moves: Iterable["Move"] = (), remainder: Optional["Terms"] = None,
    ) -> "Expr":
        """Merge orders zero and one with the off-chain terms at rendering time."""
        transfers = unit_transfers(moves)
        rest = dict(remainder) if remainder else {}
        higher = []
        for order, j, value in differences:
            if order == 0:
                hook = (degree-j,) + (1,)*j
                rest[hook] = rest.get(hook, 0) + value
            elif order == 1:
                key = (degree-j, 0, (1,)*j)
                transfers[key] = transfers.get(key, 0) + value
            else:
                higher.append((order, j, value))
        result = self.render_dominance(transfers, rest)
        if higher:
            result += self.render_differences(degree, higher)
        return result

    def prove_signed_hook(self, coordinates: Sequence[Any]) -> Optional["Expr"]:
        """Try a stronger test on the second differences and final first difference."""
        return None

    def _prove_hook(
        self, terms: "Terms", degree: int, *, length: Optional[int] = None, allow_multipliers: bool = True,
    ) -> Optional["Expr"]:
        """Project once, then test the chain by convexity or a stronger criterion."""
        ordered = ((p, self.coeff.wrap(v)) for p, v in terms.items())
        projection = project_hook(ordered, degree, length=length)
        if projection is None:
            return None
        values, moves, remainder = projection
        coordinates = difference_coordinates(values, 2)
        differences = split_differences(coordinates, 2)
        if differences is None:
            surplus = coordinates.pop()
            if not (surplus >= 0) or not coordinates:
                return None
            chain = self.prove_signed_hook(coordinates)
            if chain is None:
                return None
            differences = [(0, len(coordinates), surplus)] if surplus else []
            return self.render_hook(degree, differences, moves, remainder) + chain
        if not allow_multipliers and self.needs_lifting(degree, differences):
            self.lifted_hook = degree, differences, moves, remainder
            return None
        return self.render_hook(degree, differences, moves, remainder)

    def prove_pairs(self, budget: int = 100000) -> Optional["Expr"]:
        """Try G[j] indexed by (m-j, j, tail), from the axis to balance."""
        if not self.coeff.domain.is_Field:
            return None
        ordered = {p: self.coeff.wrap(v) for p, v in self.terms.items()}
        proof = decompose_pairs(ordered, budget)
        if proof is None:
            return None
        (values, moves, remainder), m, tail, squares = proof
        base = self.render_dominance(unit_transfers(moves), remainder)
        a, b = self.xs[:2]
        pair = homogenize_pair_squares(squares, m, a, b, self.coeff.to_sympy)
        weight = self.weight(tail, 2)
        seed = weight*pair/2
        surplus = sum(values)
        diagonal = self.coeff.to_sympy(surplus)*weight*a**m if surplus else S.Zero
        return base + self.pair_average(seed, diagonal)
