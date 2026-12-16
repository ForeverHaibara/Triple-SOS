"""Certificates shared by exchangeable draws, with or without replacement.

The basis determines the tail weight and how to average a marked pair.
Dominance transfers have zero diagonal. More general bivariate forms may
have a surviving diagonal, which must be included for independent draws.
"""
from abc import ABC, abstractmethod
from itertools import combinations
from math import factorial
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Sequence, Tuple

from sympy import Add, S

from ..majorization import project_partition_chain, project_partitions, unit_transfers
from ...bivariate import homogenize_pair_squares, pair_coordinates
from ...univariate import adjacent_squares
from .....utils.expressions import SymmetricSum

if TYPE_CHECKING:
    from sympy import Expr

    from .coordinates import Parts, Terms
    from ..majorization import HookDecomposition, HookSecondDifferences, Projection
    from .....utils.expressions import Coeff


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
) -> Optional[Tuple["Projection[Parts]", int, "Parts", List[Tuple[int, Any, Any]]]]:
    """Try two-part chains from the axis to balance, keeping the other parts fixed.

    The projected sum is the coefficient on the diagonal a = b. Keep it
    in the bivariate form, since even a positive constant may be needed to
    complete a square. Return (projection, m, tail, squares) on success,
    with squares in the format of adjacent_squares.

    Use comparable coefficients supporting exact division for the square
    completion. Python integer inputs are also accepted.

    >>> terms = {(4,): 1, (3, 1): -4, (2, 2): 3}
    >>> (values, moves, positive), m, tail, squares = decompose_pairs(terms)
    >>> values == [1, -4, 3] and (m, tail, moves, positive) == (4, (), [], {})
    True
    >>> squares == [(2, 1, 0)]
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
        blocks = adjacent_squares(values)
        if blocks is not None:
            return projection, m, tail, blocks
    return None


class ExchangeableBasis(ABC):
    """Interpret formal partitions as averages of monomials in exchangeable slots."""

    def __init__(self, coeff: "Coeff"):
        self.coeff = coeff
        self.xs = coeff.gens
        self._terms: Optional["Terms"] = None
        self.lifted_hook: Optional["HookDecomposition"] = None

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
    def positive(self, terms: "Terms") -> "Expr":
        """Average the positive summands."""

    @abstractmethod
    def pair_average(self, seed: "Expr", diagonal: "Expr") -> "Expr":
        """Average a two-slot seed, given its independent equal-index contribution."""

    def render_dominance(
        self, transfers: Dict[Tuple[int, int, "Parts"], Any], positive: "Terms",
    ) -> "Expr":
        """Average the positive summands and collect common pair squares."""
        result = self.positive(positive) if positive else S.Zero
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
    def needs_lifting(proof: "HookDecomposition") -> bool:
        """Whether to postpone this certificate in favor of the original degree."""
        return False

    @abstractmethod
    def render_hook_seconds(self, terms: "HookSecondDifferences") -> "Expr":
        """Certify the second differences in this sampling model."""

    def render_hook(self, proof: "HookDecomposition") -> "Expr":
        result = self.render_dominance(proof.transfers, proof.positive)
        if proof.second_differences:
            result += self.render_hook_seconds(proof.second_differences)
        return result

    def prove_signed_hook(self, coordinates: Sequence[Any]) -> Optional["Expr"]:
        """Optional stronger test when the discrete difference test fails."""
        return None

    def _prove_hook(
        self, terms: "Terms", degree: int, *, length: Optional[int] = None, allow_multipliers: bool = True,
    ) -> Optional["Expr"]:
        """Project once and reuse the dominance moves for either chain test."""
        ordered = ((p, self.coeff.wrap(v)) for p, v in terms.items())
        projection = project_partitions(ordered, degree, length=length)
        if projection is None:
            return None
        proof = projection.split()
        if proof is None:
            chain = self.prove_signed_hook(projection.coordinates)
            if chain is None:
                return None
            return self.render_hook(projection.base()) + chain
        if not allow_multipliers and self.needs_lifting(proof):
            self.lifted_hook = proof
            return None
        return self.render_hook(proof)

    def prove_pairs(self, budget: int = 100000) -> Optional["Expr"]:
        """Try G[j] indexed by (m-j, j, tail), from the axis to balance."""
        if not self.coeff.domain.is_Field:
            return None
        ordered = {p: self.coeff.wrap(v) for p, v in self.terms.items()}
        proof = decompose_pairs(ordered, budget)
        if proof is None:
            return None
        (values, moves, positive), m, tail, blocks = proof
        base = self.render_dominance(unit_transfers(moves), positive)
        a, b = self.xs[:2]
        pair = homogenize_pair_squares(blocks, m, a, b, self.coeff.to_sympy)
        seed = self.weight(tail, 2)*pair/2
        surplus = sum(values)
        diagonal = self.coeff.to_sympy(surplus)*self.weight((m,)+tail, 0) if surplus else S.Zero
        return base + self.pair_average(seed, diagonal)
