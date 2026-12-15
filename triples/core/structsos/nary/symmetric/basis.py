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

from ..majorization import project_partition_chain, unit_transfers
from ...bivariate import pair_coordinates
from ...univariate import adjacent_squares
from .....utils.expressions import SymmetricSum

if TYPE_CHECKING:
    from sympy import Expr

    from .coordinates import Parts, Terms
    from ..majorization import Projection
    from .....utils.expressions import Coeff


def permutation_average(seed: "Expr", xs: Sequence["Expr"]) -> "Expr":
    # Avoid enumerating permutations to canonicalize a large sum.
    return SymmetricSum(seed, xs, evaluate=False)/factorial(len(xs))


def _pair_candidates(coeff: "Coeff", terms: "Terms") -> Iterator[Tuple[int, "Parts"]]:
    """An interior negative term determines two distinct positive parts.

    This sparse search can miss chains whose negative entries arise
    only after projection. Bound repeated matching on dense supports.
    """
    seen = set()
    for u, v in terms.items():
        if not v or not coeff.prove_implicit(-v):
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
    coeff: "Coeff", terms: "Terms", budget: int = 100000,
) -> Optional[Tuple["Projection[Parts]", int, "Parts", List[Tuple[int, Any, Any]]]]:
    """Try two-part chains from the axis to balance, keeping the other parts fixed.

    The projected sum is the coefficient on the diagonal a = b. Keep it
    in the bivariate form, since even a positive constant may be needed to
    complete a square. Return (projection, m, tail, squares) on success,
    with squares in the format of adjacent_squares.

    >>> from sympy.abc import x
    >>> from triples.utils.expressions import Coeff
    >>> coeff = Coeff((x**4).as_poly(domain='QQ'))
    >>> terms = {(4,): 1, (3, 1): -4, (2, 2): 3}
    >>> (values, moves, positive), m, tail, squares = decompose_pairs(coeff, terms)
    >>> values == [1, -4, 3] and (m, tail, moves, positive) == (4, (), [], {})
    True
    >>> squares == [(2, 1, 0)]
    True

    For example, the moments of X+Y for two independent uniform draws
    satisfy M4*M2 >= M3**2. The second summand accounts for X=Y indices.

    :: gens = [a,b,c,d,e], sym = "sym", ineqs = [a,b,c,d,e]

    => (4s((a+b)4)+s((2a)4))(4s((a+b)2)+s((2a)2))-(4s((a+b)3)+s((2a)3))2
    """
    if not coeff.domain.is_Field:
        return None
    # Charge the dense bipartite graph and the quadratic bivariate transform.
    for m, tail in _pair_candidates(coeff, terms):
        length = m//2+1
        budget -= (length+len(terms))**2
        if budget < 0:
            break
        chain = [tuple(sorted(tail+(m,), reverse=True))]
        chain.extend(tuple(sorted(tail+(m-j, j), reverse=True)) for j in range(1, length))
        projection = project_partition_chain(coeff, terms.items(), chain)
        if projection is None:
            continue
        residual, _, _ = projection
        values = pair_coordinates(residual, bool(m%2))
        blocks = adjacent_squares([coeff.wrap(v) for v in values])
        if blocks is not None:
            return projection, m, tail, blocks
    return None


class ExchangeableBasis(ABC):
    """Interpret formal partitions as averages of monomials in exchangeable slots."""

    def __init__(self, coeff: "Coeff"):
        self.coeff = coeff
        self.xs = coeff.gens
        self._terms: Optional["Terms"] = None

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

    def _render_pair(
        self, m: int, tail: "Parts", blocks: Sequence[Tuple[int, Any, Any]], surplus: Any,
    ) -> "Expr":
        # Homogenize in (a-b)**2 and ab directly, including a*b == 0.
        a, b = self.xs[:2]
        terms = []
        for k, value, ratio in blocks:
            root = (a-b)**k
            if ratio:
                root *= a*b-self.coeff.to_sympy(ratio)*(a-b)**2
            power = m//2-k-2*bool(ratio)
            terms.append(self.coeff.to_sympy(value)*(a*b)**power*root**2)
        seed = self.weight(tail, 2)*(a+b)**(m%2)*Add(*terms)/2
        diagonal = self.coeff.to_sympy(surplus)*self.weight((m,)+tail, 0) if surplus else S.Zero
        return self.pair_average(seed, diagonal)

    def prove_pairs(self, budget: int = 100000) -> Optional["Expr"]:
        """Try G[j] indexed by (m-j, j, tail), from the axis to balance."""
        proof = decompose_pairs(self.coeff, self.terms, budget)
        if proof is None:
            return None
        (values, moves, positive), m, tail, blocks = proof
        base = self.render_dominance(unit_transfers(moves), positive)
        return base + self._render_pair(m, tail, blocks, sum(values, self.coeff.domain.zero))
