"""Products of normalized power sums, their hook and weighted moment certificates."""
from collections import Counter
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Sequence, Tuple, cast

from sympy import Add, Integer, Mul, Poly, S

from .basis import ExchangeableBasis, permutation_average
from .coordinates import (
    factor_moments, power_sum_coordinates, power_sum_relations,
    recover_moment_hook, weighted_coordinates,
)
from ..majorization import project_partitions
from ...bivariate import homogenize_sos
from ...univariate import IntervalProof, adjacent_squares, prove_univariate

if TYPE_CHECKING:
    from sympy import Expr

    from .coordinates import Parts, Terms
    from ..majorization import HookSecondDifferences
    from .....utils.expressions import Coeff


def _interval_squares(poly: Poly, degree: int, xs: Sequence["Expr"]) -> Optional["Expr"]:
    """Homogenize an interval proof at x / mean(xs), without division.

    The interval generators z and n-z lift to x and the sum of all other
    variables. The requested degree can exceed deg(poly) when leading
    hook coefficients vanish.
    """
    n = len(xs)
    x = xs[0]
    mean = Add(*xs)/n
    if poly.eval(0) < 0 or poly.eval(1) < 0 or poly.eval(n) < 0:
        return None
    interval = (S.Zero, Integer(n))
    proof = cast(Optional[IntervalProof], prove_univariate(poly, interval, return_type='list'))
    if proof is None:
        return None

    # Lift the interval generators separately so the sign of n*mean-x
    # is visible without any cancellation.
    z = poly.gen
    rest = Add(*xs[1:])
    weights = {S.One: (S.One, 0), z: (x, 1), n-z: (rest, 1), z*(n-z): (x*rest, 2)}
    terms = []
    for multiplier, squares in proof:
        weight, order = weights[multiplier]
        terms.append(weight*homogenize_sos(squares, degree-order, x, mean))
    return Add(*terms)


def prove_moment_hook(coeff: "Coeff", coordinates: Sequence[Any]) -> Optional["Expr"]:
    """Return a seed whose permutation average equals the signed hook chain.

    Write P_k = mean(x**k), m = P_1, H_s = P_(d-s+1)*m**(s-1).
    For z = x/m, C_s = H_s - 2H_(s+1) + H_(s+2) is the average of
    m**d * (z-1)**2 * z**(d-s-1). The last difference D_(d-1) is
    the same formula with exponent zero, since mean(z) = 1.

    Thus the two prefix sums from the dominance projection are exactly
    the descending coefficients of a polynomial q. Its nonnegativity on
    [0,n] suffices even when some coefficients are negative. The lifted
    identity also holds at m = 0 by polynomial continuation.

    Examples
    --------
    :: gens = [a,b,c,d,e], sym = "sym", ineqs = [a,b,c,d,e]

    => s((b+c+d+e)(4a-b-c-d-e)2(3a-2b-2c-2d-2e)2)

    :: gens = [a,b,c,d,e,f], sym = "sym", ineqs = [a,b,c,d,e,f]

    => s(a(b+c+d+e+f)(5a-b-c-d-e-f)2(4a-2b-2c-2d-2e-2f)2)
    """
    if not (coeff.is_rational or coeff.domain.is_Algebraic or coeff.domain.is_RR):
        return None
    xs = coeff.gens
    q = Poly.from_list(list(coordinates), xs[0], domain=coeff.domain)
    weight = _interval_squares(q, len(coordinates)-1, xs)
    if weight is None:
        return None
    return (xs[0] - Add(*xs)/len(xs))**2 * weight


def _sparser_moments(terms: "Terms", n: int, d: int) -> Iterator["Terms"]:
    """Try one vanishing distinct sum of length n+1 at a time.

    The short coordinates can hide long products like (P_2 - P_1**2)**3
    in five variables. For each relation, choose a multiple
    that cancels the most terms. Require a strict net support reduction.
    """
    # Only a few extra parts beyond the first n+1 ones. Bound the size
    # of the collision expansion as well as the number of relations.
    if not n < d <= min(12, n+4):
        return
    for relation in power_sum_relations(n, d):
        ratios = Counter(-terms[p]/a for p, a in relation.items() if p in terms)
        if not ratios:
            continue
        ratio, cancelled = ratios.most_common(1)[0]
        if cancelled <= len(relation.keys()-terms.keys()):
            continue
        result = terms.copy()
        for p, a in relation.items():
            result[p] = result.get(p, 0) + ratio*a
        yield {p: v for p, v in result.items() if v}


def _weighted_squares(
    coeff: "Coeff", row: "Terms", pos: int,
) -> Optional[List[Tuple["Parts", Tuple[int, Any, Any]]]]:
    """Vary one index per product, keeping all other factors fixed."""
    groups: Dict[Parts, Dict[int, Any]] = {}
    for key, v in row.items():
        tail = key[:pos]+key[pos+1:]
        groups.setdefault(tail, {})[key[pos]] = v
    result: List[Tuple[Parts, Tuple[int, Any, Any]]] = []
    for tail, weights in groups.items():
        blocks = adjacent_squares([coeff.wrap(weights.get(i, coeff.domain.zero)) for i in range(max(weights)+1)])
        if blocks is None:
            return None
        result.extend((tail, block) for block in blocks)
    return result


class MomentBasis(ExchangeableBasis):
    """Independent draws, including coincident indices in a marked pair."""

    def __init__(self, orbits: "Coeff"):
        super().__init__(orbits)
        self._powers: Dict[int, "Expr"] = {}

    def prove(self) -> Optional["Expr"]:
        """Try hook, weighted moment and two-part certificates in that order."""
        for prove in (self.prove_hook, self.prove_weighted, self.prove_pairs):
            result = prove()
            if result is not None:
                return result
        return None

    def coordinates(self) -> "Terms":
        return power_sum_coordinates(self.coeff)

    def power(self, k: int) -> "Expr":
        if k not in self._powers:
            self._powers[k] = Add(*(x**k for x in self.xs))/len(self.xs)
        return self._powers[k]

    def weight(self, parts: "Parts", start: int) -> "Expr":
        return Mul(*(self.power(k) for k in parts))

    def positive(self, terms: "Terms") -> "Expr":
        return Add(*(self.coeff.to_sympy(v)*self.weight(p, 0) for p, v in terms.items()))

    def pair_average(self, seed: "Expr", diagonal: "Expr") -> "Expr":
        n = len(self.xs)
        return ((n-1)*permutation_average(seed, self.xs)+diagonal)/n

    def render_hook_seconds(self, terms: "HookSecondDifferences") -> "Expr":
        x, mu = self.xs[0], self.power(1)
        weight = Add(*(self.coeff.to_sympy(v)*x**m*mu**j for m, j, v in terms))
        return permutation_average((x-mu)**2*weight, self.xs)

    def _prove_hook(self, terms: "Terms") -> Optional["Expr"]:
        common, terms = factor_moments(terms)
        degree = self.coeff.total_degree() - sum(common)
        projection = project_partitions(self.coeff, terms.items(), degree)
        if projection is None:
            return None
        proof = projection.split(self.coeff)
        chain: "Expr" = S.Zero
        if proof is None:
            seed = prove_moment_hook(self.coeff, projection.coordinates)
            if seed is None:
                return None
            chain = permutation_average(seed, self.xs)
            proof = projection.base()
        if proof.second_differences:
            chain += self.render_hook_seconds(proof.second_differences)
        base = self.render_dominance(proof.transfers, proof.positive)
        return self.weight(common, 0) * (chain + base)

    def prove_hook(self) -> Optional["Expr"]:
        """Try length-limited coordinates, then recover a hidden pure hook."""
        proof = self._prove_hook(self.terms)
        if proof is not None or all(len(p) == 1 or p[1] == 1 for p in self.terms):
            return proof
        hooks = recover_moment_hook(self.coeff)
        return self._prove_hook(hooks) if hooks else None

    def prove_weighted(self) -> Optional["Expr"]:
        """Try the standard moment representation, then sparse finite-n alternatives."""
        if not self.coeff.domain.is_Field:
            return None
        proof = self._prove_weighted(self.terms)
        if proof is not None:
            return proof
        for terms in _sparser_moments(self.terms, len(self.xs), self.coeff.total_degree()):
            proof = self._prove_weighted(terms)
            if proof is not None:
                return proof
        return None

    def _prove_weighted(self, terms: "Terms") -> Optional["Expr"]:
        """Certify products of weighted moments, grouping by number of factors.

        For each group try freeing one sorted position. A block with
        coefficients of z**j*(1-r*z)**2 lifts at z=x/mu without division.
        """
        table = weighted_coordinates(terms)
        if table is None:
            return None
        constant = table.pop((), self.coeff.domain.zero)
        if not self.coeff.prove_implicit(constant):
            return None
        rows: Dict[int, Terms] = {}
        for p, v in table.items():
            rows.setdefault(len(p), {})[p] = v

        blocks = []
        for rank, row in rows.items():
            for pos in reversed(range(rank)):
                partial = _weighted_squares(self.coeff, row, pos)
                if partial is not None:
                    blocks.extend(partial)
                    break
            else:
                return None

        # Render only after every group has a proof.
        x, mu = self.xs[0], self.power(1)
        d = self.coeff.total_degree()

        @lru_cache(None)
        def moment(j: int, ratio: Any = 0) -> "Expr":
            root = x-mu
            if ratio:
                root *= mu-self.coeff.to_sympy(ratio)*x
            return permutation_average(x**j*root**2, self.xs)

        result = self.coeff.to_sympy(constant)*mu**d
        for tail, (j, w, ratio) in blocks:
            power = d-2*(1+len(tail))-sum(tail)-j-2*bool(ratio)
            weight = Mul(*(moment(k) for k in tail))
            result += self.coeff.to_sympy(w)*mu**power*weight*moment(j, ratio)
        return result

