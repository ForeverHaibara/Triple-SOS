"""Monomial averages over distinct slots and their Schur certificates."""
from functools import lru_cache
from math import factorial
from typing import TYPE_CHECKING, Dict, Optional

from sympy import Add, Mul

from .basis import ExchangeableBasis, elementary as _elementary, orbit_terms, permutation_average
from ..majorization import extract_common_parts
from .....utils.expressions import SymmetricSum
from .....utils.monomials import generate_partitions

if TYPE_CHECKING:
    from sympy import Expr
    from sympy.polys.rings import PolyElement

    from ..majorization import Differences, Parts, Terms
    from .....utils.expressions import Coeff


class MonomialBasis(ExchangeableBasis):
    """Average over distinct indices, keeping unmarked slots in the same permutation."""

    @staticmethod
    def needs_lifting(degree: int, differences: "Differences") -> bool:
        return any(k == 2 and _schur_needs_lifting(degree-j-k, j) for k, j, _ in differences)

    def prove(self) -> Optional["Expr"]:
        """Try original-degree proofs and save a lifted Schur proof for later."""
        proof = self.prove_hook(allow_multipliers=False)
        return proof if proof is not None else self.prove_pairs()

    def prove_hook(self, *, allow_multipliers: bool = True) -> Optional["Expr"]:
        """Limit the chain to distinct slots, optionally deferring lifted Schur sums."""
        degree = self.coeff.total_degree()
        return self._prove_hook(self.terms, degree, length=min(degree, len(self.xs)),
                                allow_multipliers=allow_multipliers)

    def prove_conditional_hook(self) -> Optional["Expr"]:
        """Condition on the single common part k of all monomials.

        M_(k,tail) is the average of x_i**k times M_tail on the other
        n-1 variables. A Schur multiplier on those variables depends on
        i, so keep each local denominator inside its summand.
        """
        n = len(self.xs)
        if n < 4:
            return None
        common, terms = extract_common_parts(self.terms)
        if len(common) != 1:
            return None
        rep = {p + (0,)*(n-1-len(p)): v for p, v in terms.items()}
        reduced = MonomialBasis(self.coeff.from_dict(rep, self.xs[:-1]))
        proof = reduced.prove_hook()
        if proof is None:
            return None

        last = self.xs[-1]
        return Add(*(x**common[0]*proof.xreplace({x: last}) for x in self.xs))/n

    def coordinates(self) -> "Terms":
        return dict(orbit_terms(self.coeff))

    def weight(self, parts: "Parts", start: int) -> "Expr":
        return Mul(*(x**k for x, k in zip(self.xs[start:], parts)))

    def render_remainder(self, terms: "Terms") -> "Expr":
        seed = Add(*(self.coeff.to_sympy(v)*self.weight(p, 0) for p, v in terms.items()))
        return permutation_average(seed, self.xs)

    def pair_average(self, seed: "Expr", diagonal: "Expr") -> "Expr":
        return permutation_average(seed, self.xs)

    def render_differences(self, degree: int, differences: "Differences") -> "Expr":
        return _schur_sum(self.coeff, degree, differences)


def _schur_needs_lifting(m: int, j: int) -> bool:
    return m != 2 and (m != 1 or j == 0)


def _schur_sum(coeff: "Coeff", degree: int, differences: "Differences") -> "Expr":
    """Certify a positive combination of complement-weighted Schur sums using one variance.

    Each triple `(2, j, value)` weights an average over triples of slots `T`. Each
    summand is a ternary Schur form of exponent `m = degree-j-2` in the three slots of `T`,
    weighted by the elementary symmetric polynomial of degree `j` outside `T`.
    Transfer this weight to the complement of a single marked vertex `a`.
    The transfer difference uses two disjoint squared edges. Multiplying the
    marked-vertex sum by the variance gives squares with roots `(a-b)*(a-c)`
    and `(b-c)*sum(a-x for x outside T)`. The triple Vandermonde square is
    weighted by a second divided difference. For a power `m` this is the complete
    homogeneous polynomial of degree `m-2`. Expanding the elementary complement
    gives the three terms in `divided`. The middle term's monomial coefficients
    are their support sizes minus one.

    Examples
    --------
    :: gens = [a,b,c,d,e], sym = "sym", ineqs = [a,b,c,d,e]

    => s(a)s(a7)-2s(ab)s(a6)+s(abc)s(a5)

    => s(3a5b5-2a4b4c2)

    => s(a6-2a5b+a4bc+a2b2c2-a2b2cd)

    => 5(a4+b4+c4+d4+e4)3-(a3+b3+c3+d3+e3)4

    :: gens = [a,b,c,d], sym = "sym", ineqs = [a,b,c,d]

    => 16(a6+b6+c6+d6)-8(a5+b5+c5+d5)(a+b+c+d)+(a4+b4+c4+d4)(a+b+c+d)2+(2-sqrt(3))(4(a3+b3+c3+d3)2-(a2+b2+c2+d2)3)

    :: gens = [a,b,c,d,e,f], sym = "sym", ineqs = [a,b,c,d,e,f]

    => 3125(a6+b6+c6+d6+e6+f6-6abcdef)-(a+b+c+d+e+f)6+46656abcdef
    """
    n = coeff.nvars
    N = n-1
    ring = coeff.ring
    xs = ring.gens
    a, b, c = xs[:3]

    @lru_cache(None)
    def elementary(start: int, j: int) -> "PolyElement":
        return _elementary(ring, xs[start:], j)

    @lru_cache(None)
    def complete(size: int, m: int) -> "PolyElement":
        if m < 0:
            return ring.zero
        padding = (0,)*(n-size)
        powers = generate_partitions(size, m, equal=True)
        return ring.from_dict(dict.fromkeys((p+padding for p in powers), coeff.domain.one))

    native: Dict["PolyElement", "PolyElement"] = {}
    lifted: Dict["PolyElement", "PolyElement"] = {}
    def add(
        table: Dict["PolyElement", "PolyElement"],
        root: "PolyElement",
        weight: "PolyElement",
        stabilizer: int,
    ) -> None:
        if weight:
            table[root] = table.get(root, coeff.ring.zero) + weight.quo_ground(stabilizer)

    for order, j, value in differences:
        if order != 2:
            raise ValueError("Schur sums require second differences")
        m = degree-j-2
        scale = coeff.unwrap(value)*(2*factorial(j)*factorial(n-3-j))/factorial(n)
        outside = elementary(3, j)
        if not _schur_needs_lifting(m, j):
            if m == 1:
                # Sum the four-variable identity over the fourth slot.
                add(native, a-b, a*b*elementary(2, j-1).mul_ground(scale*(n-j-1)*(n-j-2)),
                    4*j*factorial(n-2))
                add(native, (a-b)*(c-xs[3]), elementary(4, j-1).mul_ground(scale), 8*j*factorial(n-4))
            else:
                add(native, (a-b)*(a+b-c), outside.mul_ground(scale), 4*factorial(n-3))
            continue
        # Transfer the complement weight to the single marked vertex a.
        # The transfer error is a positive block on two disjoint edges.
        den = N*(N-1)
        single = scale*(N-j)*(N-j-1)/den
        weight = a**m*elementary(1, j).mul_ground(single)
        add(lifted, (a-b)*(a-c), N*weight, 2*factorial(n-3))
        add(lifted, (b-c)*sum((a-x for x in xs[3:]), ring.zero), weight, 4*factorial(n-3))
        divided = outside*complete(3, m-2)
        if j:
            middle = (a+b+c)*complete(3, m-2)-complete(3, m-1)
            divided += elementary(3, j-1)*middle + elementary(3, j-2)*a*b*c*complete(3, m-3)
            edge = ((2*N-j-1)*elementary(4, j-1)*complete(2, m-1)
                    + (N-j-1)*elementary(4, j-2)*a*b*complete(2, m-2))
            add(native, (a-b)*(c-xs[3]), edge.mul_ground(scale), 8*den*factorial(n-4))
        add(lifted, (a-b)*(a-c)*(b-c), divided.mul_ground(N*single), 6*factorial(n-3))

    def render(table: Dict["PolyElement", "PolyElement"]) -> "Expr":
        return Add(*(SymmetricSum(weight.as_expr()*root.as_expr().factor()**2, coeff.gens, evaluate=False)
                     for root, weight in table.items()))

    result = render(native)
    if lifted:
        variance_sum = SymmetricSum((coeff.gens[0]-coeff.gens[1])**2, coeff.gens, evaluate=False)
        result += 2*factorial(n-2)*render(lifted)/variance_sum
    return result
