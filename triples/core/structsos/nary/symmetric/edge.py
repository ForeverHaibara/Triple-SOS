"""Coordinates of symmetric forms with a marked unordered pair.

Weights are invariant under S_2 x S_(n-2). The map W -> Sym[(a-b)**2 W]
can have a kernel. Mean contraction selects one representative.
"""
from collections import Counter
from functools import lru_cache
from math import factorial
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Tuple

from sympy import Add, Mul, prod
from sympy.utilities.iterables import multiset_permutations

from .basis import orbit_terms
from ..majorization import Parts
from ...bivariate import homogenize_pair_squares, pair_column
from ...univariate import adjacent_squares

if TYPE_CHECKING:
    from sympy import Expr
    from sympy.polys.domains import Domain
    from sympy.polys.rings import PolyElement

    from .....utils.expressions import Coeff


_Key = Tuple[int, int, int, Parts]


class EdgeWeight(Dict[_Key, Any]):
    """Store the polynomial weight of `(a-b)**2` for a fixed pair of variables.

    Each term is `(U**u * V**v * A**odd)` times a complement orbit average,
    where `U=(a-b)**2`, `V=a*b` and `A=a+b`.
    Keys are `(u, v, odd, tail)` with odd in {0, 1} and positive tail exponents
    sorted in descending order.
    """

    __slots__ = ('domain', 'nvars')

    def __init__(self, domain: "Domain", nvars: int, terms: Iterable[Tuple[_Key, Any]] = ()) -> None:
        super().__init__(terms)
        self.domain = domain
        self.nvars = nvars

    def copy(self) -> "EdgeWeight":
        return EdgeWeight(self.domain, self.nvars, self.items())

    def add_term(self, key: _Key, value: Any) -> None:
        previous = self.get(key)
        if previous is not None:
            value += previous
        if value:
            self[key] = value
        else:
            self.pop(key, None)

    def add_terms(self, terms: Iterable[Tuple[_Key, Any]]) -> None:
        for key, value in terms:
            self.add_term(key, value)

    def __iadd__(self, other: "EdgeWeight") -> "EdgeWeight":
        """Add an edge weight with the same domain and arity in place."""
        self.add_terms(other.items())
        return self

    def quo_ground(self, divisor: int) -> "EdgeWeight":
        denominator = self.domain.convert(divisor)
        return EdgeWeight(self.domain, self.nvars, ((key, value/denominator) for key, value in self.items()))

    def translation_derivative(self, divisor: int) -> "EdgeWeight":
        """Compute D/divisor using D(U)=0, D(V)=A and D(A)=2."""
        result = EdgeWeight(self.domain, self.nvars)
        denominator = self.domain.convert(divisor)
        for (u, v, odd, tail), value in self.items():
            scale = value/denominator
            if odd:
                result.add_term((u, v, 0, tail), (2+4*v)*scale)
            if v:
                result.add_term((u+odd, v-1, 1-odd, tail), v*scale)
            for index, power in enumerate(tail):
                powers = tail[:index] + (power-1,) + tail[index+1:]
                smaller = tuple(sorted((k for k in powers if k), reverse=True))
                result.add_term((u, v, odd, smaller), power*scale)
        return result

    def mul_mean(self) -> "EdgeWeight":
        """Multiply by the mean, placing the next factor in a marked or unmarked slot."""
        n = self.nvars
        result = EdgeWeight(self.domain, n)
        denominator = self.domain.convert(n)
        for (u, v, odd, tail), value in self.items():
            scale = value/denominator
            result.add_term((u+odd, v, 1-odd, tail), scale)
            if odd:
                result.add_term((u, v+1, 0, tail), 4*scale)
            for index, power in enumerate(tail):
                larger = tuple(sorted(tail[:index] + (power+1,) + tail[index+1:], reverse=True))
                result.add_term((u, v, odd, larger), scale)
            if len(tail) < n-2:
                result.add_term((u, v, odd, tail+(1,)), (n-2-len(tail))*scale)
        return result

    def representative(self, coeff: "Coeff") -> "Expr":
        """Use one monomial per complement orbit inside a full symmetric sum."""
        a, b, *other = coeff.gens
        groups: Dict[Tuple[int, int, int], List["Expr"]] = {}
        for (u, v, odd, tail), value in self.items():
            monomial = Mul(*(x**k for x, k in zip(other, tail)))
            groups.setdefault((u, v, odd), []).append(coeff.to_sympy(value)*monomial)
        return Add(*((a-b)**(2*u)*(a*b)**v*(a+b)**odd*Add(*terms)
                     for (u, v, odd), terms in groups.items()))

    def expand(self, coeff: "Coeff") -> "PolyElement":
        """Expand the marked polynomial, including each complement orbit average."""
        ring = coeff.ring
        a, b = ring.gens[:2]
        n_other = self.nvars-2
        permutations = factorial(n_other)
        groups: Dict[Tuple[int, int, int], Dict[Parts, Any]] = {}
        for (u, v, odd, tail), value in self.items():
            powers = tail + (0,)*(n_other-len(tail))
            stabilizer = prod(map(factorial, Counter(powers).values()))
            count = coeff.domain.convert(permutations//stabilizer)
            scale = value/count
            group = groups.setdefault((u, v, odd), {})
            group.update(((0, 0)+tuple(p), scale) for p in multiset_permutations(powers))
        return sum(((a-b)**(2*u)*(a*b)**v*(a+b)**odd*ring.from_dict(group)
                    for (u, v, odd), group in groups.items()), ring.zero)

    def prove_pairs(self, coeff: "Coeff") -> Optional["Expr"]:
        """Complete squares for each complement orbit before expanding it.

        Return a representative under the full symmetric sum with the
        marked factor (a-b)**2. Each row is already in pair coordinates.
        """
        if not self.domain.is_Field:
            return None
        rows: Dict[Tuple[int, Parts], Dict[int, Any]] = {}
        for (u, v, odd, tail), value in self.items():
            rows.setdefault((2*(u+v)+odd, tail), {})[u] = value

        a, b, *other = coeff.gens
        terms = []
        for (degree, tail), row in rows.items():
            values = [coeff.wrap(row.get(k, self.domain.zero)) for k in range(degree//2+1)]
            squares = adjacent_squares(values)
            if squares is None:
                return None
            weight = Mul(*(x**k for x, k in zip(other, tail)))
            terms.append(weight*homogenize_pair_squares(squares, degree, a, b, coeff.to_sympy))
        return Add(*terms)


@lru_cache(256)
def _pair_derivative_quotient(i: int, j: int) -> Tuple[Tuple[int, int, int, int], ...]:
    """Apply (d/da - d/db)/(a-b) = 4*d/dU - d/dV, with A = a+b fixed.

    A reflected pair contributes V**j times a single column of the
    bivariate transform. The central monomial occurs just once.
    """
    k, odd = divmod(i-j, 2)
    col = pair_column(k, bool(odd)) if i != j else [1]
    h = k+j
    result = []
    for u, value in enumerate(col):
        weight = -(h-u)*value
        if u < k:
            weight += 4*(u+1)*col[u+1]
        if weight:
            result.append((u, h-u-1, odd, weight))
    return tuple(result)


def edge_derivative_quotient(orbits: "Coeff") -> EdgeWeight:
    """Read Q=(F_a-F_b)/(a-b) in the pair basis with complement orbit weights."""
    n, domain = orbits.nvars, orbits.domain
    placements = domain.convert(n*(n-1))
    result = EdgeWeight(domain, n)
    for powers, value in orbit_terms(orbits):
        counts = Counter(powers)
        if len(powers) < n:
            counts[0] = n-len(powers)
        for i, count in counts.items():
            for j, other in counts.items():
                multiplicity = count*(other-(i == j))
                if i < j or i+j < 2 or not multiplicity:
                    continue
                rest = counts.copy()
                rest[i] -= 1
                rest[j] -= 1
                tail = tuple(k for k in sorted(rest, reverse=True) if k for _ in range(rest[k]))
                scale = value*multiplicity/placements
                result.add_terms(((u, v, odd, tail), scale*weight)
                                 for u, v, odd, weight in _pair_derivative_quotient(i, j))
    return result


def mean_weight_layers(orbits: "Coeff") -> Tuple[EdgeWeight, ...]:
    """Compute the integrated Taylor coefficients of the marked edge weight.

    Layer r is `D**r(Q)` divided by `degree*(degree-1)*...*(degree-r)`.
    Keep the factor mean**r outside the layer. Include layer zero even
    if the derivative vanishes, so integration preserves the domain and arity.
    """
    degree = orbits.total_degree()
    if degree < 2:
        raise ValueError("An edge weight requires degree at least two")
    current = edge_derivative_quotient(orbits).quo_ground(degree)
    layers = [current]
    for divisor in range(degree-1, 1, -1):
        current = current.translation_derivative(divisor)
        if not current:
            break
        layers.append(current)
    return tuple(layers)


def integrate_layers(layers: Sequence[EdgeWeight]) -> EdgeWeight:
    """Combine a nonempty sequence of Taylor layers with successive mean powers."""
    result = layers[-1]
    for layer in reversed(layers[:-1]):
        result = result.mul_mean()
        result += layer
    return result
