"""Partition coordinates for symmetric polynomials in n variables.

Orbit coefficients refer to averages, so the sum of all coefficients
is the value at (1, ..., 1). Orbit keys have n slots in a Coeff and
omit trailing zeros in the sparse dictionaries used for basis changes.
"""
from collections import Counter
from functools import lru_cache, reduce
from itertools import combinations
from math import factorial
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, Optional, Sequence, Tuple

from sympy import prod
from sympy.utilities.iterables import partitions

if TYPE_CHECKING:
    from sympy.polys.rings import PolyElement, PolyRing

    from .....utils.expressions import Coeff


Parts = Tuple[int, ...]
Terms = Dict[Parts, Any]


def orbit_terms(orbits: "Coeff") -> Iterator[Tuple[Parts, Any]]:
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


def mean_power_counts(n: int, degree: int) -> Iterator[Tuple[Parts, int]]:
    """Count ordered draws for each orbit of (x_1 + ... + x_n)**degree."""
    n_factorial, degree_factorial = factorial(n), factorial(degree)
    for parts in partitions(degree, m=n):
        key = tuple(p for p in sorted(parts, reverse=True) for _ in range(parts[p]))
        orders = degree_factorial // prod(factorial(p)**count for p, count in parts.items())
        placements = n_factorial // (factorial(n-len(key))*prod(map(factorial, parts.values())))
        yield key+(0,)*(n-len(key)), orders*placements


def recover_moment_hook(orbits: "Coeff") -> Optional[Terms]:
    """Recognize pure hooks hidden by relations between moments when d > n.

    Divide orbit coefficients by those of mean**d. For a sum of
    c_k P_k mean**(d-k), these ratios must have the additive form

        b(parts) = sum(g(j) for j in parts),
        g(j) = sum(c_k n**(k-1) binom(j,k)/binom(d,k) for k >= 1).

    Splitting off a single unit recovers g up to its linear term.
    Check *every* orbit, including absent ones, before inverting the
    binomial transform. Skip sparse inputs to bound the table size.
    """
    n, d = orbits.nvars, orbits.total_degree()
    if d <= n or n < 3 or not orbits.domain.is_Field:
        return None
    zero = orbits.domain.zero
    ratios: Terms = {}
    scale = n**d
    for key, count in mean_power_counts(n, d):
        # Limit the dense table to twice the size of the input support.
        if len(ratios) >= 2*len(orbits.rep):
            return None
        ratios[key] = orbits.rep.get(key, zero)*scale/count

    def b(i: int, j: int, k: int) -> Any:
        return ratios[tuple(sorted((i, j, k), reverse=True))+(0,)*(n-3)]

    # First compute g(j)-j*g(1), then use g(d) = b(d,0,0).
    g = [zero, zero]
    for j in range(2, d+1):
        g.append(g[-1] + b(d-j, j, 0) - b(d-j, j-1, 1))
    slope = (b(d, 0, 0) - g[d])/d
    g = [v + j*slope for j, v in enumerate(g)]
    if any(sum(g[j] for j in key) != v for key, v in ratios.items()):
        return None

    # The kth forward difference at zero extracts the coefficient of
    # binom(j,k) in g(j).
    terms: Terms = {}
    binomial = 1
    for k in range(1, d+1):
        g = [right-left for left, right in zip(g, g[1:])]
        binomial = binomial*(d-k+1)//k
        if g[0]:
            terms[(k,)+(1,)*(d-k)] = g[0]*binomial/n**(k-1)
    return terms


def extract_common_parts(terms: Terms) -> Tuple[Parts, Terms]:
    """Remove the multiset intersection from all partitions, preserving dominance.

    A common part is a factor for independent draws and a fixed slot for
    distinct draws. The caller supplies the corresponding averaging rule.

    >>> extract_common_parts({(5, 2): 1, (4, 2, 1): -2, (3, 2, 1, 1): 1})
    ((2,), {(5,): 1, (4, 1): -2, (3, 1, 1): 1})
    """
    if len(terms) < 2:
        return (), terms
    parts = iter(terms)
    common = Counter(next(parts))
    for key in parts:
        common &= Counter(key)
        if not common:
            return (), terms

    def quotient(key: Parts) -> Parts:
        return tuple(sorted((Counter(key)-common).elements(), reverse=True))

    return tuple(common.elements()), {quotient(key): v for key, v in terms.items()}


def _distinct_draws(n: int) -> Callable[[Parts], Dict[Parts, int]]:
    """Return a memoized expansion of the sum over distinct indices in n slots.

    Append one unrestricted draw, then remove its collisions with earlier
    draws: I(tail, k) = n P_k I(tail) - sum_i I(tail + k e_i).
    """
    @lru_cache(None)
    def distinct(parts: Parts) -> Dict[Parts, int]:
        if not parts:
            return {(): 1}
        tail, k = parts[:-1], parts[-1]
        result = {key+(k,): n*v for key, v in distinct(tail).items()}
        for i, power in enumerate(tail):
            merged = tail[:i] + (power+k,) + tail[i+1:]
            for key, v in distinct(tuple(sorted(merged, reverse=True))).items():
                result[key] = result.get(key, 0) - v
        return result

    return distinct


def power_sum_coordinates(orbits: "Coeff") -> Dict[Parts, Any]:
    """Convert orbit averages to products of P_k = sum(x_i**k)/n.

    All cached coefficients are integers. No partitions longer than n
    occur, even if the degree exceeds n.

    For three variables the average of ab over distinct indices is
    (3*P_1**2 - P_2)/2.

    >>> from sympy import QQ
    >>> from sympy.abc import a, b, c
    >>> from triples.utils.expressions import Coeff
    >>> orbits = Coeff((a*b).as_poly(a, b, c, domain=QQ))
    >>> power_sum_coordinates(orbits) == {(1, 1): QQ(3, 2), (2,): QQ(-1, 2)}
    True
    """
    n = orbits.nvars

    distinct = _distinct_draws(n)
    counts = [1]
    result: Dict[Parts, Any] = {}
    for parts, value in orbit_terms(orbits):
        while len(counts) <= len(parts):
            counts.append(counts[-1]*(n+1-len(counts)))
        scale = value/counts[len(parts)]
        for key, v in distinct(parts).items():
            result[key] = result.get(key, orbits.domain.zero) + scale*v
    return {key: v for key, v in result.items() if v}


def power_sum_relations(n: int, degree: int) -> Iterator[Dict[Parts, int]]:
    """Yield vanishing distinct-index sums of length n+1 as products of P_k."""
    distinct = _distinct_draws(n)
    for counts in partitions(degree, m=n+1):
        if sum(counts.values()) == n+1:
            key = tuple(j for j in sorted(counts, reverse=True) for _ in range(counts[j]))
            yield distinct(key)


def weighted_coordinates(terms: Terms, budget: int = 50000) -> Optional[Terms]:
    """Expand products in mu = P_1 and C_j = mean(x**j * (x-mu)**2).

    Twice summing the second differences gives
    P_k = mu**k + sum((k-1-j)*mu**(k-2-j)*C_j for j in range(k-1)).
    A sorted tuple of j's records the C factors. Homogeneity determines
    the omitted power of mu. Bound the number of sparse product updates.
    """
    result: Terms = {}
    for parts, value in terms.items():
        row: Terms = {(): value}
        for k in parts:
            if k == 1:
                continue
            budget -= (k-1)*len(row)
            if budget < 0:
                return None
            expanded = row.copy()
            for key, v in row.items():
                for j in range(k-1):
                    index = tuple(sorted(key+(j,)))
                    expanded[index] = expanded.get(index, 0) + v*(k-1-j)
            row = expanded
        for key, v in row.items():
            result[key] = result.get(key, 0) + v
    return {p: v for p, v in result.items() if v}
