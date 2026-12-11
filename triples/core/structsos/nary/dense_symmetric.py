"""Vandermonde reduction on equal-variable subspaces of symmetric forms."""
from collections import Counter
from functools import lru_cache, partial, reduce
from itertools import accumulate, chain, combinations, product
from math import factorial, gcd
from typing import (
    TYPE_CHECKING, Any, Callable, Dict, Iterable, Iterator, List,
    Mapping, NamedTuple, Optional, Sequence, Tuple, TypeVar
)
from sympy import Add, Mul, ZZ, prod
from sympy.utilities.iterables import multiset_permutations, partitions

from ..utils import structsos_reorder_symmetry
from ....utils.expressions import SymmetricSum
from ....utils.expressions.coeff import PartialOrder, PartialOrderElement
from ....utils.monomials import generate_partitions

if TYPE_CHECKING:
    from sympy import Expr
    from sympy.polys.domains import Domain
    from sympy.polys.rings import PolyElement, PolyRing

    from ....utils.expressions import Coeff


_Exponents = Tuple[int, ...]
_T = TypeVar("_T")
_Variable = TypeVar("_Variable", "PolyElement", "Expr")
_LiftTerms = List[Tuple["PolyElement", "PolyElement"]]
# A key (i, j, tail) describes the transfer (i, j) -> (i-1, j+1).
_HookTransfers = Dict[Tuple[int, int, _Exponents], Any]
_EdgeWeightKey = Tuple[int, int, int, _Exponents]
_SchurTerms = List[Tuple[int, int, Any]]
_Column = Tuple["PolyElement", ...]
_ColumnTerm = Tuple["PolyElement", "PolyElement"]


class _Face(NamedTuple):
    shape: Tuple[int, ...]
    restriction: "PolyElement"

    def quotient(self) -> Optional["PolyElement"]:
        """Divide by the trace of the squared column Vandermondes."""
        ring = self.restriction.ring
        rows = ring.gens
        divisor = prod(((rows[i]-rows[j])**(2*self.shape[j])
                        for i, j in combinations(range(len(rows)), 2)), ring.one)
        quotient, remainder = self.restriction.div(divisor)
        return quotient if not remainder else None


class _FaceLift(NamedTuple):
    block: "Coeff"
    render: Callable[[], "Expr"]


class _ColumnLayout:
    """Columns grouped by height, in filling order within each height."""

    __slots__ = ("_by_height",)

    def __init__(self, columns: Sequence[_Column]) -> None:
        by_height: Dict[int, List[_Column]] = {}
        for column in columns:
            by_height.setdefault(len(column), []).append(column)
        self._by_height = {height: tuple(group) for height, group in by_height.items()}

    @property
    def heights(self) -> Tuple[int, ...]:
        return tuple(sorted(self._by_height))

    @property
    def columns(self) -> Tuple[_Column, ...]:
        return tuple(column for height in reversed(self.heights) for column in self._by_height[height])

    def columns_at(self, height: int) -> Tuple[_Column, ...]:
        return self._by_height.get(height, ())

    @property
    def singletons(self) -> Tuple["PolyElement", ...]:
        return tuple(column[0] for column in self.columns_at(1))

    @property
    def row_groups(self) -> Tuple[Tuple[int, int], ...]:
        """Return half-open ranges of rows of equal length, from the top down."""
        heights = self.heights
        return tuple(zip((0,)+heights[:-1], heights))

    @property
    def row_order(self) -> _Exponents:
        return tuple(i for start, stop in reversed(self.row_groups) for i in range(start, stop))


def _vandermonde(xs: Sequence[_Variable], shape: Optional[Sequence[int]] = None) -> _Variable:
    """Return the Vandermonde product, one factor per pair in each column.

    Without a shape, use a single column containing all variables.

    >>> from sympy.abc import a, b, c, d, e
    >>> _vandermonde((a, b, c, d, e), (3, 2)) == (a-b)*(c-d)
    True
    """
    columns: Iterable[Sequence[_Variable]] = (xs,) if shape is None else _columns(xs, shape)
    return prod((a - b for column in columns for a, b in combinations(column, 2)), xs[0]**0)


def _elementary(ring: "PolyRing", monomials: Sequence["PolyElement"], degree: int) -> "PolyElement":
    """Build the elementary symmetric polynomial of the given unit monomials.

    >>> from sympy.polys.rings import ring
    >>> R, a, b, c, d = ring("a,b,c,d", "QQ")
    >>> _elementary(R, (a, c, d), 2)
    a*c + a*d + c*d
    >>> _elementary(R, (a*b, c*d), 2)
    a*b*c*d
    >>> _elementary(R, (), 0) == R.one and _elementary(R, (), 1) == R.zero
    True
    """
    if not 0 <= degree <= len(monomials):
        return ring.zero
    if degree == 0:
        return ring.one
    one = ring.domain.one
    terms: Dict[_Exponents, Any] = {}
    for subset in combinations((next(iter(monomial)) for monomial in monomials), degree):
        powers = reduce(ring.monomial_mul, subset)
        terms[powers] = terms.get(powers, ring.domain.zero) + one
    return ring.from_dict(terms)


def _nonnegative(coeff: "Coeff", values: Iterable[Any]) -> bool:
    return all(coeff.prove_implicit(v) for v in values)


def _subtraction_scale(coeff: "Coeff", lhs: Mapping[_T, Any], rhs: Mapping[_T, Any]) -> Optional[Any]:
    """Find the least `s >= 0` with `lhs - s*rhs` coefficientwise nonnegative.

    Missing entries are zero. Return None if the bounds are inconsistent.
    """
    zero = coeff.domain.zero
    lower = zero
    upper: Optional[Any] = None
    for key in lhs.keys() | rhs.keys():
        current, change = lhs.get(key, zero), rhs.get(key, zero)
        if change:
            bound = current/change
            if not coeff.prove_implicit(change):
                lower = max(lower, bound, key=coeff.wrap)
            else:
                upper = bound if upper is None else min(upper, bound, key=coeff.wrap)
        elif not coeff.prove_implicit(current):
            return None
        if upper is not None and not coeff.prove_implicit(upper-lower):
            return None
    return lower


def _columns(entries: Sequence[_T], shape: Sequence[int]) -> List[Tuple[_T, ...]]:
    """Fill a Young diagram down columns from left to right using row lengths `shape`.

    >>> _columns('abcde', (3, 2))
    [('a', 'b'), ('c', 'd'), ('e',)]
    """
    columns = []
    start = 0
    for height in range(len(shape), 0, -1):
        count = shape[height-1] - (shape[height] if height < len(shape) else 0)
        for _ in range(count):
            columns.append(tuple(entries[start:start+height]))
            start += height
    return columns


def _collision_shapes(n: int, degree: int) -> List[Tuple[int, ...]]:
    """List multiplicity partitions whose squared column Vandermondes fit the degree.

    Each box in row `i` contributes `2*i` to the degree, with rows numbered from zero.

    >>> _collision_shapes(6, 6)
    [(6,), (5, 1), (4, 2), (4, 1, 1), (3, 3)]
    """
    shapes: List[Tuple[int, Tuple[int, ...]]] = []

    def extend(prefix: Tuple[int, ...], left: int, bound: int, cost: int) -> None:
        if not left:
            shapes.append((cost, prefix))
            return
        row = len(prefix)
        # All boxes left after this row cost at least 2*(row+1) each.
        lower = max(1, (row+1)*left - (degree-cost)//2)
        for size in range(min(bound, left), lower-1, -1):
            extend(prefix + (size,), left-size, size, cost + 2*row*size)

    extend((), n, n, 0)
    shapes.sort(key=lambda item: item[0])
    return [p for _, p in shapes]


def _orbit_coeffs(coeff: "Coeff") -> "Coeff":
    """Store each permutation average's coefficient under its sorted exponents.

    The exponent tuples keep one slot per generator. The resulting `Coeff`
    records a coefficient vector in the orbit basis. Use `_orbit_trace` to
    recover its polynomial value on a face.
    """
    result = coeff.ring.zero
    zero = coeff.domain.zero
    for powers, value in coeff.items():
        key = tuple(sorted(powers, reverse=True))
        result[key] = result.get(key, zero) + value
    result.strip_zero()
    return coeff.from_rep(result)


def _orbit_terms(orbits: "Coeff") -> Iterator[Tuple[_Exponents, Any]]:
    """Yield orbit exponents restricted to the slots with positive powers."""
    for powers, value in orbits.items():
        if powers and powers[-1] == 0:
            powers = powers[:powers.index(0)]
        yield powers, value


def _negative_leading_value(orbits: "Coeff") -> bool:
    """Detect a negative value of the leading coefficient in one variable.

    Test its lexicographic leading term, its value at the all-ones point,
    and its curvature there if the value vanishes.

    >>> from sympy import QQ, sqrt
    >>> from sympy.polys.rings import ring
    >>> from triples.utils.expressions import Coeff
    >>> K = QQ.algebraic_field(sqrt(3))
    >>> R, a, b, c = ring("a,b,c", K)
    >>> seed = (a**6*(b**5 - 4*b**4*c + 3*b**3*c**2)).mul_ground(K.convert(2-sqrt(3)))
    >>> orbits = _orbit_coeffs(Coeff.new(seed))
    >>> head = max(orbits.rep)
    >>> orbits.wrap(orbits.rep[head]) > 0
    True
    >>> _negative_leading_value(orbits)
    True
    """
    if orbits.is_zero:
        return False
    head = max(orbits.rep)
    if orbits.wrap(orbits.rep[head]) < 0:
        return True
    degree = head[0]
    marked_curvature = degree*(degree-1)
    diagonal = curvature = orbits.domain.zero
    for powers, value in orbits.items():
        if powers[0] == degree:
            # Mark a slot carrying the largest power, then perturb one of the
            # remaining slots about one. Common positive factors can be omitted.
            weight = powers.count(degree)*value
            diagonal += weight
            curvature += weight*(sum(k*(k-1) for k in powers)-marked_curvature)
    return bool(orbits.wrap(diagonal if diagonal else curvature) < 0)


def _negative_binary_value(orbits: "Coeff") -> bool:
    """Check the exact margin at vectors with j ones and n-j zeros."""
    zero = orbits.domain.zero
    totals: Dict[int, Any] = {}
    for key, v in _orbit_terms(orbits):
        totals[len(key)] = totals.get(len(key), zero) + v
    n = orbits.nvars
    support = max(totals, default=0)
    for j in range(n+1):
        probability = orbits.domain.one
        value = totals.get(0, zero)
        for s in range(1, min(j, support)+1):
            probability = probability*(j-s+1)/(n-s+1)
            value += probability*totals.get(s, zero)
        if orbits.wrap(value) < 0:
            return True
    return False


def _orbit_trace(orbits: "Coeff", shape: Tuple[int, ...]) -> "PolyElement":
    """Restrict a permutation average by drawing its marked slots without replacement.

    Of the six pairs in `(z,z,z,u)`, three give `z**2` and three give `z*u`.

    >>> from sympy.abc import z, u, a, b
    >>> from triples.utils.expressions import Coeff
    >>> orbits = _orbit_coeffs(Coeff((z*u).as_poly(z, u, a, b, domain='QQ')))
    >>> _orbit_trace(orbits, (3, 1)).as_expr() == (z**2 + z*u)/2
    True
    >>> _orbit_trace(orbits, (1, 1, 1, 1)).as_expr() == (z*u + z*a + z*b + u*a + u*b + a*b)/6
    True
    """
    ring = orbits.domain.poly_ring(*orbits.gens[:len(shape)]).ring
    if all(m == 1 for m in shape):
        # Each exponent vector now occurs equally often. Enumerate its orbit
        # directly instead of allocating all intermediate sampling states.
        terms: Dict[_Exponents, Any] = {}
        for powers, v in orbits.items():
            stabilizer = prod(factorial(powers.count(i)) for i in set(powers))
            value = v*stabilizer/factorial(len(shape))
            terms.update((tuple(k), value) for k in multiset_permutations(powers))
        return ring.from_dict(terms)

    @lru_cache(None)
    def draw(powers: _Exponents, counts: Tuple[int, ...]) -> "PolyElement":
        if not powers:
            return ring.one
        result = ring.zero
        for i, count in enumerate(counts):
            if count:
                rest = counts[:i] + (count-1,) + counts[i+1:]
                result += count * ring.gens[i]**powers[0] * draw(powers[1:], rest)
        return result.quo_ground(sum(counts))

    return sum((draw(key, shape).mul_ground(v) for key, v in _orbit_terms(orbits)), ring.zero)


def _mean_power_orbits(orbits: "Coeff", value: Any) -> "Coeff":
    """Orbit coefficients of a power of the mean, by counting ordered draws."""
    n, degree = orbits.nvars, orbits.total_degree()
    result = orbits.ring.zero
    n_factorial, degree_factorial = factorial(n), factorial(degree)
    denominator = n**degree
    for parts in partitions(degree, m=n):
        key = tuple(p for p in sorted(parts, reverse=True) for _ in range(parts[p]))
        orders = degree_factorial // prod(factorial(p)**count for p, count in parts.items())
        placements = n_factorial // (factorial(n-len(key))*prod(map(factorial, parts.values())))
        result[key+(0,)*(n-len(key))] = value*(orders*placements)/denominator
    return orbits.from_rep(result)


def _balanced(xs: Sequence["PolyElement"], degree: int, *, average: bool = True) -> "PolyElement":
    """Balance the degree across the slots, averaging over permutations by default.

    With average=False, give the first degree % len(xs) slots the extra power.

    >>> from sympy.abc import a, b
    >>> from triples.utils.expressions import Coeff
    >>> xs = Coeff((a+b).as_poly(a, b, domain='QQ')).ring.gens
    >>> _balanced(xs, 3).as_expr() == (a**2*b + a*b**2)/2
    True
    >>> _balanced(xs, 3, average=False).as_expr() == a**2*b
    True
    """
    q, r = divmod(degree, len(xs))
    ring = xs[0].ring
    base = prod(xs, ring.one)**q if q else ring.one
    if not r:
        return base
    if not average:
        return base * prod(xs[:r], ring.one)
    count = factorial(len(xs)) // (factorial(r)*factorial(len(xs)-r))
    return base * _elementary(ring, xs, r).quo_ground(count)


def _squarefree_pair_weight(
    coeff: "Coeff", values: Sequence[Any], pairs: Sequence[_Column],
    singles: Sequence["PolyElement"],
) -> Optional["PolyElement"]:
    """Lift a binary form with at most one power per paired slot.

    Given `values[k] = [z**(D-k)*u**k]w`, greedily peel terms
    `z**s*(zu)**t*(z+u)**j` in descending u-degree, maximizing
    `t = min(k, D-k)`.

    Lift `zu` and `z+u` to products and sums of distinct pairs,
    and distribute the remaining degree over singles.
    Assume `D <= 3*len(singles)`.

    >>> from sympy.polys.rings import ring
    >>> from triples.utils.expressions import Coeff
    >>> R, a, b, c, d, e = ring("a,b,c,d,e", "QQ")
    >>> w = _squarefree_pair_weight(Coeff.new(R.one), (2, 4, 1), ((a, b), (c, d)), (e,))
    >>> w == e**2 + 2*a*b + (a+b)*(c+d)
    True
    """
    degree = len(values)-1
    ring = singles[0].ring
    weight = ring.zero
    remaining = list(values)
    for k in range(degree, -1, -1):
        value = remaining[k]
        if not value:
            continue
        if k > len(pairs) or not coeff.prove_implicit(value):
            return None
        t = min(k, degree-k)
        j, s = k-t, degree-k-t
        term = _balanced(singles, s, average=False)
        term *= prod((a*b for a, b in pairs[:t]), ring.one)
        term *= prod((a+b for a, b in pairs[t:k]), ring.one)
        weight += term.mul_ground(value)
        binomial = 1
        for h in range(j+1):
            remaining[t+h] -= value*binomial
            binomial = binomial*(j-h)//(h+1)
    return weight


def _paired_column_weight(
    coeff: "Coeff", values: Sequence[Any], pair: _Column,
    singles: Sequence["PolyElement"], capacity: int,
) -> Optional["PolyElement"]:
    """Lift a binary form by pairing coefficients on one column.

    Pair indices i, j with i+j <= D using the identity
        trace(a**i*b**j*M) =
            (z**(D-i)*u**i + z**(D-j)*u**j)/2,
    where M is a balanced single-slot monomial.

    Greedily pair the largest index subject to the degree bounds.

    >>> from sympy.polys.rings import ring
    >>> from triples.utils.expressions import Coeff
    >>> R, a, b, c = ring("a,b,c", "QQ")
    >>> _paired_column_weight(Coeff.new(R.one), (1, 2, 1, 0), (a, b), (c,), 4)
    2*a**2*b + 2*a*c**2
    """
    degree = len(values)-1
    a, b = pair
    weight = a.ring.zero
    remaining = {i: value for i, value in enumerate(values) if value}
    while remaining:
        i = max(remaining)
        if i > capacity-2:
            return None
        if 2*i > degree:
            j = max((k for k in remaining if k <= degree-i), default=-1)
            if j < 0:
                return None
        else:
            j = min(remaining)
        spare = degree-i-j
        if spare > capacity*len(singles):
            return None
        if i == j:
            value = remaining.pop(i)
        else:
            amount = min(remaining[i], remaining[j], key=coeff.wrap)
            value = 2*amount
            for k in (i, j):
                remaining[k] -= amount
                if not remaining[k]:
                    del remaining[k]
        term = a**i*b**j*_balanced(singles, spare, average=False)
        weight += term.mul_ground(value)
    return weight


def _two_row_weight(
    coeff: "Coeff", face: _Face, w: "PolyElement", layout: _ColumnLayout,
    capacity: int,
) -> Tuple[Optional["PolyElement"], int]:
    """Lift face = (z-u)**(2*p)*w for p paired columns.

    Extract the gcd g of the exponents of face to allow powered
    differences (a**g-b**g)**2, then lift the reduced quotient
    under the scaled capacity.

    Return (weight, g), using either squarefree pairs or
    single-column coefficient pairing.

    >>> from sympy.polys.rings import ring
    >>> from triples.utils.expressions import Coeff
    >>> R, z, u = ring("z,u", "QQ")
    >>> S, a, b, c = ring("a,b,c", "QQ")
    >>> restriction = (z**2-u**2)**2*(z**2+u**2)
    >>> face = _Face((2, 1), restriction)
    >>> _two_row_weight(Coeff.new(S.one), face, face.quotient(), _ColumnLayout(((a, b), (c,))), 6)
    (a**2 + b**2, 2)
    """
    pairs = layout.columns_at(2)
    singles = layout.singletons
    if not singles:
        return None, 1
    # A trace in z**g,u**g can use powered differences in the same columns.
    restriction = face.restriction
    power = reduce(gcd, (k for powers in restriction for k in powers), 0) or 1
    if power > 1:
        reduced = restriction.ring.from_dict({(i//power, j//power): v for (i, j), v in restriction.items()})
        quotient = _Face(face.shape, reduced).quotient()
        if quotient is None:
            return None, power
        w = quotient
        capacity //= power
    if capacity < 2 or not _nonnegative(coeff, w.values()):
        return None, power
    degree = sum(next(iter(w)))
    values = [w.get((degree-k, k), w.ring.domain.zero) for k in range(degree+1)]
    if capacity == 3 and degree <= 3*len(singles):
        weight = _squarefree_pair_weight(coeff, values, pairs, singles)
    else:
        weight = _paired_column_weight(coeff, values, pairs[0], singles, capacity)
    if weight is not None and power > 1:
        weight = weight.ring.from_dict({tuple(e*power for e in key): v for key, v in weight.items()})
    return weight, power


def _weight_from_leading_terms(
    coeff: "Coeff", w: "PolyElement", row_order: _Exponents,
    lift_term: Callable[[_Exponents], Optional[_ColumnTerm]],
) -> Optional["PolyElement"]:
    """Peel the quotient using lifts with leading coefficient one in row order.

    Each lift returns the trace to subtract and the corresponding weight in
    the original variables. Both are scaled by the leading coefficient.
    """
    weight = coeff.ring.zero
    while w:
        head = max(w, key=lambda key: tuple(key[i] for i in row_order))
        value = w[head]
        if not coeff.prove_implicit(value):
            return None
        lifted = lift_term(head)
        if lifted is None:
            return None
        trace, term = lifted
        w = w - trace.mul_ground(value)
        weight += term.mul_ground(value)
    return weight


def _single_column_weight(
    coeff: "Coeff", w: "PolyElement", layout: _ColumnLayout, capacity: int,
) -> Optional["PolyElement"]:
    """Lift a nonnegative sum of single-column monomial orbits.

    Peel the leading monomial's orbit under permutations of the
    shortest column covering its support. Lift the orbit to one
    monomial multiplied by its orbit size.

    Use the layout's row order for lexicographic comparison and enforce
    the column degree bounds.

    >>> from sympy.polys.rings import ring
    >>> from triples.utils.expressions import Coeff
    >>> R, z, u, v = ring("z,u,v", "QQ")
    >>> S, a, b, c, d = ring("a,b,c,d", "QQ")
    >>> layout = _ColumnLayout(((a, b, c), (d,)))
    >>> _single_column_weight(Coeff.new(S.one), 2*z**2 + u**2 + v**2, layout, 6)
    3*b**2 + d**2
    """
    ring = coeff.ring
    row_ring = w.ring
    heights, row_order = layout.heights, layout.row_order

    def lift_term(head: _Exponents) -> Optional[_ColumnTerm]:
        last = max((i+1 for i, exponent in enumerate(head) if exponent), default=0)
        if not last:
            return row_ring.one, ring.one
        h = next(h for h in heights if h >= last)
        ordered = tuple(head[i] for i in row_order if i < h)
        if ordered[0]+2*(h-1) > capacity or any(
            a < b for a, b in zip(ordered, ordered[1:])
        ):
            return None
        terms = dict.fromkeys(
            (tuple(e)+head[h:] for e in multiset_permutations(head[:h])), row_ring.domain.one,
        )
        col = layout.columns_at(h)[-1]
        term = prod((x**e for x, e in zip(col, head)), ring.one)
        return row_ring.from_dict(terms), term.mul_ground(len(terms))

    return _weight_from_leading_terms(coeff, w, row_order, lift_term)


def _column_product_weight(
    coeff: "Coeff", w: "PolyElement", layout: _ColumnLayout, capacity: int,
) -> Optional["PolyElement"]:
    """Lift using products of column elementary symmetric polynomials.

    For each leading monomial and row group [start, h), use
        `prod(e_j(z[:h])**(a_j-a_{j+1}))`
    where a_j are the group exponents and the last is followed
    by zero.

    Distribute the elementary factors cyclically over columns
    of height h to satisfy the degree bounds.

    >>> from sympy.polys.rings import ring
    >>> from triples.utils.expressions import Coeff
    >>> R, z, u, v = ring("z,u,v", "QQ")
    >>> S, a, b, c, d, e, f, g = ring("a,b,c,d,e,f,g", "QQ")
    >>> layout = _ColumnLayout(((a, b, c), (d, e, f), (g,)))
    >>> w = _column_product_weight(Coeff.new(S.one), z**2 + (z+u+v)**2, layout, 5)
    >>> w == g**2 + (a+b+c)*(d+e+f)
    True
    """
    elementary = lru_cache(None)(_elementary)
    ring = coeff.ring
    row_ring = w.ring
    # As in the single-column lift, start with the last column of each height.
    groups = [(start, h, layout.columns_at(h)[::-1]) for start, h in layout.row_groups]

    def lift_term(head: _Exponents) -> Optional[_ColumnTerm]:
        trace, term = row_ring.one, ring.one
        for start, h, columns in groups:
            powers = [a-b for a, b in zip(head[start:h], head[start+1:h]+(0,))]
            if not any(powers):
                continue
            # One factor uses at most one extra power per slot. Spread
            # factors across equal-height columns before reusing any column.
            if min(powers) < 0 or sum(powers) > len(columns)*(capacity-2*(h-1)):
                return None
            used = 0
            for j, exponent in enumerate(powers, 1):
                if exponent:
                    trace *= elementary(row_ring, row_ring.gens[:h], j)**exponent
                    for i in range(used, used+exponent):
                        term *= elementary(ring, columns[i % len(columns)], j)
                    used += exponent
        return trace, term

    return _weight_from_leading_terms(coeff, w, layout.row_order, lift_term)


def _multirow_weights(
    coeff: "Coeff", w: "PolyElement", layout: _ColumnLayout, capacity: int,
) -> Iterator["PolyElement"]:
    """Yield up to two column-weight lifts of a row polynomial.

    Group columns by height and order rows lexicographically
    with the last height group first.

    Try single-column monomial orbits, then products of
    elementary symmetric polynomials for degree above one.

    >>> from sympy.polys.rings import ring
    >>> from triples.utils.expressions import Coeff
    >>> R, z, u, v = ring("z,u,v", "QQ")
    >>> S, a, b, c, d = ring("a,b,c,d", "QQ")
    >>> list(_multirow_weights(Coeff.new(S.one), 2*z+u+v, _ColumnLayout(((a, b, c), (d,))), 5))
    [3*b + d]
    """
    if 2*(w.ring.ngens-1) > capacity or not _nonnegative(coeff, w.values()):
        return
    weight = _single_column_weight(coeff, w, layout, capacity)
    if weight is not None:
        yield weight
    # For a linear quotient the two descriptions use the same column sums.
    if sum(next(iter(w))) > 1:
        weight = _column_product_weight(coeff, w, layout, capacity)
        if weight is not None:
            yield weight


def _symmetric_column_lift(
    coeff: "Coeff", w: "PolyElement", layout: _ColumnLayout,
) -> Iterator[_LiftTerms]:
    """Embed a symmetric quotient as a nonnegative weight or weighted square."""
    ring = coeff.ring
    height = w.ring.ngens
    # A symmetric quotient can be evaluated in any order in the tallest column.
    if all(w.get(key[:i] + (key[i+1], key[i]) + key[i+2:]) == value
           for key, value in w.items() for i in range(height-1)):
        def embed(poly: "PolyElement") -> "PolyElement":
            return ring.from_dict({k+(0,)*(ring.ngens-len(k)): v for k, v in poly.items()})
        if _nonnegative(coeff, w.values()):
            yield [(embed(w), ring.one)]
        elif coeff.domain.is_QQ:
            # Square-free factorization can be expensive over algebraic fields.
            exponent = tuple(map(min, zip(*w)))
            monomial = w.ring.from_dict({exponent: coeff.domain.one})
            scalar, factors = w.exquo(monomial).sqf_list()
            if scalar > 0 and all(m % 2 == 0 for _, m in factors):
                root = prod((f**(m//2) for f, m in factors), w.ring.one)
                yield [(embed(monomial).mul_ground(scalar), embed(root))]


def _two_row_lifts(
    coeff: "Coeff", w: "PolyElement", layout: _ColumnLayout,
) -> Iterator[_LiftTerms]:
    """Lift a two-row quotient using column averages and pair products."""
    if layout.heights != (1, 2):
        return
    ring = coeff.ring
    pairs = layout.columns_at(2)
    singles = layout.singletons
    z = sum(singles, ring.zero).quo_ground(len(singles))
    pair_sum = sum((a+b for a, b in pairs), ring.zero).quo_ground(len(pairs))
    u = pair_sum-z
    zero = coeff.domain.zero
    if len(pairs) == 1 and all(sum(e) == 3 for e in w):
        # The two orientations of a(a+t*b-z)^2 have cubic coefficients
        # whose mixed-term difference is 4*t-3 on the singleton axis.
        A, B, C, D = (w.get(e, zero) for e in ((0,3), (1,2), (2,1), (3,0)))
        if A and _nonnegative(coeff, [A]):
            t = (3+(B-C)/A)/4
            v = C-A*(t-1)**2
            if _nonnegative(coeff, [v, D]):
                a, b = pairs[0]
                yield [(A*a, a+t*b-z), (A*b, b+t*a-z),
                       (v*a*b*(a+b)+D*z**3, ring.one)]
    if all(sum(e) == 1 for e in w):
        A, B = w.get((1,0), zero), w.get((0,1), zero)
        if _nonnegative(coeff, [A-B, B]):
            yield [((A-B)*z+B*pair_sum, ring.one)]
    if _nonnegative(coeff, w.values()):
        products = [a*b for a, b in pairs]
        for mixed in (True, False):
            terms = []
            for (i, j), v in w.items():
                h = min(i, j) if mixed else j % 2
                h -= (j-h) % 2
                if not 0 <= h <= i:
                    break
                weight = _balanced(singles, i-h)*_balanced(products, h)
                terms.append((weight.mul_ground(v), u**((j-h)//2)))
            else:
                yield terms


def _row_group_lift(
    coeff: "Coeff", w: "PolyElement", layout: _ColumnLayout,
) -> Iterator[_LiftTerms]:
    """Lift a quotient divisible by squared differences between unequal-length rows.

    A live column of height h contains the first h row values. At each new
    height, draw enough slots to represent the next group of equal-length rows.
    These slots are already distinct within their column. Differences from
    earlier groups kill every draw except the one selecting the new row values.
    Column permutations identify all draws in the full symmetric sum.

    Examples
    --------
    :: gens = [a,b,c,d,e], sym = "sym", ineqs = [a,b,c,d,e]

    => s((a-b)2(c-a)2a3)

    => s((a-b)2(a-c)2(b-c)2(d-a)2(d-b)2(a+b))
    """
    # Any cross-group difference vanishes when all row values equal one.
    if len(layout.heights) < 2 or sum(w.values(), coeff.domain.zero):
        return

    rows = w.ring.gens
    slots: List["PolyElement"] = []
    pairs: List[Tuple[int, int]] = []
    within_pairs: List[Tuple[int, int]] = []
    multiplicity = factorial(len(rows))
    for start, height in layout.row_groups:
        column = layout.columns_at(height)[-1]
        group = range(start, height)
        slots.extend(column[:len(group)])
        pairs.extend(product(range(start), group))
        within_pairs.extend(combinations(group, 2))
        # Product of binomial(height, height-start) over all groups.
        multiplicity //= factorial(len(group))

    def differences(xs: Sequence["PolyElement"], indices: List[Tuple[int, int]]) -> "PolyElement":
        return prod((xs[i]-xs[j] for i, j in indices), xs[0].ring.one)

    degree = sum(next(iter(w), ()))
    if degree < 2*len(pairs):
        return
    tail, rem = w.div(differences(rows, pairs)**2)
    if rem:
        return
    if not _nonnegative(coeff, tail.values()):
        # A full Vandermonde square can leave a positive weight after the
        # remaining within-group differences are moved into the square root.
        if not within_pairs or degree < len(rows)*(len(rows)-1):
            return
        tail, rem = tail.div(differences(rows, within_pairs)**2)
        if rem or not _nonnegative(coeff, tail.values()):
            return
        pairs.extend(within_pairs)

    ring = coeff.ring
    weight: "PolyElement" = sum((prod((x**i for x, i in zip(slots, e)), ring.one).mul_ground(v)
                                 for e, v in tail.items()), ring.zero)
    yield [(weight.mul_ground(multiplicity), differences(slots, pairs))]


def _equal_height_lift(
    coeff: "Coeff", w: "PolyElement", layout: _ColumnLayout,
) -> Iterator[_LiftTerms]:
    """Distribute extra Vandermonde powers among columns of the same height."""
    ring = coeff.ring
    # Split off extra even difference powers shared by equal-height columns.
    for h in layout.heights:
        if h == 1:
            continue
        difference = _vandermonde(w.ring.gens[:h])**2
        power, tail = 0, w
        while tail:
            quotient, rem = tail.div(difference)
            if rem:
                break
            power, tail = power+1, quotient
        if power:
            # Keep the column Vandermondes factored when displaying the proof.
            columns = layout.columns_at(h)
            roots = [_vandermonde(c) for c in columns]
            q, r = divmod(power, len(roots))
            common = prod(roots, ring.one)**q
            count = factorial(len(roots)) // (factorial(r)*factorial(len(roots)-r))
            for terms in chain(_symmetric_column_lift(coeff, tail, layout), _two_row_lifts(coeff, tail, layout)):
                yield [(weight.quo_ground(count), root*common*prod(subset, ring.one))
                       for weight, root in terms for subset in combinations(roots, r)]
                if len(roots) > 1:
                    # The mean squared discriminant plus a variance of column
                    # sums has the same trace. On (b,b) this is V_n / b**2.
                    sums = [sum(c, ring.zero) for c in columns]
                    variance = sum(((a-b)**(h*(h-1)) for a, b in combinations(sums, 2)), ring.zero)
                    envelope = sum((x**2 for x in roots), ring.zero)/len(roots) + variance/len(roots)**2
                    # Keep the envelope as an explicit sum of squares at render time.
                    # For even powers it can instead go inside a single square.
                    if power % 2 == 0:
                        yield [(weight, root*envelope**(power//2)) for weight, root in terms]
                    else:
                        base = envelope**(power//2)
                        squares = [(x, len(roots)) for x in roots]
                        squares.extend(((a-b)**(h*(h-1)//2), len(roots)**2)
                                       for a, b in combinations(sums, 2))
                        yield [(weight.quo_ground(den), root*base*x)
                               for weight, root in terms for x, den in squares]


def _linear_vandermonde_renderer(
    coeff: "Coeff", k: int, u: Any, v: Any, *, allow_multipliers: bool,
) -> Optional[Callable[[], "Expr"]]:
    """Certify a subset Vandermonde square times a linear weight from its hook face.

    For a `k`-subset `T` write `s` for its sum, `p` for the total and `q = n-k`.
    The endpoint weights are `p-s` and `(q+1)*s-p`. On the hook face there
    are `q+1` live subsets. Their weights are `q*z` and `q*sum(t_i)`, where
    `z` is the repeated value and `t_i` are the singleton values.

    For the quotient `u*z + v*sum(t_i)`, an original-degree certificate
    exists when `u, v >= 0` and `(n-1)*u >= (k-1)*v`. The upper endpoint
    of the original-degree cone uses `n*s-p`.

    Examples
    --------
    :: gens = [a,b,c,d,e], sym = "sym", ineqs = [a,b,c,d,e]

    => s((a-b)2(a-c)2(b-c)2(2(a+b+c)-d-e))

    => s((a-b)2(a-c)2(b-c)2(3(a+b+c)-d-e))

    => s((a-b)2(a-c)2(b-c)2(4(a+b+c)-d-e))

    :: gens = [a,b,c,d,e,f], sym = "sym", ineqs = [a,b,c,d,e,f]

    => s((a-b)2(a-c)2(b-c)2(3(a+b+c)-d-e-f)+(a-b)2(c-d)2(e-f)2(a+b))
    """
    if not _nonnegative(coeff, [u, v]):
        return None
    native_margin = (coeff.nvars-1)*u-(k-1)*v
    simple = _nonnegative(coeff, [u-v])
    native = simple or _nonnegative(coeff, [native_margin])
    if not native and not allow_multipliers:
        return None
    return partial(_render_linear_vandermonde, coeff, k, u, v,
                   native_margin, simple=simple, native=native)


def _render_linear_vandermonde(
    coeff: "Coeff", k: int, u: Any, v: Any, native_margin: Any, *, simple: bool, native: bool,
) -> "Expr":
    n = coeff.nvars
    q = n-k
    scale = q*(q+1)
    mass = factorial(k)*factorial(q)
    xs = coeff.gens
    s, tail = Add(*xs[:k]), Add(*xs[k:])
    vand = Mul(*(a-b for a, b in combinations(xs[:k], 2)))
    sym = coeff.symmetric_sum
    if simple:
        weight = coeff.to_sympy(u-v)*tail + coeff.to_sympy(q*v)*s
        return sym(vand**2*weight)/(scale*mass)

    tail_ray = sym(vand**2*tail)/(scale*mass)
    if native:
        # The other original-degree ray has weight n*s-p. Fix one vertex
        # and k-2 more slots, then sum over the last slot before squaring.
        fixed = xs[:k-1]
        root = Mul(*(a-b for a, b in combinations(fixed, 2))) * Add(*(
            Mul(*(a-b for a in fixed)) for b in xs[k-1:]
        ))
        tail_coeff = coeff.to_sympy(native_margin)/(n-1)
        subset_coeff = coeff.to_sympy(q*v)/((n-1)*scale*factorial(k-2)*factorial(q+1))
        return tail_coeff*tail_ray + subset_coeff*sym(xs[0]*root**2)

    # p*((q+1)s-p): first center the complement at its mean. For each
    # (k+1)-subset its signed Vandermonde cofactors v_i satisfy sum(x_i*v_i)=0.
    # This turns the remaining sum into x_i*x_j*(v_i+v_j)**2.
    mean = tail/q
    numerator = q*sym(vand**2*(s-mean)**2)
    if q > 1:
        numerator += q*(q+1)*sym(vand**2*(xs[k]-mean)**2)
    common = Mul(*(a-b for a, b in combinations(xs[2:k+1], 2)))
    difference = Mul(*(xs[1]-a for a in xs[2:k+1])) - Mul(*(xs[0]-a for a in xs[2:k+1]))
    numerator += k*q*(q+1)*sym(xs[0]*xs[1]*(common*difference)**2)/2
    lifted_coeff = factorial(n-1)*coeff.to_sympy(v)/(scale*mass)
    return coeff.to_sympy(u)*tail_ray + lifted_coeff*numerator/sym(xs[0])


def _face_candidates(
    orbits: "Coeff", face: _Face, w: "PolyElement", *, allow_multipliers: bool,
) -> Iterator[_FaceLift]:
    """Lift the face quotient to orbit blocks and deferred certificates."""
    n, degree = orbits.nvars, orbits.total_degree()
    shape = face.shape
    k = len(shape)
    ring = orbits.ring
    xs = ring.gens
    layout = _ColumnLayout(_columns(xs, shape))
    columns = layout.columns
    permutations = factorial(n)
    # Number of permutations that survive on this face.
    mass = prod(factorial(len(c)) for c in columns)*prod(map(factorial, shape))

    @lru_cache(None)
    def kernel(power: int) -> Tuple[Tuple["PolyElement", ...], "PolyElement"]:
        factors = tuple((a**power-b**power for column in columns
                         for a, b in combinations(column, 2)))
        return factors, prod(factors, ring.one)

    def normalized_orbits(seed: "PolyElement", denominator: int) -> "Coeff":
        return _orbit_coeffs(orbits.from_rep(
            seed.mul_ground(permutations).quo_ground(denominator)))

    def render_columns(terms: _LiftTerms, factors: Tuple["PolyElement", ...]) -> "Expr":
        vand = Mul(*(factor.as_expr() for factor in factors))
        weight = Add(*(a.as_expr()*b.as_expr().factor()**2 for a, b in terms))
        return orbits.symmetric_sum(vand**2*weight)/mass

    def column_block(terms: _LiftTerms, power: int = 1) -> _FaceLift:
        factors, root = kernel(power)
        seed = root**2 * sum((a*b**2 for a, b in terms), ring.zero)
        return _FaceLift(normalized_orbits(seed, mass),
                         partial(render_columns, terms, factors))

    for lift in (_symmetric_column_lift, _two_row_lifts, _row_group_lift, _equal_height_lift):
        for terms in lift(orbits, w, layout):
            yield column_block(terms)

    if k == 1 and degree > 1 and _nonnegative(orbits, w.values()):
        value = w.LC
        mean = orbits.symmetric_sum(orbits.gens[0])/permutations
        yield _FaceLift(_mean_power_orbits(orbits, value),
                        lambda: orbits.to_sympy(value)*mean**degree)

    if k >= 2 and shape[1] == 1 and degree == k*(k-1)+1:
        ts = w.ring.gens
        zero = orbits.domain.zero
        u = w.get((1,)+(0,)*(k-1), zero)
        v = w.get((0,1)+(0,)*(k-2), zero)
        if w == ts[0]*u + sum(ts[1:], w.ring.zero)*v:
            render = _linear_vandermonde_renderer(orbits, k, u, v,
                        allow_multipliers=allow_multipliers)
            if render is not None:
                q = n-k
                weight = (u-v)*sum(xs[k:], ring.zero) + q*v*sum(xs[:k], ring.zero)
                _, root = kernel(1)
                yield _FaceLift(normalized_orbits(root**2*weight, q*mass), render)

    if shape == (n-1, 1) and degree > 2:
        coordinates = _hook_axis_coordinates(orbits, w)
        if coordinates is not None:
            split = _hook_split(orbits, coordinates)
            if split is not None:
                transfers, schur_terms = split
                if allow_multipliers or not _hook_needs_lifting(schur_terms):
                    block = _hook_orbits_from_coordinates(orbits, coordinates)
                    yield _FaceLift(block, partial(_render_hook, orbits, transfers, schur_terms))

    if k >= 2 and any(next(iter(w))):
        capacity = max(orbits.rep)[0]
        if k == 2:
            weight, power = _two_row_weight(orbits, face, w, layout, capacity)
            if weight is not None:
                yield column_block([(weight, ring.one)], power)
        else:
            for weight in _multirow_weights(orbits, w, layout, capacity):
                yield column_block([(weight, ring.one)])


def _sweep(orbits: "Coeff", *, allow_multipliers: bool = True) -> Optional["Expr"]:
    """Subtract certified blocks in normalized monomial-orbit coordinates.

    Backtrack if the remaining orbit coefficients cannot be certified on
    subsequent equal-variable faces.
    """
    n = orbits.nvars
    shapes = _collision_shapes(n, orbits.total_degree())

    def visit(start: int, residual: "Coeff") -> Optional[List["Expr"]]:
        if residual.is_zero:
            return []
        if _negative_leading_value(residual):
            return None
        if _negative_binary_value(residual):
            return None
        for index in range(start, len(shapes)):
            shape = shapes[index]
            restriction = _orbit_trace(residual, shape)
            if not restriction:
                continue
            face = _Face(shape, restriction)
            w = face.quotient()
            if w is None:
                return None
            if len(shape) == n:
                lower = w.as_expr() if _nonnegative(orbits, w.values()) else _sweep(
                    _orbit_coeffs(orbits.from_rep(w)), allow_multipliers=allow_multipliers,
                )
                if lower is None:
                    return None
                vand = _vandermonde(orbits.gens)
                return [vand**2*lower]
            seen = set()
            for candidate in _face_candidates(residual, face, w, allow_multipliers=allow_multipliers):
                key = candidate.block.rep
                if key in seen:
                    continue
                seen.add(key)
                proof = visit(index+1, residual-candidate.block)
                if proof is not None:
                    proof.append(candidate.render())
                    return proof
            return None
        return None

    proof = visit(0, orbits)
    return Add(*proof) if proof is not None else None


def _split_nonnegative_sequence(values: Sequence[Any]) -> Optional[Tuple[List[Any], List[Any]]]:
    """Split each entry `values[i]` into `sum(steps[:i+1]) + gaps[i]`.

    The entries must be totally ordered. Suffix minima maximize each prefix
    sum of `steps` and minimize every gap. The last gap is zero.
    Return `None` if any entry is negative.

    >>> _split_nonnegative_sequence([5, 3, 2, 4])
    ([2, 0, 0, 2], [3, 1, 0, 0])
    >>> _split_nonnegative_sequence([2, -1]) is None
    True
    """
    if not values:
        return [], []

    zero = values[0]*0
    if not all(value >= zero for value in values):
        return None

    minima = list(values)
    for i in range(len(minima)-2, -1, -1):
        minima[i] = min(minima[i], minima[i+1])
    steps = [minima[0]] + [r-l for l, r in zip(minima, minima[1:])]
    gaps = [v-m for v, m in zip(values, minima)]
    return steps, gaps


def _hook_split(coeff: "Coeff", coordinates: Sequence[Any]) -> Optional[Tuple[_HookTransfers, _SchurTerms]]:
    """Express a hook combination using nonnegative first and second differences.

    In degree `d` with `n` variables, let `H_s` be the permutation average
    of a monomial with exponents `(d-s+1, 1, ..., 1)` on `s` slots. Set `D_s = H_s-H_(s+1)`,
    `C_s = D_s-D_(s+1)` and `L = min(d,n)`. The input lists coefficients in
    the basis `C_1, ..., C_(L-2), D_(L-1)`. Suffix minima give the cumulative
    coefficients of `D_s` and minimize the rational coefficients of `C_s`.

    The coordinates `(3, 1, 2)` give `D_1 + D_3 + 2*C_1` in degree four.

    >>> from sympy import QQ
    >>> from sympy.abc import a, b, c, d
    >>> from triples.utils.expressions import Coeff
    >>> coeff = Coeff((a**4).as_poly(a, b, c, d, domain='QQ'))
    >>> transfers, schur_terms = _hook_split(coeff, [QQ(3), QQ(1), QQ(2)])
    >>> transfers == {(4, 0, ()): 1, (2, 0, (1, 1)): 1}
    True
    >>> schur_terms == [(2, 0, QQ(1, 6))]
    True
    """
    split = _split_nonnegative_sequence([coeff.wrap(value) for value in coordinates])
    if split is None:
        return None
    steps, gaps = split
    n, d = coeff.nvars, coeff.total_degree()
    transfers: _HookTransfers = {}
    schur_terms: _SchurTerms = []
    for j, (step, curvature) in enumerate(zip(steps, gaps)):
        if isinstance(step, PartialOrderElement):
            step = step.arg
        if isinstance(curvature, PartialOrderElement):
            curvature = curvature.arg
        if step:
            transfers[d-j, 0, (1,)*j] = step
        if curvature:
            scale = curvature*(2*factorial(j)*factorial(n-3-j))/factorial(n)
            schur_terms.append((d-j-2, j, scale))
    return transfers, schur_terms


def _hook_axis_coordinates(orbits: "Coeff", quotient: "PolyElement") -> Optional[List[Any]]:
    """Read coordinates in `C_1, ..., C_(L-2), D_(L-1)` from the axis quotient.

    The axis has one singleton value `u` and repeated value `z`. After
    removing `(u-z)**2`, each second difference of hook averages gives a
    distinct monomial. The last first difference gives the remaining
    monomials with one common coefficient. Check this pattern before testing
    the signs of the coordinates.
    """
    n, d = orbits.nvars, orbits.total_degree()
    length = min(n, d)
    zero = orbits.domain.zero
    values = [quotient.get((j, d-2-j), zero) for j in range(d-1)]
    if any(v != values[length-2] for v in values[length-1:]):
        return None
    return [n*v for v in values[:length-1]]


def _hook_orbits_from_coordinates(orbits: "Coeff", coordinates: Sequence[Any]) -> "Coeff":
    """Undo the two prefix sums to recover the coefficients of the hook averages."""
    n, d = orbits.nvars, orbits.total_degree()
    length = min(n, d)
    block = orbits.ring.zero
    previous = prefix = orbits.domain.zero
    for j, value in enumerate(coordinates):
        next_prefix = value-previous
        if next_prefix != prefix:
            block[(d-j,)+(1,)*j+(0,)*(n-j-1)] = next_prefix-prefix
        previous, prefix = value, next_prefix
    if prefix:
        block[(d-length+1,)+(1,)*(length-1)+(0,)*(n-length)] = -prefix
    return orbits.from_rep(block)


def _schur_needs_lifting(m: int, j: int) -> bool:
    return m != 2 and (m != 1 or j == 0)


def _hook_needs_lifting(schur_terms: _SchurTerms) -> bool:
    return any(_schur_needs_lifting(m, j) for m, j, _ in schur_terms)


def _schur_sum(coeff: "Coeff", schur_terms: _SchurTerms) -> "Expr":
    """Certify a positive combination of complement-weighted Schur sums using one variance.

    Each triple `(m, j, scale)` scales a sum over triples of slots `T`. Each
    summand is a ternary Schur form of exponent `m` in the three slots of `T`,
    weighted by the elementary symmetric polynomial of degree `j` outside `T`.
    Transfer this weight to the complement of a single marked vertex `a`.
    The transfer difference uses two disjoint squared edges. Multiplying the
    marked-vertex sum by the variance gives squares with roots `(a-b)*(a-c)`
    and `(b-c)*sum(a-x for x outside T)`. The triple Vandermonde square is
    weighted by a second divided difference. For a power `m` this is the complete
    homogeneous polynomial of degree `m-2`. Expanding the elementary complement
    gives the three terms in `divided`. The middle term's monomial coefficients
    are their support sizes minus one.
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

    for m, j, scale in schur_terms:
        outside = elementary(3, j)
        if not _schur_needs_lifting(m, j):
            if m == 1:
                # Sum the four-variable identity over the fourth slot.
                add(native, a-b, scale*a*b*elementary(2, j-1)*(n-j-1)*(n-j-2),
                    4*j*factorial(n-2))
                add(native, (a-b)*(c-xs[3]), scale*elementary(4, j-1), 8*j*factorial(n-4))
            else:
                add(native, (a-b)*(a+b-c), scale*outside, 4*factorial(n-3))
            continue
        # Transfer the complement weight to the single marked vertex a.
        # The transfer error is a positive block on two disjoint edges.
        den = N*(N-1)
        single = scale*(N-j)*(N-j-1)/den
        weight = single*a**m*elementary(1, j)
        add(lifted, (a-b)*(a-c), N*weight, 2*factorial(n-3))
        add(lifted, (b-c)*sum((a-x for x in xs[3:]), ring.zero), weight, 4*factorial(n-3))
        divided = outside*complete(3, m-2)
        if j:
            middle = (a+b+c)*complete(3, m-2)-complete(3, m-1)
            divided += elementary(3, j-1)*middle + elementary(3, j-2)*a*b*c*complete(3, m-3)
            edge = ((2*N-j-1)*elementary(4, j-1)*complete(2, m-1)
                    + (N-j-1)*elementary(4, j-2)*a*b*complete(2, m-2))
            add(native, (a-b)*(c-xs[3]), scale*edge, 8*den*factorial(n-4))
        add(lifted, (a-b)*(a-c)*(b-c), N*single*divided, 6*factorial(n-3))

    def render(table: Dict["PolyElement", "PolyElement"]) -> "Expr":
        return Add(*(coeff.symmetric_sum(weight.as_expr()*root.as_expr().factor()**2)
                     for root, weight in table.items()))

    result = render(native)
    if lifted:
        variance_sum = coeff.symmetric_sum((coeff.gens[0]-coeff.gens[1])**2)
        result += 2*factorial(n-2)*render(lifted)/variance_sum
    return result


def _hook_differences(orbits: "Coeff") -> Optional[Tuple[_HookTransfers, _SchurTerms]]:
    """Reduce signed monomial averages to first and second differences of hooks.

    In degree `d` let `H_s` be the orbit average with exponents
    `(d-s+1, 1, ..., 1)` on `s` slots. A negative orbit is bounded above
    by `H_s`. A positive orbit can be bounded below by `H_min(n,d)` if its
    largest exponent reaches that of the terminal hook. Both comparisons
    transfer one exponent unit at a time.

    Examples
    --------
    :: gens = [a,b,c,d,e], sym = "sym", ineqs = [a,b,c,d,e]

    => s(a)s(a7)-2s(ab)s(a6)+s(abc)s(a5)

    :: gens = [a,b,c,d,e,f], sym = "sym", ineqs = [a,b,c,d,e,f]

    => 3125(a6+b6+c6+d6+e6+f6-6abcdef)-(a+b+c+d+e+f)6+46656abcdef
    """
    n, d = orbits.nvars, orbits.total_degree()
    if d < 3 or sum(orbits.rep.values(), orbits.domain.zero):
        return None
    length = min(d, n)
    terminal = d-length+1
    zero = orbits.domain.zero
    hooks = [zero]*(length+1)
    nonhooks = []
    for powers, v in _orbit_terms(orbits):
        s = len(powers)
        if s == 1 or powers[1] == 1:
            hooks[s] += v
        else:
            negative = not orbits.prove_implicit(v)
            if not negative and powers[0] < terminal:
                return None
            hooks[s if negative else length] += v
            nonhooks.append((powers, v, negative))

    # The first prefix sum gives D_s coordinates. A second prefix sum
    # gives the coordinates in C_1,...,C_(L-2),D_(L-1) used on the axis.
    coordinates = list(accumulate(accumulate(hooks[1:length])))
    split = _hook_split(orbits, coordinates)
    if split is None:
        return None
    transfers, schur_terms = split

    # Store each transfer by its two exponents and the untouched slots.
    def transfer(i: int, j: int, tail: _Exponents, weight: Any) -> None:
        key = (i, j, tail)
        transfers[key] = transfers.get(key, zero) + weight

    for powers, v, negative in nonhooks:
        if negative:
            # Move excess units to the largest slot, recording the reverse transfers.
            head = powers[0]
            for j, exponent in enumerate(powers[1:], 1):
                tail = powers[j+1:] + (1,)*(j-1)
                for b in range(exponent-1, 0, -1):
                    head += 1
                    transfer(head, b, tail, -v)
        else:
            slots = list(powers)
            for j, exponent in enumerate(powers):
                for a in range(exponent, terminal if j == 0 else 1, -1):
                    tail = tuple(sorted(slots[:j] + slots[j+1:], reverse=True))
                    transfer(a, 0, tail, v)
                    slots[j] -= 1
                    slots.append(1)
    return transfers, schur_terms


def _render_hook(coeff: "Coeff", transfers: _HookTransfers, schur_terms: _SchurTerms) -> "Expr":
    # Pair opposite orientations of a transfer (i,j) -> (i-1,j+1).
    # Its difference is half the average of (a-b)^2 times this pair weight.
    n, ring = coeff.nvars, coeff.ring
    xs = ring.gens
    a, b = xs[:2]
    pair_weight = coeff.ring.zero
    for (i, j, tail), v in transfers.items():
        m = i-j-2
        quotient = sum((a**l*b**(m-l) for l in range(m+1)), ring.zero)
        untouched = prod((x**p for x, p in zip(xs[2:], tail)), ring.one)
        pair_weight += (quotient*(a*b)**j*untouched).mul_ground(v)
    proof = _schur_sum(coeff, schur_terms) if schur_terms else Add()
    if pair_weight:
        proof += coeff.symmetric_sum(
            (coeff.gens[0]-coeff.gens[1])**2*pair_weight.as_expr())/(2*factorial(n))
    return proof


class _EdgeWeight(Dict[_EdgeWeightKey, Any]):
    """Store the polynomial weight of `(a-b)**2` for a fixed pair of variables.

    Each term is `(U**u * V**v * A**odd)` times a complement orbit average,
    where `U=(a-b)**2`, `V=a*b` and `A=a+b`.
    Keys are `(u, v, odd, tail)` with odd in {0, 1} and positive tail exponents
    sorted in descending order.
    """

    __slots__ = ('domain', 'nvars')

    def __init__(self, domain: "Domain", nvars: int, terms: Iterable[Tuple[_EdgeWeightKey, Any]] = ()) -> None:
        super().__init__(terms)
        self.domain = domain
        self.nvars = nvars

    def copy(self) -> "_EdgeWeight":
        return _EdgeWeight(self.domain, self.nvars, self.items())

    def add_term(self, key: _EdgeWeightKey, value: Any) -> None:
        previous = self.get(key)
        if previous is not None:
            value += previous
        if value:
            self[key] = value
        else:
            self.pop(key, None)

    def add_terms(self, terms: Iterable[Tuple[_EdgeWeightKey, Any]]) -> None:
        for key, value in terms:
            self.add_term(key, value)

    def __iadd__(self, other: "_EdgeWeight") -> "_EdgeWeight":
        """Add an edge weight with the same domain and arity in place."""
        self.add_terms(other.items())
        return self

    def quo_ground(self, divisor: int) -> "_EdgeWeight":
        denominator = self.domain.convert(divisor)
        return _EdgeWeight(self.domain, self.nvars, ((key, value/denominator) for key, value in self.items()))

    def translation_derivative(self, divisor: int) -> "_EdgeWeight":
        """Compute D/divisor using D(U)=0, D(V)=A and D(A)=2."""
        result = _EdgeWeight(self.domain, self.nvars)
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

    def mul_mean(self) -> "_EdgeWeight":
        """Multiply by the mean, placing the next factor in a marked or unmarked slot."""
        n = self.nvars
        result = _EdgeWeight(self.domain, n)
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


@lru_cache(256)
def _pair_derivative_quotient(i: int, j: int) -> Tuple[Tuple[int, int, int, int], ...]:
    """Divide the derivative difference of a symmetric monomial pair by a-b."""
    ring = ZZ.poly_ring('a', 'b').ring
    a, b = ring.gens
    pair = a**i*b**j
    if i != j:
        pair += a**j*b**i
    quotient = (pair.diff(a)-pair.diff(b)).exquo(a-b)
    U, V, A = (a-b)**2, a*b, a+b
    m, odd = divmod(i+j-2, 2)
    result = []
    # Symmetric integer polynomials lie in Z[A,V] and A**2=U+4*V.
    for k in range(m+1):
        # At a=b=1 only the constant term in U survives.
        value = int(sum(quotient.values(), ZZ.zero))//(1+odd)
        if value:
            result.append((k, m-k, odd, value))
            quotient -= value*V**(m-k)*A**odd
        if k < m:
            quotient = quotient.exquo(U)
    return tuple(result)


def _edge_derivative_quotient(orbits: "Coeff") -> _EdgeWeight:
    """Read Q=(F_a-F_b)/(a-b) in the pair basis with complement orbit weights."""
    n, domain = orbits.nvars, orbits.domain
    placements = domain.convert(n*(n-1))
    result = _EdgeWeight(domain, n)
    for powers, value in _orbit_terms(orbits):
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


def _edge_weight_rep(coeff: "Coeff", weights: _EdgeWeight) -> "Expr":
    """Use one monomial per complement orbit for the full symmetric sum."""
    a, b, *other = coeff.gens
    groups: Dict[Tuple[int, int, int], List["Expr"]] = {}
    for (u, v, odd, tail), value in weights.items():
        monomial = Mul(*(x**k for x, k in zip(other, tail)))
        groups.setdefault((u, v, odd), []).append(coeff.to_sympy(value)*monomial)
    return Add(*((a-b)**(2*u)*(a*b)**v*(a+b)**odd*Add(*terms)
                 for (u, v, odd), terms in groups.items()))


def _expand_edge_weight(coeff: "Coeff", weights: _EdgeWeight) -> "PolyElement":
    """Expand a weight for the partial-symmetry solver, including each complement orbit average."""
    ring = coeff.ring
    a, b = ring.gens[:2]
    n_other = coeff.nvars-2
    permutations = factorial(n_other)
    groups: Dict[Tuple[int, int, int], Dict[_Exponents, Any]] = {}
    for (u, v, odd, tail), value in weights.items():
        powers = tail + (0,)*(n_other-len(tail))
        stabilizer = prod(map(factorial, Counter(powers).values()))
        count = coeff.domain.convert(permutations//stabilizer)
        scale = value/count
        group = groups.setdefault((u, v, odd), {})
        group.update(((0, 0)+tuple(p), scale) for p in multiset_permutations(powers))
    return sum(((a-b)**(2*u)*(a*b)**v*(a+b)**odd*ring.from_dict(group)
                for (u, v, odd), group in groups.items()), ring.zero)


def _mean_weight_layers(orbits: "Coeff", degree: int) -> Tuple[_EdgeWeight, ...]:
    """Compute the integrated Taylor coefficients of the marked edge weight.

    Layer r is `D**r(Q)` divided by `degree*(degree-1)*...*(degree-r)`.
    The factor `mean**r` is kept outside the layer.
    """
    current = _edge_derivative_quotient(orbits).quo_ground(degree)
    layers = []
    for power in range(degree-1):
        if not current:
            break
        layers.append(current)
        if power < degree-2:
            current = current.translation_derivative(degree-1-power)
    return tuple(layers)


def _peel_mean_weight(
    orbits: "Coeff", weight: _EdgeWeight, mean: "Expr", degree: int,
) -> Optional[Tuple["Expr", _EdgeWeight]]:
    """Find a squared column kernel with a nonnegative residual edge weight."""
    if degree < 4:
        return None
    deficits = [key for key, value in weight.items() if not orbits.prove_implicit(value)]
    if not deficits:
        return None
    # At (a,b,c,...)=(0,0,1,0,...), every kernel below vanishes along the
    # contraction. Its marked Hessian on that path is nonnegative.
    domain = orbits.domain
    zero = domain.zero
    if not orbits.prove_implicit(weight.get((0, 0, 0, (degree-2,)), zero)):
        return None
    n = orbits.nvars

    @lru_cache(None)
    def column_square(height: int) -> Tuple[Tuple[_Exponents, Any], ...]:
        # The signed orbit of the leading monomial is the Vandermonde.
        # After symmetrizing its square, fix one of the two alternating sums.
        ring = domain.poly_ring(*orbits.gens[:height]).ring
        lead = ring.term_new(tuple(range(height-1, -1, -1)), domain.convert(factorial(height)))
        column = _orbit_coeffs(orbits.from_rep(lead*_vandermonde(ring.gens)))
        return tuple(_orbit_terms(column))

    for shape in _collision_shapes(n, degree):
        if shape[0] >= n-1:
            # Neither the constant kernel nor one squared edge repairs a negative coordinate.
            continue
        columns = [c for c in _columns(orbits.gens, shape) if len(c) > 1]
        kernel_orbits: Dict[_Exponents, Any] = {(): domain.one}
        kernel_degree = 0
        for c in columns:
            height = len(c)
            kernel_degree += height*(height-1)
            combined: Dict[_Exponents, Any] = {}
            for left, v in kernel_orbits.items():
                for right, w in column_square(height):
                    orbit_key = tuple(sorted(left+right, reverse=True))
                    combined[orbit_key] = combined.get(orbit_key, zero) + v*w
            kernel_orbits = {key: value for key, value in combined.items() if value}
        rep = orbits.ring.from_dict({key+(0,)*(n-len(key)): v for key, v in kernel_orbits.items()})
        # Translation invariance makes the integrated weight Q/kernel_degree.
        direction = _edge_derivative_quotient(orbits.from_rep(rep)).quo_ground(kernel_degree)
        power = degree-kernel_degree
        for _ in range(power):
            direction = direction.mul_mean()
        if any(orbits.prove_implicit(direction.get(key, zero)) for key in deficits):
            continue
        scale = _subtraction_scale(orbits, weight, direction)
        if not scale:
            continue
        residual = weight.copy()
        residual.add_terms((key, -scale*value) for key, value in direction.items())
        kernel = _vandermonde(orbits.gens, shape)
        block = mean**power*SymmetricSum(kernel**2, orbits.gens, evaluate=False)/factorial(n)
        return orbits.to_sympy(scale)*block, residual
    return None


def _mean_contraction(coeff: "Coeff", orbits: Optional["Coeff"] = None) -> Optional["Expr"]:
    """Certify the difference from the diagonal by contracting all variables.

    On `x(t) = mean + t*(x-mean)`, the derivative of F is the sum of
    `t*(x_i-x_j)**2*q_ij(x(t))/n` over unordered pairs, where `q_ij`
    is the derivative difference divided by `x_i-x_j`. Integrating only
    the marked pair gives the weight of every pair by permutation.

    Examples
    --------
    :: gens = [a,b,c,d,e], sym = "sym", ineqs = [a,b,c,d,e]

    => s(((a+b)/2)6)-s(1)(s(a)/s(1))6

    => (a3+b3+c3+d3+e3)2-4/5(a6+b6+c6+d6+e6)-21((a+b+c+d+e)/5)6

    => s(a7+28a6b+224a5b2)-253s(1)(s(a)/s(1))7

    => (a3+b3+c3+d3+e3)2-21/25(a6+b6+c6+d6+e6)-104/5((a+b+c+d+e)/5)6

    => (a+b+c+d+e)2*((a3+b3+c3+d3+e3)2-4/5(a6+b6+c6+d6+e6)-21((a+b+c+d+e)/5)6)/25+1/60s((a-b)2(a-c)2(b-c)2(d-e)2)
    """
    n, degree = coeff.nvars, coeff.total_degree()
    if degree < 2:
        return None
    diagonal = sum(coeff.rep.values(), coeff.domain.zero)
    if not _nonnegative(coeff, [diagonal]):
        return None
    mean = Add(*coeff.gens)/n
    center = coeff.to_sympy(diagonal)*mean**degree
    if orbits is None:
        orbits = _orbit_coeffs(coeff)
    layers = _mean_weight_layers(orbits, degree)

    a, b = coeff.gens[:2]
    # Each unordered pair occurs in 2*(n-2)! permutations.
    normalization = 2*n*factorial(n-2)

    def sum_edges(weight: "Expr") -> "Expr":
        if weight == 0:
            return weight
        return SymmetricSum((a-b)**2*weight, coeff.gens, evaluate=False)/normalization

    if all(_nonnegative(coeff, layer.values()) for layer in layers):
        return center + Add(*(mean**power*sum_edges(_edge_weight_rep(coeff, layer))
                              for power, layer in enumerate(layers)))

    def _integrate_layers(layers: Sequence[_EdgeWeight]) -> _EdgeWeight:
        """Combine the Taylor layers with their mean powers in the marked basis."""
        integrated = _EdgeWeight(coeff.domain, n)
        for layer in reversed(layers):
            integrated = integrated.mul_mean()
            integrated += layer
        return integrated

    integrated = _integrate_layers(layers)
    if _nonnegative(coeff, integrated.values()):
        return center + sum_edges(_edge_weight_rep(coeff, integrated))

    expanded = coeff.from_rep(_expand_edge_weight(coeff, integrated))
    proof = structsos_nary_dense_partial_symmetric(expanded, need_reorder=False)
    if proof is not None:
        return center + sum_edges(proof.together())

    peeled = _peel_mean_weight(orbits, integrated, mean, degree)
    if peeled is None:
        return None
    block, residual = peeled
    return center + block + sum_edges(_edge_weight_rep(coeff, residual))


def _merge_means(coeff: "Coeff") -> Optional["Expr"]:
    """Telescope the averages over all subsets of each size merged at the mean.

    If `u` occurs `k` times, replacing `u,v` by their weighted mean preserves
    the sum. Symmetry cancels the first variation at `u=v`. A coefficientwise
    positive quotient by `(u-v)**2` gives a weighted square at this step.
    In the certificate, each step averages over a subset of size `k+1` and a
    distinguished singleton within it. Deleting that singleton gives a uniform
    subset of size `k`, so the successive symmetric averages telescope.

    Examples
    --------
    :: gens = [a,b,c,d,e,f], sym = "sym", ineqs = [a,b,c,d,e,f]

    => s(a8+10a7b+237a6b2)-248s(1)(s(a)/s(1))8
    """
    face = coeff.rep
    terms = []
    for k in range(1, coeff.nvars):
        u, v = face.ring.gens[:2]
        mean = (k*u + v).quo_ground(k+1)
        merged = face.compose({u: mean, v: mean})
        weight, rem = (face-merged).div((u-v)**2)
        if rem or not _nonnegative(coeff, weight.values()):
            return None
        if weight:
            terms.append((k, weight))
        # Build the next face by equalizing just these two coordinates.
        ring = coeff.domain.poly_ring(*face.ring.symbols[1:]).ring
        values: Dict[_Exponents, Any] = {}
        for (i, j, *tail), value in face.items():
            key = (i+j,) + tuple(tail)
            values[key] = values.get(key, coeff.domain.zero) + value
        face = ring.from_dict(values)
    if not _nonnegative(coeff, face.values()):
        return None
    xs = coeff.gens
    proof = []
    for k, weight in terms:
        mean_expr = Add(*xs[:k])/k
        weight = weight.as_expr().xreplace({xs[k-1]: mean_expr}).together()
        const, part = ((mean_expr-xs[k]).together()**2 * weight).as_coeff_Mul()
        proof.append(const * SymmetricSum(part, xs, evaluate=False))
    return Add(*proof)/factorial(len(xs)) + face.as_expr().xreplace({xs[-1]: Add(*xs)/len(xs)})


def nary_dense_symmetric(coeff: "Coeff", real: int = True) -> Optional["Expr"]:
    """Match successive equal-variable restrictions of a homogeneous symmetric form.

    First try differences of hook monomial averages, grouped by support size.
    First differences give weighted pair squares. Second differences that
    need a multiplier share the same variance sum in the Schur certificate.

    Process multiplicities in increasing order of the degree of their column
    Vandermonde square. A block of shape `lambda` vanishes on every shape it
    does not dominate. On its own face it has one factor
    `(t_i-t_j)**(2*min(lambda_i,lambda_j))` for each pair of block values.
    Divide out these factors and lift the quotient as weighted squares.
    The singleton-axis quotient can also be lifted using hook differences.
    Check the leading coefficient of the residual and use its
    single-variable degree to bound column weights.
    Subtract the permutation average in monomial-orbit coordinates. A zero
    residual certifies the identity on the entire space.

    Mean contraction gives a symmetric sum of weighted pair squares. If its
    weight cannot be certified, try merging subsets at their means.

    A final sweep can use the multiplier `p_1 = sum(x_i)`, which is positive
    away from the origin in the nonnegative orthant.

    Examples
    --------
    :: gens = [a,b,c,d,e], sym = "sym", ineqs = [a,b,c,d,e]

    => s((a-b)2(a-c)2(b-c)2(a+b+c)2)

    => s((a-b)2(c-d)2(a-b)2(c-d)2)

    => 4(a5+b5+c5+d5+e5)+5abcde-(a+b+c+d+e)(a4+b4+c4+d4+e4)

    => s(a3+a2b)

    => s(a4d(a-b)(a-c))

    => (a+b+c+d+e)5-3125abcde

    => s(a6-2a5b+a4bc+a3bcd-a2bcde+1/10(a-b)2(a-c)2(b-c)2)

    => s(a6-2a5b+a4bc+a3bcd-a2bcde+1/10(a-b)2(a-c)2(b-c)2)+24/3125(a+b+c+d+e)6

    :: gens = [a,b,c,d,e,f], sym = "sym", ineqs = [a,b,c,d,e,f]

    => 5(a6+b6+c6+d6+e6+f6)+6abcdef-(a+b+c+d+e+f)(a5+b5+c5+d5+e5+f5)
    """
    if coeff.nvars < 3:
        return None
    orbits = _orbit_coeffs(coeff)
    degree = coeff.total_degree()
    hook = _hook_differences(orbits) if degree > 3 else None
    if hook is not None:
        transfers, schur_terms = hook
        if not _hook_needs_lifting(schur_terms):
            return _render_hook(orbits, transfers, schur_terms)

    # Try original-degree heuristics before lifting the degree
    solution = _sweep(orbits, allow_multipliers=hook is None)
    if solution is None and hook is not None:
        return _render_hook(orbits, *hook)
    if solution is None:
        solution = _mean_contraction(coeff, orbits)
    if solution is None:
        solution = _merge_means(coeff)
    if solution is None:
        linear = sum(coeff.ring.gens, coeff.ring.zero)
        multiplied = _orbit_coeffs(coeff.from_rep(coeff.rep*linear))
        solution = _sweep(multiplied, allow_multipliers=False)
        if solution is not None:
            return factorial(coeff.nvars-1)*solution/coeff.symmetric_sum(coeff.gens[0])
    return solution

#####################################################################
#
#                              Acyclic
#
#####################################################################

@structsos_reorder_symmetry(groups=(2, -1))
def structsos_nary_dense_partial_symmetric(coeff: "Coeff", real: int = 1) -> Optional["Expr"]:
    """Solve forms symmetric with symmetry group `S2 x S(n-2)`.

    Eject the last (n-2) variables to the domain and call a
    ternary partial-symmetry solver with symbolic coefficients.

    Examples
    --------
    :: gens = [a,c,d,b,e], sym = "sym", ineqs = [a,b,c,d,e]

    => (a+b)((a-b)2-ab)2+(c+d+e)(a-b)4
    """
    if coeff.nvars < 3:
        return None
    if _nonnegative(coeff, coeff.rep.values()):
        return coeff.rep.as_expr()

    from ..ternary.dense_symmetric import structsos_ternary_dense_partial_symmetric

    solve = partial(structsos_ternary_dense_partial_symmetric, real=real, need_reorder=False)
    if coeff.nvars == 3:
        return solve(coeff)

    gens, tail = coeff.gens[:3], coeff.gens[3:]
    domain = coeff.domain.poly_ring(*tail)
    ring = domain.ring

    def prove_implicit(value: "PolyElement") -> bool:
        # Tail variables are nonnegative, so certify the scalar coefficients.
        return _nonnegative(coeff, value.values())

    def prove(value: "PolyElement") -> Optional["Expr"]:
        return value.as_expr() if prove_implicit(value) else None

    order = PartialOrder(domain, prover=prove, prover_implicit=prove_implicit,
                         wrapper=PartialOrderElement)
    blocks: Dict[int, Dict[_Exponents, "PolyElement"]] = {}
    for powers, value in coeff.rep.items():
        prefix = powers[:3]
        terms = blocks.setdefault(sum(prefix), {})
        if prefix not in terms:
            terms[prefix] = ring.zero
        terms[prefix][powers[3:]] = value

    proof = []
    for terms in blocks.values():
        solution = solve(order.from_dict(terms, gens))
        if solution is not None:
            proof.append(solution)
            continue

        # Individual parameter monomials may need different square shifts.
        # Solve their ternary coefficients over the original scalar domain.
        slices: Dict[_Exponents, Dict[_Exponents, Any]] = {}
        for prefix, parameter in terms.items():
            for powers, value in parameter.items():
                slices.setdefault(powers, {})[prefix] = value
        for powers, scalar_terms in slices.items():
            solution = solve(coeff.from_dict(scalar_terms, gens))
            if solution is None:
                return None
            proof.append(Mul(*(x**k for x, k in zip(tail, powers)))*solution)
    return Add(*proof)
