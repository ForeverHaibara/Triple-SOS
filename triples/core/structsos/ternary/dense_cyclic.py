from functools import lru_cache
from typing import TYPE_CHECKING, Tuple, List, Optional, Any

from sympy import Add, Poly, QQ
try:
    from sympy.external.gmpy import lcm
except ImportError:
    from math import gcd
    lcm = lambda a, b: a//gcd(a, b)*b


if TYPE_CHECKING:
    from typing import Dict

    from sympy import Expr

    from ....utils.expressions import Coeff

    Monomial = Tuple[int, int, int]
    Direction = Tuple[Tuple[Monomial, int], ...]


_MAX_LIFT_LIMIT = 3
_MAX_SYMMETRIC_SOLVES = 3


def _square_terms(i: int, j: int, k: int):
    """Terms of a^i b^j c^k (a-b)^2 before cyclic summation."""
    return ((i+2, j, k), 1), ((i+1, j+1, k), -2), ((i, j+2, k), 1)


def _subtract_square(rem: dict, m: Monomial, v):
    for (r, s, t), w in _square_terms(*m):
        delta = v*w
        for key in ((r, s, t), (s, t, r), (t, r, s)):
            rem[key] = rem.get(key, 0) - delta


def _strict_partitions(d: int):
    """`x + y + z == d`, `x > y > z`"""
    for span in range(d, 1, -1):
        for z in range((d-span)//3 + 1):
            x, y = z+span, d-span-2*z
            if x > y > z:
                yield x, y, z


def _cyclic_sweep(terms, partitions, adaptive: bool = True):
    """Cancel the orbit differences in decreasing order of largest minus smallest exponent."""
    rem = terms.copy()
    weights = {}

    for x, y, z in partitions:
        v = rem.get((x, y, z), 0) - rem.get((y, x, z), 0)
        if not v:
            continue
        # B(z,x-2,y) contributes +1 at (x,y,z). Both other terms have
        # strictly smaller span. The adjacent pairs work too for gaps >= 3.
        if x-z >= 3:
            choices = [(z, x-2, y)]
            if adaptive and x-y >= 3:
                choices.append((x-2, y, z))
            if adaptive and y-z >= 3:
                choices.append((y-2, z, x))
        else:
            # (z+2,z+1,z): the first two terms are opposite orbits,
            # giving 1-(-2) = 3. The last term has two equal exponents.
            choices = [(z, z+1, z)]
            if adaptive and z:
                choices.append((z-1, z, x))
            v /= 3

        if v < 0:
            v = -v
            choices = [(j, i, k) for i, j, k in choices]
        elif not v > 0:
            return None

        if len(choices) > 1:
            # Among multiple choices,
            # prefer the largest decrease in the sum of absolute coefficients.
            def score(m):
                return sum(abs(rem.get(t, 0)) - abs(rem.get(t, 0) - v*w)
                           for t, w in _square_terms(*m))

            i, j, k = max(choices, key=score)
        else:
            i, j, k = choices[0]
        weights[i, j, k] = v
        _subtract_square(rem, (i, j, k), v)
    return weights, rem


@lru_cache(maxsize=8)
def _kernel_directions(d: int):
    """Integer changes of signed weights preserving all orbit differences D.

    Store only i > j, using -B(i,j,k) to represent B(j,i,k) modulo symmetric
    forms. Build a triangular lift of -3 times each unit difference, then
    cancel D of every nonpivot square with these lifts.
    """
    lifts: Dict[Monomial, Direction] = {}

    def eliminate(m):
        row = {m: 3}
        for (i, j, k), w in _square_terms(*m):
            sign = (i-j)*(i-k)*(j-k)
            if not sign:
                continue
            p = tuple(sorted((i, j, k), reverse=True))
            if sign < 0:
                w = -w
            for key, c in lifts.get(p, ()):
                row[key] = row.get(key, 0) + w*c
        return tuple((key, c) for key, c in row.items() if c)

    for x, y, z in reversed(list(_strict_partitions(d))):
        # The pivot contributes -1 (or -3 at span two). Only differences
        # of smaller span have lifts at this point.
        if x-z == 2:
            lifts[x, y, z] = (((z+1, z, z), 1),)
        else:
            lifts[x, y, z] = eliminate((x-2, z, y))

    directions = []
    for i in range(1, d-1):
        for j in range(min(i, d-1-i)):
            row = eliminate((i, j, d-2-i-j))
            if not row:
                continue
            # Even the last pivot divides exactly: when 3 divides d, i-j
            # mod 3 is cyclically invariant and its second difference is zero.
            assert all(c % 3 == 0 for _, c in row)
            directions.append(tuple((m, c//3) for m, c in row))
    return tuple(sorted(directions, key=len))


def _median_step(w: dict, d: List[Tuple[Any, Any]], p: dict, N = 0):
    """
    Minimize `sum_t p_m |w_m + t*d_m|`. If `N != 0` is provided,
    the result is rounded to the nearest multiple of `1/N`.
    """
    # Each summand has breakpoint -w_m/c_m and slope magnitude p_m*|c_m|.
    points = [(-w[m]/c if m in w else 0, p[m]*abs(c))
              for m, c in d]
    total = sum(q for _, q in points)
    if 2*sum(q for x, q in points if not x) >= total:
        return 0
    acc = 0
    for t, q in sorted(points):
        acc += q
        if 2*acc > total or (2*acc == total and t >= 0):
            break
    if not t or N is None:
        return t

    # Steps on the 1/N input grid keep denominators dividing 3N, including
    # the span-two pivot. Try both neighbours and prefer no change on ties.
    def cost(s):
        return sum(q*abs(s-x) for x, q in points)

    n = int(t.numerator)*N // int(t.denominator)
    return min((QQ.zero, QQ(n, N), QQ(n+1, N)), key=cost)


def _adjust_weights(coeff: 'Coeff', base, d: int, lo: int, hi: int):
    """
    Try two short coordinate descents starting from the fixed sweep.
    """
    signed = {}
    for (i, j, k), v in base.items():
        if i > j:
            signed[i, j, k] = v
        else:
            signed[j, i, k] = -v

    scale = 0
    if coeff.domain.is_QQ:
        scale = 1
        for v in coeff.rep.values():
            scale = lcm(scale, v.denominator)
            if scale > 1073741824:
                scale = 0
                break

    low, high = min(coeff.keys())[0], max(coeff.keys())[0]
    directions = _kernel_directions(d)
    columns = {m for direction in directions for m, _ in direction}
    for edge in (4, 0):
        # Penalize going outside the axis or polynomial support. First try
        # conserving the two extreme axis coefficients as well.
        prices = {}
        for i, j, k in columns:
            if j < lo or i > hi or not low <= k <= high:
                prices[i, j, k] = 1000
            else:
                prices[i, j, k] = 1 + edge*((j == lo) + (i == hi))
        weights = signed.copy()
        for _ in range(2):
            changed = False
            for direction in directions:
                t = _median_step(weights, direction, prices, N=scale)
                if not t:
                    continue
                changed = True
                for m, c in direction:
                    weights[m] = weights.get(m, 0) + t*c
                    if not weights[m]:
                        del weights[m]
            if not changed:
                break
        if weights == signed:
            continue
        positive = {}
        for (i, j, k), v in weights.items():
            if v > 0:
                positive[i, j, k] = v
            elif v < 0:
                positive[j, i, k] = -v
            else:
                break
        else:
            yield positive


def _lift_powers(coeff: 'Coeff', q: Poly, budget, moment, limit=_MAX_LIFT_LIMIT):
    """
    Screen powers of `a+b+c` before expanding the lifted polynomial.
    Skip powers that are not feasible.
    """
    lo, hi = q.EM()[0], q.degree()

    # Multiplication by a+b+c triples both the moment and budget, and
    # increases hi by one. Each B contributes -6(i-j) to the moment.
    if not moment > 6*(hi-lo)*budget:
        yield 0
    if limit < 1 or moment > 6*(hi+limit-lo)*budget:
        return

    # At an unequal positive boundary zero every B must contain abc.
    # Such columns cannot account for an asymmetric boundary.
    edge = [(i, j, v) for (i, j, k), v in coeff.rep.items() if not k]
    if any(v != coeff.rep.get((j, i, 0), 0) for i, j, v in edge):
        for a, b in ((1, 2), (2, 1), (1, 3), (3, 1)):
            if not sum(v*a**i*b**j for i, j, v in edge):
                return

    # At t=a/b, sum w*(t^i+t^j) <= q(t)*(t+2)^r. For a fixed gap
    # |i-j| the cheapest pair touches lo or hi+r. Clear denominators
    # by multiplying by b^(hi+r). Test the largest power first since
    # multiplying any feasible decomposition by a+b+c preserves feasibility.
    first = 1
    while moment > 6*(hi+first-lo)*budget:
        first += 1
    for a, b in ((1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2), (4, 5), (5, 4)):
        value = coeff.wrap(q.rep.eval(q.domain(a)/b) * b**hi)
        if not value > 0:
            return
        if not moment:
            continue
        for r in range(limit, first-1, -1):
            bound = 6*value*(a+2*b)**r
            cost = moment*3**r
            end = hi+r if a < b else lo
            other = range(lo, hi+r) if a < b else range(lo+1, hi+r+1)
            base = a**end*b**(hi+r-end)
            if not any(cost*(base + a**j*b**(hi+r-j)) <= bound*abs(end-j) for j in other):
                first = r+1
                if first > limit:
                    return
                break
    yield from range(first, limit+1)


def _cyclic_candidates(coeff, terms, partitions, lo, hi):
    # Keep the fixed sweep even when its remainder fails the axis test.
    base = _cyclic_sweep(terms, partitions, adaptive=False)
    yield base
    yield _cyclic_sweep(terms, partitions, adaptive=True)
    # The cached direction table takes O(d^3) space.
    d = coeff.total_degree()
    if d <= 32 and base and base[0]:
        for weights in _adjust_weights(coeff, base[0], d, lo, hi):
            yield weights, None


def structsos_ternary_dense_cyclic(coeff: 'Coeff', real: int = 1) -> Optional['Expr']:
    """
    Reduce a centred ternary cyclic form to a symmetric form.

    Write `B(i,j,k) = sum_cyc a^i b^j c^k (a-b)^2`. For `x > y > z` let `D(x,y,z)`
    be the coefficient of (x,y,z) minus that of (y,x,z). Swapping i and j
    negates all D's of B, so triangular elimination always uses nonnegative
    weights. Try the widest pair first, then choose pairs by local cancellation.
    If both fail, try reducing the weighted sum of absolute coefficients
    along kernel directions. The symmetric remainder still needs a proof.

    Try the original degree first, then multiply by (a+b+c)^r for r <= 3.
    Allow three symmetric remainder solves across all lifts.

    ### Moment

    The moment is the value `M(f) = 2(f(a,b,c)-f(b,a,c))/((a-b)(a-c)(b-c)), (a,b,c)->(1,1,1)`.
    Each `B(i,j,k)` contributes `-6(i-j)` to the moment.

    Examples
    --------
    => s(3a6b3-2a6bc2+3a6c3-2a5b3c-2a5c4-2a4b2c3+2a3b3c3)

    => s(a7b-a4b3c+sqrt(2)b4c2(a-b)2)

    => s((a-b)2(a9b+a3b6c+ab4c5))

    => s((a-b)2(bc4+b2c3))

    => s((a-b)2(b2c5+b3c4))

    => (s(a2c))3(s(a))3-243p(a3)(s(a3))

    => s(a7b3+a7c3+a6b4-a6c4-a6b3c-a6bc3)
    """
    d = coeff.total_degree()
    if real >= 2 or d < 3 or coeff.domain.is_Composite:
        return None

    # q(t) = f(1,1,t)/(t-1)^2. Each B costs t^i+t^j on this axis.
    axis_poly = coeff.from_rep(coeff.rep.evaluate(0, 1).evaluate(0, 1)).as_poly()
    t, K = axis_poly.gen, axis_poly.domain
    q, axis_rem = axis_poly.div(Poly([1, -2, 1], t, domain=K))
    if not axis_rem.is_zero or q.is_zero:
        return None
    budget = coeff.wrap(q.rep.eval(K.one)) / 2
    if not budget > 0:
        return None
    lo, hi = q.EM()[0], q.degree()
    if coeff.wrap(q.rep.nth(lo)) < 0 or coeff.wrap(q.rep.LC()) < 0:
        return None

    from .solver import _structural_sos_3vars_cyclic

    terms = {m: coeff.wrap(v) for m, v in coeff.rep.items()}
    partitions = list(_strict_partitions(d))
    diffs = [terms.get((x, y, z), 0) - terms.get((y, x, z), 0) for x, y, z in partitions]
    if not any(diffs):
        return None
    moment = sum(v*(x-y)*(y-z)*(x-z) for (x, y, z), v in zip(partitions, diffs) if v)
    linear = Poly([1, 2], t, domain=K)
    remaining = _MAX_SYMMETRIC_SOLVES
    for r in _lift_powers(coeff, q, budget, abs(moment)):
        current = coeff
        if r:
            current = coeff.from_rep(coeff.rep * sum(coeff.ring.gens)**r)
            terms = {m: coeff.wrap(v) for m, v in current.rep.items()}
            partitions = list(_strict_partitions(d+r))
            diffs = [terms.get((x, y, z), 0) - terms.get((y, x, z), 0) for x, y, z in partitions]

        # A single B contributes at most 3 to one |D| and 4 in total.
        mass = budget*3**r
        sizes = [abs(v) for v in diffs if v]
        if max(sizes, default=0) > 3*mass or sum(sizes) > 4*mass:
            continue

        lifted = q * linear**r
        # Index by exponent for in-place subtraction of each candidate's weights.
        lifted_coeffs = [coeff.wrap(v) for v in reversed(lifted.rep.to_list())]
        lifted_coeffs.extend([coeff.convert(0)] * (d+r+1-len(lifted_coeffs)))
        seen = []
        for result in _cyclic_candidates(current, terms, partitions, lo, hi+r):
            if result is None:
                continue
            weights, rem = result
            if not weights or weights in seen:
                continue
            seen.append(weights)
            axis = lifted_coeffs.copy()
            for (i, j, _), v in weights.items():
                axis[i] -= v
                axis[j] -= v
            axis = [v for v in axis if v]
            if axis and (axis[0] < 0 or axis[-1] < 0 or sum(axis) < 0):
                continue
            if rem is None:
                rem = terms.copy()
                for m, v in weights.items():
                    _subtract_square(rem, m, v)
            remainder = current.from_dict(rem)
            sol = 0
            if remainder:
                # Rounding in RR may spoil exact cancellation.
                if not remainder.is_symmetric():
                    continue
                if r:
                    points = ((1, 1, 2), (2, 2, 1), (1, 1, 3), (3, 3, 1), (2, 1, 0),
                              (1, 2, 3), (1, 2, 4), (1, 1, 6), (6, 6, 1))
                    if any(coeff.wrap(remainder.rep(*point)) < 0 for point in points):
                        continue
                    remaining -= 1
                sol = _structural_sos_3vars_cyclic(remainder, real=real)
                if sol is None:
                    if not remaining:
                        return None
                    continue
            a, b, c = coeff.gens
            CyclicSum = coeff.cyclic_sum
            h = Add(*(v*a**i*b**j*c**k for (i, j, k), v in weights.items()))
            return (CyclicSum(h*(a-b)**2) + sol) / CyclicSum(a)**r
    return None
