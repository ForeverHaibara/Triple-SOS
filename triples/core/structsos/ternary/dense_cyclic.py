from functools import lru_cache
from itertools import accumulate
from math import gcd
from typing import TYPE_CHECKING, Tuple, List, Optional, Any

from sympy import Add, QQ

if TYPE_CHECKING:
    from typing import Dict

    from sympy import Expr

    from ....utils.expressions import Coeff

    Monomial = Tuple[int, int, int]
    Direction = Tuple[Tuple[Monomial, int], ...]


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
            # Prefer the largest decrease in the sum of absolute coefficients.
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


def _median_step(w: dict, d: List[Tuple[Any, Any]], p: dict, N=None):
    """
    Minimize `sum_t p_m |w_m + t*d_m|`. If `N` is provided,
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
    """Try two short coordinate descents starting from the fixed sweep."""
    signed = {}
    for (i, j, k), v in base.items():
        if i > j:
            signed[i, j, k] = v
        else:
            signed[j, i, k] = -v

    scale = None
    if coeff.domain.is_QQ:
        scale = 1
        for v in coeff.rep.values():
            n = int(v.denominator)
            scale = scale // gcd(scale, n) * n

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
                t = _median_step(weights, direction, prices, scale)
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


def structsos_ternary_dense_cyclic(coeff: 'Coeff', real: int = 1) -> Optional['Expr']:
    """
    Reduce a centred ternary cyclic form to a symmetric form of the same degree.

    Write `B(i,j,k) = sum_cyc a^i b^j c^k (a-b)^2`. For `x > y > z` let `D(x,y,z)`
    be the coefficient of (x,y,z) minus that of (y,x,z). Swapping i and j
    negates all D's of B, so triangular elimination always uses nonnegative
    weights. Try the widest pair first, then choose pairs by local cancellation.
    If both fail, try reducing the weighted sum of absolute coefficients
    along kernel directions. The symmetric remainder still needs a proof.

    Examples
    --------
    => s(3a6b3-2a6bc2+3a6c3-2a5b3c-2a5c4-2a4b2c3+2a3b3c3)

    => s(a7b-a4b3c+sqrt(2)b4c2(a-b)2)

    => s((a-b)2(a9b+a3b6c+ab4c5))

    => s((a-b)2(bc4+b2c3))

    => s((a-b)2(b2c5+b3c4))

    => (s(a2c))3(s(a))3-243p(a3)(s(a3))
    """
    d = coeff.total_degree()
    if real >= 2 or d < 3 or coeff.domain.is_Composite:
        return None

    # q(t) = f(1,1,t)/(t-1)^2. Each B costs t^i+t^j on this axis.
    q = coeff.rep.evaluate(0, 1).evaluate(0, 1).to_dense()
    if len(q) < 3:
        return None
    q.reverse()
    for _ in range(2):
        q = list(accumulate(q))
        if q.pop():
            return None
    budget = coeff.wrap(sum(q)) / 2
    if not budget > 0:
        return None
    lo = next(i for i, v in enumerate(q) if v)
    hi = len(q) - 1
    if coeff.wrap(q[lo]) < 0 or coeff.wrap(q[hi]) < 0:
        return None

    # Total weight <= budget, with lo <= i,j <= hi. A single B contributes
    # at most 3 to any |D| and -6(i-j) to the Vandermonde-weighted sum of D.
    terms = {m: coeff.wrap(v) for m, v in coeff.rep.items()}
    partitions = list(_strict_partitions(d))
    moment = 0
    for x, y, z in partitions:
        diff = terms.get((x, y, z), 0) - terms.get((y, x, z), 0)
        if not diff:
            continue
        if abs(diff) > 3*budget:
            return None
        moment += diff*(x-y)*(y-z)*(x-z)
    if abs(moment) > 6*(hi-lo)*budget:
        return None

    from .solver import _structural_sos_3vars_cyclic

    def candidates():
        # Keep the fixed sweep even when its remainder fails the axis test.
        base = _cyclic_sweep(terms, partitions, adaptive=False)
        yield base
        yield _cyclic_sweep(terms, partitions, adaptive=True)
        # The cached direction table takes O(d^3) space.
        if d <= 32 and base and base[0]:
            for weights in _adjust_weights(coeff, base[0], d, lo, hi):
                yield weights, None

    # Pad q to degree d.
    q = [coeff.wrap(v) for v in q] + [coeff.convert(0)] * (d+1-len(q))
    seen = []
    for result in candidates():
        if result is None:
            continue
        weights, rem = result
        if not weights or weights in seen:
            continue
        seen.append(weights)
        axis = q.copy()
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
        remainder = coeff.from_dict(rem)
        sol = 0
        if remainder:
            # Never recurse on a nonsymmetric form of the same degree, even
            # if rounding in RR spoils exact cancellation.
            if not remainder.is_symmetric():
                continue
            sol = _structural_sos_3vars_cyclic(remainder, real=real)
            if sol is None:
                continue
        a, b, c = coeff.gens
        h = Add(*(v*a**i*b**j*c**k for (i, j, k), v in weights.items()))
        return coeff.cyclic_sum(h*(a-b)**2) + sol
    return None
