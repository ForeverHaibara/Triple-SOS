from itertools import accumulate
from typing import TYPE_CHECKING, Optional

from sympy import Add

if TYPE_CHECKING:
    from sympy import Expr

    from ....utils.expressions import Coeff


def _square_terms(i: int, j: int, k: int):
    """Terms of a^i b^j c^k (a-b)^2 before cyclic summation."""
    return ((i+2, j, k), 1), ((i+1, j+1, k), -2), ((i, j+2, k), 1)


def _cyclic_sweep(terms, partitions, axis, adaptive: bool = True):
    """Cancel the orbit differences in decreasing order of largest minus smallest exponent."""
    rem = terms.copy()
    q = axis.copy()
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
        q[i] -= v
        q[j] -= v
        for (r, s, t), w in _square_terms(i, j, k):
            delta = v*w
            for m in ((r, s, t), (s, t, r), (t, r, s)):
                rem[m] = rem.get(m, 0) - delta

    # Necessary conditions at t = 1, 0+ and infinity for the remaining axis.
    q = [v for v in q if v]
    if q and (q[0] < 0 or q[-1] < 0 or sum(q) < 0):
        return None
    return weights, rem


def structsos_ternary_dense_cyclic(coeff: 'Coeff', real: int = 1) -> Optional['Expr']:
    """
    Reduce a centred ternary cyclic form to a symmetric form of the same degree.

    Write `B(i,j,k) = sum_cyc a^i b^j c^k (a-b)^2`. For `x > y > z` let `D(x,y,z)`
    be the coefficient of (x,y,z) minus that of (y,x,z). Swapping i and j
    negates all D's of B, so triangular elimination always uses nonnegative
    weights. Try the widest pair first, then choose pairs by local cancellation.
    In either case the symmetric remainder still needs a proof.

    Examples
    --------
    => s(3a6b3-2a6bc2+3a6c3-2a5b3c-2a5c4-2a4b2c3+2a3b3c3)

    => s(a7b-a4b3c+sqrt(2)b4c2(a-b)2)

    => s((a-b)2(a9b+a3b6c+ab4c5))
    """
    d = coeff.total_degree()
    if real >= 2 or d < 3 or coeff.domain.is_Composite:
        return None

    terms = {m: coeff.wrap(v) for m, v in coeff.rep.items()}
    # q(t) = f(t,1,1)/(t-1)^2. Each B costs t^i+t^j on this axis.
    q = [coeff.wrap(coeff.domain.zero)] * (d+1)
    for (i, _, _), v in terms.items():
        q[i] += v
    for _ in range(2):
        q = list(accumulate(q))
        if q.pop():
            return None
    budget = sum(q) / 2
    if not budget > 0:
        return None
    lo = next(i for i, v in enumerate(q) if v)
    hi = max(i for i, v in enumerate(q) if v)
    if q[lo] < 0 or q[hi] < 0:
        return None

    # Total weight <= budget, with lo <= i,j <= hi. A single B contributes
    # at most 3 to any |D| and -6(i-j) to the Vandermonde-weighted sum of D.
    partitions = []
    moment = 0
    for span in range(d, 1, -1):
        for z in range((d-span)//3 + 1):
            x, y = z+span, d-span-2*z
            if not x > y > z:
                continue
            partitions.append((x, y, z))
            diff = terms.get((x, y, z), 0) - terms.get((y, x, z), 0)
            if not diff:
                continue
            if abs(diff) > 3*budget:
                return None
            moment += diff*(x-y)*(y-z)*span
    if abs(moment) > 6*(hi-lo)*budget:
        return None

    from .solver import _structural_sos_3vars_cyclic

    previous = None
    for adaptive in (False, True):
        result = _cyclic_sweep(terms, partitions, q, adaptive=adaptive)
        if result is None:
            continue
        weights, rem = result
        if not weights or weights == previous:
            continue
        previous = weights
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
