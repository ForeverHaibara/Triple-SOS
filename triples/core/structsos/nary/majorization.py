"""Dominance transfers and convexity along the chain of hook partitions.

Decompose coefficients indexed by partitions of a fixed degree. The caller
chooses the basis, supplies the length of the hook chain and renders the
result as a polynomial certificate. The same decomposition works for
monomial averages and products of normalized power sums.
"""
from functools import lru_cache
from itertools import accumulate
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

from ....utils.expressions.coeff import PartialOrderElement

if TYPE_CHECKING:
    from ....utils.expressions import Coeff


_Parts = Tuple[int, ...]
_Weights = Dict[_Parts, Any]
# (i, j, tail) records the unit transfer (i, j) -> (i-1, j+1).
_Transfers = Dict[Tuple[int, int, _Parts], Any]
# (m, j, value) encodes value times the second difference at H_(j+1),
# with m = d-j-2 the exponent of the marked variable.
HookSecondDifferences = List[Tuple[int, int, Any]]


class HookDecomposition(NamedTuple):
    """Unit transfers, weighted hook second differences and positive terms."""
    transfers: _Transfers
    second_differences: HookSecondDifferences
    positive: _Weights


def _match(coeff: "Coeff", supply: _Weights, demand: _Weights) -> Optional[Dict[_Parts, _Weights]]:
    """Match nonhooks, leaving unmatched weights in supply and demand.

    A donor with first part a can reach hook p = d-a+1. A recipient of
    length q can be reached from hook q. A direct match saves one unit
    of *every* hook difference D_k with q <= k < p. Skip p <= q, where
    going through the hooks already works.

    Process decreasing p, augmenting to the smallest reachable q. This
    maximizes the saving simultaneously at every cut k. Indeed, while
    p > k we maintain a maximum matching to q <= k. An augmenting path
    ending there cannot pass through a matched q' > k: its suffix would
    already augment the previous matching. Once no such endpoint is
    reachable the cut is saturated to its maximum. Later donors p <= k
    can only end at q <= k, and by the same suffix argument cannot
    displace a match across the cut.

    The first donor can serve either target. Reroute one unit to the
    longer target so the second donor can serve the shorter one.

    >>> from sympy import QQ
    >>> from sympy.abc import a, b, c, d, e
    >>> from triples.utils.expressions import Coeff
    >>> coeff = Coeff((a**11).as_poly(a, b, c, d, e, domain=QQ))
    >>> high, other = (4, 4, 2, 1), (5, 2, 2, 2)
    >>> short, long = (4, 3, 2, 2), (4, 4, 1, 1, 1)
    >>> flow = _match(coeff, {high: QQ(3), other: QQ(1)}, {short: QQ(2), long: QQ(2)})
    >>> flow == {short: {high: 1, other: 1}, long: {high: 2}}
    True

    Here rerouting would increase the matched mass but lose a unit at D_4.

    >>> coeff = Coeff((a**9).as_poly(a, b, c, d, e, domain=QQ))
    >>> high, other = (4, 3, 2), (6, 2, 1)
    >>> short, long = (3, 3, 3), (3, 2, 2, 1, 1)
    >>> flow = _match(coeff, {high: QQ.one, other: QQ.one}, {short: QQ.one, long: QQ.one})
    >>> flow == {short: {high: 1}, long: {}}
    True
    """
    zero = coeff.domain.zero
    flow: Dict[_Parts, _Weights] = {low: {} for low in demand}
    if not demand:
        return flow
    degree = coeff.total_degree()
    targets = sorted(demand, key=len)
    prefixes = {low: tuple(accumulate(low)) for low in targets}

    @lru_cache(None)
    def neighbors(high: _Parts) -> List[_Parts]:
        prefix = tuple(accumulate(high))
        return [low for low in targets if len(low) <= degree-high[0]
                and all(a >= b for a, b in zip(prefix, prefixes[low]))]

    for source in sorted(supply):
        while supply[source]:
            # Forward arcs have unlimited capacity. Reverse arcs can undo
            # a previous choice, up to the amount already assigned.
            queue = [source]
            parent = {source: source}
            # Bound the entire path by the first donor, even on rerouting.
            limit = degree-source[0]+1
            end = None
            for high in queue:
                for low in neighbors(high):
                    if len(low) >= limit:
                        break
                    if low in parent:
                        continue
                    parent[low] = high
                    if demand[low]:
                        limit, end = len(low), low
                        break
                    for other in flow[low]:
                        if other not in parent:
                            parent[other] = low
                            queue.append(other)
            if end is None:
                break
            capacities = [supply[source], demand[end]]
            low = end
            while parent[low] != source:
                high = parent[low]
                low = parent[high]
                capacities.append(flow[low][high])
            amount = min(capacities, key=coeff.wrap)
            # A custom coefficient order need not be total.
            if not all(coeff.prove_implicit(v-amount) for v in capacities):
                return None
            supply[source] -= amount
            demand[end] -= amount
            low = end
            while True:
                high = parent[low]
                flow[low][high] = flow[low].get(high, zero) + amount
                if high == source:
                    break
                low = parent[high]
                flow[low][high] -= amount
                if not flow[low][high]:
                    del flow[low][high]
    return flow


def _transfer(transfers: _Transfers, high: _Parts, low: _Parts, weight: Any) -> None:
    """Move surplus units to successive deficits of a dominated partition.

    >>> transfers = {}
    >>> _transfer(transfers, (4, 2), (3, 2, 1), 5)
    >>> transfers
    {(4, 0, (2,)): 5}
    """
    slots = list(high) + [0]*(len(low)-len(high))
    i = 0
    for j, target in enumerate(low):
        while slots[j] < target:
            while slots[i] <= low[i]:
                i += 1
            # slots[i] > low[i] >= low[j] > slots[j].
            tail = tuple(v for k, v in enumerate(slots) if v and k != i and k != j)
            key = (slots[i], slots[j], tuple(sorted(tail, reverse=True)))
            transfers[key] = transfers.get(key, 0) + weight
            slots[i] -= 1
            slots[j] += 1


def _split_nonnegative_sequence(values: Sequence[Any]) -> Optional[Tuple[List[Any], List[Any]]]:
    """Split each entry `values[i]` into `sum(steps[:i+1]) + gaps[i]`.

    For totally ordered entries, suffix minima maximize each prefix sum
    of `steps` and minimize every gap. The last gap is zero.
    Return `None` if any required sign cannot be certified.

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
    if any(not (v >= zero) for v in steps + gaps):
        return None
    return steps, gaps


def split_hook(coeff: "Coeff", coordinates: Sequence[Any]) -> Optional[HookDecomposition]:
    """Express a hook combination using nonnegative first and second differences.

    For hook terms H_1, ..., H_L in either basis, set D_s = H_s-H_(s+1)
    and C_s = D_s-D_(s+1). The input lists coefficients in
    the basis `C_1, ..., C_(L-2), D_(L-1)`. Suffix minima give the cumulative
    coefficients of `D_s` and minimize the coefficients of `C_s`.

    The coordinates `(3, 1, 2)` give `D_1 + D_3 + 2*C_1` in degree four.

    >>> from sympy import QQ
    >>> from sympy.abc import a, b, c, d
    >>> from triples.utils.expressions import Coeff
    >>> coeff = Coeff((a**4).as_poly(a, b, c, d, domain='QQ'))
    >>> transfers, second_differences, _ = split_hook(coeff, [QQ(3), QQ(1), QQ(2)])
    >>> transfers == {(4, 0, ()): 1, (2, 0, (1, 1)): 1}
    True
    >>> second_differences == [(2, 0, QQ(2))]
    True
    """
    split = _split_nonnegative_sequence([coeff.wrap(value) for value in coordinates])
    if split is None:
        return None
    steps, gaps = split
    d = coeff.total_degree()
    transfers: _Transfers = {}
    second_differences: HookSecondDifferences = []
    for j, (step, second_difference) in enumerate(zip(steps, gaps)):
        if isinstance(step, PartialOrderElement):
            step = step.arg
        if isinstance(second_difference, PartialOrderElement):
            second_difference = second_difference.arg
        if step:
            transfers[d-j, 0, (1,)*j] = step
        if second_difference:
            second_differences.append((d-j-2, j, second_difference))
    return HookDecomposition(transfers, second_differences, {})


def decompose_partitions(
    coeff: "Coeff", terms: Iterable[Tuple[_Parts, Any]], length: int,
) -> Optional[HookDecomposition]:
    """Reduce to hook coordinates, unit transfers and positive summands.

    H_s has parts (d-s+1, 1,...,1). Route each unmatched term through
    its nearest comparable hook. For d > n some donors cannot reach any
    hook of length <= n. Their unmatched mass must be left as positive
    summands. The cut at k = n minimizes this mass too.

    Supply each partition once, in descending order of its positive
    parts. Here C_1 is combined with a single transfer from 222 to 2211.

    >>> from sympy.abc import a, b, c, d, e
    >>> from triples.utils.expressions import Coeff
    >>> coeff = Coeff((a**6).as_poly(a, b, c, d, e, domain='QQ'))
    >>> terms = {(6,): 1, (5, 1): -2, (4, 1, 1): 1, (2, 2, 2): 1, (2, 2, 1, 1): -1}
    >>> result = decompose_partitions(coeff, terms.items(), 5)
    >>> result.second_differences == [(4, 0, 1)] and result.transfers == {(2, 0, (2, 2)): 1}
    True
    >>> decompose_partitions(coeff, [((3, 1, 1, 1), 1), ((2, 2, 2), -1)], 5) is None
    True
    """
    d = coeff.total_degree()
    zero = coeff.domain.zero
    hooks = [zero]*(length+1)
    supply: _Weights = {}
    demand: _Weights = {}
    for parts, v in terms:
        if len(parts) == 1 or parts[1] == 1:
            hooks[len(parts)] += v
        elif coeff.prove_implicit(v):
            supply[parts] = v
        elif coeff.prove_implicit(-v):
            demand[parts] = -v
        else:
            return None

    flow = _match(coeff, supply, demand)
    if flow is None:
        return None
    positive: _Weights = {}
    for parts, v in supply.items():
        p = d-parts[0]+1
        if p <= length:
            hooks[p] += v
        elif v:
            positive[parts] = v
    for parts, v in demand.items():
        hooks[len(parts)] -= v

    surplus = sum(hooks, zero)
    if not coeff.prove_implicit(surplus):
        return None
    if surplus:
        positive[(d-length+1,)+(1,)*(length-1)] = surplus
    coordinates = list(accumulate(accumulate(hooks[1:length])))
    split = split_hook(coeff, coordinates)
    if split is None:
        return None

    transfers = split.transfers
    for low, donors in flow.items():
        for high, v in donors.items():
            _transfer(transfers, high, low, v)
        if demand[low]:
            _transfer(transfers, (d-len(low)+1,)+(1,)*(len(low)-1), low, demand[low])
    for high, v in supply.items():
        if v and d-high[0] < length:
            _transfer(transfers, high, (high[0],)+(1,)*(d-high[0]), v)
    return HookDecomposition(transfers, split.second_differences, positive)
