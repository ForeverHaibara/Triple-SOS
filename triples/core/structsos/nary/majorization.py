"""Dominance transfers and projection onto descending chains of partitions.

Decompose coefficients indexed by partitions of a fixed degree. The caller
chooses the basis, supplies the length of the hook chain and renders the
result as a polynomial certificate. Projection uses only dominance. The
remaining chain can be tested by discrete convexity or a stronger
criterion specific to the chosen basis. Supply ordered scalar weights
throughout, with no conversion to or from polynomial coefficients.
"""
from collections import Counter
from functools import lru_cache
from itertools import accumulate
from typing import (
    Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, TypeVar
)

_U = TypeVar('_U')
_V = TypeVar('_V')
Parts = Tuple[int, ...]
Terms = Dict[Parts, Any]
# A dominance comparison can stand for many unit transfers.
Move = Tuple[Parts, Parts, Any]
# (i, j, tail) records the unit transfer (i, j) -> (i-1, j+1).
Transfers = Dict[Tuple[int, int, Parts], Any]
# (order, index, weight) denotes weight * D**order G[index].
Differences = List[Tuple[int, int, Any]]
# Raw chain coefficients, comparisons and unmatched supply.
Projection = Tuple[List[Any], List[Tuple[_U, _U, Any]], Dict[_U, Any]]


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


def max_weight_bipartite_flow(
    edges: Iterable[Tuple[_U, _V]], a: Dict[_U, Any], b: Dict[_V, Any],
    p: Dict[_U, int], q: Dict[_V, int],
) -> Optional[Dict[Tuple[_U, _V], Any]]:
    """Find a maximum-weight fractional matching on a bipartite graph.

    Given edges E, nonnegative vertex capacities a, b and integer positions
    p, q on the left and right respectively, solve
    ```
        maximize  sum((p[i] - q[j]) * x[i,j] for (i,j) in E)
        subject to  sum_j x[i,j] <= a[i]  for every i,
                    sum_i x[i,j] <= b[j]  for every j,
                    x[i,j] >= 0           for every edge.
    ```
    The same solution simultaneously maximizes, for every integer k,
    the total flow across the cut at k:
    ```
        R[k] = sum(x[i,j] for (i,j) in E if q[j] <= k < p[i]).
    ```
    Return the nonzero x[i,j] without modifying the inputs, or None if
    a required capacity comparison cannot be established.

    >>> edges = [(0, 0), (0, 1), (1, 0)]
    >>> x = max_weight_bipartite_flow(edges,
    ... {0: 3, 1: 1}, {0: 2, 1: 2}, {0: 8, 1: 7}, {0: 4, 1: 5})
    >>> x == {(0, 0): 1, (1, 0): 1, (0, 1): 2}
    True
    >>> max_weight_bipartite_flow(edges,
    ... {0: 1, 1: 1}, {0: 1, 1: 1}, {0: 6, 1: 4}, {0: 3, 1: 5})
    {(0, 0): 1}
    """
    a, b = a.copy(), b.copy()
    adj: Dict[_U, List[_V]] = {i: [] for i in a}
    flow: Dict[_V, Dict[_U, Any]] = {j: {} for j in b}
    for i, j in edges:
        if p[i] > q[j]:
            adj[i].append(j)
    for row in adj.values():
        row.sort(key=q.__getitem__)

    # Internal rewards cancel on an alternating path. Its gain per unit
    # is p[source] - q[end], so seek the smallest reachable q below p[source].
    for source in sorted(a, key=p.__getitem__, reverse=True):
        while a[source]:
            queue = [source]
            # Separate predecessors allow the two sides to share labels.
            left: Dict[_U, _V] = {}
            right: Dict[_V, _U] = {}
            best = None
            for i in queue:
                for j in adj[i]:
                    if q[j] >= (p[source] if best is None else best[0]):
                        break
                    if j in right:
                        continue
                    right[j] = i
                    if b[j]:
                        best = q[j], j
                        break
                    for other in flow[j]:
                        if other != source and other not in left:
                            left[other] = j
                            queue.append(other)
            if best is None:
                break
            _, end = best

            # Only reverse edges constrain the path between its endpoints.
            caps = [a[source], b[end]]
            j = end
            while right[j] != source:
                i = right[j]
                j = left[i]
                caps.append(flow[j][i])
            amount = min(caps)
            if not all(v >= amount for v in caps):
                return None
            a[source] -= amount
            b[end] -= amount
            j = end
            while True:
                i = right[j]
                flow[j][i] = flow[j][i] + amount if i in flow[j] else amount
                if i == source:
                    break
                j = left[i]
                flow[j][i] -= amount
                if not flow[j][i]:
                    del flow[j][i]
    return {(i, j): v for j, row in flow.items() for i, v in row.items()}


def difference_coordinates(values: Sequence[Any], order: int) -> List[Any]:
    """Change coordinates from G[j] to differences D G[j] = G[j] - G[j+1].

    Output the order-th differences left to right, then the rightmost
    difference of each lower order, down to G[-1]. Each summation by
    parts fixes one more boundary coefficient. If all orders through
    the requested one are nonnegative, this triangular basis generates
    their entire cone. Stop at the highest order available.

    >>> difference_coordinates([2, -1, 3], 0)
    [2, -1, 3]
    >>> difference_coordinates([2, -1, 3], 1)
    [2, 1, 4]
    >>> difference_coordinates([1, -3, 3, -1, 0], 3)
    [1, 0, 0, 0, 0]
    >>> difference_coordinates([1, -2, 2, 1], 2)
    [1, 0, 1, 2]
    """
    if order < 0:
        raise ValueError("Difference order must be nonnegative")
    row = list(values)
    for i in range(min(order, len(row)-1)):
        end = len(row)-i
        row[:end] = accumulate(row[:end])
    return row


def split_nonnegative_sequence(values: Sequence[Any]) -> Optional[Tuple[List[Any], List[Any]]]:
    """Split each entry `values[i]` into `sum(steps[:i+1]) + gaps[i]`.

    For totally ordered entries, suffix minima maximize each prefix sum
    of `steps` and minimize every gap. The last gap is zero.
    Return `None` if any required sign cannot be certified.

    >>> split_nonnegative_sequence([5, 3, 2, 4])
    ([2, 0, 0, 2], [3, 1, 0, 0])
    >>> split_nonnegative_sequence([2, -1]) is None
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


def split_differences(
    coordinates: Sequence[Any], order: int,
) -> Optional[Differences]:
    """Decompose the output of difference_coordinates into nonnegative differences.

    A triple (k, j, w) denotes w * D**k G[j] with D G[j] = G[j] - G[j+1].
    Requires all orders from zero through the requested order to be valid.
    At each level, join the right boundary of the next lower order and
    use suffix minima to keep as little weight as possible at this level.
    Return None if a required sign cannot be established.

    >>> row = difference_coordinates([2, -4, 3, -1], 3)
    >>> split_differences(row, 3)
    [(2, 0, 2), (1, 2, 1)]
    >>> split_differences([1, -1], 1) is None
    True
    """
    if order < 0:
        raise ValueError("Difference order must be nonnegative")
    order = min(order, max(0, len(coordinates)-1))
    end = len(coordinates)-order
    row = list(coordinates[:end])
    result: Differences = []
    for k in range(order, 0, -1):
        row.append(coordinates[end])
        end += 1
        split = split_nonnegative_sequence(row)
        if split is None:
            return None
        row, gaps = split
        result.extend((k, j, v) for j, v in enumerate(gaps) if v)
    if not order and not all(v >= 0 for v in row):
        return None
    result.extend((0, j, v) for j, v in enumerate(row) if v)
    return result


def extract_even_differences(values: Sequence[Any]) -> Tuple[int, List[Any]]:
    """Factor a chain combination into an even difference and a shorter row.

    Return (k, row) such that sum(values[j]*G[j]) = sum(row[j]*D**k G[j]).
    Equivalently factor (1-t)**k from the generating polynomial. Both
    boundary coefficients must vanish exactly at each double summation.
    No signs or division are needed, including for a chain with unknown
    odd differences.

    >>> extract_even_differences([1, -4, 6, -4, 1])
    (4, [1])
    >>> extract_even_differences([1, -3, 3, -1])
    (2, [1, -1])
    """
    row = list(values)
    while len(row) >= 3:
        reduced = difference_coordinates(row, 2)
        if reduced[-1] or reduced[-2]:
            break
        row = reduced[:-2]
    return len(values)-len(row), row


def project_chain(
    terms: Iterable[Tuple[_U, Any]], chain: Sequence[_U], dominates: Callable[[_U, _U], bool],
) -> Optional[Projection[_U]]:
    """Project weights on a finite poset onto a strictly descending chain.

    Supply distinct hashable keys, comparable scalar weights, and a reflexive
    order relation. Return (values, moves, remainder) representing the input as
    ```
        sum(values[j]*G[j]) + sum(w*(u-v) for u,v,w in moves)
        + sum(w*u for u,w in remainder.items()).
    ```
    The remainder is unmatched supply. Every move has u >= v and w >= 0.
    All prefix sums of values are maximized simultaneously. Any chain test
    closed under adding adjacent differences and the final element may
    reuse this projection. Return None on an unmet demand or an
    indeterminate comparison.

    >>> project_chain([(12, 3), (2, -1)], [6, 3, 1], lambda a, b: a % b == 0)
    ([2, 0, 0], [(12, 6, 3), (6, 2, 1)], {})
    """
    def bounds(u: _U) -> Tuple[int, int]:
        q = -1
        for j, v in enumerate(chain):
            if dominates(v, u):
                q = j
            if dominates(u, v):
                return j, q
        return len(chain), q

    return _project(terms, len(chain), chain.__getitem__, bounds, dominates)


def _project(
    terms: Iterable[Tuple[_U, Any]], length: int, at: Callable[[int], _U],
    bounds: Callable[[_U], Tuple[int, int]], dominates: Callable[[_U, _U], bool],
) -> Optional[Projection[_U]]:
    """Allow implicit chains with a cheap inverse, e.g. the hook chain.

    p(u) is the first index dominated by u, q(u) the last dominating u.
    The sentinels length and -1 denote unreachable endpoints.
    """
    values: List[Any] = [0]*length
    supply: Dict[_U, Any] = {}
    demand: Dict[_U, Any] = {}
    p: Dict[_U, int] = {}
    q: Dict[_U, int] = {}
    for u, v in terms:
        if not v:
            continue
        i, j = bounds(u)
        if i == j:
            values[i] = v
        elif v >= 0:
            p[u], supply[u] = i, v
        elif -v >= 0:
            q[u], demand[u] = j, -v
        else:
            return None

    # Bypassing the chain improves precisely the prefixes q through p-1.
    # The two extreme cuts handle unreachable demands and stranded supply.
    moves: List[Tuple[_U, _U, Any]] = []
    if supply and demand:
        edges = ((u, v) for u in supply for v in demand if q[v] < p[u] and dominates(u, v))
        flow = max_weight_bipartite_flow(edges, supply, demand, p, q)
        if flow is None:
            return None
        for (u, v), w in flow.items():
            supply[u] -= w
            demand[v] -= w
            moves.append((u, v, w))

    remainder: Dict[_U, Any] = {}
    for u, w in supply.items():
        if w:
            if p[u] == length:
                remainder[u] = w
            else:
                values[p[u]] += w
                moves.append((u, at(p[u]), w))
    for v, w in demand.items():
        if w:
            if q[v] < 0:
                return None
            values[q[v]] -= w
            moves.append((at(q[v]), v, w))
    return values, moves, remainder


def _partition_order() -> Callable[[Parts, Parts], bool]:
    """Cache prefix sums only for the lifetime of a single projection."""
    @lru_cache(None)
    def prefixes(u: Parts) -> Parts:
        return tuple(accumulate(u))

    def dominates(u: Parts, v: Parts) -> bool:
        return all(x >= y for x, y in zip(prefixes(u), prefixes(v)))

    return dominates


def project_partition_chain(
    terms: Iterable[Tuple[Parts, Any]], chain: Sequence[Parts],
) -> Optional[Projection[Parts]]:
    """Project comparable weights on equal-degree partitions ordered by dominance."""
    return project_chain(terms, chain, _partition_order())


def unit_transfers(moves: Iterable[Move]) -> Transfers:
    """Expand comparisons only after the residual chain has a proof."""
    transfers: Transfers = {}
    for high, low, value in moves:
        _transfer(transfers, high, low, value)
    return transfers


def _transfer(transfers: Transfers, high: Parts, low: Parts, weight: Any) -> None:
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


def project_hook(
    terms: Iterable[Tuple[Parts, Any]], degree: int, *, length: Optional[int] = None,
) -> Optional[Projection[Parts]]:
    """Project onto H[j] = (degree-j, 1, ..., 1) with j ones.

    Equivalent to project_partition_chain on the first length hooks.
    The largest part and the number of parts locate both endpoints
    without scanning the chain. Return the full signed row, including
    its diagonal surplus, for the caller's choice of chain test.

    >>> terms = {(6,): 1, (5, 1): -2, (4, 1, 1): 1, (2, 2, 2): 1, (2, 2, 1, 1): -1}
    >>> values, moves, remainder = project_hook(terms.items(), 6, length=5)
    >>> values, unit_transfers(moves), remainder
    ([1, -2, 1, 0, 0], {(2, 0, (2, 2)): 1}, {})
    >>> split_differences(difference_coordinates(values, 2), 2)
    [(2, 0, 1)]
    """
    if length is None:
        length = degree
    if not 1 <= length <= degree:
        return None

    def at(j: int) -> Parts:
        return (degree-j,) + (1,)*j

    def bounds(u: Parts) -> Tuple[int, int]:
        return min(degree-u[0], length), min(len(u), length)-1

    return _project(terms, length, at, bounds, _partition_order())
