"""Dominance transfers and projection onto descending chains of partitions.

Decompose coefficients indexed by partitions of a fixed degree. The caller
chooses the basis, supplies the length of the hook chain and renders the
result as a polynomial certificate. Projection uses only dominance. The
remaining chain can be tested by discrete convexity in either basis, or
by a stronger criterion specific to the chosen basis.
"""
from functools import lru_cache
from itertools import accumulate
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple, TypeVar

from ....utils.expressions.coeff import PartialOrderElement

if TYPE_CHECKING:
    from ....utils.expressions import Coeff


_U = TypeVar('_U')
_V = TypeVar('_V')
_Parts = Tuple[int, ...]
_Weights = Dict[_Parts, Any]
# A dominance comparison can stand for many unit transfers.
_Move = Tuple[_Parts, _Parts, Any]
# (i, j, tail) records the unit transfer (i, j) -> (i-1, j+1).
_Transfers = Dict[Tuple[int, int, _Parts], Any]
# (m, j, value) encodes value times the second difference at H_(j+1),
# with m = d-j-2 the exponent of the marked variable.
HookSecondDifferences = List[Tuple[int, int, Any]]


# Chain coefficients, weighted comparisons and leftover positive terms.
Projection = Tuple[List[Any], List[Tuple[_U, _U, Any]], Dict[_U, Any]]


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


def project_chain(
    terms: Iterable[Tuple[_U, Any]], chain: Sequence[_U], dominates: Callable[[_U, _U], bool],
) -> Optional[Projection[_U]]:
    """Project weights on a finite poset onto a strictly descending chain.

    Supply distinct hashable keys, comparable scalar weights, and a reflexive
    order relation. Return (values, moves, positive) representing the input as
    ```
        sum(values[j]*G[j]) + sum(w*(u-v) for u,v,w in moves)
        + sum(w*u for u,w in positive.items()).
    ```
    Every move has u >= v and w >= 0. All prefixes of values are maximized
    simultaneously. Thus any chain test closed under adding adjacent differences
    and the final element may reuse this projection. Return None on an unmet
    demand or an indeterminate comparison.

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

    positive: Dict[_U, Any] = {}
    for u, w in supply.items():
        if w:
            if p[u] == length:
                positive[u] = w
            else:
                values[p[u]] += w
                moves.append((u, at(p[u]), w))
    for v, w in demand.items():
        if w:
            if q[v] < 0:
                return None
            values[q[v]] -= w
            moves.append((at(q[v]), v, w))
    return values, moves, positive


def _partition_order() -> Callable[[_Parts, _Parts], bool]:
    """Cache prefix sums only for the lifetime of a single projection."""
    @lru_cache(None)
    def prefixes(u: _Parts) -> _Parts:
        return tuple(accumulate(u))

    def dominates(u: _Parts, v: _Parts) -> bool:
        return all(x >= y for x, y in zip(prefixes(u), prefixes(v)))

    return dominates


def _unwrap(value: Any) -> Any:
    return value.arg if isinstance(value, PartialOrderElement) else value


def _raw_projection(
    coeff: "Coeff", result: Optional[Projection[_Parts]],
) -> Optional[Projection[_Parts]]:
    if result is None:
        return None
    values, moves, positive = result
    return (
        [_unwrap(v) if v else coeff.domain.zero for v in values],
        [(u, v, _unwrap(w)) for u, v, w in moves],
        {u: _unwrap(w) for u, w in positive.items()},
    )


def project_partition_chain(
    coeff: "Coeff", terms: Iterable[Tuple[_Parts, Any]], chain: Sequence[_Parts],
) -> Optional[Projection[_Parts]]:
    """Adapt equal-degree partitions and the coefficient order to project_chain."""
    ordered = ((u, coeff.wrap(v)) for u, v in terms)
    return _raw_projection(coeff, project_chain(ordered, chain, _partition_order()))


def unit_transfers(moves: Iterable[_Move]) -> _Transfers:
    """Expand comparisons only after the residual chain has a proof."""
    transfers: _Transfers = {}
    for high, low, value in moves:
        _transfer(transfers, high, low, value)
    return transfers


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


class HookDecomposition(NamedTuple):
    """Unit transfers, weighted hook second differences and positive terms."""
    transfers: _Transfers
    second_differences: HookSecondDifferences
    positive: _Weights


class HookProjection(NamedTuple):
    """Certified terms plus a signed combination of hook differences.

    The last hook's surplus is already in `positive`. The remaining
    coordinates multiply C_1, ..., C_(L-2), D_(L-1) in that order. They
    are the two prefix sums of the hook coefficients, omitting the last
    hook. Keeping them signed lets other chain tests reuse the matching.
    """
    degree: int
    moves: List[_Move]
    positive: _Weights
    coordinates: Tuple[Any, ...]

    def base(self) -> HookDecomposition:
        """Return the terms outside the chain for a separate chain proof."""
        return HookDecomposition(unit_transfers(self.moves), [], self.positive)

    def split(self, coeff: "Coeff") -> Optional[HookDecomposition]:
        """Complete the projection using monotonicity and convexity."""
        chain = split_hook(coeff, self.coordinates, degree=self.degree)
        if chain is None:
            return None
        for high, low, value in self.moves:
            _transfer(chain.transfers, high, low, value)
        return HookDecomposition(chain.transfers, chain.second_differences, self.positive)


def split_hook(
    coeff: "Coeff", coordinates: Sequence[Any], *, degree: Optional[int] = None,
) -> Optional[HookDecomposition]:
    """Express a hook combination using nonnegative first and second differences.

    For hook terms H_1, ..., H_L in either basis, set D_s = H_s-H_(s+1)
    and C_s = D_s-D_(s+1). The input lists coefficients in
    the basis `C_1, ..., C_(L-2), D_(L-1)`. Suffix minima give the cumulative
    coefficients of `D_s` and minimize the coefficients of `C_s`. Pass
    the reduced degree if a common factor has already been extracted.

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
    split = split_nonnegative_sequence([coeff.wrap(value) for value in coordinates])
    if split is None:
        return None
    steps, gaps = split
    d = coeff.total_degree() if degree is None else degree
    transfers: _Transfers = {}
    second_differences: HookSecondDifferences = []
    for j, (step, second_difference) in enumerate(zip(steps, gaps)):
        step, second_difference = _unwrap(step), _unwrap(second_difference)
        if step:
            transfers[d-j, 0, (1,)*j] = step
        if second_difference:
            second_differences.append((d-j-2, j, second_difference))
    return HookDecomposition(transfers, second_differences, {})


def project_partitions(
    coeff: "Coeff", terms: Iterable[Tuple[_Parts, Any]], degree: int, *, length: Optional[int] = None,
) -> Optional[HookProjection]:
    """Project onto the hook chain by unit transfers and positive summands.

    The matching maximizes the coefficient of each D_k simultaneously.
    It works for any chain test closed under adding nonnegative multiples
    of D_k. Set `degree` after removing any common factors. The chain
    has full length unless the basis limits the number of slots.

    Supply each partition once, in descending order of its positive
    parts. Here C_1 is combined with a single transfer from 222 to 2211.

    >>> from sympy.abc import a, b, c, d, e
    >>> from triples.utils.expressions import Coeff
    >>> coeff = Coeff((a**6).as_poly(a, b, c, d, e, domain='QQ'))
    >>> terms = {(6,): 1, (5, 1): -2, (4, 1, 1): 1, (2, 2, 2): 1, (2, 2, 1, 1): -1}
    >>> result = project_partitions(coeff, terms.items(), 6, length=5).split(coeff)
    >>> result.second_differences == [(4, 0, 1)] and result.transfers == {(2, 0, (2, 2)): 1}
    True

    Projection can succeed even if the remaining hook fails the difference test.

    >>> terms = {(3, 1, 1, 1): 1, (2, 2, 2): -1}
    >>> project_partitions(coeff, terms.items(), 6, length=5).split(coeff) is None
    True
    """
    if length is None:
        length = degree
    if not 1 <= length <= degree:
        return None

    def at(j: int) -> _Parts:
        return (degree-j,) + (1,)*j

    def bounds(u: _Parts) -> Tuple[int, int]:
        return min(degree-u[0], length), min(len(u), length)-1

    ordered = ((u, coeff.wrap(v)) for u, v in terms)
    projection = _raw_projection(coeff, _project(ordered, length, at, bounds, _partition_order()))
    if projection is None:
        return None
    hooks, moves, positive = projection
    coordinates = difference_coordinates(hooks, 2)
    surplus = coordinates.pop()
    if not coeff.prove_implicit(surplus):
        return None
    if surplus:
        positive[at(length-1)] = surplus
    return HookProjection(degree, moves, positive, tuple(coordinates))
