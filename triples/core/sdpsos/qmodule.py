"""Degree-truncated generators for commutative SOS certificates."""

from itertools import combinations, groupby
from operator import itemgetter
from typing import (
    Callable, Dict, Hashable, Iterable, Iterator,
    List, Optional, Tuple, TypeVar, TYPE_CHECKING
)
from sympy import Integer, Mul, QQ, RR, ZZ

from ...sdp.arithmetic import ArithmeticTimeout

if TYPE_CHECKING:
    from sympy import Expr, Poly
    from ...sdp.arithmetic import TimeLimit


T = TypeVar('T')
K = TypeVar('K', bound=Hashable)


def _parity(monom: Tuple[int, ...]) -> int:
    """Compute monom % 2 entrywise and compress the binary to an int."""
    return sum((e & 1) << i for i, e in enumerate(monom))


def _leading_term(terms, extreme=max, projection=sum):
    """Get the leading term according to a specific monomial ordering."""
    if len(terms) == 1:
        return terms[0]
    return extreme(terms, key=lambda t: (projection(t[0]), t[0]))


def is_qmodule_infeasible(
    poly: "Poly", qmodule: Iterable["Poly"], ideal: Iterable["Poly"],
    degree: int, *, is_homogeneous: bool, time_limit: "TimeLimit" = None,
) -> bool:
    """
    Rule out a qmodule choice by heuristics.

    Supply the full generator orbits in the same ring as the target.
    In homogeneous mode all inputs must be homogeneous and the target
    must have the declared degree. False means inconclusive.

    It analyzes the leading term in different monomial orderings.
    A qmodule is valid if one of the followings holds:

    1. Some qmodule generator contributes to the target leading term within
    the truncated degree.
    ```
    any(LM(g) == LM(target) (mod 2) and deg(target) <= deg(g) + degree
        for g in qmodule)
    ```

    2. The leading term of two qmodule generators can cancel.
    ```
    any(LM(g1) == LM(g2) (mod 2) and LC(g1)*LC(g2) < 0
        for g1, g2 in combinations(qmodule, 2))
    ```
    """
    check_time = ArithmeticTimeout.make_checker(time_limit)
    check_time()
    if poly.is_zero or any(not h.is_zero and h.total_degree() <= degree for h in ideal):
        # Do not waste time to check if the ideal is provided.
        # Just assume it is feasible.
        return False
    if poly.domain not in (ZZ, QQ, RR):
        return False

    # Cache the terms and SOS degree budgets once, even for one-shot iterables.
    generators = []
    for g in qmodule:
        check_time()
        if g.is_zero:
            continue
        if g.domain not in (ZZ, QQ, RR):
            return False
        spare = degree - g.total_degree()
        if spare < 0 or (is_homogeneous and spare % 2):
            continue
        generators.append((g.rep.terms(), 2 * (spare // 2)))

    target_terms = poly.rep.terms()
    orders = [(max, sum), (min, sum)]
    orders.extend((max, itemgetter(i)) for i in range(len(poly.gens)))

    for extreme, projection in orders:
        check_time()
        alpha, coeff = _leading_term(target_terms, extreme, projection)
        target_value = projection(alpha)
        target_degree = sum(alpha)
        target_parity = _parity(alpha)
        target_sign = coeff > 0

        seen = set()
        for terms, spare in generators:
            check_time()
            beta, c = _leading_term(terms, extreme, projection)
            # A square can increase total or coordinate degree by at most
            # capacity, and cannot decrease either. Ignore unreachable blocks
            # even when checking for potential cancellation.
            value = projection(beta)
            if extreme is max:
                if value + spare < target_value:
                    continue
            elif value > target_value:
                continue

            parity = _parity(beta)
            sign = c > 0 # False for negative
            # A. The weight can reach the target by a square monomial.
            if (parity == target_parity and sign == target_sign
                    and target_degree - sum(beta) <= spare
                    and all(b <= a for a, b in zip(alpha, beta))):
                break

            # B. Opposite signs in one parity class may cancel a leading term.
            if (parity, not sign) in seen:
                break
            seen.add((parity, sign))
        else:
            # Neither explanation is possible in this order.
            # => Qmodule is infeasible.
            return True

    return False


def _key_patterns(buckets: Dict[K, List[int]], r: int) -> Iterator[Tuple[K, ...]]:
    """Enumerate size-r submultisets in order of first key occurrence."""
    keys = []
    ends = {}
    for k, positions in buckets.items():
        keys.extend([k] * len(positions))
        ends[k] = len(keys)

    # Use the leftmost available copies of each key. To advance a slot,
    # skip all equal copies, then fill the suffix from consecutive slots.
    pattern = keys[:r]
    while True:
        yield tuple(pattern)
        for i in reversed(range(r)):
            start = ends[pattern[i]]
            if start + r - i <= len(keys):
                pattern[i:] = keys[start:start + r - i]
                break
        else:
            return


def _expand_pattern(items: Tuple[T, ...], buckets: Dict[K, List[int]],
                    pattern: Tuple[K, ...]) -> Iterator[Tuple[T, ...]]:
    """Take a lazy Cartesian product of the per-key position combinations."""
    choices = [(buckets[k], len(list(run))) for k, run in groupby(pattern)]
    # itertools.product would materialize every pool before its first result.
    stack = [combinations(*choices[0])]
    selected = [()] * len(choices)
    while stack:
        i = len(stack) - 1
        positions = next(stack[-1], None)
        if positions is None:
            stack.pop()
            continue
        selected[i] = positions
        if len(stack) < len(choices):
            stack.append(combinations(*choices[i + 1]))
        else:
            indices = sorted(j for part in selected for j in part)
            yield tuple(items[j] for j in indices)


def combinations_by_key(
    iterable: Iterable[T], r: int, *, key: Callable[[T], K],
) -> Iterator[Tuple[Tuple[K, ...], Iterator[Tuple[T, ...]]]]:
    """Group r-combinations by the multiset of their keys.

    Each pair contains a key tuple in first-occurrence order and an
    independent lazy iterator. Skipping a group never expands its combinations.
    As in itertools.combinations, input positions distinguish equal elements
    and determine the order within each combination. Keys need only be hashable.

    >>> items = ['a', 'b', 'c', 'd']
    >>> degrees = {'a': 1, 'b': 1, 'c': 2, 'd': 2}
    >>> combs = combinations_by_key(items, 2, key=lambda x: degrees[x])
    >>> [(ks, list(g)) for ks, g in combs] # doctest: +NORMALIZE_WHITESPACE
    [((1, 1), [('a', 'b')]),
     ((1, 2), [('a', 'c'), ('a', 'd'), ('b', 'c'), ('b', 'd')]),
     ((2, 2), [('c', 'd')])]
    """
    if r < 0:
        raise ValueError('r must be non-negative')
    items = tuple(iterable)
    if r > len(items):
        return
    if not r:
        yield (), iter([()])
        return

    buckets: Dict[K, List[int]] = {}
    for i, item in enumerate(items):
        buckets.setdefault(key(item), []).append(i)
    if len(buckets) == 1:
        yield (next(iter(buckets)),) * r, combinations(items, r)
        return
    for pattern in _key_patterns(buckets, r):
        yield pattern, _expand_pattern(items, buckets, pattern)


def get_qmodule_list(
    poly: "Poly",
    ineq_constraints: Iterable[Tuple["Poly", "Expr"]],
    degree: Optional[int] = None,
    ineq_constraints_with_trivial: bool = True,
    preordering: str = "linear-progressive",
    is_homogeneous: bool = True,
    *,
    has_unit_relation: bool = False,
    time_limit: "TimeLimit" = None,
) -> Iterator[List[Tuple["Poly", "Expr"]]]:
    """Yield successive truncations of the requested product family.

    The caller may set has_unit_relation if 1 is a nonnegative combination
    of the supplied degree-one factors modulo affine equalities, with
    constant coefficients. Repeated factors can be absorbed as squares.
    """
    if preordering not in ('none', 'linear', 'linear-progressive'):
        raise ValueError("Invalid preordering method: %s" % preordering)
    check_time = ArithmeticTimeout.make_checker(time_limit)
    check_time()
    if degree is None:
        degree = 0 if poly.is_zero else int(poly.total_degree())
    one = (poly.one, Integer(1))
    constraints: List[Tuple["Poly", "Expr"]] = []
    degrees = {one[0]: 0}
    for p, expr in ineq_constraints:
        check_time()
        if p.is_zero:
            continue
        d = int(p.total_degree())
        if d <= degree:
            degrees[p] = d
            constraints.append((p, expr))

    if preordering == 'none':
        if ineq_constraints_with_trivial:
            constraints.insert(0, one)
        yield [(p, e) for p, e in constraints
               if not is_homogeneous or (degree - degrees[p]) % 2 == 0]
        return

    def degree_of(pair):
        return degrees[pair[0]]

    linear = [pair for pair in constraints if degree_of(pair) <= 1]
    others = [one] + [pair for pair in constraints if degree_of(pair) > 1]
    constants = sum(degrees[p] == 0 for p, _ in linear)
    progressive = preordering == 'linear-progressive'

    # If 1 is a nonnegative combination of linear factors modulo the ideal,
    # multiply any term of the wrong parity by that identity. It has one
    # degree to spare. This is valid only when the next layer is available
    # (or all linear factors already occur, so repeats become squares).
    use_unit = (has_unit_relation and ineq_constraints_with_trivial
                and not is_homogeneous and not constants)
    permanent: List[Tuple["Poly", "Expr"]] = []
    for n in range(min(len(linear), degree + constants) + 1):
        check_time()
        frontier: List[Tuple["Poly", "Expr"]] = []
        before = len(permanent)
        tails = others if n or ineq_constraints_with_trivial else others[1:]
        allow_frontier = use_unit and progressive and n < len(linear)
        # All products in a batch admit the same tails. Check them before
        # expanding any of the individual factor combinations.
        for keys, batch in combinations_by_key(linear, n, key=degree_of):
            check_time()
            d = sum(keys)
            eligible = []
            for p, expr in tails:
                spare = degree - d - degrees[p]
                if spare < 0 or (is_homogeneous and spare % 2):
                    continue
                temporary = use_unit and spare % 2 == 1
                if temporary and not allow_frontier:
                    continue
                destination = frontier if temporary else permanent
                eligible.append((p, expr, destination))

            if not eligible:
                continue
            for factors in batch:
                check_time()
                product = poly.one
                for factor, _ in factors:
                    product *= factor
                proof = Mul(*(e for _, e in factors))
                for p, expr, destination in eligible:
                    destination.append((product*p, proof*expr) if n else (p, expr))
        if progressive and (not n or frontier or len(permanent) > before):
            yield permanent + frontier
    if not progressive:
        yield permanent
