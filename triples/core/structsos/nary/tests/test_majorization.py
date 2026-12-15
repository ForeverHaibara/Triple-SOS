"""Check projection identities, including unreachable endpoints and optimal cuts."""
from itertools import product

from sympy import Poly, QQ, symbols

from .....utils.expressions import Coeff
from ..majorization import max_weight_bipartite_flow, project_chain, project_partition_chain, project_partitions


def test_flow_all_cuts():
    # Shared labels on the two sides, ties, fractional capacities and negative gains.
    p, q = {0: 6, 1: 4, 2: 4}, {0: 3, 1: 5, 2: 2}
    a = {0: QQ(3, 2), 1: QQ(1, 2), 2: QQ(1)}
    b = {0: QQ(1), 1: QQ(1), 2: QQ(1, 2)}
    edges = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 2)]
    x = max_weight_bipartite_flow(edges, a, b, p, q)
    assert sum(a.values()) == 3 and sum(b.values()) == QQ(5, 2)
    for k in range(2, 6):
        actual = sum(v for (i, j), v in x.items() if q[j] <= k < p[i])
        # Enumerate vertex covers of the cut graph, independently of augmenting paths.
        cut = [(i, j) for i, j in edges if q[j] <= k < p[i]]
        costs = [sum(v for i, v in a.items() if left[i])
                 + sum(v for j, v in b.items() if any(t == j and not left[s] for s, t in cut))
                 for left in product((False, True), repeat=3)]
        assert actual == min(costs)


def test_missing_endpoints():
    coeff = Coeff(Poly(symbols('x')**6, domain=QQ))
    chain = [(4, 2), (3, 2, 1), (2, 2, 2)]
    # No chain element can supply 51. A direct match must cover it first.
    data = {(6,): 2, (5, 1): -1, (4, 2): 1, (2, 2, 1, 1): 3}
    values, moves, positive = project_partition_chain(coeff, data.items(), chain)
    assert values == [2, 0, 0]
    assert positive == {(2, 2, 1, 1): 3}
    assert ((6,), (5, 1), 1) in moves
    data[(5, 1)] = -3
    assert project_partition_chain(coeff, data.items(), chain) is None


def test_truncated_hook():
    coeff = Coeff(Poly(symbols('x')**6, domain=QQ))
    data = {(6,): 2, (1,)*6: -1}
    chain = [(6,), (5, 1)]
    values, moves, _ = project_partition_chain(coeff, data.items(), chain)
    hook = project_partitions(coeff, data.items(), 6, length=2)
    assert values == [2, -1]
    assert hook.moves == moves == [((5, 1), (1,)*6, 1)]
    assert hook.coordinates == (2,)
    assert hook.positive == {(5, 1): 1}


def test_poset_projection():
    # The elements are sets ordered by inclusion. Two are incomparable.
    top, left, right, bottom = map(frozenset, ['abc', 'ab', 'bc', 'b'])
    data = [(top, 3), (right, -2), (left, 1), (bottom, -1)]
    values, moves, positive = project_chain(data, [top, left, bottom], frozenset.issuperset)
    assert values == [1, 1, -1]
    assert moves == [(top, right, 2)] and not positive


def test_projection():
    # A mixed comparison, a signed hook chain and a surplus at H_6.
    xs = symbols('x:6')
    coeff = Coeff(Poly(xs[0]**6, *xs))
    terms = {(4, 2): 2, (3, 3): -2, (6,): 1, (5, 1): -4,
             (4, 1, 1): 4, (2, 1, 1, 1, 1): -1, (1,)*6: 3}
    projection = project_partitions(coeff, terms.items(), 6)
    assert projection.coordinates == (1, -2, -1, 0, 0)
    assert projection.split(coeff) is None
    assert projection.base().transfers == {(4, 2, ()): 2}
    assert projection.positive == {(1,)*6: 3}
