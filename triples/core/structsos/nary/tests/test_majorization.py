"""Check projection identities, including unreachable endpoints and optimal cuts."""
from itertools import product
from math import comb

from sympy import QQ

from ..majorization import (
    difference_coordinates, extract_even_differences, max_weight_bipartite_flow,
    project_chain, project_partition_chain, project_hook, split_differences, unit_transfers,
)


def test_difference_reconstruction():
    # Independently expand D**k from the binomial theorem, including
    # the short right boundary and orders beyond the chain length.
    for length in range(1, 9):
        for order in range(length+2):
            row = [0]*length
            for k in range(min(order+1, length)):
                for j in range(length-k):
                    for i in range(k+1):
                        row[i+j] += ((j+2*k)%5)*(-1)**i*comb(k, i)
            blocks = split_differences(difference_coordinates(row, order), order)
            assert blocks is not None
            restored = [0]*length
            for k, j, value in blocks:
                assert 0 <= k <= order and 0 <= j < length-k and value > 0
                for i in range(k+1):
                    restored[i+j] += value*(-1)**i*comb(k, i)
            assert restored == row

    # Vanishing value alone does not imply a double root.
    assert extract_even_differences([1, 0, -1]) == (0, [1, 0, -1])
    assert extract_even_differences([1, -2, 1, QQ(1, 10**30)])[0] == 0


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
    chain = [(4, 2), (3, 2, 1), (2, 2, 2)]
    # No chain element can supply 51. A direct match must cover it first.
    data = {(6,): 2, (5, 1): -1, (4, 2): 1, (2, 2, 1, 1): 3}
    values, moves, remainder = project_partition_chain(data.items(), chain)
    assert values == [2, 0, 0]
    assert remainder == {(2, 2, 1, 1): 3}
    assert ((6,), (5, 1), 1) in moves
    data[(5, 1)] = -3
    assert project_partition_chain(data.items(), chain) is None


def test_truncated_hook():
    data = {(6,): 2, (1,)*6: -1}
    chain = [(6,), (5, 1)]
    result = project_hook(data.items(), 6, length=2)
    assert result == project_partition_chain(data.items(), chain)
    assert result == ([2, -1], [((5, 1), (1,)*6, 1)], {})
    # Projection does not reject a negative sum or move the surplus off-chain.
    assert project_hook([((6,), -1)], 6, length=2) == ([-1, 0], [], {})


def test_hook_bounds():
    # Compare the implicit endpoints with an explicit scan at every truncation.
    terms = {(6,): 1, (4, 2): 3, (3, 3): -2, (2, 2, 2): 2, (2, 2, 1, 1): -1, (1,)*6: -2}
    hooks = [(6-j,)+(1,)*j for j in range(6)]
    for length in range(1, 7):
        projection = project_hook(terms.items(), 6, length=length)
        assert projection == project_partition_chain(terms.items(), hooks[:length])


def test_poset_projection():
    # The elements are sets ordered by inclusion. Two are incomparable.
    top, left, right, bottom = map(frozenset, ['abc', 'ab', 'bc', 'b'])
    data = [(top, 3), (right, -2), (left, 1), (bottom, -1)]
    values, moves, remainder = project_chain(data, [top, left, bottom], frozenset.issuperset)
    assert values == [1, 1, -1]
    assert moves == [(top, right, 2)] and not remainder


def test_projection():
    # A mixed comparison, a signed hook chain and a surplus at H_6.
    terms = {(4, 2): 2, (3, 3): -2, (6,): 1, (5, 1): -4,
             (4, 1, 1): 4, (2, 1, 1, 1, 1): -1, (1,)*6: 3}
    values, moves, remainder = project_hook(terms.items(), 6)
    coordinates = difference_coordinates(values, 2)
    assert coordinates == [1, -2, -1, 0, 0, 3]
    assert split_differences(coordinates, 2) is None
    assert unit_transfers(moves) == {(4, 2, ()): 2}
    assert remainder == {}
