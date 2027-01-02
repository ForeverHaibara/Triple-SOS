from collections import Counter
from itertools import combinations

import pytest
from sympy import Poly, sympify
from sympy.abc import a, b, c, x, y

from ..qmodule import combinations_by_key, get_qmodule_list, is_qmodule_infeasible
from ....sdp import ArithmeticTimeout


def test_combinations_by_key():
    items = range(6)

    def key(i):
        return i % 3

    for r in range(len(items) + 2):
        groups = list(combinations_by_key(items, r, key=key))
        assert len({keys for keys, _ in groups}) == len(groups)
        result = []
        for keys, batch in groups:
            for comb in batch:
                assert Counter(map(key, comb)) == Counter(keys)
                result.append(comb)
        assert sorted(result) == list(combinations(items, r))


def _qm(weights, degree, *, hom=False, **options):
    pairs = [(Poly(w, x, y), sympify(w)) for w in weights]
    stages = get_qmodule_list(Poly(x + y, x, y), pairs, degree,
        is_homogeneous=hom, **options)
    return [{p.as_expr() for p, _ in stage} for stage in stages]


def test_degree_pruning():
    assert _qm([x, y, x**3], 2, hom=True) == [{1}, {1, x*y}]
    # A constant factor does not consume the degree budget.
    assert _qm([x, -1, y], 1, hom=True)[-1] == {x, y, -x, -y}
    assert _qm([x, y], 2, preordering='none') == [{1, x, y}]


def test_unit_relation():
    weights = [x, 1-x]
    # Keep both affine terms until x*(1-x) is available to write x = x**2 + x*(1-x).
    assert _qm(weights, 2, has_unit_relation=True) == [
        {1}, {1, x, 1-x}, {1, x-x**2}]
    assert _qm(weights, 2, has_unit_relation=True,
        ineq_constraints_with_trivial=False)[-1] == {x, 1-x, x-x**2}

    assert _qm([x, 1-x, x**2], 3, has_unit_relation=True, preordering='linear') == [
        {x, 1-x, x**3, x**2-x**3}]


def test_qmodule():
    pairs = [(Poly(x, x, y), a), (Poly(y, x, y), b), (Poly(x*y, x, y), c)]
    stage = next(get_qmodule_list(Poly(x**2, x, y), pairs, preordering='linear',
        ineq_constraints_with_trivial=False, is_homogeneous=False))
    assert {e for p, e in stage if p.as_expr() == x*y} == {c, a*b}
    assert all(not p.is_one for p, _ in stage)

    # Test timeout
    with pytest.raises(ArithmeticTimeout):
        _qm([x, y], 2, time_limit=-1)


def test_is_qmodule_infeasible():
    def rejected(f, qmodule, degree=4, homogeneous=False, ideal=()):
        return is_qmodule_infeasible(
            Poly(f, x, y), [Poly(g, x, y) for g in qmodule],
            [Poly(h, x, y) for h in ideal], degree, is_homogeneous=False)

    assert not rejected(0, [], 0)
    assert rejected(x, [], 1)
    assert not rejected(x, [], 1, ideal=[x])
    assert rejected(x, [1], 1, ideal=[x*y])
    # The linear weights cannot affect the quadratic part until degree 3.
    assert rejected(x*(1-x), [1, x, 1-x], 2)
    assert not rejected(x*(1-x), [1, x, 1-x], 3)
    # At the origin the upper bounds are positive constants.
    assert rejected(x*y, [1, x, y, 1-x, 1-y], 6)
    assert not rejected(x*y, [1, x, y, 1-x, 1-y, x*y], 6)
    # Equal parity alone does not ensure divisibility or the correct sign.
    assert rejected(x, [x*y**2], 3)
    assert rejected(x**2+x**4, [x**4, 1+x**4], 4)
    assert rejected(x, [1, -x, y, -x*y], 3)
    assert not rejected(-x, [1, -x, y, -x*y], 3)
    # (1+x)^2 - x^2 and (1+x)^2 - 1 cancel at opposite ends.
    assert not rejected(1+2*x, [1, -x**2], 2)
    assert not rejected(x**2+2*x, [1, -1], 2)


    def rejected(f, weights, degree=4, homogeneous=False):
        return is_qmodule_infeasible(
            Poly(f, a, b, c), (Poly(g, a, b, c) for g in weights), [],
            degree, is_homogeneous=homogeneous)

    # The odd degree in b is invisible at both graded lex extremes.
    assert rejected(a**4 + a*b**3 + c**4, [1], 4, homogeneous=True)
    # Both grlex ends match 1. Only the b projection sees the obstruction.
    assert rejected(a**4 - b**4 + c**4, [1])
    assert rejected(a**4 + a*b**3 + c**4, [1, 1 + b**2])
    # Opposite signs cannot hide b**4 until both blocks can reach degree 4.
    assert rejected(a**4 - b**4 + c**4, [1, b, -b])
    assert not rejected(a**4 - b**4 + c**4, [1, b, -b], 5)
    # Only the lexicographically smallest term has a negative coefficient.
    assert rejected(a**6 + a**2*c**4 + b**6 - b**4*c**2, [1], 6, homogeneous=True)
    # The b-leading face contains a negative cross term between two squares.
    assert not rejected(b**2*(a-c)**2, [1], homogeneous=True)

    with pytest.raises(ArithmeticTimeout):
        is_qmodule_infeasible(Poly(x, x), [], [], 1, is_homogeneous=True, time_limit=-1)
