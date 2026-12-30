from collections import Counter
from itertools import combinations

import pytest
from sympy import Poly, sympify
from sympy.abc import a, b, c, x, y

from ..qmodule import combinations_by_key, get_qmodule_list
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
