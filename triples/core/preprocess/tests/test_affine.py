from types import SimpleNamespace

import pytest
from sympy import Poly, Rational, RR
from sympy.abc import x, y

from ..affine import find_conic_combination
from ....sdp import ArithmeticTimeout


def _polys(*items):
    return [Poly(p, x, y) for p in items]


def test_polynomial_cone_and_span():
    # The degree-six monomial cancels and does not occur in the target.
    g, h, f = _polys(2*x**4*y**2 + x*y, x**4*y**2 - y**3, x*y/2 + y**3)
    assert find_conic_combination(f, [g], [h]) == ([(g, Rational(1, 2))], [(h, -1)])
    assert find_conic_combination(f, [g, h]) is None


def test_unit_modulo_equality():
    one, p, q, h = _polys(1, x, y, x+y-1)
    assert find_conic_combination(one, [p, q], [h]) == ([(p, 1), (q, 1)], [(h, -1)])


def test_explicit_constant_and_target_support():
    one, p, f, other = _polys(1, x**2, 1+x**2, x**2+x*y)
    assert find_conic_combination(f, [p]) is None
    assert find_conic_combination(f, [one, p]) == ([(one, 1), (p, 1)], [])
    assert find_conic_combination(other, [p]) is None


def test_empty_and_free_generators():
    zero, p, h = _polys(0, x, -2*x)
    assert find_conic_combination(zero, []) == ([], [])
    assert find_conic_combination(p, []) is None
    assert find_conic_combination(p, [], [h]) == ([], [(h, Rational(-1, 2))])


def test_unverified_lp_never_certifies(monkeypatch):
    def inaccurate(cost, **kwargs):
        return SimpleNamespace(success=True, x=[1.] * len(cost))

    monkeypatch.setattr('scipy.optimize.linprog', inaccurate)
    p, q = _polys(x, x + Rational(1, 10**30)*y)
    assert find_conic_combination(p, [q]) is None
    assert find_conic_combination(p, [-p]) is None
    assert find_conic_combination(p, [Poly(x, x, y, domain=RR)]) is None
    assert find_conic_combination(p, [Poly(x, y, x)]) is None


def test_conic_search_timeout():
    p, q = _polys(x, 2*x)
    with pytest.raises(ArithmeticTimeout):
        find_conic_combination(p, [q], time_limit=-1)
