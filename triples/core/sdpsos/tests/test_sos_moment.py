from sympy import Function
from sympy.abc import x, y

from ..sos_moment import SOSMomentPoly

E = Function('E')


def test_sos_moment():
    f = E(x**2)*(E(x**2)*E(y**2) - E(x*y)**2)
    p = SOSMomentPoly(f, (x, y), [1], state_operator=E)
    assert p.algebra.pure and not p.algebra.normalized
    assert len(p.algebra) == 144
    assert p.solve() is not None
    assert len(p._qmodule_bases[0]) == 24
    sol = p.as_solution().solution
    assert (p.algebra.as_poly(
        sol, p.poly.gens, state_operator=E) - p.poly).is_zero

    # variance
    f = E(x**2) - E(x)**2
    for limit in (None, 2):
        p = SOSMomentPoly(f, (x,), [1], num_moments=limit, state_operator=E, normalized=True)
        assert p.algebra.pure and p.algebra.normalized
        assert len(p.algebra) == 2
        assert p.solve() is not None
        assert len(p._qmodule_bases[0]) == 2
        sol = p.as_solution().solution
        assert p.algebra.as_poly(sol, (x,), state_operator=E) == p.poly

    p = SOSMomentPoly(E(1), (x,), [E(1)], num_moments=0, state_operator=E, normalized=True)
    assert p.poly.as_expr(state_operator=E) == 1
    assert p.solve() is not None
    assert p.as_solution().solution == 1

    p = SOSMomentPoly(E(x)**2, (x,), [1], num_moments=2, state_operator=E, normalized=True)
    assert p.solve() is not None
    assert p.as_solution().solution == E(x)**2

    p = SOSMomentPoly(x**2 + E(x**2), (x,), [1], state_operator=E)
    assert not p.algebra.pure
