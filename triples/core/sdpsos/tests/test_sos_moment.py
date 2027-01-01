from sympy import Function
from sympy.abc import x, y

from ..sos_moment import SOSMomentPoly

E = Function('E')


def test_sos_moment():
    f = E(x**2)*(E(x**2)*E(y**2) - E(x*y)**2)
    p = SOSMomentPoly(f, (x, y), [1], state_operator=E)
    assert p.solve() is not None
    sol = p.as_solution().solution
    assert (p.algebra.as_poly(
        sol, p.poly.gens, state_operator=E) - p.poly).is_zero
