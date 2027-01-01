import pytest

from sympy import Function, I, symbols

from ..sohs import SOHSPoly

E = Function('E')
X, Y = symbols('X Y', commutative=False)


def test_sohs_input():
    cases = [
        (X*Y, [1]),
        (X**2, [X*Y]),
        (I*X, [1]),
        (X**2, [I*Y]),
    ]

    SOHSPoly.CHECK_ADJOINT = True
    for poly, qm in cases:
        with pytest.raises(ValueError):
            SOHSPoly(poly, (X, Y), qm)

    SOHSPoly.CHECK_ADJOINT = False
    for poly, qm in cases:
        SOHSPoly(poly, (X, Y), qm)

    SOHSPoly.CHECK_ADJOINT = True


def test_sohs():
    p = SOHSPoly(X*Y*X/3, (X, Y), [Y])
    assert p.solve() is not None
    assert p.as_solution().solution == X*Y*X/3
