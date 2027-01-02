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

    with pytest.raises(ValueError):
        SOHSPoly(X**2, (X, Y), [1], [I*X])

    SOHSPoly.CHECK_ADJOINT = False
    for poly, qm in cases:
        SOHSPoly(poly, (X, Y), qm)

    SOHSPoly.CHECK_ADJOINT = True


def test_sohs():
    p = SOHSPoly(X*Y*X/3, (X, Y), [Y])
    assert p.solve() is not None
    assert p.as_solution().solution == X*Y*X/3


def test_sohs_two_sided_ideal():
    h = X**2 - Y**2
    f = 2*Y**4 - Y*X**2*Y
    p = SOHSPoly(f, (X, Y), [1], {'h': h})
    assert p.solve() is not None
    assert (p.as_solution().solution - f).expand() == 0
    H = symbols('H', commutative=False)
    sol = p.as_solution(ideal={'h': H}).solution
    assert sol.has(H)
    assert (sol.xreplace({H: h}) - f).expand() == 0

    f = X*h*Y + Y*h*X
    p = SOHSPoly(f, (X, Y), ideal=[h])
    assert p.solve() is not None
    assert p.as_solution(ideal=[H]).solution == X*H*Y + Y*H*X


    f = X*Y + Y*X
    p = SOHSPoly(f, (X, Y), ideal=[X*Y, X*Y - Y*X, X**3, 0])
    assert p.solve() is not None
    assert [len(b) for b in p._ideal_bases.values()] == [2, 1, 0, 0]
    assert (p.as_solution().solution - f).expand() == 0

    h = (X*Y + Y**2)*X
    f = h + X*(Y*X + Y**2)
    p = SOHSPoly(f, (X, Y), ideal=[h])
    assert p.solve() is not None
    assert (p.as_solution(ideal=[h]).solution - f).expand() == 0


    # non homogeneous
    h = X**2 - X
    f = X**2 + h - Y*h*Y
    p = SOHSPoly(f, (X, Y), [1], ideal=[h])
    assert p.solve() is not None
    assert (p.as_solution().solution - f).expand() == 0
