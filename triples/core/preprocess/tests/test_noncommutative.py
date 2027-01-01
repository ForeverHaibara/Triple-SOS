from sympy import symbols
from sympy.matrices.expressions import MatrixSymbol, Identity

from ...sum_of_squares import sum_of_squares


def test_noncommutative():
    bra = lambda x, y: x*y - y*x

    X, Y = symbols("X Y", commutative=False)
    poly = 1+2*X+X**2+X*Y**2+2*Y**2+Y**2*X+Y*X**2*Y+Y**4
    sol = sum_of_squares(poly)
    assert sol is not None
    assert (sol.solution - poly).expand() == 0

    X, Y = symbols("X Y", commutative=False)
    poly = X*Y + Y*X
    sol = sum_of_squares(poly, eq_constraints=[X*Y])
    assert sol is not None
    assert (sol.solution - poly).expand() == 0

    # CHSH
    A0, B0, A1, B1 = symbols('A0 B0 A1 B1', commutative=False)
    bra = lambda x, y: x*y - y*x
    S  = A0*B0 + A0*B1 + A1*B0 - A1*B1
    ST = B0*A0 + B1*A0 + B0*A1 - B1*A1
    poly = 3 - (S+ST)/2
    cons = [A0**2-1, A1**2-1, B0**2-1, B1**2-1,
            bra(A0,B0), bra(A1,B1), bra(A0,B1), bra(A1,B0)]
    sol = sum_of_squares(poly, [], cons)
    assert sol is not None
    assert (sol.solution - poly).expand() == 0


    # test support for matrix variables and identity matrix
    X, Y = [MatrixSymbol(s, 3, 3) for s in 'XY']
    I = Identity(3)
    poly = I+2*X+X**2+X*Y**2+2*Y**2+Y**2*X+Y*X**2*Y+Y**4
    sol = sum_of_squares(poly)
    assert sol is not None
    assert (sol.solution - poly).expand().doit() == I - I # Matrix zero

    poly = X**4 - (X*Y**3 + Y**3*X)/2 + Y**4
    sol = sum_of_squares(poly, eq_constraints=[X*Y - Y*X])
    assert sol is not None
    assert (sol.solution - poly).expand().doit() == I - I
