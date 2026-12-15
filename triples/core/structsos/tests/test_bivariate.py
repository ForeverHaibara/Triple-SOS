"""Bivariate coordinate and lifting identities."""
from sympy import Poly
from sympy.abc import a, b, t

from ...problem import InequalityProblem
from ..bivariate import homogenize_sos, pair_coordinates
from ..pivoting import structural_sos_2vars


def test_pair_coordinates():
    for m in range(13):
        h, odd = divmod(m, 2)
        row = [(-2)**j for j in range(h+1)]
        f = sum(c*(a**(m-j)*b**j + b**(m-j)*a**j) for j, c in enumerate(row))
        y = pair_coordinates(row, bool(odd))
        g = (a+b)**odd * sum(c*(a-b)**(2*j)*(a*b)**(h-j) for j, c in enumerate(y))
        assert (f-g).expand() == 0


def test_homogenize_sos():
    squares = [(2, Poly(t**2-1, t)), (1, Poly(t, t))]
    result = homogenize_sos(squares, 5, a+b, a-b)
    expected = (a-b)*(2*(4*a*b)**2 + (a**2-b**2)**2)
    assert (result-expected).expand() == 0
    assert result.subs(b, a) == 0


def test_linear_cones():
    for f, constraints in [
        (a**2+b**2, []),
        ((a-b)**2*(a+b), [a+b]),
        (a**3+2*b**3, [a, b]),
        ((a+b)**2+3*(a+b)*(a-b)+(a-b)**2, [a+b, a-b]),
    ]:
        proof = structural_sos_2vars(InequalityProblem(f, constraints).polylize())
        assert proof is not None and (f-proof).expand() == 0
    assert structural_sos_2vars(InequalityProblem(a*b).polylize()) is None
