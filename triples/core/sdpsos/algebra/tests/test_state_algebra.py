import pytest

from sympy import Function, Matrix, Poly, QQ, sqrt, symbols
from sympy.abc import x, y
from sympy.combinatorics import SymmetricGroup

from .. import MixedMomentAlgebra, NCPolyRing, PolyRing

E = Function('E')


def test_state_algebra():
    assert PolyRing(2, 2) != NCPolyRing(2, 2)
    assert PolyRing(2, 2) != PolyRing(2, 2, symmetry=SymmetricGroup(2))
    p = PolyRing(2, 2)
    q = PolyRing(2, 2)
    assert hash(p) == hash(q) and p == q


def test_state_algebra_contains():
    ring = PolyRing(2, 2, is_homogeneous=True)
    assert Poly(0, x, y) in ring
    assert Poly(x**2, x, y) in ring
    assert Poly(x**2, x) not in ring
    assert Poly(x**2 + y, x, y) not in ring
    assert Poly(x**2 + y, x, y) in PolyRing(2, 2, is_homogeneous=False)

    nc = NCPolyRing(1, 2)
    X, Y = symbols('X Y', commutative=False)
    assert nc.as_poly(X**2, (X,)) in nc
    cubic = nc.as_poly(X**3, (X,))
    assert cubic not in nc
    with pytest.raises(ValueError):
        nc.arraylize(cubic, strict=True)

    nc = NCPolyRing(2, 2)
    K = QQ.algebraic_field(sqrt(-2))
    assert not nc.is_self_adjoint(nc.as_poly(X*Y, (X, Y)))
    assert not nc.is_self_adjoint(nc.as_poly(sqrt(-2)*(X*Y + Y*X), (X, Y), domain=K))

    moments = MixedMomentAlgebra(1, 2, 1)
    p = moments.as_poly(E(x**2) - 2*E(x)**2, (x,), state_operator=E)
    assert p not in moments
    assert p in MixedMomentAlgebra(1, 2, 2)
    assert p not in nc


def test_state_algebra_arraylize():
    ring = PolyRing(2, 2, is_homogeneous=True)
    p = Poly(x**2 + y, x, y)
    assert p not in ring
    assert ring.arraylize(p) == ring.arraylize(Poly(x**2, x, y))
    with pytest.raises(ValueError):
        ring.arraylize(p, strict=True)

    ring = PolyRing(2, 2, is_homogeneous=True, symmetry=SymmetricGroup(2))
    p = Poly(x**2 + 3*x*y + y**2, x, y)
    assert p in ring
    assert ring.arraylize(p, strict=True) == Matrix([1, 3])

    asymmetric = Poly(x**2 + 2*y**2, x, y)
    assert ring.arraylize(asymmetric) == Matrix([1, 0])
    for invalid in (Poly(x**2, x, y), asymmetric, Poly(x**2 + y**2 + 1, x, y)):
        assert invalid not in ring
        with pytest.raises(ValueError):
            ring.arraylize(invalid, strict=True)
