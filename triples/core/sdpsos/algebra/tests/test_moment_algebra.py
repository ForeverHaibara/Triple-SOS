from collections import Counter
from itertools import combinations_with_replacement, product

from sympy import Function, ZZ, expand, symbols
from sympy.combinatorics import Permutation

from ..moment_algebra import MixedMomentAlgebra, generate_monoms_mm


def test_generate_monoms_mm():
    # Degree two with at most two factors, including powers of the moment of 1.
    expected = [
        ((2,),),
        ((2,), ((0,), 1)),
        ((2,), ((0,), 2)),
        ((0,), ((2,), 1)),
        ((0,), ((0,), 1), ((2,), 1)),
        ((1,), ((1,), 1)),
        ((1,), ((0,), 1), ((1,), 1)),
        ((0,), ((1,), 2)),
    ]
    indices, basis = generate_monoms_mm(1, 2, 2, standard_monom=None)
    assert basis == expected
    assert indices == {m: i for i, m in enumerate(expected)}


    # Compare the algorithm to a naive implementation.
    # Multiple distinct factors can collapse to a single canonical representative.
    def canonical(m):
        return tuple(sorted(m))

    for degree, limit, hom, standard in product(
            (0, 4), (0, 1, 3, 5), (True, False), (None, canonical)):
        heads = [m for m in product(range(degree + 1), repeat=2) if sum(m) <= degree]
        letters = {standard(m) if standard else m for m in heads}
        expected = set()
        for k in range(limit + 1):
            for factors in combinations_with_replacement(letters, k):
                remaining = degree - sum(map(sum, factors))
                if remaining < 0:
                    continue
                tail = tuple(sorted(Counter(factors).items()))
                for head in heads:
                    if sum(head) == remaining or (not hom and sum(head) < remaining):
                        expected.add((head,) + tail)

        indices, basis = generate_monoms_mm(2, degree, limit, hom, standard)
        assert set(basis) == expected
        assert len(basis) == len(indices) == len(expected)
        assert all(indices[m] == i for i, m in enumerate(basis))
        for pure, normalized in product((False, True), repeat=2):
            filtered = basis
            if pure:
                filtered = [m for m in basis if not any(m[0])]
            if normalized:
                filtered = [m for m in filtered if all(any(a) for a, _ in m[1:])]
            indices2, basis2 = generate_monoms_mm(
                2, degree, limit, hom, standard, pure=pure, normalized=normalized)
            assert basis2 == filtered
            assert indices2 == {m: i for i, m in enumerate(filtered)}


def test_normalized_moments():
    x, y = symbols('x y')
    E = Function('E')
    algebras = [MixedMomentAlgebra(2, 4, 3, False, pure=pure, normalized=normalized)
                for pure, normalized in product((False, True), repeat=2)]
    assert len(set(algebras)) == 4
    algebra = algebras[-1]

    def convert(expr):
        return algebra.as_poly(expr, (x, y), state_operator=E)

    assert convert(E(1)) == convert(1)
    assert convert(E(E(x)*E(y))) == convert(E(x)*E(y))
    assert convert(E(1)**3*E(x + 2)) == convert(E(x) + 2)
    p = convert(x*E(y) + 3*E(x**2))
    assert p not in algebra
    assert p.state() in algebra
    assert p.state() == p.state().state() == convert(E(x)*E(y) + 3*E(x**2))


def test_moment_algebra_monom_standardization():
    x, y, z = symbols('x y z')
    state = Function('s')
    cycle = Permutation([1, 2, 0])
    algebra = MixedMomentAlgebra(3, 3, 2, is_homogeneous=False)
    p = algebra.as_poly(x*state(x)*state(y)**2, (x, y, z), state_operator=state)
    monom = p.monoms()[0]
    permuted = algebra.permute_monom(monom, cycle)
    result = p.per(p.rep.per({permuted: p.domain.one}))
    assert result.as_expr(state_operator=state) == z*state(z)*state(x)**2
    assert list(permuted[1:]) == sorted(permuted[1:])
    assert algebra.permute_monom(algebra.s((monom, ZZ.one))[0], cycle) == algebra.s((permuted, ZZ.one))[0]

    # state(x) == state(y), and the terms should be merged
    algebra = MixedMomentAlgebra(3, 3, 2, is_homogeneous=False,
        standard_monom=lambda m: tuple(sorted(m)))
    p = algebra.as_poly(x*state(x)*state(y), (x, y, z), state_operator=state)
    permuted = algebra.permute_monom(p.monoms()[0], cycle)
    assert permuted == ((0, 0, 1), ((0, 0, 1), 2))

    algebra = MixedMomentAlgebra(2, 3, 3, is_homogeneous=False)

    def convert(expr):
        return algebra.as_poly(expr, (x, y), state_operator=state)

    expr = x*state(x*y) + 2*state(x)**2*state(y) + state(1)
    p = convert(expr)
    assert p.as_expr(state_operator=state) == expr
    assert p.total_degree() == 3 and not p.is_homogeneous
    assert convert(state(x + y)).as_expr(state_operator=state) == state(x) + state(y)
    assert convert(state(x*state(y))).as_expr(state_operator=state) == state(x)*state(y)
    assert convert(state(state(x))).as_expr(state_operator=state) == state(1)*state(x)
    assert convert(state(0)).is_zero
    assert convert(x*state(x)).state().as_expr(state_operator=state) == state(x)**2
    product = convert(state(x)*state(y)) * convert(state(x) + state(x*y))
    assert expand(product.as_expr(state_operator=state)) == expand(state(x)*state(y)*(state(x) + state(x*y)))

    # state(x) == state(y), and the terms should be merged
    symmetric = MixedMomentAlgebra(2, 2, 2, is_homogeneous=False,
        standard_monom=lambda monom: tuple(sorted(monom)))
    q = symmetric.as_poly(x + 2*y, (x, y)).state()
    assert q.rep == {((0, 0), ((0, 1), 1)): ZZ(3)}
    assert symmetric.as_poly(x - y, (x, y)).state().is_zero


def test_moment_algebra_infer_bases():
    x, y = symbols('x y')
    E = Function('E')
    a = MixedMomentAlgebra(2, 4, 2, False, pure=True, normalized=True)
    def convert(expr):
        return a.as_poly(expr, (x, y), state_operator=E)
    constraints = {0: convert(1), 1: convert(E(x)**2), 2: convert(x*E(y) + E(x)**2)}
    q, h = a.infer_bases(convert(E(x**2)), constraints, constraints)
    assert set(q) == set(h) == set(constraints)
    for basis in list(q.values()) + list(h.values()):
        assert basis.localizing_matrix().rows == len(a)

    assert convert(E(x)**2).monoms()[0] in h[0]._dict_basis
    assert convert(x*E(y)**2).monoms()[0] not in h[0]._dict_basis
    assert convert(E(x)).monoms()[0] in q[0]._dict_basis
    assert convert(x*E(y)).monoms()[0] not in q[0]._dict_basis
