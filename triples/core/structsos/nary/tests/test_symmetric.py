"""Check individual symmetric certificates and changes of coordinates."""
from itertools import permutations
from unittest.mock import patch

import pytest
from sympy import Poly, QQ, RR, prod, sqrt, symbols

from .....utils.expressions import Coeff
from .....utils.text_process import expand_poly
from ....preprocess.signs import sign_sos
from ..majorization import project_partitions
from ..symmetric import MomentBasis, MonomialBasis, moment
from ..symmetric.coordinates import orbit_coeffs, power_sum_relations, recover_moment_hook, weighted_coordinates
from ..symmetric.edge import _pair_derivative_quotient, integrate_layers, mean_weight_layers


@pytest.mark.parametrize('odd', [False, True])
@pytest.mark.parametrize('independent', [False, True])
def test_pair_average(odd, independent):
    xs = symbols('x:4')
    # Nonzero diagonal, signed coefficients in t, both parities and both bases.
    def seed(a, b):
        return a*b*(a*b-2*(a-b)**2)**2*(a+b if odd else 1)

    pairs = [seed(a, b) for a in xs for b in xs if independent or a != b]
    poly = Poly(sum(pairs)/len(pairs), *xs, domain=QQ)
    orbits = orbit_coeffs(Coeff(poly))
    basis = MomentBasis(orbits) if independent else MonomialBasis(orbits)
    assert basis.prove_pairs(budget=0) is None
    proof = basis.prove_pairs()
    assert proof is not None and expand_poly(proof, xs) == poly


def test_crossing_moment_chains():
    xs = symbols('x:5')
    mu = sum(xs)/5

    def p(k):
        return sum(x**k for x in xs)/5

    def c(k):
        return sum(x**k*(x-mu)**2 for x in xs)/5

    # Two local hooks share a negative term P_5 P_2 mu.
    for expr in [p(2)*c(4)+p(5)*c(1), p(2)*(c(2)-4*mu*c(1)+4*mu**2*c(0))+c(4)]:
        poly = Poly(expr, *xs, domain=QQ)
        basis = MomentBasis(orbit_coeffs(Coeff(poly)))
        assert weighted_coordinates(basis.terms, budget=0) is None
        proof = basis.prove_weighted()
        assert proof is not None and expand_poly(proof, xs) == poly


def test_hidden_variance_cube():
    xs = symbols('x:5')
    mu = sum(xs)/5
    variance = sum((x-mu)**2 for x in xs)/5
    poly = Poly(variance**3, *xs, domain=QQ)
    basis = MomentBasis(orbit_coeffs(Coeff(poly)))
    assert basis._prove_weighted(basis.terms) is None
    proof = basis.prove_weighted()
    assert proof is not None and expand_poly(proof, xs) == poly
    assert MomentBasis(orbit_coeffs(Coeff(-poly))).prove_weighted() is None


def test_integrated_edge_weight():
    # F = d*R - mean*D(R) has integrated weight (R_a - R_b)/(a-b).
    # Its empty-tail row is 4*(U-V)**2 and requires a signed coefficient.
    xs = symbols('x:4')
    coeff = Coeff(Poly(1, *xs, domain=QQ))
    X = coeff.ring.gens
    a, b = X[:2]
    R = sum(x**6 for x in X) + sum(
        2*x**5*y + 19*x**4*y**2 + QQ(4, 3)*x**3*y**3 for x, y in permutations(X, 2)
    )
    f = 6*R - sum(X).quo_ground(4)*sum(R.diff(x) for x in X)
    orbits = orbit_coeffs(coeff.from_rep(f))
    diagonal = orbit_coeffs(coeff.from_rep(sum(X)**4))
    assert not integrate_layers(mean_weight_layers(diagonal))
    weight = integrate_layers(mean_weight_layers(orbits))
    assert weight[1, 1, 0, ()] == -8
    assert weight.expand(coeff)*(a-b) == R.diff(a)-R.diff(b)

    for seed in (weight.representative(coeff), weight.prove_pairs(coeff)):
        # Each representative carries one monomial per complement orbit.
        lifted = (a-b)**2*coeff.ring.from_expr(seed)
        assert 3*orbit_coeffs(coeff.from_rep(lifted)).rep == 2*orbits.rep


def test_pair_derivative():
    a, b = symbols('a b')
    for m in range(2, 13):
        for j in range(m//2+1):
            i = m-j
            pair = a**i*b**j
            if i != j:
                pair += b**i*a**j
            terms = _pair_derivative_quotient(i, j)
            q = sum(w*(a-b)**(2*u)*(a*b)**v*(a+b)**e for u, v, e, w in terms)
            assert ((a-b)*q - pair.diff(a) + pair.diff(b)).expand() == 0


@pytest.mark.parametrize('domain, r', [(QQ.algebraic_field(sqrt(2)), sqrt(2)-1), (RR, 0.5)])
def test_ordered_coefficients(domain, r):
    xs = symbols('x:4')
    mu = sum(xs)/4
    for cls in [MonomialBasis, MomentBasis]:
        f = sum((a*b-r*(a-b)**2)**2 for a in xs for b in xs if cls is MomentBasis or a != b)
        poly = Poly(f, *xs, domain=domain)
        proof = cls(orbit_coeffs(Coeff(poly))).prove_pairs()
        assert proof is not None and Poly(expand_poly(proof, xs), *xs, domain=domain) == poly

    # The second difference on distinct slots must cross the domain
    # boundary before constructing Schur sums in the polynomial ring.
    # Clear the 4! normalization to keep the RR example dyadic.
    a, b, c = xs[:3]
    orbits = Coeff(Poly(24*r*(a**4-2*a**3*b+a**2*b*c), *xs, domain=domain))
    proof = MonomialBasis(orbits).prove_hook()
    assert proof is not None
    result = Coeff(Poly(expand_poly(proof, xs), *xs, domain=domain))
    assert orbit_coeffs(result).rep == orbits.rep

    f = sum((x-mu)**2*(x-r*mu)**2 for x in xs)/4
    poly = Poly(f, *xs, domain=domain)
    proof = MomentBasis(orbit_coeffs(Coeff(poly))).prove_weighted()
    assert proof is not None and Poly(expand_poly(proof, xs), *xs, domain=domain) == poly


def test_power_sum_relations():
    # Distinct draws of length four vanish on a three-element population.
    xs = symbols('x:3')
    p = [sum(x**k for x in xs)/3 for k in range(7)]
    relations = list(power_sum_relations(3, 6))
    assert len(relations) == 2
    for relation in relations:
        expr = sum(w*prod(p[j] for j in parts) for parts, w in relation.items())
        assert expr.expand() == 0


def test_discrete_fast_path():
    xs = symbols('x:5')
    mean = sum(xs)/5
    poly = Poly(sum(x**3*(x-mean)**2 for x in xs), *xs, domain=QQ)
    with patch.object(moment, 'prove_univariate', side_effect=AssertionError):
        proof = MomentBasis(orbit_coeffs(Coeff(poly))).prove_hook()
    assert expand_poly(proof, xs) == poly


@pytest.mark.parametrize('coordinates', [
    (0, -1, 9, -24, 20),  # (5-z)*(z-2)**2, padded to degree four
    (0, 0, -1, 5, 0),     # z*(5-z)
    (1, -4, 6, -4, 1),    # (z-1)**4
    (1, -2, 2),           # positive without a real root
])
def test_lift_interval(coordinates):
    xs = symbols('x:5')
    x, mean = xs[0], sum(xs)/5
    coeff = Coeff(Poly(x**(len(coordinates)+1), *xs))
    seed = moment.prove_moment_hook(coeff, coordinates)
    expected = (x-mean)**2 * sum(
        c*x**i*mean**(len(coordinates)-1-i)
        for i, c in enumerate(reversed(coordinates))
    )
    assert expand_poly(seed, xs) == expand_poly(expected, xs)


def test_interior_negative():
    xs = symbols('x:5')
    coeff = Coeff(Poly(xs[0]**4, *xs))
    # Positive at 0, 1 and 5, negative between 2 and 3.
    assert moment.prove_moment_hook(coeff, (1, -5, 6)) is None


def test_moment_hook_with_transfers():
    xs = symbols('x:6')
    mean = sum(xs)/6

    def p(k):
        return sum(x**k for x in xs)/6

    chain = sum((x-mean)**2*(x**2-3*x*mean+mean**2)**2 for x in xs)/6
    poly = Poly(chain + p(4)*p(2) - p(3)**2 + 2*mean**6, *xs, domain=QQ)
    orbits = orbit_coeffs(Coeff(poly))
    basis = MomentBasis(orbits)
    assert project_partitions(basis.terms.items(), 6).split() is None
    proof = basis.prove_hook()
    assert expand_poly(proof, xs) == poly


@pytest.mark.parametrize('interval', [False, True])
def test_common_moment_factor(interval):
    xs = symbols('x:5')
    mean = sum(xs)/5
    if interval:
        factor = sum(x**2 for x in xs)
        chain = sum((x-mean)**2*(x-2*mean)**2 for x in xs)
    else:
        factor = sum(x**3 for x in xs)
        chain = sum(x**3*(x-mean)**2 for x in xs)
    poly = Poly(factor*chain, *xs, domain=QQ)
    proof = MomentBasis(orbit_coeffs(Coeff(poly))).prove_hook()
    assert expand_poly(proof, xs) == poly


def test_recover_long_hook():
    xs = symbols('x:5')
    mean = sum(xs)/5
    poly = Poly(sum((x-mean)**6 for x in xs)/5, *xs, domain=QQ)
    orbits = orbit_coeffs(Coeff(poly))
    hooks = recover_moment_hook(orbits)
    assert hooks == {(6,): 1, (5, 1): -6, (4, 1, 1): 15, (3, 1, 1, 1): -20,
                     (2, 1, 1, 1, 1): 15, (1,)*6: -5}
    assert expand_poly(MomentBasis(orbits).prove_hook(), xs) == poly

    # Perturb an orbit invisible to the two- and three-slot readout.
    modified = orbits.rep.copy()
    modified[(2, 1, 1, 1, 1)] = QQ.one
    assert recover_moment_hook(orbits.from_rep(modified)) is None


def test_interval_requires_signs():
    xs = symbols('x:6')
    mean = sum(xs)/6
    # The summand is negative for x outside [0,6*mean] when mean > 0.
    poly = Poly(sum(x*(6*mean-x)*(x-mean)**2*(x-2*mean)**2 for x in xs), *xs)
    seed = MomentBasis(orbit_coeffs(Coeff(poly))).prove_hook()
    assert seed is not None
    assert sign_sos(seed, {}) is None
    assert sign_sos(seed, {x: (1, x) for x in xs}) is not None
