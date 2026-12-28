"""Low-rank real SOS of symmetric ternary forms over the coefficient field."""
from typing import TYPE_CHECKING

from sympy import QQ, ZZ, FiniteField, Poly, prod
from sympy.combinatorics import CyclicGroup
from sympy.external.gmpy import sqrt as isqrt
from sympy.ntheory import factorint, nextprime, sqrt_mod
from sympy.polys.polyclasses import DMP
from sympy.utilities import subsets

from ....utils.monomials import poly_reduce_by_symmetry

from ....utils.pqr import _symmetrize
from ....utils.polytools import (
    FLINT_VERSION, _IS_GROUND_TYPES_FLINT,
    dmp_gf_factor, poly_sqrt, coeff_wrt_drop
)

if TYPE_CHECKING:
    from typing import Callable, Optional

    from sympy import Expr
    from sympy.polys.rings import PolyElement, PolyRing

    from .utils import Coeff


class SymmetricChart:
    """Represent a symmetric ternary form on `W=1`, retaining its degree.

    Write `p=a+b+c`, `W=p^2-3(ab+bc+ca)` and `V=(3a-p)(3b-p)(3c-p)/2`.
    Then `E=W^3-V^2=27(a-b)^2(b-c)^2(c-a)^2/4` vanishes on the axes.
    On `W=1` use `x=p` and `v=V`. The elementary symmetric functions
    become `x`, `(x^2-1)/3` and `(x^3-3x+2v)/27`. Thus multiplying the
    input by `W` changes only the degree used by `restore`.

    The first two ring generators stand for `x,v` in `g`. All three
    retain their original meaning in the homogeneous forms `p,W,V`.
    """
    def __init__(self, coeff: 'Coeff'):
        self.coeff = coeff
        f, _, _ = _symmetrize(coeff.rep)
        x, v = coeff.ring.drop(2).gens
        q, r = (x**2 - 1)/3, (x**3 - 3*x + 2*v)/27
        self.g = sum(((x**i * q**j * r**k).mul_ground(z)
                      for (i, j, k), z in f.items()), x.ring.zero)

        a, b, c = coeff.ring.gens
        self.p = a+b+c
        self.W = self.p**2 - 3*(a*b+b*c+c*a)
        self.V = (3*a-self.p)*(3*b-self.p)*(3*c-self.p)/2
        a, b, c = coeff.gens
        self.W_expr = coeff.cyclic_sum((a-b)**2)/2
        self.E_expr = 27*coeff.cyclic_product((a-b)**2)/4

    def restore(self, f: 'PolyElement', degree: int) -> 'Optional[PolyElement]':
        """Restore the missing powers of `W` or reject an incompatible weight."""
        result = self.coeff.ring.zero
        for (i, j), z in f.items():
            k = degree - i - 3*j
            if k < 0 or k % 2:
                return None
            result += (self.p**i*self.V**j*self.W**(k//2)).mul_ground(z)
        return result

    def symmetric(self, f: 'PolyElement') -> 'Expr':
        """Print a homogeneous symmetric form with one term per cyclic orbit."""
        if len(f) <= 1:
            return f.as_expr()
        poly = self.coeff.from_rep(f).as_poly()
        reduced = poly_reduce_by_symmetry(poly, CyclicGroup(3))
        scale, reduced = reduced.primitive()
        return scale*self.coeff.cyclic_sum(reduced.as_expr())

    def norm(self, A: 'PolyElement', B: 'PolyElement') -> 'Expr':
        """Express `W A^2 + 2V AB + W^2 B^2` using differences of coordinates."""
        a, b, c = self.coeff.ring.gens
        scale, f = (A + (a+b-2*c)*B).primitive()
        return self.coeff.to_sympy(scale)**2 * self.coeff.cyclic_sum(
            (a-b).as_expr()**2 * f.as_expr()**2)/2


def _half_norm(f: 'PolyElement', conjugate: "Callable[['PolyElement'], 'PolyElement']"):
    """Find a monic `h` with `f` proportional to `h*conjugate(h)`."""
    pool = {g.monic(): m for g, m in f.factor_list()[1]}
    half = f.ring.one
    while pool:
        g, m = pool.popitem()
        h = conjugate(g).monic()
        if g == h:
            if m % 2:
                return None
            m //= 2
        elif pool.pop(h, 0) != m:
            return None
        half *= g**m
    return half


def _ground_roots(f: 'PolyElement'):
    """Yield distinct roots in the ground field. Sample zero if `f` vanishes identically."""
    zero = f.ring.domain.zero
    if not f:
        yield zero
        return
    for g, _ in f.factor_list()[1]:
        if g.degree() == 1:
            yield -g.get((0,), zero)/g.LC


def _poly_sqrt(f: 'PolyElement'):
    """Return `(scale, h)` for `f = scale*h^2` in the same univariate ring."""
    p = Poly.from_dict(dict(f), *f.ring.symbols, domain=f.ring.domain)
    result = poly_sqrt(p)
    if result is not None:
        return result[0], f.ring.from_dict(result[1].rep.to_dict())


def _parameters(ring: 'PolyRing', a: 'PolyElement', b: 'PolyElement', c: 'PolyElement',
                s0: 'PolyElement', s1: 'PolyElement', d: int):
    """Yield candidate pairs `(u,t)` for a certificate of degree `2d`.

    The axis fixes `S0=s0(x)+v*s1(x)` modulo `E=1-v^2`. Initially
    `(H-S0^2)/E = a(x)+2b(x)v+c(x)v^2` for the normalized input `H`.
    Lifting to `S=S0+E*U` with `U=u*x^(d-5)+t` subtracts `2*S0*U+E*U^2`
    from this residual. Only `d=7` allows a free `t`.

    For the updated coefficients, `D=ac-b^2` must be a scalar times a
    square in `x^2`. With two parameters only try `D=0`.
    """
    K = ring.domain
    x, u, *rest = (ring if d == 7 else ring.drop(2)).gens
    U = u*x**(d-5) + (rest[0] if rest else 0)
    a, b, c, s0, s1 = (f.set_ring(x.ring) for f in (a, b, c, s0, s1))
    D = (a - 2*s0*U - U**2)*(c + U**2) - (b - s1*U)**2
    if not D:
        yield K.zero, K.zero
        return
    cs = [coeff_wrt_drop(D, x, i) for i in range(D.degree(x), -1, -2)]

    def common_roots(eqs):
        gcd = eqs[0].ring.zero
        for eq in eqs:
            gcd = gcd.gcd(eq)
            if gcd.degree() == 0:
                return
        yield from _ground_roots(gcd)

    if rest:
        # For two parameters only try the inexpensive D identically zero case.
        for i in (0, 1):
            pure = [f.drop(1-i) for f in cs if f and f.degree(1-i) == 0]
            if pure:
                for z in common_roots(pure):
                    for w in common_roots([f.evaluate(i, z) for f in cs]):
                        yield (z, w) if i == 0 else (w, z)
                break
        return

    # If the leading coefficient vanishes, try its roots directly.
    lead = cs[0]
    for z in _ground_roots(lead):
        yield z, K.zero
    n = (len(cs)-1)//2
    if len(cs) % 2 == 0:
        return
    # Match the formal square root without dividing by a parameter.
    p, eqs = [lead.ring.one], []
    for i, ci in enumerate(cs[1:], 1):
        r = lead**(i-1)*ci - sum(p[j]*p[i-j] for j in range(max(1, i-n), min(n, i-1)+1))
        if i <= n:
            p.append(r/2)
        else:
            eqs.append(r)
    for z in common_roots(eqs or [lead.ring.zero]):
        yield z, K.zero


def _parity_norm(coeff: 'Coeff', a: 'PolyElement', k: int):
    """Split `a(x) = B^2 + lam*C^2` with `B,C` of parity `k,k-1`.

    Substituting `x=sqrt(-lam)*y` turns conjugation into `y -> -y`.
    A nonzero extreme coefficient coming from `C` determines the square
    class of `lam`. Otherwise take norms at odd-degree factors of `a(sqrt(y))`.
    """
    if not a:
        yield a, coeff.domain.zero, a
        return
    x, = a.ring.gens
    K = coeff.domain
    if any(i % 2 for i, in a):
        return
    candidates = [a[(i,)] for i in (a.degree(), min(a)[0]) if (i//2-k) % 2]
    if not candidates:
        h = a.ring.from_dict({(i//2,): z for (i,), z in a.items()})
        candidates = [f[(0,)]/f.LC for f, m in h.factor_list()[1]
                      if m % 2 and f.degree() % 2 and (0,) in f]
    for lam in candidates[:1] or [K.convert(i) for i in (1, 2, 3, 5, 6, 7)]:
        if not (coeff.wrap(lam) > 0):
            continue
        h = a.ring.from_dict({(i,): z*(-lam)**(i//2-k) for (i,), z in a.items()})
        half = _half_norm(h, lambda f: f.compose(x, -x))
        if half is None:
            continue
        for scale in _ground_roots(x**2 - (-1)**(k+half.degree())*h.LC):
            B = a.ring.zero
            C = a.ring.zero
            for (i,), z in half.items():
                term = (x**i).mul_ground(z*scale*(-lam)**((k-i)//2))
                if (i-k) % 2:
                    C += term
                else:
                    B += term
            yield B, lam, C


def _split_lines(coeff: 'Coeff', a: 'PolyElement', b: 'PolyElement', c: 'PolyElement', u, d: int):
    """Split the residual `a(x)+2b(x)v+c(x)v^2 = B^2+lam*C^2`.

    For a certificate of degree `2d`, write `B=i+jv` and `C=n+kv`
    with coefficients in `K[x]`. The lift `S=A+vB` contains the term
    `(1-v^2)*u*x^(d-5)`. Since `A` has weight at most `d-1` and `v`
    has weight 3, `j` must start with `-u*x^(d-5)`. Absorb the scale
    of `k` into `lam` so `k` is zero or `x^(d-6)`. Recover `i,n` from
    `b=ij+lam*nk` and `ac-b^2=lam*(ik-jn)^2`.

    Yield `((i,j), lam, (n,k))` for each recovered pair.
    """
    x, = a.ring.gens
    zero = a.ring.zero
    if not c:
        if not b:
            for i, lam, n in _parity_norm(coeff, a, d-2):
                yield (i, zero), lam, (n, zero)
        return
    constants = _ground_roots(x**2 - c.get((0,), coeff.domain.zero)) if d == 7 else [coeff.domain.zero]
    for z in constants:
        j = -(x**(d-5)).mul_ground(u) + z
        rem = c - j**2
        if not rem:
            i, err = b.div(j)
            if not err:
                sq = _poly_sqrt(a - i**2)
                if sq and coeff.wrap(sq[0]) >= 0:
                    yield (i, j), sq[0], (sq[1], zero)
        elif d >= 6 and coeff.wrap(rem.LC) > 0:
            k, lam = x**(d-6), rem.LC
            if rem != (k**2).mul_ground(lam):
                continue
            sq = _poly_sqrt(a*c - b**2)
            if sq is None:
                continue
            for scale in _ground_roots(x**2 - sq[0]/lam):
                det = sq[1].mul_ground(scale)
                i, r1 = (b*j + (k*det).mul_ground(lam)).div(c)
                n, r2 = (b*k - j*det).div(c)
                if not r1 and not r2:
                    yield (i, j), lam, (n, k)


LOW_RANK_DEGREES = (8, 10, 12, 14)


def structsos_low_rank_symmetric(coeff: 'Coeff'):
    """Try a standard and an alternating square on a symmetric ternary form."""
    if coeff.total_degree() not in LOW_RANK_DEGREES or not coeff.is_symmetric():
        return None
    return _structsos_low_rank_symmetric(SymmetricChart(coeff))


def _structsos_low_rank_symmetric(chart: SymmetricChart):
    """Try `H = N(A,B) + lam*E*C^2` in half degrees `d=5,6,7`.

    In `SymmetricChart`, `H` is the input or its product with `W`, divided
    by the leading coefficient on `v=1`. The weights of `A,B,C` are
    `d-1,d-2,d-3`. Since `N = (A+vB)^2 + (1-v^2) B^2`, the axis square
    root determines `S=A+vB` modulo `E=1-v^2` by parity. The residual
    `(H-S^2)/E` is at most quadratic in `v`, so its determinant constrains
    the lift. Recover `B,C` from the residual and check the identity.

    Examples
    --------
    => s(bc(a-b)(a-c)(a(b+c)-(b-c)2)2)

    => s(b3c3(a-b)(a-c)(a(b+c)-(b-c)2)2)

    => 4s(a)6(s(a2-ab)s(a)2+p(2a-b-c)s(a)+s(a2-ab)2)+135p(a-b)2s(a2-ab)2

    => 16s(a)8(s(a2-ab)s(a)2+p(2a-b-c)s(a)+s(a2-ab)2)+135p(a-b)2p(2a-b-c)2
    """
    coeff, g = chart.coeff, chart.g
    x, v = g.ring.gens
    axis = _poly_sqrt(g.evaluate(v, coeff.domain.one))
    if not axis or not (coeff.wrap(axis[0]) > 0):
        return None
    weight, L = axis
    H = g.quo_ground(weight)
    E = 1-v**2
    half = coeff.total_degree()//2

    def join(f, h):
        return f.set_ring(g.ring) + v*h.set_ring(g.ring)

    for d in (half, half+1):
        if not 5 <= d <= 7 or L.degree() >= d:
            continue
        S = sum((v**((d+1-i) % 2)*x**i).mul_ground(z) for (i,), z in L.items())
        R, err = (H-S**2).div(E)
        if err or R.degree(v) > 2:
            continue
        a, b, c = [coeff_wrt_drop(R, v, i) for i in range(3)]
        s0, s1 = [coeff_wrt_drop(S, v, i) for i in range(2)]
        b = b/2
        for u, t in _parameters(coeff.ring, a, b, c, s0, s1, d):
            U = (x.drop(v)**(d-5)).mul_ground(u) + t
            lines = _split_lines(coeff, a-2*s0*U-U**2, b-s1*U, c+U**2, u, d)
            for B, lam, C in lines:
                B, C = join(*B), join(*C)
                A = S + E*U.set_ring(g.ring) - v*B
                if (A+v*B)**2 + E*(B**2 + (C**2).mul_ground(lam)) != H:
                    continue
                A, B, C = [chart.restore(f, d-i) for i, f in enumerate((A, B, C), 1)]
                if A is None or B is None or C is None:
                    continue
                rhs = chart.norm(A, B) + coeff.to_sympy(lam)*chart.E_expr*chart.symmetric(C)**2
                content, rhs = rhs.as_content_primitive()
                return (coeff.to_sympy(weight)*content)*rhs/chart.W_expr**(d-half)


def eisenstein_norm(poly: 'PolyElement', modp: 'Optional[bool]' = None):
    """Return `(A, B, weight)` with `poly = weight*(A^2 + 3*B^2)`.

    The input is a nonzero homogeneous ternary form. The factors and the
    scalar belong to its original ring and field. The caller checks the
    sign of the scalar. Prefer modular splitting over `QQ` with FLINT,
    then try the Fourier involution for symmetric forms.
    """
    domain = poly.ring.domain
    if not poly or not domain.is_Exact:
        return None
    degree = sum(poly.LM)
    if degree % 2:
        return None
    if modp is None:
        modp = _IS_GROUND_TYPES_FLINT and FLINT_VERSION >= (0, 7, 0)
    methods = [_eisenstein_norm_fourier]
    if modp and domain.is_QQ:
        methods.insert(0, _eisenstein_norm_fp)
    for method in methods:
        pair = method(poly, degree//2)
        if pair is None:
            continue
        A, B = pair
        norm = A**2 + 3*B**2
        if norm:
            weight = poly.LC / norm.LC
            if norm.mul_ground(weight) == poly:
                return A, B, weight


def _eisenstein_norm_fourier(poly: 'PolyElement', d: int):
    """Split a symmetric form of degree `2d` by swapping Fourier coordinates.

    Write `p=a+b+c`, `h=(2a-b-c)/2` and `k=(b-c)/2`. The coordinates
    `u=h+sqrt(-3)*k` and `t=h-sqrt(-3)*k` are conjugates. On `p=1`,
    `ab+bc+ca=(1-ut)/3` and `abc=(1-3ut+u^3+t^3)/27`. Thus we can
    factor in the ground field and restore `p` by homogeneity.
    """
    f, rem, _ = _symmetrize(poly)
    if rem:
        return None
    u, t = poly.ring.drop(2).gens
    q, r = (1-u*t)/3, (1-3*u*t+u**3+t**3)/27
    F = sum(((q**j*r**k).mul_ground(z) for (_, j, k), z in f.items()), u.ring.zero)

    def swap(g):
        return u.ring.from_dict({(j, i): z for (i, j), z in g.items()})

    half = _half_norm(F, swap)
    if half is None:
        return None
    a, b, c = poly.ring.gens
    p, h, k = a+b+c, (2*a-b-c)/2, (b-c)/2
    W = h**2 + 3*k**2
    # Powers of h + sqrt(-3)*k as pairs of real polynomials.
    powers = [(poly.ring.one, poly.ring.zero)]
    for _ in range(d):
        G, H = powers[-1]
        powers.append((G*h - 3*H*k, G*k + H*h))
    A = B = poly.ring.zero
    for (i, j), z in half.items():
        if i + j > d:
            return None
        term = (p**(d-i-j)*W**min(i, j)).mul_ground(z)
        G, H = powers[abs(i-j)]
        A += term*G
        B += term*H if i >= j else -term*H
    return A, B


def _eisenstein_norm_fp(form: 'PolyElement', d: int):
    """Split a rational form of degree `2d` up to scale by modular factorization."""
    poly = Poly.from_dict(dict(form), *form.ring.symbols, domain=QQ).eval((1,))
    _, factors = poly.factor_list()
    A, B = poly.one, poly.zero
    for factor, m in factors:
        fpow = factor**(m//2)
        A, B = A * fpow, B * fpow
        if m % 2 == 0:
            continue
        f = factor.set_domain(ZZ)

        # make the leading term a square
        lcfactors = factorint(int(f.LC()))
        mul = int(prod([f for f, m in lcfactors.items() if m % 2 == 1]))
        if mul != 1:
            f = f.mul_ground(mul)

        result = _sqf_complex_factorizable_fp(f)
        if result is None:
            return None
        A1, B1 = result
        # Multiply (A + sqrt(-3) B) by (A1 + sqrt(-3) B1).
        A, B = A*A1 - 3*B*B1, A*B1 + B*A1

    def restore(f: Poly):
        # A and B can have different degrees after setting a=1.
        return form.ring.from_dict({(d-i-j, i, j): z for (i, j), z in f.rep.to_dict().items()})

    return restore(A), restore(B)


def _sqf_complex_factorizable_fp(poly: Poly, p: 'Optional[int]'=None):
    """
    Express `poly = A**2 + 3*B**2` assuming poly is on ZZ and square-free.

    Note
    -----
    * The poly should have domain ZZ.
    * The leading coefficient should be a square.

    Examples
    --------
    >>> from sympy.abc import a, b, c

    Examples
    --------
    >>> from sympy.abc import a, b
    >>> c = 1
    >>> p1 = (a**2+b**2+c**2)**2 - 3*(a**3*b + b**3*c + c**3*a)
    >>> p1 = p1.as_poly(a, b)
    >>> A, B = _sqf_complex_factorizable_fp(p1)
    >>> (A**2 + 3*B**2 - p1).is_zero
    True
    """
    if poly.is_zero:
        return poly, poly
    if not poly.domain.is_ZZ:
        return None
    def is_square(x):
        return isqrt(x)**2 == x
    if not is_square(poly.rep.LC()):
        return None
    d = poly.total_degree()
    if d % 2 != 0:
        return None

    u = len(poly.gens) - 1

    if p is None:
        # mignotte bound is too large (even for ZZ)
        # from sympy.polys.factortools import dmp_zz_mignotte_bound
        # bound = dmp_zz_mignotte_bound(f, u, ZZ)

        # we just use a heuristic bound
        bound = poly.max_norm() * 5 + 10

        p = 2*bound
        while p % 6 != 1:
            p = nextprime(p)
    w = sqrt_mod(-3, p)
    if w is None:
        return None
    K = FiniteField(p)
    invw = 1/K(w)

    poly_K = poly.set_domain(K)
    const, factors = dmp_gf_factor(poly_K.rep.to_list(), u, K)
    if len(factors) % 2 == 1:
        return None
    sqrt_const = sqrt_mod(int(const), p)
    if sqrt_const is None:
        return None

    factors = [(Poly.new(DMP(factor, K, u), *poly.gens), m) for factor, m in factors]
    degrees = [f.total_degree()*m for f, m in factors]

    def reconstruct(s):
        p1 = poly_K.one
        for i in s:
            f, m = factors[i]
            p1 *= f**m
        return p1
    def to_zz(p1):
        half_p = p//2
        p1 = p1.set_domain(ZZ)
        dt = {k: v if v <= half_p else v - p
              for k, v in p1.rep.to_dict().items()}
        return Poly.from_dict(dt, *poly.gens, domain=ZZ)

    point = [2]
    while len(point) <= u: # len(point) < len(poly.gens)
        point.append(nextprime(point[-1]))
    points = [point]

    inds = list(range(len(factors)))
    for s in subsets(inds, len(factors)//2):
        ns = tuple([i for i in range(len(factors)) if i not in s])
        if s > ns:
            continue
        ds = sum(degrees[i] for i in s)
        if ds * 2 != d:
            continue

        A = reconstruct(s).mul_ground(sqrt_const)
        B = reconstruct(ns).mul_ground(sqrt_const)
        A, B = to_zz((A + B)), to_zz((A - B).mul_ground(invw))

        if any(A(*point)**2 + B(*point)**2*3 != 4*poly(*point)
               for point in points):
            # quick check before expensive check
            continue

        if (A**2 + B**2*3 - 4*poly).is_zero:
            half = QQ.one/2
            return A.set_domain(QQ).mul_ground(half),\
                B.set_domain(QQ).mul_ground(half)
    return None
