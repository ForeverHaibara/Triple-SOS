from typing import TYPE_CHECKING

from sympy import Add, Integer
from sympy.polys.matrices.domainmatrix import DomainMatrix

# from .sextic_symmetric import _restructure_quartic_polynomial
from .quartic import structsos_quartic_param
from .quintic_symmetric import structsos_quintic_symmetric
from .utils import structsos_handle_uncentered
from ..utils import (
    congruence_solve,
    intervals,
    quadratic_weighting,
    sum_y_exprs,
)
from ....utils.polytools import poly_sqrt, coeff_wrt_drop

if TYPE_CHECKING:
    from ....utils.expressions import Coeff


def _solve_inverse_quartic(coeff: 'Coeff', m, p, n, r):
    """
    Solve a symmetric inverse quartic expression fast without callbacks. It only involves
    monoms inside the triangle `(a^4b^4, a^4c^4, b^4c^4)`. Hence it is equivalent to a
    quartic with respect to `ab`, `bc` and `ca`.

    Formally, it solves the problem:
    `s(a^4b^4 + p(a^4b^3c+a^4bc^3) + qa^4b^2c^2 + ra^3b^3c^2) >= 0`.
    """
    a, b, c = coeff.gens
    CyclicSum, CyclicProduct = coeff.cyclic_sum, coeff.cyclic_product
    if m >= 0 and m + 2*p + n + r >= 0:
        if m != 0 and (n - ((p / m)**2 - 1) * m) >= 0:
            y = [
                m / 2,
                (n - ((p / m)**2 - 1) * m) / 2 if m != 0 else Integer(0),
                m + 2*p + n + r
            ]
            exprs = [
                CyclicSum(a**2*(b - c)**2*(a*b + a*c + (p / m) *b*c)**2),
                CyclicProduct(a**2) * CyclicSum((a - b)**2),
                CyclicSum(a**3*b**3*c**2),
            ]
            return sum_y_exprs(y, exprs)

        elif p + m >= 0 and (n + 2*(p + m)) >= 0:
            y = [
                m / 2,
                p + m,
                (n + 2*(p + m)) / 2,
                m + 2*p + n + r
            ]
            exprs = [
                CyclicSum(a**2*(b-c)**2*(a*b + a*c - b*c)**2),
                CyclicProduct(a) * CyclicSum(a**3*(b - c)**2),
                CyclicProduct(a**2) * CyclicSum((a - b)**2),
                CyclicSum(a**3*b**3*c**2),
            ]
            return sum_y_exprs(y, exprs)


def _structsos_octic_symmetric_solve_quintic(coeff: 'Coeff'):
    """
    Call the quintic solver if the octic is a multiple of `a*b*c`.
    """
    dt = {}
    for (i,j,k), v in coeff.terms():
        if i>=1 and j>=1 and k>=1:
            dt[(i-1,j-1,k-1)] = v
        else:
            return None
    new_coeff = coeff.from_dict(dt)
    solution = structsos_quintic_symmetric(new_coeff)
    if solution is not None:
        a = coeff.gens[0]
        return solution * coeff.cyclic_product(a)
    return None


def structsos_octic_symmetric(coeff, real=True):
    if not all(coeff((i,j,k)) == coeff((j,i,k)) for (i,j,k) in (
            (7,1,0),(6,2,0),(5,3,0),(5,2,1),(4,3,1))):
        return

    solution = _structsos_octic_symmetric_sqr_axis(coeff)
    if solution is not None:
        return solution

    if coeff((8,0,0)) == 0 and coeff((7,1,0)) == 0:
        solution = _structsos_octic_symmetric_hexagon(coeff)
        if solution is not None:
            return solution
        if coeff.poly111() == 0:
            return _structsos_octic_symmetric_hexagon_lift(coeff)


def _simple_parameters(coeff: 'Coeff', boundaries):
    """Try simple points first, then the sign boundaries of the PSD conditions."""
    one = coeff.domain.one
    yield coeff.domain.zero
    yield one
    yield -one
    polys = [coeff.from_rep(p).as_poly() for p in boundaries if p.degree() > 0]
    if polys:
        yield from intervals(polys, coeff.domain)


def _hexagon_residual(form, r, H, X, Y, U, scale=1):
    """Return 4*rho and the symmetric block in the basis (P/2 + Q, -Q).

    For polynomial arguments, scale clears the common squared denominator
    of H, X, Y and U. All operations also work on ground elements.
    """
    rho, a, b, c = form
    return (
        rho*scale - 6*r*Y**2,
        a*scale - 2*r*X**2,
        b*scale + 2*r*X*(H - U),
        c*scale + 8*r*H*X - 2*r*U**2,
    )


def _hexagon_regular_kernels(coeff: 'Coeff', form, w1, w2, w4):
    """Normalize H = 1. The remaining equation is a hyperbola or two lines."""
    one = coeff.domain.one
    r, z = w4/2, w2/w4
    d = 4*one/9 - 4*z/3 - 2*w1/r
    t = coeff.from_list([1, 0], (coeff.gens[0],)).rep

    # (U - 2/3 - V)(U - 2/3 + V) = d. Store the common denominator
    # in H so that the PSD tests are polynomial even for d != 0.
    if d:
        curves = [(t, (t**2 + d)/2 + 2*t/3, (d - t**2)/2)]
    else:
        curves = [(t.ring.one, t, t - 2*one/3), (t.ring.one, t, 2*one/3 - t)]

    for H, U, V in curves:
        X, Y = (U - z*H)/3, (V - z*H)/3
        rho, a, b, c = _hexagon_residual(form, r, H, X, Y, U, H**2)
        for point in _simple_parameters(coeff, [rho, a, c, a*c - b**2]):
            den = H.evaluate(0, point)
            if den:
                yield r, one, X.evaluate(0, point)/den, Y.evaluate(0, point)/den, z


def _hexagon_flat_kernels(coeff: 'Coeff', form, w1):
    """Solve the zero-Hessian case by intersecting two intervals for X."""
    zero, one = coeff.domain.zero, coeff.domain.one
    rho, a, b, c = form
    det = a*c - b**2
    if coeff.wrap(c) < 0 or coeff.wrap(det) < 0:
        return
    if not w1:
        # Any nonzero kernel would only decrease the residual blocks.
        yield zero, zero, zero, zero, zero
        return

    # Normalize V - U = 1, put t = 1/(2r). Then Y = X + 1/3 and
    # U = 2*w1*t - 1/2. The residual block is PSD iff
    #     t * [[a, b], [b, c]] >= [X, U]^T [X, U].
    # For c > 0 this gives c*t >= U^2 and
    #     (X - b*U/c)^2 <= det * (c*t - U^2)/c^2.
    # The alternating block gives (X + 1/3)^2 <= rho*t/3.
    if not c:
        # PSD forces b = U = 0, fixing t.
        if coeff.wrap(w1) <= 0:
            return
        points = [one/(4*w1)]
    else:
        t = coeff.from_list([1, 0], (coeff.gens[0],)).rep
        U = 2*w1*t - one/2
        slack = c*t - U**2
        radius1 = slack*det/c**2
        radius2 = rho*t/3
        # Squared radii. The intervals meet iff gap >= 0 or
        # 4*radius1*radius2 >= gap^2, provided slack >= 0.
        gap = radius1 + radius2 - (b*U/c + one/3)**2
        points = _simple_parameters(coeff, [slack, gap, 4*radius1*radius2 - gap**2])

    for t in points:
        if coeff.wrap(t) <= 0:
            continue
        U = 2*w1*t - one/2
        if c:
            slack = c*t - U**2
            if coeff.wrap(slack) < 0:
                continue
            center, radius1 = b*U/c, det*slack/c**2
        else:
            center, radius1 = zero, a*t
        radius2 = rho*t/3
        delta = center + one/3
        # Try either center, otherwise equalize the two quadratic slacks.
        # The latter point is in the intersection whenever it is nonempty.
        if not delta or coeff.wrap(delta**2 - radius2) <= 0:
            X = center
        elif coeff.wrap(delta**2 - radius1) <= 0:
            X = -one/3
        else:
            X = (delta**2 + radius2 - radius1)/(2*delta) - one/3
        yield one/(2*t), zero, X, X + one/3, U - 3*X


def _hexagon_solution(coeff: 'Coeff', kernel, residual):
    """Complete the square in the ground field, then build the SOS expression."""
    r, H, X, Y, Z = kernel
    rho, m00, m01, m11 = residual
    a, b, c = coeff.gens
    cyclic_sum = coeff.cyclic_sum
    to_sympy = coeff.to_sympy
    terms = []
    if r:
        A, C = (X + Y)/2, (X - Y)/2
        B = Z + 2*A - C
        D = H - A - 2*B - 3*C
        A, B, C, D = map(to_sympy, (A, B, C, D))
        cubic = A*(a*b*(a+b) - c**3) + B*c**2*(a+b) + C*c*(a**2+b**2+c**2) + D*a*b*c
        terms.append(to_sympy(r) * cyclic_sum((a-b)**2 * cubic.expand().together()**2))
    if rho:
        terms.append(to_sympy(rho/4) * cyclic_sum(a)**2 * coeff.cyclic_product((a-b)**2))

    # Change from (P/2 + Q, -Q) back to (P, Q) for compact squares.
    if m00:
        y = 2*(m00 - m01)/m00
        t11 = (m00*m11 - m01**2)/m00
        if coeff.wrap(y) == 2:
            square = cyclic_sum(a)**2 * cyclic_sum(a*(b-c)**2)**2
        elif coeff.wrap(y) == -2:
            square = cyclic_sum(a*b*(a-b)**2)**2
        else:
            p = a**3*b + a*b**3 - a**2*b*c - a*b**2*c
            q = a**2*b**2 - a*b*c**2
            square = cyclic_sum((p + to_sympy(y)*q).expand().together())**2
        terms.append(to_sympy(m00/4) * square)
    else:
        # PSD already forces m01 = 0.
        t11 = m11
    if t11:
        terms.append(to_sympy(t11/4) * cyclic_sum(a**2*(b-c)**2)**2)
    return Add(*terms)


def _structsos_octic_symmetric_hexagon_sdp(coeff: 'Coeff'):
    """
    Solve symmetric octic inequalities without `a**8` and `a**7*b` terms and
    assuming `f(1,1,1) = 0`. A symmetry-adapted SDP has block size 2, 1, 4.
    This solver further assumes the size-4 block has rank 1.

    Look for a single standard-representation kernel `K` with weight `r >= 0`.
    The remaining blocks are `rho * R^2` and a quadratic form in `P`, `Q`, where
    ```
        R = s(a) * p(a-b)
        P = s(a^3*b + a*b^3 - a^2*b*c - a*b^2*c)
        Q = s(a^2*b^2 - a*b*c^2)
        K = (a-b) * (A*(a*b*(a+b)-c^3) + B*c^2*(a+b) + C*c*(a^2+b^2+c^2) + D*a*b*c).
    ```
    Set `H = A+2B+3C+D`, `X = A+C`, `Y = A-C`, `Z = B+C-2A`, `U = 3X+Z`, `V = 3Y+Z`.
    Matching coefficients in `f - r*s(K^2)` gives three equations
    ```
        w4 = 2*r*H^2,   w2 = 2*r*H*Z,   2*w1 = r*(4*H*X + V^2 - U^2).
    ```
    The other four coefficients determine the residual blocks directly.
    A single kernel need not suffice when `w4 > 0`.

    The hessian of `f` at `(a,b,c) = (1,1,1)` is exactly
    `w4 * [[2,-1,-1],[-1,2,-1],[-1,-1,2]]`.

    See also a similar algorithm at :func:`_structsos_sextic_full_sdp`.

    Examples
    --------
    :: ineqs = []

    => (s(a2(b2-c2)2)-3/8p(a-b)2)s(a2)+s(a4(b-c)2)s(a2)/8

    => s(4a4b2-7a4bc+4a4c2+8a3b3-12a3b2c-12a3bc2+15a2b2c2+a4(b-c)2)s(a2-ab)

    => (85/336p(a-b)2+s(bc(a-b)(a-c)(a+b)(a+c))-16/15s(a2bc(b-c)2))s(a2-ab)

    => s(a3(bc(a+b+c)((a-2b)(a-2c)-bc)+a(a-b-c)(a-3b-3c)(b-c)2))

    => s(a2(a-(b+c))2((b-c)2+bc)(a-b)(a-c))

    => s((a-b)2(ab(a+b)-c3+2c2(a+b))2)

    => s((a-b)2(ab(a+b)-c(a2+b2+2c2)-4abc)2)

    => s((a-b)2(ab(a+b)-c3+2abc)2)

    => s((a-b)2(ab(a+b)+c(a2+b2)-4abc)2)+s(a2b2-abc2)2

    => s((a-b)2(ab(a+b)+3c2(a+b)-c(a2+b2+2c2)-4abc)2)

    => s(ab(a-b)2)2+p(a-b)2s(a)2

    => s((a-b)2(ab(a+b)-c3+sqrt(2)c2(a+b))2)
    """
    m, p, n, h, q, ell, k = [
        coeff(key) for key in ((6,2,0),(5,3,0),(4,4,0),(6,1,1),(5,2,1),(4,3,1),(4,2,2))]
    if 2*m < abs(h) or coeff.poly111() != 0:
        return None

    w1 = q + h + 2*m
    w2 = ell + 2*n + 3*p - h
    w4 = k + 4*ell + 5*n + 8*q + 12*p + 8*h + 18*m
    if w4 < 0 or (w4 == 0 and w2 != 0):
        return None

    # Use raw domain elements for ring arithmetic and wrap only for ordering.
    form = (2*m - h, 2*m + h, 2*m + h - p - w1, 2*m + n - 2*p - 4*w1)
    form = tuple(map(coeff.unwrap, form))
    w1, w2, w4 = map(coeff.unwrap, (w1, w2, w4))
    if w4:
        kernels = _hexagon_regular_kernels(coeff, form, w1, w2, w4)
    else:
        kernels = _hexagon_flat_kernels(coeff, form, w1)

    for kernel in kernels:
        r, H, X, Y, Z = kernel
        residual = _hexagon_residual(form, r, H, X, Y, 3*X + Z)
        rho, a, b, c = residual
        if all(coeff.wrap(v) >= 0 for v in (rho, a, c, a*c - b**2)):
            return _hexagon_solution(coeff, kernel, residual)
    return None


def _structsos_octic_symmetric_hexagon(coeff: 'Coeff'):
    """
    Try to solve symmetric octic hexagon, without terms a^8, a^7b and a^7c.

    For octics and structural method, the core is not to handle very complicated cases.
    Instead, we explore the art of sum of squares by using simple tricks.
    """
    c1, c2, c3, c4 = [coeff(_) for _ in ((6,2,0),(5,3,0),(6,1,1),(5,2,1))]
    if c1 < 0 or 2*c1 + c3 < 0:
        return None

    solution = _structsos_octic_symmetric_hexagon_sdp(coeff)
    if solution is not None:
        return solution

    if c1 == 0 and c2 == 0:
        if coeff((4,4,0)) == 0:
            return _structsos_octic_symmetric_solve_quintic(coeff)
        return _structsos_octic_symmetric_hexagram(coeff)

    if not coeff.is_rational:
        return None

    a, b, c = coeff.gens
    CyclicSum, CyclicProduct = coeff.cyclic_sum, coeff.cyclic_product

    if True:
        # Case 1. use s(a(b-c)2)2s(xa2+yab)+p(a-b)2s(za2+wab)
        x_ = c1/2 + c3/4
        y_ = c1 + c2/4 + c3/2 + c4/4
        z_ = c1/2 - c3/4
        w_ = -c1 + 3*c2/4 - 3*c3/2 - c4/4
        # print(x_, y_, z_, w_)
        if x_ >= 0 and z_ >= 0 and x_ + y_ >= 0 and z_ + w_ >= 0:
            m_ = coeff((4,4,0)) - (-2*w_ + 2*x_ + 2*y_ + 2*z_)
            p_ = coeff((4,3,1)) - (w_ - 8*x_ - 7*y_)
            n_ = coeff((4,2,2)) - (2*w_ + 44*x_ - 18*y_ - 4*z_)
            r_ = coeff((3,3,2)) - (-2*w_ - 18*x_ + 22*y_ + 2*z_)
            solution = _solve_inverse_quartic(coeff, m_, p_, n_, r_)
            if solution is not None:
                return Add(
                    solution,
                    CyclicSum(a*(b-c)**2)**2 * CyclicSum(x_*a**2 + y_*b*c),
                    CyclicProduct((a-b)**2) * CyclicSum(z_*a**2 + w_*b*c)
                )

        if True:
            # Case 2.
            # use xs((a-b)2((a2b+a2c+ab2-ac2+b2c-bc2)+y(ac2+bc2-2abc))2)+p(a-b)2s(za2+wab)
            # this enables nontrivial equality cases on the symmetric axis
            if 2*c1 + c3 == 0 and c2 + c4 != 0:
                return None
            x_ = (2*c1 + c3)/8
            y_ = -2*(2*c1 + c2 + c3 + c4)/(2*c1 + c3) if 2*c1 + c3 != 0 else Integer(0)
            z_ = (2*c1 - c3)/4
            w_ = (10*c1 + 6*c2 + c3 + 2*c4)/4
            if x_ >= 0 and z_ >= 0 and z_ + w_ >= 0:
                m_ = coeff((4,4,0)) - (-2*w_ + 2*x_*y_**2 - 4*x_*y_ + 2*z_)
                p_ = coeff((4,3,1)) - (w_ - 4*x_*y_**2 + 6*x_*y_ + 2*x_)
                n_ = coeff((4,2,2)) - (2*w_ + 6*x_*y_**2 + 20*x_*y_ + 4*x_ - 4*z_)
                r_ = coeff((3,3,2)) - (-2*w_ - 20*x_*y_ + 2*z_)
                solution = _solve_inverse_quartic(coeff, m_, p_, n_, r_)
                if solution is not None:
                    return Add(
                        solution,
                        x_ * CyclicSum((a-b)**2 * (a**2*b+a**2*c+a*b**2+(y_-1)*a*c**2+b**2*c+(y_-1)*b*c**2-2*y_*a*b*c)**2),
                        CyclicProduct((a-b)**2) * CyclicSum(z_*a**2 + w_*b*c)
                    )


    return None


def _octic_lift_bases(coeff: "Coeff", sextics, cubics):
    """Restrict each square by the real zeros on the symmetric axis.

    Write `F(x+1,x+t,x-t) = f0(x) + f2(x)*t^2 + f4(x)*t^4 + ...`
    This chart includes (1,0,0) at `x=0`, and `D = 4*t^2*(1-t^2)^2`.
    All conditions at conjugate roots are imposed together by remainders.
    """
    K = coeff.domain
    x, t, c = coeff.ring.gens
    chart = [(x, x+1), (t, x+t), (c, x-t)]

    def expand_axis(poly, order):
        g = poly.compose(chart).drop(c)
        return [coeff_wrt_drop(g, 1, i) for i in range(0, order+1, 2)]

    f0, f2, f4 = expand_axis(coeff.rep, 4)
    if not f0 or f0.degree() > 6:
        return [], []

    # x^2 divides f0. The remaining degree is at most four, hence any
    # other repeated roots come from factors of degree at most two.
    x = f0.ring.gens[0]
    quotient, rem = f0.div(x**2)
    if rem:
        return [], []
    divisor = roots = x
    for g, mult in quotient.sqf_list()[1]:
        if mult < 2:
            continue
        if g.degree() == 2:
            disc = g.get((1,), K.zero)**2 - 4*g.LC*g.get((0,), K.zero)
            if coeff.wrap(disc) < 0:
                continue
        divisor *= g**(mult//2)
        roots = roots.lcm(g)

    # At roots of transverse, each cubic vanishes. If the coefficient
    # A*u^2+B*u+C of t^4 after x -> x+u*t^2 has a double root, a sextic
    # S must also satisfy 2*A*S2-B*S0' = 0 there. Clear 2*A before
    # reducing modulo the factor, so even multiple roots need no division.
    transverse = roots.gcd(f2)
    A2, B = f0.diff(0).diff(0), f2.diff(0)
    tangent = transverse.gcd(2*A2*f4 - B**2)

    # On the axis M has degree <= 2, so deg(S0) <= 1 + deg(f0)//2.
    # The sextic basis has axis degrees 4,3,2,1,0,0 in this order.
    sextics = sextics[3 - f0.degree()//2:]
    if len(sextics) - divisor.degree() - tangent.degree() > 3:
        return [], []

    def reduce_basis(basis, degree):
        columns = []
        for poly in basis:
            if degree == 3:
                conditions = [(expand_axis(poly, 0)[0], transverse)]
            else:
                s0, s2 = expand_axis(poly, 2)
                conditions = [(s0, divisor), (A2*s2 - B*s0.diff(0), tangent)]
            column = []
            for g, mod in conditions:
                rem = g.rem(mod)
                column.extend(rem.get((i,), K.zero) for i in range(mod.degree()))
            columns.append(column)
        if not columns[0]:
            return basis
        mat = DomainMatrix(columns, (len(basis), len(columns[0])), K)
        kernel = mat.transpose().nullspace().rep.to_list()
        return [sum(p.mul_ground(v) for p, v in zip(basis, row) if v).monic() for row in kernel]

    return reduce_basis(sextics, 6), reduce_basis(cubics, 3)


def _octic_lift_pencil(coeff: "Coeff", multipliers, blocks):
    """Match coefficients in `M*f = S'QS + D*T'RT` and normalize x+y=1."""
    K = coeff.domain
    columns = [-m*coeff.rep for m in multipliers]
    for factor, basis in blocks:
        for i, p in enumerate(basis):
            columns.extend(factor*p*q*(1 if i == j else 2) for j, q in enumerate(basis[:i+1]))
    # One representative of each orbit of degree 12.
    monoms = [(12-j-k, j, k) for k in range(5) for j in range(k, (12-k)//2+1)]
    rows = [[p.get(m, K.zero) for p in columns] for m in monoms]
    mat = DomainMatrix(rows, (len(rows), len(columns)), K)
    space = mat.nullspace().rep.to_list()
    if not 1 <= len(space) <= 2:
        return

    # A nonzero PSD multiplier has strictly positive trace.
    if space[0][0] + space[0][1] == K.zero:
        space.reverse()
    norm = space[0][0] + space[0][1]
    if not norm:
        return
    base = [v/norm for v in space[0]]

    def unpack(entries):
        values = iter(entries[3:])
        grams = []
        for _, basis in blocks:
            n = len(basis)
            gram = [[None]*n for _ in range(n)]
            for i in range(n):
                for j in range(i+1):
                    gram[i][j] = gram[j][i] = next(values)
            grams.append(gram)
        return grams

    if len(space) == 1:
        # The caller checks both the multiplier and the constant Gram blocks
        # by congruence when constructing the certificate.
        yield base[:3], unpack(base)
        return

    # Parameterize by an actual entry, independent of nullspace scaling.
    scale = space[1][0] + space[1][1]
    direction = [v-scale*u for u, v in zip(base, space[1])]
    j = next(i for i, v in enumerate(direction) if v)
    direction = [v/direction[j] for v in direction]
    base = [u-base[j]*v for u, v in zip(base, direction)]
    t = coeff.from_list([1, 0], (coeff.gens[0],)).rep
    entries = [t*v + u for u, v in zip(base, direction)]
    x, y, z = entries[:3]
    grams = unpack(entries)
    boundaries = [x, y, 4*x*y-z**2]
    for gram in grams:
        n = len(gram)
        if n:
            # A real symmetric Q is PSD iff det(s*I+Q) has nonnegative
            # coefficients. Include isolated feasible roots in the search.
            matrix = DomainMatrix(gram, (n, n), K[t.ring.symbols])
            boundaries.extend((-matrix).charpoly()[1:])

    for point in _simple_parameters(coeff, boundaries):
        if all(coeff.wrap(p.evaluate(0, point)) >= 0 for p in boundaries):
            evaluated = [[[p.evaluate(0, point) for p in row]
                            for row in gram] for gram in grams]
            yield [p.evaluate(0, point) for p in (x, y, z)], evaluated


def _structsos_octic_symmetric_hexagon_lift(coeff: 'Coeff'):
    """
    Require `f(1,1,1) = 0`.

    Lift a centered symmetric octic with a zero at (1,0,0) by four degrees.
    With `p=sum(a)`, `W=p^2-3*sum(ab)`, `V=prod(3*a-p)/2` and `D=prod((a-b)^2)`,
    seek a certificate
    ```
        (x*W^2 + y*p^2*W + z*p*V)*f = sum(S_i^2) + D*sum(T_i^2)
    ```
    with nonnegative weights, symmetric sextics S_i and symmetric cubics T_i.
    Use the axis zeros to reduce both bases before matching coefficients.
    Only solve systems with at most one free parameter after normalization.

    Examples
    --------
    :: ineqs = []

    => s((a(b+c)(2a+b+c))2(a-b)(a-c))

    => 4s(bc(a+b)(a+c)(a-b)(a-c)(3a+b)(3a+c))+9s(a)2p(a-b)2

    => s(bc(a-b)(a-c)(a(b+c)-(b-c)2)2)

    => (s(ab)(s(a)2-4s(ab))-s(a)p(a))2+48p(a)2(s(a)2-4s(ab))

    => (s(ab)(s(a)2-4s(ab))-3s(a)p(a))2+108p(a)2(s(a)2-4s(ab))

    => 2s(c2(a-b)2(ab+sqrt(2)(a+b-c)2)2)+(4sqrt(2)+1)(s(a)2-4s(ab))p(a-b)2
    """
    a, b, c = coeff.ring.gens
    p = a+b+c
    W = p**2 - 3*(a*b+b*c+c*a)
    V = (3*a-p)*(3*b-p)*(3*c-p)/2
    D = ((a-b)*(b-c)*(c-a))**2
    sextics, cubics = _octic_lift_bases(
        coeff, [p**4*W, p**3*V, p**2*W**2, p*W*V, W**3, V**2], [p**3, p*W, V])
    if not sextics or len(sextics) > 3:
        return
    multipliers = [W**2, p**2*W, p*V]
    blocks = [(coeff.ring.one, sextics), (D, cubics)]
    a, b, c = coeff.gens
    p = a + b + c

    def squares(basis, gram):
        if not basis:
            return Integer(0)

        def square(row):
            values = row._rep.rep.to_list()[0]
            poly = sum(g.mul_ground(v) for g, v in zip(basis, values))
            # Keep the lexicographically largest monomial of each orbit.
            terms = {(i,j,k): v/3 if i == j == k else v for (i,j,k), v in poly.items()
                     if (i,j,k) == max((i,j,k), (j,k,i), (k,i,j))}
            return coeff.cyclic_sum(coeff.from_dict(terms).as_poly().as_expr().together())**2

        return congruence_solve(coeff.as_matrix(gram, (len(basis), len(basis))), square)

    for (x, y, z), grams in _octic_lift_pencil(coeff, multipliers, blocks):
        # 2*M = sum_cyc (b-c)^2 * (x*(p-3a)^2 + z*p*(p-3a) + y*p^2).
        mul = quadratic_weighting(coeff, x, z, y, [p-3*a, p])
        if mul is None:
            continue
        sym = squares(sextics, grams[0])
        alt = squares(cubics, grams[1])
        if sym is not None and alt is not None:
            return 2*(sym + coeff.cyclic_product((a-b)**2)*alt) \
                / coeff.cyclic_sum((b-c)**2 * mul.together())


@structsos_handle_uncentered
def _structsos_octic_symmetric_hexagram(coeff: 'Coeff'):
    """
    Solve octic symmetric hexagram, where all terms are inside the triangle
    `(a^6bc,...)` and `(a^4b^4,...)`.

    It first tries to subtract some `s(a**2*(b-c)**2*(a*b+a*c-(t+1)*b*c)**2)`
    so that `coeff((4,4,0))` vanishes, and the remaining polynomial has
    nonnegative symmetric axis. The range of `t` is determined by computing
    the discriminant of the (quartic) symmetric axis.

    If it fails, it calls `_structsos_lifted_vr` and lifts the degree
    of the polynomial.

    Examples
    --------
    => s(bc(a2+1/2a(b+c)-bc)2(a-b)(a-c))

    => s((a-b)2(a+b-3c)2)s(a2b2)+2s(a2(b-c)2(ab+ac-3/2bc)2)-p(a-b)2s(2a2-2ab)

    => s(2a6bc-3a5b2c-3a5bc2+a4b4+3a4b2c2)

    => s(bc(2a4+a3b+a3c+a2b2+9a2bc+a2c2-3ab2c-3abc2+b2c2)(a-b)(a-c))

    => 24s((a+b-c)(a-b)2(a+b-3c)2)p(a)+s(a2b2(ab-ac)(ab-bc))

    => p(a)s((3b+3c-a)(b-c)2(b+c-(sqrt(2)+2)a)2)+4s(a2(b-c)2(ab+ac-sqrt(2)bc)2)

    => 256p(a)s((64a+(b+c))(a+b-59/16c)(a+c-59/16b)(a-b)(a-c))+s(a2b2(ab-bc)(ab-ca))

    => s(bc(a-b)(a-c)(a-2b)(a-2c)(a-3b)(a-3c))

    => s(bc(a-b)(a-c)(a2-2a(b+c)+5bc)(a-2b)(a-2c))

    => s(a4)s(a4)-3abcs(a5)-s((a2-bc)4)
    """
    if coeff((4,4,0)) == 0:
        if coeff((6,1,1)) >= 0:
            return _structsos_octic_symmetric_solve_quintic(coeff)
    if coeff((4,4,0)) <= 0 or coeff((6,1,1)) <= 0:
        return

    axis = coeff.as_poly()(1,1)

    axis, rem = axis.div(axis.from_list([1, -2, 1], axis.gens[0], domain=axis.domain))
    if not rem.is_zero:
        return
    if axis.degree() != 4:
        return

    lc = axis.LC()
    lc2 = coeff((4,4,0))/lc
    axis = axis.monic()

    _, a3, a2, a1, a0 = axis.rep.to_list()

    B, C, D, E = [
        axis.from_list(l, axis.gens[0], domain=axis.domain)
            for l in [[a3], [-lc2, 0, a2], [2*lc2, a1], [-lc2 + a0]]
    ]
    A = 1
    I = C**2 - 3*B*D + 12*A*E
    J = 72*A*C*E + 9*B*C*D - 27*A*D**2 - 27*B**2*E - 2*C**3
    disc = 4*I**3 - J**2

    gen = axis.from_list([1, 0], axis.gens[0], domain=axis.domain)

    for t in intervals([disc, gen], domain=disc.domain):
        if coeff.wrap(t) >= 0:
            # s(a2(b-c)2(b+c-(t+1)a)2)
            subtraction = {
                (4, 4, 0): 1,
                (4, 3, 1): -t - 1,
                (4, 2, 2): t**2 + 2*t,
                (4, 1, 3): -t - 1,
                (4, 0, 4): 1,
                (3, 4, 1): -t - 1,
                (3, 3, 2): 1 - t**2,
                (3, 2, 3): 1 - t**2,
                (3, 1, 4): -t - 1,
                (2, 4, 2): t**2 + 2*t,
                (2, 3, 3): 1 - t**2,
                (2, 2, 4): t**2 + 2*t,
                (1, 4, 3): -t - 1,
                (1, 3, 4): -t - 1,
                (0, 4, 4): 1
            }
            subtraction = coeff.from_dict(subtraction) * coeff((4,4,0))
            remain = coeff - subtraction

            solution = _structsos_octic_symmetric_solve_quintic(remain)
            if solution is not None:
                a, b, c = coeff.gens
                t = coeff.wrap(t)
                return solution + coeff((4,4,0))/2 * coeff.cyclic_sum(
                    a**2*(b-c)**2*(a*b+a*c-(t+1)*b*c)**2)

    # fallback to dense symmetric solver
    # if the above method fails

    from .dense_symmetric import _structsos_lifted_vr
    return _structsos_lifted_vr(coeff)


def _structsos_octic_symmetric_sqr_axis(coeff: 'Coeff'):
    """
    Solve the symmetric octic inequality
    ```
    F(a,b,c) = s((a**3-u/2*a**2*(b+c)+v*a*b*c-w/2*b*c*(b+c))**2*(a-b)*(a-c)) + p(a-b)**2*(x*s(a**2-a*b)+y*s(a)**2)
    ```
    The symmetric axis of `F` is `(a**3 - u*a**2 + v*a - w)**2*(a - 1)**2`.

    Examples
    --------
    :: ineqs = []

    => 6s(a6(a-b)(a-c))-p(a-b)2(3s(a2)+s(a)2)

    => s(a4(sqrt(4/3)a-b-c)2(a-b)(a-c))

    => (3s(a4(a-b-c)2(a-b)(a-c))+p(a-b)2s(a)2)+4p(a-b)2s(14a2-17ab)

    => s(a2(3a-2b-2c)4(a-b)(a-c))

    => s(a8-4a7b-4a7c+33a6b2-44a6bc+33a6c2-96a5b3+84a5b2c+84a5bc2-96a5c3+132a4b4-36a4b3c-183a4b2c2-36a4bc3+132a3b3c2)

    => s((a-b)(a-c)(a-2b)(a-2c)(a-3b)(a-3c)(a-4b)(a-4c))

    => (4(s((a3-5/4a2(b+c)+abc)2(a-b)(a-c))+p(a-b)2(-17/48s(a2-ab)+7/24s(a)2)))

    => s(a2(a-b)(a-c))s(a2-ab)2-p(a-b)2s(3/2a2) # doctest:+SKIP
    """
    if coeff((8,0,0)) <= 0:
        return
    a, b, c = coeff.gens
    poly = coeff.as_poly()
    axis = poly.eval((1,1))
    axis, rem = axis.div(coeff.from_list([1, -2, 1], (c,)).as_poly())
    if axis.degree() != 6 or (not rem.is_zero):
        return
    _sqrt = poly_sqrt(axis)
    if _sqrt is None:
        return
    _, u, v, w = _sqrt[1].monic().rep.to_list()
    u, w = -u, -w
    lc = axis.rep.LC()
    if u - v + w - 1 == 0:
        # TODO: has (a-1)**4
        return

    margin = poly.eval((0, 1))
    x = (margin.rep.eval(-1) / lc - (u + 2)**2)/12
    y = (margin.rep.eval(2) / lc - (7*u**2 - 62*u + 18*w**2 + 12*x + 127))/36

    u, v, w, x, y, lc = [coeff.wrap(i) for i in [u, v, w, x, y, lc]]

    # print(f'octic symmetric sqr axis: (u, v, w, x, y) = {(u, v, w, x, y)}')

    x_para_l = -(u + 2)**2/12
    y_para_l = (2*u**2 - 2*u*w + w**2 - 8*w - 4)/12
    if x < x_para_l:
        # equivalent to F(0,1,-1) < 0
        return


    CyclicSum, CyclicProduct = coeff.cyclic_sum, coeff.cyclic_product

    if y >= y_para_l:
        x2 = lc/2 * (x - x_para_l)
        y2 = lc *(y - y_para_l)
        return lc * _solve_octic_symmetric_sqr_axis_parabola(coeff, u, v, w, y_para_l) \
            + x2 * CyclicProduct((a-b)**2)*CyclicSum((a-b)**2)\
            + y2 * CyclicProduct((a-b)**2)*CyclicSum(a)**2

    if u - w - 2 != 0:
        x_para = (-w**2 + 4*w + 12*y - 4)*(-4*u**2 + 4*u*w - w**2 + 12*w + 12*y + 12)/(48*(u - w - 2)**2)
        if x >= x_para:
            x2 = lc/2 * (x - x_para)
            return lc * _solve_octic_symmetric_sqr_axis_parabola(coeff, u, v, w, y) \
                + x2 * CyclicProduct((a-b)**2)*CyclicSum((a-b)**2)

    eq0 = coeff.from_list([2, v + w - 4], (a,)).as_poly()
    x_cubic = eq0 * coeff.from_list([1, 4 - v - w], (a,)).as_poly()**2
    x_cubic = x_cubic.mul_ground(2/(u - v + w - 1)/27).add_ground((u + 2*v + w + 2)*(7*u + 2*v + w + 14)/108)
    y_cubic = coeff.from_list([4, 0, 2*u**2 + 4*u*v - v**2 - 6*v*w - 6*w**2 + 12*w - 36], (a,)).as_poly()
    y_cubic = y_cubic.mul_ground(-coeff.domain.one/36)

    eq1 = x_cubic.add_ground(-x)
    eq2 = y_cubic.add_ground(-y)

    for z in intervals([eq0, eq1, eq2], coeff.domain):
        x1 = coeff.wrap(x_cubic.rep.eval(z))
        y1 = coeff.wrap(y_cubic.rep.eval(z))
        if x >= x1 and y >= y1:
            cb = _solve_octic_symmetric_sqr_axis_cubic(coeff, u, v, w, z)
            if cb is not None:
                return lc * cb\
                + (lc * (x - x1))/2 * CyclicProduct((a-b)**2)*CyclicSum((a-b)**2)\
                + (lc * (y - y1)) * CyclicProduct((a-b)**2)*CyclicSum(a)**2

    if u - w - 2 != 0:
        y_para_t = coeff.from_list([-4*(u - w - 2)**2,
            2*u**3 + 2*u**2*v + 4*u**2*w - 18*u**2 - 6*u*v*w - 16*u*v - 9*u*w**2 + 10*u*w \
                + 60*u + 3*v*w**2 + 24*v*w + 20*v + 5*w**3 - 9*w**2 - 44*w - 60], (a,)
            ).as_poly().mul_ground(1/(u - v + w - 1)/12)
        # x_para_t = (-w**2 + 4*w + 12*y - 4)*(-4*u**2 + 4*u*w - w**2 + 12*w + 12*y + 12)/(48*(u - w - 2)**2)
        y_para_t12 = y_para_t.mul_ground(12)
        x_para_t = y_para_t12.add_ground(-(w - 2)**2) * y_para_t12.add_ground(
            -4*u**2 + 4*u*w - w**2 + 12*w + 12).mul_ground(1/(u - w - 2)**2/48)

        area = x_para_t * y_cubic + x_cubic.mul_ground(y) + y_para_t.mul_ground(x)\
                - x_para_t.mul_ground(y) - y_para_t * x_cubic - y_cubic.mul_ground(x)

        for z in intervals([eq0, eq1, area], area.domain):
            xa = x_para_t.rep.eval(z)
            ya = y_para_t.rep.eval(z)
            xb = x_cubic.rep.eval(z)
            yb = y_cubic.rep.eval(z)
            xa, xb, ya, yb = [coeff.wrap(i) for i in [xa, xb, ya, yb]]
            if xa != xb and (x - xa) * (x - xb) <= 0:
                weight = (xb - x) / (xb - xa)
                y_comb = weight*ya + (1 - weight)*yb

                if y >= y_comb:
                    cb = _solve_octic_symmetric_sqr_axis_cubic(coeff, u, v, w, z)

                    if cb is not None:
                        return (lc * weight) * _solve_octic_symmetric_sqr_axis_parabola(
                            coeff, u, v, w, ya
                        )\
                            + (lc * (1 - weight)) * cb\
                            + (lc * (y - y_comb)) * CyclicProduct((a-b)**2)*CyclicSum(a)**2
    return


def _solve_octic_symmetric_sqr_axis_parabola(coeff: 'Coeff', u, v, w, y):

    """
    Solve the symmetric octic inequality
    ```
    F(a,b,c) = s((a**3-u/2*a**2*(b+c)+v*a*b*c-w/2*b*c*(b+c))**2*(a-b)*(a-c)) + p(a-b)**2*(x*s(a**2-a*b)+y*s(a)**2)
    ```
    where `(x, y)` lies on the parabola
    ```
    x = (-w**2 + 4*w + 12*y - 4)*(-4*u**2 + 4*u*w - w**2 + 12*w + 12*y + 12)/(48*(u - w - 2)**2)
    ```
    """
    a, b, c = coeff.gens
    CyclicSum = coeff.cyclic_sum
    if u - w - 2 == 0:
        # u = w + 2, but x == x_para_l
        assert y == (u - 4)**2/12
        return CyclicSum((a - b)**2) * CyclicSum(
            (2*a**3 - u*a**2*b - u*a**2*c + 2*(u + v)/3*a*b*c).together()
        )**2/2

    dt = {
        (0, 0, 3): -4*u*w - 4*u + 2*w**2 + 20*w + 24*y,
        (0, 1, 2): 6*u**2 - 12*u*w - 12*u + 9*w**2 - 36*y + 12,
        (0, 2, 1): -6*u**2 + 4*u*w + 4*u + w**2 + 16*w + 12*y + 12,
        (0, 3, 0): 12*u - 12*w - 24,
        (1, 1, 1): 12*u*v + 4*u*w - 8*u - 12*v*w - 24*v - 8*w**2 + 16*w + 48*y,
        (1, 2, 0): -6*u**2 + 8*u*w + 20*u - w**2 - 16*w - 12*y - 12,
        (2, 0, 1): -6*u**2 + 4*u*w + 4*u + w**2 + 16*w + 12*y + 12,
        (3, 0, 0): 12*u - 12*w - 24,
    }
    for monom, value in dt.copy().items():
        dt[(monom[1], monom[0], monom[2])] = value
    poly = coeff.from_dict(dt)
    return CyclicSum(poly.as_poly().expr.together()**2*(a - b)**2) \
        / (288*(u - w - 2)**2)


def _solve_octic_symmetric_sqr_axis_cubic(coeff: 'Coeff', u, v, w, z):
    """
    Solve the symmetric octic inequality
    ```
    F(a,b,c) = s((a**3-u/2*a**2*(b+c)+v*a*b*c-w/2*b*c*(b+c))**2*(a-b)*(a-c))
        + p(a-b)**2*(x*s(a**2-a*b)+y*s(a)**2)
    ```
    where `(x, y)` lies on a cubic curve parametrized by
    ```
    x = (u + 2*v + w + 2)*(7*u + 2*v + w + 14)/108
        + 2*(-v - w + z + 4)**2*(v + w + 2*z - 4)/(27*u - 27*v + 27*w - 27)
    y = -(2*u**2 + 4*u*v - v**2 - 6*v*w - 6*w**2 + 12*w + 4*z**2 - 36)/36,
    ```
    """
    z = coeff.wrap(z)
    D = u - v + w - 1
    if D == 0:
        return

    a, b, c = coeff.gens
    CyclicSum, CyclicProduct = coeff.cyclic_sum, coeff.cyclic_product

    if (v + w + 2*z - 4)/(27*D) >= 0:
        dt = {
            (0, 0, 4): 2*u + 2*v + 6*w - 4*z,
            (0, 1, 3): -4*u - 7*v + 3*w + 2*z - 6,
            (0, 2, 2): 10*u + 4*v + 6*w + 4*z + 6,
            (0, 3, 1): -8*u + v + 3*w - 2*z - 18,
            (0, 4, 0): 18,
            (1, 1, 2): 10*u - 14*v - 12*w + 4*z + 24,
            (1, 2, 1): 4*u + 4*v - 6*w - 8*z - 18,
            (1, 3, 0): -10*u - v - 3*w + 2*z,
            (2, 2, 0): 4*u + 10*v + 4*z + 12,
        }
        for m, k in dt.copy().items():
            dt[(m[1], m[0], m[2])] = k
        p1 = coeff.from_dict(dt)
        p2 = CyclicSum(((u+v+3*w-2*z-9)*a**2 + (2*u-4*v+2*z+6)*b*c).together())**2
        return (CyclicSum(p1.as_poly().expr.together()**2*(a-b)**2) / 324\
            + (v + w + 2*z - 4)/(27*(u - v + w - 1)) * CyclicProduct((a-b)**2)*p2)/CyclicSum((a-b)**2)

    # general case: lift 4 degrees and
    # there exists a completely-symmetric solution

    A = 4 - v - w + z
    if A == 0:
        return

    C = 2*u - v + 3*w + 2*z - 6
    U = 9*(w - 4)

    E = 4*A*C - 2*C*D + D*U
    if E == 0:
        return
    R = A*C - 2*C*D + D*U
    S = 5*A*C - 18*A*D + 2*C*D - D*U
    m1, m0 = -R/E, -S/E

    T0 = 15*A*C - 8*A*D - 9*C*D - 2*D**2 + 5*D*U
    Tl = 3*A*C - 4*A*D - 3*C*D + 2*D**2 + D*U
    Tm = 12*A*C - 10*A*D - 9*C*D + 2*D**2 + 4*D*U

    Hl = (
        A**2*C*(3*C - 8*D)
        + A*D*(-6*C**2 + 20*C*D + 2*C*U - 108*C - 8*D*U + 216*D)
        + D**2*(-8*C*D + 2*C*U + 4*D*U - U**2)
    )
    Hm = 2*(
        A**2*C*(6*C - 22*D)
        + A*D*(9*C**2 + 10*C*D - 8*C*U - 54*C + 2*D*U + 108*D)
        + D**2*(-6*C**2 - 4*C*D + 7*C*U + 2*D*U - 2*U**2)
    )
    Hc = (
        A**2*(15*C**2 - 280*C*D + 396*D**2)
        + A*D*(54*C**2 + 52*C*D - 38*C*U + 108*C
               - 144*D**2 + 32*D*U - 216*D)
        + D**2*(-24*C**2 + 8*C*D + 22*C*U - 4*D*U - 5*U**2)
    )

    # With K = 108*A**2, q, g and h have affine numerators in l.
    Q1, Q0 = 1 + 4*m1, 5 + 4*m0
    G1, G0 = -2*(Tl + Tm*m1), -2*(T0 + Tm*m0)
    H1, H0 = -(Hl + Hm*m1), -(Hc + Hm*m0)

    # 4*h*q - g**2 = (aa*l**2 + bb*l + cc)/K**2.
    aa = 4*H1*Q1 - G1**2
    bb = 4*(H1*Q0 + H0*Q1) - 2*G1*G0
    cc = 4*H0*Q0 - G0**2

    def candidates():
        # The second determinant's vertex can miss the first PSD interval.
        if aa:
            yield -bb/(2*aa)
        boundaries = [
            [-m1**2, 1-2*m0*m1, 1-m0**2],  # 1 + l - m(l)**2
            [aa, bb, cc], [H1, H0], [Q1, Q0],
        ]
        polys = [coeff.from_list(row, (a,)).as_poly() for row in boundaries]
        for point in intervals(polys, coeff.domain):
            yield coeff.wrap(point)

    for l in candidates():
        m = m1*l + m0
        if (1+l-m**2 >= 0 and (aa*l+bb)*l+cc >= 0
                and H1*l+H0 >= 0 and Q1*l+Q0 >= 0):
            break
    else:
        return

    # Evaluate the two blocks at the chosen parameter.
    K = 108*A**2
    N1 = (H1*l + H0)/K
    N2 = (G1*l + G0)/K
    N3 = (Q1*l + Q0)/K

    I = (-u - 2*w + z + 5)*(u + 2*w + 2*z - 5)
    p1 = [
        6*D,
        D*(-3*u - 6),
        -3*D**2 + D*(8*u + 7*w + z - 10) + I,
        D*(2*u - 8*w - 2*z + 20) - 2*I,
        6*D**2 + D*(-10*u - 14*w - 2*z + 20) - 2*I,
        D*(u + 5*w + 2*z - 14) + 2*I,
        D*(-12*u - 6*w - 6*z + 42) - 6*I
    ]
    p2 = [
        coeff.convert(0),
        3*D,
        D*(-u + w + z - 13) + I,
        D*(-4*u - 2*w - 2*z + 14) - 2*I,
        D*(2*u - 8*w - 2*z + 20) - 2*I,
        -3*D**2 + D*(7*u + 11*w + 2*z - 20) + 2*I,
        18*D**2 + D*(-30*u - 42*w - 6*z + 78) - 6*I
    ]

    def comb_p1_p2(line):
        c1, c2 = map(coeff.convert, line)
        monoms = [(6, 0, 0), (5, 1, 0), (4, 2, 0), (4, 1, 1), (3, 3, 0), (3, 2, 1), (2, 2, 2)]
        dt = dict(zip(monoms, [i*c1 + j*c2 for i, j in zip(p1, p2)]))
        for (i,j,k), val in dt.copy().items():
            if j != k and i != j:
                dt[(i,k,j)] = val
        dt[(2,2,2)] = dt[(2,2,2)]/3
        dt = {(i-2, j, k): val for (i,j,k), val in dt.items()}
        return CyclicSum(a**2*coeff.from_dict(dt).as_poly().as_expr().together())**2


    conv = coeff.convert
    e1 = coeff.from_dict({(1,0,0): 1, (0,1,0): 1, (0,0,1): 1}).as_poly()
    e2 = coeff.from_dict({(1,1,0): 1, (0,1,1): 1, (1,0,1): 1}).as_poly()
    e3 = coeff.from_dict({(1,1,1): 1}).as_poly()
    p3 = (e1**3).mul_ground(conv(u + v + 3*w - 2*z - 9)) + e1*e2.mul_ground(conv(6*A))

    p40 = D**3 + 3*(-3*w + z - 6)*D**2 + (-u - 2*w + z + 5)*(3*(u - 4*w + 1)*D - 2*I)
    p41 = 54*A**2*(v + w + 2*z - 4)
    p4 = (e1**3).mul_ground(conv(p40)) + e3.mul_ground(conv(p41))

    def comb_p3_p4(line):
        poly = (p3.mul_ground(conv(line[0])) + p4.mul_ground(conv(line[1])))
        dt = poly.rep.to_dict()
        dt = {
            (2,0,0): dt.get((3,0,0), 0),
            (1,1,0): dt.get((2,1,0), 0),
            (1,0,1): dt.get((2,0,1), 0),
            (0,1,1): dt.get((1,1,1), poly.domain.zero)/3
        }
        poly = coeff.from_dict(dt).as_poly()
        return CyclicProduct((a-b)**2) * CyclicSum(a*poly.as_expr())**2

    # print('params =', (u,v,w,z), (1,2*(m+1),2*m+2+l), (N1,N2,N3))

    L = 1/D**2/36
    part1 = quadratic_weighting(coeff, L, 2*(m + 1)*L, (2*m + 2 + l)*L, mapping=comb_p1_p2)
    if part1 is None:
        return
    part2 = quadratic_weighting(coeff, N1*L, N2*L, N3*L, mapping=comb_p3_p4)
    if part2 is None:
        return

    mul = structsos_quartic_param(coeff, 1, m, l, m, -(2*m + l + 1))
    if mul is None:
        return None

    return (part1 + part2)/mul
