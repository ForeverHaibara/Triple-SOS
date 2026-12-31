from typing import TYPE_CHECKING

from sympy import Add, Poly, Rational

from .sextic_symmetric import (
    _structsos_sextic_hexagram_symmetric,
    _structsos_sextic_tree,
)
from .utils import CommonExpr, align_cyclic_group, inverse_substitution
from ..utils import intervals, rationalize_func, sum_y_exprs

if TYPE_CHECKING:
    from ....utils.expressions import Coeff


def structsos_nonic(coeff, real = True):
    """
    Nonics are polynomials of degree 9.

    Examples
    --------
    => s(ac2(a-b)4(b-c)2)-5p(a-b)2p(a) # doctest:+SKIP

    => s(20a6b2c+20a6bc2+20a5b4+40a5b3c-34a5b2c2-108a5bc3+20a5c4-34a4b4c-43a4b3c2+31a4b2c3+68a3b3c3) # doctest:+SKIP

    => s(a6b3+7a6c3-29a5b2c2+12a4bc4+9a3b3c3) # doctest:+SKIP

    References
    ----------
    [1] https://tieba.baidu.com/p/8457240407

    [2] https://tieba.baidu.com/p/7303219331
    """
    if not any(coeff(_) for _ in ((9,0,0),(8,1,0),(7,2,0),(2,7,0),(7,1,1))):
        if not any(coeff(_) for _ in ((6,3,0),(3,6,0),(1,8,0))):
            if all(coeff((i,j,k)) == coeff((j,i,k)) for (i,j,k) in ((5,4,0),(6,2,1),(5,3,1),(4,3,2))):
                return _structsos_nonic_hexagram_symmetric(coeff)
            if (coeff((5,4,0)) == 0 and coeff((6,1,2)) == 0) or (coeff((4,5,0)) == 0 and coeff((6,2,1)) == 0):
                return _structsos_nonic_gear(coeff)

        if not any(coeff(_) for _ in ((1,8,0),(6,2,1),(2,6,1),(5,4,0),(4,5,0))):
            if all(coeff((i,j,k)) == coeff((j,i,k)) for (i,j,k) in ((6,0,3),(5,3,1),(4,3,2))):
                return _structsos_nonic_hexagon_symmetric(coeff)

    if not any(coeff(_) for _ in
        ((8,1,0),(7,2,0),(5,4,0),(5,0,4),(8,0,1),(7,0,2),
         (6,2,1),(6,1,2),(5,3,1),(5,1,3),(4,3,2),(4,2,3))
    ):
        if coeff((9,0,0)) > 0 and all(coeff((i,j,k)) == coeff((j,i,k)) for (i,j,k) in ((9,0,0),(6,3,0))):
            return _structsos_nonic_symmetric_tree(coeff)

    return None


def _structsos_nonic_symmetric_tree(coeff: 'Coeff'):
    """
    Solve problems with similar structure as `s(a3-abc)s(a2+xab)s((a-b)2(a+b-xc)2)`.
    See details at `_structsos_sextic_tree`.

    The idea is to subtract `(x >= 1)`:
    `G(x) = s(a3-abc)/2s(a2+xab)s((a-b)2(a+b-xc)2)+(w-x3+3x-1)s(a(ab-c2)2(ac-b2)2)`
    to remove the outer edge so that the rest is a multiple of `a^2b^2c^2`. Here the coefficient of `a^9`
    and `a^6b^3` of `G(x)` are `1` and `w` respectively.

    Note that `G'(x) = -3(2x-1)p(a)s(a)2s(a2-ab)2 <= 0`. Hence x should be as large as possible, which
    would be the root of `-x^3+3x-1+w == 0`.

    Examples
    --------
    => s(a9+3a3b3(a3+b3)-5a7bc-4a4b4c+2p(a3))

    => s(4a9-25a7bc+14a6b3+14a6c3-16a4b4c+9a3b3c3)

    => 4/3s(a3-2/3abc)/2s(a2+3ab)s((a-b)2(a+b-3c)2)+p(a)s(a3b3-a2b2c2)+ s(a3(b3-c3)2)
    """
    c0 = coeff((9,0,0))
    if c0 <= 0:
        return None

    w, c6, c33, c411 = coeff((6,3,0)), coeff((7,1,1)), coeff((4,4,1)), coeff((5,2,2))
    w, c6, c33, c411 = [w / c0, c6 / c0, c33 / c0, c411 / c0]
    if w < -1:
        return None

    def _compute_tree_coeffs(x):
        c6_ = c6 - (-3*x**2 + 3*x - 3)
        c33_ = c33 - (-3*w - 6*x**2 + 6*x + 3)
        c411_ = c411 - (-3*w + 18*x**2 - 18*x)
        return c6_, c33_, c411_

    def _check_valid_x(x):
        c6_, c33_, c411_ = _compute_tree_coeffs(x)
        if c6_ < 0:
            return False
        if c6_ == 0 and c33_ >= 0 and c411_ >= 0:
            return True
        if c6_ > 0:
            u, v = c33_ / c6_, c411_ / c6_
            if u >= 2 and v >= -6:
                return True
            if u >= -1:
                det = 27*u**2 + 27*u*v + 54*u + v**3 + 18*v**2 + 54*v
                if (v >= -6 and det <= 0) or (v < -6 and det >= 0):
                    return True
        return False


    eq = coeff.from_list([-1, 0, 3, -1 + w], (coeff.gens[0],)).as_poly()
    if not coeff.is_rational:
        return None

    a, b, c = coeff.gens
    CyclicSum, CyclicProduct = coeff.cyclic_sum, coeff.cyclic_product

    x = rationalize_func(eq, _check_valid_x, validation_initial = lambda x: x >= 1, direction = 1)

    if x is not None:
        c6_, c33_, c411_ = _compute_tree_coeffs(x)
        def _get_func_x(x):
            # return pretty form of s(a2+xab)s((a-b)2(a+b-xc)2)
            if x == 2:
                return 2 * CyclicSum(a)**2 * CyclicSum(a**2-b*c)**2
            p, q = x.as_numer_denom()
            return (1/q) * CyclicSum(q*a**2 + p*b*c) * CyclicSum((a-b)**2 * (a+b-x*c)**2)

        solution = Add(
            c0/4 * CyclicSum(a) * CyclicSum((a-b)**2) * _get_func_x(x),
            (c0 * eq(x)) * CyclicSum(a*(a*b - c**2)**2 * (a*c - b**2)**2)
        )
        poly111 = 3 * c0 * (1 + 2*w + c6 + c33 + c411) + coeff((3,3,3))
        if poly111 < 0:
            return None
        c6_, c33_, c411_ = [c6_ * c0, c33_ * c0, c411_ * c0]
        tree_coeffs = {
            (6,0,0): c6_, (3,3,0): c33_, (4,1,1): c411_,
            (2,2,2): (-c6_-c33_-c411_)*3 + poly111
        }
        tree_solution = _structsos_sextic_tree(coeff.from_dict(tree_coeffs))
        if tree_solution is not None:
            return solution + tree_solution * CyclicProduct(a)

    return None


def _structsos_nonic_hexagon_symmetric(coeff: 'Coeff'):
    """
    Solve problems like s(a6b3+a3b6) + p(a)(...).

    Examples
    --------
    => s(4a6b3+4a6c3-59a5b3c+30a5b2c2-59a5bc3+74a4b4c+90a4b3c2+90a4b2c3-174a3b3c3)

    => s(a3)s(a3b3)+27p(a3)-6p(a2)s(ab(a+b))
    """
    c0 = coeff((6,3,0))
    if c0 <= 0:
        # this should be handled elsewhere
        return None

    c42, c33, c411, c321 = coeff((5,3,1)), coeff((4,4,1)), coeff((5,2,2)), coeff((4,3,2))
    c42, c33, c411, c321 = [c42 / c0, c33 / c0, c411 / c0, c321 / c0]

    a, b, c = coeff.gens
    CyclicSum, CyclicProduct = coeff.cyclic_sum, coeff.cyclic_product

    rem = coeff.poly111()
    if rem < 0:
        return None

    def hexagram(c33_, c411_, c321_):
        # Both main forms vanish at (1,1,1). After removing abc the
        # remaining symmetric sextic has only these orbits and the center.
        x, y, z = c0*c33_, c0*c411_, c0*c321_
        if not (x or y or z or rem):
            return Rational(0)
        return _structsos_sextic_hexagram_symmetric(coeff.from_dict({
            (3,3,0): x, (4,1,1): y, (3,2,1): z, (2,3,1): z,
            (2,2,2): rem - 3*(x+y+2*z)
        }))

    if c42 >= 0:
        # first try simple case, use s(a(ab-c2)2(ac-b2)2)
        c33_ = c33 + 3 + 2 * c42
        c411_ = c411 + 3 + 2 * c42
        c321_ = c321 - 2 * c42
        if c33_ >= 0 and c411_ >= 0:
            if c33_ + c411_ + c321_ >= 0 or  c33_ * c411_ - (c33_ + c411_ + c321_)**2 >= 0:
                solution = c0 * CyclicSum(a*(a*b - c**2)**2 * (a*c - b**2)**2) + (c0 * c42) * CyclicProduct(a) * CyclicProduct((a-b)**2)
                hexagram_solution = hexagram(c33_, c411_, c321_)
                if hexagram_solution is not None:
                    return solution + CyclicProduct(a) * hexagram_solution

    # Assuming c0 = 1
    # compute the coeffs after subtracting s(ab2-rabc)2s(ab2-abc)+s(ac2-rabc)2s(ac2-abc)+({c42}+(6r+3))p(a-b)2p(a)
    def _compute_hexagon_coeffs(r):
        diff = -12*r - 2*c42
        c33_ = c33 - diff
        c411_ = c411 - diff
        c321_ = c321 - (9*r**2 + 18*r + 2*c42)
        return c33_, c411_, c321_

    def _check_valid_r(r):
        if c42 + 6*r + 3 < 0:
            return False
        c33_, c411_, c321_ = _compute_hexagon_coeffs(r)
        if c33_ < 0 or c411_ < 0:
            return False
        tolerance = 0 if isinstance(r, Rational) else 1e-12
        if c33_ + c411_ + c321_ >= 0 or c33_ * c411_ - (c33_ + c411_ + c321_)**2 >= -tolerance:
            return True
        return False

    r = coeff.gens[0]
    c33_, c411_, c321_ = _compute_hexagon_coeffs(r)
    det = (c33_ * c411_ - (c33_ + c411_ + c321_)**2).as_poly(r)

    # print(sp.latex(det.subs(r,'x')), det(2))
    if coeff.is_rational:
        r = rationalize_func(det, _check_valid_r, validation_initial = lambda r: r >= 0, direction = 1)
    else:
        r = None

    if r is not None:
        solution = Add(
            c0 * CyclicSum(a*b*(b-r*c))**2 * CommonExpr.amgm((2,0,1),(1,1,1), (a,b,c)),
            c0 * CyclicSum(a*c*(c-r*b))**2 * CommonExpr.amgm((2,1,0),(1,1,1), (a,b,c)),
            (c0 * (c42 + 6*r + 3)) * CyclicProduct(a) * CyclicProduct((a-b)**2)
        )

        rest = hexagram(*_compute_hexagon_coeffs(r))
        if rest is not None:
            return solution + CyclicProduct(a)*rest


def _structsos_nonic_hexagram_symmetric(coeff: 'Coeff'):
    """
    Observe that
    f(a,b,c) = s(c5(a-b)4) + x^2s(a2b2c(a-b)4) - 2xp(a)s(3a4b2-4a4bc+3a4c2-4a3b3+2a2b2c2) >= 0
    because
    f*s(ab(a-b)4) = p(a)(xs(ab(a-b)4) - s(3a4b2-4a4bc+3a4c2-4a3b3+2a2b2c2))^2 + R*p(a-b)^2
    where
    R(a,b,c) = p(a-b)^2*s(a)s(ab) + p(a)s((a-b)^2)s(a^2(b-c)^2) / 4 >= 0

    Examples
    --------
    => s(a2b-abc)s(ab2-abc)s(a(b-c)2)-13p(a-b)2p(a)

    => s(2a6b2c+2a6bc2+5a5b4-34a5b3c+30a5b2c2-34a5bc3+5a5c4+16a4b4c+19a4b3c2+19a4b2c3-30a3b3c3)
    """
    c1, c2, c3, c4, c5, c6 = [coeff(_) for _ in ((5,4,0),(6,2,1),(5,3,1),(4,4,1),(5,2,2),(4,3,2))]
    if c1 < 0 or c2 < 0:
        return None

    a, b, c = coeff.gens
    CyclicSum, CyclicProduct = coeff.cyclic_sum, coeff.cyclic_product

    from .solver import _structural_sos_3vars_cyclic
    if c1 == 0:
        solution = _structural_sos_3vars_cyclic(coeff.as_poly().div((a*b*c).as_poly(a,b,c))[0])
        if solution is None:
            return None
        return CyclicProduct(a) * solution

    if c2 == 0:
        poly2 = CyclicSum(
            coeff((5,4,0)) * a**5*(b+c) + coeff((5,3,1)) * a**4*(b**2+c**2) + coeff((5,2,2)) * a**3*b**3\
            + coeff((4,4,1)) * a**4*b*c + coeff((4,3,2)) * a**3*b*c*(b+c)
        ).doit().as_poly(a,b,c) + (coeff((3,3,3)) * a**2*b**2*c**2).as_poly(a,b,c)
        solution = _structural_sos_3vars_cyclic(poly2)
        if solution is None:
            return None
        return inverse_substitution(coeff, solution, factor_degree = 1)

    def _compute_hexagram_coeffs(z):
        # Assume we subtract (c1)s(c5(a-b)4) +(c2)s(a2b2c(a-b)4) - 2zp(a)s(3a4b2-4a4bc+3a4c2-4a3b3+2a2b2c2) + wp(a-b)^2p(a)
        # where c1*c2 >= z^2
        # so that the remaining is a hexagram * p(a).
        w = c3 + 4*(c1 + c2) + 6*z
        c4_ = c4 - (-2*w+6*c2+8*z)
        c5_ = c5 - (-2*w+6*c1+8*z)
        c6_ = c6 - (2*w)
        return w, c4_, c5_, c6_


    def _compute_hexagram_discriminant(z):
        # We will check whether the hexagram is positive by discriminant
        # For details see _structsos_sextic_hexagram_symmetric

        w, c4_, c5_, c6_ = _compute_hexagram_coeffs(z)
        if w < 0 or c4_ < 0 or c5_ < 0:
            return False
        # print('z =', z, '(w,c4,c5,c6) =', (w, c4_, c5_, c6_))

        if c4_ == 0:
            return c5_ + c6_ >= 0
        if c5_ == 0:
            return c4_ + c6_ >= 0
        tolerance = 0 if isinstance(z, Rational) else 1e-12
        if c4_*c5_ >= (c4_ + c5_ + c6_)**2 - tolerance or c4_ + c5_ + c6_ >= 0:
            return True
        return False


    def _is_valid_z(z):
        return z >= 0 and z**2 <= c1*c2 and _compute_hexagram_discriminant(z)
    eq_z = Poly.from_list([1, 0, -c1*c2], coeff.gens[0])
    z = rationalize_func(eq_z, _is_valid_z, validation_initial = lambda z: z >= 0, direction = -1)
    if z is None:
        return None

    # Now we have z >= 0 such that the hexagram is positive
    w, c4_, c5_, c6_ = _compute_hexagram_coeffs(z)
    c7_ = coeff((3,3,3)) + 6*w + 12*z
    hexgram_coeffs_ = {
        (3,3,0): c4_,
        (4,1,1): c5_,
        (3,2,1): c6_,
        (3,1,2): c6_,
        (2,2,2): c7_,
    }
    hexagram = _structsos_sextic_hexagram_symmetric(coeff.from_dict(hexgram_coeffs_))
    if hexagram is None:
        return None

    ratio = z / c2
    c2_ratio2 = c2 * ratio**2
    solution = None
    if w >= 4* c2 * ratio:
        # Note that for simple case,
        # s(c5(a-b)4) + x^2s(a2b2c(a-b)4) - 2xp(a)s(3a4b2-4a4bc+3a4c2-4a3b3+2a2b2c2) + 4xp(a-b)^2p(a)
        # = s(c(a-b)4(xab-c2)2) >= 0
        solution = Add(*[
            c2 * CyclicSum(c*(a-b)**4*(a*b - ratio*c**2)**2),
            (w - 4*c2*ratio) * CyclicProduct((a-b)**2) * CyclicProduct(a),
            (c1 - c2_ratio2) * CyclicSum(c**5*(a-b)**4),
            hexagram * CyclicProduct(a),
        ])

    elif w >= 0:
        p1 = a*b*(a-b)**4 - ratio * (3*a**4*b**2 - 4*a**4*b*c + 3*a**4*c**2 - 4*a**3*b**3 + 2*a**2*b**2*c**2)
        p1 = p1.expand().together().as_coeff_Mul()

        multiplier = CyclicSum(a*b*(a-b)**4)
        p2 = w * CyclicProduct(a) * multiplier\
            + c2_ratio2 * CyclicProduct((a-b)**2) * CyclicSum(a) * CyclicSum(a*b) \
            + c2_ratio2 / 4 * CyclicProduct(a) * CyclicSum((a-b)**2) * CyclicSum(a**2*(b-c)**2)
        p2 = p2.together().as_coeff_Mul()

        y = [
            p1[0]**2 * c2,
            c1 - c2_ratio2,
            p2[0],
            Rational(1),
        ]
        exprs = [
            CyclicProduct(a) * CyclicSum(p1[1])**2,
            multiplier * CyclicSum(c**5*(a-b)**4),
            CyclicProduct((a-b)**2) * p2[1],
            hexagram * multiplier * CyclicProduct(a)
        ]
        solution = sum_y_exprs(y, exprs) / multiplier

    return solution


def _gear_free_vertex(coeff: 'Coeff', z, base, fixed):
    """Find a shift t of x = 1-v and the weight of the free vertex.

    Write the residual as (X, Y, S) with S = X + Y + r32. By homogeneity
    we can add lambda times the fixed vertex and normalize only at the end.
    The fixed vertex alone has already been checked. For fixed t it suffices
    to try lambda = 0, the three sign boundaries and the quadratic maximum.
    Substitution gives univariate polynomials of degree at most four in t.
    """
    A, B, D = base
    a, b, d = fixed
    gen = coeff.gens[0]
    # Work in the polynomial ring over the original coefficient field.
    X = coeff.from_list([2*z, A], (gen,)).rep
    Y = coeff.from_list([2, B], (gen,)).rep
    S = coeff.from_list([-1, 0, D], (gen,)).rep

    def _ratios():
        yield X.ring.zero
        # The sign boundaries of X, Y and S, then the maximum of
        # (X+a*lambda)*(Y+b*lambda) - (S+d*lambda)**2 if concave.
        for value, slope in ((X, a), (Y, b), (S, d)):
            if slope:
                yield -value / coeff.unwrap(slope)
        quadratic = a*b - d**2
        if quadratic < 0:
            linear = X*coeff.unwrap(b) + Y*coeff.unwrap(a) - S*coeff.unwrap(2*d)
            yield -linear / coeff.unwrap(2*quadratic)

    for ratio in _ratios():
        x = X + ratio*coeff.unwrap(a)
        y = Y + ratio*coeff.unwrap(b)
        total = S + ratio*coeff.unwrap(d)
        # On a coordinate boundary the three sign tests suffice.
        boundaries = [ratio, x, y, total]
        if x and y and total:
            boundaries.append(x*y - total**2)
        polys = [coeff.from_rep(f).as_poly() for f in boundaries if f.degree() > 0]
        for point in intervals(polys, coeff.domain):
            lam, r41, r33, h = (coeff.wrap(f.evaluate(0, point)) for f in (ratio, x, y, total))
            if lam >= 0 and _gear_valid(r41, r33, h):
                weight = 1 / (1 + lam)
                return coeff.wrap(point), weight, (weight*r41, weight*r33, weight*h)


def _gear_valid(x, y, total):
    return x >= 0 and y >= 0 and (total >= 0 or x*y >= total**2)


def _structsos_nonic_gear(coeff: 'Coeff'):
    """
    Solve problems like
    `s(ac^2(a-b)^4(b-c)^2)-5p(a-b)^2p(a) >= 0`

    There exists a very complicated solution by quadratic form.
    However, there exists much easier solution:
    s(c(a4b-3a3b2+5a3bc-3a3c2-a2b3-a2b2c-a2bc2+5ab3c-4ab2c2+4abc3-b3c2-b2c3)2)+6p(a)p(a-b)2s(a2-ab)+p(a)s(2a3b+a3c-6a2b2+3a2bc)2

    Examples
    --------
    => s(a6b2c-a5b3c+a5c4-a4b3c2)

    => s(a6b2c+a5c4-2a5bc3+2a5b2c2-4a5b3c-7a4b2c3+5a4b4c+4a3b3c3)

    => s(a6b2c+a5c4-2a5bc3-2a5b2c2-4a5b3c-6a4b2c3+19a4b3c2+3a4b4c-10a3b3c3)

    => s(ac2((b(a2-b2+1(ab-ac)+3(bc-ab)))+(((a2c-b2c)-2(a2b-abc)+5(ab2-abc))))2)

    Singular vertices:

    => s(a6b2c+2a5b3c-3a5b2c2-2a5bc3+a5c4+a4b4c-10a4b3c2+10a4b2c3)

    => s(a6b2c+8a5b3c+10a5b2c2+32a5bc3+16a5c4-32a4b4c+16a4b3c2+25a4b2c3-76a3b3c3)

    => s(a6b2c+2a5b3c-5a5b2c2+2a5bc3+a5c4-5a4b4c+13a4b3c2+13a4b2c3-22a3b3c3)

    Mixtures of a free and a fixed vertex:

    => s(8a6b2c+8a5b3c-18a5b2c2+4a5bc3+2a5c4-8a4b4c+a4b3c2+3a4b2c3)

    => s(4a6b2c+4sqrt(2)a5b3c-(2+8sqrt(2))a5b2c2+4a5bc3+2a5c4-(2sqrt(2)+6)a4b4c+6sqrt(2)a4b3c2+(2sqrt(2)+6)a4b2c3-(2sqrt(2)+8)a3b3c3)

    => s(2a6b2c-8a5b3c+14a5b2c2+8a5bc3+2a5c4+2a4b4c-21a4b3c2-5a4b2c3+6a3b3c3)

    => s(8a6b2c+4a5b3c-26a5b2c2+4a5bc3+2a5c4-8a4b4c-17a4b3c2+43a4b2c3-10a3b3c3)

    References
    ----------
    [1] https://tieba.baidu.com/p/8457240407
    """

    if not (coeff((5,4,0)) == 0 and coeff((6,1,2)) == 0):
        # reflect the polynomial
        sol = _structsos_nonic_gear(coeff.reflect())
        return align_cyclic_group(sol, coeff.gens)

    c1, c2 = coeff((4,5,0)), coeff((6,2,1))
    if c1 <= 0 or c2 <= 0:
        return None

    a, b, c = coeff.gens
    CyclicSum, CyclicProduct = coeff.cyclic_sum, coeff.cyclic_product

    # Normalize the coefficient of a^4 b^5 to 1. For each sign of z,
    # match the outer coefficients with a cyclic square and choose x
    # so that the remaining sextic after division by abc is symmetric.
    c2 = c2 / c1
    c42, c33, c24 = (coeff(m) / c1 for m in ((5,3,1), (4,4,1), (3,5,1)))
    c41, c32, c23 = (coeff(m) / c1 for m in ((5,2,2), (4,3,2), (3,4,2)))

    def _vertex(z, remainder):
        u = 1 - c42 / (2*z)
        v = c24 / 2 - z
        # Symmetry requires denominator * x = numerator.
        numerator = (3*u**2 + 2*u*z - 6*u - 3*v**2 - 6*v*z + 2*v
                     + c32 - c23 + 10*remainder - 2*z**2 + 2)
        denominator = 6*(u + v + z - 1)
        if denominator:
            x = numerator / denominator
        elif numerator:
            return None
        else:
            # For x = 1-v+t, (r41, r33, total) shifts by (2zt, 2t, -t**2).
            x = 1 - v

        r41 = c41 + 3*remainder - (2*u*z + v**2 + 2*v*z - 2*x*z + z**2)
        r33 = c33 - (u**2 - 2*u - 2*v - 2*x + 1)
        r32 = c32 + 4*remainder - (
            -2*u**2 - 2*u*v + 2*u*x - 2*u*z + 4*u + v**2 + 4*v*x
            + 2*v*z + x**2 + 4*x*z - 2*x - 2
        )
        return (z, u, v, x), (r41, r33, r41+r33+r32), not denominator

    def _weights(first, second):
        # X, Y and S = X+Y+Z are affine in w. Their zeros split
        # [0,1] into intervals of fixed signs. On S < 0 we also
        # need X*Y-S**2 >= 0, whose maximum may be interior.
        x1, y1, h1 = first
        x2, y2, h = second
        dx, dy, ds = x1-x2, y1-y2, h1-h
        for value, slope in ((x2, dx), (y2, dy), (h, ds)):
            if slope:
                yield -value/slope

        quadratic = dx*dy - ds**2
        if quadratic < 0:
            linear = dx*y2 + x2*dy - 2*h*ds
            yield -linear/(2*quadratic)

    def _decompose(z):
        # Account for a rational approximation from below by subtracting
        # (c2-z**2) * sum_cyc a*b**2*c**2*(a-b)**4.
        remainder = c2 - z**2
        if z <= 0 or remainder < 0:
            return None
        second = _vertex(-z, remainder)
        if second is not None and _gear_valid(*second[1]):
            return [(1, second[0])], second[1], remainder
        first = _vertex(z, remainder)
        if first is not None and _gear_valid(*first[1]):
            return [(1, first[0])], first[1], remainder

        if first is not None and second is not None:
            params1, r1, _ = first
            params2, r2, _ = second
            for w in _weights(r1, r2):
                if 0 < w < 1:
                    residual = tuple(w*x + (1-w)*y for x, y in zip(r1, r2))
                    if _gear_valid(*residual):
                        return [(w, params1), (1-w, params2)], residual, remainder

        # If both vertices are free, try each with the other at shift zero.
        for vertex, other in ((first, second), (second, first)):
            if vertex is None or not vertex[2]:
                continue
            (signed_z, u, v, x), base, _ = vertex
            fixed = other[1] if other is not None else (0, 0, 0)
            result = _gear_free_vertex(coeff, signed_z, base, fixed)
            if result is not None:
                t, weight, residual = result
                squares = [(weight, (signed_z, u, v, x+t))]
                if weight != 1:
                    squares.append((1-weight, other[0]))
                return squares, residual, remainder

    def _search():
        def _exact_root(square):
            eq = coeff.from_list([1, 0, -square], (a,)).as_poly()
            for factor, _ in eq.factor_list()[1]:
                if factor.degree() == 1:
                    z = coeff.wrap(-factor.rep.TC() / factor.rep.LC())
                    if z > 0:
                        return _decompose(z)

        # A free vertex requires c24*z = c42, possibly away from sqrt(c2).
        if c24 and c42:
            result = _decompose(abs(c42/c24))
            if result is not None:
                return result
        elif not c24 and not c42:
            # Both denominators vanish. Their common numerator must vanish too.
            square = (c32 - c23 + 10*c2 - 1) / 9
            if 0 < square <= c2:
                result = _exact_root(square)
                if result is not None:
                    return result

        if coeff.domain.is_AlgebraicField:
            # rationalize_func would perturb even an exact irrational root.
            result = _exact_root(c2)
            if result is not None:
                return result

        def _is_valid_z(t):
            return _decompose(coeff.convert(t)) is not None

        eq_z = coeff.from_list([1, 0, -c2], (a,)).as_poly()
        z = rationalize_func(eq_z, _is_valid_z, validation_initial=lambda z: z >= 0, direction=-1)
        if z is not None:
            return _decompose(coeff.convert(z))

    result = _search()
    if result is None:
        return None
    squares, (r41, r33, total), remainder = result
    r32 = total - r41 - r33
    hexagram = coeff.from_dict({
        (4,1,1): r41, (3,3,0): r33, (3,2,1): r32, (2,3,1): r32, (3,1,2): r32,
        (2,2,2): coeff.poly111()/c1 - 3*(r41 + r33 + 2*r32)
    })
    solution = _structsos_sextic_hexagram_symmetric(hexagram)
    if solution is None:
        return None

    weights, exprs = [], []
    for weight, (z, u, v, x) in squares:
        ker = b*(z*(a**2-b**2) + x*(a*b-a*c) + u*(b*c-a*b)) + a**2*c-b**2*c + v*(a**2*b-a*b*c)
        scale, ker = ker.expand().together().as_coeff_Mul()
        weights.append(c1 * weight * scale**2)
        exprs.append(CyclicSum(a*c**2*ker**2))
    weights.extend([c1 * remainder, c1])
    exprs.extend([CyclicSum(a*b**2*c**2*(a-b)**4), solution * CyclicProduct(a)])
    return sum_y_exprs(weights, exprs)
