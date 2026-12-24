from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple, Union

from sympy import Add, Poly, prod
from sympy.combinatorics.named_groups import CyclicGroup

from .decic_symmetric import _structsos_decic_symmetric
from .low_rank_symmetric import (
    SymmetricChart, eisenstein_norm, _structsos_low_rank_symmetric
)
from .utils import structsos_handle_uncentered
from ..bivariate import pair_coordinates
from ..univariate import prove_univariate
from ..utils import structsos_reorder_symmetry
from ....utils.monomials import (
    poly_reduce_by_symmetry, verify_symmetry, arraylize_sp, invarraylize
)
from ....utils.polytools import poly_sqrt

if TYPE_CHECKING:
    from sympy import Expr
    from sympy.polys.rings import PolyElement

    from ....utils.expressions import Coeff


def _linear_invert(u, v, d: int = 0) -> Optional[Tuple[int, 'Expr', 'Expr']]:
    """
    Returns n, u2, v2 such that `n, u2, v2 >= 0` and
    `u2 = u - (u + v)*n` and `v2 = v + (u + v)*n`. If
    `d` is provided, `n` is chosen to be close to `d`.
    Returns None if no such solution exists.

    This is equivalent to `-v/(u + v) <= n <= u/(u + v)`.

    Note that `a^(-n) == (-n*a + (n+1))  (mod (a-1)^2)` and
    `(u*a + v)*(-n*a + (n+1)) + n*u*(a-1)**2 == (u - (u + v)*n)*a + v + (u + v)*n`,
    so this implies:
    `u*a + v == (u2*a + v2)*a**n (mod (a-1)**2)`
    """
    s = u + v
    if s == 0:
        # if u >= 0 and v >= 0:
        if u == 0 and v == 0:
            return d, u, v
        return None
    if s < 0 or u < 0:
        return None
    if -v <= d * s <= u:
        n = d
    elif d * s > u:
        n = u // s
    else: # d < -v/(u+v) and v < 0
        # n = (-v - 1)//s + 1
        n = -(v // s)
    u2, v2 = u - s * n, v + s * n
    if not (n >= 0 and u2 >= 0 and v2 >= 0):
        return None
    return n, u2, v2


def sym_axis(coeff: 'Coeff', d: int = -1) -> Poly:
    """Compute f(a,1,1)."""
    if d == -1: d = coeff.total_degree()
    coeff_list = [0] * (d+1)
    for m, v in coeff.items():
        coeff_list[m[0]] += v
    a = coeff.gens[0]
    return coeff.from_list(coeff_list[::-1], gens=(a,)).as_poly()


def _homogenize_sym_axis(coeff: Union['Coeff', Poly], sym: Poly, d: int) -> 'Expr':
    """Homogenize f(a,1,1) to f(a,b,c) given degree."""
    a, b, c = coeff.gens
    s = [0]
    for (m,), v in sym.terms():
        k, r = divmod(d-m, 2)
        if r == 0:
            s.append(v * a**m * b**k * c**k)
        else:
            s.append(v/2 * a**m * b**(k+1) * c**k)
            s.append(v/2 * a**m * b**k * c**(k+1))
    return Add(*s)


def _homogenize_sym_proof(coeff: 'Coeff', sym_proof, d: int) -> 'Expr':
    """Homogenize the result from prove_univariate."""
    a, b, c = coeff.gens
    exprs = []
    for i in range(len(sym_proof)):
        leading = sym_proof[i][0]
        ld = leading.as_poly(a).degree()
        part_expr = []
        for k, v in sym_proof[i][1]:
            v2 = _homogenize_sym_axis(coeff, v, v.degree())
            rd = (d - ld - v.degree()*2) // 2
            part_expr.append(k * v2**2 * b**rd * c**rd)
        part_expr = Add(*part_expr)
        if (d - ld) % 2 == 1:
            part_expr = part_expr * leading * (b + c) / 2
        else:
            part_expr = part_expr * leading
        exprs.append(part_expr)
    return Add(*exprs)

def _cyc_sum_poly(poly: "Poly") -> "Poly":
    """Compute the cyclic sum of a polynomial efficiently."""
    rep = arraylize_sp(poly, expand_cyc=True, cyc=True)
    return invarraylize(rep, poly.gens, degree=poly.total_degree(), cyc=True)


def structsos_dense_symmetric(coeff: 'Coeff', real=1):
    """
    Solve dense 3-var symmetric inequalities.
    Triggered only when the degree is at least 8 and the polynomial is symmetric.
    """
    if coeff.total_degree() < 8 or not coeff.is_symmetric():
        return None
    return _structsos_dense_symmetric(coeff, real)


def _structsos_dense_symmetric(coeff: 'Coeff', real=1):
    """
    Solve dense 3-var symmetric inequalities. This function
    does not check the symmetry of the input polynomial, so it
    should only be called when the symmetry is guaranteed.
    """
    d = coeff.total_degree()
    solution = _structsos_trivial_additive(coeff, real=real)
    if solution is not None:
        return solution
    if d < 8:
        from .solver import _structural_sos_3vars_cyclic
        return _structural_sos_3vars_cyclic(coeff, real=real)

    if d in (8, 10, 12, 14):
        chart = SymmetricChart(coeff)
        if d == 10:
            solution = _structsos_decic_symmetric(chart)
            if solution is not None:
                return solution
        solution = _structsos_low_rank_symmetric(chart)
        if solution is not None:
            return solution

    for method in (structsos_liftfree_vr, _structsos_lifted_vr):
        solution = method(coeff, real=real)
        if solution is not None:
            return solution


def _structsos_trivial_additive(coeff: 'Coeff', real=1):
    """
    Solve trivial cyclic inequalities with nonnegative coefficients.
    """
    if any(_ < 0 for _ in map(coeff.wrap, coeff.values())):
        return None
    a, b, c = coeff.gens
    CyclicSum = coeff.cyclic_sum

    exprs = []
    to_sympy = coeff.domain.to_sympy
    for (i,j,k), v in coeff.items():
        if (i > j and i > k) or (i == j and i > k):
            exprs.append(to_sympy(v) * a**i * b**j * c**k)

    d = coeff.total_degree()
    if d % 3 == 0:
        d = d // 3
        v = coeff((d,d,d))
        if v != 0:
            exprs.append(v/3 * a**d * b**d * c**d)

    return CyclicSum(Add(*exprs))


@structsos_handle_uncentered
def _structsos_lifted_vr(coeff: 'Coeff', real=1):
    """
    Vandermonde Reduction (VR).

    Solve high-degree (dense) symmetric inequalities by the method
    of lifting the degree for six. Idea: define `f(a,1,1)` to be the
    symmetric axis of the polynomial. If two tenary homogeneous symmetric polynomials
    have equal symmetric axis, then their difference is a multiple of `(a-b)^2*(b-c)^2*(c-a)^2`

    We can subtract a nonnegative polynomial with equal symmetric axis and then
    divide the rest by `(a-b)^2*(b-c)^2*(c-a)^2` to reduce the degree of the problem.
    We can repeat this process until the degree is low enough.

    Examples
    --------
    => s(a9)s(a3)+9p(a4)-6a3b3c3s(a3)

    => s(a12-3a8b2c2-a6b6+2a5b5c2+a4b4c4)

    => s(a2)s((s(ab)2+a2bc)(b2+ac)(c2+ab))-p(a2+bc)*3s(a3b+a3c+3a2bc)
    """
    d = coeff.total_degree()
    if d < 1:
        return None

    a, b, c = coeff.gens
    CyclicSum, CyclicProduct = coeff.cyclic_sum, coeff.cyclic_product

    sym = sym_axis(coeff, d)
    div = sym.div(Poly([1,-2,1], a, domain=sym.domain))
    if not div[1].is_zero:
        return None
    if div[0].LC() < 0 or div[0](0) < 0 or div[0](1) < 0:
        return None

    # if any(_ < 0 for _ in div[0].coeffs()):
    #     # raise NotImplementedError
    #     return None
    if d % 2 == 0:
        factors = div[0].factor_list()[1]
        if all(m % 2 == 0 for _, m in factors):
            sol = _structsos_complex_factorizable(coeff)
            if sol is not None:
                return sol

    if all(_ >= 0 for _ in div[0].coeffs()):
        lifted_sym = _homogenize_sym_axis(coeff, div[0], d - 2)
    else:
        sym_proof = prove_univariate(div[0], (0, None), return_type='list')
        if sym_proof is None:
            return None
        lifted_sym = _homogenize_sym_proof(coeff, sym_proof, d - 2)
        # print(lifted_sym)

    # attempt the special case in advance
    solution = _structsos_lifted_vr_sqr_axis(coeff, real=real)
    if solution is not None:
        return solution

    def compute_diff(coeff: 'Coeff', sym2, mul, tail) -> 'Coeff':
        poly = coeff.as_poly() * mul.as_poly(a, b, c, domain=coeff.domain)
        diff = poly - CyclicSum(sym2 * tail).as_poly(a, b, c, domain=coeff.domain)
        diff = diff.div(CyclicProduct((a-b)**2).as_poly(a, b, c, domain=coeff.domain))
        return coeff.from_poly(diff[0])

    multipliers = [
        (CyclicSum((a-b)**2)/2, (a-b)**2*(a-c)**2)
        # CyclicSum(a*b*(a-b)**2)/2
    ]
    for mul, tail in multipliers:
        diff = compute_diff(coeff, lifted_sym, mul, tail)
        # print(diff.as_poly((a,b,c)).as_expr())
        sol_diff = _structsos_dense_symmetric(diff)
        if sol_diff is not None:
            return Add(
                CyclicSum(lifted_sym * tail),
                CyclicProduct((a-b)**2) * sol_diff
            ) / mul


def _structsos_lifted_vr_sqr_axis(coeff: 'Coeff', real=1):
    """
    Solve high-degree (dense) symmetric inequalities
    where the symmetric axis is a square.

    Examples
    --------
    => s(a4(2a2-bc)2(a-b)(a-c))

    => s(a2(a2-b2-c2)2(a-b)(a-c))

    => s(b3c3(a-b)(a-c)(a(b+c)+b2+c2)2)
    """
    d = coeff.total_degree()
    axis = sym_axis(coeff, d)
    a, b, c = coeff.gens
    axis, rem = axis.div(coeff.from_list([1,-2,1], (a,)).as_poly())
    if not rem.is_zero:
        return None

    _sqrt = poly_sqrt(axis)
    if _sqrt is None:
        return None
    lc, sqrt_axis = _sqrt
    lc = coeff.wrap(lc)
    if lc < 0:
        return None

    lifted = _homogenize_sym_axis(coeff, sqrt_axis, (d - 2)//2)

    a, b, c = coeff.gens
    CyclicSum, CyclicProduct = coeff.cyclic_sum, coeff.cyclic_product

    K = coeff.domain
    disc = ((a-b)*(b-c)*(c-a)).as_poly(a,b,c, domain=K)**2

    poly = coeff.as_poly()
    multiplier = CyclicSum((a-b)**2).as_poly(a,b,c, domain=K)
    tail = ((a - b)*(a - c)).as_poly(a,b,c, domain=K)
    subtractor = _cyc_sum_poly(lifted * tail)**2
    quo, rem = (poly * multiplier - subtractor.mul_ground(2*lc)).div(disc)
    if not rem.is_zero:
        # should not happen
        return None

    solution = _structsos_dense_symmetric(coeff.from_poly(quo))
    if solution is not None:
        return Add(
            2*lc * CyclicSum(lifted.as_expr().together()*(a-b)*(a-c))**2,
            CyclicProduct((a-b)**2) * solution
        )/(CyclicSum((a-b)**2))

    # if d >= 10 and d % 2 == 0:
    #     axis1, axis2 = quo(1,1), _cyc_sum_poly(lifted * tail)(1,1)
    #     if (not axis1.is_zero) and (not axis2.is_zero):
    #         (em1, ec1), (em2, ec2) = axis1.rep.terms()[-1], axis2.rep.terms()[-1]
    #         if em1 == em2 and ec2 != axis2.domain.zero:
    #             corr = ec1/(4*lc*ec2)
    #             if d == 10:
    #                 correction = K.to_sympy(K.one)
    #             else:
    #                 d2 = (d//2 - 5)
    #                 correction = CyclicSum(a**(d2//2)*b**(d2//2)*((a+b)/2)**(d2%2))
    #             subtractor = (_cyc_sum_poly(lifted*tail) \
    #                 + correction.doit().as_poly(a,b,c,domain=K).mul_ground(corr)*disc)**2

    #             quo, rem = (poly * multiplier - subtractor.mul_ground(2*lc)).div(disc)
    #             if rem.is_zero:
    #                 solution = _structsos_dense_symmetric(coeff.from_poly(quo))
    #                 if solution is not None:
    #                     return Add(
    #                         2*lc * (
    #                             CyclicSum(lifted.as_expr().together()*(a-b)*(a-c))\
    #                             + corr*CyclicProduct((a-b)**2)*correction
    #                         )**2,
    #                         CyclicProduct((a-b)**2) * solution
    #                     )/(CyclicSum((a-b)**2))


    lifted = _homogenize_sym_axis(coeff, sqrt_axis, d//2)
    multiplier = CyclicSum(a**2*(b-c)**2).as_poly(a,b,c, domain=K)
    subtractor = _cyc_sum_poly(lifted * tail)**2
    quo, rem = (poly * multiplier - subtractor.mul_ground(2*lc)).div(disc)
    if not rem.is_zero:
        # should not happen
        return None
    solution = _structsos_dense_symmetric(coeff.from_poly(quo))
    if solution is not None:
        return Add(
            2*lc * CyclicSum(lifted.as_expr().together()*(a-b)*(a-c))**2,
            CyclicProduct((a-b)**2) * solution
        )/(CyclicSum(a**2*(b-c)**2))


    # subtractor2 = _cyc_sum_poly((lifted * tail)**2)
    # quo2, rem2 = (poly * multiplier - subtractor2.mul_ground(2*lc)).div(disc)
    # if not rem2.is_zero:
    #     # should not happen
    #     return None
    # axis1, axis2 = quo(1,1), quo2(1,1)
    # if (not axis1.is_zero) and (not axis2.is_zero):
    #     (em1, ec1), (em2, ec2) = axis1.terms()[-1], axis2.terms()[-1]
    #     if em1 == em2 and ec1 != ec2:
    #         const = -ec2/(ec1 - ec2)
    #         if 0 <= const <= 1:
    #             solution = _structsos_dense_symmetric(
    #                 coeff.from_poly(quo.mul_ground(const) + quo2.mul_ground(1-const)))
    #             if solution is not None:
    #                 return Add(
    #                     2*lc*const * CyclicSum(lifted.as_expr().together()*(a-b)*(a-c))**2,
    #                     2*lc*(1-const) * CyclicSum(lifted.as_expr().together()*(a-b)*(a-c))**2,
    #                     CyclicProduct((a-b)**2) * solution
    #                 )/(CyclicSum(a**2*(b-c)**2))


@structsos_handle_uncentered
def structsos_liftfree_vr(coeff: 'Coeff', real=1):
    """
    Solve high-degree (dense) symmetric inequalities without
    lifting the degree. This will be tried in prior because
    it avoids lifting the degree of the problem.

    The idea is to first subtract something like:

        `s(a^n*b^m*c^m*(a-b)*(a-c)*(u*a + v*(b+c)/2)) + p(a-b)^2*...`

    so that the symmetric axis of the remaining part is a multiple of (a-1)^4.
    Then the rest part can be seen as:

        `s(...*(a-b)^2*(a-c)^2) + p(a-b)^2*...`

    which would perhaps be trivially nonnegative if successful.

    Examples
    --------
    => s(a9)s(a3)+9p(a4)-6a3b3c3s(a3)

    => s(a2)s((s(ab)2+a2bc)(b2+ac)(c2+ab))-p(a2+bc)*3s(a3b+a3c+3a2bc)
    """
    d = coeff.total_degree()
    if d < 6:
        return None

    a, b, c = coeff.gens
    CyclicSum, CyclicProduct = coeff.cyclic_sum, coeff.cyclic_product

    sym = sym_axis(coeff, d)
    div = sym.div(Poly([1,-2,1], a, domain=sym.domain))
    if not div[1].is_zero:
        return None

    div2 = div[0].div(Poly([1,-2,1], a, domain=sym.domain))
    if div2[1].is_zero:
        return _structsos_liftfree_vr_ord4(coeff, div2[0], real=real)

    # subtract some s(a^n*b^m*c^m*(a-b)*(a-c)*(a + (b+c))) + p(a-b)^2*...
    # so that the symmetric axis of the remaining part is a multiple of (a-1)^4
    u, v = div2[1].coeff_monomial((1,)), div2[1].coeff_monomial((0,))

    # find n, u2, v2 >= 0 that (u*a + v) == (u2*a + v2)*a**n (mod (a-1)**2)
    inv = _linear_invert(u, v, (d+1)//3 - 1)
    if inv is None:
        return None
    n, u2, v2 = inv
    if not n <= d - 3:
        return None

    m = (d - n - 3) // 2
    def _subtractor1(n, m):
        # Return some f(a,b,c), such that f(a,b,c) >= 0 holds
        # and f = s(a**n*b**m*c**m*(a-b)*(a-c)) (mod p(a-b)^2)
        # NOTE: n + 2*m + 2 = d >= 6
        if n >= m:
            if (n - m) % 2 == 0:
                return CyclicProduct(a**m) * CyclicSum((b+c-a)**(n-m)*(b-c)**2)/2
            else:
                if n == m + 1 and m >= 1:
                    # tighter
                    return CyclicProduct(a**(m-1)) * CyclicSum(a**2*(a*b+a*c-b**2-c**2)**2)/6
                if m >= 1:
                    return CyclicProduct(a**(m-1)) * CyclicSum(a**2*(b-c)**2*(b+c-a)**(n-m+1))/2
        else:
            return CyclicProduct(a**n) * CyclicSum(a**(2*(m-n))*(b-c)**2)/2
    def _subtractor2(n, m):
        # Return some f(a,b,c), such that f(a,b,c) >= 0 holds
        # and f = s(a**n*b**m*c**m*(a-b)*(a-c)*(b+c)/2) (mod p(a-b)^2)
        # NOTE: n + 2*m + 3 = d >= 6
        if n >= m:
            if (n - m) % 2 == 0:
                return CyclicProduct(a**m) * CyclicSum(a*(b+c-a)**(n-m)*(b-c)**2)/2
            else:
                return CyclicProduct(a**m) * CyclicSum(b*c*(b-c)**2*(b+c-a)**(n-m-1))/2
        else:
            return CyclicProduct(a**n) * CyclicSum(a**(2*(m-n)+1)*(b-c)**2)/2

    if (d - n - 3) % 2 == 0:
        # subtract s(a^n*b^m*c^m*(u2*a + v2*(b+c)/2)*(a-b)*(a-c)) + p(a-b)^2*...
        if n >= m and m == 0:
            return None
        subtractor = u2*_subtractor1(n+1, m) + v2 * _subtractor2(n, m)
    else:
        # subtract s(a^n*b^m*c^m*(u2*a*(b+c)/2 + v2*b*c)*(a-b)*(a-c)) + p(a-b)^2*...
        subtractor = u2 * _subtractor2(n+1, m) + v2 * _subtractor1(n, m+1)
    rem_poly = coeff - coeff.from_poly(subtractor.doit().as_poly(a,b,c,domain=coeff.domain))
    solution = _structsos_liftfree_vr_ord4(rem_poly, real=real)
    if solution is not None:
        return subtractor + solution


def _structsos_liftfree_vr_ord4(coeff: 'Coeff', div2=None, real=1):
    """
    Solve a high-degree (dense) symmetric inequality where (a-1)^4 is a factor
    of the symmetric axis. Such polynomial can be seen as:

        `s(...*(a-b)^2*(a-c)^2) + p(a-b)^2*...`

    which would be trivially nonnegative if successful.
    """
    a, b, c = coeff.gens
    CyclicSum, CyclicProduct = coeff.cyclic_sum, coeff.cyclic_product

    if div2 is None:
        sym = sym_axis(coeff, coeff.total_degree())
        div2 = sym.div(Poly([1,-4,6,-4,1], a, domain=sym.domain))
        if not div2[1].is_zero:
            return None
        div2 = div2[0]

    if div2.LC() < 0 or div2(0) < 0 or div2(1) < 0:
        return None

    d = coeff.total_degree()
    if all(_ >= 0 for _ in div2.coeffs()):
        lifted_sym = _homogenize_sym_axis(coeff, div2, d - 4)
    else:
        return None # not implemented

    poly = coeff.as_poly()
    diff = poly - CyclicSum((a-b)**2*(a-c)**2*lifted_sym).doit().as_poly(a, b, c, domain=coeff.domain)
    diff = diff.div(CyclicProduct((a-b)**2).doit().as_poly(a, b, c, domain=coeff.domain))[0]
    sol_diff = _structsos_dense_symmetric(coeff.from_poly(diff))
    if sol_diff is not None:
        return CyclicSum(lifted_sym * (a-b)**2*(a-c)**2) + CyclicProduct((a-b)**2) * sol_diff


def _structsos_complex_factorizable(coeff: 'Coeff', test=True, modp=None):
    """
    Look for an Eisenstein norm over the input field. Prefer modular
    factorization over QQ with FLINT, then try Fourier coordinates.

    Examples
    --------
    => s(a2(a-b-c)4(a-b)(a-c))

    => 2/3s(a12-3a11b-3a11c+3a10b2+3a10bc+3a10c2+2a6b6-6a5b5c2)

    => s((a+b)4(a-c)2(b-c)2)-(8+4sqrt(6))s(ab)p(a-b)2

    => (s(a4(a-3/2(b+c))2(a-b)(a-c))+1/64p(a-b)2s(83a2-59ab))s(a2-ab)
    """
    if test:
        poly = coeff.as_poly().eval((1,))
        if any(poly(*point) < 0 for point in ((0, -1), (-2, -3))):
            return None

    result = eisenstein_norm(coeff.rep, modp=modp)
    if result is None:
        return None
    A, B, weight = result
    if not (coeff.wrap(weight) > 0):
        return None

    if not coeff.is_cyclic():
        return coeff.to_sympy(weight)*(A.as_expr()**2 + 3*B.as_expr()**2)

    # A standard pair can be printed as a single cyclic square. Project
    # onto the part alternating in a,b and check the scale in the ring.
    a, b, c = coeff.ring.gens
    for f in (A, B):
        diff = f - f.compose([(a, b), (b, a)])
        if not diff:
            continue
        sq = diff**2
        total = sq + sq.compose([(a, b), (b, c), (c, a)]) + sq.compose([(a, c), (b, a), (c, b)])
        if not total:
            continue
        k = coeff.rep.LC / total.LC
        if total.mul_ground(k) == coeff.rep:
            scale, h = diff.exquo(a-b).primitive()
            return coeff.to_sympy(k*scale**2)*coeff.cyclic_sum((a-b).as_expr()**2*h.as_expr()**2)

    def square(f: 'PolyElement'):
        p = coeff.from_rep(f).as_poly()
        if verify_symmetry(p, CyclicGroup(3)):
            if len(f) <= 1:
                return f.as_expr()**2
            return coeff.cyclic_sum(poly_reduce_by_symmetry(p, CyclicGroup(3)).as_expr())**2
        return coeff.cyclic_sum(p.as_expr()**2)/3

    return coeff.to_sympy(weight)*(square(A) + 3*square(B))

#####################################################################
#
#                              Acyclic
#
#####################################################################

@structsos_reorder_symmetry(groups=(2, 1))
def structsos_ternary_dense_partial_symmetric(coeff: 'Coeff', real=1):
    """
    Solve a homogeneous 3-var inequality `f(a,b,c) >= 0` where
    `f(a, b, c) == f(b, a, c)`.

    Over composite domains, coefficient signs and proofs are supplied by
    the partial order on `coeff`, which the pair-square construction uses
    for its weights. The axis subtractors require a scalar domain.

    Examples
    --------
    => ((2a+2b+c)c-2ab)2(a+b)+3ab(4((a-b)2+c2)s(a)+8c(ab-c2)-9c2(a+b))

    => (a2+b2+2c2)3-4(2abc+(a+b)c2)2

    => s(a4(a-b)(a-c))+2a4(a-c)2+2b4(b-c)2

    => (a+b)((a-b)4-2ab(a-b)2+2a2b2)+c(a-b)4
    """
    terms = []
    for powers, value in coeff.rep.items():
        proof = coeff.prove(value)
        if proof is None:
            break
        terms.append(proof*prod(x**k for x, k in zip(coeff.gens, powers)))
    else:
        return Add(*terms)
    if coeff.total_degree() <= 1:
        return None

    solution = _ternary_dense_partial_symmetric_pair_squares(coeff)
    if solution is not None:
        return solution
    # The axis subtractors need scalar comparisons and integer quotients.
    if coeff.domain.is_Composite:
        return None

    a, b, c = coeff.gens
    poly = coeff.as_poly()
    axis = poly.eval((1,1))
    div, rem = axis.div(Poly([1,-2,1], c, domain=axis.domain))
    if not rem.is_zero:
        return None
    div, rem = div.div(Poly([1,-2,1], c, domain=div.domain))

    subtractors = []
    factories = [
        _get_ternary_dense_partial_symmetric_default_subtractor,
        _get_ternary_dense_partial_symmetric_cubic_subtractor,
    ]
    for factory in factories:
        subtractors.extend(factory(coeff, rem))
    # print(subtractors)
    for subtractor in subtractors:
        remain = poly - subtractor.as_poly(a, b, c, domain=coeff.domain)
        sol = _ternary_dense_partial_symmetric_ord4(coeff.from_poly(remain))
        if sol is not None:
            return subtractor + sol


def _ternary_dense_partial_symmetric_pair_squares(coeff: 'Coeff') -> Optional['Expr']:
    """Certify each bivariate coefficient of c using (a-b)**2 and a*b."""
    a, b, c = coeff.gens
    domain = coeff.domain
    difference, pair_product = (a-b)**2, a*b
    blocks: Dict[int, Dict[Tuple[int, ...], Any]] = {}
    for (i, j, k), value in coeff.rep.items():
        blocks.setdefault(k, {})[i, j] = value

    terms = []
    degree = coeff.total_degree()
    for power, block in blocks.items():
        if any(block.get((j, i)) != v for (i, j), v in block.items()):
            return None
        m = degree-power
        half, odd = divmod(m, 2)
        row = [block.get((m-j, j), domain.zero) for j in range(half+1)]
        if not odd:
            row[-1] = row[-1]/2
        values = pair_coordinates(row, bool(odd))

        factor = c**power*(a+b)**odd
        proofs = [coeff.prove(x) for x in values]
        if any(x is None for x in proofs):
            if half != 2:
                return None
            constant, mixed, leading = values
            leading_proof = proofs[2]
            if not leading or leading_proof is None:
                return None
            # A polynomial coefficient ring only allows an exact shift.
            shift, rem = domain.div(mixed, 2*leading)
            if rem:
                return None
            remainder = coeff.prove(constant-mixed*shift/2)
            if remainder is None:
                return None
            terms.append(factor*(leading_proof*(difference+coeff.to_sympy(shift)*pair_product)**2
                                 + remainder*pair_product**2))
        else:
            terms.append(factor*Add(*(value*difference**i*pair_product**(half-i)
                                      for i, value in enumerate(proofs) if value is not None)))
    return Add(*terms)


def _get_ternary_dense_partial_symmetric_default_subtractor(coeff: 'Coeff', rem: Poly) -> list:
    d = coeff.total_degree()
    a, b, c = coeff.gens

    # subtract something so that the remaining f(a,b,c) has (c-1)**4 | f(1, 1, c)
    inv = _linear_invert(rem.coeff_monomial((1,)), rem.coeff_monomial((0,)),
                         (d+1)//3 - 1)
    if inv is None:
        return []
    n, u2, v2 = inv

    subtractor = Add()
    m = (d - n - 3) // 2
    if m < 0:
        return []
    elif (d - n - 3) % 2 == 0:
        subtractor = a**m*b**m*c**n*(u2*c + v2/2*(a + b))*(2*c - a - b)**2/4
    else:
        m = (d - n - 3) // 2
        subtractor = a**m*b**m*c**n*(u2/2*c*(a + b) + v2*a*b)*(2*c - a - b)**2/4
    return [subtractor]


def _get_ternary_dense_partial_symmetric_cubic_subtractor(coeff: 'Coeff', rem: Poly) -> list:
    d = coeff.total_degree()
    if d <= 5:
        return []
    zero, one = rem.domain.zero, rem.domain.one

    m = (d - 6 + 1)//3
    n = d - 6 - 2*m
    rem_lift = rem * Poly([-n, n + 1], rem.gens[0], domain=rem.domain)
    rem_lift = rem_lift.div(Poly([1, -2, 1], rem.gens[0], domain=rem.domain))[1]
    rem_rep = rem_lift.rep.to_list()
    r2 = rem_rep[-1] if len(rem_rep) else zero
    r1 = rem_rep[-2] if len(rem_rep) >= 2 else zero

    if coeff.wrap(r1 + r2) <= 0:
        return []

    def ab_subtractor(u, v, w = zero, t = one):
        """f(1,0,t) = (df/db)(1,0,t) = 0, f(1,1,c) = (uc**2 + v*c + w)*(c - 1)"""
        return [
            -2*t**3*u + 3*t**2*u/2 - 3*t**2*v/2 + t*v - t*w + w/2,
            2*t**3*u - 3*t**2*u/2 + 3*t**2*v/2 - t*v + t*w - w,
            (2*t**3*u - 2*t**2*u + 2*t**2*v - 2*t*v + 2*t*w - w)/(2*t),
            (-2*t**3*u + 2*t**2*u - 2*t**2*v + t*v - t*w + w)/t,
            -u/2 + v/2,
            u
        ]

    def to_expr(lst):
        a, b, c = coeff.gens
        c300, c210, c201, c111, c102, c003 = lst
        return (r1 + r2)*a**m*b**m*c**n*Add(
            c**3*c003, a**3*c300, b**3*c300,
            a*c**2*c102, a*b**2*c210, b*c**2*c102,
            a**2*b*c210, a**2*c*c201, b**2*c*c201, a*b*c*c111
        ).together()**2

    u, v = r1/2/(r1 + r2), (r1 + 2*r2)/2/(r1 + r2)

    # c*(-v*c + u + 2*v) == u*c + v (mod (c - 1)**2)
    subtractors = [
        ab_subtractor(-v, u + 2*v, zero),
        ab_subtractor(zero, u, v)
    ]
    subtractors = [to_expr(lst) for lst in subtractors]
    return subtractors


def _ternary_dense_partial_symmetric_ord4(coeff: 'Coeff'):
    """
    Solve a homogeneous 3-var inequality `f(a,b,c) >= 0` where
    `f(a, b, c) == f(b, a, c)` and `(c - 1)**4 | f(1, 1, c)`.
    """
    a, b, c = coeff.gens
    poly = coeff.as_poly()
    div2, rem2 = poly.eval((1,1)).div(Poly([1, -4, 6, -4, 1], c, domain=poly.domain))

    # print('div2', div2, 'rem2', rem2)
    if not rem2.is_zero:
        # not expected to happen
        return None

    if not all(v >= 0 for v in div2.coeffs()):
        return None

    d = coeff.total_degree()
    sym = _homogenize_sym_axis(Poly(0, c, a, b), div2, d - 4)
    remain2 = poly - (sym*(a - c)**2*(b - c)**2).as_poly(a, b, c, domain=poly.domain)
    div3, rem3 = remain2.div((a - b).as_poly(a, b, domain=remain2.domain)**2)
    if not rem3.is_zero:
        # not expected to happen
        return None

    from .solver import _structural_sos_3vars_acyclic
    sol = _structural_sos_3vars_acyclic(coeff.from_poly(div3))
    if sol is not None:
        return sym * (a-c)**2*(b-c)**2 + sol * (a-b)**2
