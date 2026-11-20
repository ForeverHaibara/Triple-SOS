from itertools import combinations
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from sympy import Add, Mul, Poly
from sympy.combinatorics import Permutation, PermutationGroup

from ..univariate import prove_univariate
from ..utils import structsos_reorder_symmetry
from ....utils.expressions import CyclicSum
from ....utils.monomials import arraylize_sp, invarraylize, poly_reduce_by_symmetry

if TYPE_CHECKING:
    from sympy import Symbol
    from sympy.polys.domains.domainelement import DomainElement
    from sympy.polys.rings import PolyElement

    from ....utils.expressions import Coeff


def _sym_sum_poly(poly: Poly) -> Poly:
    """Compute the symmetric sum of a polynomial efficiently."""
    rep = arraylize_sp(poly, expand_cyc=True, sym=True)
    return invarraylize(rep, poly.gens, degree=poly.total_degree(), sym=True)


def _lift_sym_axis_to_D4_part1(
    poly: Poly,
    gens: Tuple["Symbol", "Symbol"],
    degree: int
) -> Optional[Poly]:
    """
    Given a nonhomogeneous f(a,b) such that `f(a,b) == f(b,a)`,
    compute a homogeneous g(a,b,c,d) so that
    `f(a,b) == g(a,b,1,1) (mod (a-b)**2)` and `g(a,b,c,d)` is D4-symmetric
    (assuming g exists).

    The conversion is not unique so we only return one of them
    by employing a linear-time algorithm.
    """
    q = {}
    for (n, m), v in poly.rep.terms():
        if n < m:
            continue
        d_rem = degree - n - m
        if d_rem * 2 > degree:
            continue
        if d_rem % 2 != 0:
            v = v/2
        q[(n, m, (d_rem+1)//2, d_rem//2)] = v

    D4 = [[0, 1, 2, 3],
        [1, 0, 2, 3],
        [2, 3, 0, 1],
        [3, 2, 0, 1],
        [0, 1, 3, 2],
        [1, 0, 3, 2],
        [2, 3, 1, 0],
        [3, 2, 1, 0]]
    def mp(k, a):
        return tuple(k[i] for i in a)

    for a in D4:
        q.update({mp(k, a): v for k, v in q.items()})

    if degree % 2 == 0:
        # determine the coeff of (r, s, r, s) by the relation
        # poly(1,1) == q(1,1,1,1)
        r, s = (degree + 2)//4, degree//4
        const = sum(poly.rep.coeffs()) if not poly.is_zero else poly.domain.zero
        q[(r, s, r, s)] = poly.domain.zero
        q[(s, r, s, r)] = poly.domain.zero
        const2 = sum(q.values()) if q else poly.domain.zero
        q[(r, s, r, s)] = (const - const2)/2
        q[(s, r, s, r)] += (const - const2)/2


    q2 = Poly(q, poly.gens + gens, domain=poly.domain)
    return q2


def _lift_sym_axis_to_D4(
    poly: Poly,
    gens: Tuple["Symbol", "Symbol"],
    degree: int,
    mod_poly: Optional[Poly] = None
):
    """
    Given a nonhomogeneous f(a,b) such that `f(a,b) == f(b,a)`,
    compute a homogeneous g(a,b,c,d) so that
    `f(a,b) == g(a,b,1,1)` and `g(a,b,c,d)` is D4-symmetric
    (assuming g exists).

    The conversion is not unique so we only return one of them
    by employing a linear-time algorithm.

    >>> from sympy.abc import a, b, c, d
    >>> f = Poly(a + b + 2, a, b, domain="QQ")
    >>> _lift_sym_axis_to_D4(f, (c, d), 1).as_expr()
    a + b + c + d
    """
    if mod_poly is None:
        mod_poly = _lift_sym_axis_to_D4_part1(poly, gens, degree)

    a, b = poly.gens
    c, d = gens
    rest, _ = (poly - mod_poly.eval(3,1).eval(2,1)).div((a-b).as_poly(a,b)**2)

    dt = {}
    for (m, n), v in rest.rep.to_dict().items():
        if m < n:
            continue
        r, s = (degree - m - n + 1 - 2)//2, (degree - m - n - 2)//2
        if r != s:
            v = v/2
        dt[(m, n, r, s)] = v
        dt[(n, m, r, s)] = v
        dt[(m, n, s, r)] = v
        dt[(n, m, s, r)] = v

    all_gens = (a, b, c, d)
    rest1 = (a-b).as_poly(all_gens)**2 * Poly(dt, all_gens, domain=poly.domain)
    dt2 = {(r, s, m, n): v for (m, n, r, s), v in dt.items()}
    rest2 = (c-d).as_poly(all_gens)**2 * Poly(dt2, all_gens, domain=poly.domain)

    return mod_poly + rest1 + rest2


def quaternary_dense_symmetric(coeff: "Coeff", real=True):
    if coeff.total_degree() <= 4:
        # should not be handled here
        return None
    return _quaternary_dense_symmetric_vr(coeff, real=real)


def _quaternary_dense_symmetric_vr(coeff: "Coeff", real=True):
    """
    Vandermonde Reduction method (VR).

    By symmetry and homogeneity, each first partial at (1,1,1,1) equals
    `deg(F)*F(1,1,1,1)/4`. Thus the diagonal zero implies a double root at 1
    on the axis. Check divisibility before constructing a correction.

    See also in :mod:`triples.core.structsos.ternary.dense_symmetric`.

    Examples
    --------
    :: sym = "sym"

    => s(a3bc(a-b)(a-c)+a3(a-b)2(c-d)2)

    => s(a5(a-b)(a-c))

    => s(a5cd(a-b)(a-c))

    => s(a6(a-b)(a-c))
    """
    restriction = coeff.rep.evaluate([(x, coeff.domain.one) for x in coeff.ring.gens[1:]])
    if not restriction:
        return _quaternary_dense_symmetric_vanish2(coeff)
    if real >= 2:
        return None

    axis, rem = restriction.div((restriction.ring.gens[0] - 1)**2)
    if rem:
        return None
    try:
        if not all(coeff.prove_implicit(v) for v in axis.values()):
            return None
    except TypeError:
        # The coefficient domain may leave the sign of a parameter undecided.
        return None
    return _quaternary_dense_symmetric_axis(coeff, axis)


def _quaternary_axis_squares(coeff: "Coeff", axis: "PolyElement", lifted: bool):
    """Lift the monomials of `F(a,1,1,1)/(a-1)**2` to weighted squares.

    For the lift at the original degree, use a weight `(ab)**t * c**r * d**s`
    and the square of `(a-b)*L_k`. In `L_k`, subtract `c**k` from `a**k + b**k`
    when c carries an extra power, and use the average of `c**k` and `d**k`
    when their weights coincide.
    The 12 permutations with the distinct variable in {a,b} contribute the
    same term on (x,y,y,y); the other terms vanish. Choose t with the parity
    of m so that `t+2*k = m` and `t+r+s = n`, balancing t, r, s near `n/3`.

    With the quadratic multiplier, only the six permutations with the
    distinct variable in a need to contribute. Average the three products
    `(a-b)*(a-c)`, `(a-b)*(a-d)`, `(a-c)*(a-d)` before squaring. This preserves
    the axis and removes their nonnegative variance from the correction.
    Each squared difference of the three products is a permutation of
    `(a-b)**2*(c-d)**2`, which vanishes on the axis.

    For a degree-five input with axis quotient `a**3`, the construction
    needs the quadratic multiplier, so the correction restricts to
    `a**3*(a-1)**4`.

    >>> from sympy.abc import a, b, c, d
    >>> from triples.utils.expressions import Coeff
    >>> coeff = Coeff(Poly(a**5, a, b, c, d))
    >>> axis = Coeff(Poly(a**3, a)).rep
    >>> _quaternary_axis_squares(coeff, axis, lifted=False) is None
    True
    >>> (weight, kernel), = _quaternary_axis_squares(coeff, axis, lifted=True)
    >>> correction = _sym_sum_poly(coeff.from_rep(weight * kernel**2).as_poly())
    >>> correction.eval(b, 1).eval(c, 1).eval(d, 1).as_expr() == (a**3*(a-1)**4).expand()
    True
    """
    ring = coeff.ring
    a, b, c, d = ring.gens
    degree = coeff.total_degree() - 2
    if lifted:
        ab, ac, ad = a-b, a-c, a-d
        kernel = (ab*ac + ab*ad + ac*ad).quo_ground(3)
    weights: Dict["PolyElement", Dict[Tuple[int, int, int, int], "DomainElement"]] = {}
    for (m,), value in axis.terms():
        n = degree - m
        if lifted:
            t, j = divmod(n, 3)
            exponents = (m, t + (j >= 1), t + (j == 2), t)
            multiplicity = 6
        else:
            t = min(m, n // 3)
            t -= (m - t) % 2
            if t < 0 or (t + 2 <= m and n - 3*t > 3):
                t += 2
            if t > n:
                return None
            k = (m - t) // 2
            r, s = (n - t + 1)//2, (n - t)//2
            kernel = a-b
            if k:
                repeated = c**k if r != s else (c**k + d**k).quo_ground(2)
                kernel *= a**k + b**k - repeated
            exponents = (t, t, r, s)
            multiplicity = 12
        weights.setdefault(kernel, {})[exponents] = value / multiplicity
    return [(ring.from_dict(weight), kernel) for kernel, weight in weights.items()]


def _quaternary_dense_symmetric_axis(coeff: "Coeff", axis: "PolyElement"):
    """Match F(a,b,b,b), then apply the double-vanishing solver.

    If a symmetric R vanishes on (a,b,b,b), then R(a,b,1,1) and its
    derivative in a vanish at a=1. Indeed, at (1,b,1,1) the three partials
    in the equal variables coincide, and their sum is zero by differentiating
    R(b,t,t,t)=0. By symmetry in a,b, both squared factors divide R(a,b,1,1).

    The lifted attempt uses `Q = sum((x-y)**2 for x<y)/3`, with
    `Q(a,b,b,b) = (a-b)**2`. Its correction matches `Q*F` directly on the axis,
    so square terms vanishing on that axis need not be included. Q is
    positive off the diagonal, and F vanishes on the diagonal itself.
    """
    ring = coeff.ring
    poly = coeff.as_poly()
    for lifted in (False, True):
        terms = _quaternary_axis_squares(coeff, axis, lifted)
        if terms is None:
            continue
        correction = sum((weight * kernel**2 for weight, kernel in terms), ring.zero)
        correction = _sym_sum_poly(coeff.from_rep(correction).as_poly())
        target = poly
        if lifted:
            multiplier = sum(((x-y)**2 for x, y in combinations(ring.gens, 2)), ring.zero).quo_ground(3)
            target = coeff.from_rep(coeff.rep * multiplier).as_poly()
        rest = target - correction
        solution = 0 if rest.is_zero else _quaternary_dense_symmetric_vanish2(coeff.from_poly(rest))
        if solution is None:
            continue
        correction_expr = Add(*(
            coeff.symmetric_sum(weight.as_expr() * kernel.as_expr()**2)
            for weight, kernel in terms
        ))
        solution += correction_expr
        if lifted:
            a, b, _, _ = coeff.gens
            return solution / (coeff.symmetric_sum((a-b)**2) / 12)
        return solution
    return None


def _quaternary_symmetric_recur(coeff: "Coeff", real=True):
    """
    Call the main solver to solve a quaternary symmetric inequality.
    """
    # avoid cyclic import
    from .solver import _structural_sos_4vars_symmetric
    d = coeff.total_degree()
    if d <= 6:
        # this maybe helpful to yield solution on R
        sol = _structural_sos_4vars_symmetric(coeff, real=real)
        if sol is not None:
            return sol

    wrap = coeff.wrap
    if all(wrap(_) >= 0 for _ in coeff.rep.coeffs()):
        const, poly = poly_reduce_by_symmetry(coeff.as_poly(), "sym").primitive()
        return const * coeff.symmetric_sum(poly.as_expr())

    return None


def _quaternary_dense_symmetric_vanish2(coeff: "Coeff"):
    """
    Solve symmetric quaternary inequalities with
    `(a-1)**2*(b-1)**2 | F(a,b,1,1)`.

    Examples
    --------
    :: sym = "sym"

    => s(a(a-b)2(c-d)2)

    => s((a+b-c-d)2(a-c)(a-d)(b-c)(b-d))

    => s(a4b(a-c)(a-d)(b-c)(b-d)) # doctest:+SKIP

    => s(a4bd(27ac2+acd+bc2+5bcd+2bd2)(a-c)(a-d)(b-c)(b-d))

    => 4s(ab(c-d)2((a+b)2-(a-b)2))s(ab(c-d)2(a+b-c-d)2)-4s(ab(a+b)(c-d)2(a+b-c-d))2
    """
    poly = coeff.as_poly()
    a, b, c, d = poly.gens
    per = lambda _: Poly(_, poly.gens, domain = poly.domain)
    margin = poly.eval((1,1))
    sym, rem = margin.div(((c-1)*(d-1)).as_poly(c,d, domain=poly.domain)**2)
    if not rem.is_zero:
        return None
    wrap = coeff.wrap

    sol = _quaternary_dense_symmetric_vanish2_by_pairs(coeff, sym)
    if sol is not None:
        return sol
    sol = _quaternary_dense_symmetric_vanish2_liftfree(coeff, sym=sym)
    if sol is not None:
        return sol

    dih = _lift_sym_axis_to_D4_part1(sym, (a, b), poly.total_degree() - 4)
    dih.gens = (a, b, c, d)
    alt_proj, alt_rem = (sym - dih.eval((1,1))).div((c-d).as_poly(c,d,domain=poly.domain)**2)
    if not alt_rem.is_zero:
        # not expected to happen
        return None

    # print(f'dih = {dih}\nalt_proj = {alt_proj}')
    if any(wrap(_) < 0 for _ in alt_proj.rep.coeffs()):
        return None

    from .solver import _structural_sos_4vars_dihedral
    dih_sol = _structural_sos_4vars_dihedral(dih)
    if dih_sol is None:
        return None

    n = poly.total_degree() - 6
    alt = per({((n-(i+j))//2, (n-(i+j)+1)//2, i, j): v/2
        for (i,j), v in alt_proj.rep.to_dict().items()})
    alt = alt + per({(m[1], m[0], m[2], m[3]): v
        for m, v in alt.rep.terms()})

    main_poly = _sym_sum_poly(
        per((a-c)*(b-c)*(a-d)*(b-d))**2 * (alt*(per(c-d)**2)*4 + dih*2)
    )

    rest = (poly * _sym_sum_poly(per((a-b)*(c-d))**2) - main_poly)
    rest, rem = rest.div(per((a-b)*(a-c)*(b-c)*(a-d)*(b-d)*(c-d))**2)
    if not rem.is_zero:
        # not expected to happen
        return None
    # print(f'rest = {rest}\nrem = {rem}')

    SymmetricSum = coeff.symmetric_sum
    rest_expr = _quaternary_symmetric_recur(coeff.from_poly(rest))
    if rest_expr is None:
        return None

    disc = ((a - c)**2*(b - c)**2*(a - d)**2*(b - d)**2*(c - d)**2*(a - b)**2)

    const, alt = alt.primitive()
    cross = (a-c)**2*(a-d)**2*(b-c)**2*(b-d)**2
    main = 4*const*SymmetricSum(cross*(c-d)**2*alt.as_expr())
    main += 2*Add(*(SymmetricSum(cross*term) for term in Add.make_args(dih_sol)))
    sol = (rest_expr*disc + main)/SymmetricSum((a-b)**2*(c-d)**2)
    return sol


def _quaternary_dense_symmetric_vanish2_by_pairs(coeff: "Coeff", sym: Poly):
    """Lift the two collision restrictions using two explicit squares.

    Let `S(x,y,z) = F(x,y,z,z)/((x-z)*(y-z))**2` and `T(x,z) = S(x,x,z)`.
    With `Y = ((a-b)*(c-d))**2`, the restriction of `Sym(Y*T(a,b))/16`,
    divided by the same factors, is `(T(x,z)+T(y,z))/2`. Subtracting this
    leaves a multiple of `(x-y)**2`. If its quotient is `z**k*W(x,y,z)`
    with symmetric `W` of nonnegative coefficients, lift it by
    `Sym(d**k*W(a,b,c)*((a-b)*(a-c)*(b-c))**2)/12`.

    The remaining symmetric polynomial vanishes on every collision plane,
    so the square of the four-variable Vandermonde divides it.

    Examples
    --------
    :: sym = "sym"

    => s(a2b2(a-b)4(c-d)2+d3(a+b+c)(a-b)2(a-c)2(b-c)2)
    """
    if sym.is_zero:
        return None

    margin = coeff.from_poly(sym).rep
    ring = margin.ring
    x, y = ring.gens
    degree = coeff.total_degree() - 4
    # Keep common powers spread across all four variables in the lift.
    common = min(min(i, j, (degree - i - j)//2) for i, j in margin)
    if common:
        margin = ring.from_dict({(i - common, j - common): v for (i, j), v in margin.items()})
        degree -= 4*common

    axis: Dict[int, "DomainElement"] = {}
    for (i, j), value in margin.items():
        axis[i+j] = axis.get(i+j, coeff.domain.zero) + value
    pair = ring.from_dict({(i, degree-i): v for i, v in axis.items()})
    projection = (ring.from_dict({(i, 0): v for i, v in axis.items()})
                  + ring.from_dict({(0, i): v for i, v in axis.items()})).quo_ground(2)
    triple, rem = (margin - projection).div((x-y)**2)
    if rem:
        return None

    ring4 = coeff.ring
    a, b, c, d = ring4.gens
    triple_weight = ring4.zero
    if triple:
        if not all(coeff.wrap(v) >= 0 for v in triple.values()):
            return None
        # A symmetric W has the same minimum exponent in x, y and z.
        power = min(degree-2-i-j for i, j in triple) - min(i for i, _ in triple)
        if power < 0:
            return None
        weights = {(i, j, degree-2-i-j-power, power): v for (i, j), v in triple.items()}
        if any(weights.get((k, j, i, s)) != v for (i, j, k, s), v in weights.items()):
            return None
        triple_weight = ring4.from_dict(weights).quo_ground(12)

    pair_layers = _symmetric_binary_squares(coeff, pair)
    if pair_layers is None:
        return None
    pair_weight = ring4.from_dict({(i, j, 0, 0): v for (i, j), v in pair.items()}).quo_ground(16)
    pair_diff = (a-b)*(c-d)
    triple_diff = (a-b)*(a-c)*(b-c)
    common_weight = (a*b*c*d)**common
    lifted = common_weight*(pair_weight*pair_diff**2 + triple_weight*triple_diff**2)
    rest = coeff.as_poly() - _sym_sum_poly(coeff.from_rep(lifted).as_poly())
    sol = 0
    if not rest.is_zero:
        disc = ring4.one
        for u, v in combinations(ring4.gens, 2):
            disc *= (u-v)**2
        rest, rem = rest.div(coeff.from_rep(disc).as_poly())
        if not rem.is_zero:
            return None
        sol = _quaternary_symmetric_recur(coeff.from_poly(rest))
        if sol is None:
            return None
        sol *= Mul(*((u-v)**2 for u, v in combinations(coeff.gens, 2)))

    a, b, c, d = coeff.gens
    replace = dict(zip(sym.gens, (a, b)))
    pair_sol = Add(*(
        coeff.symmetric_sum(weight.as_expr().xreplace(replace)*(a-b)**(2*i+2)*(c-d)**2)
        for i, weight in enumerate(pair_layers) if weight
    )) / 16
    scale, triple_weight = triple_weight.primitive()
    triple_sol = coeff.to_sympy(scale) * coeff.symmetric_sum(
        triple_weight.as_expr().together()*(a-b)**2*(a-c)**2*(b-c)**2
    )
    return sol + common_weight.as_expr()*Add(pair_sol, triple_sol)


def _quaternary_dense_symmetric_vanish2_liftfree(coeff: "Coeff", sym=None):
    """
    Solve symmetric quaternary inequalities with
    `(a-1)**2*(b-1)**2 | F(a,b,1,1)` without lifting the degree.

    It first writes `F` in the form of
    ```
    Σ (G(a,b,c,d)*(a-c)*(a-d)*(b-c)*(b-d))
    ```
    and then rewrites it as
    ```
    Σ (H(a,b,c,d)*(a-b)**2*(c-d)**2)
    ```
    using the identity
    ```
    (d-a)*(d-c)*(b-a)*(b-c) + (c-a)*(c-d)*(b-a)*(b-d) = (a-b)**2*(c-d)**2
    ```

    If `H` has nonnegative coefficients, then `F` is nonnegative.


    Examples
    --------
    :: sym = "sym"

    => s(1/4a4b4-a4b3c+1/2a4b2c2+a3b3cd-a3b2c2d+1/4a2b2c2d2)

    => s(a2b3(a-b)2(c-d)2)

    => s(a6b4c2+a6b4cd-a6b3c3-a6b2c2d2+a5b5c2+a5b5cd-4a5b4c2d-2a5b3c3d+2a5b3c2d2-a4b4c4+2a4b4c3d+a4b4c2d2-a4b3c3d2+a3b3c3d3)
    """
    a, b, c, d = coeff.gens
    per = lambda _: Poly(_, coeff.gens, domain = coeff.domain)
    if sym is None:
        poly = coeff.as_poly()
        per = lambda _: Poly(_, poly.gens, domain = poly.domain)
        margin = poly.eval((1,1))
        sym, rem = margin.div(((c-1)*(d-1)).as_poly(c,d, domain=poly.domain)**2)
        if not rem.is_zero:
            return None

    # F = SymmetricSum(D(a,b,c,d)*(a-c)*(a-d)*(b-c)*(b-d))/8 (mod discriminant)
    dih = _lift_sym_axis_to_D4(sym, (a, b), coeff.total_degree() - 4)
    dih.gens = (a, b, c, d)
    dih_c = Poly({(r, n, m, s): v for (m, n, r, s), v in dih.rep.terms()},
                a, b, c, d, domain=dih.domain)
    dih_d = Poly({(s, n, r, m): v for (m, n, r, s), v in dih.rep.terms()},
                a, b, c, d, domain=dih.domain)
    # F = SymmetricSum(D(a,b,c,d)*(a-b)**2*(c-d)**2)/16 (mod discriminant)
    dih = dih_c + dih_d - dih

    from .solver import _structural_sos_4vars_dihedral
    dih_sol = _structural_sos_4vars_dihedral(dih)
    if dih_sol is None:
        return None

    main_poly = _sym_sum_poly(dih * per((a-b)*(c-d))**2)

    rest = (coeff.as_poly()*16 - main_poly)
    rest, rem = rest.div(per((a-b)*(a-c)*(b-c)*(a-d)*(b-d)*(c-d))**2)

    if not rem.is_zero:
        # not expected to happen
        return None
    # print(f'rest = {rest}\nrem = {rem}')
    rest_expr = _quaternary_symmetric_recur(coeff.from_poly(rest))
    if rest_expr is None:
        return None

    disc = 0
    if not rest.is_zero:
        disc = ((a - c)**2*(b - c)**2*(a - d)**2*(b - d)**2*(c - d)**2*(a - b)**2)

    SymmetricSum = coeff.symmetric_sum
    main = Add(*(SymmetricSum(term*(a-b)**2*(c-d)**2) for term in Add.make_args(dih_sol)))
    return (main + disc*rest_expr)/16

#####################################################################
#
#                            Asymmetric
#
#####################################################################

def _symmetric_binary_squares(coeff: "Coeff", poly: "PolyElement") -> Optional[List["PolyElement"]]:
    """Peel a symmetric binary form along `a=b` by balanced monomials.

    At degree `2*k`, use `(a*b)**k` to match the value at `(1,1)`.
    At degree `2*k+1`, use `(a*b)**k*(a+b)/2`. The residual is divisible
    by `(a-b)**2`. Repeat until the quotient has nonnegative coefficients
    or a negative diagonal value prevents this decomposition.
    Return the weights in order of increasing powers of `(a-b)**2`,
    including zero weights so each index gives the correct exponent.

    >>> from sympy.abc import a, b
    >>> from triples.utils.expressions import Coeff
    >>> f = Coeff(Poly(a**4+b**4-a**2*b**2, a, b))
    >>> [weight.as_expr() for weight in _symmetric_binary_squares(f, f.rep)]
    [a**2*b**2, a**2 + 2*a*b + b**2]
    """
    ring = poly.ring
    a, b = ring.gens
    diff = (a-b)**2
    terms = []
    while poly:
        if all(coeff.wrap(v) >= 0 for v in poly.values()):
            terms.append(poly)
            break
        diagonal = sum(poly.values(), ring.domain.zero)
        if coeff.wrap(diagonal) < 0:
            return None
        k, odd = divmod(sum(next(iter(poly))), 2)
        weight = ring.term_new((k, k), diagonal)
        if odd:
            weight = (weight*(a+b)).quo_ground(2)
        poly, rem = (poly - weight).div(diff)
        if rem:
            return None
        terms.append(weight)
    return terms


@structsos_reorder_symmetry(groups=(2, 2))
def quaternary_dense_dihedral(coeff: "Coeff"):
    return _quaternary_dense_dihedral_by_level(coeff)


def _quaternary_dense_dihedral_by_level(coeff: "Coeff"):
    """
    Solve a 4-var homogeneous dihedral inequality
    by writing it as `Σ f(a,b)*c**r*d**s` where
    `f(a,b)` is symmetric with respect to a, b.
    Group the binary weights from all levels by their power of `(a-b)**2`.

    Examples
    --------
    => a2b2(c-d)2(c2+d2)+c2d2(a-b)2(a2+b2)

    => (a+c)(b+d)(ac+bd)((s(ab)+ac+bd))-3abcds(a)2 # doctest:+SKIP
    """
    a, b, c, d = coeff.gens
    dih = PermutationGroup(Permutation([2,3,1,0]), Permutation([1,0,2,3]))
    reduced = poly_reduce_by_symmetry(coeff.as_poly(), dih)

    wrap = coeff.wrap
    is_nng_cfs = all(wrap(_) >= 0 for _ in coeff.coeffs())
    def _nng_fallback():
        """
        When it is nonnegative over real numbers but has
        nonnegative coefficients, fall back to solver for
        non-negative coefficients, which generates neater solutions.
        """
        return CyclicSum(reduced.as_expr(), coeff.gens, dih)

    # marginalize over c, d
    margin = reduced.eject(a, b)
    levels = margin.rep.terms()

    if is_nng_cfs and any(r % 2 != 0 or s % 2 != 0 for (r, s), cfs in levels):
        # has odd-degree terms -> fall back to solver for non-negative coefficients
        return _nng_fallback()

    def hom_proof(proof, gen: "Symbol", degree: int):
        """
        Restore the solution from the homogenized proof.
        """
        lst = []
        for i, (extra, source) in enumerate(proof):
            for c, v in source:
                if v.is_zero:
                    continue
                v = v.homogenize(gen)
                codegree = degree - 2*v.total_degree() - i
                lst.append(c * extra * v.as_expr()**2 * gen**(codegree))
        return Add(*lst)

    degree = coeff.total_degree()
    square_weights: Dict[int, Dict[Tuple[int, int, int, int], "DomainElement"]] = {}
    terms = []
    for (r, s), cfs in levels:
        # Average f(a,b) and f(b,a) within this level.
        q = coeff.from_dict(dict(cfs), (a, b))
        ring = q.ring
        binary = (q.rep + ring.from_dict(
            {(m, n): v for (n, m), v in cfs.items()})).quo_ground(2)
        layers = _symmetric_binary_squares(coeff, binary)
        if layers is not None:
            for i, weight in enumerate(layers):
                if weight:
                    square_weights.setdefault(i, {}).update(
                        {(m, n, r, s): v for (m, n), v in weight.items()})
            continue

        univariate = q.from_rep(binary).as_poly().eval((1,))
        proof = prove_univariate(univariate, return_type='list')
        if proof is None:
            # prove on R+
            if is_nng_cfs:
                return _nng_fallback()
            proof = prove_univariate(univariate, (0, None), return_type='list')
        if proof is None:
            return None
        terms.append(CyclicSum(c**r*d**s*hom_proof(proof, a, degree - r - s), coeff.gens, dih))

    for i, weights in square_weights.items():
        weight = coeff.ring.from_dict(weights).as_expr().together()
        terms.append(CyclicSum((a-b)**(2*i)*weight, coeff.gens, dih))
    return Add(*terms)
