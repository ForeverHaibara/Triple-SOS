from functools import partial
from itertools import combinations, tee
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


# Polynomial helpers


def _nonnegative_coeffs(coeff, values):
    """Check whether every value is provably nonnegative in the order of `coeff`.

    The values are elements of its coefficient domain. An undecidable sign
    fails the check.
    """
    try:
        return all(coeff.prove_implicit(v) for v in values)
    except TypeError:
        return False


def _sym_sum_poly(poly: Poly) -> Poly:
    """Sum a homogeneous polynomial over all permutations of its generators.

    Return a `Poly` with the original generators. Count every permutation,
    including those that fix the input.
    """
    rep = arraylize_sp(poly, expand_cyc=True, sym=True)
    return invarraylize(rep, poly.gens, degree=poly.total_degree(), sym=True)


def _collision_margin(coeff: "Coeff") -> Optional[Poly]:
    """Divide the restriction of a four-variable polynomial by two squared factors.

    For the polynomial `F(a,b,c,d)` represented by `coeff`, return
    `F(1,1,c,d)/((c-1)*(d-1))**2` as a `Poly` in the last two generators.
    Return `None` if the division has a remainder.

    The symmetric solvers pass this quotient as `sym`. For a symmetric
    homogeneous form the division is exact if and only if `F(a,1,1,1)`
    vanishes identically.
    """
    a, b, _, _ = coeff.ring.gens
    restricted = coeff.rep.evaluate([(a, coeff.domain.one), (b, coeff.domain.one)])
    x, y = restricted.ring.gens
    margin, rem = restricted.div(((x-1)*(y-1))**2)
    return None if rem else coeff.from_rep(margin).as_poly()


def _two_pair_trace(face: "PolyElement", degree: int) -> "PolyElement":
    """Homogenize the diagonal `face(x,x)` to the given total `degree`.

    The binary polynomial `face` has degree at most `degree`. A term
    `x**i*y**j` contributes `x**(i+j)*z**(degree-i-j)` to the result,
    stored in the same two-generator ring. In particular, if `face(x,y)`
    is `S(x,y,1)` for a homogeneous form `S` of that degree, the result
    is `S(x,x,z)`.
    """
    trace: Dict[Tuple[int, ...], "DomainElement"] = {}
    for (i, j), value in face.items():
        m = (i+j, degree-i-j)
        trace[m] = trace.get(m, face.ring.domain.zero) + value
    return face.ring.from_dict(trace)


def _balanced_power(x, y, n):
    """Return the symmetric binary form `(x*y)**(n//2)*((x+y)/2)**(n%2)`.

    For a nonnegative integer `n`, the form has nonnegative coefficients
    and restricts to `x**n` at `y=x`. The lift uses it to replace a power
    of a repeated variable by a polynomial in the two copies.

    >>> from sympy.abc import a, b
    >>> _balanced_power(a, b, 4)
    a**2*b**2
    >>> _balanced_power(a, b, 3).expand()
    a**2*b/2 + a*b**2/2
    """
    power = (x*y)**(n//2)
    return power*((x+y)/2) if n%2 else power


def _symmetric_binary_squares(coeff: "Coeff", poly: "PolyElement") -> Optional[List["PolyElement"]]:
    """Decompose a symmetric homogeneous binary polynomial into weighted squares.

    Return weights `[w_0, w_1, ...]` such that
    `poly = sum(w_i*(a-b)**(2*i))` and every weight has nonnegative
    coefficients in the order supplied by `coeff`. Keep zero intermediate
    weights so the list index gives the power. Return `None` if the
    decomposition fails.

    At degree `2*k`, use `(a*b)**k` to match the value at `(1,1)`.
    At degree `2*k+1`, use `(a*b)**k*(a+b)/2`. The residual is divisible
    by `(a-b)**2`. Repeat until the quotient has nonnegative coefficients
    or a negative diagonal value prevents this decomposition.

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
        if _nonnegative_coeffs(coeff, poly.values()):
            terms.append(poly)
            break
        diagonal = sum(poly.values(), ring.domain.zero)
        if not _nonnegative_coeffs(coeff, (diagonal,)):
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


def _lift_sym_axis_to_D4_part1(
    poly: Poly,
    gens: Tuple["Symbol", "Symbol"],
    degree: int
) -> Poly:
    """
    Given a symmetric binary polynomial `poly = f(a,b)` and new generators
    `gens = (c,d)`, construct a homogeneous `g(a,b,c,d)` of the given `degree`
    satisfying `g(a,b,1,1) == f(a,b) (mod (a-b)**2)`, assuming such a lift
    exists. The D4 symmetry preserves the pairing `{a,b}, {c,d}`.

    The modular lift fixes the value on `a=b` and leaves the multiple of
    `(a-b)**2` to be matched separately.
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
    Given a symmetric binary polynomial `poly = f(a,b)` and new generators
    `gens = (c,d)`, construct a homogeneous `g(a,b,c,d)` of the given
    `degree` satisfying `g(a,b,1,1) == f(a,b)`, assuming such a lift exists.
    The D4 symmetry preserves the pairing `{a,b}, {c,d}`.

    If supplied, `mod_poly` must have the same degree and symmetry and
    already satisfy `mod_poly(a,b,1,1) == f(a,b) (mod (a-b)**2)`.
    Otherwise compute this intermediate lift with
    :func:`_lift_sym_axis_to_D4_part1`.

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


def _quaternary_axis_squares(coeff: "Coeff", axis: "PolyElement", lifted: bool):
    """Construct weighted squares with a prescribed restriction to `(a,1,1,1)`.

    Let `degree = deg(coeff)`, where `coeff` also supplies the four-variable
    ring. The univariate polynomial `axis = A(a)` has degree at most `degree-2`
    and nonnegative coefficients. Return pairs `(weight, kernel)` such that
    `G = sum(Sym(weight*kernel**2))`, with `Sym` the full permutation sum,
    satisfies one of the following conditions.

    - `lifted=False` gives degree `degree` and `G(a,1,1,1) = (a-1)**2*A(a)`.
      Return `None` if some monomial cannot be lifted by this construction.
    - `lifted=True` gives degree `degree+2` and `G(a,1,1,1) = (a-1)**4*A(a)`.

    For a monomial `a**m`, write `n = deg(coeff)-2-m`. The lift at the
    original degree uses a weight `(a*b)**t * c**r * d**s`
    and the square of `(a-b)*L_k`. In `L_k`, subtract `c**k` from `a**k + b**k`
    when c carries an extra power, and use the average of `c**k` and `d**k`
    when their weights coincide.
    The 12 permutations with the distinct variable in {a,b} contribute the
    same term on (x,y,y,y); the other terms vanish. Choose t with the parity
    of m so that `t+2*k = m` and `t+r+s = n`, balancing t, r, s near `n/3`.

    In the quadratic lift, only the six permutations with the distinct
    variable in a contribute. Average the three products
    `(a-b)*(a-c)`, `(a-b)*(a-d)`, `(a-c)*(a-d)` before squaring. This preserves
    the axis and removes their nonnegative variance from the correction.
    Each squared difference of the three products is a permutation of
    `(a-b)**2*(c-d)**2`, which vanishes on the axis.

    The solver sets `A(a) = F(a,1,1,1)/(a-1)**2` to match either `F` or
    `Q*F`, where `Q(a,1,1,1) = (a-1)**2`. For degree five and
    `A(a) = a**3`, this construction can only match the second target.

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


def _pair_axis_candidates(coeff: "Coeff", axis: "PolyElement"):
    """Generate pairs `(terms, reference)` from a prescribed univariate restriction.

    Let `n = deg(coeff)`, and let `axis = A(a)` have degree at most `n-2`
    and nonnegative coefficients. In each candidate, `terms` contains
    pairs `(weight, kernel)` in the four-variable ring of `coeff`.
    The sum `G = sum(Sym(weight*kernel**2))` is homogeneous of degree
    `n+2` and satisfies `G(a,1,1,1) = (a-1)**4*A(a)`. Here `Sym` sums
    all 24 permutations.

    The accompanying `reference`, stored in the first two generators,
    is the restriction to `(x,x,z,z)` of
    `sum(Sym(weight*(a-b)*(a-c)))`. For a weight `a**p*b**q*c**r*d**s`,
    the contribution is `4*(x-z)**2*(x**(p+s)*z**(q+r)+z**(p+s)*x**(q+r))`.
    Each kernel is the product `(a-b)*(a-c)` or its average with other
    difference products obtained by exchanging variables of equal exponent
    among `b,c,d` in that monomial weight.

    Candidates vary how they assign the spare powers after distributing
    `n-2-p` as evenly as possible among `b,c,d`. The solver compares
    `reference` with the two-pair restriction of its input.
    """
    ring = coeff.ring
    a, b, c, d = ring.gens
    product = (a-b)*(a-c)
    mean = (product + (a-b)*(a-d) + (a-c)*(a-d)).quo_ground(3)
    mean_b = ((a-b)*(2*a-c-d)).quo_ground(2)
    mean_c = ((a-c)*(2*a-b-d)).quo_ground(2)
    degree = coeff.total_degree() - 2
    seen = set()
    for policy in ('axis', 'inner', 'outer', 'middle'):
        weights: Dict["PolyElement", Dict[Tuple[int, int, int, int], "DomainElement"]] = {}
        reference = ring.zero
        for (p,), value in axis.items():
            t, j = divmod(degree-p, 3)
            choice = ('outer' if p < t else 'inner') if policy == 'axis' else policy
            q = r = s = t
            kernel = product
            if j == 0:
                kernel = mean
            elif j == 1 and choice != 'outer':
                q += 1
                kernel = mean_b
            elif j == 2 and choice == 'inner':
                q += 1
                r += 1
            elif j == 2 and choice == 'middle':
                q += 1
                s += 1
                kernel = mean_c
            else:
                s += j
            # The axis counts six permutations. Each two-pair orientation counts four.
            weights.setdefault(kernel, {})[(p, q, r, s)] = value/6
            i, k = p+s, q+r
            reference += (ring.term_new((i,k,0,0), value)
                          + ring.term_new((k,i,0,0), value))
        terms = tuple((ring.from_dict(w), kernel) for kernel, w in weights.items())
        if terms not in seen:
            seen.add(terms)
            yield terms, (reference*(a-b)**2).mul_ground(2).quo_ground(3)


# Symmetric forms vanishing at (1,1,1,1)


def quaternary_dense_symmetric(coeff: "Coeff", real=True):
    """Try Vandermonde reduction for a symmetric quaternary form of degree above four.

    The reduction applies to forms satisfying `F(1,1,1,1)=0`.
    """
    if coeff.total_degree() <= 4:
        # should not be handled here
        return None
    return _quaternary_dense_symmetric_vr(coeff, real=real)


def _quaternary_dense_symmetric_vr(coeff: "Coeff", real=True):
    """
    Solve a symmetric quaternary form `F` with `F(1,1,1,1)=0` by Vandermonde reduction.

    Compute the axis quotient `F(a,1,1,1)/(a-1)**2`. A zero axis needs no
    correction and goes straight to the double-vanishing methods. The
    `real >= 2` heuristic skips the nonzero-axis case.

    For a nonzero axis, try the targets `F` and `e2*F` in order, where
    `e2(a,1,1,1) = 3*(a+1)`. For each target, the direct pair solver gets
    the first try on every axis reduction. For `F`, next try the two-pair
    axis lift. Then apply the other double-vanishing methods to each reduction.
    For `e2*F`, use only original-degree constructions and require a
    polynomial certificate before dividing it by `e2`.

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

    => s(d2(a2-ad+d2)(a-b)(a-c)+(a+b+c+d)2(a-b)2(c-d)2)

    => s(a(a-b)2(c-d)2)

    => s((a+b-c-d)2(a-c)(a-d)(b-c)(b-d))

    => s(a4b(a-c)(a-d)(b-c)(b-d)) # doctest:+SKIP

    => s(a4bd(27ac2+acd+bc2+5bcd+2bd2)(a-c)(a-d)(b-c)(b-d))

    => 4s(ab(c-d)2((a+b)2-(a-b)2))s(ab(c-d)2(a+b-c-d)2)-4s(ab(a+b)(c-d)2(a+b-c-d))2
    """
    restriction = coeff.rep.evaluate([(x, coeff.domain.one) for x in coeff.ring.gens[1:]])
    if restriction and real >= 2:
        return None

    t = restriction.ring.gens[0]
    axis, rem = restriction.div((t-1)**2)
    if rem:
        return None

    direct_solvers = (_quaternary_dense_symmetric_vanish2_disc3,)
    lift_free_solvers = (_quaternary_dense_symmetric_vanish2_liftfree,)
    lifted_solvers = (
        partial(_quaternary_vanish2_lifted, balanced=True),
        partial(_quaternary_vanish2_lifted, balanced=False),
    )
    for use_e2 in ((False, True) if axis else (False,)):
        target_axis = axis * (3*(t+1) if use_e2 else 1)
        if not _nonnegative_coeffs(coeff, target_axis.values()):
            continue

        target = coeff
        if use_e2:
            ring = coeff.ring
            e2 = sum((u*v for u, v in combinations(ring.gens, 2)), ring.zero)
            target = coeff.from_rep(coeff.rep*e2)

        # Reuse the reductions for the second pass without building them eagerly.
        reductions, fallback_reductions = tee(
            _quaternary_axis_reductions(target, target_axis, lift_free=use_e2)
        )
        solution = _solve_axis_reductions(reductions, direct_solvers)
        if solution is None and axis and not use_e2:
            solution = _quaternary_dense_symmetric_axis_by_pairs(target, target_axis)
        if solution is None:
            solvers = lift_free_solvers if use_e2 else lift_free_solvers + lifted_solvers
            solution = _solve_axis_reductions(fallback_reductions, solvers)

        if solution is not None:
            if not use_e2:
                return solution
            if not solution.as_numer_denom()[1].has(*coeff.gens):
                a, b, _, _ = coeff.gens
                # Each unordered pair occurs four times in the full sum.
                return solution / (coeff.symmetric_sum(a*b)/4)


def _quaternary_axis_reductions(coeff: "Coeff", axis: "PolyElement", lift_free: bool):
    """Yield `(lifted, terms, residual, sym)` for axis corrections of a form `F`.

    The supplied `axis` is `F(a,1,1,1)/(a-1)**2` with nonnegative
    coefficients. Each correction `G` is the symmetric sum of the
    weighted squares in `terms`. It matches `F` or `Q*F` on `(a,1,1,1)`,
    where `Q = sum((x-y)**2 for x<y)/3` and `Q(a,1,1,1) = (a-1)**2`.
    The residual `R` is the corresponding target minus `G`, and `sym`
    is `R(1,1,c,d)/((c-1)*(d-1))**2`.

    A symmetric homogeneous residual vanishing on `(a,b,b,b)` has equal
    partial derivatives in the three repeated variables. Their sum is
    zero along that axis, so the derivatives along each repeated
    variable also vanish. This gives the two squared factors in `sym`.

    With `lift_free=True`, omit the quadratic correction. If the axis is
    zero, use an empty correction with `R = F`.
    """
    for lifted in ((False, True) if axis and not lift_free else (False,)):
        terms = _quaternary_axis_squares(coeff, axis, lifted)
        if terms is None:
            continue
        residual = coeff
        if terms:
            ring = coeff.ring
            correction = sum((weight*kernel**2 for weight, kernel in terms), ring.zero)
            correction = _sym_sum_poly(coeff.from_rep(correction).as_poly())
            target = coeff.as_poly()
            if lifted:
                q = sum(((u-v)**2 for u, v in combinations(ring.gens, 2)), ring.zero).quo_ground(3)
                target = coeff.from_rep(coeff.rep*q).as_poly()
            residual = coeff.from_poly(target - correction)
        sym = _collision_margin(residual)
        if sym is not None:
            yield lifted, terms, residual, sym


def _solve_axis_reductions(reductions, solvers):
    """Try the given solvers in order on each axis residual.

    Add back the weighted squares and undo the quadratic lift, if used.
    Return the first assembled certificate, or `None`.
    """
    for lifted, terms, residual, sym in reductions:
        solution = None
        if not residual.rep:
            solution = 0
        else:
            for solve in solvers:
                solution = solve(residual, sym)
                if solution is not None:
                    break
        if solution is None:
            continue

        sy = residual.symmetric_sum
        correction = Add(*(sy(weight.as_expr()*kernel.as_expr()**2) for weight, kernel in terms))
        proof = solution + correction
        if lifted:
            a, b, _, _ = residual.gens
            proof /= sy((a-b)**2)/12
        return proof


def _quaternary_dense_symmetric_axis_by_pairs(coeff: "Coeff", axis: "PolyElement"):
    """Solve a symmetric quaternary form `F` with `F(1,1,1,1)=0` by a `Q*H` lift.

    The supplied `axis` is `F(a,1,1,1)/(a-1)**2` with nonnegative
    coefficients. Use it to construct a square sum `G` matching `Q*F`
    on `(a,1,1,1)`, where `Q = sum((x-y)**2 for x<y)/3` over the six
    variable pairs.

    On `(x,x,z,z)`, the excess over the reference trace can be lifted at
    the original degree by `Sym(P(a,b)*(a-b)**2*(c-d)**2)`. Its trace is
    `16*P(x,z)*(x-z)**4`. Try this square before lifting the full residual.
    Denote this original-degree term by N and the axis squares by G.
    The quartic lift certifies `H*(Q*(F-N)-G)`, where
    `H = Sym((a-b)**2*(c-d)**2)`. The two lifts share the denominator
    `Q*H`. Here `Sym` sums all 24 permutations.

    Examples
    --------
    :: sym = "sym"

    => s(a4bc(a-b)(a-c))

    => s(b2c2d4(a-b)(a-c))

    => s((a6bc+3b2c2d4)(a-b)(a-c)+a2b2cd(a-b)2(c-d)2)
    """
    ring = coeff.ring
    a, b, c, d = ring.gens
    diff = ((a-b)*(c-d))**2
    face = coeff.rep.evaluate([(c, coeff.domain.one), (d, coeff.domain.one)])
    trace = _two_pair_trace(face, coeff.total_degree()).set_ring(ring)
    multiplier = sum(((u-v)**2 for u, v in combinations(ring.gens, 2)), ring.zero).quo_ground(3)
    for terms, reference in _pair_axis_candidates(coeff, axis):
        correction = sum((w*k**2 for w, k in terms), ring.zero)
        correction = coeff.from_poly(_sym_sum_poly(coeff.from_rep(correction).as_poly())).rep
        pair, rem = (trace-reference).div(16*(a-b)**4)
        candidates = [ring.zero]
        if pair and not rem and _nonnegative_coeffs(coeff, pair.values()):
            candidates.insert(0, pair)
        for pair in candidates:
            target = coeff.rep
            if pair:
                target -= coeff.from_poly(_sym_sum_poly(coeff.from_rep(pair*diff).as_poly())).rep
            rest = multiplier*target - correction
            solution = 0
            if rest:
                residual = coeff.from_rep(rest)
                margin = _collision_margin(residual)
                if margin is None:
                    continue
                solution = _quaternary_vanish2_lifted(residual, margin, balanced=True)
                if solution is None:
                    continue
            sy = coeff.symmetric_sum
            u, v, z, t = coeff.gens
            native = sy(pair.as_expr().together()*(u-v)**2*(z-t)**2)
            axis_sol = Add(*(sy(w.as_expr().together()*k.as_expr().factor()**2) for w, k in terms))
            return native + (axis_sol + solution)/(sy((u-v)**2)/12)


# Symmetric forms vanishing on (a,1,1,1)


def _quaternary_dense_symmetric_vanish2_liftfree(coeff: "Coeff", sym: Poly):
    """
    Solve a symmetric quaternary form `F` vanishing identically on `(a,1,1,1)`.

    The supplied `sym` is the exact quotient `F(1,1,c,d)/((c-1)*(d-1))**2`.

    Work at the original degree. First represent `F` modulo the squared
    four-variable Vandermonde as
    ```
    Σ (G(a,b,c,d)*(a-c)*(a-d)*(b-c)*(b-d))
    ```
    then rewrite it as
    ```
    Σ (H(a,b,c,d)*(a-b)**2*(c-d)**2)
    ```
    using the identity
    ```
    (d-a)*(d-c)*(b-a)*(b-c) + (c-a)*(c-d)*(b-a)*(b-d) = (a-b)**2*(c-d)**2
    ```

    Certify the resulting weight `H` with the D4 solver, then check the
    squared Vandermonde quotient. Both parts must have a certificate.

    Examples
    --------
    :: sym = "sym"

    => s(1/4a4b4-a4b3c+1/2a4b2c2+a3b3cd-a3b2c2d+1/4a2b2c2d2)

    => s(a2b3(a-b)2(c-d)2)

    => s(a6b4c2+a6b4cd-a6b3c3-a6b2c2d2+a5b5c2+a5b5cd-4a5b4c2d-2a5b3c3d+2a5b3c2d2-a4b4c4+2a4b4c3d+a4b4c2d2-a4b3c3d2+a3b3c3d3)
    """
    a, b, c, d = coeff.gens
    per = lambda _: Poly(_, coeff.gens, domain = coeff.domain)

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


def _quaternary_vanish2_lifted(coeff: "Coeff", sym: Poly, balanced: bool):
    """Solve a symmetric quaternary form `F` vanishing identically on `(a,1,1,1)`.

    The supplied `sym` is `F(1,1,c,d)/((c-1)*(d-1))**2`.
    Its homogenization is `S(x,y,z) = F(x,y,z,z)/((x-z)*(y-z))**2`.

    With `balanced=True`, decompose `S(x,x,z)` in even powers of `x-z`.
    Lift each binary weight by splitting both exponents between their
    respective pairs. Subtracting this lift on the collision plane leaves
    a multiple of `(x-y)**2`. Split the remaining powers of the repeated
    variable between its two copies before checking the full discriminant
    quotient. In this mode the quotient must have nonnegative coefficients.
    With `balanced=False`, construct the two-pair weight by the modular D4
    lift, solve it with the D4 solver, and allow recursion on the quotient.

    Use the quartic multiplier `H = Sym((a-b)**2*(c-d)**2)`. With
    `J = (a-c)*(b-c)*(a-d)*(b-d)`, subtract
    `2*Sym(J**2*dih) + 4*Sym(J**2*(c-d)**2*alt)` from `H*F`, where
    `dih` is the two-pair weight and `alt` lifts the remaining quotient.
    On a collision plane only the permutations respecting the pairing
    survive. The remaining polynomial is symmetric and vanishes on every
    such plane, so each squared difference divides it.
    """
    ring = coeff.ring
    a, b, c, d = ring.gens
    margin = coeff.from_poly(sym).rep
    x, y = margin.ring.gens
    degree = coeff.total_degree() - 4
    layers = []
    if balanced:
        binary = _symmetric_binary_squares(coeff, _two_pair_trace(margin, degree))
        if binary is None:
            return None
        difference = ((a+b-c-d).quo_ground(2))**2
        for weight in binary:
            layers.append(sum(((_balanced_power(a,b,i)*_balanced_power(c,d,j)).mul_ground(v)
                              for (i,j), v in weight.items()), ring.zero))
        dih = sum((w*difference**i for i, w in enumerate(layers) if w), ring.zero)
    else:
        lifted = _lift_sym_axis_to_D4_part1(sym, (coeff.gens[0], coeff.gens[1]), degree)
        dih = coeff.from_poly(lifted, coeff.gens).rep

    projection = dih.evaluate([(a, coeff.domain.one), (b, coeff.domain.one)])
    quotient, rem = (margin-projection).div((x-y)**2)
    if rem or not _nonnegative_coeffs(coeff, quotient.values()):
        return None
    if not balanced:
        from .solver import _structural_sos_4vars_dihedral
        dih_sol = _structural_sos_4vars_dihedral(coeff.from_rep(dih))
        if dih_sol is None:
            return None
        dih_terms = list(Add.make_args(dih_sol))
    alt = ring.from_dict({((degree-2-i-j)//2, (degree-1-i-j)//2, i, j): v
                          for (i,j), v in quotient.items()})
    alt = (alt + ring.from_dict({(j,i,k,l): v for (i,j,k,l), v in alt.items()})).quo_ground(2)
    cross = ((a-c)*(b-c)*(a-d)*(b-d))**2
    main = _sym_sum_poly(coeff.from_rep(cross*(4*(c-d)**2*alt + 2*dih)).as_poly())
    multiplier = _sym_sum_poly(coeff.from_rep(((a-b)*(c-d))**2).as_poly())
    discriminant = ring.one
    for u, v in combinations(ring.gens, 2):
        discriminant *= (u-v)**2
    rest, remainder = (coeff.as_poly()*multiplier-main).div(coeff.from_rep(discriminant).as_poly())
    if not remainder.is_zero:
        return None
    residual = _quaternary_symmetric_recur(coeff.from_poly(rest), coefficients_only=balanced)
    if residual is None:
        return None

    u, v, z, t = coeff.gens
    if balanced:
        dih_terms = [w.as_expr().together()*((u+v-z-t)/2)**(2*i) for i, w in enumerate(layers) if w]
    sy = coeff.symmetric_sum
    cross_expr = ((u-z)*(v-z)*(u-t)*(v-t))**2
    main_expr = 2*Add(*(sy(cross_expr*term) for term in dih_terms))
    main_expr += 4*sy(cross_expr*(z-t)**2*alt.as_expr().together())
    disc_expr = Mul(*((i-j)**2 for i, j in combinations(coeff.gens, 2)))
    return (main_expr + residual*disc_expr)/sy((u-v)**2*(z-t)**2)


def _quaternary_dense_symmetric_vanish2_disc3(coeff: "Coeff", sym: Poly):
    """Solve a symmetric quaternary form `F` vanishing identically on `(a,1,1,1)`.

    The supplied `sym` is `F(1,1,c,d)/((c-1)*(d-1))**2`. This method
    requires a nonzero `sym` and a three-variable symmetric weight after
    removing the two-pair contribution. Both contributions are lifted
    at the original degree.

    Let `S(x,y,z) = F(x,y,z,z)/((x-z)*(y-z))**2` and `T(x,z) = S(x,x,z)`.
    With `Y = ((a-b)*(c-d))**2`, the restriction of `Sym(Y*T(a,b))/16`,
    divided by the same factors, is `(T(x,z)+T(y,z))/2`. Subtracting this
    leaves a multiple of `(x-y)**2`. If its quotient is `z**k*W(x,y,z)`
    with symmetric `W` of nonnegative coefficients, lift it by
    `Sym(d**k*W(a,b,c)*((a-b)*(a-c)*(b-c))**2)/12`.
    The two-pair weight must also admit a decomposition in even powers of
    `x-z` with nonnegative coefficient weights. When `F(a,a,1,1)=0`
    identically, `T=0` and the two-pair contribution vanishes.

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

    pair = _two_pair_trace(margin, degree)
    projection = (ring.from_dict({(i, 0): v for (i,j), v in pair.items()})
                  + ring.from_dict({(0, i): v for (i,j), v in pair.items()})).quo_ground(2)
    triple, rem = (margin - projection).div((x-y)**2)
    if rem:
        return None

    ring4 = coeff.ring
    a, b, c, d = ring4.gens
    triple_weight = ring4.zero
    if triple:
        if not _nonnegative_coeffs(coeff, triple.values()):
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


def _quaternary_symmetric_recur(coeff: "Coeff", real=True, coefficients_only=False):
    """Certify a symmetric quaternary form, typically a Vandermonde quotient.

    Try the main solver for degree at most six, forwarding `real`, then
    check for nonnegative coefficients. If `coefficients_only=True`, use
    only the coefficient test at every degree. Return `None` on failure.
    """
    # avoid cyclic import
    from .solver import _structural_sos_4vars_symmetric
    d = coeff.total_degree()
    if d <= 6 and not coefficients_only:
        # this maybe helpful to yield solution on R
        sol = _structural_sos_4vars_symmetric(coeff, real=real)
        if sol is not None:
            return sol

    if _nonnegative_coeffs(coeff, coeff.values()):
        const, poly = poly_reduce_by_symmetry(coeff.as_poly(), "sym").primitive()
        return const * coeff.symmetric_sum(poly.as_expr())

    return None



#####################################################################
#
#                              Dihedral
#
#####################################################################

@structsos_reorder_symmetry(groups=(2, 2))
def quaternary_dense_dihedral(coeff: "Coeff"):
    """Try a weighted-square proof for a homogeneous D4-symmetric quaternary form."""
    return _quaternary_dense_dihedral_by_level(coeff)


def _quaternary_dense_dihedral_by_level(coeff: "Coeff"):
    """
    Solve a homogeneous quaternary form with D4 symmetry preserving `{a,b}, {c,d}`.

    Reduce by D4 symmetry and collect terms as `f(a,b)*c**r*d**s`, with
    each binary weight averaged over `a,b`. Group the resulting square
    layers by their power of `(a-b)**2`. When binary decomposition fails,
    try a univariate proof of the dehomogenized weight.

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
