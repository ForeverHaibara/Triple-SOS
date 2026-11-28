from functools import lru_cache, partial
from itertools import combinations, combinations_with_replacement, product, zip_longest
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

from sympy import Add, Mul, Poly
from sympy.combinatorics import Permutation, PermutationGroup

from ..univariate import prove_univariate
from ..utils import structsos_reorder_symmetry
from ....utils.expressions import CyclicSum
from ....utils.monomials import arraylize_sp, invarraylize, poly_reduce_by_symmetry

if TYPE_CHECKING:
    from sympy import Expr, Symbol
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


def _min_negative_coeff_blend(left: "PolyElement", right: "PolyElement"):
    """Minimize the negative coefficient mass of `(1-t)*left+t*right` on `0 <= t <= 1`.

    The inputs belong to the same rational polynomial ring. Each
    coefficient's negative part is convex and piecewise linear in `t`.
    Sweep their zero crossings to return the first minimizing scale.
    """
    domain = left.ring.domain
    slope = domain.zero
    crossings = []
    for monomial in left.keys() | right.keys():
        u = left.get(monomial, domain.zero)
        v = right.get(monomial, domain.zero)
        change = v-u
        if u < 0 or (u == 0 and v < 0):
            slope -= change
        if u*v < 0:
            crossings.append((u/(-change), abs(change)))
    if slope >= 0:
        return domain.zero
    for scale, jump in sorted(crossings):
        slope += jump
        if slope >= 0:
            return scale
    return domain.one


def _sym_sum_poly(poly: Poly) -> Poly:
    """Sum a homogeneous polynomial over all permutations of its generators.

    Return a `Poly` with the original generators. Count every permutation,
    including those that fix the input.
    """
    rep = arraylize_sp(poly, expand_cyc=True, sym=True)
    return invarraylize(rep, poly.gens, degree=poly.total_degree(), sym=True)


def _sym_sum_rep(coeff: "Coeff", poly: "PolyElement") -> "PolyElement":
    """Sum a homogeneous polynomial over all permutations in the ring of `coeff`."""
    if not poly:
        return poly
    return coeff.from_poly(_sym_sum_poly(coeff.from_rep(poly).as_poly())).rep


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


def _axis22_trace(face: "PolyElement", degree: int) -> "PolyElement":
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


def _axis22_quotient(margin: "PolyElement", projection: "PolyElement") -> Optional["PolyElement"]:
    """Return `(margin-projection)/(x-y)**2` in the binary ring, if exact.

    The two polynomials represent the collision-plane quotient and the
    projection of a correction to it. For symmetric binary polynomials,
    exactness is equivalent to matching their diagonal, the two-pair trace.
    """
    x, y = margin.ring.gens
    quotient, rem = (margin-projection).div((x-y)**2)
    return None if rem else quotient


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


def _lift_binary_face(terms, ring, degree: int, *, swap_pairs=False) -> "PolyElement":
    """Lift the terms of a binary polynomial to a homogeneous four-variable form.

    In a ring with generators `a,b,c,d`, replace each `x**i*y**j` by
    `a**i*b**j*B(c,d)`, where `B` is the balanced power of degree
    `degree-i-j`. Setting `c=d=1` recovers the binary polynomial. With
    `swap_pairs=True`, the free variables are `c,d` instead of `a,b`.
    The input has degree at most `degree`, and the domain supports exact
    division by two.
    """
    weights = {}
    for (i, j), value in terms:
        half, odd = divmod(degree-i-j, 2)
        if odd:
            value /= 2
        exponents = (i, j, half+odd, half)
        weights[exponents] = value
        if odd:
            weights[(i, j, half, half+1)] = value
    if swap_pairs:
        weights = {(k, l, i, j): value for (i, j, k, l), value in weights.items()}
    return ring.from_dict(weights)


def _symmetric_binary_squares(
    coeff: "Coeff", poly: "PolyElement", *, split=False, max_power: Optional[int] = None
) -> Optional[List["PolyElement"]]:
    """Decompose a symmetric homogeneous binary polynomial into weighted squares.

    Return weights `[w_0, w_1, ...]` such that
    `poly = sum(w_i*(a-b)**(2*i))` and every weight has nonnegative
    coefficients in the order supplied by `coeff`. Keep zero intermediate
    weights so the list index gives the power. Return `None` if the
    decomposition fails.

    At degree `2*k`, use `(a*b)**k` to match the value at `(1,1)`.
    At degree `2*k+1`, use `(a*b)**k*(a+b)/2`. The residual is divisible
    by `(a-b)**2`. Repeat until the quotient has nonnegative coefficients
    or a negative diagonal value prevents this decomposition. With
    `split=True`, center the first layer even for nonnegative coefficients.
    `max_power` bounds the largest index of a layer. With one step left,
    use the minimum feasible last weight given the layers already chosen.

    Centering a nonnegative coefficient weight this way leaves a
    nonnegative coefficient quotient. For each monomial pair this follows
    from factoring the difference of powers, so the recursion succeeds
    whenever a decomposition into these layers exists over an ordered field.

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
        if not split and _nonnegative_coeffs(coeff, poly.values()):
            terms.append(poly)
            break
        if len(terms) == max_power:
            return None
        degree = sum(next(iter(poly)))
        if not split and len(terms) + 1 == max_power:
            tail = _minimum_binary_square_tail(coeff, poly, degree, diff)
            return terms + tail if tail is not None else None
        split = False
        diagonal = sum(poly.values(), ring.domain.zero)
        if not _nonnegative_coeffs(coeff, (diagonal,)):
            return None
        k, odd = divmod(degree, 2)
        weight = ring.term_new((k, k), diagonal)
        if odd:
            weight = (weight*(a+b)).quo_ground(2)
        poly, rem = (poly - weight).div(diff)
        if rem:
            return None
        terms.append(weight)
    return terms


def _minimum_binary_square_tail(
    coeff: "Coeff", poly: "PolyElement", degree: int, diff: "PolyElement"
) -> Optional[List["PolyElement"]]:
    """Find the last two weights `[w, p]` with `poly = w + diff*p`.

    The input is homogeneous and symmetric, and `diff` is the square of
    the difference of its variables. Require nonnegative coefficients in
    both weights. For an ordered domain, choose the smallest `p` in
    coefficientwise order.
    If the degree is `n`, twice cumulatively sum the coefficients in
    increasing powers of `x`, starting with a zero at index -1 and
    ending at index `n-1`. Subtract the greatest convex minorant of
    these sums. The difference is the coefficient sequence of `P`,
    since multiplication by `(x-z)**2` takes a second difference.
    Return `None` if the signs cannot be proved.
    """
    if degree < 2:
        return None

    ring = poly.ring
    zero = ring.domain.zero
    prefix = integral = zero
    sums = []
    hull = [(-1, zero)]
    for i in range(degree):
        prefix += poly.get((i, degree-i), zero)
        integral += prefix
        sums.append(integral)
        while len(hull) >= 2:
            j, left = hull[-2]
            k, right = hull[-1]
            turn = (right-left)*(i-k) - (integral-right)*(k-j)
            if not _nonnegative_coeffs(coeff, (turn,)):
                break
            hull.pop()
        hull.append((i, integral))

    terms: Dict[Tuple[int, ...], "DomainElement"] = {}
    for (j, left), (k, right) in zip(hull, hull[1:]):
        slope = (right-left)/(k-j)
        for i in range(j+1, k):
            value = sums[i] - left - slope*(i-j)
            if value:
                terms[(i, degree-2-i)] = value

    part = ring.from_dict(terms)
    weight = poly - diff*part
    if _nonnegative_coeffs(coeff, part.values()) and _nonnegative_coeffs(coeff, weight.values()):
        return [weight, part]
    return None


def _lift_axis22_to_D4(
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
    `(a-b)**2` to be matched in the face211 stage.

    >>> from sympy.abc import a, b, c, d
    >>> f = Poly(a + b + 2, a, b, domain="QQ")
    >>> _lift_axis22_to_D4(f, (c, d), 1).as_expr()
    a + b + c + d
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


def _lift_face211_to_D4(quotient: "PolyElement", ring, degree: int) -> "PolyElement":
    """Lift `(c-d)**2*quotient(c,d)` from `a=b=1` to a D4 form.

    The result has total degree `degree` and vanishes whenever both
    pairs are equal. The quotient is symmetric in its two generators.
    """
    a, b, c, d = ring.gens
    correction = (c-d)**2*_lift_binary_face(quotient.items(), ring, degree-2, swap_pairs=True)
    swapped = ring.from_dict({(k, l, i, j): value for (i, j, k, l), value in correction.items()})
    return correction + swapped


def _quaternary_axis_squares(coeff: "Coeff", axis: "PolyElement", lifted: bool, policy=None):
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

    With a nondefault `policy` in the quadratic lift, change the
    distribution of spare powers among `b,c,d` and average kernels only
    over variables with equal exponents. All policies have the same
    axis31 restriction.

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
        product = ab*ac
        mean = (product + ab*ad + ac*ad).quo_ground(3)
        mean_b = (ab*(ac+ad)).quo_ground(2)
        mean_c = (ac*(ab+ad)).quo_ground(2)
    weights: Dict["PolyElement", Dict[Tuple[int, int, int, int], "DomainElement"]] = {}
    for (m,), value in axis.terms():
        n = degree - m
        if lifted:
            t, j = divmod(n, 3)
            q, r, s = t + (j >= 1), t + (j == 2), t
            kernel = mean
            if policy is not None:
                choice = ('outer' if m < t else 'inner') if policy == 'axis' else policy
                if choice == 'outer':
                    q, r, s = t, t, t+j
                elif choice == 'middle' and j == 2:
                    q, r, s = t+1, t, t+1
                if j:
                    if q > t and j == 1:
                        kernel = mean_b
                    elif choice == 'middle' and j == 2:
                        kernel = mean_c
                    else:
                        kernel = product
            exponents = (m, q, r, s)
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
    return tuple((ring.from_dict(weight), kernel) for kernel, weight in weights.items())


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

    Match `axis31` on `(x,z,z,z)`, then `axis22` on `(x,x,z,z)`, and
    finally `face211` on `(x,y,z,z)`. Each face211 method receives a
    remainder with zero axis22 trace. The last remainder is divisible
    by the squared Vandermonde.
    Axis22 chooses its correction from the actual remainder. It can
    split the trace into even difference layers and compare their lifts
    on face211.

    Try `F` and then `e2*F` with the same sequence of reductions and
    double-vanishing solvers, where `e2(a,1,1,1) = 3*(a+1)`. For each
    target, order attempts by their expected multiplier degree. Recursive
    proofs of lower-degree remainders may introduce further denominators.
    Divide a proof of the second target by `e2`.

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

    => s(bc(a2-ad+d2)(a-b)(a-c))

    => s(a3b(a-b)(a-c))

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

    for use_e2 in (False, True):
        target_axis = axis * (3*(t+1) if use_e2 else 1)
        if not _nonnegative_coeffs(coeff, target_axis.values()):
            continue

        target = coeff
        if use_e2:
            ring = coeff.ring
            e2 = sum((u*v for u, v in combinations(ring.gens, 2)), ring.zero)
            target = coeff.from_rep(coeff.rep*e2)

        @lru_cache(maxsize=2)
        def axis31_reductions(lifted):
            return tuple(_match_axis31(target, target_axis, lifted))

        balanced = partial(_match_axis22_lifted, balanced=True)
        dihedral = partial(_match_axis22_lifted, balanced=False)
        attempts: List[Tuple[bool, Callable[["Coeff", Poly], Optional[Tuple]], Callable[..., Optional["Expr"]]]] = [
            # No multiplier
            (False, _match_axis22_disc3, _match_face211_disc3),
            (False, _match_axis22_disc22, _match_face211_disc22),
            # Q (degree 2)
            (True, _match_axis22_disc3, _match_face211_disc3),
            (True, _match_axis22_disc22, _match_face211_disc22),
            # H (degree 4)
            (False, balanced, _match_face211_lifted),
            (False, dihedral, _match_face211_lifted),
            # Q*H (degree 6)
            (True, balanced, _match_face211_lifted),
            (True, dihedral, _match_face211_lifted),
        ]
        for lifted, match_axis22, match_face211 in attempts:
            for residual, prove_axis31 in axis31_reductions(lifted):
                for face_state, prove_axis22 in _axis22_candidates(residual, match_axis22):
                    face211_proof = match_face211(*face_state) if face_state else Add()
                    if face211_proof is None:
                        continue
                    proof: "Expr" = Add(prove_axis31(), prove_axis22(), face211_proof)
                    a, b, _, _ = target.gens
                    if lifted:
                        proof /= target.symmetric_sum((a-b)**2)/12
                    if use_e2:
                        proof /= target.symmetric_sum(a*b)/4
                    return proof


def _match_axis31(coeff: "Coeff", axis: "PolyElement", lifted: bool):
    """Yield a residual and a callback to build its axis31 correction.

    The supplied `axis` is `F(a,1,1,1)/(a-1)**2` with nonnegative
    coefficients. Each correction `G` is a symmetric sum of weighted
    squares. It matches `F` or `Q*F` on `(a,1,1,1)`,
    where `Q = sum((x-y)**2 for x<y)/3` and `Q(a,1,1,1) = (a-1)**2`.
    The residual `R` is the corresponding target minus `G`.

    A symmetric homogeneous residual vanishing on `(a,b,b,b)` has equal
    partial derivatives in the three repeated variables. Their sum is
    zero along that axis, so the derivatives along each repeated
    variable also vanish. This gives the two squared factors in
    the restriction `R(1,1,c,d)`.

    Try the axis weight distributions in the same order for both targets.
    The unlifted construction gives the same correction for every
    policy. A zero axis needs only the unlifted reduction with `R = F`.
    """
    if lifted and not axis:
        return
    target = coeff.rep*_quadratic_axis_multiplier(coeff.ring) if lifted else coeff.rep
    seen = set()
    for policy in (None, 'axis', 'inner', 'outer', 'middle'):
        terms = _quaternary_axis_squares(coeff, axis, lifted, policy)
        if terms is None or terms in seen:
            continue
        seen.add(terms)
        residual = coeff.from_rep(target - _axis_squares_rep(coeff, terms))
        yield residual, partial(_axis31_proof, coeff, terms, lifted)


def _quadratic_axis_multiplier(ring):
    """Return a symmetric quadratic form restricting to `(a-1)**2` on `(a,1,1,1)`."""
    return sum(((u-v)**2 for u, v in combinations(ring.gens, 2)), ring.zero).quo_ground(3)


def _axis_squares_rep(coeff: "Coeff", terms) -> "PolyElement":
    """Return `sum(Sym(weight*kernel**2))` in the polynomial ring of `coeff`."""
    squares = sum((weight*kernel**2 for weight, kernel in terms), coeff.ring.zero)
    return _sym_sum_rep(coeff, squares)


def _axis31_proof(coeff: "Coeff", terms, lifted: bool) -> "Expr":
    """Build the axis31 correction as a sum of symmetric weighted squares."""
    sy = coeff.symmetric_sum
    squares = []
    for weight, kernel in terms:
        kernel_expr = kernel.as_expr()
        if lifted:
            kernel_expr = kernel_expr.factor()
        squares.append(sy(weight.as_expr().together()*kernel_expr**2))
    return Add(*squares)


def _balanced_difference(first, second, k):
    """Return `(first*second)**(k//2) * ((first+second)/2)**(k%2)`.

    For nonnegative inputs this is at most `((first+second)/2)**k`
    by AM-GM, with equality when the inputs coincide.
    """
    product = (first*second)**(k//2)
    return product*(first+second)/2 if k%2 else product


def _axis22_difference(first, second, q, k, power):
    """Return `q**power` times the balanced difference kernel of degree `k-power`."""
    return q**power * _balanced_difference(first, second, k-power)


def _axis22_candidates(coeff: "Coeff", match):
    """Yield axis22-zero states for a symmetric form vanishing on axis31.

    Try `match` on the collision quotient, then on residuals after
    lifting the higher layers of the normalized trace
    `T(x,z) = F(x,x,z,z)/(x-z)**4`. Yield each state with a callback
    to build the correction subtracted before `match`.
    An empty state needs no face211 proof.

    Write `A=(a-b)**2`, `B=(c-d)**2` and `Y=A*B`. On `(x,x,z,z)` the
    16 permutations with nonzero `Y` have `A=B=(x-z)**2`. Thus layer
    `P_k*(x-z)**(2*k)` is matched by `Sym(Y*P_k(a,b)*K_k(A,B))/16`,
    with `K_k` the balanced product of degree `k` in `A,B`. The matcher
    handles the remaining `P_0`. More generally, a layer can use
    `q**m*K_(k-m)` for `0 <= m <= k`, where
    `q = 3*Q/4 = (A+B)/2 + (a+b-c-d)**2/4`.

    Examples
    --------
    :: sym = "sym"

    => s(a4bc(a-b)(a-c))

    => s(b2c2d4(a-b)(a-c))

    => s((a6bc+3b2c2d4)(a-b)(a-c)+a2b2cd(a-b)2(c-d)2)

    => s(a4bc(a-b)(a-c)+a2b2(a-b)2(c-d)2)

    => s(a4(a-b)(a-c)+a2(a-b)2(c-d)2)

    => 1/12s((a-b)2)s(a(a-b)2(c-d)2)+s(d(a-b)2(a-c)2(b-c)2)

    => s(2(a2+b2)2(a-b)2(c-d)2+(a+b)2(a-b)2(c-d)2((a-b)2+(c-d)2))

    => s((a-b)2(c-d)2((a-b)2+(c-d)2)(a2b2+(a-b)2(c-d)2)+d3(a+b+c)(a-b)2(a-c)2(b-c)2)

    => 1/12s((a-b)2)s(a2b2(a-b)2(c-d)2)+s((a-b)4(c-d)4((a-b)2+(c-d)2)+d3(a+b+c)(a-b)2(a-c)2(b-c)2)

    => 1/32s((a-b)2)s((a-b)2(c-d)2((a-b)2+(c-d)2))+1/4s(d2(a-b)2(a-c)2(b-c)2)
    """
    if not coeff.rep:
        yield (), Add
        return

    sym = _collision_margin(coeff)
    if sym is None:
        return
    state = match(coeff, sym)
    if state is not None:
        yield state, Add

    margin = coeff.from_poly(sym).rep
    ring = coeff.ring
    a, b, c, d = ring.gens
    first, second = (a-b)**2, (c-d)**2
    q = _quadratic_axis_multiplier(ring).mul_ground(3).quo_ground(4)

    @lru_cache(maxsize=None)
    def kernel(k, power):
        return _axis22_difference(first, second, q, k, power)

    for layers in _axis22_layer_splits(coeff, margin, coeff.total_degree() - 4):
        weights = tuple(
            (k, ring.from_dict({(i, j, 0, 0): v for (i, j), v in w.items()}).quo_ground(16))
            for k, w in enumerate(layers, 1) if w
        )
        for powers in _axis22_quadratic_choices(coeff, margin, layers):
            weight = sum((w*kernel(k, power) for (k, w), power in zip(weights, powers)), ring.zero)
            block = _sym_sum_rep(coeff, first*second*weight)
            remaining = coeff.from_rep(coeff.rep - block)
            state = ()
            if remaining.rep:
                collision = _collision_margin(remaining)
                if collision is None:
                    continue
                state = match(remaining, collision)
            if state is not None:
                yield state, partial(_axis22_layer_proof, coeff, weights, powers)


def _axis22_layer_proof(coeff: "Coeff", weights, powers) -> "Expr":
    """Build the correction with the selected quadratic power at each layer."""
    a, b, c, d = coeff.gens
    first, second = (a-b)**2, (c-d)**2
    sy = coeff.symmetric_sum
    q = sy(first)/16 if any(powers) else 1
    return Add(*(
        q**power * sy(weight.as_expr().together()*first*second*_balanced_difference(first, second, k-power))
        for (k, weight), power in zip(weights, powers)
    ))


def _axis22_quadratic_choices(coeff: "Coeff", margin: "PolyElement", layers: List["PolyElement"]):
    """Yield the quadratic powers for the nonzero layers, in layer order.

    The input `margin` is the restriction to `(x,y,1,1)` divided by
    `((x-1)*(y-1))**2`. The entry `layers[k-1]` is the coefficient
    weight of `(x-z)**(2*k)` on axis22.

    Let `M=(A+B)/2`, `V=A*B` and `C=q-M`. A unit increase in the
    quadratic power replaces `K_r` by `q*K_(r-1)`. The difference is
    `V**j*C` for `r=2*j+1` and `V**(j-1)*((A-B)**2/4+M*C)` for
    `r=2*j`. Both are nonnegative and zero on axis22.

    With rational coefficients, evaluate the normalized face remainder
    at nonnegative points, where `C=(x-y)**2/4` for the contributing
    pairings on `(x,y,1,1)`. Cut each layer's chain at the first power
    that exceeds the margin left by the balanced lift at any point.
    The combined usage also has to fit at each point. Rank by the largest
    used fraction of that margin. Try every choice if the product of the
    clipped chains has at most 16 elements. For a larger product, try
    single-layer changes and then increase the combined powers in rounds.
    """
    weights = [(k, w) for k, w in enumerate(layers, 1) if w]
    usage: List[List[List[Any]]] = [[[] for _ in range(k+1)] for k, _ in weights]
    budget: List[Any] = []
    zero = coeff.domain.zero
    if coeff.is_rational:
        points = tuple(map(coeff.domain.convert, range(4)))
        for x, y in combinations_with_replacement(points, 2):
            first, second = (x-1)**2, (y-1)**2
            q = (first+second)/2 + (x-y)**2/4
            available = margin.evaluate(list(zip(margin.ring.gens, (x, y))))
            projections = []
            for k, weight in weights:
                projection = sum((v*(x**i+y**i) for (i, _), v in weight.items()), zero)/2
                balanced = _balanced_difference(first, second, k)
                projections.append((projection, balanced))
                available -= projection*balanced
            if available < 0:
                return
            budget.append(available)
            for (k, _), (projection, balanced), costs in zip(weights, projections, usage):
                for power, values in enumerate(costs):
                    extra = projection*(_axis22_difference(first, second, q, k, power)-balanced)
                    if extra > available:
                        del costs[power:]
                        break
                    values.append(extra)

    def score(powers):
        ratio = zero
        totals = map(sum, zip(*(costs[m] for costs, m in zip(usage, powers))))
        for used, available in zip(totals, budget):
            if used > available:
                return None
            if available:
                ratio = max(ratio, used/available)
        return ratio

    counts = [len(costs) for costs in usage]
    size = 1
    for count in counts:
        size *= count
    if size <= 16:
        choices = []
        for powers in product(*(range(count) for count in counts)):
            cost = score(powers)
            if cost is not None:
                choices.append((cost, sum(powers), powers))
        for _, _, powers in sorted(choices):
            yield powers
        return

    base = (0,)*len(counts)
    yield base
    singles, first_steps = [], []
    for i, count in enumerate(counts):
        for power in range(1, count):
            powers = base[:i] + (power,) + base[i+1:]
            # Each single-layer choice already fits the sampled budget.
            cost = score(powers)
            singles.append((cost, power, powers))
            if power == 1:
                first_steps.append((cost, i))
    for _, _, powers in sorted(singles):
        yield powers

    if len(first_steps) < 2:
        return
    order = [i for _, i in sorted(first_steps)]
    combined = list(base)
    used_layers = 0
    for power in range(1, max(counts)):
        for i in order:
            if power >= counts[i] or combined[i] != power-1:
                continue
            combined[i] = power
            if score(combined) is None:
                # Later increases only use more budget.
                combined[i] -= 1
                continue
            used_layers += power == 1
            if used_layers > 1:
                yield tuple(combined)


def _axis22_layer_splits(coeff: "Coeff", margin: "PolyElement", degree: int):
    """Find layers of `T(x,z) = S(x,x,z)` for `margin = S(x,y,1)`.

    The homogeneous form `S` has the given `degree`. Find nonnegative
    coefficient weights `[P_1, P_2, ...]` such that
    `T - sum(P_k*(x-z)**(2*k), k >= 1)` has nonnegative coefficients.

    Try the recursively centered split and a split capped at the same
    power, with the minimum feasible weight at that power. Use a cap of
    one if centering produces no higher layer or cannot be certified.
    For rational coefficients, compare their lifted face211 quotients and
    also try the best convex blend of the two in that comparison.
    """
    if degree < 2:
        return
    trace = _axis22_trace(margin, degree)
    if not trace:
        return
    centered = _symmetric_binary_squares(coeff, trace, split=True)
    max_power = max(1, len(centered or ()) - 1)
    bounded = _symmetric_binary_squares(coeff, trace, max_power=max_power)
    splits = [bounded] if bounded is not None else []
    if centered is not None and centered != bounded:
        splits.append(centered)

    if len(splits) == 2 and coeff.is_rational:
        left, right = splits
        lhs = _axis22_layer_quotient(margin, left)
        rhs = _axis22_layer_quotient(margin, right)
        if lhs is not None and rhs is not None:
            scale = _min_negative_coeff_blend(lhs, rhs)
            if 0 < scale < 1:
                pairs = zip_longest(left[1:], right[1:], fillvalue=trace.ring.zero)
                yield [u.mul_ground(1-scale) + v.mul_ground(scale) for u, v in pairs]
            zero = coeff.domain.zero
            left_cost = sum((-v for v in lhs.values() if v < 0), zero)
            right_cost = sum((-v for v in rhs.values() if v < 0), zero)
            if right_cost < left_cost:
                splits.reverse()

    for layers in splits:
        if len(layers) > 1:
            yield layers[1:]


def _axis22_layer_quotient(margin: "PolyElement", layers: List["PolyElement"]) -> Optional["PolyElement"]:
    """Subtract the normalized face211 projection of symmetric binary layers.

    On `(x,y,z,z)`, the contributing pairings are `(x,z)|(y,z)`.
    With `z=1`, a symmetric layer `P_k` projects to
    `(P_k(x,1)+P_k(y,1))*K_k((x-1)**2,(y-1)**2)/2`, where `K_k`
    is the balanced difference product. Divide the residual by
    `(x-y)**2` and return `None` if the division is inexact.
    """
    ring = margin.ring
    x, y = ring.gens
    first, second = (x-1)**2, (y-1)**2
    projection = ring.zero
    for k, weight in enumerate(layers):
        px = ring.from_dict({(i, 0): v for (i, _), v in weight.items()})
        py = ring.from_dict({(0, i): v for (i, _), v in weight.items()})
        projection += (px+py).quo_ground(2)*_balanced_difference(first, second, k)
    return _axis22_quotient(margin, projection)


# Symmetric forms vanishing on (a,1,1,1)


def _match_axis22_disc22(coeff: "Coeff", sym: Poly):
    """
    Match axis22 of a symmetric quaternary form `F` vanishing on axis31.

    The supplied `sym` is the exact quotient `F(1,1,c,d)/((c-1)*(d-1))**2`.

    Match axis22 at the original degree with a modular D4 lift. The
    lifted block is represented modulo the squared Vandermonde as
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

    Return the axis22-zero remainder at scale 16, the face211 quotient,
    the degree of the D4 weight, and its axis22 part. The face211 stage
    certifies the sum of the two D4 weights.

    Examples
    --------
    :: sym = "sym"

    => s(1/4a4b4-a4b3c+1/2a4b2c2+a3b3cd-a3b2c2d+1/4a2b2c2d2)

    => s(a2b3(a-b)2(c-d)2)

    => s(b2d(a-b)4(c-d)2)

    => s(a6b4c2+a6b4cd-a6b3c3-a6b2c2d2+a5b5c2+a5b5cd-4a5b4c2d-2a5b3c3d+2a5b3c2d2-a4b4c4+2a4b4c3d+a4b4c2d2-a4b3c3d2+a3b3c3d3)
    """
    degree = coeff.total_degree() - 4
    match = _match_axis22_d4(coeff, sym, degree)
    if match is None:
        return None
    ring = coeff.ring
    a, b, c, d = ring.gens
    modular_weight, quotient = match
    weight = _disc22_weight(modular_weight)
    block = _sym_sum_rep(coeff, weight*((a-b)*(c-d))**2)
    return coeff.from_rep(16*coeff.rep - block), quotient, degree, weight


def _match_axis22_d4(coeff: "Coeff", sym: Poly, degree: int):
    """Return the modular D4 weight and the quotient left for face211."""
    a, b, _, _ = coeff.ring.gens
    u, v, _, _ = coeff.gens
    lifted = _lift_axis22_to_D4(sym, (u, v), degree)
    weight = coeff.from_poly(lifted, coeff.gens).rep
    projection = weight.evaluate([(a, coeff.domain.one), (b, coeff.domain.one)])
    quotient = _axis22_quotient(coeff.from_poly(sym).rep, projection)
    if quotient is None:
        return None
    return weight, quotient


def _disc22_weight(dih: "PolyElement") -> "PolyElement":
    """Replace a D4 weight on the cross product by a weight on the pair square."""
    ring = dih.ring
    dih_c = ring.from_dict({(r, n, m, s): v for (m, n, r, s), v in dih.items()})
    dih_d = ring.from_dict({(s, n, r, m): v for (m, n, r, s), v in dih.items()})
    return dih_c + dih_d - dih


def _match_face211_disc22(coeff: "Coeff", quotient: "PolyElement", degree: int, axis22_weight: "PolyElement"):
    """Complete a disc22 lift on face211 and certify the combined D4 weight."""
    ring = coeff.ring
    face_weight = _disc22_weight(_lift_face211_to_D4(quotient, ring, degree))
    dih = axis22_weight + face_weight

    # A negative boundary value rules out this weight before D4 factorization.
    for point in ((0, 1, 1, 1), (0, 2, 1, 1), (0, 1, 2, 2)):
        value = dih.evaluate(list(zip(ring.gens, point)))
        if coeff.to_sympy(value).is_negative:
            return None

    # Check the lower-degree remainder before factoring the D4 weight.
    u, v, z, t = ring.gens
    face_block = _sym_sum_rep(coeff, face_weight*((u-v)*(z-t))**2)
    remainder = _prove_discriminant_remainder(coeff.from_rep(coeff.rep - face_block))
    if remainder is None:
        return None

    from .solver import _structural_sos_4vars_dihedral
    dih_sol = _structural_sos_4vars_dihedral(coeff.from_rep(dih).as_poly())
    if dih_sol is None:
        return None

    SymmetricSum = coeff.symmetric_sum
    a, b, c, d = coeff.gens
    main = Add(*(SymmetricSum(term*(a-b)**2*(c-d)**2) for term in Add.make_args(dih_sol)))
    return (main + remainder)/16


def _match_axis22_lifted(coeff: "Coeff", sym: Poly, balanced: bool):
    """Match axis22 of a symmetric quaternary form `H*F` with `F` zero on axis31.

    The supplied `sym` is `F(1,1,c,d)/((c-1)*(d-1))**2`.
    Its homogenization is `S(x,y,z) = F(x,y,z,z)/((x-z)*(y-z))**2`.

    With `balanced=True`, lift the even difference layers of `S(x,x,z)`
    to a D4 weight. Otherwise use the modular D4 lift directly. With
    `J = (a-c)*(b-c)*(a-d)*(b-d)` and `H = Sym((a-b)**2*(c-d)**2)`,
    subtract `2*Sym(J**2*weight)` from `H*F`. Return this axis22-zero
    remainder, the remaining face211 quotient, the degree of the D4
    weight, and the weight with its optional balanced layers.
    """
    ring = coeff.ring
    a, b, c, d = ring.gens
    degree = coeff.total_degree() - 4
    if balanced:
        margin = coeff.from_poly(sym).rep
        match = _balanced_axis22_weight(coeff, _axis22_trace(margin, degree))
        if match is None:
            return None
        weight, layers = match
        projection = weight.evaluate([(a, coeff.domain.one), (b, coeff.domain.one)])
        quotient = _axis22_quotient(margin, projection)
        if quotient is None:
            return None
    else:
        modular = _match_axis22_d4(coeff, sym, degree)
        if modular is None:
            return None
        weight, quotient = modular
        layers = None

    cross = ((a-c)*(b-c)*(a-d)*(b-d))**2
    multiplier = _sym_sum_rep(coeff, ((a-b)*(c-d))**2)
    remainder = coeff.rep*multiplier - 2*_sym_sum_rep(coeff, cross*weight)
    return coeff.from_rep(remainder), quotient, degree, weight, layers


def _match_face211_lifted(coeff: "Coeff", quotient: "PolyElement", degree: int, weight: "PolyElement", layers):
    """Complete a quartic lift by filling the face211 quotient and proving the remainder."""
    if not _nonnegative_coeffs(coeff, quotient.values()):
        return None
    u, v, z, t = coeff.gens
    if layers is None:
        from .solver import _structural_sos_4vars_dihedral
        dih_sol = _structural_sos_4vars_dihedral(coeff.from_rep(weight))
        if dih_sol is None:
            return None
        dih_terms = list(Add.make_args(dih_sol))
    else:
        dih_terms = [w.as_expr().together()*((u+v-z-t)/2)**(2*i) for i, w in enumerate(layers) if w]

    ring = coeff.ring
    a, b, c, d = ring.gens
    alt = _lift_binary_face(quotient.items(), ring, degree-2, swap_pairs=True)
    cross = ((a-c)*(b-c)*(a-d)*(b-d))**2
    face_block = 4*_sym_sum_rep(coeff, cross*(c-d)**2*alt)
    remainder = _prove_discriminant_remainder(
        coeff.from_rep(coeff.rep-face_block), coefficients_only=layers is not None
    )
    if remainder is None:
        return None

    sy = coeff.symmetric_sum
    cross_expr = ((u-z)*(v-z)*(u-t)*(v-t))**2
    main_expr = 2*Add(*(sy(cross_expr*term) for term in dih_terms))
    main_expr += 4*sy(cross_expr*(z-t)**2*alt.as_expr().together())
    return (main_expr + remainder)/sy((u-v)**2*(z-t)**2)


def _balanced_axis22_weight(coeff: "Coeff", trace: "PolyElement"):
    """Lift a symmetric binary trace to a D4 weight on `(x,x,z,z)`.

    Split each binary square layer between the two variable pairs.
    Return the lifted polynomial and its weights in increasing powers of
    the squared difference of pair averages.
    """
    binary = _symmetric_binary_squares(coeff, trace)
    if binary is None:
        return None
    ring = coeff.ring
    a, b, c, d = ring.gens
    difference = ((a+b-c-d).quo_ground(2))**2
    layers = [
        sum(((_balanced_power(a,b,i)*_balanced_power(c,d,j)).mul_ground(value)
             for (i,j), value in weight.items()), ring.zero)
        for weight in binary
    ]
    return sum((w*difference**i for i, w in enumerate(layers) if w), ring.zero), layers


def _match_axis22_disc3(coeff: "Coeff", sym: Poly):
    """Match axis22 of a symmetric quaternary form `F` vanishing on axis31.

    The supplied `sym` is `F(1,1,c,d)/((c-1)*(d-1))**2`. Subtract
    an axis22 correction at the degree of `F`. Return the axis22-zero
    remainder, its face211 quotient with any common monomial factored
    out, the quotient's degree, the common monomial and the axis22 proof
    without that monomial.

    Let `S(x,y,z) = F(x,y,z,z)/((x-z)*(y-z))**2` and `T(x,z) = S(x,x,z)`.
    With `Y = ((a-b)*(c-d))**2`, the restriction of `Sym(Y*T(a,b))/16`,
    divided by the same factors, is `(T(x,z)+T(y,z))/2`. Subtracting this
    leaves a multiple of `(x-y)**2`. The weight must admit a decomposition
    in even powers of `x-z` with nonnegative coefficient weights.
    When `F(a,a,1,1)=0` identically, `T=0` and the correction is zero.

    Examples
    --------
    :: sym = "sym"

    => s(a2b2(a-b)4(c-d)2+d3(a+b+c)(a-b)2(a-c)2(b-c)2)
    """
    margin = coeff.from_poly(sym).rep
    ring = margin.ring
    degree = coeff.total_degree() - 4
    if not margin:
        return coeff, margin, degree-2, coeff.ring.one, Add()

    # Keep common powers spread across all four variables in the lift.
    common = min(min(i, j, (degree - i - j)//2) for i, j in margin)
    if common:
        margin = ring.from_dict({(i - common, j - common): v for (i, j), v in margin.items()})
        degree -= 4*common

    trace = _axis22_trace(margin, degree)
    layers = _symmetric_binary_squares(coeff, trace)
    if layers is None:
        return None
    projection = (ring.from_dict({(i, 0): v for (i,j), v in trace.items()})
                  + ring.from_dict({(0, i): v for (i,j), v in trace.items()})).quo_ground(2)
    quotient = _axis22_quotient(margin, projection)
    if quotient is None:
        return None
    ring4 = coeff.ring
    a, b, c, d = ring4.gens
    common_weight = (a*b*c*d)**common
    weight = ring4.from_dict({(i, j, 0, 0): v for (i, j), v in trace.items()}).quo_ground(16)
    axis22_block = _sym_sum_rep(coeff, common_weight*weight*((a-b)*(c-d))**2)
    remaining = coeff.from_rep(coeff.rep - axis22_block)
    a, b, c, d = coeff.gens
    replace = dict(zip(sym.gens, (a, b)))
    axis22_proof = Add(*(
        coeff.symmetric_sum(weight.as_expr().xreplace(replace)*(a-b)**(2*i+2)*(c-d)**2)
        for i, weight in enumerate(layers) if weight
    )) / 16
    return remaining, quotient, degree-2, common_weight, axis22_proof


def _match_face211_disc3(
    coeff: "Coeff", quotient: "PolyElement", degree: int, common_weight: "PolyElement", axis22_proof: "Expr"
):
    """Fill face211 of an axis22-zero form using the three-variable discriminant."""
    triple_weight = _face211_disc3_weight(coeff, quotient, degree)
    if triple_weight is None:
        return None
    a, b, c, d = coeff.ring.gens
    triple_diff = (a-b)*(a-c)*(b-c)
    triple_block = _sym_sum_rep(coeff, common_weight*triple_weight*triple_diff**2)
    remainder = _prove_discriminant_remainder(
        coeff.from_rep(coeff.rep - triple_block)
    )
    if remainder is None:
        return None

    a, b, c, d = coeff.gens
    scale, triple_weight = triple_weight.primitive()
    triple_sol = coeff.to_sympy(scale) * coeff.symmetric_sum(
        triple_weight.as_expr().together()*(a-b)**2*(a-c)**2*(b-c)**2
    )
    return remainder + common_weight.as_expr()*Add(axis22_proof, triple_sol)


def _face211_disc3_weight(coeff: "Coeff", quotient: "PolyElement", degree: int) -> Optional["PolyElement"]:
    """Lift a binary quotient to a three-variable symmetric weight times a power.

    Homogenize the quotient to `degree` using a third variable `z`.
    If it has the form `z**k*W(x,y,z)` for a nonnegative integer `k`
    and a symmetric `W` with nonnegative coefficients, return
    `d**k*W(a,b,c)/12` for use with the three-variable discriminant.
    """
    if not quotient:
        return coeff.ring.zero
    if not _nonnegative_coeffs(coeff, quotient.values()):
        return None
    # A symmetric W has the same minimum exponent in x, y and z.
    power = min(degree-i-j for i, j in quotient) - min(i for i, _ in quotient)
    if power < 0:
        return None
    weights = {(i, j, degree-i-j-power, power): v for (i, j), v in quotient.items()}
    if any(weights.get((k, j, i, s)) != v for (i, j, k, s), v in weights.items()):
        return None
    return coeff.ring.from_dict(weights).quo_ground(12)


def _prove_discriminant_remainder(coeff: "Coeff", *, coefficients_only=False) -> Optional["Expr"]:
    """Certify a symmetric quaternary form divisible by the Vandermonde square.

    Divide the form by the product of the six squared differences and
    prove the quotient. Try the quaternary solver for degree at most six,
    then test for nonnegative coefficients. With `coefficients_only=True`,
    use only the coefficient test. Restore the factored Vandermonde square
    in the returned proof. Return `None` if division or proof fails.
    """
    if not coeff.rep:
        return Add()

    ring = coeff.ring
    discriminant = ring.one
    for u, v in combinations(ring.gens, 2):
        discriminant *= (u-v)**2
    quotient, rem = coeff.rep.div(discriminant)
    if rem:
        return None

    coeff = coeff.from_rep(quotient)
    solution = None
    if not coefficients_only and coeff.total_degree() <= 6:
        from .solver import _structural_sos_4vars_symmetric
        solution = _structural_sos_4vars_symmetric(coeff, real=True)
    if solution is None:
        if not _nonnegative_coeffs(coeff, quotient.values()):
            return None
        scale, weight = poly_reduce_by_symmetry(coeff.as_poly(), "sym").primitive()
        solution = scale * coeff.symmetric_sum(weight.as_expr())
    return solution * Mul(*((u-v)**2 for u, v in combinations(coeff.gens, 2)))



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
