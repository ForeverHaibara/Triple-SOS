from typing import TYPE_CHECKING, List

from sympy import QQ, Add, Expr, Float, Integer, Rational, Symbol, sqrt
from sympy.polys.matrices.domainmatrix import DomainMatrix
from sympy.polys.rootisolation import dup_isolate_real_roots_list

from .cubic import structsos_cubic
from .quintic_symmetric import structsos_quintic_symmetric
from .utils import align_cyclic_group
from ..utils import congruence_solve, quadratic_weighting, rationalize_func, sum_y_exprs
from ....sdp import congruence
from ....utils.polytools import dup_count_real_roots, poly_lift
from ....utils.roots import nroots, rationalize, rationalize_bound


if TYPE_CHECKING:
    from sympy.polys.rings import PolyElement

    from ....utils.expressions import Coeff


def structsos_quintic(coeff, real = True):
    """
    Solve quintic inequalities.
    """

    # first try symmetric solution
    if coeff((4,1,0)) == coeff((1,4,0)) and coeff((3,2,0)) == coeff((2,3,0)):
        return structsos_quintic_symmetric(coeff)

    if coeff((5,0,0)) == 0:
        return _structsos_quintic_hexagon(coeff)
    return _structsos_quintic_full(coeff)


def _solve_sa2minusab_mul_cubic(coeff: 'Coeff', x, y, mul = 1):
    """
    Solve `mul * s(a^2-ab)s(a^3 + xa^2b + yab^2 - (x+y+1)abc) >= 0`.

    Theorem:
    If and only if `p,q >= 0` or `p^2q^2 + 18pq - 4p^3 - 4q^3 - 27 <= 0`, the inequality
    `f(a,b,c) = s(a^3 + p*a^2*b + q*a*b^2 - (p+q+1)*a*b*c) >= 0` is true for all `a,b,c >= 0`.

    The curve `-4*x**3 + x**2*y**2 + 18*x*y - 4*y**3 - 27 = 0` can be parametrized by
    ```
    x = -(2*t**3 - 1)/t**2
    y = (t**3 - 2)/t
    ```

    Using the parametrization, `f_t(t,1,0) = 0`. And we have the solution that
    `s(a^2-ab)*f_t(a,b,c) = 1/t^2 * s(a(ta-(t-1)b-c)^2(tb-(t-1)c-a)^2) >= 0`.

    When `(x, y)` is not on the curve, it would be a linear combination of two points on the curve.
    """
    a, b, c = coeff.gens
    CyclicSum = coeff.cyclic_sum
    if x >= 0 and y >= 0:
        cubic_poly = coeff.from_dict({(3,0,0): 1, (2,1,0): x, (1,2,0): y, (1,1,1): -3*(x+y+1)})
        return Rational(1,2) * mul * CyclicSum((a-b)**2) * structsos_cubic(cubic_poly)

    def _solve_t(t):
        return (1/t**2) * CyclicSum(a*(t*a - (t-1)*b - c)**2*(t*b - (t-1)*c - a)**2)

    # find t such that (x,y) >= (-(2*t**3 - 1)/t**2, (t**3 - 2)/t)  (t > 0)
    eq1t = coeff.from_list([2, x, 0, -1], (a,)).as_poly()
    eq2t = coeff.from_list([-1, 0, y, 2], (a,)).as_poly()
    # first check whether there exists multiplicative roots
    eqgcd = eq1t.gcd(eq2t)
    if eqgcd.degree() == 1 and eqgcd.coeff_monomial((0,)) != 0:
        t_ = - eqgcd.coeff_monomial((0,)) / eqgcd.coeff_monomial((1,))
        return mul * _solve_t(t_)

    def _check_valid(t):
        return t > 0 and eq2t(t) >= 0

    t = rationalize_func(eq1t, _check_valid, direction = 1)
    if t is None:
        return None
    p1 = mul * _solve_t(t)
    x1 = x + (2*t**3 - 1)/t**2
    y1 = y - (t**3 - 2)/t
    p2 = (mul*x1) * (a - c)**2 + (mul*y1) * (a - b)**2
    return p1 + CyclicSum(a * p2 * (b - c)**2)



#########################################################
#
#                     Quintic Full
#
#########################################################

def _structsos_quintic_full(coeff: 'Coeff'):
    """
    Try the cubic times d decomposition first, then use the zeros of the
    centered quintic to construct a Gram representation (see _QuinticFull).

    Examples
    --------
    => s(a5+a4b-3a3b2-9a3bc+4a3c2+6a2b2c)

    => s(a5-3a4b+3a3b2-6a3bc+3a3c2+2a2b2c)

    => s(2a5-5a4b+a4c+5a3b2-19a3bc+6a3c2+10a2b2c)

    => s(a2(a-b)(a2+2b2-2ac+2c2))-5/4abcs(a2-ab)

    => s(31a5-58a4b-8a4c+35a3c2)

    => s(a2(a-b)(a2-3bc))

    => s(10a5-19a4b+4a3b2+5a2b2c)

    => s(38a5-73a4b+16a3b2+19a2b2c)

    => s(a2(a-b)(a2+ab-5bc))

    => s(a2(a-b)(a2+b2-3ac+3c2))-1/3abcs(a2-ab)

    => s((a+b-c*4/5)(a2-b2+0(ab-ac)+(bc-ab))2)

    => s(2a5-5a4b-7a4c+5a3b2+14a3bc+6a3c2-15a2b2c)

    => s((23a-5b-c)(a-b)2(a+b-3c)2)

    => s(36a5-39a4b-164a4c-122a3b2+311a3bc+253a3c2-275a2b2c)

    => s((a-2b)2(2a2-2ab+b2)(2a+b)-4a5+a3bc+25abc(a2-ab))

    => s(53361a5-354459a4b-107547a4c+678010a3b2+1034825a3bc-254726a3c2-1049464a2b2c)

    => s(144400a5-261516a4b-1447320a4c-1613008a3b2+5235581a3bc+3966569a3c2-6024706a2b2c)

    => s(34105600a5-71885436a4b-328258080a4c-328208596a3b2+1188005225a3bc+862751801a3c2-1356510514a2b2c)

    => s(13660416a5-74323095a4b-26634720a4c+120979510a3b2+194638463a3bc-42269615a3c2-186050959a2b2c)

    => s((23a-5b-c)(a-b)2(a+b-3c)2)+sqrt(2)s(c(a2-b2-3ac+3bc)2)

    => s((a-2b)2(2a2-2ab+b2)(2a+b)-4a5+a3bc+25abc(a2-ab))+sqrt(2)abcs(a2-ab)/100
    """

    if coeff.domain.is_RR:
        return None
    if coeff((5,0,0)) <= 0:
        return None
    bias = coeff.poly111()/3
    if bias < 0:
        return None

    solution = _solve_trivial_quintic_full(coeff)
    if solution is not None:
        return solution
    if not (coeff.is_rational or coeff.domain.is_AlgebraicField):
        return None

    if bias:
        coeff = coeff - coeff.from_dict(dict.fromkeys([(2,2,1), (1,2,2), (2,1,2)], bias))
    solution = _QuinticFull(coeff).solve()
    if solution is not None and bias:
        a, b, c = coeff.gens
        solution += bias*coeff.cyclic_sum(a**2*b**2*c)
    return solution


def _solve_trivial_quintic_full(coeff: 'Coeff'):
    """
    Try subtracting s(a^2-ab)s(a^3 + xa^2b + yab^2 - (x+y+1)abc)
    where x, y are to be determined, so that the remaining polynomial
    falls into the hexagon case with equal coefficients of a^4b and ab^4.

    To ensure coeff((4,1,0)) == coeff((1,4,0)) = t for the remaining poly,
    we can assume x = x0 - t, y = y0 - t.
    Then the remaining coefficients of coeff((3,2,0)) and coeff((2,3,0)) do not
    depend on the choice of t.

    In most ideal case, the remaining poly should have discriminant == 0,
    and we can solve for the exact minimum t that ensures the remaining polynomial
    nonnegative.
    See more details at _structsos_quintic_hexagon.
    """
    coeff500 = coeff((5,0,0))
    x0, y0 = coeff((4,1,0)) / coeff500 + 1, coeff((1,4,0)) / coeff500 + 1

    # the remaining coefficient of a^3b^2 and a^2b^3 are given by ... (not depend on t)
    p, q = coeff((3,2,0)) / coeff500 - (1-x0+y0), coeff((2,3,0)) / coeff500 - (1-y0+x0)

    z0 = coeff((3,1,1)) / coeff500 + (4+4*(x0+y0))

    if p >= 0 and q >= 0 and (4*p*q >= z0**2 or z0 >= 0):
        t0 = 0
    else:
        # Plug in the discriminant, the discriminant is linear of t,
        # so we can solve the exact minimum t that makes the remaining poly nonnegative.
        denom = (2*p + 2*q + z0)*(4*p**2 - 4*p*q - 2*p*z0 + 4*q**2 - 2*q*z0 + z0**2)
        if denom <= 0 or 4*p*q - z0**2 == 0:
            t0 = None
        else:
            t0 = (-4*p*q + z0**2)**2/(8*denom)

    if t0 is None:
        return

    x_, y_ = x0 - t0, y0 - t0
    if (x_ >= 0 and y_ >= 0) or (-4*x_**3 + x_**2*y_**2 + 18*x_*y_ - 4*y_**3 - 27) <= 0:
        p1 = _solve_sa2minusab_mul_cubic(coeff, x_, y_, mul = coeff500)
        if p1 is None:
            return None

        hexagon_coeffs = {
            (4,1,0): t0,
            (3,2,0): p,
            (2,3,0): q,
            (1,4,0): t0,
            (3,1,1): z0 - 8*t0,
            (2,2,1): -(-6*t0+p+q+z0) + coeff.poly111() / 3 / coeff500
        }
        p2 = _structsos_quintic_hexagon(coeff.from_dict(hexagon_coeffs))

        if p2 is not None:
            return p1 + coeff500 * p2
    return None


class _QuinticFull:
    """
    Solve a centered cyclic quintic F with positive leading coefficient.

    First try `F = sum a*V^2 + lambda*abc*sum (a-b)^2`. Prefer a basis
    that leaves an equal-border hexagon after completing one square in a^2.
    If the unrestricted quadratic basis also fails, lift to
    ```
        (d + beta*sum ab)*F = sum a*W^2 + abc*sum T^2,
    ```
    where `d = sum (a^2-ab)`, V,T are quadratics and W is cubic. Each
    cyclic sum may contain several squares. Use the zeros of F to reduce
    the bases before matching coefficients. Match coefficients and verify
    positive semidefiniteness in the original exact field.
    """
    def __init__(self, coeff: 'Coeff'):
        self.coeff = coeff
        self.K = coeff.domain
        self.f = coeff.rep.monic()
        self.uv = None
        self.divisor = None

    def _samples(self, poly):
        """One field element in each open sign interval, possibly with extras."""
        # The norm over QQ may add conjugate roots, which only split intervals.
        lifted = poly_lift(self.coeff.from_rep(poly).as_poly())
        boxes = [box for box, _ in dup_isolate_real_roots_list(
                    [lifted.rep.to_list()], QQ, strict=True)]
        if not boxes:
            yield self.K.zero
            return
        yield self.K.convert(boxes[0][0]-1)
        for left, right in zip(boxes, boxes[1:]):
            yield self.K.convert((left[1]+right[0])/2)
        yield self.K.convert(boxes[-1][1]+1)

    def _analyze(self):
        """
        Write `s = a+b+c`, x = sum(a^2*c-abc)/(s*d),`, y = sum(a^2*b-abc)/(s*d)`.
        Their closed image is `x,y >= 0`, `xy >= x^3+y^3`. Equivalently,
        `[[x,0,y],[0,y,x],[y,x,1]]` is PSD, so every line cuts an interval.
        For `Q = x^2-xy+y^2`, `L = U*x+V*y`, the normalized quintic satisfies
        ```
            F/(s^3*d) = 1 + (q-2)*x + (p-2)*y + (M+L)*Q - L*(x+y)/3.
        ```
        Thus on `L=t` this is a quadratic `A*w^2+B*w+C`. Once the boundary
        has been checked, a negative minimum requires `E=4*A*C-B^2 < 0`
        and an interior vertex. On each component of `E < 0` the vertex
        cannot cross the boundary, nor escape to infinity inside the
        compact region. One sample per component suffices.
        """
        K, f = self.K, self.f
        border = f.evaluate(2, K.zero).evaluate(1, K.one)
        self.divisor = border.ring.one
        # At a positive root of multiplicity 2e, W(t,1,0) and W(1,0,t)
        # must both vanish to order >= e. The same holds for V.
        for part, mult in border.sqf_list()[1]:
            if not dup_count_real_roots(part.to_dense(), K, K.zero, None):
                continue
            if mult % 2:
                return False
            for factor, _ in part.factor_list()[1]:
                if dup_count_real_roots(factor.to_dense(), K, K.zero, None):
                    self.divisor *= factor**(mult//2)

        p, q, g, h, z = [f.get(m, K.zero) for m in
            [(4,1,0), (1,4,0), (3,2,0), (2,3,0), (3,1,1)]]
        U = g - 2*h - 2 - p + 2*q - z
        V = h - 2*g - 2 + 2*p - q - z
        M = h + 5 - p - 2*q + U/3
        t = border.ring.gens[0]
        L = t if U or V else border.ring.zero
        if not U and not V:
            U = K.one  # already quadratic, use x=t
        swap = not U
        if swap:
            U, V, p, q = V, U, q, p

        # Substitute (x,y) = ((t-V*w)/U, w), clearing U^2.
        A = (M + L)*(U**2 + U*V + V**2)
        B = -(M + L)*t*(2*V + U) + (p - 2 - L/3)*U**2 - (q - 2 - L/3)*U*V
        C = (M + L)*t**2 + (q - 2 - L/3)*t*U + U**2
        E = 4*A*C - B**2
        if not E:
            return True

        def vertex(r):
            a = A.evaluate(0, r)
            if self.coeff.wrap(a) <= 0:
                return None
            y = -B.evaluate(0, r)/(2*a)
            x = (r - V*y)/U
            if all(self.coeff.wrap(v) > 0 for v in (x, y, x*y-x**3-y**3)):
                return (y, x) if swap else (x, y)

        for r in self._samples(E):
            if self.coeff.wrap(E.evaluate(0, r)) < 0 and vertex(r):
                return False

        # An isolated interior zero gives a repeated root of E. It lies in
        # K: otherwise the quartic is a positive multiple of an irreducible
        # quadratic squared, impossible since E <= 0 at the K-root of A.
        # When L=0, E is at most quadratic.
        for factor, _ in E.gcd(E.diff(0)).factor_list()[1]:
            if factor.degree() == 1:
                point = vertex(-factor.monic().get((0,), K.zero))
                if point:
                    x, y = point
                    Q = x**2 - x*y + y**2
                    self.uv = (x/Q - 1, y/Q - 1)
                    break
        return True

    def _bases(self, lift: bool, equal_border=False):
        """Return bases for (V, a-b) or (W, T), with the border zeros imposed."""
        a, b, c = self.coeff.ring.gens
        K = self.K
        if self.uv:
            u, v = self.uv
            U = a**2 - b**2 + (a*b-a*c)*u + (b*c-a*b)*v
            V = U.compose({a:b, b:c, c:a})
            basis = [U, V]
            if lift:
                basis = [p*x for p in basis for x in (a,b,c)]
            # sum U^2 = sum V^2 = -2 sum UV, since U+V+rot(V) = 0.
            rest = [U] if lift else []
        elif lift:
            basis = [a**i*b**j*c**(3-i-j) - a*b*c
                     for i in range(4) for j in range(4-i) if (i,j) != (1,1)]
            # Rotating the quadratics leaves the cyclic sum unchanged.
            # These three already generate the centered quartic SOS cone.
            rest = [a**2-b**2, a*b-a*c, b*c-a*b]
        elif equal_border:
            # After eliminating a^2, the coefficients of b^2 and c^2
            # are opposite. Their squares give equal a^4*b and a*b^4.
            basis = [a**2-b**2, b**2-c**2, a*b-b*c, a*c-b*c]
            rest = [a-b]
        else:
            basis = [a**2-b*c, b**2-b*c, c**2-b*c, a*b-b*c, a*c-b*c]
            rest = [a-b]

        mod = self.divisor
        if mod.degree() > 0:
            columns = []
            for p in basis:
                column = []
                for w in (p, p.compose({a:b, b:c, c:a})):
                    rem = w.evaluate(2, K.zero).evaluate(1, K.one).rem(mod)
                    column.extend(rem.get((i,), K.zero) for i in range(mod.degree()))
                columns.append(column)
            mat = DomainMatrix(columns, (len(basis), 2*mod.degree()), K)
            kernel = mat.transpose().nullspace().rep.to_list()
            basis = [sum(p.mul_ground(v) for p, v in zip(basis, row) if v) for row in kernel]
        return basis, rest

    def _solve(self, lift: bool, equal_border=False):
        """Match one coefficient per orbit, with the multiplier scale last."""
        a, b, c = self.coeff.ring.gens
        basis, rest = self._bases(lift, equal_border)
        if not basis:
            return None

        # Store one triangle of each Gram block, followed by scalar blocks
        # for beta (if lifted) and the normalization. The latter is fixed
        # to 1 after solving the homogeneous equations.
        columns, indices = [], []
        n = 0
        for factor, block in ((a, basis), (a*b*c, rest)):
            for i, p in enumerate(block):
                for j in range(i+1):
                    columns.append(factor*p*block[j])
                    indices.append((n+i, n+j))
            n += len(block)
        if lift:
            columns.extend([-self.f*a*b, -self.f*(a**2-a*b)])
        else:
            columns.append(-self.f/3)
        indices.extend((i,i) for i in range(n, n+1+int(lift)))

        degree = 7 if lift else 5
        rows = []
        for i in range(degree+1):
            for j in range(degree-i+1):
                k = degree-i-j
                orbit = [(i,j,k), (j,k,i), (k,i,j)]
                if orbit[0] == max(orbit):
                    rows.append([sum(p.get(m, self.K.zero) for m in orbit) for p in columns])

        # The four-dimensional basis is cheap and often needs more steps
        # for nearly tight inputs. Keep the unrestricted fallback bounded.
        limit = 40 if equal_border else (32 if lift else 10)
        for gram in self._grams(rows, indices, limit):
            if equal_border:
                if congruence(gram.to_Matrix()) is None:
                    continue
                solution = self._subtract_square(gram, basis)
                if solution is not None:
                    return solution
            solution = self._solution(gram, basis, rest, lift)
            if solution is not None:
                return solution

    def _subtract_square(self, gram: DomainMatrix, basis: List["PolyElement"]):
        """
        Complete the square in a^2. If e lists the a^2 coefficients of the
        basis, `e'Ge = [a^5]F = 1`, so the first square has kernel `e'G*basis`.
        Write it as `W = a^2-b^2 + x*(b^2-c^2) + r*(ab-bc) + s*(ac-bc)`.
        For `p=[a^4*b]F and q=[a*b^4]F`, the residual border coefficients
        `p-2r-x^2` and `q-2s-(x-1)^2` agree iff `x+r-s = (p-q+1)/2`.
        Round any two of x,r,s and recover the third exactly. Accept a
        simpler square only when the hexagon solver certifies the remainder.
        """
        K, coeff = self.K, self.coeff
        rows = gram.rep.to_list()
        e = [w.get((2,0,0), K.zero) for w in basis]
        W = sum(w.mul_ground(sum(v*u for v, u in zip(row, e))) for row, w in zip(rows, basis))
        m = coeff((5,0,0))
        a, b, c = coeff.gens

        if K.is_QQ and not self.divisor.degree():
            p, q, g, h, z = [self.f.get(i, K.zero) for i in
                [(4,1,0), (1,4,0), (3,2,0), (2,3,0), (3,1,1)]]
            offset = (p-q+1)/2
            x0 = -W.get((0,0,2), K.zero)
            r0, s0 = W.get((1,1,0), K.zero), W.get((1,0,1), K.zero)
            seen = set()
            for d in (*range(1, 25), 32, 64, 128, 256, 512, 1024):
                X, R, S = [self._round(v, d) for v in (x0, r0, s0)]
                for x, s in ((X, S), (X, R+X-offset), (S-R+offset, S)):
                    if (x, s) in seen:
                        continue
                    seen.add((x, s))
                    r = s + offset - x
                    t = p - 2*r - x**2
                    if t <= 0:
                        continue
                    # Coefficients of a^3*b^2, a^2*b^3 and a^3*b*c after
                    # subtraction. Use just the closed form for trial points.
                    P = (g - r**2 - 2*(x-1) + 2*x*s)/t
                    Q = (h - s**2 + 2*x - 2*(x-1)*r)/t
                    Z = (z - 2*r*s)/t
                    rest = _solve_quintic_hexagon_pqz(coeff, P, Q, Z, mul=m*t)
                    if rest is not None:
                        w = a**2-b**2 + x*(b**2-c**2) + r*(a*b-b*c) + s*(a*c-b*c)
                        return m*coeff.cyclic_sum(a*w.together()**2) + rest

        # Keep the actual Gram pivot for tight borders or if rounding failed.
        u, v, w = coeff.ring.gens
        term = u*W**2
        residual = self.f - term - term.compose({u:v, v:w, w:u}) - term.compose({u:w, v:u, w:v})
        rest = _structsos_quintic_hexagon(coeff.from_rep(residual))
        if rest is not None:
            return m*(coeff.cyclic_sum(a*W.as_expr().together()**2) + rest)

    def _grams(self, rows, indices, limit: int):
        """Eliminate dependent entries. Only the free coordinates need searching."""
        K = self.K
        n = indices[-1][0] + 1
        shape = (len(rows), len(indices))

        def matrix(entries, domain=K):
            data = [[domain.zero]*n for _ in range(n)]
            for (i,j), v in zip(indices, entries):
                data[i][j] = data[j][i] = v
            return DomainMatrix(data, (n,n), domain)

        equations = [[v if i == j else 2*v for (i,j), v in zip(indices, row)] for row in rows]
        reduced, pivots = DomainMatrix(equations, shape, K).rref()
        if len(indices)-1 in pivots:
            return
        free = [j for j in range(len(indices)-1) if j not in pivots]
        equations = reduced.rep.to_list()

        def complete(values):
            entries = [K.zero]*len(indices)
            entries[-1] = K.one
            for j, value in zip(free, values):
                entries[j] = value
            for i, row in zip(pivots, equations):
                entries[i] = -row[-1] - sum((row[j]*entries[j] for j in free), K.zero)
            return matrix(entries)

        if not free:
            yield complete([])
            return
        if len(free) == 1:
            # On a symmetric pencil the inertia is constant between rank
            # changes. Use the last nonzero characteristic coefficient to
            # include pencils with identically zero determinant.
            t = self.divisor.ring.gens[0]
            base = complete([K.zero])
            yield base
            direction = complete([K.one]) - base
            pencil = [[t*v + u for u, v in zip(r, s)] for r, s in
                      zip(base.rep.to_list(), direction.rep.to_list())]
            charpoly = DomainMatrix(pencil, (n,n), K[t.ring.symbols]).charpoly()
            boundary = next(p for p in reversed(charpoly) if p)
            if boundary.degree() > 0:
                # Singular solutions often give much shorter certificates.
                for factor, _ in boundary.factor_list()[1]:
                    if factor.degree() == 1:
                        yield complete([-factor.monic().get((0,), K.zero)])
                for r in self._samples(boundary):
                    yield complete([r])
            return

        # Project over QQ. For algebraic fields approximate the echelon
        # rows, preserving their pivots. Only the free entries are taken
        # from this search; complete() enforces the original equations.
        if K.is_QQ:
            independent = DomainMatrix(rows, shape, K).transpose().rref()[1]
            constraints = [matrix(rows[i]) for i in independent]
        else:
            def approximate(v):
                return QQ(int(round(K.to_sympy(v)*2**32)), 2**32)
            constraints = []
            for row in equations[:len(pivots)]:
                values = [v if i == j else v/2 for (i,j), v in zip(indices, row)]
                constraints.append(matrix(map(approximate, values), QQ))

        point = self._project(constraints, limit)
        if point is None:
            return
        data = point.rep.to_list()
        scale = data[-1][-1]
        values = [data[i][j]/scale for i,j in (indices[k] for k in free)]
        for bits in range(0, 25, 2):
            yield complete([K.convert(self._round(v, 2**bits)) for v in values])
        if K.is_QQ:
            yield complete(values)

    @staticmethod
    def _round(v, scale):
        # PythonMPQ has no __round__. Keep even very large entries exact.
        p, q = v.numerator, v.denominator
        return QQ((2*p*scale+q)//(2*q), scale)

    def _project(self, constraints, limit):
        """
        Search for a positive definite Y orthogonal to the constraint span.
        Maintain `Z > 0` in `I + span(A)`, `X = Z^-1`. Choose T in span(A) so
        `Y = X - X*T*X` satisfies the equations exactly. If Y is not PD,
        `B = sqrt(X)*T*sqrt(X)` is a projection of I with `tr(B) = ||B||^2`
        between 1 and n. Thus `Z + T/(2n)` is PD and increases `det(Z)`.
        Round the step in the span to control denominator growth. A strictly
        feasible Y bounds `det(Z)` since `tr(Z*Y) = tr(Y)`. Cap the search for
        singular or infeasible systems.
        """
        n, m = constraints[0].shape[0], len(constraints)

        def positive(M):
            decomp = congruence(M.to_Matrix())
            return decomp is not None and all(decomp[1])

        def flatten(M):
            return [v for row in M.rep.to_list() for v in row]

        def combine(A, weights):
            flat = (weights.transpose()*A).rep.to_list()[0]
            return DomainMatrix([flat[i:i+n] for i in range(0,n*n,n)], (n,n), QQ)

        A = DomainMatrix([flatten(M) for M in constraints], (m,n*n), QQ)
        Z = DomainMatrix.eye(n, QQ).to_dense()
        for _ in range(limit):
            X = Z.inv()
            R = DomainMatrix([flatten(X*M*X) for M in constraints], (m,n*n), QQ)
            rhs = A*DomainMatrix([flatten(X)], (1,n*n), QQ).transpose()
            weights = (A*R.transpose()).lu_solve(rhs)
            Y = X - combine(R, weights)
            if positive(Y):
                return Y

            target = Z.det()*(1+QQ(1,8*n))
            for scale in (256, 65536, 2**32):
                for step in (8, 4, 2, 1, QQ(1,2), QQ(1,2*n)):
                    rounded = weights.applyfunc(lambda v: self._round(v*step, scale), QQ)
                    trial = Z + combine(A, rounded)
                    if positive(trial) and trial.det() > target:
                        Z = trial
                        break
                else:
                    continue
                break
            else:
                return None

    def _solution(self, gram: DomainMatrix, basis: List["PolyElement"], rest, lift: bool):
        coeff = self.coeff
        data = gram.rep.to_list()
        if lift and coeff.wrap(data[-2][-2]) < 0:
            return None

        a, b, c = coeff.gens
        CyclicSum, CyclicProduct = coeff.cyclic_sum, coeff.cyclic_product

        def squares(block, start, weight):
            size = len(block)
            rows = [r[start:start+size] for r in data[start:start+size]]
            def square(row):
                weights = row._rep.rep.to_list()[0]
                poly = sum(p.mul_ground(v) for p, v in zip(block, weights))
                return CyclicSum(weight*poly.as_expr().together()**2)
            return congruence_solve(coeff.as_matrix(rows, (size,size)), square)

        result = squares(basis, 0, a)
        if result is None:
            return None

        if rest:
            extra = squares(rest, len(basis), 1)
            if extra is None:
                return None
            result += CyclicProduct(a)*extra
        if lift:
            beta = coeff.to_sympy(data[-2][-2])
            result /= CyclicSum((a-b)**2)/2 + beta*CyclicSum(a*b)
        return coeff((5,0,0))*result

    def solve(self):
        if not self._analyze():
            return None
        if not self.uv:
            solution = self._solve(lift=False, equal_border=True)
            if solution is not None:
                return solution
        solution = self._solve(lift=False)
        if solution is None:
            solution = self._solve(lift=True)
        return solution


#########################################################
#
#                       Windmill
#
#########################################################

def _structsos_quintic_windmill(coeff: 'Coeff'):
    """
    Give solution to s(a3b2+?a2b3+?ab4+?a3bc+?a2b2c) >= 0,

    Theorem:
    When u >= (v - 1)^2/4 + 1
    s((b-a+(2u-1)c)(a^2-b^2+u(ab-ac)+v(bc-ab))^2) >= 0

    Examples
    --------
    => s(a2c(4a-3b-c)2)-20abcs(a2-ab)

    => s(a)2s(a2b)-9abcs(a2)

    => 4s(c(a-b)2(a-c)2)-s(c2(11a-15b-c)(a-b)2)

    => s(4a4c+a3b2-23a3bc+4a3c2+14a2b2c)

    => (s(c(4b2-c2)(a-b)2)-11s(c2(b-a)3))

    => 10s(a3b2-6/5a2b3+3/4ab4-101/40a3bc+79/40a2b2c)

    => 2s(a4b-3a3b2+4a2b3-2a2b2c)-17/2abcs(a2-ab)

    => s(a4b-3a3b2-8a3bc+7a3c2+3a2b2c)

    => s(c(2a2-ab-ac)2)-4abcs(a2-ab)

    => s(ab2(2(a-b)-5(b-c))2)-59abcs(a2-ab)

    => s(ac2(3(a-b)+5(b-c))2)-25abcs(a2-ab)

    => s(6a4c+10a3b2-67a3bc+19a3c2+32a2b2c)

    => s(a4c+a3b2-13a3bc+6a3c2+5a2b2c)

    => s(29a4c+711a3b2-4100a3bc+3599a3c2-239a2b2c)

    => s(8a4c+2a3b2-425a3bc+613a3c2-198a2b2c)

    => s(9a4c+a3b2-44a3bc+6a3c2+28a2b2c)

    => s(2a4b-6a3b2-5a3bc+8a3c2+a2b2c)

    => s(c(a-b)2(2a2+3ab+10ac+2c2))-abcs(a2-ab)

    => s((b-a+3c)(a2-b2+2(ab-ac)+31/9(bc-ab))2) # doctest:+SKIP

    => s((b-a+207/100c)((a2-b2+307/200(ab-ac)+247/100(bc-ab)))2) # doctest:+SKIP

    => s(a4c+a3b2-a3bc-a2b2c)-3*2^(2/3)s(a2-ab)p(a)

    Reference
    ---------
    [1] https://tieba.baidu.com/p/6472739202
    """
    solution = None
    if coeff((5,0,0)) != 0 or (coeff((4,1,0)) != 0 and coeff((1,4,0)) != 0):
        return None

    if coeff.poly111() < 0:
        return None


    if coeff((4,1,0)) != 0:
        # reflect the polynomial so that coeff((4,1,0)) == 0
        sol = _structsos_quintic_windmill(coeff.reflect())
        return align_cyclic_group(sol, coeff.gens)

    a = coeff.gens[0]

    # now we assume coeff((4,1,0)) == 0
    if coeff((1,4,0)) < 0:
        return None
    elif coeff((1,4,0)) == 0:
        return _structsos_quintic_windmill_degenerated(coeff)

    c320 = coeff((3,2,0))
    if c320 == 0:
        if coeff((2,3,0)) >= 0:
            solution = _structsos_quintic_uncentered(coeff)
        return solution
    elif c320 < 0:
        return None


    _solvers = [
        _structsos_quintic_windmill_trivial,
        _structsos_quintic_windmill_trivial2,
        _structsos_quintic_windmill_quadratic # now we have to lift the degree
    ]
    for _solver in _solvers:
        solution = _solver(coeff)
        if solution is not None:
            return solution


    x, y, z, = coeff((1,4,0)) / c320, coeff((2,3,0)) / c320, coeff((3,1,1)) / c320
    u_ = None

    def _compute_coeffs(u, v):
        """
        Compute the coefficients ab^4, a^2b^3, a^3bc of the regularized polynomial
        s((b-a+(2u-1)c)(a^2-b^2+u(ab-ac)+v(bc-ab))^2) / (2*u**3-2*u**2-2*u*v+2*u+2).
        Note that the regularized polynomial has coefficient a^3b^2 == 1.
        """
        denom = u**3 - u**2 - u*v + u + 1
        x2 = (u + v - 1)/denom
        y2 = (-2*u**2 + u*v**2 - u*v + 2*u - v - 1)/denom
        z2 = (-2*u**2*v + u**2 + u*v - v**2)/denom
        return x2, y2, z2


    # Now we formally start.
    # Define g(a,b,c) = f(a,b,c) - s((b-a+(2u-1)c)(a^2-b^2+u(ab-ac)+v(bc-ab))^2) / (2*u**3-2*u**2-2*u*v+2*u+2)
    # Then the a^3b^2 coefficient of g is zero.
    # The following v (a function of u) ensures that the ab^4 coefficient of g is also zero.
    # and we only need to solve for u so that the a^2b^3 coefficient of g approximates to 0.
    # The `eq` here is (-coeff(g, a^2b^3) * (u+1) * (ux+1)), we need it <= 0.
    _compute_v = lambda u: (u**3*x - u**2*x + u*x - u + x + 1) / (u*x + 1)
    eq = coeff.from_list([
        x**2,
        -x**2,
        -2*x,
        -x**2 - x*y + x,
        -x*y - 4*x - y + 1,
        -x - y - 2
    ], (a,)).as_poly()

    def _is_valid_uv(u, v):
        """
        Make sure that
        f(a,b,c) - s((b-a+(2u-1)c)(a^2-b^2+u(ab-ac)+v(bc-ab))^2) / (2*u**3-2*u**2-2*u*v+2*u+2) >= 0,
        by ensuring the coefficients of ab^4 >= 0, a^2b^3 >= 0,
        and a^3bc >= 0 after subtracting (x - x_) * s(a^2c(a-b)^2).
        """
        # if not (u >= (v-1)**2/4 + 1 or
        #         (2*u**2-u*v**2+u*v-2*u+v+1 <= 0 and u**3-u**2-u*v+u+1 >= 0)):
        #     return False
        if u**3 - u**2 - u*v + u + 1 <= 0:
            return False
        x2, y2, z2 = _compute_coeffs(u, v)
        return x2 <= x and y2 <= y and (z - z2) / 2 + x - x2 >= 0

    def _is_valid_u(u):
        if u < 1: return False
        return _is_valid_uv(u, _compute_v(u))

    eq_linears = [factor for factor, mul in eq.factor_list()[1] if factor.total_degree() == 1]
    for eq_linear in eq_linears:
        root = -eq_linear.rep.TC() / eq_linear.rep.LC()
        root = coeff.convert(root)
        # first try rational u, v if exists
        if _is_valid_u(root):
            u_ = root
            v_ = _compute_v(u_)
            break
    else:
        if not coeff.is_rational:
            return None

        # General case: add a small perturbation so that we can obtain rational u and v
        if not ((y < 0) and (y**2 == 4*x)):
            u_ = rationalize_func(eq, _is_valid_u, validation_initial = lambda u: u >= 1, direction = -1)
            if u_ is None:
                return None

            # Despite (u,v) cancels out a^3b^2 and ab^4 terms perfectly,
            # the v is oftentimes too complicated.
            # We can find a nicer v sometimes.
            v_ = _compute_v(u_)
            for v__ in rationalize_bound(u_.q * v_.n(15), direction = -1, compulsory = True):
                # trick: keep the denominator of v and u aligned
                v__ /= u_.q
                if _is_valid_uv(u_, v__):
                    v_ = v__
                    break
            else:
                # restore the complicated solution
                v_ = _compute_v(u_)

        else:
            return _structsos_quintic_windmill_border(coeff)


    # Now we call the solver to solve the problem at (u, v).
    u, v = u_, v_
    main_solution = _structsos_quintic_windmill_uv(coeff, u, v)

    if main_solution is not None:
        multiplier, main_solution = main_solution

        denom = u**3 - u**2 - u*v + u + 1
        _new_coeffs = {
            (2,3,0): y + (2*u**2-u*v**2+u*v-2*u+v+1) / denom,
            (1,4,0): x - (u+v-1) / denom,
            (3,1,1): z + (2*u**2*v-u**2-u*v+v**2) / denom,
            (2,2,1): coeff((2,2,1)) / c320 - (-u**3 + 2*u**2*v + 2*u**2 - u*v**2 + u*v - 4*u + v**2 + 1) / denom
        }

        rest_solution = _structsos_quintic_windmill(coeff.from_dict(_new_coeffs))
        if rest_solution is not None:
            ker = c320 / 2 / denom
            return (ker * main_solution + c320 * multiplier * rest_solution) / multiplier

    return None


def _structsos_quintic_windmill_degenerated(coeff: 'Coeff'):
    """
    coeff((4,1,0)) == coeff((1,4,0)) == 0
    now if we change variables a -> 1/a, b -> 1/b, c -> 1/c, it will be quartic
    so we can see that coeff((3,0,2)) * x^2 + coeff((3,1,1)) * x + coeff((3,2,0)) >= 0
    e.g. s(a3b2+4a2b3-5a2b2c)-4abcs(a2-ab)
    """
    if coeff((4,1,0)) != 0 or coeff((1,4,0)) != 0:
        return None

    const_ = coeff((3,2,0)) + coeff((2,3,0)) + coeff((3,1,1)) + coeff((2,2,1))
    u_ = None
    if coeff((3,2,0)) < 0 or coeff((2,3,0)) < 0 or const_ < 0:
        y = None
    elif coeff((3,1,1)) >= 0:
        y = [0, coeff((3,2,0)), coeff((2,3,0)), coeff((3,1,1)) / 2, const_]
    elif coeff((3,1,1)) ** 2 > 4 * coeff((3,2,0)) * coeff((2,3,0)):
        y = None
    else:
        u_ = coeff((3,1,1)) / (-2 * coeff((3,2,0)))
        y = [coeff((3,2,0)), 0, coeff((2,3,0)) - coeff((3,2,0)) * u_ ** 2, 0, const_]

    a, b, c = coeff.gens
    CyclicSum, CyclicProduct = coeff.cyclic_sum, coeff.cyclic_product
    if y is not None and all(_ >= 0 for _ in y):
        exprs = [
            CyclicSum(b*(u_*a*b-(u_-1)*a*c-b*c)**2 if u_ is not None else a**3*b*c),
            CyclicSum(a**2*c*(b-c)**2),
            CyclicSum(a**2*b*(b-c)**2),
            CyclicSum((b-c)**2) * CyclicProduct(a),
            CyclicSum(a*b) * CyclicProduct(a)
        ]
        return sum_y_exprs(y, exprs)


def _structsos_quintic_windmill_trivial(coeff: 'Coeff'):
    """
    Solve very simple cases without lifting the degree using several ideas.
    """
    if coeff((4,1,0)) != 0:
        return
    a, b, c = coeff.gens
    CyclicSum, CyclicProduct = coeff.cyclic_sum, coeff.cyclic_product
    rem = (coeff.poly111() / 3) * CyclicSum(a*b) * CyclicProduct(a)
    if True:
        # Easy case 2. in the form of s(c(a-b)2(xa2+yac+zc2+uab+vbc)) + ...s(a2b2c)
        # such that y^2 <= 4xz where x = coeff((1,4,0)) is fixed

        if coeff((2,3,0)) >= 0:
            # A. possibly simple and nice
            t = min(coeff((3,2,0)), coeff((2,3,0)))
            y = [
                coeff((1,4,0)), t,
                coeff((3,1,1)) / 2 + coeff((1,4,0)) + t,
                abs(coeff((3,2,0)) - coeff((2,3,0))),
            ]
            if all(_ >= 0 for _ in y):
                character = b if coeff((3,2,0)) >= coeff((2,3,0)) else a
                p1 = (y[0]*a**2 + y[1]*c**2 + y[2]*a*b + y[3]*character*c).together()
                return CyclicSum(c*(a-b)**2*p1) + rem

        # B. y^2 <= 4xz
        # x = coeff((1,4,0))
        # y + z = coeff((2,3,0))
        # v + z = coeff((3,2,0)) => z <= coeff((3,2,0)) => y >= coeff((2,3,0)) - coeff((3,2,0)
        # -2(x + z) + 2u = coeff((3,1,1)) => z >= - x - coeff((3,1,1)) / 2
        #      => y <= coeff((2,3,0)) + x + coeff((3,1,1)) / 2
        # Problem: whether y >= ... has a solution such that
        # y^2 <= 4x(coeff((2,3,0)) - y)

        bound_l = coeff((2,3,0)) - coeff((3,2,0))
        bound_r = coeff((2,3,0)) + coeff((1,4,0)) + coeff((3,1,1)) / 2
        if bound_l <= bound_r:
            bound = -2 * coeff((1,4,0)) # symmetric axis
            if bound_l <= bound <= bound_r:
                # symmetric axis inbetween
                pass
            elif bound <= bound_l:
                bound = bound_l
            else:
                bound = bound_r

            y = [
                coeff((1,4,0)),
                bound,
                coeff((2,3,0)) - bound,
                (coeff((3,1,1)) / 2 + coeff((1,4,0)) + (coeff((2,3,0)) - bound)),
                coeff((3,2,0)) - (coeff((2,3,0)) - bound)
            ]

            if (y[0] >= 0 and y[2] >= 0 and 4*y[0]*y[2] >= y[1]**2):
                p1 = (quadratic_weighting(coeff, y[0], y[1], y[2], [a, c]) + y[3]*a*b + y[4]*b*c).together()
                return CyclicSum(c*(a-b)**2*p1) + rem

    x_, y_, z_ = [coeff((1,4,0)) / coeff((3,2,0)), coeff((2,3,0)) / coeff((3,2,0)), coeff((3,1,1)) / coeff((3,2,0))]
    if True:
        # Easy case 3. try another case where we do not need to lift the degree
        # idea: use s(a*b^2*(a-ub+(u-1)c)^2)
        u_ = (y_ / (-2))
        y = [
            1,
            x_ - u_ ** 2,
            (z_ - (-2 * u_**2 + 2 * u_)) / 2 + (x_ - u_ ** 2)
        ]
        if all(_ >= 0 for _ in y):
            y = [_ * coeff((3,2,0)) for _ in y]
            exprs = [
                CyclicSum(a*b**2*(a-u_*b+(u_-1)*c)**2),
                CyclicSum(a*b**2*(b-c)**2),
                CyclicSum((b-c)**2) * CyclicProduct(a)
            ]
            return sum_y_exprs(y, exprs) + rem

    if True:
        # Easy case 4. use s(c*(a-c)^2*(a-t*b)^2)
        if x_ >= 1:
            t = (z_ + 2*(x_ - 1)) / (-4)
            y1 = (coeff((2,3,0)) - (t**2 - 2) * coeff((3,2,0)))
            if y1 >= 0:
                y2 = coeff((1,4,0)) - coeff((3,2,0))
                p1 = coeff((3,2,0)) * CyclicSum(c*(a-c)**2*(a-t*b)**2)
                p2 = CyclicSum(a*c*(a-b)**2*(y1*c + y2*a).together())
                return p1 + p2 + rem
        elif x_ < 1:
            # two cases:
            # 1. x_s(c(a-c)2(a-tb)2) + ?s(a3(b-c)2) + ??s(bc2(a-b)2)
            # 2. x_s(c(a-c)2(a-tb)2) + ?s(a3(b-c)2) + ??s(a2c(a-b)2)
            # -z/2 - 2tx >= 0
            # 1 + 2tx - x + z/2 >= 0
            # thus, (x - z/2 - 1)/(2x) <= t <= -z/(4x)
            # in this bound, we should make t as close to 1 as possible
            # to minimize t^2 - 2t - 2
            bound_l = (x_ - z_ / 2 - 1) / (2*x_)
            bound_r = -z_ / (4*x_)
            if bound_l <= bound_r:
                if bound_l <= 1 <= bound_r:
                    t = Integer(1)
                elif abs(bound_l - 1) < abs(bound_r - 1):
                    t = bound_l
                else:
                    t = bound_r

                # the sum of following equals to the polynomial
                y = [
                    x_,
                    -z_ / 2 - 2*t*x_,
                    1 + 2*t*x_ - x_ + z_ / 2,
                    y_ - (t**2 - 2*t - 2)*x_ + z_ / 2
                ]
                # print('(l,r) =', (bound_l, bound_r), '  t =', t,'\ny =', y)
                if all(_ >= 0 for _ in y):
                    y = [_ * coeff((3,2,0)) for _ in y]
                    exprs = [
                        CyclicSum(c*(a-c)**2*(a-t*b)**2),
                        CyclicSum(a**3*(b-c)**2),
                        CyclicSum(b*c**2*(a-b)**2),
                        CyclicSum(a*c**2*(a-b)**2)
                    ]
                    return sum_y_exprs(y, exprs) + rem


def _structsos_quintic_windmill_trivial2(coeff: 'Coeff'):
    """
    Try subtracting `s(c(a2-ab-u(ac-ab)+v(bc-ab))2)`
    and the rest does not have `s(ab^4)` term.
    In this case, we must have `coeff((2,3,0))*coeff((3,2,0))*4 >= coeff((3,1,1))**2`,
    which is equivalent to `det <= 0` where `det =`

    ```
    8*u^3-8*u^2*v+(4*y+4)*u^2+8*u*v^2+4*z*u*v+(-8*x-4*z-8)*u+(4*x+4)*v^2+(4*z+8)*v-4*x*y+z^2+4*z+4
    ```

    It is a quadratic function of v, so WLOG `v = symmetric axis = (2*u**2 - u*z - z - 2)/(2*(2*u + x + 1))`.
    Substitute it back, the discriminant is factorizable and we require
    `det_u = 12*u**2 + (8*x + 8*y + 4*z + 16)*u + 4*x*y + 4*y - z**2 - 4*z - 4 >= 0`,
    meanwhile `coeff((3,2,0)) >= 0` requires `u^2 <= x`.
    """
    if not coeff.is_rational:
        return None
    c140 = coeff((1,4,0))
    x, y, z = coeff((3,2,0)) / c140, coeff((2,3,0)) / c140, coeff((3,1,1)) / c140

    eq1 = 12*x + 4*x*y + 4*y - (z + 2)**2
    sym1 = 8*x + 8*y + 4*z + 16
    if eq1 >= 0 or eq1**2 <= sym1**2 * x:
        # det_u >= 0
        u = sqrt(x)
        if not isinstance(u, Rational):
            eq1 -= 12*x
            det_u = lambda u: 12*u**2 + sym1*u + eq1
            for u_ in rationalize_bound(u.n(15), direction = -1, compulsory = True):
                if det_u(u_) >= 0 and u_**2 <= x: # prevent u_ < 0 but u_^2 >= x
                    u = u_
                    break
            else:
                u = None
        if u is not None:
            v = (2*u**2 - u*z - z - 2)/(2*(2*u + x + 1))
            # print(u, v, sym1, eq1)
            _new_coeffs = {
                (3,2,0): x - u**2,
                (2,3,0): y + 2*u - v**2,
                (3,1,1): 2*u*v - 2*u + 2*v + z + 2,
                (2,2,1): coeff((2,2,1)) / c140 + ((u - v)**2 - 2*v - 1)
            }
            solution = _structsos_quintic_windmill(coeff.from_dict(_new_coeffs))
            if solution is not None:
                a, b, c = coeff.gens
                CyclicSum = coeff.cyclic_sum
                return solution * c140 \
                    + c140 * CyclicSum(c*(a**2+(u-v-1)*a*b-u*a*c+v*b*c)**2)


def _structsos_quintic_windmill_quadratic(coeff: 'Coeff'):
    """
    First try whether we can handle neat cases.
    Theorem 1.1:
    f(a,b,c) = s(a(ac+b^2-2bc)^2(a-b)^2) = s(a^2-ab)s(a^4c-3a^3bc+2a^2b^2c) >= 0
    g(a,b,c) = s(a(ab-2bc+c^2)^2(a-b)^2) = s(a^2-ab)s(a^3b^2-a^2b^2c) >= 0
    h(a,b,c) = s(a(ac+b^2-2bc)(ab-2bc+c^2)(a-b)^2) = -s(a^2-ab)s(a^3bc-a^3c^2)
    Then,
    c1f(a,b,c) + c2h(a,b,c) + c3g(a,b,c) >= 0 holds when c2^2 <= 4c1c3
    """

    # Case A.
    c1, c2, c3 = coeff((1,4,0)), None, coeff((3,2,0))
    c320, c230, c311, c221 = [coeff(_) for _ in [(3,2,0),(2,3,0),(3,1,1),(2,2,1)]]

    # Constraints on c2:
    # c2 <= coeff((2,3,0))
    # -3*c1 - c2 <= coeff((3,1,1))
    # Thus,
    # -3*c1 - coeff((3,1,1)) <= c2 <= coeff((2,3,0))
    # Also, c2^2 <= 4c1c3
    a, b, c = coeff.gens
    CyclicSum, CyclicProduct = coeff.cyclic_sum, coeff.cyclic_product

    lb_, ub_ = -3*c1 - c311, c230
    if lb_ <= ub_:
        if ub_ < 0:
            c2 = ub_
        elif lb_ > 0:
            c2 = lb_
        else:
            c2 = Integer(0)

    if c2 is not None and c2**2 <= 4*c1*c3:
        pp = (c3 - c2**2/(4*c1)) * b + (c230 - c2) * a
        pp = pp.together().as_coeff_Mul()
        y = [
            2 * c1,
            pp[0],
            (c311 + 3*c1 + c2) / 2,
        ]
        if all(_ >= 0 for _ in y):
            multiplier = CyclicSum((a-b)**2)
            w = c2/(2*c1)
            exprs = [
                CyclicSum(a*(a-b)**2*(w*a*b-(2+2*w)*b*c+w*c**2+a*c+b**2)**2),
                CyclicSum(c**2*(a-b)**2*pp[1]) * multiplier,
                CyclicProduct(a) * CyclicSum((a-b)**2)**2
            ]
            return sum_y_exprs(y, exprs) / multiplier + (coeff.poly111()/3) * CyclicSum(a*b) * CyclicProduct(a)

    # Case B.
    # Assume we subtract c1(f(a,b,c) + wg(a,b,c))^2, then the remaining does not contain s(ab^4) term.
    # In this case, we must have c230*c320*4 >= c311**2

    # eq = (-(c320 - c1*w**2) * (c230 - 2*c1*w) * 4 + (c311 + c1*(3 + 2*w))**2).as_poly(w)
    # eq2 = (c230 - 2*c1*w).as_poly(w)
    if not coeff.is_rational:
        return None
    w = None
    eq = coeff.from_list([
        -8*c1**2,
        4*c1**2 + 4*c1*c230,
        12*c1**2 + 4*c1*c311 + 8*c1*c320,
        9*c1**2 + 6*c1*c311 - 4*c230*c320 + c311**2
    ], (a,)).as_poly()
    eq2 = coeff.from_list([-2*c1, c230], (a,)).as_poly()
    for (w_, interval_end), _ in (eq * eq2).intervals():
        if eq2.eval(w_) >= 0 and eq.eval(w_) <= 0:
            w = coeff.convert(w_)
            break

    if w is not None:
        multiplier = CyclicSum((a-b)**2)
        _new_coeffs = {
            (3,2,0): c320 - c1*w**2,
            (2,3,0): c230 - 2*c1*w,
            (3,1,1): c311 + c1*(3 + 2*w),
            (2,2,1): c221 - c1*(2 - w**2),
        }

        solution = _structsos_quintic_windmill(coeff.from_dict(_new_coeffs))
        if solution is not None:
            return (2*c1*CyclicSum(a*(a-b)**2*(w*a*b-(2+2*w)*b*c+w*c**2+a*c+b**2)**2) + solution * multiplier) / multiplier


def _structsos_quintic_windmill_uv(coeff: 'Coeff', u, v):
    """
    Given (u,v), solve the inequality
    `f(a,b,c) = s((b-a+(2u-1)c)(a^2-b^2+u(ab-ac)+v(bc-ab))^2) >= 0`.

    Return the multiplier g and the sum-of-squares proof for f*g.

    Reference
    -------
    [1] https://tieba.baidu.com/p/6472739202
    """
    if u is None or v is None or u + v < 1:
        return None

    a, b, c = coeff.gens
    CyclicSum, CyclicProduct = coeff.cyclic_sum, coeff.cyclic_product

    if u > 1 and 2*u**2 - u*v - 2*u + 3 >= 0 and u**2 + u*v - u - v**2 + v - 1 >= 0:
        # Theorem 2.0
        # When 2u^2-uv-2u+3 >= 0 and u^2+uv-u-v^2+v-1 >= 0, the inequality holds.
        # Because it yields better solution than Theorem 1, we use it first.

        # This is because
        # (u - 1)*(u + v - 1) * F1 + (2*u**2 - u*v - 2*u + 3) * F2 + (-u**2 + u*v + 3*u - v**2 + 3*v - 5) * F3
        # = (2u - v + 1)/2 * s(a^2-ab) * s((b-a+(2u-1)c)(a^2-b^2+u(ab-ac)+v(bc-ab))^2)
        # where
        # F1 = s(a(b-c)^2(a^2-b^2+u(ab-ac)+v(bc-ab))^2)
        # F2 = s(a(a-b)^2(b^2-c^2+u(bc-ba)+v(ca-bc))^2)
        # F3 = s(a(a-b)(b-c)(a^2-b^2+u(ab-ac)+v(bc-ab))(b^2-c^2+u(bc-ba)+v(ca-bc)))

        c1 = (u - 1)*(u + v - 1)
        c2 = (2*u**2 - u*v - 2*u + 3)
        c3 = (-u**2 + u*v + 3*u - v**2 + 3*v - 5)

        multiplier = CyclicSum((a-b)**2)
        denom2 = ((2*u - v + 1) / 4)

        y = [
            c1 / denom2,
            (c2 - c3**2 / (4*c1)) / denom2
        ]

        p1 = (b - c) * (a**2 - b**2 + u*(a*b-a*c) + v*(b*c-a*b))
        p2 = (a - b) * (b**2 - c**2 + u*(b*c-a*b) + v*(c*a-b*c))
        exprs = [
            CyclicSum(a * ((p1 + c3/(2*c1)*p2).expand())**2),
            CyclicSum(a * p2**2)
        ]

        return multiplier, sum_y_exprs(y, exprs)


    if u >= (v - 1)**2/4 + 1:
        # Theorem 1 (Main Theorem)
        # When u >= (v - 1)^2/4 + 1, the inequality holds.

        multiplier = CyclicSum(a**2 + (u+v+1)*b*c)

        p1 = (-u*v + u + 2)*a**2*b + (-2*u + v**2 + 3)*a**2*c + (-u*v + u - v + 1)*a*b**2 \
            + (-4*u**2 + 4*u*v + 2*u - v**2 - 3*v)*a*b*c + (2*u**2 + u*v - 3*u - v - 1)*a*c**2 + (-v - 1)*b**3 \
            + (2*u**2 - u*v + 3*u + v**2 + 2*v - 3)*b**2*c + (-2*u*v - 2*u - v**2 + 4*v - 1)*b*c**2
        p2 = u*a**2*b + (-v - 1)*a**2*c + (u - 1)*a*b**2 + (-2*u + v)*a*b*c \
            + (u + 1)*a*c**2 - b**3 + (-u + v + 1)*b**2*c + (1 - v)*b*c**2

        exprs = [
            CyclicSum(a * p1**2),
            CyclicSum(a * p2**2),
            CyclicProduct(a) * CyclicSum((a**2 - b**2 + u*(a*b-a*c) + v*(b*c-a*b))**2)
        ]

        y = [
            Rational(1, 2),
            (4*u - v*v + 2*v - 5) / 2,
            (u + v + 2) * (4*u + v - 4)
        ]

        return multiplier, sum_y_exprs(y, exprs)


    if (3*u**2 + 2*u*v - 4*u - v**2 - 8) >= 0:
        # Theorem 2.1
        # When 3u^2 + 2uv - 4u - v^2 - 8 >= 0, the inequality holds.

        multiplier = CyclicSum(a*b)

        denom = u**3 - u**2 - u*v + u + 1
        denom2 = 2 * (u+1)**2 * denom
        g = -(u**2 - u*v + 2*u + 2)/(2*u**3 + u**2*v - u*v**2 - u + v + 2)

        p1 = a**2*c*(-u*v + 1) + a*b**2*(u**2*v - u) + a*b*c*(u**3 - u**2*v - u**2 + u*v + u - v) \
            + b**2*c*(-u**3 - 1) + b*c**2*(u**2 + v)
        p2 = a**2*c + a*b**2*(g*u*v - g) + a*b*c*(g*u**2 - g*u - g*v**2 + g*v + u - v) \
            + a*c**2*(-g*u*v + g - u) + b**2*c*(-g*u**2 - g*v - 1) + b*c**2*(g*u + g*v**2 + v)

        exprs = [
            CyclicSum(a * p1**2),
            CyclicSum(a * p2**2),
            CyclicProduct(a) * CyclicSum((a**2 - b**2 + u*(a*b-a*c) + v*(b*c-a*b))**2)
        ]

        y = [
            (3*u**2 + 2*u*v - 4*u - v**2 - 8) / denom2,
            (2*u**3 + u**2*v - u*v**2 - u + v + 2)**2 / denom2,
            u + v - 1
        ]

        return multiplier, sum_y_exprs(y, exprs)

    if u**2 - u*v + 2*u + 2 < 0:
        # Theorem 2.2 (very ugly)
        # When (u,v) is in the following region, the inequality holds:
        # u^2-uv+2u+2 < 0
        # 3*u^7-u^6*v-2*u^6-u^5*v^2+u^5*v-5*u^5+3*u^4*v^2-4*u^4*v-u^3*v^2+u^3*v+2*u^3+2*u^2*v^2+8*u^2*v-10*u^2+u*v^2-3*u*v-9*u-v <= 0
        # 6*u^6-2*u^5*v+11*u^5-2*u^4*v^2-3*u^4*v+11*u^4+u^3*v^2-5*u^3*v+13*u^3-2*u^2*v^2-12*u^2*v+18*u^2-2*u*v^2+20*u+2*v+6 <= 0

        # Although the region is complicated, it handles almost all cases with very large v.

        w = (3*u**5 - u**4*v + 4*u**4 - u**3*v**2 + u**3 - 2*u*v + 2*u + 2)/(u**2*(u**2 - u*v + 2*u + 2))
        if w >= -1:
            multiplier = CyclicSum(a**2 + w*b*c)

            p3 = a**2*c*(-u*v + 1) + a*b*c*(u**3 - u**2*v - u**2 + u*v**2 + u*v + u - 2*v) \
                + b**3*(u*v - 1) + b**2*c*(-u**3 + u**2*v - u*v**2 - u + v - 1) + b*c**2*(u**2 - u*v + v + 1)
            p4 = a**2*c*(-u*v + 1) + a*b**2*(u**2*v - u) + a*b*c*(u**3 - u**2*v - u**2 + u*v + u - v) \
                + b**2*c*(-u**3 - 1) + b*c**2*(u**2 + v)

            exprs = [
                CyclicSum(a*(u*a**2*b+(-v-1)*a**2*c+(u-1)*a*b**2+(-2*u+v)*a*b*c\
                             +(u+1)*a*c**2-b**3+(-u+v+1)*b**2*c+(1-v)*b*c**2)**2),
                CyclicSum(a*c**2*(a**2-b**2+u*(a*b-a*c)+v*(b*c-a*b))**2),
                CyclicSum(a * p3**2),
                CyclicSum(a * p4**2),
                CyclicProduct(a) * CyclicSum((a**2 - b**2 + u*(a*b-a*c) + v*(b*c-a*b))**2)
            ]

            y = [
                2 * (u**3 - u**2 - u*v + u + 1) / u**2,
                2 * (u**5*w - 3*u**5 - u**4*w + u**4 + u**3*v**2 - u**3*v*w + 2*u**3*v \
                     + u**3*w - 2*u**3 - u**2*v + u**2*w - 3*u**2 + u*v - u - 1) / u**4,
                2 * (u + 1) / (u**2 * (u*v - 1)),
                2 * (3*u**4*v - u**4 - u**3*v**2 + 3*u**3*v - 6*u**3 - u**2*v**3 + u**2*v**2 \
                     + 3*u**2*v - 6*u**2 + 2*u*v**2 - u*v - 3*u - v)/(u**3*(u*v - 1)*(u**2 - u*v + 2*u + 2)),
                (6*u**6 - 2*u**5*v + 11*u**5 - 2*u**4*v**2 - 3*u**4*v + 11*u**4 + u**3*v**2 \
                 - 5*u**3*v + 13*u**3 - 2*u**2*v**2 - 12*u**2*v + 18*u**2 - 2*u*v**2 + 20*u + 2*v + 6)\
                    /(u**2*(u**2 - u*v + 2*u + 2)),
            ]

            if all(_ >= 0 for _ in y):
                return multiplier, sum_y_exprs(y, exprs)


def _structsos_quintic_windmill_border(coeff: 'Coeff'):
    """
    Case Special. when y_ < 0 and y_^2 = 4x_, then there is a root on the border
    then perturbation has no chance,
    e.g. s(c(2a2-ab-ac)2)-4abcs(a2-ab)

    We take the limit of our sum-of-squares proof to the numerical, exact solution.
    """
    if coeff((4,1,0)) != 0:
        return None
    c320 = coeff((3,2,0))
    x, y, z = coeff((1,4,0)) / c320, coeff((2,3,0)) / c320, coeff((3,1,1)) / c320
    rem = coeff((2,2,1)) / coeff((3,2,0)) + (x + y + z + 1)
    if y**2 != 4*x or rem < 0:
        return None

    a, b, c = coeff.gens
    # first solve v, which is a cubic equation
    # r = -4(v+1) / (v**3 - 3*v**2 + 7*v - 13)
    r = -y / 2
    # eq = ((v**3 - 3*v**2 + 7*v - 13) + 4*(v+1) / r).as_poly(v)
    eq = coeff.from_list([1, -3, (7*r + 4)/r, (4 - 13*r)/r], (a,)).as_poly()
    # we can see that eq is strictly increasing and has a real root > -1
    roots = nroots(eq, method='factor', real=True)
    if len(roots) == 0:
        return None
    v = roots[0]

    # the true g is given by
    # g = b*(a**2 + (1-r)*a*b - r*b**2 + 2*(r-1)*a*c) + z0*a*c*(r*a - c - (r-1)*b) + b*c*(z1*b+z2*c-(z1+z2)*a)
    # with z0, z1, z2 given below
    z0  = (v + 1)/2
    z1 = (3 - v)/2 + r*(2*v - 1)
    z2 = r*(1 - v)*(3*v - 1)/4 - 1

    w = z # coeff((3,1,1)) / c320
    # we have det >= 0 as long as w < -1 (in non-trivial case)
    def compute_discriminant(z0, z1, z2):
        """Require z0, z1, z2 that m >= 0 and disc >= 0"""
        m = r**2*z0**2 + 2*r**2 - 2*r*z0 + 2*r*z1 + w
        n = -r**2*z0**2 + 2*r**2 - 2*r*z0**2 - 2*r*z0*z2 + 8*r*z0 - 2*r*z1 - 2*r*z2 - 8*r - w*z0**2 + 2*z0**2 - 2*z0*z1 - 2*z0*z2 - 6*z0 - 2*z1*z2 + 2*z2 + 4
        p = 2*r**2*z0 + 2*r*z2 - 2*r + w*z0**2 + w + z0**2 + 2*z0*z2 - 2*z0 - z1**2 + 2*z1 + 2*z2 + 5
        q = 3*r**2*z0**2 - 6*r**2*z0 + 5*r**2 - 4*r*z0**2 + 2*r*z0*z1 + 2*r*z0*z2 + 6*r*z0 - 2*r*z2 - 6*r + w*z0**2 + w + 2*z0 - 2*z1 - z2**2 - 1
        disc = 3*m*(m + n) - (p**2 + p*q + q**2)
        return m, p, n, q, disc

    disc, m = -1, -1
    for rounding in (.5, .2, .1, 1e-2, 1e-3, 1e-5, 1e-8):
        z0_, z1_, z2_ = [rationalize(_, rounding = rounding, reliable = False) for _ in (z0, z1, z2)]
        m, p, n, q, disc = compute_discriminant(z0_, z1_, z2_)
        if disc >= 0 and m > 0:
            break

    CyclicSum, CyclicProduct = coeff.cyclic_sum, coeff.cyclic_product
    if disc >= 0 and m > 0:
        multiplier = CyclicSum(a**2 + (z0_**2 + 2)*b*c)
        y = [1, m / 2, disc / 6 / m, rem]
        y = [_ * c320 for _ in y]
        exprs = [
            CyclicSum(a*(a**2*b+(1-r)*a*b**2-r*b**3+(r*z0_)*a**2*c-z0_*a*c**2+z1_*b**2*c+z2_*b*c**2-((2-z0_)*(1-r)+z1_+z2_)*a*b*c)**2),
            CyclicProduct(a) * CyclicSum((a**2-b**2-(p + 2*q)/3/m*(a*b-a*c)-(q + 2*p)/3/m*(b*c-a*b))**2),
            CyclicProduct(a) * CyclicSum(a**2*(b-c)**2),
            CyclicProduct(a) * CyclicSum(a*b) * CyclicSum(a**2+(z0_**2 + 2)*a*b)
        ]

        return sum_y_exprs(y, exprs) / multiplier


def _structsos_quintic_uncentered(coeff: 'Coeff'):
    """
    Give the solution to s(ab4+?a2b3-?a3bc+?a2b2c) >= 0,
    which might have equality not at (1,1,1) but elsewhere.

    Examples
    --------
    => s(2ab4+5a2b3-17a3bc+13a2b2c)

    => s(ab4+347/30a2b3-3833/230a3bc+475/69a2b2c)

    => s(ab4+0a2b3-19/4a3bc+9/2a2b2c)

    => s(2ab4+4a2b3-13a3bc+7a2b2c)

    => s(a2c(a-b)(a+c-4b))

    => s(a2c(a-5/2b)2)-abcs(8a2-131/4ab)

    References
    ----------
    [1] https://artofproblemsolving.com/community/u426077h2242759p21856167

    [2] https://artofproblemsolving.com/community/u861323h3019177p27134161

    [3] https://tieba.baidu.com/p/7710460926
    """
    rem = coeff((2,3,0)) + coeff((1,4,0)) + coeff((3,1,1)) + coeff((2,2,1))
    if rem < 0:
        return None
    if rem == 0 and coeff((2,3,0)) == 0:
        return _structsos_quintic_windmill_special(coeff)

    u, v = Symbol('u'), Symbol('v')
    t = coeff((1,4,0))

    r1, r2, r3, u_, v_ = coeff((2,3,0)) / t, coeff((3,1,1)) / t, coeff((2,2,1)) / t, None, None
    r1_, r2_ = r1, r2

    a, b, c = coeff.gens
    CyclicSum, CyclicProduct = coeff.cyclic_sum, coeff.cyclic_product

    if True:
        y = [coeff((2,3,0)), coeff((1,4,0)), coeff((3,1,1)) / 2 + coeff((1,4,0)), rem]
        if all(_ >= 0 for _ in y):
            exprs = [
                CyclicSum(a**2*b*(b-c)**2),
                CyclicSum(a*b**2*(b-c)**2),
                CyclicSum((b-c)**2) * CyclicProduct(a),
                CyclicSum(a*b) * CyclicProduct(a)
            ]
            return sum_y_exprs(y, exprs)

    if t <= 0:
        # the case t == 0 should already be handled above
        return None

    if True:
        # Theorem 1.
        # f(a,b,c) = s(a(ac+b^2-2bc)^2(a-b)^2) = s(a^2-ab)s(a^4c-3a^3bc+2a^2b^2c) >= 0
        # g(a,b,c) = s(a(ac+b^2-2bc)^2(a-c)^2) = s(a^2-ab)s(a^3c^2-a^2b^2c) >= 0
        # h(a,b,c) = s(a(ac+b^2-2bc)^2(a-b)(a-c)) = s(a^2-ab)^2 * abc
        # This implies that f(a,b,c) - 2xh(a,b,c) + x^2g(a,b,c) >= 0.
        # This gives very beautiful solution, if valid.
        x = max(0, (r2 + 3) / (-2))
        y = [
            2,
            r1 - x**2,
            (r2 - (-3 - 2*x)) / 2,
            rem / t
        ]
        if all(_ >= 0 for _ in y):
            multiplier = CyclicSum((a-b)**2)
            y = [_ * t for _ in y]
            exprs = [
                CyclicSum(a*(a*c+b**2-2*b*c)**2*((1-x)*a - b + x*c)**2),
                CyclicSum(a*c**2*(a-b)**2) * multiplier,
                CyclicProduct(a) * CyclicSum((a-b)**2)**2,
                CyclicSum(a*b) * CyclicProduct(a) * multiplier
            ]
            return sum_y_exprs(y, exprs) / multiplier


    if not coeff.is_rational:
        return None

    if rem == 0:
        # v = (u^3 - u^2 + u + 1) / u
        eq = coeff.from_list([1, -1, 0, -(1 + r1), -r1], (u,)).as_poly()

        def _compute_v_r1_r2(u):
            v = (u**3 - u**2 + u + 1)/u
            r1 = u*(u**3 - u**2 - 1)/(u + 1)
            r2 = -(3*u**4 - 2*u**3 + 3*u + 1)/(u*(u + 1))
            return v, r1, r2

        def _is_valid(u):
            if u > 0:
                v, r1_, r2_ = _compute_v_r1_r2(u)
                return 0 <= r1_ <= r1 and r2_ <= r2
            return False

        u_ = rationalize_func(eq, _is_valid, validation_initial = lambda u: u > 0, direction = -1)
        if u_ is None:
            return
        v_, r1_, r2_ = _compute_v_r1_r2(u_)

    elif rem > 0:

        if r1 == 0 and r2 == -13:
            # The only exception where u, v are irrational but coefficients are rational
            # is s(a2c(a-5/2b)2)-abcs(8a2-131/4ab)
            # in this case u = 1/2, v = (17+3*sqrt(13))/4
            # So we use the direct result:
            # (s(a2c(a-5/2b)2)-abcs(8a2-131/4ab))s(ab(a-b+3c)2) =
            # s(a(a^3c-8a^2bc-a^2c^2+10ab^2c-4abc^2-b^2c^2+3bc^3)^2)
            # + 1/2p(a)s((9a2c-2ab2-26abc-8ac2+b3-7b2c+5bc2+c3)2) + 3/2p(a)s(a2b-4a2c-6abc)2
            if r3 >= 39:
                multiplier = CyclicSum(a*b*(a-b+3*c)**2)
                y = [
                    t,
                    t / 2,
                    t * 3 / 2,
                    (r3 - 39) * t
                ]
                exprs = [
                    CyclicSum(a*c**2*(a**3 - 8*a**2*b - a**2*c + 10*a*b**2 - 4*a*b*c - b**2*c + 3*b*c**2)**2),
                    CyclicProduct(a) * CyclicSum((9*a**2*c - 2*a*b**2 - 26*a*b*c - 8*a*c**2 + b**3 - 7*b**2*c + 5*b*c**2 + c**3)**2),
                    CyclicProduct(a) * CyclicSum(a**2*b - 4*a**2*c - 6*a*b*c)**2,
                    CyclicSum(a*b) * CyclicProduct(a) * multiplier
                ]
                return sum_y_exprs(y, exprs) / multiplier
            return None


        eq_coeffs = [
            r1*(r1*(28*r1 - 20*r2 - 44) + r2*(4*r2 + 8) + 52),
            r1*(r1*(r1*(-4*r1 + 32*r2 - 128) + r2*(24 - 20*r2) + 92) + r2*(4*r2**2 + 20) - 264) + r2*(4*r2 + 8) + 52,
            r1*(r1*(r1*(r1*(80 - 4*r2) + r2*(11*r2 - 124) + 308) + r2*(r2*(45 - 5*r2) - 8) - 56) \
                + r2*(r2*(r2*(r2 - 6) - 7) - 132) + 464) + r2*(4*r2**2 + 40) - 220,
            r1*(r1*(r1*(r1*(-16*r1 + r2*(36 - r2) - 176) + r2*(r2*(r2 - 36) + 192) - 352) + r2*(r2*(13*r2 - 33) - 24) + 40) \
                + r2*(r2*(6 - 2*r2**2) + 168) - 328) + r2*(r2*(r2*(r2 - 6) + 13) - 156) + 400,
            r1*(r1*(r1*(r1*(r1*(r1 - 3*r2 + 33) + r2*(4*r2 - 56) + 176) + r2*(r2*(36 - 2*r2) - 141) + 189) \
                + r2*(r2*(-9*r2 - 8) + 52) - 108) + r2*(r2*(r2*(r2 + 9) - 8) - 39) - 11) + r2*(r2*(r2*(5 - 2*r2) - 36) + 214) - 361,
            r1*(r1*(r1*(r1*(r1*(-2*r1 + 4*r2 - 20) + r2*(27 - 3*r2) - 48) + r2*(r2*(r2 - 10) + 18) + 16) \
                + r2*(r2*(r2 + 25) - 67) + 128) + r2*(r2*(16 - 7*r2) - 66) + 108) + r2*(r2*(r2*(r2 - 2) + 35) - 105) + 142
        ]
        eq = coeff.from_list(eq_coeffs, (u,)).as_poly()

        for root in eq.ground_roots():
            if isinstance(root, Rational) and root >= 2:
                v_ = root
                eq2 = coeff.from_list([
                    1,
                    r1 - v_ - 3,
                    r1*v_ - 3*r1 + v_**2 + 6,
                    -3*r1*v_ + 4*r1 - 2*v_ - 5,
                    -r1*v_**2 + 3*r1*v_ - 2*r1 - v_ + 4
                ], (u,)).as_poly()
                for root2 in eq2.ground_roots():
                    if isinstance(root2, Rational) and root2 > 0:
                        u_ = root2
                        r1_ = r1
                        r2_ = r2
                        break
                else:
                    v_ = None
                    continue

                break
        else:
            for root in nroots(eq, real = True):
                if root >= 2:
                    v_ = root
                    break

            # TODO: handle general cases

            if False and v_ is not None:
                # approximate a rational number
                v_numer = v_
                for tol in (.3, .1, 3e-2, 3e-3, 3e-4, 3e-5, 3e-7, 3e-9):
                    v_ = rationalize(v_numer - tol * 3, rounding = tol)
                    if v_ >= 2:
                        r1_ = u_*(u_**3 - u_**2 - 1)/(u_ + 1)
                        if r1_ <= r1:
                            r2_ = -(3*u_**4 - 2*u_**3 + 3*u_ + 1)/(u_*(u_ + 1))# + 2*(r1 - r1_)
                            if r2_ <= r2:
                                v_ = (u_**3 - u_**2 + u_ + 1) / u_
                                break

    if u_ is not None and v_ is not None:
        u, v = u_, v_
        factor1 = (u**4 + 3*u**3*v - 2*u**3 - u**2*v**2 - 5*u**2*v - u**2 - 2*u*v**2 + 5*u*v + 5*u - v**2 + 4*v - 6)
        factor2 = (u**3 + u**2*v - u**2 - 3*u*v - u - v + 4)
        w = (u + 1) * (2*u**2 - u*v - 3*u - v + 4) / ((u**2 - u + 1) * factor2)
        d1 = u**2*v**2*w**2 + 2*u**2*v*w - 2*u*v*w**2 - 2*u*w - 2*u + w**2
        a_ = -(u + 1) * (u*v - 1) * (2*u**2 - u*v - 3*u - v + 4) / factor1
        phi = r1_ * (1/(u + a_)**2 - 1) + d1
        rho = (u**2 - u*v - u + v**2 - v + 3)/(u + v - 1)
        z = a_ / (u*v - 1)

        multiplier = CyclicSum(a**2 + phi*b*c)

        y = [
            1,
            r1_ * factor1**2 / (((u**2 - u + 1) * factor2)**2),
            (u + v - 1) * (u**3 - u**2 - u*v + u + 1) * (phi + 1) / (u*v - 1) / (u**2 - 2*u - v + 2)
        ]
        y.append((r2_ + phi + 2*(u**3*w - u + v + w) - y[-1]) / 2)
        y.append(1 if (r1 != r1_ or r2 != r2_) else 0)

        y = [_ * t for _ in y]

        exprs = [
            CyclicSum(a*((-u*v*w+w)*a**2*c + (u**2*v*w-u*w-u)*a*b**2 \
                + (u**3*w-u**2*v*w-u**2*w+u*v*w+u*w-v*w+v)*a*b*c
                + b**3 + (-u**3*w+u-v-w)*b**2*c + (u**2*w+v*w-1)*b*c**2).together()**2),
            CyclicSum(a*(a**2*c + (u*v*z-z)*a*b**2 \
                + (u**2*z-u*z+u-v**2*z+v*z-v)*a*b*c + (-u*v*z-u+z)*a*c**2\
                + (-u**2*z-v*z-1)*b**2*c + (u*z+v**2*z+v)*b*c**2).together()**2),
            CyclicProduct(a) * CyclicSum(a**2 - rho*a*b)**2,
            CyclicProduct(a) * CyclicSum((a**2 - b**2 - u*a*c + v*b*c + (u-v)*a*b)**2),
            CyclicSum(a*c*(a-b)**2*((r1-r1_)*c + (r2-r2_)/2*b)) * multiplier
        ]

        return sum_y_exprs(y, exprs) / multiplier

    return None


def _structsos_quintic_windmill_special(coeff: 'Coeff'):
    """
    Give the solution to `s(ab4-a2b2c) >= wabcs(a2-ab)`
    here optimal `w = 3.581412179607289955451719993913205662648` is the root of `x**3-8*x**2+39*x-83`

    Idea: `x, y, z` are coeffs to be determined, and apply the quartic discriminant on:

    `s(ab4-a2b2c-wabc(a2-ab))s(a2+(z*z+2)ab) - s(c(a3-abc-(x)(a2b-abc)+(y)(ab2-abc)-(z)(bc2-abc)+(a2c-abc))2)`

    Optimal solution:

    ```
    x = 3.729311215312077309477934958844193027565   rootof(x**3-3*x**2+19*x-81) = (4*w**2 + 16*w + 7)/31
    y = 2.079041499458323407339677415370865580968   rootof(x**3+6*x**2+x-37) = (10*w**2 - 53*w + 126)/31
    z = 1.682327803828019327369483739711048256891   rootof(x**3-3*x**2+4*x-3) = (w**2 + 4*w + 25)/31
    ```

    Code:

    ```
    from sympy import nsolve
    p = -w*z**2 - w - x**2 - 2*y + 2*z
    q = -w*z**2 - w + 2*x*z - y**2 - 2*y*z + 2*y + 3*z**2 - 6*z + 5
    disc = (-3*w + 6*x + 3*z**2 + 6)*(w*z**2 - w + 2*x*y + 2*y*z + 2*y + 4) - (p**2 + p*q + q**2)
    disc = disc.subs(w,3.581412179607289955451719993913205662648)
    print(nsolve((disc.diff(x), disc.diff(y), disc.diff(z)), (x,y,z), (2163/580, 1736/835, 1647/979), prec = 40))
    ```

    Reference
    -------
    [1] https://tieba.baidu.com/p/7710460926
    """
    a, b, c = coeff.gens
    CyclicSum, CyclicProduct = coeff.cyclic_sum, coeff.cyclic_product

    t = coeff((1,4,0))
    w =  -coeff((3,1,1)) / t
    if w > 3 and w**3 - 8*w**2 + 39*w - 83 > 0:
        return None
    elif w <= 2:
        # very trivial in this case
        return t * CyclicSum(a**2*c*(a-b)**2) + (2 - w) * t / 2 * CyclicSum((a-b)**2) * CyclicProduct(a)

    # compute the quartic discriminant
    def compute_disc(x, y, z):
        p = -w*z**2 - w - x**2 - 2*y + 2*z
        q = -w*z**2 - w + 2*x*z - y**2 - 2*y*z + 2*y + 3*z**2 - 6*z + 5
        disc = (-3*w + 6*x + 3*z**2 + 6)*(w*z**2 - w + 2*x*y + 2*y*z + 2*y + 4) - (p**2 + p*q + q**2)
        return p, q, disc

    # candidate selections of (x,y,z) such that disc >= 0
    candidates = [
        (Integer(3), Integer(2), Integer(1)),              # w = 3.5433               > 7/2
        (Rational(26,7), Integer(2), Rational(12,7)),       # w = 3.580565...
        (Rational(26,7), Rational(79,38), Rational(5,3)),  # w = 3.5813989766...      > 25/43
        # (Rational(2163,580), Rational(1736,835), Rational(1647,979)),  # w = 3.58141217960666...
        ((4*w**2 + 16*w + 7)/31, (10*w**2 - 53*w + 126)/31, (w**2 + 4*w + 25)/31) # exact
    ]

    for x, y, z in candidates:
        p, q, disc = compute_disc(x, y, z)
        if disc < 0:
            continue

        multiplier = CyclicSum(a**2 + (z**2 + 2)*b*c)
        m = (-w + 2*x + z**2 + 2)
        if m <= 0:
            continue
        sol = Add(
            t * CyclicSum(c*(a**3 - x*a**2*b + y*a*b**2 - z*b*c**2 + a**2*c + (x-y+z-2)*a*b*c)**2),
            t * m / 2 * CyclicProduct(a) * CyclicSum((a**2 - b**2 + (-(p+q*2)/3/m)*(a*b-a*c) + (-(2*p+q)/3/m)*(b*c-a*b))**2),
            t * disc / 6 / m * CyclicProduct(a) * CyclicSum(a**2*(b-c)**2)
        )
        return sol / multiplier

    return None


def _solve_quintic_hexagon_pqz(coeff: 'Coeff', p, q, z, mul = 1):
    """
    When `Det = 64*p^3-16*p^2*q^2+8*p*q*z^2+32*p*q*z-256*p*q+64*q^3-z^4-24*z^3-192*z^2-512*z >= 0`,
    we have `f(a,b,c) = s(a^4b + pa^3b^2 + qa^2b^3 + ab^4 + za^3bc - (p+q+z+2)a^2b^2c) >= 0`.

    Proof: Take `w = z + 8`, `u = 4(2p^2-qw)/(w^2-4pq)`, `v = 4(2q^2-pw)/(w^2-4pq)`,
    and `t = (4pq-w^2)^2/(8(2p+2q+w)(3(p-q)^2+(w-p-q)^2))`,
    then `1 - t = Det/... >= 0`, and we have

    ```
    f(a,b,c) = t*CyclicSum(c(a**2-b**2+u(ab-ac)+v(bc-ab))**2) + (1 - t)*CyclicSum(c(a-b)**4) >= 0.
    ```

    The function solves for `mul * s(a^4b + pa^3b^2 + qa^2b^3 + ab^4 + za^3bc - (p+q+z+2)a^2b^2c)`.
    """
    a, b, c = coeff.gens
    CyclicSum, CyclicProduct = coeff.cyclic_sum, coeff.cyclic_product

    # If z >= -2 we may also use the same decomposition at -2 and
    # add (z+2)*abc*d. Keep the coefficients cleared even when p*q = 9.
    for z0 in (z, -2) if z > -2 else (z,):
        w = z0 + 8
        denom = 8*(2*p+2*q+w)*(3*(p-q)**2 + (w-p-q)**2)
        c1 = w**2 - 4*p*q
        det = denom - c1**2
        if denom <= 0 or det < 0:
            continue
        c2, c3 = 4*(2*p**2-q*w), 4*(2*q**2-p*w)
        kernel = c1*(a**2-b**2) + c2*(a*b-a*c) + c3*(b*c-a*b)
        return Add(
            (mul/denom) * CyclicSum(c*kernel.together()**2),
            (det*mul/denom) * CyclicSum(c*(a-b)**4),
            ((z-z0)*mul/2) * CyclicProduct(a) * CyclicSum((a-b)**2)
        )


#########################################################
#
#                       Hexagon
#
#########################################################

def _structsos_quintic_hexagon(coeff: 'Coeff'):
    """
    Try solving quintics without s(a^5).

    Theorem 1.
    When Det = 64*p^3-16*p^2*q^2+8*p*q*z^2+32*p*q*z-256*p*q+64*q^3-z^4-24*z^3-192*z^2-512*z >= 0,
    we have f(a,b,c) = s(a^4b + pa^3b^2 + qa^2b^3 + ab^4 + za^3bc - (p+q+z+2)a^2b^2c) >= 0.

    Proof: Take w = z + 8, u = 4(2p^2-qw)/(w^2-4pq), v = 4(2q^2-pw)/(w^2-4pq),
    and t = (4pq-w^2)^2/(8(2p+2q+w)(3(p-q)^2+(w-p-q)^2)),
    then 1 - t = Det/... >= 0, and we have
    f(a,b,c) = t*sum c(a^2-b^2+u(ab-ac)+v(bc-ab))^2 + (1 - t)sum c(a-b)^4 >= 0.

    Examples
    --------
    => s(c(a-b)2(a+b-3c)2)

    => s(a4b+a4c+6a3b2+a2b3-9a3bc)-10abcs(a2-ab)

    => s(4a4b+4a4c-8a3b2-29a3bc+8a3c2+21a2b2c)

    => s(a4b+a4c+5a3b2+3a2b3-10a2b2c)-20s(a3bc-a2b2c)

    => s(4a4b+a4c+9a3b2-36a3bc+2a3c2+20a2b2c)

    => s(4a4b+a4c-3a3b2-16a3bc+2a3c2+12a2b2c)

    => s(a4b-3a3b2+6a2b3+3ab4-7a3bc) # doctest:+SKIP

    => s(a4b+7a4c-3a3b2-17a3bc-a3c2+13a2b2c)

    => 2s(a2(a-b)(a2-3bc))-s((a+b-c)(a-b)2(a+b-3/2c)2)

    => s((23(b-a)+31c)(a2-b2+(ab-ac)+2(bc-ab))2) # doctest:+SKIP

    Reference
    -------
    [1] https://artofproblemsolving.com/community/u426077h2246130p17263853
    """
    if coeff((5,0,0)) != 0 or coeff((4,1,0)) < 0 or coeff((1,4,0)) < 0:
        return None
    if coeff((4,1,0)) == 0 or coeff((1,4,0)) == 0:
        return _structsos_quintic_windmill(coeff)

    rem = sum(coeff(_) for _ in [(4,1,0),(3,2,0),(2,3,0),(1,4,0),(3,1,1),(2,2,1)])
    if rem < 0:
        return None

    a, b, c = coeff.gens
    CyclicSum, CyclicProduct = coeff.cyclic_sum, coeff.cyclic_product

    if coeff((4,1,0)) == coeff((1,4,0)):
        # Theorem 1.
        # In this case, there must exist u, v such that
        # f / coeff((4,1,0)) >= s(c(a^2-b^2+u(ab-ac)+v(bc-ab))^2)
        coeff410 = coeff((4,1,0))

        p, q, z = coeff((3,2,0)) / coeff410, coeff((2,3,0)) / coeff410, coeff((3,1,1)) / coeff410
        solution = _solve_quintic_hexagon_pqz(coeff, p, q, z, mul = coeff410)
        if solution is not None:
            return solution + rem * CyclicSum(a**2*b**2*c)

        if not coeff.is_rational:
            return None

        # backup plan:
        # u^2-2v <= p   --->  v <= (u^2-p)/2
        # v^2-2u <= q   --->  (u^2-p)^2/4 - 2u <= q

        eq = coeff.from_list([1, 0, -2*p, -8, p**2 - 4*q], (a,)).as_poly()
        u, v = None, None

        for root in eq.ground_roots():
            if isinstance(root, Rational):
                u = root
                v = (u ** 2 - p) / 2
                if -2 * u * v <= z:
                    break
                u, v = None, None
        if (u is None or v is None) and (not coeff.is_rational):
            return None

        if u is None:
            try:
                for root in nroots(eq, real=True):
                    if -root * (root**2 - p) <= z:
                        direction = 1 if eq.diff().eval(root) <= 0 else -1
                        for u in rationalize_bound(root, direction, compulsory = True):
                            if eq(u) <= 0:
                                v = (u ** 2 - p) / 2
                                if -2 * u * v <= z:
                                    break
                        else:
                            u, v = None, None
            except Exception:
                pass

        if u is not None:
            y = [
                1,
                q - (v **2 - 2 * u),
                (z + 2 * u * v) / 2,
                rem / coeff410
            ]
            if all(_ >= 0 for _ in y):
                y = [_ * coeff410 for _ in y]
                exprs = [
                    CyclicSum(c*(a**2 - b**2 + u*(a*b-a*c) + v*(b*c-a*b))**2),
                    CyclicSum(a**2*b*(b-c)**2),
                    CyclicProduct(a) * CyclicSum((b-c)**2),
                    CyclicProduct(a) * CyclicSum(a*b)
                ]
                return sum_y_exprs(y, exprs)

        # The case must have been solved above.
        # If not, the problem is false.
        return None


    if coeff.is_rational:
        # solve trivial case:
        # Try to represent f(a,b,c) in the form
        # xs(c(a^2-b^2+u(ab-ac)+v(bc-ab))^2) + zs(c(a-b)^4) - ys(c(a^2-b^2+u(ab-ac)+v(bc-ab))(a-b)^2)
        # Then, when y^2 <= 4xz, the result is positive semidefinite.
        y = (coeff((4,1,0)) - coeff((1,4,0))) / 2
        s = (coeff((4,1,0)) + coeff((1,4,0))) / 2 # s = x + z
        x = s / 2 + sqrt(coeff((4,1,0)) * coeff((1,4,0))) / 2
        g, h = coeff((3,2,0)), coeff((2,3,0))
        if isinstance(x, Expr) and not isinstance(x, Rational):
            x = x.n(15)

        # u^2x - 2vx - vy = g => v = (u^2x - g) / (2x + y)
        # v^2x - 2ux + uy = h


        def _compute_uvcoef(u, x, y, s, g):
            # coef is the coefficient of a^3bc
            u = coeff.convert(u)
            v = (u**2*x - g) / (2*x + y)
            coef = -2*u*v*x - 2*u*y + 2*v*y - 8*(s - x)
            return u, v, coef

        def _solve_uvcoef(x, y, g, h, s):
            x = coeff.convert(x)
            eq = coeff.from_list([
                x**3, 0, -2*g*x**2, (-8*x**3 - 4*x**2*y + 2*x*y**2 + y**3), g**2*x - 4*h*x**2 - 4*h*x*y - h*y**2
            ], (a,)).as_poly()

            roots = nroots(eq, method='factor', real = True, nonnegative = True)
            for root in roots:
                _, v, coef = _compute_uvcoef(root, x, y, s, g)
                if coef <= coeff((3,1,1)):
                    return root, v, coef


        params = _solve_uvcoef(x, y, g, h, s)
        if params is not None and not isinstance(x, Rational):
            # perturb x to be slightly smaller
            for x_ in rationalize_bound(x, direction = -1, compulsory = True):
                if x_ < s / 2:
                    continue
                params = _solve_uvcoef(x_, y, g, h, s)
                if params is not None:
                    x = x_
                    break
                params = None

        if params is not None:
            # now that x is rational
            u, v, coef = params

            if isinstance(u, Float) and (not coeff.domain.is_RR):
                direction = -1 if (4*u*x**2*(-g + u**2*x)/(2*x + y)**2 - 2*x + y) > 0 else 1
                for u_ in rationalize_bound(u, direction = direction, compulsory = True):
                    u_, v, coef = _compute_uvcoef(u_, x, y, s, g)
                    if v**2*x - 2*u*x + u*y <= h and coef <= coeff((3,1,1)):
                        u = u_
                        break
                else:
                    u = None

            # print(x, params, u, v, (u**2*x - 2*v*x - v*y), (v**2*x - 2*u*x + u*y))
            if u is not None:
                u, x = coeff.convert(u), coeff.convert(x)
                z = s - x
                _y = [
                    x,
                    z - y**2 / 4 / x,
                    g - (u**2*x - 2*v*x - v*y),
                    h - (v**2*x - 2*u*x + u*y),
                    (coeff((3,1,1)) - (-2*u*v*x - 2*u*y + 2*v*y - 8*(s - x))) / 2,
                    rem
                ]
                if all(_ >= 0 for _ in _y):
                    exprs = [
                        CyclicSum(c*((1-y/(2*x))*a**2-(1+y/(2*x))*b**2+(y/x+u-v)*a*b + v*b*c -u*a*c)**2),
                        CyclicSum(c*(a-b)**4),
                        CyclicSum(b*c**2*(a-b)**2),
                        CyclicSum(a*c**2*(a-b)**2),
                        CyclicProduct(a) * CyclicSum((a-b)**2),
                        CyclicProduct(a) * CyclicSum(a*b)
                    ]
                    return sum_y_exprs(_y, exprs)


    return None
