"""Real symmetric decics with a fourth, fourth and double root on the axis."""
from typing import TYPE_CHECKING

from .low_rank_symmetric import SymmetricChart
from ..utils import congruence_solve
from ....utils import CyclicSum


if TYPE_CHECKING:
    from typing import Optional

    from sympy.polys.rings import PolyElement

    from .utils import Coeff


def _symmetric_quadratic(chart: SymmetricChart, rows, basis):
    """Combine each Gram row in the polynomial ring before printing its square."""
    def square(row):
        weights = row._rep.to_list()[0]
        f = sum(p.mul_ground(z) for p, z in zip(basis, weights))
        return chart.symmetric(f)**2

    return congruence_solve(chart.coeff.as_matrix(rows, (len(rows),)*2), square)


def _as_expr(p: 'PolyElement'):
    if len(p) <= 3 and p == sum(p.ring.gens).mul_ground(p.LC):
        a, b, c = p.ring.symbols
        return p.ring.domain.to_sympy(p.LC) * CyclicSum(a, (a,b,c))
    return p.as_expr()


def structsos_decic_symmetric(coeff: 'Coeff', chart: 'Optional[SymmetricChart]' = None):
    """Try a symmetric decic whose axis has two quadruple roots and a double root."""
    if coeff.total_degree() != 10 or not coeff.is_symmetric():
        return None
    if chart is None:
        chart = SymmetricChart(coeff)
    return _structsos_decic_symmetric(chart)


def _structsos_decic_symmetric(chart: 'SymmetricChart'):
    """Reduce a symmetric decic with a prescribed axis to a two-parameter family.

    Put `p=a+b+c`, `W=p^2-3(ab+bc+ca)`, `V=(3a-p)(3b-p)(3c-p)/2`.
    On `W=1` write `x=p`, `v=V`, so `E=W^3-V^2=1-v^2` vanishes on the
    axes. Match `F(x,1)=scale*(sx-1)^4*(sx+2)^2`. After dividing by
    `scale` and replacing `x` by `x/s` the axis is the square of
    `J=x^3-3x+2v` at `v=1`. Parity gives the opposite axis as well.

    Thus `F=J^2+E*R`. Split off `E*(d*(1-x^2/4)^2+e*x^2/4)` where
    `d=R(0,0)` and `e=R(-2,1)`. This sufficient step leaves exactly
    `G=J^2+xE*(-alpha*J+beta*K)` with `K=x+2v`. Interpolate the two
    endpoint certificates at fixed `beta` using a common multiplier.
    The real nonnegativity region of `G` is
    ```
        0 <= beta <= 9:   (alpha-beta/9)^2 <= 16*beta/9
        beta >= 9:        beta-4*sqrt(beta) <= alpha <= 2*sqrt(beta)-1.
    ```

    Examples
    --------
    => 4p(a2)s(a2-ab)2+s(a)p(a-b)2s(a3-a2b-a2c-2/3abc)

    => 16p(a2)s(a2-ab)2+s(a)2p(a-b)2s(a2-2ab)

    => 4p(a2)s(a2-ab)2+s(a)p(a-b)2(16s(a(a-b)(a-c))/9-7abc)

    => 9p((a+b)2)s(a2-ab)2-4p(a-b)2s(a)2s(ab)

    => 4p(a2)s(a2-ab)2+p(a-b)2(s(a)(23s(a(a-b)(a-c))/9-8abc)+(4s(a2-ab)-s(a)2)2+s(a)2s(a2-ab))
    """
    coeff, g = chart.coeff, chart.g
    field = coeff.domain
    x, v = g.ring.gens
    axis = g.evaluate(v, field.one)
    # On (a,1,1) we have x=(a+2)/(a-1). The fourth and double
    # roots in this coordinate must be 1/s and -2/s, respectively.
    scale = axis.get((0,), field.zero)/4
    if not (coeff.wrap(scale) > 0):
        return None
    s = -axis.get((1,), field.zero)/(12*scale)
    if not s:
        return None
    y = x.drop(v).mul_ground(s)
    if axis != ((y-1)**4*(y+2)**2).mul_ground(scale):
        return None
    g = g.ring.from_dict({(i, j): z/(scale*s**i) for (i, j), z in g.items()})
    R, err = (g-(x**3-3*x+2*v)**2).div(1-v**2)
    if err:
        return None
    d = R.get((0, 0), field.zero)
    e = R.evaluate(v, field.one).evaluate(0, -2*field.one)
    if not (coeff.wrap(d) >= 0 and coeff.wrap(e) >= 0):
        return None
    # R - d*(1-x^2/4)^2 - e*x^2/4 = x*(-alpha*J + beta*K).
    alpha = d/16 - R.get((4, 0), field.zero)
    beta = alpha + R.get((1, 1), field.zero)/2
    if not (coeff.wrap(beta) >= 0):
        return None

    expr = coeff.to_sympy
    p, W, V, E = chart.p.mul_ground(s), chart.W, chart.V, chart.E_expr
    J = p**3 - 3*p*W + 2*V
    K = p*W + 2*V
    extra = E*(expr(d)*chart.symmetric(W-p**2/4)**2 + expr(e)*_as_expr(p)**2*chart.W_expr/4)
    if not beta:
        if not alpha:
            return expr(scale)*((chart.W_expr*chart.symmetric(J))**2 + extra)
        return None
    if coeff.wrap(beta) <= 9:
        k, h = 4*beta/9, (alpha-beta/9)/2
        if not (coeff.wrap(k-h**2) >= 0):
            return None
        # Interpolate the two boundary norms using their first two moments.
        D = 6*k
        a, b = 8*k-D*k/4, 8*k-D*k/2
        alt = _symmetric_quadratic(chart, [[a, b], [b, 8*k]], [J-K, K])
        if alt is None:
            return None
        A = (p*(W**2+p*V/2)).mul_ground(D) - (W*J).mul_ground(2*h)
        B = (p*J).mul_ground(2*h) - (p*K).mul_ground(D/2)

        rhs = (chart.norm(A, B) + E*alt + chart.symmetric(J)**2 * (
            expr(2*k)*chart.symmetric(K)**2 + expr(4*(k-h**2))*chart.norm(-W, p)))
        content, _rhs = rhs.as_content_primitive()
        if content >= 0: # might be false for AlgebraicFields?
            rhs = _rhs
        else:
            content = 1
        sol = (content/expr(D))*rhs/(_as_expr(p)**2+2*chart.W_expr)
    else:
        sol = _decic_quartic_multiplier(chart, p, J, K, alpha, beta)
        if sol is None:
            return None
    return expr(scale)*(sol + extra)


def _decic_quartic_multiplier(chart: SymmetricChart, p: 'PolyElement', J: 'PolyElement',
                               K: 'PolyElement', alpha, beta):
    """Use a common quartic multiplier for both endpoints at fixed beta.

    Here `p` includes the axis stretch and `J=p^3-3pW+2V`, `K=pW+2V`.
    Work modulo `c^2-beta`. The two Gram matrices act on
    `[p^2 W J,p V J,W^2 J,p E]` and `sqrt(E)*[p J,p K]`. Reducing their
    entries *before* sampling c preserves the identity at every sample.
    """
    coeff = chart.coeff
    field = coeff.domain
    W, E = chart.W, chart.W**3-chart.V**2
    if not (coeff.wrap(4*beta-(alpha+1)**2) >= 0 and
            coeff.wrap(16*beta-(beta-alpha)**2) >= 0):
        return None

    c, = coeff.ring.drop(0, 1).gens
    modulus = c**2-beta
    z = (beta+3)/16
    g = (c-z)/beta
    ell = (c-beta+(beta-1)*z)/beta
    a = ell+2-4*g

    def gram(b, f, h):
        # Pull back the 3x3 form along [I | h].
        rows = [[g, 0, b], [0, f, ell], [b, ell, 1]]
        last = [sum(t*y for t, y in zip(row, h)) for row in rows]
        return [row+[t] for row, t in zip(rows, last)] + [last+[sum(t*y for t, y in zip(last, h))]]

    # alpha = 2c-1
    b = (-(2*c+beta)/2+(c+1)*z)/beta
    f = 2-c/beta+(1-2*c+beta)*z/beta
    P = gram(b, f, [1-beta, 1+c, 1-c])
    R = [[z, -c*z], [-c*z, beta*z]]
    # alpha = beta-4c
    Q = gram((ell+4-c)/2, c-2-4*g, [0, 0, 2*c])
    o = (c-2)*(1-(c-2)*g)
    t = -c*(c-2)*(ell-2*g)/2
    T = [[o, t], [t, (ell-g+1)*beta]]

    # Keep the common denominator as a factor of the multiplier.
    # At the tip both endpoints coincide, so take just the upper one.
    upper, lower = 4*c-beta+alpha, 2*c-1-alpha
    if 36*beta == (beta+1)**2:
        upper, lower = c.ring.one, c.ring.zero
    den = upper+lower

    def mix(A, B):
        return [[(upper*x+lower*y) % modulus for x, y in zip(row, col)]
                for row, col in zip(A, B)]

    P, R = mix(P, Q), mix(R, T)
    multiplier = [(den*x) % modulus for x in (1, ell, a, g)]

    def samples():
        # At a boundary sqrt(beta) belongs to the ground field. In the
        # interior both matrices are positive definite near sqrt(beta).
        for t in ((alpha+1)/2, (beta-alpha)/4):
            if t**2 == beta and coeff.wrap(t) > 0:
                yield t
                return
        lo, hi = 2*field.one, 6*field.one
        while True:
            t = (lo+hi)/2
            if t == lo or t == hi:
                return
            yield t
            if coeff.wrap(t**2-beta) > 0:
                hi = t
            elif coeff.wrap(t**2-beta) < 0:
                lo = t
            else:
                return

    tr_basis = [p**2*W*J, p*chart.V*J, W**2*J, p*E]

    def solve(matrix, basis, t):
        rows = [[f.evaluate(0, t) for f in row] for row in matrix]
        return _symmetric_quadratic(chart, rows, basis)

    for t in samples():
        m, l0, a0, g0 = (f.evaluate(0, t) for f in multiplier)
        if not (coeff.wrap(m) > 0 and coeff.wrap(g0) > 0 and coeff.wrap(m*a0-l0**2) >= 0):
            continue
        alt = solve(R, [J, K], t)
        if alt is None:
            continue
        tr = solve(P, tr_basis, t)
        if tr is not None:
            expr = coeff.to_sympy
            M = (expr(m)*chart.norm(p.mul_ground(l0/m), coeff.ring.one)
                 + expr(a0-l0**2/m)*_as_expr(p)**2*chart.W_expr + expr(g0)*_as_expr(p)**4)
            return (tr + chart.E_expr*_as_expr(p)**2*alt)/M
