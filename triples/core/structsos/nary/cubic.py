from math import factorial
from typing import TYPE_CHECKING, Optional, Union

from sympy import Add

if TYPE_CHECKING:
    from sympy import Expr
    from sympy.polys.rings import PolyElement

    from ....utils.expressions import Coeff


def structsos_nary_cubic_symmetric(coeff: "Coeff", real: int = True) -> Optional["Expr"]:
    """Solve a homogeneous symmetric cubic that vanishes at the center.

    The caller supplies a symmetric form in at least three nonnegative variables.

    Examples
    --------
    :: gens = [a,b,c,d,e], sym = "sym", ineqs = [a,b,c,d,e]

    => s(c(a-b)2)

    => s(a(a-b)(a-c))

    => 3s(a(s(a)/s(1)-a)2)+s(c(a-b)2)+14s(a(a-b)(a-c))
    """
    if coeff.nvars < 3 or coeff.total_degree() != 3:
        return None
    axis = coeff.rep.evaluate([(x, coeff.domain.one) for x in coeff.ring.gens[1:]])
    axis, rem = axis.div((axis.ring.gens[0]-1)**2)
    if rem:
        return None
    return _cubic_axis(coeff, axis)


def _cubic_axis(coeff: "Coeff", axis: "PolyElement") -> Optional["Expr"]:
    """The axis quotient is `alpha*z + beta*u`, with u the singleton.

    Averaging a cubic square `x_i*L**2` with L zero on the diagonal gives
    `(n-1)*alpha >= beta` by Cauchy's inequality. The two boundary rays
    below realize equality and beta=0. The remaining ray u needs e1.
    """
    n = coeff.nvars
    zero = coeff.domain.zero
    alpha, beta = axis.get((0,), zero), axis.get((1,), zero)
    try:
        if not (coeff.prove_implicit(alpha) and coeff.prove_implicit(beta)):
            return None
    except TypeError:
        return None

    try:
        native = bool(coeff.prove_implicit((n-1)*alpha-beta))
    except TypeError:
        native = False

    a, b = coeff.gens[:2]
    z = Add(*coeff.gens[2:])
    e1 = Add(*coeff.gens)
    sy = coeff.symmetric_sum
    edge = sy((a-b)**2*z)/(2*factorial(n-1)*(n-2))
    if native:
        star = sy(a*(n*a-e1)**2)/((n-1)**2*factorial(n-1))
        return coeff.to_sympy(beta)*star + coeff.to_sympy(alpha-beta/(n-1))*edge

    # Match e1 times the u ray first on (n-1,1), then on (n-2,2).
    linear = Add(
        sy((a-b)**2*a*b)/(2*factorial(n-2)),
        sy((a-b)**2*((n-2)*a+(n-2)*b-z).together()**2)/(2*factorial(n-1)*(n-2)**2)
    )

    disjoint: Union[int, "Expr"] = 0
    if n >= 4:
        c, d = coeff.gens[2:4]
        disjoint = sy((a-b)**2*(c-d)**2)/(4*(n-2)**2*factorial(n-4))
    return Add(
        coeff.to_sympy(alpha)*edge,
        coeff.to_sympy(beta)*factorial(n-1)*(linear+disjoint)/sy(a)
    )
