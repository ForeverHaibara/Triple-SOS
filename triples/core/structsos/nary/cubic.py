from typing import TYPE_CHECKING, Optional


if TYPE_CHECKING:
    from sympy import Expr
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
    zero = coeff.domain.zero
    alpha, beta = axis.get((0,), zero), axis.get((1,), zero)

    from .dense_symmetric import _linear_vandermonde_renderer
    renderer = _linear_vandermonde_renderer(coeff, 2, alpha, beta,
                                            allow_multipliers=True)
    return renderer() if renderer is not None else None
