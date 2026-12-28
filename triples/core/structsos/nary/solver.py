from typing import TYPE_CHECKING, Callable, Dict, Optional, Union

from .cubic import structsos_nary_cubic_symmetric
from .dense_symmetric import nary_dense_symmetric, structsos_nary_dense_partial_symmetric
from .linear import structsos_nary_linear
from .quadratic import structsos_nary_quadratic
from .quartic import structsos_nary_quartic_symmetric
from ..utils import structsos_extract_factors
from ...preprocess.signs import sign_sos
from ....utils.expressions import Coeff

if TYPE_CHECKING:
    from sympy import Expr, Poly

    from ...problem import InequalityProblem

SOLVERS = {
    1: structsos_nary_linear,
    2: structsos_nary_quadratic,
}

SOLVERS_SYMMETRIC: Dict[int, Callable[..., Optional["Expr"]]] = {
    **SOLVERS,
    3: structsos_nary_cubic_symmetric,
    4: structsos_nary_quartic_symmetric,
}

@structsos_extract_factors
def _structural_sos_nary_symmetric(
    coeff: Union["Poly", Coeff, Dict],
    real: int = 1
) -> Optional["Expr"]:
    """
    Internal function to solve an n-var homogeneous symmetric polynomial using structural SOS.
    It does not check the homogeneous / cyclic property of the polynomial to save time.

    Parameters
    ----------
    coeff : Union["Poly", Coeff, Dict]
        The polynomial to solve.
    real : int, optional
        If 2, it demands only solutions with variables in R.
        If 1, it demands solutions with variables in R in prior.
        If 0, it demands solutions with variables in R+.

        The parameter `real` is only a heuristic rather
        than a strict enforcement. The main entry will
        validate the final solution.
    """
    if not isinstance(coeff, Coeff):
        coeff = Coeff(coeff)

    degree = coeff.total_degree()
    if degree % 2 == 1 and real >= 2:
        return None

    solver = SOLVERS_SYMMETRIC.get(degree)
    if solver is not None:
        solution = solver(coeff, real=real)
        if solution is not None:
            return solution
    if degree >= 3:
        return nary_dense_symmetric(coeff, real=real)
    return None

@structsos_extract_factors
def _structural_sos_nary_general(
    coeff: Union["Poly", Coeff, Dict],
    real: int = 1
) -> Optional["Expr"]:
    if not isinstance(coeff, Coeff):
        coeff = Coeff(coeff)
    degree = coeff.total_degree()
    if degree % 2 == 1 and real >= 2:
        return None

    solver = SOLVERS.get(degree)
    if solver is not None:
        return solver(coeff, real=real)
    if degree >= 3:
        return structsos_nary_dense_partial_symmetric(coeff, real=real)
    return None


def structural_sos_nary(
    problem: "InequalityProblem[Poly]"
) -> Optional["Expr"]:
    """
    Main function of structural SOS for n-var homogeneous polynomials.
    """
    poly = problem.expr

    if not poly.is_homogeneous: # should not happen
        raise ValueError("structural_sos_nary only supports homogeneous polynomials.")

    signs = problem.get_symbol_signs()
    is_pos = lambda x: (x is not None) and x >= 0
    r_plus = all(is_pos(signs.get(x, (-1, -1))[0]) for x in poly.gens)

    if (not r_plus) and poly.total_degree() % 2 == 1:
        # TODO: try to disprove the problem
        return None

    coeff = Coeff(poly)
    solution = None
    func = None
    if coeff.is_symmetric():
        func = _structural_sos_nary_symmetric
    else:
        func = _structural_sos_nary_general

    solution = func(coeff, real = 1)

    if solution is None:
        return None

    ####################################################################
    # replace assumed-nonnegative symbols with inequality constraints
    ####################################################################
    solution = sign_sos(solution, signs)
    return solution
