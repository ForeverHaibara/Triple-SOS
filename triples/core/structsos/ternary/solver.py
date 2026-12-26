from typing import Union, Dict, Tuple, Optional, TYPE_CHECKING

from sympy import QQ
from sympy.polys.polyerrors import BasePolynomialError

from .sparse import structsos_cyclic_side, structsos_heuristic, structsos_sparse
from .dense_cyclic import structsos_ternary_dense_cyclic
from .dense_symmetric import (
    _structsos_lifted_vr, structsos_trivial_additive, structsos_liftfree_vr,
    structsos_ternary_dense_partial_symmetric,
)
from .low_rank_symmetric import LOW_RANK_DEGREES, SymmetricChart, _structsos_low_rank_symmetric
from .quadratic import structsos_quadratic, structsos_acyclic_quadratic
from .cubic   import structsos_cubic, structsos_acyclic_cubic
from .quartic import structsos_quartic, structsos_acyclic_quartic
from .quintic import structsos_quintic
from .sextic  import structsos_sextic
from .septic  import structsos_septic
from .octic   import structsos_octic
from .nonic   import structsos_nonic
from .decic_symmetric import structsos_decic_symmetric
from .acyclic import structsos_acyclic_sparse

from .acute import structsos_acute

from ..nary.linear import structsos_nary_linear
from ..utils import PolynomialNonpositiveError, PolynomialUnsolvableError, structsos_extract_factors
from ...preprocess.signs import sign_sos
from ....sdp.arithmetic import rep_matrix_from_dict, permute_matrix_rows
from ....utils.expressions import Coeff

if TYPE_CHECKING:
    from sympy import Poly, Expr, Symbol
    from sympy.polys.domains import Domain
    from sympy import MutableDenseMatrix as Matrix

    from ...problem import InequalityProblem


SOLVERS = {
    1: structsos_nary_linear,
    2: structsos_quadratic,
    3: structsos_cubic,
    4: structsos_quartic,
    5: structsos_quintic,
    6: structsos_sextic,
    7: structsos_septic,
    8: structsos_octic,
    9: structsos_nonic,
}

SOLVERS_ACYCLIC = {
    1: structsos_nary_linear,
    2: structsos_acyclic_quadratic,
    3: structsos_acyclic_cubic,
    4: structsos_acyclic_quartic
}

SOLVERS_CONSTRAINED = [
    structsos_acute,
]


def _is_cyclic_mat(M: "Matrix") -> bool:
    if M.shape[0] != M.shape[1]:
        return False
    ddm = M._rep.rep.to_ddm()
    n = M.shape[0]
    for i in range(n):
        for j in range(n):
            if ddm[i][j] != ddm[(i+1)%n][(j+1)%n]:
                return False
    return True


def _expand_squares(
    expr: Optional["Expr"],
    gens: Optional[Tuple["Symbol", ...]] = None,
    domain: Optional["Domain"] = None,
) -> Optional["Expr"]:
    """
    Wisely expand the terms of a nested expression.
    """
    if expr is None:
        return None
    if domain is None:
        domain = QQ

    def replace(x: "Expr") -> "Expr":
        if not x.is_Pow:
            return x
        if x.exp % 2 != 0:
            return x
        base = x.base
        if not base.is_Add:
            return x
        if base.is_polynomial(gens):
            try:
                base = domain.to_sympy(domain.from_sympy(base))
            except (BasePolynomialError, ValueError):
                base = base.expand()
        return base**x.exp

    return expr.replace(lambda x: x.is_Pow and\
        x.exp%2==0 and x.base.is_Add, replace)


@structsos_extract_factors
def _structural_sos_3vars_cyclic(
    coeff: Union["Poly", Coeff, Dict],
    real: int = 1
) -> Optional["Expr"]:
    """
    Internal function to solve a 3-var homogeneous cyclic polynomial
    using structural SOS. It does not check the homogeneous / cyclic
    property of the polynomial to save time.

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

    if 1 <= degree <= 4:
        return SOLVERS[degree](coeff, real=real)

    solution = structsos_sparse(coeff, real=real)
    if solution is not None:
        return solution

    solver = SOLVERS.get(degree)
    if solver is not None:
        solution = solver(coeff, real=real)
        if solution is not None:
            return solution

    if degree < 7:
        return None

    is_sym = coeff.is_symmetric()
    if is_sym and (degree in LOW_RANK_DEGREES):
        chart = SymmetricChart(coeff)
        if degree == 10:
            solution = structsos_decic_symmetric(coeff, chart=chart)
            if solution is not None:
                return solution

        solution = _structsos_low_rank_symmetric(chart)
        if solution is not None:
            return solution

    solution = structsos_cyclic_side(coeff, real=real)
    if solution is not None:
        return solution

    solution = structsos_trivial_additive(coeff, real=real)
    if solution is not None:
        return solution

    # dense
    methods = ()
    if is_sym and degree >= 8:
        methods = (structsos_liftfree_vr, _structsos_lifted_vr)
    elif (not is_sym) and degree >= 7:
        methods = (structsos_ternary_dense_cyclic,)

    for method in methods:
        solution = method(coeff, real=real)
        if solution is not None:
            return solution

    return structsos_heuristic(coeff, real=real)


@structsos_extract_factors
def _structural_sos_3vars_acyclic(
    coeff: Union["Poly", Coeff, Dict],
    real: int = 1
) -> Optional["Expr"]:
    """
    Internal function to solve a 3-var homogeneous acyclic polynomial
    using structural SOS. It does not check the homogeneous / cyclic
    property of the polynomial to save time.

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

    solvers = [
        structsos_acyclic_sparse,
        SOLVERS_ACYCLIC.get(degree),
        structsos_ternary_dense_partial_symmetric,
    ]
    for solver in solvers:
        if solver is None:
            continue
        solution = solver(coeff, real=real)
        if solution is not None:
            return solution


def structural_sos_3vars(
    problem: "InequalityProblem[Poly]"
) -> Optional["Expr"]:
    """
    Main function of structural SOS for 3-var homogeneous polynomials.
    """
    poly = problem.expr
    gens = problem.gens
    ineq_constraints = problem.ineq_constraints
    eq_constraints = problem.eq_constraints

    if len(gens) != 3: # should not happen
        return None
    if poly.domain.is_EX or poly.domain.is_EXRAW:
        return None

    is_hom = poly.is_homogeneous
    if not is_hom: # should not happen
        return None


    # get linear constraints and stack them as a matrix
    nvars = len(gens) # == 3
    linear_ineqs: Dict["Poly", "Expr"] = {k: v for k, v in ineq_constraints.items()
                    if k.total_degree() == 1 and k.coeff_monomial((0,)*nvars) == 0}
    if linear_ineqs:
        dom = next(iter(linear_ineqs)).domain.get_field()
        for ineq in linear_ineqs:
            dom = dom.unify(ineq.domain)
        linear_ineqs = {ineq.set_domain(dom): v for ineq, v in linear_ineqs.items()}
        dod = {i: {m.index(1): v for m, v in ineq.rep.terms()}
               for i, ineq in enumerate(linear_ineqs)}
        mat = rep_matrix_from_dict(dod, (len(dod), nvars), dom)

        if len(mat._rep.to_field().rref()[1]) == nvars:
            # use rref rather DomainMatrix.rank for version compatibility

            if mat.shape[0] == nvars:
                if len(mat._rep.to_dok()) == nvars:
                    # use to_dok rather nnz for version compatibility

                    # permutation matrix
                    # TODO: flip the sign of the entries so
                    # that all entries are nonnegative
                    pass
                else:
                    # change the variables

                    # try to rearrange the matrix so that it is cyclic
                    if not _is_cyclic_mat(mat):
                        mat2 = permute_matrix_rows(mat, [0, 2, 1])
                        if _is_cyclic_mat(mat2):
                            mat = mat2
                            ll = list(linear_ineqs.items())
                            ll[1], ll[2] = ll[2], ll[1]
                            linear_ineqs = dict(ll)

                    if mat._rep.rep.det() != mat._rep.domain.zero:
                        inv_mat = mat._fromrep(mat._rep.inv())
                        dot = lambda u, v: sum(uk * vk for uk, vk in zip(u, v))

                        # try not to change the variables first
                        new_ineqs = {}
                        if all(entry >= 0 for entry in inv_mat):
                            # this implies a, b, c >= 0
                            new_ineqs = {g.as_poly(gens): dot(row, linear_ineqs.values())
                                        for g, row in zip(gens, inv_mat.tolist())}
                        new_problem = problem.new(poly, new_ineqs)
                        solution = structural_sos_3vars(new_problem)
                        if solution is not None:
                            return solution


                        # change the variables
                        new_problem, restore = problem.transform(
                            {g: dot(row, gens) for g, row in zip(gens, inv_mat.tolist())},
                            {g: dot(row, gens) for g, row in zip(gens, mat.tolist())}
                        )
                        new_problem = new_problem.remove_redundancy().polylize()
                        solution = restore(structural_sos_3vars(new_problem))

                        if solution is not None:
                            if all(con.is_polynomial(gens) for con in problem.ineq_constraints.values()):
                                solution = _expand_squares(
                                    solution, gens, domain=poly.domain.unify(dom))
                        return solution
            else:
                # TODO: handle the case when mat.shape[0] > 3:
                # e.g., use LP to determine the active linear constraints
                pass


    # check whether the variables are in the nonnegative orthant
    signs = problem.get_symbol_signs()
    is_pos = lambda x: (x is not None) and x >= 0
    r_plus = all(is_pos(signs.get(x, (-1, -1))[0]) for x in poly.gens)

    if (not r_plus) and poly.total_degree() % 2 == 1:
        # TODO: try to disprove the problem
        return None


    coeff_poly = Coeff(poly)
    is_cyc = coeff_poly.is_cyclic()
    func = _structural_sos_3vars_cyclic if is_cyc\
        else _structural_sos_3vars_acyclic

    try:
        param_real = 1 if r_plus else 2
        solution = func(coeff_poly, real = param_real)
    except (PolynomialNonpositiveError, PolynomialUnsolvableError):
        return None

    if solution is not None:

        ####################################################################
        # replace assumed-nonnegative symbols with inequality constraints
        ####################################################################
        return sign_sos(solution, signs)


    if len(ineq_constraints) or len(eq_constraints):
        for solver in SOLVERS_CONSTRAINED:
            solution = solver(problem)
            if solution is not None:
                return solution
