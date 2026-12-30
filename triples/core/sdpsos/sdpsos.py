from importlib import import_module
from time import perf_counter
from typing import (
    Union, Optional, List, Tuple, Dict, Callable,
    Generator, Any, TYPE_CHECKING
)

from sympy import Integer, ZZ, QQ, RR
from sympy import MutableDenseMatrix as Matrix

from .qmodule import get_qmodule_list
from .sos import SOSPoly
from ..preprocess import ProofNode, ProofTree, SolvePolynomial
from ..preprocess.affine import find_conic_combination
from ...utils import MonomialManager, clear_polys_by_symmetry
from ...sdp import ArithmeticTimeout
from ...sdp.rationalize import SDPRationalizeError, DualRationalizer
from ...sdp.arithmetic import rep_matrix_from_dict

if TYPE_CHECKING:
    from sympy import Poly, Expr
    from sympy.combinatorics import PermutationGroup
    from ..problem import InequalityProblem
    from ..solution import Solution
    from ...utils import Root


class _lazy_iter:
    """A wrapper for recyclable iterators but initialized when first called."""
    def __init__(self, initializer: Callable[[], Any]):
        self._initializer = initializer
        self._iter = None
    def __iter__(self):
        if self._iter is None:
            self._iter = self._initializer()
        return iter(self._iter)

def _lazy_find_roots(problem, verbose=False):
    poly = problem.expr
    time1 = perf_counter()
    if not poly.domain.is_Exact:
        return []
    roots = problem.find_roots()
    if verbose:
        print(f"Time for finding roots num = {len(roots):<6d}     : {perf_counter() - time1:.6f} seconds.")
    return roots


def _vector_complement(row: Matrix):
    """
    Vector `row` is of shape (1, n).
    Returns (A, b) such that
    * A is of shape (n, n - 1), full rank, SPARSE, and `row @ A == 0`.
    * b is of shape (n, 1) and `row @ b == 1`.
    """
    rep = row._rep.to_field()
    dok = rep.to_dok()
    if len(dok) == 0:
        raise ValueError("No poly_qmodule key found in child SDP.")
    items = list(dok.items())
    (_, nz), v = items[-1]

    n = row.shape[1]
    one = rep.domain.one
    A = {i: {i: one} for i in range(nz)}
    A.update({i: {i - 1: one} for i in range(nz + 1, n)})
    Anz = {}
    for (_, k), v2 in items[:-1]:
        Anz[k - int(k > nz)] = -v2 / v
    A[nz] = Anz
    A = rep_matrix_from_dict(A, (n, n-1), rep.domain)

    b = {nz: {0: one / v}}
    b = rep_matrix_from_dict(b, (n, 1), rep.domain)
    return A, b


def _is_infeasible(
    poly: "Poly",
    qmodule: List["Poly"],
    ideal: Union[list, dict],
    perm_group: "PermutationGroup",
) -> bool:
    """
    Check if the problem is trivially infeasible. Returns True if infeasible.
    """
    if poly.is_zero:
        return False
    if len(qmodule) == 0 and len(ideal) == 0:
        return True

    nvars = len(poly.gens)
    if len(ideal) == 0:
        # Opposite signs can cancel the highest powers of a variable.
        if all(g.is_monomial and g.LC() > 0 for g in qmodule):
            qmodule_m = [_.monoms()[0] for _ in qmodule]
            # if the poly has odd degree on some var, but all monomials are even up to permutation,
            # then the poly is not SOS
            odd_degree_vars = [i for i in range(nvars) if poly.degree(i) % 2 == 1]
            for i in odd_degree_vars:
                for i2 in perm_group.orbit(i):
                    if any(m[i2] % 2 == 1 for m in qmodule_m):
                        # odd degree monomial found -> okay
                        break
                else:
                    return True
    return False


class SDPSOSSolver(ProofNode):
    """
    Solve a constrained polynomial inequality problem using semidefinite programming (SDP).

    Although the theory of numerically solving sum-of-squares problems using SDP is well established,
    there are certain limitations in practice. One of the most significant concerns is that we
    require an accurate, rational solution rather than a numerical one. If the SDP is strictly feasible
    and has strictly positive definite solutions, then a rational solution can be obtained by
    rounding an interior solution. See [1]. However, if the solution is semipositive definite,
    it is generally difficult or sometimes impossible to round it to a rational solution. A useful
    approach is to use the LLL algorithm to detect the nullspace of the semidefinite matrices [2].

    ### Facial Reduction

    To handle weakly feasible cases, it is necessary to compute the low-rank feasible set of the
    SDP in advance and solve the SDP on this subspace. This process is known as the facial reduction.
    For example, consider Vasile's inequality `(a^2+b^2+c^2)^2 - 3*(a^3*b+b^3*c+c^3*a) >= 0`.
    Up to scaling, there are four equality cases. If this inequality can be written in the
    semidefinite form `x'Mx`, then `x'Mx = 0` at these four points. This implies that `Mx = 0`
    for these four vectors. As a result, the semidefinite matrix `M` lies in a subspace orthogonal
    to these four vectors. We can assume `M = QSQ'`, where `Q` is the nullspace of the four
    vectors`x`, and solve the SDP with respect to `S`. Currently, the low-rank subspace is computed
    heuristically by finding the equality cases of the inequality. Note that SOS that exploits
    term-sparsity through the Newton polytope is also a special case of facial reduction.

    ### Symmetry

    Symmetry is often exploited in SOS problems. Assume the problem `F >= 0` is invariant
    under the symmetry group `G`. Then it without loss of generality to assume the solution
    is symmetric under `G`, e.g., `F = Σ_i Σ_{G} qmodule_i * SOS_i` for a constrained SOS
    problem. For each qmodule, if it is invariant under `H` where `H` is a subgroup of `G`,
    then it can be assumed that the `SOS_i` is also invariant under `H`. The positive
    semidefinite matrix `S` associated with `SOS_i` is then commutative with a set of
    permutation matrices `P_{H}`. Since `P_{H}` is a representation of `H` and can be
    block-diagonalized via some orthogonal matrix `Q` [3]. Then positive semidefinite `S`
    is also block-diagonalized by `Q` and this reduces the SDP to smaller blocks.


    This class provides a node to solve inequality problems using SDPSOS. For more flexible or
    low-level usage, such as manipulating the Gram matrices, please use `SOSPoly`.

    References
    ----------
    [1] Helfried Peyrl and Pablo A. Parrilo. 2008. Computing sum of squares decompositions with
    rational coefficients. Theor. Comput. Sci. 409, 2 (December, 2008), 269-281.

    [2] David Monniaux. (2010). On using sums-of-squares for exact computations without strict
    feasibility. hal-00487279.

    [3] Gatermann, K., & Parrilo, P.A. (2002). Symmetry groups, semidefinite programs,
    and sums of squares. Journal of Pure and Applied Algebra, 192, 95-128.


    Parameters
    ----------
    lift_degree_limit: int
        The maximum degree of a variable denominator. Default is 2.
    direct_degree_limit: Optional[int]
        For nonhomogeneous problems, try direct SOS certificates up to this
        total degree before searching for denominators. By default only the
        degree of the target is tried. The initial degree is always included.
    reduce_qmodule: bool
        Use a verified affine representation of 1 to reduce product families.
        Requires the trivial generator. Default is False.
    wedderburn: bool
        Whether to use the wedderburn decomposition. Defaults to True.
    dof_limit: int
        The maximum degree of freedom of the SDP. When it exceeds `dof_limit`,
        the node will be pruned. This prevents crash in external SDP solvers. Default is 7000.
    solver: str
        The numerical SDP solver to use. When set to None, it is automatically selected. Default is None.
    allow_numer: int
        Whether to allow inexact numerical solution. This is useful when it fails to obtain an
        exact solution by rationalization.
    preordering: str
        The preordering method for extending the generators of the quadratic module. It can be
        'none', 'linear', 'linear-progressive'. Default is 'linear-progressive'.
    unstable_eig_threshold: Optional[float]
        Optional early stop after rationalization failure if the smallest
        eigenvalue exceeds this threshold. By default, continue the search.
    normalize: bool
        Use automatic normalization before solving SDP. Default is True.
    retry_relaxation: float
        Positive amount of PSD relaxation for a numerical retry after a stalled
        solve. The candidate is verified against the original SDP. Default is 0.
    recovery_rounds: int
        Maximum number of retries on certified faces per SDP. Use 0 to disable
        these retries. Default is 2.
    verbose: bool
        Whether to print the progress. Default is False.
    """
    default_configs = {
        "lift_degree_limit": 2,
        "direct_degree_limit": None,
        "reduce_qmodule": False,
        "wedderburn": True,
        "dof_limit": 7000,
        "solver": None,
        "allow_numer": 0,
        "solve_kwargs": {},
        "ineq_constraints_with_trivial": True,
        "preordering": "linear-progressive",
        "unstable_eig_threshold": None,
        "normalize": True,
        "retry_relaxation": 0.,
        "recovery_rounds": 2,
        "verbose": False,
    }

    problem: "InequalityProblem[Poly]"
    _wrapped_problem: Tuple["InequalityProblem[Poly]", Any]
    _symmetry: MonomialManager
    _has_unit_relation: bool = False
    _complexity_models = True

    def _check_unit_relation(self, configs) -> bool:
        """Only affine terms fit the single spare degree of an odd remainder."""
        if (not configs['reduce_qmodule'] or not configs['ineq_constraints_with_trivial']
                or configs['preordering'] == 'none' or self.problem.is_homogeneous):
            return False
        problem = self._wrapped_problem[0]
        cone = [p for p in problem.ineq_constraints if p.total_degree() == 1]
        span = [p for p in problem.eq_constraints if p.total_degree() == 1]
        if not cone or all(p.is_homogeneous for p in cone + span):
            return False

        # Exclude SciPy's lazy import from the optional search budget.
        import_module('scipy.optimize')
        remaining = configs['expected_end_time'] - perf_counter()
        try:
            unit = find_conic_combination(
                problem.expr.one, cone, span, time_limit=min(0.25, remaining * 0.1))
        except ArithmeticTimeout:
            if perf_counter() >= configs['expected_end_time']:
                raise
            unit = None
        if configs['verbose']:
            if unit is None:
                print("No unit relation found")
            else:
                cone_terms, span_terms = unit
                terms = [f"({c})*({p.as_expr()})" for p, c in cone_terms + span_terms]
                print("Unit relation = 1 = " + " + ".join(terms))
        return unit is not None

    def _prepare_qmodule(self, degree: int, lift_degree: int, configs) -> Generator:
        from ..structsos.utils import zip_longest

        problem = self._wrapped_problem[0]
        poly = problem.expr
        eq_constraints = problem.eq_constraints
        symmetry = self._symmetry

        check_time = ArithmeticTimeout.make_checker(configs['expected_end_time'] - perf_counter())

        def qm(degree, has_unit_relation):
            return get_qmodule_list(
                poly, problem.ineq_constraints.items(), degree=degree,
                ineq_constraints_with_trivial=configs['ineq_constraints_with_trivial'],
                preordering=configs['preordering'],
                is_homogeneous=self.problem.is_homogeneous,
                has_unit_relation=has_unit_relation,
                time_limit=check_time,
            )

        numerators = qm(degree, self._has_unit_relation)
        # Avoid rewriting a denominator modulo the ideal.
        denominator_unit = self._has_unit_relation and not eq_constraints
        denominators = qm(lift_degree, denominator_unit) if lift_degree else (None,)
        for qmodule, poly_qmodule in zip_longest(numerators, denominators):
            check_time()
            if lift_degree and not poly_qmodule:
                continue
            qmodule_tuples = clear_polys_by_symmetry(qmodule, poly.gens, symmetry)
            qmodule = [e[0] for e in qmodule_tuples]
            if not qmodule and not eq_constraints and not poly.is_zero:
                continue
            # This test concerns f itself. It does not apply to f times
            # a polynomial whose coefficients are still unknown.
            if not lift_degree and _is_infeasible(poly, qmodule, eq_constraints, symmetry.perm_group):
                continue

            poly_qmodule_tuples = None
            if poly_qmodule:
                poly_qmodule_tuples = clear_polys_by_symmetry(poly_qmodule, poly.gens, symmetry)
            if configs["verbose"]:
                print(f"Degree = {degree}, Lift Degree = {lift_degree}")
                if poly_qmodule_tuples:
                    print(f"Numerator Qmodule = {[p.as_expr() for p in qmodule]}")
                    print(f"Denominator Qmodule = {[p.as_expr() for p, _ in poly_qmodule_tuples]}")
                else:
                    print(f"Qmodule = {[p.as_expr() for p in qmodule]}")
                print(f"Ideal   = {[p.as_expr() for p in eq_constraints]}")
            if poly_qmodule_tuples:
                poly_qmodule_tuples = [(k * -poly, v) for k, v in poly_qmodule_tuples]
            yield qmodule_tuples, poly_qmodule_tuples


    def _create_lifted_sos_problem(self,
        qmodule: List["Poly"],
        ideal: List["Poly"],
        poly_qmodule: Optional[List["Poly"]] = None,
        degree: int = 0,
        configs: dict = {},
    ) -> SOSPoly:
        poly = self.problem.expr

        roots = _lazy_iter(lambda: _lazy_find_roots(self.problem, configs['verbose']))
        # roots = self.problem.find_roots()
        symmetry = self._symmetry

        if poly_qmodule is None:
            sos = SOSPoly(poly, poly.gens,
                qmodule = qmodule, ideal = ideal,
                symmetry = symmetry.perm_group, roots = roots, degree=degree,
                is_homogeneous=self.problem.is_homogeneous,
            )
        else:
            sos = SOSPoly(poly.zero, poly.gens,
                qmodule = qmodule + poly_qmodule, ideal = ideal,
                symmetry = symmetry.perm_group, roots = roots, degree=degree,
                # The zero target represents N - F*D, whose degree is known here.
                is_homogeneous=self.problem.is_homogeneous,
            )
        sos.construct(
            wedderburn=configs['wedderburn'],
            verbose=configs['verbose'],
            time_limit=configs['expected_end_time'] - perf_counter()
        )

        dof = sos.sdpp.dof
        if dof > configs["dof_limit"]:
            # XXX: the error will be caught,
            # but perhaps we shall use other errors
            raise MemoryError(f"Current dof = {dof} > dof_limit = {configs['dof_limit']}")

        if poly_qmodule is not None:
            time0 = perf_counter()
            self._constrain_poly_qmodule(sos, len(qmodule), len(poly_qmodule))
            if configs["verbose"]:
                print("Time to constrain poly_qmodule          :"\
                      + f" {perf_counter() - time0:.6f} seconds. Dof = {sos.sdpp.dof}")

        return sos

    def _constrain_poly_qmodule(self, sos: SOSPoly, q1: int, q2: int):
        """
        The SDP is homogeneous in each variable when poly_qmodule is not None.
        This constrains the sum of the diagonals of the matrices associated
        with the poly_qmodule to be constant.
        """
        sdp = sos.sdpp
        dof = sdp.dof

        if dof == 0:
            # cannot happen
            raise ValueError("Zero dof")

        # keys = [(sos, i) for i in range(q1, q1 + q2)]

        def _is_poly_qmodule_key(key):
            """
            Check recursively a tuple whether it startswith
            (sos, i) where i is in the range [q1, q1 + q2).
            """
            if isinstance(key, tuple):
                if len(key) == 2 and (key[0] is sos) \
                    and isinstance(key[1], int) and q1 <= key[1] < q1 + q2:
                    return True
                if len(key):
                    return _is_poly_qmodule_key(key[0])
                return False
            return False

        row = Matrix.zeros(1, dof)
        # const = 0
        for key in sdp._x0_and_space.keys():
            if not _is_poly_qmodule_key(key):
                continue
            size = sdp.get_size(key)
            x0, space = sdp._x0_and_space[key]
            for i in range(size):
                # the diagonal element is in the i*(size+1)th row
                row = row + space[i*(size+1),:]
                # const += x0[i*(size+1), 0]

        A, b = _vector_complement(row)
        sdpp = sdp.constrain_affine(A, b)

        return sdpp


    def _explore_degree(self, degree: int, lift_degree: int, configs):
        eq_constraints = self._wrapped_problem[0].eq_constraints
        verbose = configs["verbose"]
        unstable_eig_threshold = configs["unstable_eig_threshold"]
        ideal = list(eq_constraints.keys())
        for qmodule_tuples, poly_qmodule_tuples in self._prepare_qmodule(degree, lift_degree, configs):
            qmodule = [e[0] for e in qmodule_tuples]
            poly_qmodule = [e[0] for e in poly_qmodule_tuples] if poly_qmodule_tuples else None

            time0 = perf_counter()
            sos_problem = None
            # now we solve the problem
            try:
                sos_problem = self._create_lifted_sos_problem(
                    qmodule, ideal, poly_qmodule,
                    degree=degree, configs=configs
                )

                sdp_sol = sos_problem.solve(verbose=verbose,
                    solver=configs["solver"],
                    time_limit=configs['expected_end_time'] - perf_counter(),
                    allow_numer=configs['allow_numer'],
                    normalize=configs['normalize'],
                    retry_relaxation=configs['retry_relaxation'],
                    recovery_rounds=configs['recovery_rounds'],
                    kwargs=configs['solve_kwargs']
                )

                if sdp_sol is not None:
                    if verbose:
                        print(f"Time for solving SDP{' ':20s}: {perf_counter() - time0:.6f}"
                              f" seconds. \033[32mSuccess\033[0m.")
                    self._as_solution(
                        sos_problem,
                        qmodule=dict(enumerate([e[1] for e in qmodule_tuples])),
                        ideal=dict(enumerate(eq_constraints.values())),
                        poly_qmodule=dict(
                            enumerate([e[1] for e in poly_qmodule_tuples], start=len(qmodule)))\
                                if poly_qmodule_tuples else None,
                        configs=configs
                    )
                    return

            except Exception as e:
                if verbose:
                    print(f"Time for solving SDP{' ':20s}: {perf_counter() - time0:.6f}"
                           f" seconds. \033[31mFailed with exceptions\033[0m.")
                    print(f"{e.__class__.__name__}: {e}")
                if isinstance(e, (ArithmeticTimeout, MemoryError)):
                    # do not try further
                    self.state = -1
                    self.finished = True
                    break
                elif (unstable_eig_threshold is not None and sos_problem is not None
                      and isinstance(e, SDPRationalizeError)):
                    y = e.y
                    if y is not None:
                        dr = DualRationalizer(sos_problem.sdpp)
                        # y[:-1] to discard the eigenvalue relaxation,
                        # see source code in SDPProblem.solve
                        mineig = dr.mineig(y[:-1])
                        if mineig > unstable_eig_threshold:
                            # we think that it is numerically unstable
                            self.state = -1
                            self.finished = True
                            break

                continue

    def _as_solution(self,
        sos: SOSPoly,
        qmodule: Dict[int, "Expr"],
        ideal: Dict[int, "Expr"],
        poly_qmodule: Optional[Dict[int, "Expr"]] = None,
        configs: dict = {}
    ):
        def inject_zeros(d, keys):
            if not keys: return d
            d = d.copy()
            for key in keys:
                d[key] = Integer(0)
            return d

        solution = sos.as_solution(
            qmodule=inject_zeros(qmodule, poly_qmodule),
            ideal=ideal,
        ).solution

        if poly_qmodule:
            denom = sos.as_solution(
                qmodule=inject_zeros(poly_qmodule, qmodule),
                ideal={k: Integer(0) for k in ideal.keys()}
            ).solution

            solution = solution / denom

        cons_restoration = self._wrapped_problem[1]
        solution = cons_restoration(solution)

        self.problem.solution = solution
        return solution


    def explore(self, configs):
        if self.state < 0:
            return

        configs['expected_end_time'] = perf_counter() + configs['time_limit']

        nvars = len(self.problem.expr.gens)
        if self.state == 0:
            poly = self.problem.expr
            if nvars < 1 or (not self.problem.reduce(lambda p: p.domain in (ZZ, QQ, RR), all)):
                self.state = -1
                self.finished = True
                return None

            symmetry = MonomialManager(len(poly.gens), self.problem.identify_symmetry(),
                                       is_homogeneous=self.problem.is_homogeneous)
            self._symmetry = symmetry
            self._wrapped_problem = self.problem.wrap_constraints(symmetry.perm_group)
            self._has_unit_relation = self._check_unit_relation(configs)

        if configs['verbose']:
            degree = self.problem.reduce(lambda x: x.total_degree(), max)
            print(f'SDPSOS nvars = {nvars} degree = {degree}')
            print('Identified Symmetry = %s' % \
                  str(self._symmetry.perm_group).replace('\n', '').replace('  ',''))

        # Keep the direct truncation independent of the denominator budget.
        d = 0 if self.problem.expr.is_zero else self.problem.expr.total_degree()
        direct_limit = configs['direct_degree_limit']
        extra = 0 if self.problem.is_homogeneous or direct_limit is None else max(0, direct_limit - d)
        while self.state <= extra + configs['lift_degree_limit']:
            step = self.state
            self.state += 1
            if step <= extra:
                degree, lift = d + step, 0
            else:
                lift = step - extra
                degree = d + lift
            self._explore_degree(degree, lift, configs)
            if self.finished or self.solution is not None:
                return
        self.state = -1
        self.finished = True


def SDPSOS(
    expr: "Expr",
    ineq_constraints: Union[List["Expr"], Dict["Expr", "Expr"]] = {},
    eq_constraints: Union[List["Expr"], Dict["Expr", "Expr"]] = {},
    *,
    symmetry: Optional["PermutationGroup"] = None,
    roots: Optional[List["Root"]] = None,
    lift_degree_limit: int = 2,
    direct_degree_limit: Optional[int] = None,
    reduce_qmodule: bool = False,
    wedderburn: bool = True,
    dof_limit: int = 7000,
    solver: Optional[str] = None,
    allow_numer: int = 0,
    solve_kwargs: Dict[str, Any] = {},
    ineq_constraints_with_trivial: bool = True,
    preordering: str = 'linear-progressive',
    unstable_eig_threshold: Optional[float] = None,
    normalize: bool = True,
    retry_relaxation: float = 0.,
    recovery_rounds: int = 2,
    verbose: bool = False,
    time_limit: float = 3600.,
) -> Optional["Solution"]:
    """
    Solve a constrained polynomial inequality problem by semidefinite programming (SDP).

    See the documentation of `SDPSOSSolver` for more details.

    Parameters
    ----------
    expr: Expr
        The expression to perform SOS on.
    ineq_constraints: Union[List[Expr], Dict[Expr, Expr]]
        Inequality constraints to the problem. This assumes g_1(x) >= 0, g_2(x) >= 0, ...
    eq_constraints: Union[List[Expr], Dict[Expr, Expr]]
        Equality constraints to the problem. This assumes h_1(x) = 0, h_2(x) = 0, ...
    symmetry: Optional[PermutationGroup]
        CURRENTLY UNUSED.
    roots: Optional[List[Root]]
        The roots of the polynomial satisfying constraints. When it is None, it will be automatically generated.
    lift_degree_limit: int
        Maximum degree of a variable denominator. Use 0 for direct SOS only.
    direct_degree_limit: Optional[int]
        Maximum total degree for direct certificates of nonhomogeneous
        problems, tried before variable denominators. Defaults to the target
        degree, which is always tried.
    reduce_qmodule: bool
        Try to represent 1 as a nonnegative combination of affine constraints
        modulo affine equalities. Use this identity to reduce product families
        in direct models, lifted numerators and, without equalities, denominators.
        Requires the trivial generator. Default is False.
    wedderburn: bool
        Whether to use the wedderburn decomposition. Defaults to True.
    dof_limit: int
        The maximum degree of freedom of the SDP. When it exceeds `dof_limit`,
        the node will be pruned. This prevents crash in external SDP solvers. Default is 7000.
    solver: str
        The numerical SDP solver to use. When set to None, it is automatically selected. Default is None.
    allow_numer: int
        Whether to allow inexact numerical solution. This is useful when it fails to obtain an
        exact solution by rationalization.
    solve_kwargs: Dict[str, Any]
        Extra keyword arguments to pass to the SDP solver.
    recovery_rounds: int
        Maximum number of retries on certified faces per SDP. Use 0 to disable
        these retries. Default is 2.
    retry_relaxation: float
        Positive amount of PSD relaxation for a bounded numerical retry after
        an inaccurate or failed solve. Default is 0 (disabled).
    ineq_constraints_with_trivial: bool
        Whether to add the trivial inequality constraint 1 >= 0. This is used to generate the
        quadratic module. Default is True.
    preordering: str
        The preordering method for extending the generators of the quadratic module. It can be
        'none', 'linear', 'linear-progressive'. Default is 'linear-progressive'.
    unstable_eig_threshold: Optional[float]
        Optional early stop after rationalization failure if the smallest
        eigenvalue exceeds this threshold. By default, continue the search.
    normalize: bool
        Use automatic normalization before solving SDP. Default is True.
    verbose: bool
        Whether to print the progress. If verbose >= 2, it also prints the
        SDP solver progress. Default is False.
    time_limit: float
        The time limit (in seconds) for the solver. Defaults to 3600. When the time limit is
        reached, the solver is killed when it returns to the main loop.
        However, it might not be killed instantly if it is stuck in an internal function.

    Examples
    --------
    SDPSOS solves inequalities by semidefinite programming (SDP).

    >>> from triples import SDPSOS
    >>> from sympy.abc import a, b, c, d, e, x, y, z
    >>> sol = SDPSOS(a**3*(a-b)+b**3*(b-c)+c**3*(c-a))
    >>> sol.solution # doctest: +SKIP
    (Σ((a - b)**2*(a + b)**2))/8 + (Σ((2*a*b - a*c - b*c)**2))/60 + (Σ((a**2 - a*b - b**2 + b*c)**2))/12
    + (Σ((-5*a**2 + 2*a*b - 4*a*c - 5*b**2 + 2*b*c + 10*c**2)**2))/360
    + (Σ((a**2 - a*b - a*c + b**2 - b*c + c**2)**2))/18

    Not all nonnegative forms are SOS of polynomials. The parameter `lift_degree_limit`
    controls the maximum lift degree to explore.

    >>> sol = SDPSOS((x**2 + y**2 - 3*z**2)*x**2*y**2 + z**6, lift_degree_limit=0)
    >>> sol is None # because Motzkin's form is not SOS
    True
    >>> sol = SDPSOS((x**2 + y**2 - 3*z**2)*x**2*y**2 + z**6, lift_degree_limit=2)
    >>> sol is not None
    True
    >>> sol.solution.doit().together() # doctest: +SKIP
    (x**2*y**2*(-x + y)**2*(x + y)**2 + x**2*y**2*(x - y)**2*(x + y)**2
    + 14*x**2*y**2*(x**2 + y**2 - 2*z**2)**2 + 4*z**2*(-x + y)**2*(x*y + z**2)**2
    + 4*z**2*(x - y)**2*(x*y + z**2)**2 + 8*z**2*(x + y)**2*(x*y - z**2)**2
    + 8*(x*y - z**2)**2*(x*y + z**2)**2)/(4*(2*z**2 + (-x + y)**2 + (x - y)**2 + 2*(x + y)**2))


    ### Direct truncation

    An affine quadratic module may need more than the target degree, even
    without a denominator or products of distinct constraints.

    >>> sol = SDPSOS(1-x**2, [1-x, 1+x], preordering='none',
    ...              direct_degree_limit=3, lift_degree_limit=0)
    >>> (sol.solution.doit() - (1-x**2)).expand()
    0

    ### Specifying Roots

    Currently SDPSOS first identifies the equality cases to apply facial reduction
    and then solves the problem. However, in some cases, this could be slow or cause
    numerical instability. To skip the process, pass in `roots = []` (an empty list).

    >>> sol = SDPSOS((a+b+c+d+e)**2-4*(a*b+b*c+c*d+d*e+e*a), [a,b,c,d,e], roots=[])
    >>> sol.solution # doctest: +SKIP
    (Σ(a*(a - b + c + d - e)**2) + 4*(Σ(a*b*d)))/(Σ(a))
    """
    problem = ProofNode.new_problem(expr, ineq_constraints, eq_constraints)
    problem.set_roots(roots)
    configs = {
        ProofTree: {
            "verbose": verbose,
            "time_limit": time_limit,
        },
        SolvePolynomial: {
            "solvers": [SDPSOSSolver],
        },
        SDPSOSSolver: {
            "lift_degree_limit": lift_degree_limit,
            "direct_degree_limit": direct_degree_limit,
            "reduce_qmodule": reduce_qmodule,
            "wedderburn": wedderburn,
            "dof_limit": dof_limit,
            "solver": solver,
            "allow_numer": allow_numer,
            "solve_kwargs": solve_kwargs,
            "ineq_constraints_with_trivial": ineq_constraints_with_trivial,
            "preordering": preordering,
            "normalize": normalize,
            "retry_relaxation": retry_relaxation,
            "recovery_rounds": recovery_rounds,
            "unstable_eig_threshold": unstable_eig_threshold,
            "verbose": verbose,
        }
    }
    return problem.sum_of_squares(configs)
