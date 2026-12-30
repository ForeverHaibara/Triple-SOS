"""Conic combinations of polynomials with rational scalar coefficients."""

from typing import Iterable, List, Optional, Tuple, TYPE_CHECKING

import numpy as np
from sympy import QQ, ZZ

from ...sdp.arithmetic import (
    ArithmeticTimeout, is_nonnegative_mat, matmul, rep_matrix_from_dict, rep_matrix_to_numpy,
    solve_lp, solve_undetermined_linear,
)

if TYPE_CHECKING:
    from sympy import Expr, MutableDenseMatrix as Matrix, Poly
    from ...sdp.arithmetic import TimeChecker, TimeLimit

    Terms = List[Tuple[Poly, Expr]]


_MAX_MATRIX_ENTRIES = 100_000
_SUPPORT_TOL = 1e-10


def _coefficient_matrix(columns: List["Poly"], check_time: "TimeChecker") -> Optional["Matrix"]:
    """Use one row per distinct monomial, including those unique to the target."""
    rows = {}
    for j, p in enumerate(columns):
        check_time()
        for monom, coeff in p.terms():
            if not coeff:
                continue
            rows.setdefault(monom, {})[j] = QQ.from_sympy(coeff)
            if len(rows) * len(columns) > _MAX_MATRIX_ENTRIES:
                return None
    return rep_matrix_from_dict(dict(enumerate(rows.values())), (len(rows), len(columns)), QQ)


def find_conic_combination(
    target: "Poly", cone: Iterable["Poly"], span: Iterable["Poly"] = (),
    *, time_limit: "TimeLimit" = None,
) -> Optional[Tuple["Terms", "Terms"]]:
    """Find `target = sum(a_i*g_i) + sum(b_j*h_j)` with `a_i >= 0` and `b_j` free.

    The polynomials g_i (cone) and h_j (span) may have any degree. All inputs
    must use the same ordered generators over ZZ or QQ. No constant generator
    is implicit. Return two lists of (polynomial, nonzero rational weight)
    pairs, in input order. None means no exact certificate was found, which
    can also happen for unsupported inputs, large matrices or numerical failure.
    """
    check_time = ArithmeticTimeout.make_checker(time_limit)
    check_time()
    generators = list(cone)
    n = len(generators)
    generators.extend(span)
    columns = generators + [target]
    if any(p.domain not in (ZZ, QQ) or p.gens != target.gens for p in columns):
        return None
    if target.is_zero:
        return [], []
    if not generators:
        return None

    matrix = _coefficient_matrix(columns, check_time)
    if matrix is None:
        return None
    try:
        numeric = rep_matrix_to_numpy(matrix)
    except (OverflowError, ValueError):
        return None
    if not np.isfinite(numeric).all():
        return None

    # Minimize the sum of cone weights. The LP only proposes a support.
    cost = np.zeros(len(generators))
    cost[:n] = 1
    bounds = [(0, None)] * n + [(None, None)] * (len(generators) - n)
    result = solve_lp(cost, numeric[:, :-1], numeric[:, -1], bounds=bounds, time_limit=check_time)
    if not result.success or not np.isfinite(result.x).all():
        return None
    x = np.asarray(result.x)
    active = x > _SUPPORT_TOL
    active[n:] = np.abs(x[n:]) > _SUPPORT_TOL
    support = np.flatnonzero(active).tolist()
    if not support:
        return None

    # Recover and check the identity over QQ, including the coefficient signs.
    A, b = matrix[:, support], matrix[:, -1]
    try:
        weights, _ = solve_undetermined_linear(A, b, time_limit=check_time)
    except ValueError:
        return None
    split = int(np.count_nonzero(active[:n]))
    if not is_nonnegative_mat(weights[:split, :]) or matmul(A, weights, time_limit=check_time) != b:
        return None
    cone_terms, span_terms = [], []
    for i, w in zip(support, weights):
        if w:
            terms = cone_terms if i < n else span_terms
            terms.append((generators[i], w))
    return cone_terms, span_terms
