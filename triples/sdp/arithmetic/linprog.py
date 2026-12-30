"""Numerical linear programming with SciPy."""

import warnings
from typing import Optional, TYPE_CHECKING

import numpy as np
from scipy import __version__ as _SCIPY_VERSION
from sympy.external.importtools import version_tuple

from .matop import ArithmeticTimeout

if TYPE_CHECKING:
    from scipy.optimize import OptimizeResult
    from .matop import TimeLimit

HAS_HIGHS = tuple(version_tuple(_SCIPY_VERSION)) >= (1, 6)


def solve_lp(
    c, A_eq, b_eq, *,
    method: str = 'highs' if HAS_HIGHS else 'simplex',
    time_limit: "TimeLimit" = None,
    solver_time_limit: Optional[float] = None,
    **kwargs,
) -> "OptimizeResult":
    """Call scipy.optimize.linprog within the caller's budget.

    The optional solver_time_limit caps this call after the lazy import.
    Preserve the full result, including unsuccessful statuses and the numerical
    weights. The caller decides how to handle failures and local timeouts.
    """
    from scipy.optimize import linprog

    check_time = ArithmeticTimeout.make_checker(time_limit)
    if solver_time_limit is not None:
        check_time = check_time.with_limit(solver_time_limit)
    remaining = check_time.remaining()
    if remaining is not None and remaining <= 0:
        raise ArithmeticTimeout()
    if method.startswith('highs'):
        if remaining is not None:
            options = dict(kwargs.get('options') or {})
            options['time_limit'] = min(remaining, options.get('time_limit', np.inf))
            kwargs['options'] = options
    elif time_limit is not None or solver_time_limit is not None:
        callback = kwargs.get('callback')

        def timed_callback(result):
            check_time()
            if callback is not None:
                return callback(result)

        kwargs['callback'] = timed_callback

    with warnings.catch_warnings(record=True):
        warnings.simplefilter('once')
        result = linprog(c, A_eq=A_eq, b_eq=b_eq, method=method, **kwargs)
    check_time()
    return result
