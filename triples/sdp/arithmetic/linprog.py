"""Numerical linear programming with SciPy."""

import warnings
from typing import Callable, Optional, TYPE_CHECKING, Union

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
    method: Union[str, Callable[..., "OptimizeResult"]] = 'highs' if HAS_HIGHS else 'simplex',
    time_limit: "TimeLimit" = None,
    solver_time_limit: Optional[float] = None,
    **kwargs,
) -> "OptimizeResult":
    """
    Wrapper of `scipy.optimize.linprog`.

    If `method` is a string, it is passed to `scipy.optimize.linprog` as `method`.
    If `method` is a callable, it is used as the solver to replace `scipy.optimize.linprog`.
    It must accept `method(c, A_eq=A_eq, b_eq=b_eq, **kwargs)`.
    """
    if isinstance(method, str):
        from scipy.optimize import linprog
        kwargs['method'] = method
        is_highs = method.startswith('highs')
    elif callable(method):
        linprog = method
        is_highs = False
    else:
        raise TypeError('method must be a string or a callable')

    check_time = ArithmeticTimeout.make_checker(time_limit)
    if solver_time_limit is not None:
        check_time = check_time.with_limit(solver_time_limit)
    remaining = check_time.remaining()
    if remaining is not None and remaining <= 0:
        raise ArithmeticTimeout()
    if is_highs:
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
        result = linprog(c, A_eq=A_eq, b_eq=b_eq, **kwargs)
    check_time()
    return result
