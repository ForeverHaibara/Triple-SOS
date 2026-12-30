from types import SimpleNamespace

import pytest

from .. import ArithmeticTimeout, solve_lp


def test_solve_lp_options(monkeypatch):
    options = {'time_limit': 2., 'presolve': False}
    result = SimpleNamespace(success=False, message='time limit')

    def solve(c, **kwargs):
        assert kwargs['method'] == 'highs-ds'
        assert not kwargs['options']['presolve']
        assert 0 < kwargs['options']['time_limit'] <= 1.
        return result

    monkeypatch.setattr('scipy.optimize.linprog', solve)
    assert solve_lp([1], [[1]], [1], method='highs-ds', options=options, time_limit=1.) is result
    assert solve_lp([1], [[1]], [1], method='highs-ds', options=options,
                    time_limit=10., solver_time_limit=1.) is result
    assert options == {'time_limit': 2., 'presolve': False}
    with pytest.raises(ArithmeticTimeout):
        solve_lp([1], [[1]], [1], time_limit=-1.)


    # test callback
    events = []

    def solve(*args, **kwargs):
        kwargs['callback']('step')
        return SimpleNamespace(success=True)

    result = solve_lp([1], [[1]], [1], method=solve,
                      callback=events.append, time_limit=2.)
    assert result.success and events == ['step']


    # test custom solver
    result = SimpleNamespace(success=False)

    def solve(c, A_eq, b_eq, *, bounds):
        assert (c, A_eq, b_eq, bounds) == ([2], [[3]], [4], (0, 5))
        return result

    assert solve_lp([2], [[3]], [4], method=solve, bounds=(0, 5)) is result
