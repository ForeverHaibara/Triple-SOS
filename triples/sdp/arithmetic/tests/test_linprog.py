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


    events = []

    def solve(c, **kwargs):
        assert kwargs['method'] == 'simplex'
        kwargs['callback']('step')
        return SimpleNamespace(success=True)

    monkeypatch.setattr('scipy.optimize.linprog', solve)
    result = solve_lp([1], [[1]], [1], method='simplex', callback=events.append, time_limit=2.)
    assert result.success and events == ['step']
