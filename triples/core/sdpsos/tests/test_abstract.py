import pytest

from sympy import Matrix
from sympy.abc import t, x, y

from .. import JointSOSElement, SOSPoly
from ..abstract import SOSEquationSystem


def test_sos_equation_system():
    def system(key, n):
        gram = Matrix.zeros(1, n)
        gram[0, 0] = 1
        return SOSEquationSystem(
            Matrix.zeros(1, 1), {key: gram}, {key: Matrix([[0, 2]])},
            Matrix.zeros(1, 1), [[0, 1], [n, n + 1]],
        )

    a, b = system('a', 4), system('b', 9)
    stacked = SOSEquationSystem.vstack(a, b)
    # Both Gram blocks precede both ideal blocks in the joint system.
    assert stacked.equal_entries == [[0, 1], [13, 14], [4, 5], [15, 16]]
    assert stacked.psd_eqs['a'] == a.psd_eqs['a'].col_join(Matrix.zeros(1, 4))
    assert stacked.psd_eqs['b'] == Matrix.zeros(1, 9).col_join(b.psd_eqs['b'])
    assert stacked.linear_eqs['a'] == Matrix([[0, 2], [0, 0]])
    assert stacked.linear_eqs['b'] == Matrix([[0, 0], [0, 2]])

    with pytest.raises(ValueError, match='key'):
        SOSEquationSystem.vstack(a, a)


def test_joint_sos_element():
    # The xy coefficient in the first target fixes the shared parameter.
    a = SOSPoly(x**2 + (t-4)*x*y + 2*y**2, (x, y), [x**2], [y**2])
    b = SOSPoly(x**2 + t*x*y + 3*y**2, (x, y), [x**2], [y])
    j = JointSOSElement([a, JointSOSElement([b])])
    assert j.solve() is not None
    assert j.as_params() == {t: 4}
    for problem in (a, b):
        sol = problem.as_solution()
        assert sol.expr == problem.poly.as_expr().subs(t, 4)
        assert sol.solution.expand() == sol.expr
