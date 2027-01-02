from sympy.abc import a, b, c, x, y
from sympy import Matrix, sqrt

from ..linsos import LinearSOS
from ....testing.doctest_parser import solution_checker


def test_linsos_tangents():
    p1 = (a**2+b**2+c**2-a*b-b*c-c*a) - 2*(a+b+c) + 4 + 2*a*b*c
    sol = LinearSOS(p1, [a,b,c], [], roots=[], augment_tangents=False,
            tangents=[(a+b-2)**2,((a+b+c-3)**2)], basis_limit=2000)
    assert sol is not None
    solution_checker(sol, p1, [a,b,c], [])
    assert sol.solution.doit().has((a+b-2)**2) or\
           sol.solution.doit().has((a+b+c-3)**2)

    p2 = (a**2+b**2+c**2)**2 - 3*(a**3*b+b**3*c+c**3*a)
    sol = LinearSOS(p2, [], [], roots=[], augment_tangents=False,
            tangents=[(a**2 - 3*a*b + b**2 + 3*a*c - 2*c**2)**2], basis_limit=2000)
    assert sol is not None
    solution_checker(sol, p2, [], [])

    p3 = sqrt(41) - 5*x - 4*y
    sol = LinearSOS(p3, [], [x**2 + y**2 - 1], roots=[], augment_tangents=False,
            tangents=[(sqrt(41)*x - 5)**2, (sqrt(41)*y - 4)**2], basis_limit=2000)
    assert sol is not None
    solution_checker(sol, p3, [a,b,c], [])


def test_linsos_domain():
    p1 = sqrt(41) - 5*x - 4*y
    sol = LinearSOS(p1, [], [x**2 + y**2 - 1])
    assert sol is not None
    solution_checker(sol, p1, [a,b,c], [])

    p2 = 1 + 3*sqrt(2) - (x-y)
    sol = LinearSOS(p2, [], {x**2+y**2-4*x-2*y-4: a})
    assert sol is not None
    solution_checker(sol, p2, [], {x**2+y**2-4*x-2*y-4: a})


def test_linsos_specifying_solver():
    try:
        # SymPy >= 1.13
        from sympy.solvers.simplex import linprog, InfeasibleLPError
    except ImportError:
        return
    from types import SimpleNamespace
    def _linprog(c, A_eq, b_eq, **kwargs):
        def to_qq(M):
            return Matrix((M * 12).tolist()).applyfunc(round)/12
        c, A_eq, b_eq = to_qq(c), to_qq(A_eq), to_qq(b_eq)
        try:
            result = linprog(c, A_eq=A_eq, b_eq=b_eq)
            return SimpleNamespace(x=result[1], success=True)
        except InfeasibleLPError:
            return SimpleNamespace(x=None, success=False, message="Infeasible LP")

    sol = LinearSOS(a*(a-b)*(a-c)+b*(b-c)*(b-a)+c*(c-a)*(c-b), [a,b,c],
                    linprog_options={"method": _linprog})
    return sol
