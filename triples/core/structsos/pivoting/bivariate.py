from typing import TYPE_CHECKING, Optional, cast

from sympy import Mul, Poly, signsimp, together
from sympy.core import S as Singleton
from sympy.core.symbol import uniquely_named_symbol

from ..bivariate import homogenize_sos
from ..univariate import IntervalProof, prove_univariate

if TYPE_CHECKING:
    from sympy import Expr

    from ...problem import InequalityProblem


def structural_sos_2vars(problem: "InequalityProblem") -> Optional["Expr"]:
    """
    Solve bivariate homogeneous polynomial inequality. This is equivalent
    to univariate case after dehomogenization.

    For a homogeneous polynomial inequality f(a,b) >= 0, the feasible region
    used here is the intersection of the homogeneous linear half-planes.
    Additional constraints are ignored, so this can miss valid proofs.
    """
    poly: "Poly" = problem.expr
    ineq_constraints = problem.ineq_constraints
    eq_constraints = problem.eq_constraints

    sgn, factors = poly.factor_list()

    sols = []
    for factor, multiplicity in factors:
        if multiplicity % 2 == 0:
            sols.append(factor.as_expr() ** multiplicity)
            continue
        sol = _structsos_bivariate_linear_ineq(factor, ineq_constraints, eq_constraints)
        if sol is None:
            sgn = -sgn
            sol = _structsos_bivariate_linear_ineq(-factor, ineq_constraints, eq_constraints)
        if sol is None:
            return None
        sols.append(sol ** multiplicity)

    if sgn < 0:
        return None

    return sgn * Mul(*sols)


class HalfspaceIntersection2D():
    """
    Given multiple 2d homogenos halfplanes a*x + b*y >= 0, find the intersection
    represented by at most 2 linear constraints.

    See also
    ---------
    scipy.spatial.HalfspaceIntersection
    """
    def __init__(self):
        self.normals = []
        self.exprs = []
        self._degenerated = False
    @property
    def degenerated(self):
        return self._degenerated
    @classmethod
    def cross(cls, n1, n2):
        a1, b1 = n1
        a2, b2 = n2
        return a1 * b2 - a2 * b1
    @classmethod
    def dot(cls, n1, n2):
        a1, b1 = n1
        a2, b2 = n2
        return a1 * a2 + b1 * b2
    def _replace(self, i, n, expr):
        self.normals[i] = n
        self.exprs[i] = expr
        return
    def add(self, n, expr):
        """
        Add a constraint [expr]: a*x + b*y >= 0 where n = (a,b) is the normal vector.

        Parameters
        ----------
        n: Tuple
            normal vector (a, b), a*x + b*y >= 0
        expr: Any
            Additional information about the constraint. It is stored along with the normal vector.
        """
        if self._degenerated:
            return
        if len(self.normals) == 0:
            self.normals.append(n)
            self.exprs.append(expr)
            return
        elif len(self.normals) == 1:
            # ensure the normals are in counter-clockwise order
            c1 = self.cross(self.normals[0], n)
            if c1 < 0:
                self.normals.insert(0, n)
                self.exprs.insert(0, expr)
            elif c1 > 0 or (c1 == 0 and self.dot(self.normals[0], n) < 0):
                self.normals.append(n)
                self.exprs.append(expr)
            return
        n1, n2 = self.normals
        c1, c2 = self.cross(n1, n), self.cross(n2, n)
        if c1 == 0:
            if self.dot(n1, n) < 0:
                return self._replace(1, n, expr)
            return
        if c2 == 0:
            if self.dot(n2, n) < 0:
                return self._replace(0, n, expr)
            return
        if c1 > 0 and c2 < 0: # n is between n1 and n2
            return
        elif c1 > 0 and c2 > 0:
            return self._replace(1, n, expr)
        elif c1 < 0 and c2 > 0:
            self._degenerated = True
            return
        elif c1 < 0 and c2 < 0:
            return self._replace(0, n, expr)

    def as_bounds(self):
        return list(zip(self.normals, self.exprs))


def _structsos_bivariate_linear_ineq(poly, ineq_constraints, eq_constraints):
    hs = HalfspaceIntersection2D()

    for ineq, e in ineq_constraints.items():
        if ineq.is_linear:
            u, v = ineq.coeff_monomial((1, 0)), ineq.coeff_monomial((0, 1))
            # u*a + v*b >= 0
            hs.add((u, v), e)

    if hs.degenerated: # TODO: shall we solve degenerated case?
        return None

    a, b = poly.gens
    d = poly.homogeneous_order()

    bound = hs.as_bounds()
    if len(bound) == 0:
        if d % 2 != 0:
            return None
        all_coeffs = [poly.coeff_monomial((d-i, i)) for i in range(d+1)]
        sol = cast(Optional[IntervalProof], prove_univariate(Poly(all_coeffs, a), return_type='list'))
        if sol is None:
            return None
        return homogenize_sos(sol[0][1], d, a, b)
    if len(bound) == 1:
        # 1 constraint = halfspace: represented by boundary + normal
        # u*a + v*b = x, u*b - v*a = y (x >= 0)
        # a = (u*x - v*y) / (u^2 + v^2), b = (v*x + u*y) / (u^2 + v^2)
        (u, v), expr = bound[0]
        y = uniquely_named_symbol('y', (a, b, *expr.free_symbols))
        poly2 = poly.subs({a: (u - v*y)/(u**2 + v**2), b: (v + u*y)/(u**2 + v**2)}).as_poly(y)
        sol = cast(Optional[IntervalProof], prove_univariate(poly2, return_type='list'))
        if sol is None:
            return None
        ubva, uavb = signsimp(together(u*b - v*a)), signsimp(together(u*a + v*b))
        proof = homogenize_sos(sol[0][1], d-d%2, ubva, uavb)
        return proof*expr if d % 2 else proof
    if len(bound) == 2:
        # 2 constraints:
        # u*a + v*b = x, w*a + z*b = y (x >= 0, y >= 0)
        # a = (v*y - z*x) / (v*w - u*z), b = (u*y - w*x) / (u*z - v*w)
        (u, v), expr1 = bound[0]
        (w, z), expr2 = bound[1]
        y = uniquely_named_symbol('y', (a, b, *expr1.free_symbols, *expr2.free_symbols))
        poly2 = poly.subs({a: (v*y - z)/(v*w - u*z), b: (u*y - w)/(u*z - v*w)}).as_poly(y)
        sol = cast(Optional[IntervalProof], prove_univariate(poly2, (Singleton.Zero, None), return_type='list'))
        if sol is None:
            return None
        wazb, uavb = signsimp(together(w*a + z*b)), signsimp(together(u*a + v*b))

        if d % 2 == 1:
            p1 = homogenize_sos(sol[0][1], d-1, wazb, uavb)
            p2 = homogenize_sos(sol[1][1], d-1, wazb, uavb)
            return expr1 * p1 + expr2 * p2
        else:
            p1 = homogenize_sos(sol[0][1], d, wazb, uavb)
            p2 = homogenize_sos(sol[1][1], d-2, wazb, uavb)
            return p1 + expr2*expr1 * p2
