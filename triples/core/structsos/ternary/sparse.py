from itertools import combinations, permutations
from math import gcd
from typing import TYPE_CHECKING, Dict, Optional, Tuple

from sympy import Integer, Mul, Poly

from ..bivariate import homogenize_sos
from ..univariate import prove_univariate
from ..utils import DomainExpr
from ....utils.expressions import CyclicSum

if TYPE_CHECKING:
    from sympy import Expr, Rational

    from ....utils.expressions import Coeff

def structsos_sparse(coeff: 'Coeff', real=1):
    """
    Solver to very sparse inequalities like AM-GM.

    Low degrees use the same degree-specific solvers as the cyclic entry.
    """
    if len(coeff) > 6:
        return None

    degree = coeff.total_degree()
    if degree == 0:
        v = coeff((0,0,0))
        return v if v >= 0 else None
    if degree <= 4:
        from .solver import SOLVERS
        return SOLVERS[degree](coeff, real=real)

    return _structsos_sparse_amgm(coeff)


#####################################################################
#
#                          AMGM solver
#
#####################################################################

class CoeffMonom:
    """Closely related to CyclicSum(a**i*b**j*c**k) and the 3var coefficient triangle."""
    __slots__ = ['monom']
    def __init__(self, *monom):
        self.monom = monom
    def __repr__(self) -> str:
        return f"CoeffMonom({', '.join(str(i) for i in self.monom)})"
    def __str__(self) -> str:
        return self.__repr__()
    def degree(self) -> int:
        return sum(self.monom)
    def norm(self) -> int:
        return sum(abs(i) for i in self.monom)
    def total_degree(self) -> int:
        return sum(self.monom)
    def __eq__(self, other) -> bool:
        return self.monom == other.monom
    def __ne__(self, other) -> bool:
        return self.monom != other.monom
    def __sub__(self, other) -> 'CoeffMonom':
        return CoeffMonom(*[self[i]-other[i] for i in range(3)])
    def __add__(self, other) -> 'CoeffMonom':
        return CoeffMonom(*[self[i]+other[i] for i in range(3)])
    def __mul__(self, other) -> 'CoeffMonom':
        return CoeffMonom(*[self[i]*other for i in range(3)])
    def __rmul__(self, other) -> 'CoeffMonom':
        return CoeffMonom(*[other*self[i] for i in range(3)])
    def __floordiv__(self, other) -> 'CoeffMonom':
        if hasattr(other, '__iter__'): return CoeffMonom(*[self[i]//other[i] for i in range(3)])
        return CoeffMonom(*[self[i]//other for i in range(3)])
    def __abs__(self) -> 'CoeffMonom':
        return CoeffMonom(*[abs(self[i]) for i in range(3)])
    def __hash__(self) -> int:
        return hash(self.monom)
    def __getitem__(self, i) -> int:
        return self.monom[i]
    def __iter__(self):
        return iter(self.monom)
    def std(self) -> 'CoeffMonom':
        x, y, z = self.monom
        return CoeffMonom(*max((x,y,z), (y,z,x), (z,x,y)))
    def dot(self, other) -> int:
        return sum(self[i]*other[i] for i in range(3))
    def gcd(self) -> int:
        x, y, z = self.monom
        return gcd(x, gcd(y,z))
    def factor_list(self) -> Tuple[int, 'CoeffMonom']:
        g = self.gcd()
        return g, CoeffMonom(*[i//g for i in self.monom])
    def area(self) -> int:
        x, y, z = self.monom
        return x**2+y**2+z**2-x*y-y*z-z*x
    def as_monom(self, a, b, c) -> "Expr":
        return a**self[0]*b**self[1]*c**self[2]
    def cycle(self) -> Tuple['CoeffMonom']:
        x, y, z = self.monom
        return (self, CoeffMonom(y,z,x), CoeffMonom(z,x,y))
    def next(self) -> 'CoeffMonom':
        x, y, z = self.monom
        return CoeffMonom(y,z,x)
    @property
    def is_center(self) -> bool:
        return self.monom[0] == self.monom[1] and self.monom[1] == self.monom[2]
    @classmethod
    def is_collinear(cls, p1, p2, p3) -> bool:
        # cls.assert_equal_degrees(p1, p2, p3)
        return p1[0]*(p2[1]-p3[1]) + p2[0]*(p3[1]-p1[1]) + p3[0]*(p1[1]-p2[1]) == 0
    @classmethod
    def integer_intersection(cls, p1, p2, p3, p4) -> Optional['CoeffMonom']:
        # cls.assert_equal_degrees(p1, p2, p3, p4)
        (p10, p11, _), (p20, p21, _), (p30, p31, _), (p40, p41, _) = p1, p2, p3, p4
        det = p10*p31 - p10*p41 - p11*p30 + p11*p40 - p20*p31 + p20*p41 + p21*p30 - p21*p40
        p50 = p10*p21*p30 - p10*p21*p40 - p10*p30*p41 + p10*p31*p40 - p11*p20*p30 + p11*p20*p40 + p20*p30*p41 - p20*p31*p40
        p51 = p10*p21*p31 - p10*p21*p41 - p11*p20*p31 + p11*p20*p41 - p11*p30*p41 + p11*p31*p40 + p21*p30*p41 - p21*p31*p40
        if det == 0 or p50 % det != 0 or p51 % det != 0: return None
        return CoeffMonom(p50//det, p51//det, sum(p1) - p50//det - p51//det)
    def is_equal_degree(self, other) -> bool:
        return sum(other) == self.degree()
    @classmethod
    def assert_equal_degree(cls, *args) -> bool:
        d = sum(args[0]) if cls is CoeffMonom else sum(cls)
        if not all(sum(i) == d for i in args): raise ValueError("Monomials must have the same degree.")
        return True
    def weight(self, point) -> Dict['CoeffMonom', 'Rational']:
        self.assert_equal_degree(point)
        x, y, z = point
        u, v, w = self.monom
        if u==v and v==w and x==y and y==z: return {(u,v,w): Integer(1)}
        det = Integer(3*u*v*w - (u**3+v**3+w**3))
        deta = Integer(x*(v*w-u**2)+y*(w*u-v**2)+z*(u*v-w**2))
        detb = Integer(x*(w*u-v**2)+y*(u*v-w**2)+z*(v*w-u**2))
        detc = Integer(x*(u*v-w**2)+y*(v*w-u**2)+z*(w*u-v**2))
        return {(u,v,w): deta/det, (v,w,u): detb/det, (w,u,v): detc/det}
    def is_circumscribing(self, other) -> Optional['CoeffMonom']:
        if not self.is_equal_degree(other): raise ValueError("Monomials must have the same degree.")
        other = CoeffMonom(*other) if not isinstance(other, CoeffMonom) else other
        nex = self.next()
        for p in other.cycle():
            if CoeffMonom.is_collinear(self, p, nex):
                return p
        return None
    def __rshift__(self, other) -> bool:
        """Test whether two coefficient triangles are inclusive."""
        if not isinstance(other, CoeffMonom): other = CoeffMonom(*other)
        if self.is_center and self.assert_equal_degree(other): return other.is_center
        return all(_ >= 0 for _ in self.weight(other.monom).values())
    def __lshift__(self, other) -> bool:
        """Test whether two coefficient triangles are inclusive."""
        if not isinstance(other, CoeffMonom): other = CoeffMonom(*other)
        if self.is_center and self.assert_equal_degree(other): return True
        return all(_ >= 0 for _ in other.weight(self.monom).values())


class AMGM3(DomainExpr):
    def solve(self, c1, m1, c2, m2):
        """Solve c1*CyclicSum(a**m1[0]*b**m1[1]*c**m1[2]) + c2*CyclicSum(a**m2[0]*b**m2[1]*c**m2[2]) >= 0."""
        a, b, c = self.gens
        CyclicSum = self.cyclic_sum

        if c1 >= 0 and c2 >= 0: # TODO: handle real numbers??
            return c1*CyclicSum(a**m1[0]*b**m1[1]*c**m1[2]) + c2*CyclicSum(a**m2[0]*b**m2[1]*c**m2[2])
        if c1 < 0 and c2 < 0:
            return None
        m1 = CoeffMonom(*m1)
        m2 = CoeffMonom(*m2)
        if c1 + c2 >= 0:
            if c2 >= 0 and m2 >> m1:
                c1, m1, c2, m2 = c2, m2, c1, m1
            elif not (c1 >= 0 and m1 >> m2):
                return None
            sol = self._solve(m1, m2)
            if sol is None: return None
            return c1*sol + (c1 + c2)*CyclicSum(m2.as_monom(a,b,c))


    def _solve(self, m1: CoeffMonom, m2: CoeffMonom):
        funcs = [self._solve_center, self._solve_circumscribing,
                 self._solve_spiral1,
                 self._solve_spiral2] #, self._solve_amgm]
        for func in funcs:
            sol = func(m1, m2)
            if sol is not None: return sol
        return None

    def _solve_amgm(self, m1: CoeffMonom, m2: CoeffMonom):
        a, b, c = self.gens
        CyclicSum = self.cyclic_sum

        weight = m1.weight(m2)
        m2expr = a**m2[0]*b**m2[1]*c**m2[2]
        return CyclicSum((sum(w*a**i*b**j*c**k for (i,j,k), w in weight.items()) - m2expr).together())

    def local_ineq(self, m1, p, m2) -> Optional[Tuple["Expr", int, int]]:
        """
        Solve CyclicSum(..*m1.as_monom(a,b,c) + ..*p.as_monom(a,b,c) + ..*m2.as_monom(a,b,c)) >= 0
        where m1, p, m2 are collinear.
        Return expr, x, y such that
        expr = CyclicSum(x*m1.as_monom(a,b,c) - (x+y)*p.as_monom(a,b,c) + y*m2.as_monom(a,b,c)) >= 0.

        Theorem: The polynomial inequality u*x^(u+v) - (u+v)*x^u + v >= 0 holds for x >= 0. This
        is trivial by AMGM, or by factoring out (x-1)^2.

        Moreover, when u+v is even, the inequality holds for all real number x. When u is even,
        it is trivial as it is a polynomial with respect to a^2. When u is odd, we can show that

            u*x^(u+v) - (u+v)*x^u + v >= u*x^(u+v) - (u+v)/2*x^(u+1) - (u+v)/2*x^(u-1) + v

        where the right-hand-side can be split into two even degree AMGMs. In fact, the right-
        hand-side can be factored by (a-1)^2*(a+1)^2.
        """
        a, b, c = self.gens
        CyclicSum = self.cyclic_sum

        v1, v2 = p - m1, m2 - p
        if v1.dot(v2) > 0:
            d1, d2 = v1.norm(), v2.norm()
            dgcd = abs(gcd(d1, d2))
            d1, d2 = int(d1//dgcd), int(d2//dgcd)
            x = a
            f1 = Poly({(d1+d2,): d1, (d1,): -(d1+d2), (0,):d2}, x)
            # solve f1 >= 0

            if (d1 + d2) % 2 == 1:
                dm = divmod(f1, Poly([1,-2,1], x))
                if not dm[1].is_zero: return None # should not happen
                f1sol = dm[0].as_expr()*(x - 1)**2
            else:
                # when (d1 + d2) is even, f1 >= 0 holds for all real number x
                # since d1 and d2 is coprime, d1 must be odd
                f2 = f1 - Poly({(d1+1,): (d1+d2)//2, (d1,):-(d1+d2), (d1-1,):(d1+d2)//2}, x)
                dm = divmod(f2, Poly([1, 0, -2, 0, 1], x))
                if not dm[1].is_zero: return None # should not happen
                f1sol = dm[0].as_expr()*(x**2 - 1)**2 + (d1+d2)//2*(x - 1)**2*x**(d1 - 1)

            x2 = (v2//d2).as_monom(a, b, c)
            sol = m1.as_monom(a, b, c) * f1sol.xreplace({x: x2})
            return CyclicSum(sol.together()), d2, d1

    def _solve_circumscribing(self, m1: CoeffMonom, m2: CoeffMonom):
        p = m1.is_circumscribing(m2)
        if p is not None:
            # e.g. s(a6-a4c2)
            sol = self.local_ineq(m1, p, m1.next())
            if sol is not None: return sol[0] / (sol[1] + sol[2])

        p = m2.is_circumscribing(m1)
        if p is not None:
            # e.g. s(a7b2-a5b3c)
            sol = self.local_ineq(p, m2, m2.next())
            if sol is not None: return sol[0] / sol[1]
            sol = self.local_ineq(p, m2.next(), m2)
            if sol is not None: return sol[0] / sol[1]

    def _solve_center(self, m1: CoeffMonom, m2: CoeffMonom):
        if not m2.is_center:
            return None

        a, b, c = self.gens
        CyclicSum, CyclicProduct = self.cyclic_sum, self.cyclic_product

        d = m2[0]
        m1 = m1.std()
        if m1[1] < d and m1[2] < d:
            # in a parallelogram region
            if m1[1] <= m1[2]:
                r = m1[2]
                v = CoeffMonom(3*d-2*r, r, r)
                v2 = CoeffMonom(r, 3*d-2*r, r)
            else:
                r = m1[1]
                v = CoeffMonom(3*d-2*r, r, r)
                v2 = CoeffMonom(r, r, 3*d-2*r)
            if m1 == v:
                sol1 = (Integer(0), Integer(1), Integer(1))
            else:
                sol1 = self.local_ineq(m1, v, v2)
            if sol1 is None:
                return None
            sol2 = CyclicProduct(a**r)*CyclicSum(a**(d-r))*CyclicSum((a**(d-r)-b**(d-r))**2)/2
            return sol1[0]/sol1[1] + sol2
        elif m1[1] == d:
            r = m1[2] # (2d-r, d, r)
            s = d - r
            return CyclicProduct(a**r) * CyclicSum(a**s*(a**s+2*c**s)*(b**s-c**s)**2)/(2*CyclicSum(a**s))
        elif m1[2] == d:
            r = m1[1]
            s = d - r
            return CyclicProduct(a**r) * CyclicSum(a**s*(a**s+2*b**s)*(b**s-c**s)**2)/(2*CyclicSum(a**s))
        else: # m1[1] > d or m1[2] > d
            # e.g. s(a6b5c-a4b4c4) = s(a6b5c-a5b5c2) + s(a5b5c2-a4b4c4)
            if m1[1] > d:
                r = m1[1]
                v = CoeffMonom(r, r, 3*d-2*r)
                v2 = CoeffMonom(3*d-2*r, r, r)
            else:
                r = m1[2]
                v = CoeffMonom(r, r, 3*d-2*r)
                v2 = CoeffMonom(r, 3*d-2*r, r)
            if m1 == v:
                sol1 = (Integer(0), Integer(1), Integer(1))
            else:
                sol1 = self.local_ineq(m1, v, v2)
            if sol1 is None:
                return None
            s = r - d
            sol2 = CyclicProduct(a**(3*d-2*r))*CyclicSum(a**s*b**s)*CyclicSum(a**(2*s)*(b**s-c**s)**2)/2
            return sol1[0]/sol1[1] + sol2

    def _solve_spiral1(self, m1: CoeffMonom, m2: CoeffMonom):
        nex = m1.next()
        nexx = nex.next()
        for p1 in m2.cycle():
            p = CoeffMonom.integer_intersection(m1, p1, nex, nexx)
            if p is not None:
                if (m1 - p1).dot(p1 - p) > 0:
                    sol1 = self.local_ineq(m1, p1, p)
                    sol2 = self._solve_circumscribing(m1, p)
                    if sol1 is not None and sol2 is not None:
                        return sol1[0]/(sol1[1]+sol1[2]) + sol2*sol1[2]/(sol1[1]+sol1[2])

        # e.g. s(a8b3-a6b3c2)
        for p1, p2 in permutations(m2.cycle(), 2):
            p = CoeffMonom.integer_intersection(m1, p1, nex, p2)
            if p is not None:
                if (m1 - p1).dot(p1 - p) > 0:
                    sol1 = self.local_ineq(m1, p1, p)
                    if p.is_center:
                        sol2 = self._solve_center(m1, p)
                        if sol2 is not None:
                            return sol1[0]/(sol1[1]+sol1[2]) + sol2*sol1[2]/(sol1[1]+sol1[2])
                        return None
                    sol2 = self._solve_circumscribing(m1, p)
                    if sol1 is not None and sol2 is not None:
                        # TODO: Simplify AMGM3(self._coeff).solve(1,(9,0,4),-1,(8,1,4))
                        def merge_cyc_sums(e1, e2):
                            e = e1 + e2
                            (v1, e1), (v2, e2) = e1.as_coeff_Mul(), e2.as_coeff_Mul()
                            if not isinstance(e1, CyclicSum) or not isinstance(e2, CyclicSum): return e
                            if not isinstance(e1.args[0], Mul) or not isinstance(e2.args[0], Mul): return e
                            if e1.args[1] != e2.args[1] or e1.args[2] != e2.args[2]: return e
                            return CyclicSum((v1*e1.args[0] + v2*e2.args[0]).together(), e1.args[1], e1.args[2])
                        return merge_cyc_sums(sol1[0], sol2*sol1[2])/(sol1[1]+sol1[2])
                else:
                    sol1 = self._solve_circumscribing(m1, p)
                    sol2 = self._solve_circumscribing(p, p1)
                    if sol1 is not None and sol2 is not None:
                        return sol1 + sol2
                # return None

        for p1, p2 in combinations(m2.cycle(), 2):
            # e.g. s(a4b4-a3b3c2) = s(a4b4-a3bc4) + s(a3bc4-a3b3c2)
            p = CoeffMonom.integer_intersection(m1, nex, p1, p2)
            if p is not None:
                if (m1 - p).dot(p - nex) > 0:
                    sol1 = self.local_ineq(m1, p, nex)
                    sol2 = self._solve_circumscribing(p, p1)
                    if sol1 is not None and sol2 is not None:
                        return sol1[0] / (sol1[1] + sol1[2]) + sol2
                # return None

    def _solve_spiral2(self, m1: CoeffMonom, m2: CoeffMonom):
        m1 = m1.std()
        d = min(m2)
        if m1[1] > m1[2]:
            v = CoeffMonom(m1[0]+m1[2]-d, m1[1], d)
        else:
            v = CoeffMonom(m1[0]+m1[1]-d, d, m1[2])
        if v[0] >= 0 and v != m2 and m1 >> v and v >> m2:
            sol1 = self._solve(m1, v)
            sol2 = self._solve(v, m2)
            if sol1 is not None and sol2 is not None:
                return sol1 + sol2

def _structsos_sparse_amgm(coeff):
    """
    Solve
    sum coeff(large) * a^u*b^v*c^w + sum coeff(small) * a^x*b^y*c^z >= 0
    where triangle Cyclic(x,y,z) is contained in the triangle Cyclic(u,v,w).
    Also, |x-y|+|y-z|+|z-x| > 0.

    In general this is only an AM-GM inequality.

    However, we shall handle special cases more carerfully. Because AM-GM
    is sometimes not so beautiful as sum of squares.
    For example,
    s(a6-a4bc) = s(a2)s((a2-b2)2)/4+s(a2(a2-bc)2)/2 >= 0 for all real numbers a,b,c.
    """
    if not len(coeff) <= 6:
        return None
    monoms = {CoeffMonom(*m).std() for m in coeff.keys()}
    monoms = list(monoms)
    if len(monoms) == 1:
        degree = coeff.total_degree()
        monoms.append(CoeffMonom(degree, 0, 0))

    def getv(m):
        v = coeff(m)
        return v if not m.is_center else v/3
    if len(monoms) == 2:
        return AMGM3(coeff).solve(getv(monoms[0]), monoms[0], getv(monoms[1]), monoms[1])


def _fixed_exponent_polys(coeff: 'Coeff', k: int):
    """Recover candidates for f(t, 1) in `sum_cyc a**k * f(b, c)`"""
    a = coeff.gens[0]
    K = coeff.domain.get_field()
    # Split an orbit equally among all positions with exponent k.
    terms = {(m[1],): K.convert(v) / m.count(k)
             for m, v in coeff.items() if m[0] == k}
    q = Poly.from_dict(terms, a, domain=K)
    j = coeff.total_degree() - 2*k
    if j < 0 or j == k:
        yield q
        return

    # Only (k, k, j) admits two different representatives. Shifting weight
    # between them leaves the cyclic sum unchanged, even for a missing orbit.
    delta = Poly.from_dict({(k,): 1, (j,): -1}, a, domain=K)
    if q(1) == 0:
        # A nonnegative polynomial vanishing at 1 must also have q'(1) = 0.
        yield q - delta.mul_ground(q.diff()(1) / (k-j))
        return

    yield q
    weight = terms.get((k,))
    if weight:
        # Also try assigning the entire orbit to either representative.
        yield q + delta.mul_ground(weight)
        yield q - delta.mul_ground(weight)


def _prove_side(q: Poly, degree: int, b, c, interval):
    proof = prove_univariate(q, interval, return_type='list')
    if proof is None:
        return None
    return (homogenize_sos(proof[0][1], degree, b, c)
            + b*homogenize_sos(proof[1][1], degree-1, b, c))


def _common_exponents(monoms):
    monoms = iter(monoms)
    exponents = set(next(monoms, ()))
    for m in monoms:
        exponents.intersection_update(m)
        if not exponents:
            break
    return sorted(exponents, reverse=True)


def structsos_cyclic_side(coeff: 'Coeff', real: int = 1) -> Optional["Expr"]:
    """
    Prove a cyclic form as `sum_cyc a**k * f(b, c)` for a common exponent k.
    Each monomial must contain k, which leaves at most three candidates.
    For centred forms also try a common exponent just in the alternating
    part, leaving a symmetric remainder to prove separately.

    Examples
    --------
    => s(ab(a-b)2(a4-3a3b+2a2b2+3b4))

    => s(a3b2c(b-c)2(b2-bc+2c2)2)+s(a5(b-c))2

    :: ineqs = []

    => s(c8(a-b)2(a4-3a3b+2a2b2+3b4))

    => s(a2(b3-2c3)2)

    => s(a2(b-c)2(b2+2c2)2)

    => s((a-b)2(a3+2b3)2)

    => s(a6(b+2c)2)

    => s(a2((b3-2b2c)2+c6))

    => s(a2(b3-(1+sqrt(2))b2c+sqrt(2)c3)2)
    """
    exponents = _common_exponents(coeff.keys())
    a, b, c = coeff.gens
    d = coeff.total_degree()
    # Prefer lower-degree univariate problems within each domain.
    for whole in (True, False):
        if whole and (not real or d % 2):
            continue
        if not whole and real >= 2:
            break
        interval = (None, None) if whole else (0, None)
        for k in exponents:
            if whole and k % 2:
                continue
            for q in _fixed_exponent_polys(coeff, k):
                side = _prove_side(q, d-k, b, c, interval)
                if side is not None:
                    return coeff.cyclic_sum(a**k * side)

    if real < 2 and not coeff.domain.is_Composite:
        return _cyclic_side_with_remainder(coeff, real)


def _cyclic_side_with_remainder(coeff: 'Coeff', real: int = 1) -> Optional["Expr"]:
    """Try `F = sum_cyc a^k (b-c)^2 h(b,c) + R` with symmetric R."""
    from .dense_cyclic import _subtract_square
    from .dense_symmetric import sym_axis
    from .solver import _structural_sos_3vars_cyclic

    # Missing reflected terms have the same exponents as their partners.
    exponents = _common_exponents((i, j, k) for (i, j, k), v in coeff.items()
                                  if v != coeff.rep.get((i, k, j), 0))
    if not exponents:
        return None

    a, b, c = coeff.gens
    d = coeff.total_degree()
    K = coeff.domain.get_field()
    square = Poly((a-1)**2, a, domain=K)
    q, rest = sym_axis(coeff, d).div(square)
    if not rest.is_zero or q.is_zero:
        return None
    delta = coeff - coeff.from_dict({(i, k, j): v for (i, j, k), v in coeff.items()})
    for k in exponents:
        # F - F(a,c,b) determines g(t) = h(t,1) - h(1,t). The same
        # derivative correction handles repeated exponents as in the direct case.
        n = d-k-2
        if n < 1:
            continue
        g, rest = next(_fixed_exponent_polys(delta, k)).div(square)
        if not rest.is_zero:
            continue
        # On the axis q >= h(t,1) + h(1,t) >= |g(t)| for t >= 0.
        if any(coeff.wrap(q.rep.eval(t)) < abs(coeff.wrap(g.rep.eval(t)))
               for t in (K.zero, K.one/2, K(2), K.one/4, K(4), K.one/10, K(10))):
            continue
        # Guess the palindromic sum by pairing coefficients of q. This is
        # only a candidate: both h and the remainder still need a proof.
        axis = [coeff.wrap(q.rep.nth(i)) for i in range(n+1)]
        h = [(coeff.unwrap(min(axis[i], axis[n-i])) + g.rep.nth(i))/2 for i in range(n+1)]
        side = _prove_side(Poly.from_list(h[::-1], a, domain=K), n, b, c, (0, None))
        if side is None:
            continue
        rem = dict(coeff.items())
        for i, v in enumerate(h):
            if v:
                _subtract_square(rem, (i, n-i, k), v)
        remainder = coeff.from_dict(rem)
        if not remainder.is_symmetric():
            continue
        sol = _structural_sos_3vars_cyclic(remainder, real=real) if remainder else 0
        if sol is not None:
            return coeff.cyclic_sum(a**k * (b-c)**2 * side) + sol
    return None
