from itertools import product
from typing import Dict, Optional, Any, TYPE_CHECKING

from sympy import Add, Mul
from sympy.matrices.expressions import MatrixExpr, Identity as MatIdentity

from .state_algebra import StateAlgebra
from .basis import QModuleBasis, TwoSidedIdealBasis
from .pseudo_poly import PseudoPoly

if TYPE_CHECKING:
    from sympy import Poly, Expr
    from sympy.combinatorics.permutations import Permutation
    from .state_algebra import TERM, MONOM


def generate_monoms_nc(nvars, degree, hom=True):
    def generate_monom_nc_hom(nvars, degree):
        return list(product(range(nvars), repeat=degree))

    monoms = generate_monom_nc_hom(nvars, degree)
    if not hom:
        for i in range(degree - 1, -1, -1):
            monoms += generate_monom_nc_hom(nvars, i)

    def compress(monom):
        m = []
        pre = -1
        cnt = 0
        for x in monom:
            if x == pre:
                cnt += 1
            else:
                m.append((pre, cnt))
                pre = x
                cnt = 1
        m.append((pre, cnt))
        return tuple(m[1:]) # remove the first element (which is -1)

    monoms = [compress(monom) for monom in monoms]
    dict_monoms = {monom: i for i, monom in enumerate(monoms)}
    inv_monoms = monoms
    return dict_monoms, inv_monoms


class NCPolyRing(StateAlgebra):
    """
    Basic noncommutative polynomial ring (free algebra). A monomial
    `a1**d1*a2**d2*...*an**dn` is represented by `((a1, d1), (a2, d2), ..., (an, dn))`.
    Here `a1, a2, ..., an` are hermitian variables and might include duplicated variables.
    However, it is important that `a_{i}!=a_{i+1}`. The degrees
    `d1, ..., dn` are nonnegative integers.

    To allow inverses like `a^{-1}`, one must add `a1^{-1}` to the variables
    and define the relation `a*a^{-1}=a^{-1}*a=1`.
    """
    def __init__(self, nvars, degree, is_homogeneous=True, symmetry=None):
        if degree < 0:
            raise ValueError("degree must be nonnegative.")
        self.nvars = nvars
        self.degree = degree
        self.is_homogeneous = is_homogeneous
        self.symmetry = symmetry

        self._dict_monoms, self._inv_monoms = generate_monoms_nc(
            nvars, degree, hom=is_homogeneous
        )

    def has_real_coefficients(self, poly) -> bool:
        rep = poly.rep
        dom = rep.dom
        if not (dom.is_ZZ or dom.is_QQ or dom.is_RR
                or (dom.is_AlgebraicField and dom.ext.is_real is True)):
            if any(c.is_commutative is not True or c.is_real is False for c in poly.coeffs()):
                return False
        return True

    def is_self_adjoint(self, poly) -> bool:
        """Real coefficients and self-adjoint letters, as assumed by adjoint()."""
        return self.has_real_coefficients(poly) and all(
            poly.rep.get(m[::-1]) == c for m, c in poly.rep.items())

    def s(self, term: "TERM") -> "TERM":
        return term

    def gen_monom(self, i: Optional[int]) -> "MONOM":
        if i is None:
            return ()
        return ((i, 1),)

    def total_degree(self, monom: "MONOM") -> int:
        return sum(_[1] for _ in monom) if len(monom) else 0

    def as_expr(self, poly: "Poly", state_operator=None) -> "Expr":
        if isinstance(poly, PseudoPoly):
            gens = poly.gens

            identity = 1
            for g in gens:
                if isinstance(g, MatrixExpr):
                    identity = MatIdentity(g.shape[0])

            # always cast the type by multiplying with identity
            terms = [Mul(coeff, identity, *[gens[i]**v for i, v in monom])
                     for monom, coeff in poly.terms()]
            ret = Add(*terms)
        else:
            ret = poly.as_expr()
        return ret if state_operator is None else state_operator(ret)

    def mul(self, term1: "TERM", term2: "TERM") -> "TERM":
        (t1, v1), (t2, v2) = term1, term2
        if len(t1) and len(t2) and t1[-1][0] == t2[0][0]: # same alphabet
            t = t1[:-1] + ((t1[-1][0], t1[-1][1] + t2[0][1]),) + t2[1:]
        else:
            t = t1 + t2 # tuple concat
        return (t, v1 * v2)

    def adjoint(self, term: "TERM") -> "TERM":
        return (term[0][::-1], term[1])

    def permute_monom(self, monom: "MONOM", perm: "Permutation") -> "MONOM":
        # Exponents are pulled back by perm, so word indices use its inverse.
        arr = perm._array_form
        inverse = [0] * len(arr)
        for i, j in enumerate(arr):
            inverse[j] = i
        return tuple((inverse[i], v) for i, v in monom)

    def infer_bases(self, poly: "Poly", qmodule: Dict[Any, "Poly"], ideal: Dict[Any, "Poly"]):
        is_homogeneous = self.is_homogeneous
        degree = self.degree

        qmodule_bases = {}
        for key, q in qmodule.items():
            d = q.total_degree()
            if is_homogeneous and ((degree - d)%2 != 0 or (not q.is_homogeneous)):
                qmodule_bases[key] = QModuleBasis(self, q, basis=[])
                continue
            if d > degree:
                qmodule_bases[key] = QModuleBasis(self, q, basis=[])
                continue
            dict_basis, basis = generate_monoms_nc(
                self.nvars, (degree - d)//2, hom=is_homogeneous)
            qmodule_bases[key] = QModuleBasis(self, q, basis=basis, dict_basis=dict_basis)

        word_cache = {}

        def words(d):
            if d not in word_cache:
                word_cache[d] = generate_monoms_nc(self.nvars, d)[1]
            return word_cache[d]

        def word_pairs(h):
            r = degree - h.total_degree()
            if r < 0 or h.is_zero or (is_homogeneous and not h.is_homogeneous):
                return
            for total in ([r] if is_homogeneous else range(r, -1, -1)):
                for i in range(total + 1):
                    yield from product(words(i), words(total - i))

        ideal_bases = {key: TwoSidedIdealBasis(self, h, word_pairs(h))
                       for key, h in ideal.items()}

        return qmodule_bases, ideal_bases
