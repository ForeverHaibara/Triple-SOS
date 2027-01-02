from collections import defaultdict
from typing import List, Tuple, Dict, Any, Callable, Optional, TYPE_CHECKING

from sympy import Domain
from sympy.combinatorics import PermutationGroup, Permutation

from .pseudo_poly import PseudoPoly
from ....sdp.arithmetic import rep_matrix_from_dict
from ....utils.monomials import identify_symmetry

if TYPE_CHECKING:
    from sympy import Expr, Poly
    from sympy.matrices import MutableDenseMatrix as Matrix
    from .state_algebra import StateAlgebra, MONOM, TERM

class SOSBasis:
    """
    Customized SOSBasis MUST implement `localizing_matrix`.
    """
    algebra: "StateAlgebra"
    _dict_basis: Dict[Any, int] # basis: index
    _basis: List[Any]
    symmetry: Optional[PermutationGroup] = None

    def __init__(self, algebra: "StateAlgebra", basis: List[Any]):
        self.algebra = algebra
        self._basis = basis

    @property
    def is_commutative(self) -> bool:
        return self.algebra.is_commutative

    @property
    def is_cyclic_equivalent(self) -> bool:
        return self.algebra.is_cyclic_equivalent

    def __len__(self):
        return len(self._basis)

    def _localizing_mapping(self, domain: Any) -> Callable[[int, int], Dict["MONOM", "Expr"]]:
        raise NotImplementedError

    def localizing_matrix(self, domain: Any):
        raise NotImplementedError

    def get_equal_entries(self) -> List[List[int]]:
        return []

    def _identify_symmetry(self, poly: "Poly") -> Optional[PermutationGroup]:
        algebra, group = self.algebra, self.algebra.symmetry
        if group is None:
            return None
        if isinstance(poly, PseudoPoly):
            # The ordinary polynomial helper assumes flat exponent tuples.
            if all(algebra.is_symmetric(poly, p) for p in group.generators):
                return group
            return group.subgroup_search(lambda p: algebra.is_symmetric(poly, p))
        return identify_symmetry(poly, group)

    def get_symmetry_representation(self, **kwargs) -> Tuple[PermutationGroup, Callable]:
        G = self.symmetry

        if G is None:
            n = len(self._basis)
            def func(g: Permutation) -> list:
                return list(range(n))
            return PermutationGroup(Permutation(size=1)), func

        def func(g: Permutation) -> list:
            basis, inv = self._basis, self._dict_basis
            perm = self.algebra.permute_monom
            return [inv[perm(b, g)] for b in basis]
        return G, func

    def as_expr(self, coeff, vec, expr=None, adjoint_operator=None, state_operator=None) -> "Expr":
        raise NotImplementedError

class QModuleBasis(SOSBasis):
    qmodule: "Poly"
    def __init__(self,
        algebra: "StateAlgebra",
        qmodule: "Poly",
        basis: List["MONOM"]=[],
        dict_basis: Dict["MONOM", int]=None
    ):
        self.qmodule = qmodule
        self.algebra = algebra
        self._basis = basis
        self._dict_basis = dict_basis
        if dict_basis is None:
            self._dict_basis = {b: i for i, b in enumerate(basis)}

        self.symmetry = self._identify_symmetry(qmodule)

    def _nc_localizing_mapping(self, domain: Any=None) -> Callable[[int, int], List["TERM"]]:
        if domain is None:
            domain = self.qmodule.domain
        algebra = self.algebra
        qmodule = algebra.terms(self.qmodule.set_domain(domain))
        one, zero = domain.one, domain.zero
        mul, state, adjoint, index = algebra.mul, algebra.s, algebra.adjoint, algebra.index
        basis = self._basis
        basis_star = [adjoint((m, one)) for m in basis]
        def _mapping(i, j):
            vec = defaultdict(lambda : zero)
            m1, m2 = basis_star[i], (basis[j], one)
            for t in qmodule:
                t2 = mul(m1, mul(t, m2))
                st2 = state(t2)
                vec[index(st2[0])] += st2[1]
            return {k: v for k, v in vec.items() if v != zero}
        return _mapping

    def _comm_localizing_mapping(self, domain: Any=None) -> Callable[[int, int], Dict["MONOM", "Expr"]]:
        if domain is None:
            domain = self.qmodule.domain
        algebra = self.algebra
        qmodule = algebra.terms(self.qmodule.set_domain(domain))
        one, zero = domain.one, domain.zero
        mul, state, _, index = algebra.mul, algebra.s, algebra.adjoint, algebra.index
        basis = self._basis
        def _mapping(i, j):
            vec = defaultdict(lambda : zero)
            m1m2 = mul((basis[i], one), (basis[j], one))
            for t in qmodule:
                t2 = mul(t, m1m2)
                st2 = state(t2)
                vec[index(st2[0])] += st2[1]
            return {k: v for k, v in vec.items() if v != zero}
        return _mapping

    def _localizing_mapping(self, domain: Any=None) -> Callable[[int, int], Dict["MONOM", "Expr"]]:
        if self.is_commutative:
            return self._comm_localizing_mapping(domain)
        return self._nc_localizing_mapping(domain)

    def localizing_matrix(self, domain: Any=None) -> "Matrix":
        if domain is None:
            domain = self.qmodule.domain
        mapping = self._localizing_mapping(domain)
        N, n = len(self.algebra), len(self)

        if isinstance(domain, Domain):
            rows = defaultdict(lambda : {})
            if self.is_commutative:
                for i in range(n):
                    for t, v in mapping(i, i).items():
                        rows[t][i*(n+1)] = v
                    for j in range(i+1, n):
                        for t, v in mapping(i, j).items():
                            rows[t][i*n+j] = 2*v
            else:
                for i in range(n):
                    # for t, v in mapping(i, i).items():
                    #     rows[t][i*(n+1)] = v
                    for j in range(n):
                        for t, v in mapping(i, j).items():
                            rows[t][i*n+j] = v
            return rep_matrix_from_dict(rows, (N, n**2), domain)
        raise NotImplementedError

    def get_equal_entries(self) -> List[List[int]]:
        # This might be temporary, in the future there might be more symmetries,
        # e.g. sign symmetries, finite matrix group. And there might be a Wedderburn decomposition.
        symmetry = self.symmetry
        if symmetry is None:
            return []

        pm = self.algebra.permute_monom
        dict_basis, basis = self._dict_basis, self._basis
        n = len(self)
        equal_entries = []
        visited = set()
        for i in range(n):
            m1 = basis[i]
            for j in range(i, n):
                if i*n+j in visited:
                    continue

                m2 = basis[j]
                s = {i*n+j, j*n+i}
                for p in symmetry.elements:
                    m3, m4 = pm(m1, p), pm(m2, p)
                    i2, j2 = dict_basis.get(m3), dict_basis.get(m4)
                    if i2 is not None and j2 is not None:
                        s.add(i2*n+j2)
                visited.update(s)
                equal_entries.append(list(s))
        return equal_entries

    def as_expr(self, coeff, vec, expr=None, adjoint_operator=None, state_operator=None) -> "Expr":
        raise NotImplementedError


class IdealBasis(SOSBasis):
    ideal: "Poly"
    def __init__(self,
        algebra: "StateAlgebra",
        ideal: "Poly",
        basis: List["MONOM"]=[],
        dict_basis: Dict["MONOM", int]=None
    ):
        self.ideal = ideal
        self.algebra = algebra
        self._basis = basis
        self._dict_basis = dict_basis
        if dict_basis is None:
            self._dict_basis = {b: i for i, b in enumerate(basis)}

        self.symmetry = self._identify_symmetry(ideal)

    def _localizing_mapping(self, domain: Any=None) -> Callable[[int], List["TERM"]]:
        if domain is None:
            domain = self.ideal.domain
        algebra = self.algebra
        ideal = algebra.terms(self.ideal.set_domain(domain))
        one, zero = domain.one, domain.zero
        mul, state, _, index = algebra.mul, algebra.s, algebra.adjoint, algebra.index
        basis = self._basis
        def _mapping(i):
            vec = defaultdict(lambda : zero)
            m1 = (basis[i], one)
            for t in ideal:
                t2 = mul(t, m1)
                st2 = state(t2)
                vec[index(st2[0])] += st2[1]
            return {k: v for k, v in vec.items() if v != zero}
        return _mapping

    def localizing_matrix(self, domain: Any=None) -> "Matrix":
        if domain is None:
            domain = self.ideal.domain
        mapping = self._localizing_mapping(domain)
        N, n = len(self.algebra), len(self)

        if isinstance(domain, Domain):
            rows = defaultdict(lambda : {})
            for i in range(n):
                for t, v in mapping(i).items():
                    rows[t][i] = v
            return rep_matrix_from_dict(rows, (N, n), domain)
        raise NotImplementedError


    def get_equal_entries(self) -> List[List[int]]:
        # This might be temporary, in the future there might be more symmetries,
        # e.g. sign symmetries, finite matrix group. And there might be a Wedderburn decomposition.
        symmetry = self.symmetry
        if symmetry is None:
            return []

        pm = self.algebra.permute_monom
        dict_basis, basis = self._dict_basis, self._basis
        n = len(self)
        equal_entries = []
        visited = set()
        for i in range(n):
            m1 = basis[i]
            if i in visited:
                continue

            s = {i}
            for p in symmetry.elements:
                m3 = pm(m1, p)
                i2 = dict_basis.get(m3)
                if i2 is not None:
                    s.add(i2)
            visited.update(s)
            equal_entries.append(list(s))
        return equal_entries


class TwoSidedIdealBasis(IdealBasis):
    """Free coefficients of u h v and, when independent, u h* v in a free algebra."""

    def __init__(self, algebra, ideal, pairs):
        adj = ideal.adjoint()
        flags = (False,) if adj.rep == ideal.rep or adj.rep == (-ideal).rep else (False, True)
        super().__init__(algebra, ideal, [(u, star, v) for u, v in pairs for star in flags])

    def _localizing_mapping(self, domain=None):
        algebra = self.algebra
        if domain is None:
            domain = self.ideal.domain
        terms = algebra.terms(self.ideal.set_domain(domain))
        generators = (terms, [algebra.adjoint(t) for t in terms])
        mul, index, one = algebra.mul, algebra.index, domain.one

        def _mapping(i):
            u, star, v = self._basis[i]
            # Concatenation with fixed words is injective in the free algebra.
            column = {}
            for t in generators[star]:
                word, c = mul(mul((u, one), t), (v, one))
                column[index(word)] = c
            return column
        return _mapping

    def get_equal_entries(self):
        return []
