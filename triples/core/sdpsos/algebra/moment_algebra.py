from bisect import bisect_left
from typing import Dict, Any, Optional, Callable, TYPE_CHECKING

from sympy import Add, Mul

from .state_algebra import CommutativeStateAlgebra
from .basis import QModuleBasis, IdealBasis

from ....utils.monomials import generate_partitions

if TYPE_CHECKING:
    from sympy import Expr, Poly
    from sympy.combinatorics import Permutation
    from .state_algebra import TERM, MONOM


def _identity(m):
    return m


def generate_monoms_mm(nvars, degree, num_moments, hom=True, standard_monom=_identity,
                       *, pure=False, normalized=False):
    """Enumerate mixed monomials under both degree and moment-count bounds.

    With pure=True only the zero ordinary head is allowed. With normalized=True
    omit all powers of the moment of 1. Both options preserve the relative order.
    """
    monoms = generate_partitions(nvars, degree, equal=False, descending=True)

    # Keep ordinary heads intact. Moment factors must use the actual canonical
    # values, in the same order as mul() and s(). The moment of 1 has zero
    # degree, so enumerate its powers separately using the remaining moment count.
    if standard_monom is _identity or standard_monom is None:
        reduced = monoms[:-1]
    else:
        representatives = {standard_monom(m) for m in monoms}
        representatives.discard((0,)*nvars)
        reduced = sorted(representatives, reverse=True)
    degrees = list(map(sum, reduced))

    zero = (0,)*nvars
    if not pure:
        rest = [[] for _ in range(degree + 1)]
        for m in monoms:
            rest[sum(m)].append(m)
        if not hom:
            for i in range(1, degree + 1):
                rest[i].extend(rest[i-1])

    new_monoms = []

    def emit(d, slots, tail):
        """
        Append all monomials x^beta * S(1)^q * T, where tail encodes the
        fixed product T of positive-degree moments with their powers.

        The ordinary exponent vector beta has nonnegative integer entries
        with |beta| = d if hom is true and |beta| <= d otherwise.
        The integer q ranges from 0 to slots, or is zero under normalization.
        """
        if pure:
            if hom and d:
                return
            heads = (zero,)
        else:
            heads = rest[d]
        for r in heads:
            new_monoms.append((r,) + tail)
        if normalized:
            return
        for power in range(1, slots + 1):
            factors = ((zero, power),) + tail
            for r in heads:
                new_monoms.append((r,) + factors)

    emit(degree, num_moments, ())
    # Single-factor powers historically appear in increasing order.
    if num_moments:
        for m, weight in zip(reduced, degrees):
            for power in range(1, min(num_moments, degree // weight) + 1):
                emit(degree - power*weight, num_moments - power, ((m, power),))

    max_count = min(degree, num_moments, len(reduced))
    if max_count < 2:
        return {m: i for i, m in enumerate(new_monoms)}, new_monoms

    # Keep the original lexicographic order of distinct factors. A table of
    # affordable indices lets us skip overweight factors without reordering.
    eligible = [[] for _ in range(degree)]
    """
    For 0 <= d < degree, eligible[d] is the increasing list of all indices
    i such that |reduced[i]| <= d. Index i denotes the moment S(x^alpha)
    with alpha = reduced[i] and |alpha| the sum of its exponents.
    """
    for i, weight in enumerate(degrees):
        for d in range(weight, degree):
            eligible[d].append(i)

    support = []

    def powers(pos, d, slots, tail):
        """
        Append all basis monomials with the fixed moment support given by
        M_j = S(x^alpha_j), where alpha_j = reduced[support[j]].

        For j < pos, tail encodes the final powers of M_j. For j >= pos,
        one copy of each M_j is already accounted for. The remaining degree
        d and moment count slots allow powers 1 + e_j for all nonnegative
        integers e_j satisfying (with both sums over j >= pos)
        ```
            sum(|alpha_j| * e_j) <= d  and  sum(e_j) <= slots.
        ```
        Each choice includes all ordinary heads and powers of S(1) allowed
        by the unused degree and moment count under the homogeneity constraint.
        """
        # One copy of each factor has already been paid for. Enumerate only
        # the extra copies, in descending lexicographic order.
        i = support[pos]
        weight = degrees[i]
        for extra in range(min(slots, d // weight), -1, -1):
            factors = ((reduced[i], extra + 1),) + tail
            if pos + 1 == len(support):
                emit(d - extra*weight, slots - extra, factors)
            else:
                powers(pos + 1, d - extra*weight, slots - extra, factors)

    def choose(start, count, d):
        """
        Append all basis monomials whose positive-degree moment support
        extends the current support by exactly count distinct indices
        ```
            start <= i_1 < ... < i_count < len(reduced),
            |reduced[i_1]| + ... + |reduced[i_count]| <= d.
        ```
        Index i denotes S(x^alpha) with alpha = reduced[i]. Here d is the
        degree left after accounting for one copy of each moment already
        in support. Include all positive powers of the selected moments,
        ordinary heads and powers of S(1) satisfying the original degree,
        homogeneity and num_moments constraints.
        """
        # Recursively enumerate the monomials.
        # Reserve at least one degree for each subsequent distinct factor.
        candidates = eligible[d - count + 1]
        for j in range(bisect_left(candidates, start), len(candidates)):
            i = candidates[j]
            support.append(i)
            if count == 1:
                powers(0, d - degrees[i], num_moments - len(support), ())
            else:
                # Recursion.
                choose(i + 1, count - 1, d - degrees[i])
            support.pop()

    for count in range(2, max_count + 1):
        choose(0, count, degree)

    # Break the recursive closures so they don't retain the basis until GC.
    choose = powers = None
    return {m: i for i, m in enumerate(new_monoms)}, new_monoms


class MixedMomentAlgebra(CommutativeStateAlgebra):
    """
    Monomials are in the form of:

    ```
        (m0, (m1, d1), (m2, d2), ...)
    ```

    where `m0, m1, m2, ...` are tuples, `d1, d2, ...` are strictly positive integers.
    Moreover, `m1 < m2 < ...` are sorted ascendingly.
    It represents:

    ```
        x**m0 * (Σ x**m1)**d1 * (Σ x**m2)**d2 * ...
    ```

    The moment operator sends a monomial to the pure moment:

    ```
        1 * (Σ x**m0) * (Σ x**m1)**d1 * (Σ x**m2)**d2 * ...
    ```

    Note that the `Σ x**m0` should be inserted to the correct position in implementation.

    `pure=True` restricts the indexed coordinates to products of moments.
    Ordinary variables remain available in the multipliers. With `normalized=True`,
    Σ(1) = 1 and applying Σ to a pure moment leaves it unchanged.

    The `standard_monom` function is used to standardize a pure moment. For example,
    if `Σ` is the complete symmetric sum over the variables, then `Σ(a*b**3*c**2) = Σ(a**3*b**2*c)`.
    The caller must provide an idempotent, degree-preserving map returning
    a tuple of nvars nonnegative integer exponents. This is not checked.
    """

    def __init__(self, nvars, degree, num_moments, is_homogeneous=True, standard_monom=None,
                 *, pure=False, normalized=False):
        if degree < 0:
            raise ValueError("degree must be nonnegative.")
        self.nvars = nvars
        self.degree = degree
        if num_moments < 0:
            raise ValueError("num_moments must be nonnegative.")
        self.num_moments = num_moments
        self.pure = pure
        self.normalized = normalized
        self.is_homogeneous = is_homogeneous
        if standard_monom is None:
            standard_monom = _identity
        self.standard_monom = standard_monom

        self._dict_monoms, self._inv_monoms = generate_monoms_mm(
            nvars, degree, num_moments, hom=is_homogeneous, standard_monom=standard_monom,
            pure=pure, normalized=normalized)

    def _hashable_content(self):
        # A callable may define value equality or be unhashable. Use its identity.
        return super()._hashable_content() + (
            self.num_moments, id(self.standard_monom), self.pure, self.normalized)

    def _repr_args(self):
        args = super()._repr_args()
        args.append(f"num_moments={self.num_moments}")
        if self.standard_monom is not _identity:
            args.append(f"standard_monom={self.standard_monom!r}")
        if self.pure:
            args.append("pure=True")
        if self.normalized:
            args.append("normalized=True")
        return args

    def gen_monom(self, i: Optional[int]) -> "MONOM":
        if i is None:
            return ((0,) * self.nvars,)
        return ((0,) * i + (1,) + (0,) * (self.nvars - i - 1),)

    def total_degree(self, monom: "MONOM") -> int:
        return sum(monom[0]) + sum([sum(m) * mul for m, mul in monom[1:]])

    def permute_monom(self, monom: "MONOM", perm: "Permutation") -> "MONOM":
        arr = perm._array_form
        m0 = tuple(monom[0][i] for i in arr)
        moments = {}
        for m, power in monom[1:]:
            m = self.standard_monom(tuple(m[i] for i in arr))
            moments[m] = moments.get(m, 0) + power
        return (m0,) + tuple(sorted(moments.items()))

    def s(self, term: "TERM") -> "TERM":
        m, c = term
        if self.normalized and not any(m[0]):
            return term
        m0 = self.standard_monom(m[0])
        for i in range(1, len(m)):
            if m[i][0] == m0:
                return ((0,) * len(m0),) + m[1:i] + ((m0, m[i][1] + 1),) + m[i+1:], c
            if m[i][0] > m0:
                return ((0,) * len(m0),) + m[1:i] + ((m0, 1),) + m[i:], c
        return ((0,) * len(m0),) + m[1:] + ((m0, 1),), c

    def as_expr(self, poly: "Poly", state_operator: Optional[Callable[["Expr"], "Expr"]]=None) -> "Expr":
        """Convert a polynomial in this algebra to sympy Expr."""
        if state_operator is None:
            state_operator = lambda x: x
        gens = poly.gens
        me = lambda m: Mul(*[gen**i for gen, i in zip(gens, m)])
        med = lambda md: state_operator(me(md[0]))**md[1]
        return Add(*[Mul(c, me(m[0]), *[med(_) for _ in m[1:]]) for m, c in poly.terms()])

    def mul(self, term1: "TERM", term2: "TERM") -> "TERM":
        m1, c1 = term1
        m2, c2 = term2
        m01, m02 = m1[0], m2[0]
        m0 = tuple(i + j for i, j in zip(m01, m02))
        concat = []

        l1, l2 = len(m1), len(m2)
        p1 = 1
        p2 = 1
        while p1 < l1 and p2 < l2:
            if m1[p1][0] < m2[p2][0]:
                concat.append(m1[p1])
                p1 += 1
            elif m1[p1][0] > m2[p2][0]:
                concat.append(m2[p2])
                p2 += 1
            else: # m1[p1][0] == m2[p2][0]
                concat.append((m1[p1][0], m1[p1][1] + m2[p2][1]))
                p1 += 1
                p2 += 1
        concat = tuple(concat)
        if p1 < l1:
            concat = concat + m1[p1:]
        if p2 < l2:
            concat = concat + m2[p2:]
        return (m0,) + concat, c1 * c2

    def infer_bases(self, poly: "Poly", qmodule: Dict[Any, "Poly"], ideal: Dict[Any, "Poly"]):
        is_homogeneous = self.is_homogeneous
        degree = self.degree

        def count(m):
            # counts of moments
            return sum(power for _, power in m[1:])

        def multiplier_basis(generator, power):
            # A nonzero ordinary head always costs one outer moment. A pure
            # multiplier avoids that cost only on normalized, pure terms.
            m = max(map(count, generator.rep), default=0)
            spare = self.num_moments - m - 1
            mixed_bound = spare // power

            pure_bound = mixed_bound
            if self.normalized and not any(any(t[0]) and count(t) == m for t in generator.rep):
                # Normalized and the generator is pure moment.
                # E(generator) has the same counts of outer moments as the generator.
                pure_bound = (spare + 1) // power
            if pure_bound < 0:
                return None

            indices, basis = generate_monoms_mm(
                self.nvars, (degree - generator.total_degree())//power, pure_bound,
                hom=is_homogeneous, standard_monom=self.standard_monom,
                pure=mixed_bound < 0, normalized=self.normalized)

            if 0 <= mixed_bound < pure_bound:
                # Only pure factors can use the last slot. In a Gram cross
                # term the other factor then has room for the outer moment.
                basis = [b for b in basis if not any(b[0]) or count(b) <= mixed_bound]
                indices = {b: j for j, b in enumerate(basis)}
            return indices, basis

        qmodule_bases = {}
        for key, q in qmodule.items():
            d = q.total_degree()
            if is_homogeneous and ((degree - d)%2 != 0 or (not q.is_homogeneous)):
                qmodule_bases[key] = QModuleBasis(self, q, basis=[])
                continue
            if d > degree:
                qmodule_bases[key] = QModuleBasis(self, q, basis=[])
                continue
            result = multiplier_basis(q, 2)
            if result is None:
                continue
            dict_basis, basis = result
            qmodule_bases[key] = QModuleBasis(self, q, basis=basis, dict_basis=dict_basis)

        ideal_bases = {}
        for key, i in ideal.items():
            d = i.total_degree()
            if is_homogeneous and (not i.is_homogeneous):
                ideal_bases[key] = IdealBasis(self, i, basis=[])
                continue
            if d > degree:
                ideal_bases[key] = IdealBasis(self, i, basis=[])
                continue
            result = multiplier_basis(i, 1)
            if result is None:
                continue
            dict_basis, basis = result
            ideal_bases[key] = IdealBasis(self, i, basis=basis, dict_basis=dict_basis)

        return qmodule_bases, ideal_bases
