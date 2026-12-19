"""Power sums and moments weighted by squared deviations from the mean."""
from collections import Counter
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, cast

from sympy import Add, Rational, Mul, Poly, S
from sympy.utilities.iterables import partitions

from .basis import ExchangeableBasis, mean_power_counts, orbit_terms, permutation_average
from ..majorization import extract_common_parts
from ...bivariate import homogenize_adjacent_squares, homogenize_sos
from ...univariate import IntervalProof, adjacent_squares, prove_univariate

if TYPE_CHECKING:
    from sympy import Expr

    from ..majorization import Differences, Parts, Terms
    from ...univariate import AdjacentSquares
    from .....utils.expressions import Coeff


def _distinct_draws(n: int) -> Callable[["Parts"], Dict["Parts", int]]:
    """Return a memoized expansion of the sum over distinct indices in n slots.

    Append one unrestricted draw, then remove its collisions with earlier
    draws: I(tail, k) = n P_k I(tail) - sum_i I(tail + k e_i).
    """
    @lru_cache(None)
    def distinct(parts: "Parts") -> Dict["Parts", int]:
        if not parts:
            return {(): 1}
        tail, k = parts[:-1], parts[-1]
        result = {key+(k,): n*v for key, v in distinct(tail).items()}
        for i, power in enumerate(tail):
            merged = tail[:i] + (power+k,) + tail[i+1:]
            for key, v in distinct(tuple(sorted(merged, reverse=True))).items():
                result[key] = result.get(key, 0) - v
        return result

    return distinct


def power_sum_coordinates(orbits: "Coeff") -> "Terms":
    """Convert orbit averages to products of P_k = sum(x_i**k)/n.

    All cached coefficients are integers. No partitions longer than n
    occur, even if the degree exceeds n.

    For three variables the average of ab over distinct indices is
    (3*P_1**2 - P_2)/2.

    >>> from sympy import QQ
    >>> from sympy.abc import a, b, c
    >>> from triples.utils.expressions import Coeff
    >>> orbits = Coeff((a*b).as_poly(a, b, c, domain=QQ))
    >>> power_sum_coordinates(orbits) == {(1, 1): QQ(3, 2), (2,): QQ(-1, 2)}
    True
    """
    n = orbits.nvars

    distinct = _distinct_draws(n)
    counts = [1]
    result: Dict[Parts, Any] = {}
    for parts, value in orbit_terms(orbits):
        while len(counts) <= len(parts):
            counts.append(counts[-1]*(n+1-len(counts)))
        scale = value/counts[len(parts)]
        for key, v in distinct(parts).items():
            result[key] = result.get(key, orbits.domain.zero) + scale*v
    return {key: v for key, v in result.items() if v}


def power_sum_relations(n: int, degree: int) -> Iterator[Dict["Parts", int]]:
    """Yield vanishing distinct-index sums of length n+1 as products of P_k."""
    distinct = _distinct_draws(n)
    for counts in partitions(degree, m=n+1):
        if sum(counts.values()) == n+1:
            key = tuple(j for j in sorted(counts, reverse=True) for _ in range(counts[j]))
            yield distinct(key)


def deviation_coordinates(terms: "Terms", budget: int = 50000) -> Optional["Terms"]:
    """Expand products in mu = P_1 and C_j = mean(x**j * (x-mu)**2).

    Twice summing the second differences gives
    P_k = mu**k + sum((k-1-j)*mu**(k-2-j)*C_j for j in range(k-1)).
    A sorted tuple of j's records the C factors. Homogeneity determines
    the omitted power of mu. Bound the number of sparse product updates.
    """
    result: Terms = {}
    for parts, value in terms.items():
        row: Terms = {(): value}
        for k in parts:
            if k == 1:
                continue
            budget -= (k-1)*len(row)
            if budget < 0:
                return None
            expanded = row.copy()
            for key, v in row.items():
                for j in range(k-1):
                    index = tuple(sorted(key+(j,)))
                    expanded[index] = expanded.get(index, 0) + v*(k-1-j)
            row = expanded
        for key, v in row.items():
            result[key] = result.get(key, 0) + v
    return {p: v for p, v in result.items() if v}


def recover_moment_hook(orbits: "Coeff") -> Optional["Terms"]:
    """Recognize pure hooks hidden by relations between moments when d > n.

    Divide orbit coefficients by those of mean**d. For a sum of
    c_k P_k mean**(d-k), these ratios must have the additive form
    ```
        b(parts) = sum(g(j) for j in parts),
        g(j) = sum(c_k n**(k-1) binom(j,k)/binom(d,k) for k >= 1).
    ```
    Splitting off a single unit recovers g up to its linear term.
    Check *every* orbit, including absent ones, before inverting the
    binomial transform. Skip sparse inputs to bound the table size.
    """
    n, d = orbits.nvars, orbits.total_degree()
    if d <= n or n < 3 or not orbits.domain.is_Field:
        return None
    zero = orbits.domain.zero
    ratios: Terms = {}
    scale = n**d
    for key, count in mean_power_counts(n, d):
        # Limit the dense table to twice the size of the input support.
        if len(ratios) >= 2*len(orbits.rep):
            return None
        ratios[key] = orbits.rep.get(key, zero)*scale/count

    def b(i: int, j: int, k: int) -> Any:
        return ratios[tuple(sorted((i, j, k), reverse=True))+(0,)*(n-3)]

    # First compute g(j)-j*g(1), then use g(d) = b(d,0,0).
    g = [zero, zero]
    for j in range(2, d+1):
        g.append(g[-1] + b(d-j, j, 0) - b(d-j, j-1, 1))
    slope = (b(d, 0, 0) - g[d])/d
    g = [v + j*slope for j, v in enumerate(g)]
    if any(sum(g[j] for j in key) != v for key, v in ratios.items()):
        return None

    # The kth forward difference at zero extracts the coefficient of
    # binom(j,k) in g(j).
    terms: Terms = {}
    binomial = 1
    for k in range(1, d+1):
        g = [right-left for left, right in zip(g, g[1:])]
        binomial = binomial*(d-k+1)//k
        if g[0]:
            terms[(k,)+(1,)*(d-k)] = g[0]*binomial/n**(k-1)
    return terms


def _interval_squares(poly: Poly, degree: int, xs: Sequence["Expr"]) -> Optional["Expr"]:
    """Homogenize an interval proof at x / mean(xs), without division.

    The interval generators z and n-z lift to x and the sum of all other
    variables. The requested degree can exceed deg(poly) when leading
    hook coefficients vanish.
    """
    n = len(xs)
    x = xs[0]
    mean = Add(*xs)/n
    if poly.eval(0) < 0 or poly.eval(1) < 0 or poly.eval(n) < 0:
        return None
    interval = (S.Zero, Rational(n))
    proof = cast(Optional[IntervalProof], prove_univariate(poly, interval, return_type='list'))
    if proof is None:
        return None

    # Lift the interval generators separately so the sign of n*mean-x
    # is visible without any cancellation.
    z = poly.gen
    rest = Add(*xs[1:])
    weights = {S.One: (S.One, 0), z: (x, 1), n-z: (rest, 1), z*(n-z): (x*rest, 2)}
    terms = []
    for multiplier, squares in proof:
        weight, order = weights[multiplier]
        terms.append(weight*homogenize_sos(squares, degree-order, x, mean))
    return Add(*terms)


def prove_moment_hook(coeff: "Coeff", coordinates: Sequence[Any]) -> Optional["Expr"]:
    """Return a seed whose permutation average equals the signed hook chain.

    Write P_k = mean(x**k), m = P_1, H_s = P_(d-s+1)*m**(s-1).
    For z = x/m, C_s = H_s - 2H_(s+1) + H_(s+2) is the average of
    m**d * (z-1)**2 * z**(d-s-1). The last difference D_(d-1) is
    the same formula with exponent zero, since mean(z) = 1.

    Thus the two prefix sums from the dominance projection are exactly
    the descending coefficients of a polynomial q. Its nonnegativity on
    [0,n] suffices even when some coefficients are negative. The lifted
    identity also holds at m = 0 by polynomial continuation. Try even
    powers of z-1 and adjacent squares before the full interval test.

    Examples
    --------
    :: gens = [a,b,c,d,e], sym = "sym", ineqs = [a,b,c,d,e]

    => s((b+c+d+e)(4a-b-c-d-e)2(3a-2b-2c-2d-2e)2)

    :: gens = [a,b,c,d,e,f], sym = "sym", ineqs = [a,b,c,d,e,f]

    => s(a(b+c+d+e+f)(5a-b-c-d-e-f)2(4a-2b-2c-2d-2e-2f)2)
    """
    xs = coeff.gens
    x, mu = xs[0], Add(*xs)/len(xs)
    degree = len(coordinates)-1
    weight: Optional["Expr"]
    squares = adjacent_squares([coeff.wrap(v) for v in reversed(coordinates)])
    if squares is not None:
        weight = homogenize_adjacent_squares(squares, degree, x, mu, coeff.to_sympy)
    else:
        if not (coeff.is_rational or coeff.domain.is_Algebraic or coeff.domain.is_RR):
            return None
        q = Poly.from_list(coordinates, x, domain=coeff.domain)
        weight = _interval_squares(q, degree, xs)
        if weight is None:
            return None
    return (x-mu)**2 * weight


def _sparser_moments(terms: "Terms", n: int, d: int) -> Iterator["Terms"]:
    """Try one vanishing distinct sum of length n+1 at a time.

    The short coordinates can hide long products like (P_2 - P_1**2)**3
    in five variables. For each relation, choose a multiple
    that cancels the most terms. Require a strict net support reduction.
    """
    # Only a few extra parts beyond the first n+1 ones. Bound the size
    # of the collision expansion as well as the number of relations.
    if not n < d <= min(12, n+4):
        return
    for relation in power_sum_relations(n, d):
        ratios = Counter(-terms[p]/a for p, a in relation.items() if p in terms)
        if not ratios:
            continue
        ratio, cancelled = ratios.most_common(1)[0]
        if cancelled <= len(relation.keys()-terms.keys()):
            continue
        result = terms.copy()
        for p, a in relation.items():
            result[p] = result.get(p, 0) + ratio*a
        yield {p: v for p, v in result.items() if v}


def _deviation_squares(
    coeff: "Coeff", row: "Terms", pos: int,
) -> Optional[List[Tuple["Parts", "AdjacentSquares"]]]:
    """Fix all other indices and certify each resulting row at t = x/mu."""
    groups: Dict[Parts, Dict[int, Any]] = {}
    for key, v in row.items():
        tail = key[:pos]+key[pos+1:]
        groups.setdefault(tail, {})[key[pos]] = v
    result = []
    for tail, weights in groups.items():
        values = [coeff.wrap(weights.get(i, coeff.domain.zero)) for i in range(max(weights)+1)]
        squares = adjacent_squares(values)
        if squares is None:
            return None
        result.append((tail, squares))
    return result


class MomentProducts(ExchangeableBasis):
    """Independent draws with density relative to the uniform measure.

    A fixed number of slots is needed when the mass M_0 differs from one.
    Missing parts are then zero exponents, each contributing M_0.
    """

    slots: Optional[int] = None

    def __init__(self, orbits: "Coeff"):
        super().__init__(orbits)
        self._powers: Dict[int, "Expr"] = {}

    def density(self, x: "Expr") -> "Expr":
        return S.One

    def power(self, k: int) -> "Expr":
        if k not in self._powers:
            self._powers[k] = Mul(Rational(1, len(self.xs)),
                Add(*(self.density(x)*x**k for x in self.xs)), evaluate=(len(self.xs)<=1))
        return self._powers[k]

    def weight(self, parts: "Parts", start: int) -> "Expr":
        weight = Mul(*(self.power(k) for k in parts))
        if self.slots is not None:
            weight *= self.power(0)**(self.slots-start-len(parts))
        return weight

    def render_remainder(self, terms: "Terms") -> "Expr":
        return Add(*(self.coeff.to_sympy(v)*self.weight(p, 0) for p, v in terms.items()))

    def pair_average(self, seed: "Expr", diagonal: "Expr") -> "Expr":
        a, b = self.xs[:2]
        n = len(self.xs)
        # An equal-index draw uses two copies of the density at a.
        pair = (n-1)*self.density(a)*self.density(b)*seed + self.density(a)**2*diagonal
        return permutation_average(pair, self.xs)/n

    def render_differences(self, degree: int, differences: "Differences") -> "Expr":
        """Lift each D**k H_j using k+1 marked slots and j first powers.

        The remaining slots contribute mass factors. The formula is
        polynomial even for a measure of zero mass.
        """
        x = self.xs[0]
        root = x*self.power(0)-self.power(1)
        terms = []
        for k, j, v in differences:
            if k % 2:
                raise ValueError("Moment squares require even differences")
            weight = self.weight((1,)*j, k+1)
            terms.append(self.coeff.to_sympy(v)*x**(degree-j-k)*root**k*weight)
        return permutation_average(self.density(x)*Add(*terms), self.xs)


class SquaredDeviationMoments(MomentProducts):
    """Products of C_j = mean(x**j*(x-mu)**2) of fixed rank and index sum."""

    def __init__(self, coeff: "Coeff", row: "Terms"):
        super().__init__(coeff)
        self.row = row
        key = next(iter(row))
        self.slots: int = len(key)
        self.degree = sum(key)
        self.mu = Add(*self.xs)/len(self.xs)

    def density(self, x: "Expr") -> "Expr":
        return (x-self.mu)**2

    def coordinates(self) -> "Terms":
        # deviation_coordinates emits ascending tuples including zeros.
        return {tuple(j for j in reversed(key) if j): v for key, v in self.row.items()}

    def prove_signed_hook(self, coordinates: Sequence[Any]) -> Optional["Expr"]:
        """Certify a signed combination of second differences on a finite hook.

        With L hooks, A = x*C_0 and B = C_1, the j-th second difference
        is the average of
        ```
            density(x) * x**(degree-L+1) * C_0**(slots-L)
            * (A-B)**2 * A**(L-3-j) * B**j.
        ```
        The final first difference is separate, even for a truncated chain.
        """
        length = len(coordinates)+1
        if length < 3 or not (coordinates[-1] >= 0):
            return None
        last = coordinates[-1]
        squares = adjacent_squares(coordinates[:-1])
        if squares is None:
            return None
        x = self.xs[0]
        a, b = x*self.power(0), self.power(1)
        weight = x**(self.degree-length+1)*self.power(0)**(self.slots-length)
        seed = homogenize_adjacent_squares(squares, length-3, b, a, self.coeff.to_sympy)
        proof = permutation_average(self.density(x)*weight*(a-b)**2*seed, self.xs)
        if last:
            proof += self.render_hook(self.degree, [(1, length-2, last)])
        return proof

    def prove(self, budget: int = 100000) -> Optional["Expr"]:
        if all(self.coeff.prove_implicit(v) for v in self.row.values()):
            return self.render_remainder(self.terms)
        if self.degree < 2 or len(self.row) == 1:
            return None
        # Bound the dense matching graph just as for the two-part chains.
        budget -= len(self.row)**2
        if budget < 0:
            return None
        proof = self._prove_hook(self.terms, self.degree, length=min(self.degree, self.slots))
        return proof if proof is not None else self.prove_pairs(budget)


class PowerSumBasis(MomentProducts):
    """Independent uniform draws, including coincident indices in a marked pair."""

    def coordinates(self) -> "Terms":
        return power_sum_coordinates(self.coeff)

    def prove_signed_hook(self, coordinates: Sequence[Any]) -> Optional["Expr"]:
        raw = [self.coeff.unwrap(v) if v else self.coeff.domain.zero for v in coordinates]
        seed = prove_moment_hook(self.coeff, raw)
        return permutation_average(seed, self.xs) if seed is not None else None

    def _prove_factored_hook(self, terms: "Terms") -> Optional["Expr"]:
        common, reduced = extract_common_parts(terms)
        proof = self._prove_hook(reduced, self.coeff.total_degree()-sum(common))
        return self.weight(common, 0)*proof if proof is not None else None

    def prove_hook(self) -> Optional["Expr"]:
        """Try length-limited coordinates, then recover a hidden pure hook."""
        proof = self._prove_factored_hook(self.terms)
        if proof is not None or all(len(p) == 1 or p[1] == 1 for p in self.terms):
            return proof
        hooks = recover_moment_hook(self.coeff)
        return self._prove_factored_hook(hooks) if hooks else None


def prove_deviation_moments(orbits: "Coeff", terms: "Terms") -> Optional["Expr"]:
    """Try weighted moment products in standard and sparse finite-n coordinates.

    A tuple of r indices with sum m denotes a product of r moments
    C_j = mean(x**j*(x-mu)**2) times mu**(d-2*r-m). Holding both
    r and m fixed makes dominance comparisons valid. In particular
    C_4*C_2 - C_3**2 is a transfer and C_4*C_0 - 4*C_3*C_1 + 3*C_2**2
    is half the weighted average of (a-b)**4.
    """
    if not orbits.domain.is_Field:
        return None
    proof = _prove_deviation_products(orbits, terms)
    if proof is not None:
        return proof
    for other in _sparser_moments(terms, orbits.nvars, orbits.total_degree()):
        proof = _prove_deviation_products(orbits, other)
        if proof is not None:
            return proof
    return None


def _prove_deviation_products(orbits: "Coeff", terms: "Terms") -> Optional["Expr"]:
    """Certify products of weighted moments, grouping by number of factors.

    For each group try freeing one sorted position. A block with
    coefficients of z**j*(1-z)**k*(1-r*z)**2 lifts at z=x/mu without
    division for even k. If this fails, fix the index sum as well
    and use partition dominance, hooks and pairs on each subproblem.
    """
    table = deviation_coordinates(terms)
    if table is None:
        return None
    constant = table.pop((), orbits.domain.zero)
    if not orbits.prove_implicit(constant):
        return None
    rows: Dict[int, Terms] = {}
    for p, v in table.items():
        rows.setdefault(len(p), {})[p] = v

    d = orbits.total_degree()
    xs = orbits.gens
    x, mu = xs[0], Add(*xs)/len(xs)
    chains = []
    proofs = []
    for rank, row in rows.items():
        for pos in reversed(range(rank)):
            partial = _deviation_squares(orbits, row, pos)
            if partial is not None:
                chains.extend(partial)
                break
        else:
            if rank < 2:
                return None
            groups: Dict[int, Terms] = {}
            for key, value in row.items():
                groups.setdefault(sum(key), {})[key] = value
            for degree, group in groups.items():
                proof = SquaredDeviationMoments(orbits, group).prove()
                if proof is None:
                    return None
                proofs.append(mu**(d-2*rank-degree)*proof)

    @lru_cache(None)
    def moment(j: int) -> "Expr":
        return permutation_average(x**j*(x-mu)**2, xs)

    result = orbits.to_sympy(constant)*mu**d + Add(*proofs)
    for tail, squares in chains:
        degree = d-2*(1+len(tail))-sum(tail)
        weight = Mul(*(moment(k) for k in tail))
        seed = homogenize_adjacent_squares(squares, degree, x, mu, orbits.to_sympy)
        result += weight*permutation_average((x-mu)**2*seed, xs)
    return result


def prove_moments(
    orbits: "Coeff", priority: Sequence[str] = ("hook", "deviation", "pairs"),
) -> Optional["Expr"]:
    """Try the selected strategies in order, sharing the power sum coordinates.

    Hook and pairs work in the power sums. Deviation changes generators
    to the mean and the moments weighted by (x-mean)**2. Omit a name
    from priority to skip that strategy. Return the first proof found.
    """
    powers = PowerSumBasis(orbits)
    strategies = {
        "hook": powers.prove_hook,
        "deviation": lambda: prove_deviation_moments(orbits, powers.terms),
        "pairs": powers.prove_pairs,
    }
    for name in priority:
        if name not in strategies:
            raise ValueError(f"Unknown moment strategy: {name}")
    for name in priority:
        proof = strategies[name]()
        if proof is not None:
            return proof
    return None
