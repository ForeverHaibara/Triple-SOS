"""Vandermonde reduction on equal-variable subspaces of symmetric forms."""
from functools import lru_cache, reduce
from itertools import combinations, product
from math import factorial
from operator import mul
from typing import TYPE_CHECKING, Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

from sympy import Add, Mul, prod
from sympy.polys.rings import PolyRing
from sympy.utilities.iterables import multiset_permutations

if TYPE_CHECKING:
    from sympy import Expr
    from sympy.polys.rings import PolyElement

    from ....utils.expressions import Coeff


_Exponents = Tuple[int, ...]
# The scalar type depends on the SymPy coefficient domain.
_OrbitCoeffs = Dict[_Exponents, Any]
_Column = Tuple["PolyElement", ...]
_LiftTerms = List[Tuple["PolyElement", "PolyElement"]]


def _collision_shapes(n: int, degree: int) -> List[Tuple[int, ...]]:
    """List multiplicity partitions whose squared column Vandermondes fit the degree.

    >>> _collision_shapes(6, 6)
    [(6,), (5, 1), (4, 2), (4, 1, 1), (3, 3)]
    """
    shapes: List[Tuple[int, Tuple[int, ...]]] = []

    def extend(prefix: Tuple[int, ...], left: int, bound: int, cost: int) -> None:
        if not left:
            shapes.append((cost, prefix))
            return
        row = len(prefix)
        # All boxes left after this row cost at least 2*(row+1) each.
        lower = max(1, (row+1)*left - (degree-cost)//2)
        for size in range(min(bound, left), lower-1, -1):
            extend(prefix + (size,), left-size, size, cost + 2*row*size)

    extend((), n, n, 0)
    shapes.sort(key=lambda item: item[0])
    return [p for _, p in shapes]


def _orbit_coeffs(poly: "PolyElement") -> _OrbitCoeffs:
    """Coefficients in the basis of permutation *averages* of monomials."""
    result: _OrbitCoeffs = {}
    zero = poly.ring.domain.zero
    for powers, value in poly.items():
        key = tuple(sorted((j for j in powers if j), reverse=True))
        result[key] = result.get(key, zero) + value
    return {k: v for k, v in result.items() if v}


def _orbit_trace(orbits: _OrbitCoeffs, shape: Tuple[int, ...], ring: PolyRing) -> "PolyElement":
    """Restrict a permutation average by drawing its marked slots without replacement.

    Of the six pairs in (z,z,z,u), three give `z**2` and three give `z*u`.

    >>> from sympy import QQ
    >>> from sympy.polys.rings import ring
    >>> R, z, u = ring('z,u', QQ)
    >>> _orbit_trace({(1, 1): QQ.one}, (3, 1), R) == (z**2 + z*u)/2
    True
    """
    if all(m == 1 for m in shape):
        # Each exponent vector now occurs equally often. Enumerate its orbit
        # directly instead of allocating all intermediate sampling states.
        terms: Dict[_Exponents, Any] = {}
        for key, v in orbits.items():
            powers = key + (0,)*(len(shape)-len(key))
            stabilizer = prod(factorial(powers.count(i)) for i in set(powers))
            value = v*stabilizer/factorial(len(shape))
            terms.update((tuple(k), value) for k in multiset_permutations(powers))
        return ring.from_dict(terms)

    @lru_cache(None)
    def draw(powers: _Exponents, counts: Tuple[int, ...]) -> "PolyElement":
        if not powers:
            return ring.one
        result = ring.zero
        for i, count in enumerate(counts):
            if count:
                rest = counts[:i] + (count-1,) + counts[i+1:]
                result += count * ring.gens[i]**powers[0] * draw(powers[1:], rest)
        return result.quo_ground(sum(counts))

    return sum((draw(key, shape).mul_ground(v) for key, v in orbits.items()), ring.zero)


def _columns(xs: _Column, shape: Tuple[int, ...]) -> List[_Column]:
    columns = []
    start = 0
    for height in range(len(shape), 0, -1):
        count = shape[height-1] - (shape[height] if height < len(shape) else 0)
        for _ in range(count):
            columns.append(xs[start:start+height])
            start += height
    return columns


def _vandermonde(xs: Sequence["PolyElement"]) -> "PolyElement":
    return reduce(mul, (a-b for a, b in combinations(xs, 2)), xs[0].ring.one)


def _nonnegative(coeff: "Coeff", values: Iterable[Any]) -> bool:
    try:
        return all(coeff.prove_implicit(v) for v in values)
    except TypeError:
        return False


def _balanced(xs: Sequence["PolyElement"], degree: int) -> "PolyElement":
    """Average products with exponents differing by at most one."""
    q, r = divmod(degree, len(xs))
    ring = xs[0].ring
    base = prod(xs)**q if q else ring.one
    if not r:
        return base
    count = factorial(len(xs)) // (factorial(r)*factorial(len(xs)-r))
    return base * sum((reduce(mul, s, ring.one) for s in combinations(xs, r)),
                      ring.zero).quo_ground(count)


def _lift_weights(coeff: "Coeff", w: "PolyElement", columns: Sequence[_Column]) -> Iterator[_LiftTerms]:
    """Yield lists of (nonnegative weight, square root) matching the face quotient."""
    ring = coeff.ring
    top = columns[0]
    positive = _nonnegative(coeff, w.values())
    # A symmetric quotient can be evaluated in any order in the tallest column.
    if all(w.get(key[:i] + (key[i+1], key[i]) + key[i+2:]) == value
           for key, value in w.items() for i in range(len(top)-1)):
        def embed(poly: "PolyElement") -> "PolyElement":
            return ring.from_dict({k+(0,)*(ring.ngens-len(k)): v for k, v in poly.items()})
        if positive:
            yield [(embed(w), ring.one)]
        elif coeff.is_rational:
            exponent = tuple(map(min, zip(*w)))
            monomial = w.ring.from_dict({exponent: coeff.domain.one})
            scalar, factors = w.exquo(monomial).sqf_list()
            if scalar > 0 and all(m % 2 == 0 for _, m in factors):
                root = reduce(mul, (f**(m//2) for f, m in factors), w.ring.one)
                yield [(embed(monomial).mul_ground(scalar), embed(root))]

    if len(top) != 2 or len(columns[-1]) != 1:
        return
    pairs = [c for c in columns if len(c) == 2]
    singles = [c[0] for c in columns if len(c) == 1]
    z = sum(singles, ring.zero).quo_ground(len(singles))
    pair_sum = sum((a+b for a, b in pairs), ring.zero).quo_ground(len(pairs))
    u = pair_sum-z
    zero = coeff.domain.zero
    if len(pairs) == 1 and all(sum(e) == 3 for e in w):
        # The two orientations of a(a+t*b-z)^2 have cubic coefficients
        # whose mixed-term difference is 4*t-3 on the singleton axis.
        A, B, C, D = (w.get(e, zero) for e in ((0,3), (1,2), (2,1), (3,0)))
        if A and _nonnegative(coeff, [A]):
            t = (3+(B-C)/A)/4
            v = C-A*(t-1)**2
            if _nonnegative(coeff, [v, D]):
                a, b = pairs[0]
                yield [(A*a, a+t*b-z), (A*b, b+t*a-z),
                       (v*a*b*(a+b)+D*z**3, ring.one)]
    if all(sum(e) == 1 for e in w):
        A, B = w.get((1,0), zero), w.get((0,1), zero)
        if _nonnegative(coeff, [A-B, B]):
            yield [((A-B)*z+B*pair_sum, ring.one)]
    if positive:
        products = [a*b for a, b in pairs]
        for mixed in (True, False):
            terms = []
            for (i, j), v in w.items():
                h = min(i, j) if mixed else j % 2
                h -= (j-h) % 2
                if not 0 <= h <= i:
                    break
                weight = _balanced(singles, i-h)*_balanced(products, h)
                terms.append((weight.mul_ground(v), u**((j-h)//2)))
            else:
                yield terms


def _face_lifts(coeff: "Coeff", w: "PolyElement", columns: Sequence[_Column]) -> Iterator[_LiftTerms]:
    yield from _lift_weights(coeff, w, columns)
    # On a live column of height h the entries are the first h row values.
    # Draw h-previous slots at each new height. Exactly one set of draws
    # covers every row value once; all other choices kill the Vandermonde.
    reps = {len(c): c for c in columns}
    k = len(columns[0])
    if k >= 3 and len(reps) > 1:
        tail, rem = w.div(_vandermonde(w.ring.gens)**2)
        if not rem and _nonnegative(coeff, tail.values()):
            draws, previous = [], 0
            for h in sorted(reps):
                draws.append(combinations(reps[h], h-previous))
                previous = h
            terms = []
            for choice in product(*draws):
                slots = tuple(x for group in choice for x in group)
                weight = sum((reduce(mul, (x**i for x, i in zip(slots, e)), coeff.ring.one)
                              .mul_ground(v) for e, v in tail.items()), coeff.ring.zero)
                terms.append((weight, _vandermonde(slots)))
            yield terms
    # Split off extra even difference powers shared by equal-height columns.
    for h in sorted({len(c) for c in columns if len(c) > 1}):
        difference = _vandermonde(w.ring.gens[:h])**2
        power, tail = 0, w
        while tail:
            quotient, rem = tail.div(difference)
            if rem:
                break
            power, tail = power+1, quotient
        if power:
            # Keep the column Vandermondes factored when displaying the proof.
            roots = [_vandermonde(c) for c in columns if len(c) == h]
            q, r = divmod(power, len(roots))
            common = prod(roots)**q
            count = factorial(len(roots)) // (factorial(r)*factorial(len(roots)-r))
            for terms in _lift_weights(coeff, tail, columns):
                yield [(weight.quo_ground(count), root*common*prod(subset))
                       for weight, root in terms for subset in combinations(roots, r)]
                if len(roots) > 1:
                    # The mean squared discriminant plus a variance of column
                    # sums has the same trace. On (b,b) this is V_n / b**2.
                    sums = [sum(c) for c in columns if len(c) == h]
                    variance = sum((a-b)**(h*(h-1)) for a, b in combinations(sums, 2))
                    envelope = sum(x**2 for x in roots)/len(roots) + variance/len(roots)**2
                    # Keep the envelope as an explicit sum of squares at render time.
                    # For even powers it can instead go inside a single square.
                    if power % 2 == 0:
                        yield [(weight, root*envelope**(power//2)) for weight, root in terms]
                    else:
                        base = envelope**(power//2)
                        squares = [(x, len(roots)) for x in roots]
                        squares.extend(((a-b)**(h*(h-1)//2), len(roots)**2)
                                       for a, b in combinations(sums, 2))
                        yield [(weight.quo_ground(den), root*base*x)
                               for weight, root in terms for x, den in squares]


def _negative_binary_value(coeff: "Coeff", residual: _OrbitCoeffs) -> bool:
    """Check the exact margin at vectors with j ones and n-j zeros."""
    if not coeff.is_rational:
        return False
    totals: Dict[int, Any] = {}
    for key, v in residual.items():
        totals[len(key)] = totals.get(len(key), coeff.domain.zero) + v
    n = coeff.nvars
    support = max(totals)
    for j in range(n+1):
        probability = coeff.domain.one
        value = totals.get(0, coeff.domain.zero)
        for s in range(1, min(j, support)+1):
            probability = probability*(j-s+1)/(n-s+1)
            value += probability*totals.get(s, coeff.domain.zero)
        if value < 0:
            return True
    return False


def _sweep(coeff: "Coeff", residual: Optional[_OrbitCoeffs] = None) -> Optional["Expr"]:
    """Subtract certified blocks in normalized monomial-orbit coordinates.

    Each column of height h contains the first h row values on every live
    filling. Dividing the full symmetric sum by the count of live fillings
    gives exactly the prescribed trace. Backtrack if the remaining orbit
    coefficients cannot be certified on subsequent faces.
    """
    n, degree = coeff.nvars, coeff.total_degree()
    shapes = _collision_shapes(n, degree)

    def visit(start: int, residual: _OrbitCoeffs) -> Optional[List["Expr"]]:
        if not residual:
            return []
        if _negative_binary_value(coeff, residual):
            return None
        for index in range(start, len(shapes)):
            shape = shapes[index]
            face_ring = PolyRing(coeff.gens[:len(shape)], coeff.domain)
            face = _orbit_trace(residual, shape, face_ring)
            if not face:
                continue
            ts = face_ring.gens
            divisor = reduce(mul, ((ts[i]-ts[j])**(2*shape[j])
                                   for i, j in combinations(range(len(ts)), 2)), face_ring.one)
            w, rem = face.div(divisor)
            if rem:
                return None
            if len(shape) == n:
                lower = w.as_expr() if _nonnegative(coeff, w.values()) else _sweep(coeff.from_rep(w))
                if lower is None:
                    return None
                vand = Mul(*(a-b for a, b in combinations(coeff.gens, 2)))
                return [vand**2*lower]
            columns = _columns(coeff.ring.gens, shape)
            kernel = prod(_vandermonde(c) for c in columns)
            # Number of permutations that survive on this face.
            mass = prod(factorial(len(c)) for c in columns)*prod(map(factorial, shape))
            seen = set()
            for terms in _face_lifts(coeff, w, columns):
                seed = kernel**2 * sum((a*b**2 for a, b in terms), coeff.ring.zero)
                block = _orbit_coeffs(seed.mul_ground(factorial(n)).quo_ground(mass))
                key = frozenset(block.items())
                if key in seen:
                    continue
                seen.add(key)
                rest = residual.copy()
                for exp, value in block.items():
                    rest[exp] = rest.get(exp, coeff.domain.zero)-value
                    if not rest[exp]:
                        del rest[exp]
                proof = visit(index+1, rest)
                if proof is not None:
                    vand = Mul(*(a.as_expr()-b.as_expr() for c in columns
                                 for a, b in combinations(c, 2)))
                    weight = Add(*(a.as_expr()*b.as_expr().factor()**2 for a, b in terms))
                    proof.append(coeff.symmetric_sum(vand**2*weight)/mass)
                    return proof
            return None
        return None

    proof = visit(0, _orbit_coeffs(coeff.rep) if residual is None else residual)
    return Add(*proof) if proof is not None else None


def _cubic_axis(coeff: "Coeff", axis: "PolyElement") -> Optional["Expr"]:
    """The axis quotient is `alpha*z + beta*u`, with u the singleton.

    Averaging a cubic square `x_i*L**2` with L zero on the diagonal gives
    `(n-1)*alpha >= beta` by Cauchy's inequality. The two boundary rays
    below realize equality and beta=0. The remaining ray u needs e1.
    """
    n = coeff.nvars
    zero = coeff.domain.zero
    alpha, beta = axis.get((0,), zero), axis.get((1,), zero)
    if not _nonnegative(coeff, [alpha, beta]):
        return None
    a, b = coeff.gens[:2]
    z = Add(*coeff.gens[2:])/(n-2)
    e1 = Add(*coeff.gens)
    sy = coeff.symmetric_sum
    edge = sy((a-b)**2*z)/(2*factorial(n-1))
    if _nonnegative(coeff, [(n-1)*alpha-beta]):
        star = coeff.cyclic_sum(a*(n*a-e1)**2)/(n-1)**2
        return coeff.to_sympy(beta)*star + coeff.to_sympy(alpha-beta/(n-1))*edge
    # Match e1 times the u ray first on (n-1,1), then on (n-2,2).
    linear = sy((a-b)**2*((n-1)*a*b + (a+b-z)**2))/(2*factorial(n-1))
    disjoint: Union[int, "Expr"] = 0
    if n >= 4:
        c, d = coeff.gens[2:4]
        disjoint = sy((a-b)**2*(c-d)**2)/(4*(n-2)**2*factorial(n-4))
    return coeff.to_sympy(alpha)*edge + coeff.to_sympy(beta)*(linear+disjoint)/e1


def _schur_axis(coeff: "Coeff", axis: "PolyElement") -> Optional["Expr"]:
    """Lift an axis monomial using a three-variable Schur sum with a complement weight.

    Let F(m,b) sum the ternary Schur forms of exponent m over triples T,
    weighted by the elementary symmetric function of degree b outside T.
    Its singleton quotient is `binom(n-1,2)*binom(n-3,b)*u**m*z**b`.
    Match those terms, then send the entire residual to the collision sweep.
    All rational blocks below use the same variance multiplier V.

    For a marked vertex a, transfer the complement weight to all slots
    outside a. Its scale is fixed by the singleton axis. The transfer
    difference uses two disjoint squared edges and already vanishes on
    that axis. Multiplying the marked-vertex Schur sum by V gives the
    squares with roots `(a-b)*(a-c)` and `(b-c)*sum(a-x for x outside T)`.
    The remaining triple Vandermonde square has the second divided
    difference of the vertex weight as coefficient. For a power m this
    difference is the complete homogeneous polynomial of degree m-2.
    Expanding the elementary complement weight gives the three terms of
    'divided' below. In its middle term each monomial has coefficient
    equal to its support size minus one.
    """
    n = coeff.nvars
    N = n-1
    xs = coeff.ring.gens
    a, b, c = xs[:3]
    families = []
    residual = _orbit_coeffs(coeff.rep)
    for (m,), value in axis.items():
        j = coeff.total_degree()-2-m
        if not 0 <= j <= n-3 or not _nonnegative(coeff, [value]):
            return None
        # Sym(a**m * product(outside slots) * (a-b)*(a-c)) has
        # singleton-axis coefficient (n-1)!.
        seed = a**m*prod(xs[3:3+j])*(a-b)*(a-c)
        for key, v in _orbit_coeffs(seed).items():
            residual[key] = residual.get(key, coeff.domain.zero) - n*value*v
            if not residual[key]:
                del residual[key]
        scale = value*(2*factorial(j)*factorial(n-3-j))/factorial(n-1)
        families.append((m, j, scale))

    rest = _sweep(coeff, residual) if residual else 0
    if rest is None:
        return None

    @lru_cache(None)
    def elementary(start: int, j: int) -> "PolyElement":
        if j < 0 or j > n-start:
            return coeff.ring.zero
        return sum((reduce(mul, t, coeff.ring.one) for t in combinations(xs[start:], j)),
                   coeff.ring.zero)

    @lru_cache(None)
    def complete(size: int, m: int) -> "PolyElement":
        if m < 0:
            return coeff.ring.zero
        if not m:
            return coeff.ring.one
        if size == 1:
            return a**m
        if size == 2:
            return sum((a**i*b**(m-i) for i in range(m+1)), coeff.ring.zero)
        return sum((complete(2, m-i)*c**i for i in range(m+1)), coeff.ring.zero)

    native: Dict["PolyElement", "PolyElement"] = {}
    lifted: Dict["PolyElement", "PolyElement"] = {}
    def add(
        table: Dict["PolyElement", "PolyElement"],
        root: "PolyElement",
        weight: "PolyElement",
        stabilizer: int,
    ) -> None:
        if weight:
            table[root] = table.get(root, coeff.ring.zero) + weight.quo_ground(stabilizer)

    for m, j, scale in families:
        outside = elementary(3, j)
        if m in (0, 2):
            root = a-b if m == 0 else (a-b)*(a+b-c)
            add(native, root, scale*outside, 4*factorial(n-3))
            continue
        if m == 1 and j:
            # Sum the four-variable identity over the fourth slot.
            add(native, a-b, scale*a*b*elementary(2, j-1)*(n-j-1)*(n-j-2),
                4*j*factorial(n-2))
            add(native, (a-b)*(c-xs[3]), scale*elementary(4, j-1), 8*j*factorial(n-4))
            continue
        # Transfer the complement weight to the single marked vertex a.
        # The transfer error is a positive block on two disjoint edges.
        den = N*(N-1)
        single = scale*(N-j)*(N-j-1)/den
        weight = single*a**m*elementary(1, j)
        add(lifted, (a-b)*(a-c), N*weight, 2*factorial(n-3))
        add(lifted, (b-c)*sum(a-x for x in xs[3:]), weight, 4*factorial(n-3))
        divided = outside*complete(3, m-2)
        if j:
            middle = (a+b+c)*complete(3, m-2)-complete(3, m-1)
            divided += elementary(3, j-1)*middle + elementary(3, j-2)*a*b*c*complete(3, m-3)
            edge = ((2*N-j-1)*elementary(4, j-1)*complete(2, m-1)
                    + (N-j-1)*elementary(4, j-2)*a*b*complete(2, m-2))
            add(native, (a-b)*(c-xs[3]), scale*edge, 8*den*factorial(n-4))
        add(lifted, (a-b)*(a-c)*(b-c), N*single*divided, 6*factorial(n-3))

    def render(table: Dict["PolyElement", "PolyElement"]) -> "Expr":
        return Add(*(coeff.symmetric_sum(weight.as_expr()*root.as_expr().factor()**2)
                     for root, weight in table.items()))

    result = rest + render(native)
    if lifted:
        variance = coeff.symmetric_sum((coeff.gens[0]-coeff.gens[1])**2)/(2*factorial(n-2))
        result += render(lifted)/variance
    return result


def _merge_means(coeff: "Coeff") -> Optional["Expr"]:
    """Telescope along (1,...,1), (2,1,...), ..., (n) by merging at the mean.

    If u occurs k times, replacing u,v by their weighted mean preserves
    the sum. Symmetry cancels the first variation at u=v. A coefficientwise
    positive quotient by `(u-v)**2` gives a weighted square at this step.
    """
    face = coeff.rep
    terms = []
    for k in range(1, coeff.nvars):
        u, v = face.ring.gens[:2]
        mean = (k*u+v).quo_ground(k+1)
        merged = face.compose({u: mean, v: mean})
        weight, rem = (face-merged).div((u-v)**2)
        if rem or not _nonnegative(coeff, weight.values()):
            return None
        if weight:
            terms.append((k, weight))
        # Build the next face by equalizing just these two coordinates.
        ring = PolyRing(face.ring.symbols[1:], coeff.domain)
        values: Dict[_Exponents, Any] = {}
        for (i, j, *tail), value in face.items():
            key = (i+j,) + tuple(tail)
            values[key] = values.get(key, coeff.domain.zero) + value
        face = ring.from_dict(values)
    if not _nonnegative(coeff, face.values()):
        return None
    xs = coeff.gens
    proof = []
    for k, weight in terms:
        mean_expr = Add(*xs[:k])/k
        proof.append((mean_expr-xs[k])**2 * weight.as_expr().xreplace({xs[k-1]: mean_expr}))
    return Add(*proof) + face.as_expr().xreplace({xs[-1]: Add(*xs)/len(xs)})


def nary_dense_symmetric(coeff: "Coeff", real: int = True) -> Optional["Expr"]:
    """Match successive equal-variable restrictions of a homogeneous symmetric form.

    Process multiplicities in increasing order of the degree of their column
    Vandermonde square. A block of shape lambda vanishes on every shape it
    does not dominate. On its own face it has one factor
    `(t_i-t_j)**(2*min(lambda_i,lambda_j))` for each pair of block values.
    Divide out these factors and lift the quotient as weighted squares.
    Subtract the permutation average in monomial-orbit coordinates. A zero
    residual certifies the identity on the entire space.

    Examples
    --------
    :: gens = [a,b,c,d,e], sym = "sym", ineqs = [a,b,c,d,e]

    => s((a-b)2(a-c)2(b-c)2(a+b+c)2)

    => s((a-b)2(c-d)2(a-b)2(c-d)2)

    => 4(a5+b5+c5+d5+e5)+5abcde-(a+b+c+d+e)(a4+b4+c4+d4+e4)

    => s(a(a-b)(a-c))

    => s(a4d(a-b)(a-c))

    => (a+b+c+d+e)5-3125abcde

    :: gens = [a,b,c,d,e,f], sym = "sym", ineqs = [a,b,c,d,e,f]

    => 5(a6+b6+c6+d6+e6+f6)+6abcdef-(a+b+c+d+e+f)(a5+b5+c5+d5+e5+f5)
    """
    if coeff.nvars < 3:
        return None
    axis = coeff.rep.evaluate([(x, coeff.domain.one) for x in coeff.ring.gens[1:]])
    axis, rem = axis.div((axis.ring.gens[0]-1)**2)
    if not rem and coeff.total_degree() == 3:
        return _cubic_axis(coeff, axis)
    solution = _sweep(coeff)
    if solution is None and axis and not rem:
        solution = _schur_axis(coeff, axis)
    if solution is None:
        solution = _merge_means(coeff)
    if solution is None and coeff.total_degree() % 2:
        linear = sum(coeff.ring.gens, coeff.ring.zero)
        solution = _sweep(coeff.from_rep(coeff.rep*linear))
        if solution is not None:
            return solution/linear.as_expr()
    return solution
