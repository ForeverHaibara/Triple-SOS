"""Coordinate changes and homogeneous lifts for bivariate forms."""
from typing import TYPE_CHECKING, Any, Callable, List, Sequence, Tuple

from sympy import Add

if TYPE_CHECKING:
    from sympy import Expr, Poly


def pair_column(k: int, odd: bool) -> List[int]:
    """Coefficients of (a**d + b**d)/(a+b)**odd for d = 2*k + odd.

    Use ascending powers of U = (a-b)**2, with V = a*b filling the
    remaining degree. The columns satisfy S[k+2] = (U+2*V)*S[k+1]
    - V**2*S[k]. Their coefficients are binom(k+j, 2*j) in odd
    degree and 2*k/(k+j) times this in positive even degree.
    Generate only the requested column, including S[0] = 2 in degree 0.
    """
    col = [2-int(odd)]
    for j in range(k):
        col.append(col[-1]*(k-j)*(k+j+odd)//((2*j+1)*(2*j+2)))
    return col


def pair_coordinates(values: Sequence[Any], odd: bool) -> List[Any]:
    """Change coordinates of a symmetric bivariate form of degree m = 2*h + odd.

    For h+1 inputs c[j], return y such that with U = (a-b)**2, V = a*b,

        sum(c[j]*(a**(m-j)*b**j + b**(m-j)*a**j))
        = (a+b)**odd * sum(y[k]*U**k*V**(h-k)).

    The middle term in even degree is counted twice. For averages of
    pairs divide the whole result by two, including the middle term.

    >>> pair_coordinates([1, -4, 3], False)
    [0, 0, 1]
    """
    if not values:
        return []
    result = [values[0]*0]*len(values)
    for k, value in enumerate(reversed(values)):
        if value:
            for j, c in enumerate(pair_column(k, odd)):
                result[j] += value*c
    return result


def homogenize_pair_squares(
    blocks: Sequence[Tuple[int, Any, Any]], degree: int, a: "Expr", b: "Expr",
    to_sympy: Callable[[Any], "Expr"],
) -> "Expr":
    """Lift adjacent_squares blocks at t = (a-b)**2/(a*b) without division.

    Multiply by (a*b)**(degree//2) and, for odd degree, a+b. This
    includes the endpoints a*b = 0 and leaves averaging to the caller.
    """
    half, odd = divmod(degree, 2)
    terms = []
    for k, value, ratio in blocks:
        root = (a-b)**k
        if ratio:
            root *= a*b-to_sympy(ratio)*(a-b)**2
        power = half-k-2*bool(ratio)
        terms.append(to_sympy(value)*(a*b)**power*root**2)
    return (a+b)**odd*Add(*terms)


def homogenize_sos(
    squares: Sequence[Tuple["Expr", "Poly"]], degree: int, numer: "Expr", denom: "Expr",
) -> "Expr":
    """Lift sum(c*p(t)**2) to degree d at t = numer/denom, without division.

    Supply the target degree after removing any interval generators.
    For odd d the caller must know that denom is nonnegative.
    """
    terms = []
    for c, p in squares:
        if p.is_zero:
            continue
        d = p.degree()
        if 2*d > degree:
            raise ValueError("Target degree is too small for the square")
        root = Add(*(v*numer**i*denom**(d-i) for (i,), v in p.terms()))
        terms.append(c*denom**(degree-2*d)*root**2)
    return Add(*terms)
