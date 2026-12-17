"""Coordinate changes and homogeneous lifts for bivariate forms."""
from typing import TYPE_CHECKING, Any, Callable, List, Sequence, Tuple

from sympy import Add

if TYPE_CHECKING:
    from sympy import Expr, Poly

    from .univariate import AdjacentSquares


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


def homogenize_adjacent_squares(
    squares: "AdjacentSquares", degree: int, numer: "Expr", denom: "Expr",
    to_sympy: Callable[[Any], "Expr"],
) -> "Expr":
    """Lift adjacent_squares to denom**degree * q(numer/denom) without division.

    Both arguments must be nonnegative for a general block. The target
    degree may exceed deg(q). A zero ratio denotes a monomial, which
    needs no extra powers of denom for a linear square.
    """
    k, blocks = squares
    if k < 0:
        raise ValueError("Negative square multiplicity")
    terms = []
    for j, value, ratio in blocks:
        power = degree-2*k-j-2*bool(ratio)
        if power < 0:
            raise ValueError("Target degree is too small for the square")
        term = to_sympy(value)*numer**j*denom**power
        if ratio:
            term *= (denom-to_sympy(ratio)*numer)**2
        terms.append(term)
    return (denom-numer)**(2*k)*Add(*terms)


def homogenize_pair_squares(
    squares: "AdjacentSquares", degree: int, a: "Expr", b: "Expr",
    to_sympy: Callable[[Any], "Expr"],
) -> "Expr":
    """Lift pair coordinates at t = (a-b)**2/(a*b), including a*b = 0."""
    half, odd = divmod(degree, 2)
    return (a+b)**odd*homogenize_adjacent_squares(squares, half, (a-b)**2, a*b, to_sympy)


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
