from typing import Tuple, Union, Optional, overload, TYPE_CHECKING

import numpy as np
from numpy import ndarray
from numpy.linalg import eigvalsh, cholesky, eigh, LinAlgError

from sympy import Matrix, MatrixBase, Expr, RR, Integer, Float, re
from sympy.matrices.repmatrix import RepMatrix

from .matop import rep_matrix_from_list


if TYPE_CHECKING:
    from sympy.polys.domains import Domain


@overload
def congruence(M: Matrix, perturb: Union[bool, float]=False,
    upper: bool=True, signfunc=None) -> Optional[Tuple[Matrix, Matrix]]: ...
@overload
def congruence(M: ndarray, perturb: Union[bool, float]=False,
    upper: bool=True, signfunc = None) -> Optional[Tuple[ndarray, ndarray]]: ...

def congruence(M, perturb=0., upper=True, signfunc=None):
    """
    Compute the decomposition of a positive semidefinite matrix M:
    `M = U.T @ diag(D) @ U` where `D` is stored as a (column) vector.
    The input M must be symmetric and real, which users should ensure by themselves.
    If M is not positive semidefinite, return None.

    Parameters
    ----------
    M : Matrix | ndarray
        Symmetric matrix to be decomposed.
    perturb : bool | float
        If `perturb` is given and M is a numerical matrix, then add a small
        perturbation to the diagonal of M to make it positive semidefinite
        to avoid numerical issues. If `perturb` is a float, then it is used as
        the upper bound of the perturbation. If M is an exact matrix (e.g.
        integer or rational matrix), then the perturbation is ignored.
    upper : bool
        If True, force `U` to be upper triangular. If False, `U` is not forced to be
        upper triangular. Set to False to improve numerical stability if M is
        a numerical matrix.
    signfunc : Callable
        Function to determine the sign of a value. It takes a value as input
        and returns 1, -1, or 0. If None, it uses the default comparison.
        This is useful when the matrix is symbolic and there
        includes complicated expressions, e.g. nested square roots.

    Returns
    -------
    U : Matrix | ndarray
        Upper triangular matrix if `upper=True`.
        Otherwise, it is not guaranteed to be upper triangular.
    D : Matrix | ndarray
        Diagonal vector (1D array).

    Return None if M is not positive semidefinite.

    Examples
    --------
    >>> from sympy import Matrix, Rational
    >>> hilbert = Matrix([[Rational(1,i+j+1) for j in range(3)] for i in range(3)])
    >>> hilbert
    Matrix([
    [  1, 1/2, 1/3],
    [1/2, 1/3, 1/4],
    [1/3, 1/4, 1/5]])
    >>> U, D = congruence(hilbert); U, D
    (Matrix([
    [1, 1/2, 1/3],
    [0,   1,   1],
    [0,   0,   1]]), Matrix([
    [    1],
    [ 1/12],
    [1/180]]))
    >>> U.T @ Matrix.diag(*D) @ U == hilbert
    True

    The function also supports positive semidefinite matrices.
    >>> M = Matrix([[1, -2], [-2, 4]])
    >>> congruence(M)
    (Matrix([
    [1, -2],
    [0,  0]]), Matrix([
    [1],
    [0]]))

    For numerical matrices, set the `perturb` parameter to a small float value
    to avoid numerical issues.
    >>> M = Matrix([[1, 1.73205081], [1.73205081, 3]])
    >>> congruence(M) is None
    True
    >>> congruence(M, perturb=1e-8) # doctest: +SKIP
    (Matrix([
    [1.00000000210541,    1.73205080635332],
    [             0.0, 9.17695800206094e-5]]), Matrix([
    [1.0],
    [1.0]]))

    However, the `perturb` parameter is ignored if the matrix
    is an exact SymPy matrix, e.g. an integer or a rational matrix.
    >>> M2 = Matrix([[1, Rational(173205081,10**8)], [Rational(173205081,10**8), 3]])
    >>> congruence(M2, perturb=1e-8) is None
    True

    Set `upper=False` to allow the matrix U not to be upper triangular.
    This may be more numerically stable for numerical matrices. The
    relation `M = U.T @ diag(D) @ U` still holds up to a small numerical error.
    >>> U, D = congruence(M, perturb=1e-8, upper=False); U, D # doctest: +SKIP
    (Matrix([
    [-0.866025403632494, 0.500000000263177],
    [ 0.500000000263177, 0.866025403632494]]), Matrix([
    [             0.0],
    [4.00000000210541]]))

    If the input is a numpy array, the function returns numpy arrays.
    And the array is treated as a floating value matrix even if its dtype is int.
    >>> import numpy as np
    >>> congruence(np.array([[1, 2], [2, 5]]))
    (array([[1., 2.],
           [0., 1.]]), array([1., 1.]))


    See also
    ---------
    sympy.matrices.dense.DenseMatrix.LDLdecomposition
    """
    if isinstance(M, ndarray):
        return _congruence_numerically(M, perturb=perturb, upper=upper)
    if isinstance(M, RepMatrix):
        domain = M._rep.domain
        if (not domain.is_Exact) or ((domain.is_EX or domain.is_EXRAW) and M.has(Float)):
            return _congruence_numerically(M, perturb=perturb, upper=upper)
        # if domain.is_Exact: # and domain.is_Numerical:
        if domain.is_QQ and (not upper):
            return _congruence_on_exact_domain_with_pivoting(M, signfunc=signfunc)
        return _congruence_on_exact_domain(M, signfunc=signfunc)
    # if isinstance(M, MatrixBase):
    #     if M.has(Float):
    #         return _congruence_numerically(M, perturb=perturb, upper=upper)

    if signfunc is None:
        signfunc = lambda x: 1 if x > 0 else (-1 if x < 0 else 0)

    M = M.copy()
    n = M.shape[0]
    if isinstance(M[0,0], Expr):
        U, D = Matrix.zeros(n), Matrix.zeros(n, 1)
        # if isinstance(M, RepMatrix):
        #     M = Matrix._fromrep(M._rep.convert_to(M._rep.domain.get_field()))
        #     U = Matrix._fromrep(U._rep.convert_to(M._rep.domain))
        #     S = Matrix._fromrep(S._rep.convert_to(M._rep.domain))
        one = Integer(1)
    else:
        U, D = np.zeros((n,n)), np.zeros(n)
        one = 1
    for i in range(n-1):
        sgn = signfunc(M[i,i])
        if sgn > 0:
            D[i] = M[i,i]
            U[i,i+1:] = M[i,i+1:] / (D[i])
            U[i,i] = one
            M[i+1:,i+1:] -= U[i:i+1,i+1:].T @ (U[i:i+1,i+1:] * D[i]) # type: ignore
        elif sgn < 0:
            return None
        elif sgn == 0 and any(signfunc(_) != 0 for _ in M[i+1:,i]):
            return None
    U[-1,-1] = one
    D[-1] = M[-1,-1]
    if signfunc(D[-1]) < 0:
        return None
    return U, D


def _get_sign_func(domain: "Domain", signfunc=None):
    zero = domain.zero
    if signfunc is None:
        if domain.is_QQ or domain.is_ZZ:
            _signfunc = lambda x: 0 if x == zero else (1 if x > 0 else -1)
        else:
            _signfunc = lambda x: 0 if x == zero else (1 if re(domain.to_sympy(x)) > 0 else -1)
    else:
        _signfunc = lambda x: signfunc(domain.to_sympy(x)) # convert to sympy first
    return _signfunc


def _congruence_on_exact_domain(M: RepMatrix, signfunc=None) -> Optional[Tuple[RepMatrix, RepMatrix]]:
    """
    Perform congruence decomposition on M fast if M is a SymPy RepMatrix.
    This functions exploits low-level arithmetic on domain elements, e.g. rational numbers
    or algebraic numbers, which accelerates the computation.

    The function should only be called when M is a SymPy RepMatrix and is on a
    exact, numerical domain. Because SymPy uses EXRAW as domains for matrices of irrational numbers
    by default, they should be converted to AlgebraicFields to accelerate if possible.
    """
    dM = M._rep.to_field()
    n, domain, MM = dM.shape[0], dM.domain, dM.rep.to_list()
    one, zero = domain.one, domain.zero

    _signfunc = _get_sign_func(domain, signfunc)

    D = [zero] * n
    U = [[zero for _ in range(n)] for __ in range(n)]
    for i in range(n):
        Mi, Ui = MM[i], U[i]
        p = Mi[i]
        sgn = _signfunc(p)
        if sgn > 0:
            D[i] = p
            Ui[i] = one

            # # The vectorized version:
            # U[i,i+1:] = M[i,i+1:] / p
            # M[i+1:,i+1:] -= U[i:i+1,i+1:].T @ (U[i:i+1,i+1:] * p)

            invp = one / p
            for j in range(i+1, n):
                Ui[j] = Mi[j] * invp
            for k in range(i+1, n):
                Mk = MM[k]
                for j in range(k, n):
                    Mk[j] = Mk[j] - Ui[j] * Mi[k] # rank 1 update
        elif sgn < 0:
            return None
        elif sgn == 0:
            # # The vectorized version:
            # if any(signfunc(_) != 0 for _ in M[i+1:,i]):
            #     return None
            if any(Mi[j] != zero for j in range(i+1, n)):
                return None

    _U = rep_matrix_from_list(U, (n, n), domain)
    _D = rep_matrix_from_list(D, n, domain)
    return _U, _D


def _congruence_on_exact_domain_with_pivoting(M: RepMatrix, signfunc=None) -> Optional[Tuple[RepMatrix, RepMatrix]]:
    """
    Compute the decomposition of a positive semidefinite matrix M:
    `M = U.T @ diag(D) @ U` where `D` is stored as a (column) vector.

    Select pivots wisely to keep the numerator and denominator small.
    """
    dM = M._rep.to_field()
    n, domain, MM = dM.shape[0], dM.domain, dM.rep.to_list()
    zero = domain.zero

    _signfunc = _get_sign_func(domain, signfunc)

    if domain.is_QQ:
        key = lambda x: max(abs(x.numerator), x.denominator)
    else:
        key = lambda x: 0

    A = []
    D = []
    remaining = list(range(n))

    while remaining:
        zeros = []
        for i in remaining:
            row = MM[i]
            if row[i] == zero:
                if any(row[j] != zero for j in remaining):
                    return None
                zeros.append(i)
        for z in zeros:
            remaining.remove(z)

        if not remaining:
            break

        i = min(remaining, key=lambda i: key(MM[i][i]))
        d = MM[i][i]

        if _signfunc(d) < 0:
            return None

        row = [zero] * n
        for j in remaining:
            row[j] = MM[i][j] / d

        A.append(row)
        D.append(d)

        remaining.remove(i)

        for k, j in enumerate(remaining):
            mij = MM[i][j]
            for l in remaining[k:]:
                MM[j][l] = MM[l][j] = MM[j][l] - mij * row[l]

    A.extend([[zero] * n for _ in range(n - len(A))])
    D.extend([zero] * (n - len(D)))

    _A = rep_matrix_from_list(A, (n, n), domain)
    _D = rep_matrix_from_list(D, n, domain)
    return _A, _D


def silent_chol(M: ndarray) -> Optional[ndarray]:
    U = None
    try:
        U = cholesky(M)
    except LinAlgError:
        pass
    return U

@overload
def _congruence_numerically(M: MatrixBase, perturb: Union[bool, float]=0.,
        upper: bool=True) -> Optional[Tuple[Matrix, Matrix]]: ...
@overload
def _congruence_numerically(M: ndarray, perturb: Union[bool, float]=0.,
        upper: bool=True) -> Optional[Tuple[ndarray, ndarray]]: ...

def _congruence_numerically(M, perturb=0., upper=True):
    """
    Perform congruence decomposition on M if M is numerical. It converts the matrix
    to numpy and calls cholesky or ldl decomposition. If upper=False, it calls eigh.
    """
    # from scipy.linalg import ldl
    is_sympy = isinstance(M, MatrixBase)
    n = M.shape[0]
    if n == 0:
        if is_sympy:
            return M.reshape(0, 0), M.reshape(0, 1)
        return M.reshape(0, 0), M.reshape(0)
    if is_sympy:
        M = np.array(M.n(15))
    if isinstance(M, ndarray):
        try:
            M = M.astype(float)
        except TypeError:
            M = np.real(M.astype(complex))

    if upper:
        U = silent_chol(M)

        if U is None and (perturb is not False):
            if perturb is True:
                perturb = 1.
            mineig = float(np.min(eigvalsh(M)))
            if mineig < -perturb:
                return None

            npeye = np.eye(n)
            eps = min(perturb, abs(mineig)*2 if mineig < -1e-14 else 1e-14)
            U = silent_chol(M + npeye*eps)
            for i in range(13, 0, -1):
                eps = 10**-i
                if U is not None or eps > perturb:
                    break
                U = silent_chol(M + npeye*eps)
        D = np.ones((n,), dtype=float)
    else:
        if perturb is True or perturb is False:
            perturb = int(perturb)
        D, U = eigh(M)
        if np.min(D) < -perturb:
            return None
        D = np.where(D < 0, 0., D)

    if U is None:
        return None
    U = U.T
    if is_sympy:
        conv = RR.convert
        U = rep_matrix_from_list([[conv(_) for _ in row] for row in U.tolist()], (n, n), RR)
        D = rep_matrix_from_list([conv(_) for _ in D.flatten().tolist()], n, RR)
    return U, D
