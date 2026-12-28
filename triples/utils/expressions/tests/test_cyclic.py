from random import shuffle, seed, randint, choices

import pytest
from sympy import Abs, Add, Dummy, Integer, Integral, Mul, Tuple, latex
from sympy.abc import a,b,c,d,x,y,z,w
from sympy.combinatorics import (
    AlternatingGroup, CyclicGroup, DihedralGroup, Permutation, PermutationGroup, SymmetricGroup,
)
from sympy.core import Function, Symbol
from sympy.core.rules import Transform
from sympy.simplify import signsimp

from ..cyclic import (
    CyclicExpr, CyclicProduct, CyclicSum, SymmetricSum, _std_symbols, is_cyclic_expr, rewrite_symmetry,
)


def _get_random_perm_group(degree, perm_count):
    perms = []
    for i in range(perm_count):
        perm = list(range(degree))
        shuffle(perm)
        perms.append(Permutation(perm))
    perm_group = PermutationGroup(*perms)
    return perm_group


def _compare_replacement(val, replacement):
    val1 = val.doit().xreplace(replacement)
    val2 = val.xreplace(replacement).doit()
    return signsimp(val1 - val2).expand() == 0


@pytest.mark.parametrize('operator', (CyclicSum, CyclicProduct))
def test_cyclic_expr_new(operator):
    for group in (CyclicGroup(1), CyclicGroup(2), CyclicGroup(4)):
        with pytest.raises(ValueError, match='group degree'):
            operator(a, (a, b, c), group)
    with pytest.raises(TypeError, match='PermutationGroup'):
        operator(a, (a, b, c), Permutation(0, 1, 2))
    with pytest.raises(ValueError, match='distinct'):
        operator(a, (a, a))

    identity_group = PermutationGroup(Permutation(size=3))
    for symbols, group in (((), None), ((a,), None), ((a, b, c), identity_group)):
        result = operator(2, symbols, group)
        assert isinstance(result, Integer) and result == 2

        result = operator(2, symbols, group, evaluate=False)
        assert isinstance(result, operator)
        assert result.args[0] == 2
        assert result.symbols == Tuple(*symbols)
        assert result.perm_group.degree == len(symbols)
        assert result.perm_group.order() == 1
        assert result.doit() == 2


def test_std_symbols():
    symbols = (d, c, a, x, b)
    for group in (CyclicGroup(5), DihedralGroup(5), AlternatingGroup(5)):
        images = [tuple(p(symbols)) for p in group.generate()]
        expected = min(images, key=lambda image: tuple(s.name for s in image))
        assert _std_symbols(symbols, group) == expected
        assert _std_symbols(expected, group) == expected

    # duplicate names but different types
    symbols = (a, Symbol('a', positive=True), Dummy('a'), Dummy('a'))
    group = SymmetricGroup(4)
    assert _std_symbols(symbols, group) == _std_symbols(symbols[::-1], group)


@pytest.mark.parametrize('operator', (CyclicSum, CyclicProduct))
def test_cyclic_expr_canonicalize_expr(operator):
    assert operator(a+b) == operator(a+c) == operator(b+c)
    assert operator(a+(b-c)**2) == operator(b+(c-a)**2)
    assert operator(a*b) == operator(a*c) == operator(b*c)
    assert operator(a*(b-c)**2) == operator(b*(c-a)**2)

    symbols = (a, b, c, d)
    assert operator((c-d)**2, symbols).args[0] == (a-b)**2
    for group in (CyclicGroup(4), DihedralGroup(4), SymmetricGroup(4)):
        inner = CyclicSum((a-b)**2, symbols, group)
        for expr in ((a-5*b+c-2*d)**2, (a*b-5*b*c+c*d-2*d*a)**2, (a**b+c**d)**2,
                     (inner+c-2*d)**2, (inner*a+b**2+c*d)**2):
            images = [expr.xreplace(dict(zip(symbols, p(symbols)))) for p in group.generate()]
            result = operator(expr, symbols, group)
            assert result.args[0] in images
            assert all(operator(image, symbols, group) == result for image in images)
            assert result.doit(deep=False) == operator.base_func(*images)

    positive = Symbol('p', positive=True)
    expr = operator(Abs(x), (positive, x))
    assert expr.doit() == operator.base_func(positive, Abs(x))


def test_cyclic_expr_doit():
    assert CyclicSum(x+2, (x,), PermutationGroup(Permutation([0]))) == x + 2

    assert CyclicSum(a**3*b**2*c, (x,y,z,w), DihedralGroup(4)) == 8*a**3*b**2*c

    swap = PermutationGroup(Permutation([1,0,2]))
    val1 = CyclicSum(a**2*b, (c,a,b), swap)
    val2 = a**2*b + b*c**2
    assert val1 == b*CyclicSum(a**2, (c,a,b), swap)
    assert val1.doit().expand() == val2

    val1 = CyclicSum(d**3*a**2*c, (d,c,a,b), DihedralGroup(4))
    val2 = a**3*b*d**2 + a**3*c*d**2 + a**2*b*d**3 + a**2*c*d**3\
          + a*b**3*c**2 + a*b**2*c**3 + b**3*c**2*d + b**2*c**3*d
    assert val1.doit() == val2

    F = Function('F')
    perm_group =  PermutationGroup(Permutation([1,2,5,0,6,3,4]), Permutation([0,1,2,5,4,3,6]))
    val1 = CyclicSum(F(z,x,a,c,d,b,y), (x,d,y,c,z,a,b), perm_group)
    set1 = set(val1.doit().args)
    set2 = {F(z,x,a,c,d,b,y).xreplace(dict(zip(
        (x,d,y,c,z,a,b), g((x,d,y,c,z,a,b))))) for g in perm_group.generate()}
    assert set1 == set2

    val1 = CyclicSum(F(z,x,a,c,d,b,y), (x,d,y,c,z,a,b), SymmetricGroup(7))
    assert val1.args[1] == (a,b,c,d,x,y,z)

    # nested
    inner = CyclicSum(a, (a, b, c))
    outer = CyclicSum(inner**2, (a, b, c), SymmetricGroup(3))
    assert outer.doit(deep=False).has(CyclicSum)
    assert outer.doit() == Add(*([(a+b+c)**2] * 6))

    # noncommutative
    u, v, t = (Symbol(name, commutative=False) for name in 'uvt')
    assert CyclicSum(u*t*v, (u, v)).doit() == u*t*v + v*t*u

    val1 = v*u**2
    val2 = a**2*u + a**2*v + a*u**2 + a*v**2 + u*v**2 + v*u**2
    assert CyclicSum(val1, (a, u, v), SymmetricGroup(3)).doit() == val2

    # cyclic product
    symbols = (a, b, c)
    for group, expected in (
        (SymmetricGroup(3), 64*d**6*a**2*b**2*c**2),
        (PermutationGroup(Permutation(0, 1, size=3)), 4*d**2*a*b),
    ):
        for evaluate in (True, False):
            assert CyclicProduct(2*d*a, symbols, group, evaluate=evaluate).doit() == expected

    symbols = (a, b, c, d, x, y)
    group = PermutationGroup(Permutation(0, 1, 2, 3)(4, 5), Permutation(0, 1)(4, 5))
    for operator in (CyclicSum, CyclicProduct):
        # The action on the first four points is coupled to the last two.
        for expr in (F(a), F(a, b), F(b, a, y), F(a+b), F(z), Integral(a, (a, 0, 1))):
            terms = [expr.xreplace(dict(zip(symbols, p(symbols)))) for p in group.generate()]
            expected = operator.base_func(*terms)
            for evaluate in (True, False):
                result = operator(expr, symbols, group, evaluate=evaluate)
                assert result.doit(deep=False) == expected


def test_cyclic_expr_doit_large_group(monkeypatch):
    symbols = tuple(Symbol('x%d' % i) for i in range(9))
    F = Function('F')
    terms = [F(s, t) for s in symbols for t in symbols if s != t]
    groups = (SymmetricGroup(9), AlternatingGroup(9))
    generate = PermutationGroup.generate

    def generate_subgroup(self, *args, **kwargs):
        # do not allow .generate() on S9 or A9
        assert self not in groups
        return generate(self, *args, **kwargs)
    monkeypatch.setattr(PermutationGroup, 'generate', generate_subgroup)

    for group in groups:
        multiplicity = group.order() // len(terms)
        expr = F(symbols[-1], symbols[-2])
        total = CyclicSum(expr, symbols[::-1], group)
        assert total.args[0] == F(symbols[0], symbols[1])
        assert total.doit() == multiplicity * Add(*terms)
        assert CyclicProduct(expr, symbols, group).doit() == Mul(*terms)**multiplicity
        assert CyclicSum(Add(*symbols), symbols, group).doit() == group.order() * Add(*symbols)


def test_cyclic_expr_is_commutative():
    u, v = (Symbol(name, commutative=False) for name in ('u', 'v'))
    assert CyclicSum(a, (a, b), evaluate=False).is_commutative is True
    assert CyclicSum(u*v, (u, v)).is_commutative is False
    assert CyclicSum(a, (a, u)).is_commutative is False
    group = PermutationGroup(Permutation(1, 2, size=3))
    assert CyclicSum(a, (a, u, v), group, evaluate=False).is_commutative is True

    # cyclic product is not well-defined on non-commutative expressions
    with pytest.raises(TypeError, match='commutative'):
        CyclicProduct(a*u, (a, b, c))
    with pytest.raises(TypeError, match='commutative'):
        CyclicProduct(a, (a, b, u))


@pytest.mark.parametrize('operator', (CyclicSum, CyclicProduct))
def test_cyclic_expr_as_content_primitive(operator):
    symbols = (a, b, c)
    for group in (SymmetricGroup(3), PermutationGroup(Permutation(0, 1, size=3))):
        expr = operator(2*d*a, symbols, group, evaluate=False)
        content, primitive = expr.as_content_primitive()
        assert content == (2 if operator is CyclicSum else 2**group.order())
        assert primitive == operator(d*a, symbols, group)
        assert (content * primitive.doit()).expand() == expr.doit().expand()


@pytest.mark.parametrize('operator, prefix, command', [
    (CyclicSum, 'Σ', r'\sum'),
    (CyclicProduct, '∏', r'\prod'),
])
def test_cyclic_expr_printing(operator, prefix, command, monkeypatch):
    symbols = (a, b, c)
    expr = operator(a-b, symbols, evaluate=False)
    assert str(expr) == prefix + '(a - b)'
    assert latex(expr) == command + r'_{\mathrm{cyc}} \left(a - b\right)'
    symmetric = operator(a, symbols, SymmetricGroup(3), evaluate=False)
    assert latex(symmetric) == command + r'_{\mathrm{sym}} a'
    monkeypatch.setattr(CyclicExpr, 'PRINT_WITH_PARENS', False)
    assert str(symmetric) == prefix + 'a'
    assert str(expr) == prefix + '(a - b)'
    monkeypatch.setattr(CyclicExpr, 'PRINT_FULL', True)
    assert str(expr).startswith(operator.__name__ + '(a - b, (a, b, c), ')


def test_cyclic_sum_random_xreplace():
    seed(2024)
    for n in range(6):
        symbols = tuple(Symbol('a%d'%i) for i in range(n))
        func = Function("F")(*symbols)
        for perm_count in range(1, min(n, 6)):
            for rep in range(30):
                perm_group = _get_random_perm_group(n, perm_count)
                # perm_group2 = _get_random_perm_group(n, perm_count)
                # val = CyclicSum(func * CyclicSum(func, symbols, perm_group2), symbols, perm_group)
                val = CyclicSum(func, symbols, perm_group)

                subset = set(choices(symbols, k = randint(1, min(n, 4))))
                subset = {s: 7 + i for i, s in enumerate(subset)}
                assert _compare_replacement(val, subset),\
                    '%s(%s).xreplace(%s)'%(val.func, val.args, subset)


def test_cyclic_sum_xreplace_preserve_structure():
    F = Function('F')
    G = Function('G')
    val = CyclicSum(d**3*a**2*c, (a,b,c,d), DihedralGroup(4))

    replacements = [
        {a:x, b:c, c:z, d:b},
        {a:G(a), b:G(b), c:G(c), d:G(d)},
        {a:a**2*(b+d), b:b**2*(a+c), c:c**2*(b+d), d:d**2*(a+c)},
        {a:G(b+d+b*d), b:G(a+c+a*c), c:G(b+d+b*d), d:G(a+c+a*c)}
    ]
    for replacement in replacements:
        assert len(val.xreplace(replacement).find(CyclicSum))
        assert _compare_replacement(val, replacement)

    p2 = PermutationGroup(Permutation(3,4,5)(0,1,2),Permutation(4,3),Permutation(0,1))
    val = CyclicSum(F(a,b,c,d,x,y,z), (x,y,z,a,b,c), p2)
    assert val.xreplace({F(b): b}) == val


def test_cyclic_sum_xreplace_partial():
    F = Function('F')
    val = CyclicSum(a**3*b**2*c, (a,b,c,d),
        PermutationGroup(Permutation([1,0,2,3]),Permutation([0,1,3,2])))
    replacements = [
        {c: d + 5},
        {a: a+b, b: a+b},
        {a: F(a*b), b: F(a*b), c:2*c+2*d+a+b, d:2*c+2*d+a+b},
        {a: c**2+d**2, b: c**2+d**2},
        {a: F(a), b: 101}
    ]
    for replacement in replacements:
        assert len(val.xreplace(replacement).find(CyclicSum))
        assert _compare_replacement(val, replacement)

    replacements = [
        {c: F(a,b,c,d)},
        {a: b+2*c+d}
    ]
    for replacement in replacements:
        assert _compare_replacement(val, replacement)


    for operator in (CyclicSum, CyclicProduct):
        examples = (
            ((a, b, c, x, y, z), F(a, c, y), {a: 2}, PermutationGroup(
                Permutation([(0, 1), (2, 3)], size=6),
                Permutation([(2, 3), (4, 5)], size=6))),
            ((a, b, c), F(a, b, c), {c: 2}, PermutationGroup(
                Permutation(0, 1, size=3), Permutation(0, 1, 2))),
        )
        for symbols, val, rule, group in examples:
            cyclic = operator(val, symbols, group, evaluate=False)
            assert cyclic.xreplace(rule).has(operator)
            _compare_replacement(cyclic, rule)


def test_cyclic_sum_xreplace_misc():
    # misc xreplace rules
    F = Function('F')
    val = CyclicSum(F(a), (a,b,c), CyclicGroup(3))
    assert _compare_replacement(val, {F(a): y})

    val = CyclicSum(F(a), (a,b,c,d), DihedralGroup(4))
    assert _compare_replacement(val, {F(a): x})
    assert _compare_replacement(val, {F(b): y})
    assert _compare_replacement(val, {F(b): d})

    val = CyclicSum(a, (a,b,c), CyclicGroup(3))
    assert val.xreplace({val: x, z: y}) == x

    val = SymmetricSum(a*(b+c+2), (a,b,c))
    val2 = SymmetricSum(F(a)*(F(b)+F(c)+2), (a,b,c))
    assert val.xreplace({a:F(a), b:F(b), c:F(c), w:F(a+b+c)}) == val2

    val = CyclicSum(F(a,b,c,x,y,z), (x,y,z,a,b,c),
            PermutationGroup(Permutation(3,4,5)(0,1,2),Permutation(4,3,size=6),Permutation(0,1,size=6)))
    assert val.xreplace({F(a,b,c): x}) == val


    # when the symbol collides with the variable in the expression
    val = CyclicSum(x*a, (a, b, c), evaluate=False)
    assert val.xreplace({a: x}).doit() == x**2 + x*b + x*c

    # should preserve the symbol assumptions
    fresh = Symbol('p', positive=True)
    val = CyclicSum(Abs(a), (a, b, c), evaluate=False)
    assert val.xreplace({a: fresh}).doit() == fresh + Abs(b) + Abs(c)

    # noncommutative symbols
    U = Function('U', commutative=False)
    val = CyclicSum(a*b, (a, b, c), evaluate=False)
    rule = {s: U(s) for s in (a, b, c)}
    assert val.xreplace(rule) == U(a)*U(b) + U(a)*U(c) + U(b)*U(c)


    val = CyclicSum(2*a, (a, b, c), evaluate=False)
    assert val.xreplace({Integer(2): Integer(3)}).doit() == 3*a + 3*b + 3*c

    val = CyclicSum(a-b, (a, b, c), PermutationGroup(Permutation(0, 1, size=3)), evaluate=False)
    rule = {Add(-b, a, evaluate=False): 0, b-a: 0}
    assert val.xreplace(rule).doit() == a-b
    assert val.doit().xreplace(rule) == 0

    val = CyclicSum(Integral(x, (x, 0, 1)), (a, b, c), evaluate=False)
    result = val.xreplace({x: y}).doit(deep=False)
    assert result == 3*Integral(y, (y, 0, 1))


def test_cyclic_sum_xreplace_large_group(monkeypatch):
    symbols = tuple(Symbol('x%d' % i) for i in range(8))
    a, b = symbols[:2]
    group = SymmetricGroup(len(symbols))
    cyclic = CyclicSum(Function('F')(a, b), symbols, group, evaluate=False)
    generate = PermutationGroup.generate

    # do not allow .generate() on the S8 group
    def generate_subgroup(self, *args, **kwargs):
        assert self is not group
        return generate(self, *args, **kwargs)
    monkeypatch.setattr(PermutationGroup, 'generate', generate_subgroup)

    result = cyclic.xreplace({a: 2})
    residual = result.find(CyclicSum)
    assert residual
    assert all(term.perm_group.order() == group.order() // len(symbols) for term in residual)
    assert a not in result.free_symbols


@pytest.mark.parametrize('operator', (CyclicSum, CyclicProduct))
def test_cyclic_xreplace_trivial_stabilizer(monkeypatch, operator):
    # The rule fixes all four points, but each image occurs 3! times.
    symbols = (a, b, c, d)
    group = SymmetricGroup(4)
    F = Function('F')
    cyclic = operator(F(a), symbols, group, evaluate=False)
    rule = {F(s): s + i for i, s in enumerate(symbols, 1)}
    visited = []
    replace = F._xreplace

    def count_replace(self, rule):
        visited.append(self)
        return replace(self, rule)

    monkeypatch.setattr(F, '_xreplace', count_replace)
    result = cyclic.xreplace(rule)
    assert result == operator.base_func(*(list(rule.values()) * 6))
    assert len(visited) == 4 and set(visited) == set(rule)
    assert cyclic.xreplace({s**2: i for i, s in enumerate(symbols)}) is cyclic


def test_cyclic_expr_xreplace_transform():
    expr = CyclicSum(2*a, (a, b, c), evaluate=False)
    rule = Transform(lambda term: x, lambda term: term == expr)
    assert expr.xreplace(rule) == x
    rule = Transform(lambda term: Integer(3), lambda term: term == Integer(2))
    assert expr.xreplace(rule) == 3*a + 3*b + 3*c

    # handle noncommutative symbols correctly
    symbols = (a, b, c)
    group = SymmetricGroup(3)
    cyclic = CyclicProduct(a, symbols, group, evaluate=False)
    U = Function('U', commutative=False)
    rule = {s: U(s) for s in symbols}
    assert cyclic.xreplace(rule) == Mul(*(rule[symbols[p(0)]] for p in group.generate()))


def test_is_cyclic_expr():
    symbols = (a, b, c)
    cyclic = CyclicGroup(3)
    swap = PermutationGroup(Permutation(0, 1, size=3))
    assert is_cyclic_expr(a+b+c, list(symbols), cyclic)
    assert is_cyclic_expr((a+b+c)**(a*b*c), symbols, cyclic)
    assert not is_cyclic_expr((a+b+c)**a, symbols, cyclic)
    assert is_cyclic_expr(c, symbols, swap)
    assert is_cyclic_expr(a, (c, b, a), swap)
    assert not is_cyclic_expr(a, symbols, swap)
    assert is_cyclic_expr(SymmetricSum(a*b, symbols), Tuple(c, a, b), cyclic)

    term = CyclicSum(a**2*b, symbols, swap)
    assert is_cyclic_expr(term, (b, a, c), swap)
    assert not is_cyclic_expr(term, (a, c, b), swap)
    assert not is_cyclic_expr(term, symbols, cyclic)
    assert is_cyclic_expr(CyclicSum(a*(b-c)**2).doit(), symbols, SymmetricGroup(3))
    assert not is_cyclic_expr(CyclicSum(a*b**2).doit(), symbols, SymmetricGroup(3))
    positive = Symbol('p', positive=True)
    assert not is_cyclic_expr(Abs(x), (positive, x), CyclicGroup(2))

    with pytest.raises(ValueError, match='degree'):
        is_cyclic_expr(term, (a, b), CyclicGroup(3))
    with pytest.raises(ValueError, match='distinct'):
        is_cyclic_expr(term, (a, a), CyclicGroup(2))
    with pytest.raises(TypeError, match='PermutationGroup'):
        is_cyclic_expr(term, (a, b), Permutation(0, 1))


def test_rewrite_symmetry():
    val = SymmetricSum(a*(b**2+c), (a,b,c))

    for arr in ([1,0,2], [0,1,2]):
        p1 = PermutationGroup(Permutation(arr))
        val2 = rewrite_symmetry(val, (a,b,c), p1)
        assert (val - val2).doit().expand() == 0

    p0 = PermutationGroup(
        Permutation([1,2,0,4,5,3]),
        Permutation([3,4,5,0,1,2]),
        Permutation([1,0,2,4,3,5])
    )
    val = CyclicSum(a*b**2*c**3*x**4*y**5*z**6, (a,b,c,x,y,z))
    for p1 in p0.args:
        val2 = rewrite_symmetry(val, (a,b,c,x,y,z), PermutationGroup(p1))
        assert (val - val2).doit().expand() == 0


@pytest.mark.parametrize('operator', (CyclicSum, CyclicProduct))
def test_rewrite_symmetry_subgroup(operator):
    symbols = (a, b, c)
    swap = PermutationGroup(Permutation(0, 1, size=3))
    group = PermutationGroup(Permutation(0, 1, 2), Permutation(0, 1, size=3))
    F = Function('F')
    term = F(a, b, c)
    value = operator(term, symbols, group)
    # A non-normal subgroup distinguishes the two coset directions.
    for coords in (symbols, [c, a, b], Tuple(a, c, b)):
        result = rewrite_symmetry(value, coords, swap)
        assert result.doit() == value.doit()
        assert len(result.find(operator)) == 3
        assert all(t.perm_group == swap and t.symbols == _std_symbols(tuple(coords), swap)
                   for t in result.find(operator))

    # Same abstract group and same generators, acting on a different pair.
    value = operator(term, symbols, swap)
    assert rewrite_symmetry(value, [a, c, b], swap) == value.doit()
    other = PermutationGroup(Permutation(1, 2, size=3))
    assert rewrite_symmetry(value, [c, a, b], other) == operator(term, (c, a, b), other)
    inverse = PermutationGroup(Permutation(0, 2, 1))
    assert rewrite_symmetry(operator(term), symbols, inverse) == operator(term, symbols, inverse)

    positive = Symbol('p', positive=True)
    coords = (x, y, positive)
    value = operator(Abs(x), coords, group)
    assert rewrite_symmetry(value, coords, swap) == value.doit()


def test_rewrite_symmetry_signs():
    symbols = (a, b, c)
    cyclic = CyclicGroup(3)
    for body in ((a-b)**2, a*(b-c)**2, (a-b)*(b-c), (a-b)**2/(a+b),
                 (a-b)**2+(b-c)**2, (a**2-b**2)**2):
        result = rewrite_symmetry(SymmetricSum(body, symbols), symbols, cyclic)
        assert result == 2*CyclicSum(body)

    swap = PermutationGroup(Permutation(0, 1, size=3))
    for body in ((a-b)**3, (a-b)**-3, (a-b)*(b-c)*(c-a)):
        value = SymmetricSum(body, symbols)
        assert rewrite_symmetry(value, symbols, cyclic) == 0
        assert rewrite_symmetry(value, symbols, swap) == 0

    product = CyclicProduct(a-b, symbols, SymmetricGroup(3))
    assert rewrite_symmetry(product, symbols, cyclic) == -CyclicProduct(a-b)**2

    # A reversal inside a square root cannot be pulled out as a sign.
    body = (a-b)**(Integer(1)/2)
    result = rewrite_symmetry(SymmetricSum(body, symbols), symbols, cyclic)
    assert result == CyclicSum(body) + CyclicSum((a-c)**(Integer(1)/2))

    symbols = (a, b, c, d)
    product = CyclicProduct(a-b, symbols, SymmetricGroup(4))
    result = rewrite_symmetry(product, symbols, CyclicGroup(4))
    assert result == CyclicProduct(a-b, symbols)**4 * CyclicProduct(a-c, symbols)**2


def test_rewrite_symmetry_supergroup():
    symbols = (a, b, c)
    group = SymmetricGroup(3)
    term = a*(b-c)**2
    result = rewrite_symmetry(CyclicSum(term), symbols, group)
    assert result == SymmetricSum(term, symbols)/2
    assert (result.doit() - CyclicSum(term).doit()).expand() == 0
    for expr in (CyclicSum(a*b**2), CyclicProduct(a-b)):
        assert rewrite_symmetry(expr, symbols, group) == expr.doit()

    swap = PermutationGroup(Permutation(0, 1, size=3))
    nested = SymmetricSum((CyclicSum(a, symbols, swap)+c)**2, symbols)
    result = rewrite_symmetry(nested, symbols, swap)
    assert (result.doit() - nested.doit()).expand() == 0
    assert all(t.perm_group == swap and t.symbols == symbols for t in result.find(CyclicExpr))


def test_rewrite_symmetry_large_group(monkeypatch):
    symbols = tuple(Symbol('x%d' % i) for i in range(9))
    group, cyclic = SymmetricGroup(9), CyclicGroup(9)
    generate = PermutationGroup.generate

    def generate_subgroup(self, *args, **kwargs):
        assert self != group
        return generate(self, *args, **kwargs)

    def no_transversal(*args):
        pytest.fail('A sparse term does not need all cosets')

    monkeypatch.setattr(PermutationGroup, 'generate', generate_subgroup)
    monkeypatch.setattr(PermutationGroup, 'coset_transversal', no_transversal)
    index = group.order() // cyclic.order()
    F = Function('F')
    for operator in (CyclicSum, CyclicProduct):
        source = operator(symbols[-1], symbols, group)
        target = operator(symbols[0], symbols, cyclic)
        result = rewrite_symmetry(source, symbols, cyclic)
        assert result == (index * target if operator is CyclicSum else target**index)
        source = operator(F(*symbols[:2]), symbols, group)
        result = rewrite_symmetry(source, symbols, cyclic)
        assert len(result.find(operator)) == len(symbols)-1
        assert result.doit() == source.doit()
    source = CyclicSum(symbols[0], symbols, cyclic)
    assert rewrite_symmetry(source, symbols, group) == SymmetricSum(symbols[0], symbols)/index

    source = SymmetricSum((symbols[0]-symbols[1])**2, symbols)
    result = rewrite_symmetry(source, symbols, cyclic)
    # Each of the four unoriented distances represents two ordered distances.
    assert result == 10080 * sum(CyclicSum((symbols[0]-s)**2, symbols) for s in symbols[1:5])
