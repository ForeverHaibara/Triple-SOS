"""
This module contains the customized classes for cyclic expressions, involving
CyclicExpr, CyclicSum and CyclicProduct.
"""
from collections import Counter
from functools import cmp_to_key, lru_cache
from importlib import import_module
from itertools import permutations, product
from math import factorial
from numbers import Number
from typing import Tuple, Dict, Optional, Set, Sequence

import sympy as sp # for hijacking default behaviors of sympy
from sympy import sympify, S, Mul, Add, Pow, Symbol, Expr, Basic
from sympy.core.cache import cacheit
from sympy.core.containers import Dict as SympyDict
from sympy.core.numbers import zoo, nan
from sympy.core.parameters import global_parameters
from sympy.combinatorics import Permutation, PermutationGroup, CyclicGroup, SymmetricGroup
from sympy.external.importtools import version_tuple
from sympy.printing.latex import LatexPrinter
from sympy.printing.str import StrPrinter
from sympy.printing.precedence import precedence_traditional, PRECEDENCE
from sympy.simplify import signsimp
from sympy import __version__ as SYMPY_VERSION

HIJACK_SYMPY = True


def _leading_symbol(expr: Expr) -> Symbol:
    if isinstance(expr, Symbol):
        return expr
    if hasattr(expr, '_leading_symbol'):
        return expr._leading_symbol
    for arg in expr.args:
        result = _leading_symbol(arg)
        if result is not None:
            return result
    return None


def _validate_action(symbols, perm_group):
    if not all(isinstance(s, Symbol) for s in symbols):
        raise ValueError("Second argument should contain only SymPy symbols.")
    if len(set(symbols)) != len(symbols):
        raise ValueError("Symbols should be distinct.")
    if not isinstance(perm_group, PermutationGroup):
        raise TypeError("Third argument should be a PermutationGroup.")
    if perm_group.degree != len(symbols):
        raise ValueError("Permutation group degree must equal the number of symbols.")


@cacheit
def _moved_symbols(symbols, group: PermutationGroup):
    moved = {i for g in group.generators for i in g.support()}
    return tuple(symbols[i] for i in sorted(moved))


def is_cyclic_expr(expr: Expr, symbols: Sequence[Symbol], perm_group: PermutationGroup) -> bool:
    """Check whether expr is invariant under the given action.

    False means invariance was not established. After structural checks,
    compare images under generators without expanding cyclic expressions.
    """
    symbols = tuple(symbols)
    _validate_action(symbols, perm_group)
    expr = sympify(expr)
    if _is_cyclic_expr(expr, symbols, perm_group):
        return True
    if not _preserves_symbol_assumptions(symbols, perm_group):
        return False
    for translation in CyclicExpr._generate_all_translations(symbols, perm_group, full=False):
        image = _replace_symbols(expr, translation)
        if image != expr and signsimp(image - expr) != 0:
            return False
    return True


def _is_cyclic_expr(expr: Expr, symbols: Sequence[Symbol], perm_group: PermutationGroup) -> bool:
    """Cheap sufficient conditions used during construction."""
    moved = _moved_symbols(symbols, perm_group)

    def check(e: Expr):
        if e.is_Atom:
            return not e.is_Symbol or e not in moved
        if isinstance(e, (Add, Mul)):
            return all(check(arg) for arg in e.args)
        if isinstance(e, Pow):
            return check(e.base) and check(e.exp)
        if hasattr(e, '_eval_is_cyclic') and e._eval_is_cyclic(symbols, perm_group):
            return True
        return not e.has(*moved)

    return check(expr)


def _permute_sequence(sequence, indices):
    """Select sequence entries in the given index order."""
    return [sequence[i] for i in indices]


@cacheit
def _default_group(degree: int) -> PermutationGroup:
    if degree < 2:
        return PermutationGroup(Permutation(size=degree))
    return CyclicGroup(degree)


def _stabilizer_transversals(group: PermutationGroup, points: Sequence[int]):
    """Yield orbit transversals for the successive pointwise stabilizers."""
    # A strong generating set lets us obtain each stabilizer by filtering.
    _, generators = group.schreier_sims_incremental(base=list(points))
    for i in points:
        if not generators:
            break
        subgroup = PermutationGroup(generators)
        yield [p._array_form for p in subgroup.orbit_transversal(i)]
        generators = [g for g in generators if g._array_form[i] == i]


@cacheit
def _std_seq(p: Tuple, perm_group: PermutationGroup) -> Tuple:
    """
    Given the indices p that sort a sequence of distinct values, return the
    group element sending the sequence to its lexicographically least image.
    """
    if p == tuple(range(len(p))) or perm_group.is_symmetric:
        return p

    ranks = [0] * len(p)
    for i, j in enumerate(p):
        ranks[j] = i

    # Each level fixes the preceding positions. Distinct ranks make the
    # best choice at this position unique, so no backtracking is needed.
    for i, transversal in enumerate(_stabilizer_transversals(perm_group, range(len(p)))):
        step = min(transversal, key=lambda g: ranks[g[i]])
        ranks = _permute_sequence(ranks, step)
    return tuple(p[i] for i in ranks)


@cacheit
def _std_symbols(symbols: Tuple[Symbol, ...], perm_group: PermutationGroup) -> Tuple[Symbol, ...]:
    names = [s.name for s in symbols]
    if len(set(names)) == len(symbols):
        p = sorted(range(len(symbols)), key=names.__getitem__)
    else:
        # Distinguish same-name symbols with different assumptions or Dummy indices.
        compare = cmp_to_key(Basic.compare)
        p = sorted(range(len(symbols)), key=lambda i: (names[i], compare(symbols[i])))
    q = _std_seq(tuple(p), perm_group)
    return tuple(symbols[i] for i in q)


def _replace_symbols(expr: Expr, replace_dict: Dict[Symbol, Symbol]) -> Expr:
    """Replace a SymPy expression with a dictionary of replacements of SYMBOLS.
    This function operates directly on the tree structure of the expression,
    and does not rely on sympy `subs`, `xreplace`, or `replace` methods.
    """
    def _replace(e: 'Basic') -> 'Basic':
        if isinstance(e, Symbol):
            return replace_dict.get(e, e)
        if e.is_Atom:
            return e
        new_args = [_replace(arg) for arg in e.args]
        return e.func(*new_args)
    return _replace(expr)


def _support_orbit(group: PermutationGroup, points: Sequence[int]):
    """Return the ordered images of points and the multiplicity of each image."""
    if len(points) == 1:
        orbit = group.orbit(points[0])
        return ((i,) for i in orbit), group.order() // len(orbit)
    if group.is_symmetric:
        return permutations(range(group.degree), len(points)), factorial(group.degree - len(points))

    # Compose one transversal element per level, starting at the deepest
    # stabilizer. This streams the tuple orbit even when it is very large.
    levels = list(_stabilizer_transversals(group, points))
    multiplicity = group.order()
    for level in levels:
        multiplicity //= len(level)

    def images():
        for steps in product(*reversed(levels)):
            image = points
            for indices in steps:
                image = _permute_sequence(indices, image)
            yield image

    return images(), multiplicity


@cacheit
def _preserves_symbol_assumptions(symbols, group):
    assumptions = [s.assumptions0 for s in symbols]
    return all(entry == assumptions[0] for entry in assumptions[1:]) or all(
        _permute_sequence(assumptions, g._array_form) == assumptions for g in group.generators)


@lru_cache(maxsize=128)
def _translation_to_first(first, symbols, group):
    """Return the unique translation sending first to symbols[0] in a regular action."""
    symbols = tuple(symbols)
    step = group.orbit_rep(symbols.index(first), 0)
    return dict(zip(symbols, _permute_sequence(symbols, step._array_form)))


def _regular_translation(
    expr: Expr, symbols: Sequence[Symbol], group: PermutationGroup
) -> Optional[Dict[Symbol, Symbol]]:
    """Look for a single leading variable determining the whole permutation."""
    if expr.is_Pow and expr.exp.is_Number:
        expr = expr.base
    if expr.is_Symbol and expr in symbols:
        first = expr
    elif type(expr) in (Add, Mul):
        # Direct variables precede all other children in the arithmetic key.
        # This covers both a*(b-c)**2 and (a-b)**2, regardless of args order.
        direct = [arg for arg in expr.args if arg.is_Symbol and arg in symbols]
        if len(direct) != 1:
            return None
        first = direct[0]
    else:
        return None
    if first == symbols[0]:
        return {}
    return _translation_to_first(first, symbols, group)


@lru_cache(maxsize=128)
def _small_group_action(symbols: Sequence[Symbol], group: PermutationGroup):
    """Share the columns of the action table across different expressions."""
    symbols = tuple(symbols)
    rows = list(group.generate(af=True))
    keys = {s: tuple((0, i) for i in column) for s, column in zip(symbols, zip(*rows))}
    translations = [{s: symbols[row[i]] for i, s in enumerate(symbols) if row[i] != i}
                    for row in rows]
    return keys, translations


_compare_key = cmp_to_key(Basic.compare)


def _arithmetic_translation(
    expr: Expr, symbols: Sequence[Symbol], group: PermutationGroup
) -> Optional[Dict[Symbol, Symbol]]:
    """Compare relabelled arithmetic trees without building SymPy expressions.

    Tags order variables, powers, products, sums, integers and fixed leaves.
    For a fixed tree, starting at any other orbit point just permutes the
    candidate keys. Equal keys represent the same commutative expression.
    """
    # cached result
    symbol_keys, translations = _small_group_action(symbols, group)

    def keys(e: Expr):
        # One key per group element. Sort *after* relabelling at each
        # unordered node, so the result is independent of e.args order.
        if e.is_Atom:
            if e in symbol_keys:
                return symbol_keys[e]
            if e.is_Integer:
                return [(4, e.p)] * len(translations)
        elif type(e) in (Add, Mul, Pow) and e.is_commutative:
            children = [keys(arg) for arg in e.args]
            if None in children:
                return None
            if e.is_Pow:
                return [(1, pair) for pair in zip(*children)]
            tag = 2 if e.is_Mul else 3
            return [(tag, sorted(args)) for args in zip(*children)]
        elif not (isinstance(e, CyclicExpr) and e._eval_is_cyclic(symbols, group)):
            return None
        return [(5, _compare_key(e))] * len(translations)

    images = keys(expr)
    if images is None:
        return None
    return translations[min(range(len(images)), key=images.__getitem__)]


def _relabel(expr: Expr, symbols: Sequence[Symbol], group: PermutationGroup, translation: dict):
    """Relabel an arithmetic tree, reusing invariant subexpressions."""
    def relabel(e: Expr):
        if e.is_Atom:
            return translation.get(e, e)
        if isinstance(e, CyclicExpr) and e._eval_is_cyclic(symbols, group):
            return e
        if type(e) not in (Add, Mul, Pow) or not e.is_commutative:
            return None
        args = []
        changed = False
        for arg in e.args:
            image = relabel(arg)
            if image is None:
                return None
            changed |= image is not arg
            args.append(image)
        if not changed:
            return e
        # For a bijection preserving assumptions, only the ordering changes.
        # Add and Mul sort by Basic.compare, keeping a coefficient in front.
        if e.is_Pow:
            return Pow(*args, evaluate=False)
        if args[0].is_Number or args[0] is zoo:
            args[1:] = sorted(args[1:], key=_compare_key)
        else:
            args.sort(key=_compare_key)
        return e._new_rawargs(*args)

    image = relabel(expr)
    return image if image is not None else _replace_symbols(expr, translation)


def _is_same_dict(d1: dict, d2: dict, simpfunc=signsimp) -> bool:
    if len(d1) != len(d2):
        return False
    d1 = {simpfunc(k): simpfunc(v) for k, v in d1.items()}
    d2 = {simpfunc(k): simpfunc(v) for k, v in d2.items()}
    for k, v in d1.items():
        if k not in d2 or (not simpfunc(d2[k]) == simpfunc(v)):
            return False
    return True


@cacheit
def _is_perm_invariant_dict(symbols: Tuple[Symbol, ...], perm_group: PermutationGroup, d: dict) -> bool:
    """
    Check whether a dictionary is invariant up to signsimp, for sign inference.
    """
    for perm_dict in CyclicExpr._generate_all_translations(symbols, perm_group, full=False):
        # checking only generators is sufficient
        permed_keys = [_replace_symbols(sympify(s), perm_dict) for s in d.keys()]
        permed_values = [_replace_symbols(sympify(v), perm_dict) for v in d.values()]
        permed_rules = dict(zip(permed_keys, permed_values))
        if not _is_same_dict(permed_rules, d):
            return False
    return True


def _replace_rule_symbols(rule, translation):
    """Translate rule entries without normalizing their keys with signsimp."""
    def translate(entry):
        if isinstance(entry, Basic):
            return _replace_symbols(entry, translation)
        return entry

    return {translate(key): translate(value) for key, value in rule.items()}


def _project_perm_group(perm_group, inds):
    """
    Restrict the permutation group to an invariant subset, in the given order.

    Examples
    ========
    >>> _project_perm_group(SymmetricGroup(5).stabilizer(3), [0,1,2,4]) # doctest:+SKIP
    PermutationGroup([
        (3)(0 1),
        (0 3),
        (0 3 2 1),
        (0 1 2 3),
        (3)(1 2)])
    """
    mapping = dict(zip(inds, range(len(inds))))
    projections = []
    for p in perm_group.generators:
        images = p._array_form
        projections.append(Permutation([mapping[images[i]] for i in inds]))
    return PermutationGroup(projections)


@cacheit
def _group_on_symbols(
    group: PermutationGroup, symbols: Sequence[Symbol], new_symbols: Sequence[Symbol]
) -> Optional[PermutationGroup]:
    """Express the same action in new coordinates, or return None if the sets differ."""
    if symbols == new_symbols:
        return group
    if set(symbols) != set(new_symbols):
        return None
    positions = {s: i for i, s in enumerate(symbols)}
    return _project_perm_group(group, [positions[s] for s in new_symbols])


def _coset_representatives(group: PermutationGroup, subgroup: PermutationGroup):
    """Yield arrays for t**-1 * subgroup, so the subgroup acts last."""
    # SymPy returns representatives of the right cosets subgroup * t.
    for t in group.coset_transversal(subgroup):
        yield (~t)._array_form


class CyclicExpr(Expr):
    """
    Represent cyclic sums and products of scalar expressions.
    The printing style for __str__ and __repr__
    can be configured by global variable CyclicExpr.PRINT_WITH_PARENS and CyclicExpr.PRINT_FULL.

    This is a base class for CyclicSum and CyclicProduct, and should not be used directly.
    """
    PRINT_WITH_PARENS = True
    PRINT_FULL = False
    DEFAULT_SYMBOLS = tuple(Symbol(_) for _ in ('a', 'b', 'c'))
    _requires_commutative = False

    def __new__(cls, expr, *args, evaluate = None):
        if evaluate is None:
            evaluate = global_parameters.evaluate

        if len(args) == 0:
            symbols, perm_group = cls.DEFAULT_SYMBOLS, None
        elif len(args) == 1:
            symbols, perm_group = args[0], None
        elif len(args) == 2:
            symbols, perm_group = args
        else:
            raise ValueError("Invalid arguments.")

        symbols = tuple(symbols)
        if perm_group is None:
            perm_group = _default_group(len(symbols))
        _validate_action(symbols, perm_group)

        expr = sympify(expr)
        if not isinstance(expr, Expr):
            raise TypeError("Cyclic expressions require a scalar expression.")
        if cls._requires_commutative:
            if any(s.is_commutative is not True for s in symbols):
                raise TypeError("CyclicProduct requires commutative symbols.")
            if expr.is_commutative is not True:
                raise TypeError("CyclicProduct requires a commutative scalar expression.")

        if evaluate:
            if perm_group.is_trivial:
                return expr
            symbols = sympify(_std_symbols(symbols, perm_group))
            return cls._eval_simplify_(expr, symbols, perm_group)
        return Expr.__new__(cls, expr, sympify(symbols), perm_group)

    @classmethod
    @cacheit
    def _canonicalize_expr(cls, expr: Expr, symbols: Sequence[Symbol], perm_group: PermutationGroup):
        # A substitution may simplify irreversibly, e.g. Abs(x) for positive x.
        if not _preserves_symbol_assumptions(symbols, perm_group):
            return expr
        if expr.is_commutative:
            order = perm_group.order()
            translation = None
            # A transitive action of degree |G| has trivial point stabilizers.
            if order == len(symbols) and perm_group.is_transitive():
                translation = _regular_translation(expr, symbols, perm_group)
            # Bound both dimensions of the cached action table (up to S4).
            if translation is None and order <= 24 and len(symbols) <= 24:
                translation = _arithmetic_translation(expr, symbols, perm_group)
            if translation is not None:
                return _relabel(expr, symbols, perm_group, translation) if translation else expr
        images, _ = cls._iter_images(expr, symbols, perm_group)
        return min(images, key=_compare_key)

    @classmethod
    def _iter_images(cls, expr: Expr, symbols: Sequence[Symbol], group: PermutationGroup):
        """Yield one term per restriction of the action, with a common weight.

        Different restrictions can still give the same expression. The weight
        counts group elements agreeing on all symbols occurring in the term.
        """
        if group.is_trivial:
            return iter((expr,)), 1
        symbols = tuple(symbols)
        # For the usual cyclic action there are at most n terms to visit.
        if group.order() > len(symbols):
            # Match _replace_symbols, which also acts on bound symbols.
            atoms = expr.atoms(Symbol)
            points = [i for i, s in enumerate(symbols) if s in atoms]
            if not points:
                return iter((_replace_symbols(expr, {}),)), group.order()
            if len(points) > 1 and _preserves_symbol_assumptions(symbols, group):
                generators = cls._generate_all_translations(symbols, group, full=False)
                if all(_replace_symbols(expr, t) == expr for t in generators):
                    return iter((expr,)), group.order()
            # Fixing n-1 points already determines the entire permutation.
            if len(points) < len(symbols) - 1:
                support = _permute_sequence(symbols, points)
                orbit, multiplicity = _support_orbit(group, points)
                translations = (dict(zip(support, _permute_sequence(symbols, image))) for image in orbit)
                return (_replace_symbols(expr, t) for t in translations), multiplicity

        translations = cls._generate_all_translations(symbols, group)
        return (_replace_symbols(expr, t) for t in translations), 1

    @classmethod
    def _eval_simplify_(cls, expr, symbols, perm_group):
        expr = cls._canonicalize_expr(expr, symbols, perm_group)
        return Expr.__new__(cls, expr, symbols, perm_group)

    @property
    def symbols(self):
        return self.args[1]

    @property
    def perm_group(self) -> PermutationGroup:
        return self.args[2]

    def _eval_is_cyclic(self, symbols, perm_group):
        if not _preserves_symbol_assumptions(symbols, perm_group):
            return False
        if self.symbols == symbols and self.perm_group == perm_group:
            return True
        group = _group_on_symbols(self.perm_group, self.symbols, symbols)
        return group is not None and perm_group.is_subgroup(group)

    @classmethod
    def _generate_all_translations(cls,
            symbols: Tuple[Symbol, ...], perm_group: PermutationGroup, full=True):
        """
        Generate all possible translations of the symbols according to the permutation group.

        Parameters
        ==========
        symbols : tuple
            The symbols to be translated.
        perm_group : PermutationGroup
            The permutation group.
        full : bool
            If True, generate all possible translations. If False, generate only the generators.
        """
        symbols = tuple(symbols)
        arrays = perm_group.generate(af=True) if full else (p._array_form for p in perm_group.generators)
        for indices in arrays:
            yield dict(zip(symbols, _permute_sequence(symbols, indices)))

    def doit(self, **hints):
        """
        Expand the cyclic expression.
        """
        images, multiplicity = self._iter_images(*self.args)
        expr = self.base_func(*images)
        if multiplicity != 1:
            expr = multiplicity * expr if self.base_func is Add else expr ** multiplicity
        if hints.get("deep", True):
            return expr.doit(**hints)
        return expr

    def _eval_expand_basic(self, **hints):
        return self.doit(**hints)

    def subs(self, *args, **kwargs):
        """
        Substitutes old for new in an expression after sympifying args. This will perform self.doit(),
        and the cyclic properties are not preserved. To preserve cyclic property, see xreplace.

        Examples
        ========
        >>> from sympy.abc import a, b, c, x, y, z
        >>> CyclicSum(a*(b-c)**2).subs({a:3, b:2, c:1})
        12
        >>> CyclicSum(a*(b-c)**2).subs({a:y+z, b:z+x, c:x+y})
        (-x + y)**2*(x + y) + (x - z)**2*(x + z) + (-y + z)**2*(y + z)
        >>> CyclicSum((x*a+y*b-CyclicSum(b))**2).subs({a:a*b, b:b*c, c:c*a}, simultaneous=True)
        (-a*b + a*c*y - a*c + b*c*x - b*c)**2 + (a*b*x - a*b - a*c + b*c*y - b*c)**2 + (a*b*y - a*b + a*c*x - a*c - b*c)**2

        See also
        ========

        xreplace
        """
        return super().subs(*args, **kwargs)

    def _eval_subs(self, old, new):
        return self.doit()._subs(old, new)

    def xreplace(self, *args, **kwargs):
        """
        Replace whole expression nodes in the terms of the group sum or product.
        A replacement for the cyclic expression itself takes precedence. A rule
        that is invariant under the group or one of its subgroups can preserve
        cyclic structure.

        Examples
        ========
        >>> from sympy.abc import a, b, c, x, y, z, u, v, w
        >>> from sympy.combinatorics import PermutationGroup, Permutation
        >>> CyclicExpr.PRINT_FULL = True

        If the replacement rule is cyclic with respect to its permutation group,
        then the cyclic expression is preserved.

        >>> (CyclicSum(a*(b-c)**2)).xreplace({a:a*b, b:b*c, c:c*a})
        CyclicSum(a*b*(-a*c + b*c)**2, (a, b, c), PermutationGroup([
            (0 1 2)]))

        Xreplace also supports the case when the rule is not cylic with respect to its permutation group,
        but translating symbols to new symbols.

        >>> (CyclicSum(a**2*(b+CyclicSum(a)))).xreplace({a:x, b:y, c:z})
        CyclicSum(x**2*(y + CyclicSum(x, (x, y, z), PermutationGroup([
            (0 1 2)]))), (x, y, z), PermutationGroup([
            (0 1 2)]))
        >>> CyclicSum(a*x,(a,b,c,x,y,z),PermutationGroup(Permutation([(0,1,2),(3,4,5)]))).xreplace({x:u,y:v,z:w})
        CyclicSum(a*u, (a, b, c, u, v, w), PermutationGroup([
            (0 1 2)(3 4 5)]))

        When only the trivial subgroup preserves the rule, the operation is
        performed on each term before they are collected.

        >>> SymmetricSum(a**2, (a, b, c)).xreplace({a:a*b, b:b*c, c:c*a})
        2*a**2*b**2 + 2*a**2*c**2 + 2*b**2*c**2

        >>> CyclicExpr.PRINT_FULL = False
        """
        return super().xreplace(*args, **kwargs)

    def _xreplace(self, rule):
        if self in rule:
            return rule[self], True
        if not rule:
            return self, False

        group: PermutationGroup
        expr, symbols, group = self.args
        if group.is_trivial:
            result, changed = expr._xreplace(rule)
            return (self.base_func(result), True) if changed else (self, False)

        if type(rule) not in (dict, SympyDict):
            return self._xreplace_terms(rule)

        def literal_symbols(entry):
            return entry.atoms(Symbol) if isinstance(entry, Basic) else set()

        term_symbols = expr.atoms(Symbol)
        points = [i for i, s in enumerate(symbols) if s in term_symbols]
        if points:
            term_symbols.update(symbols[i] for i in group.orbit(points, action='union'))
        rule = {key: value for key, value in rule.items()
                if literal_symbols(key).issubset(term_symbols)}
        if not rule:
            return self, False
        if any(not isinstance(key, (Basic, Number)) or not isinstance(value, (Expr, Number))
               for key, value in rule.items()):
            return self._xreplace_terms(rule)
        for key, value in rule.items():
            commutative = value.is_commutative if isinstance(value, Expr) else True
            if self._requires_commutative and commutative is not True:
                return self._xreplace_terms(rule)
            if isinstance(key, Expr) and key.is_commutative != commutative:
                return self._xreplace_terms(rule)

        # Rebuilding expressions after exchanging symbols with different assumptions
        # can change which nodes a rule matches under composition.
        if not _preserves_symbol_assumptions(symbols, group):
            return self._xreplace_terms(rule)

        def replace_representative(new_symbols):
            """Apply the rule directly to the stored representative."""
            result, changed = expr._xreplace(rule)
            if not changed and new_symbols == symbols:
                return self, False
            return self.func(result, new_symbols, group), True

        # A symbol renaming must be injective on the acting and external symbols.
        if all(isinstance(key, Symbol) and isinstance(value, Symbol)
               and key.assumptions0 == value.assumptions0 for key, value in rule.items()):
            possible_symbols = term_symbols.union(symbols)
            if len({rule.get(s, s) for s in possible_symbols}) == len(possible_symbols):
                return replace_representative(tuple(rule.get(s, s) for s in symbols))

        support: Set[Symbol] = set()
        for key, value in rule.items():
            support.update(literal_symbols(key), literal_symbols(value))
        fixed_points = [i for i, s in enumerate(symbols) if s in support]
        if not fixed_points or all(_replace_rule_symbols(rule, translation) == rule
                for translation in self._generate_all_translations(symbols, group, full=False)):
            return replace_representative(symbols)

        return self._xreplace_terms(rule, fixed_points)

    def _xreplace_terms(self, rule, fixed_points=None):
        """
        Apply xreplace termwise, using the pointwise stabilizer of fixed_points
        when the rule is known to commute with that subgroup.
        """
        group: PermutationGroup
        expr, symbols, group = self.args
        symbols = tuple(symbols)
        stabilizer = group.pointwise_stabilizer(fixed_points) if fixed_points else None
        if stabilizer is not None and stabilizer.is_trivial:
            stabilizer = None
        if stabilizer is None:
            permutations = group.generate(af=True)
        else:
            permutations = _coset_representatives(group, stabilizer)

        terms = []
        changed = False
        for indices in permutations:
            translation = dict(zip(symbols, _permute_sequence(symbols, indices)))
            term, matched = _replace_symbols(expr, translation)._xreplace(rule)
            terms.append(term)
            changed = changed or matched
        if not changed:
            return self, False
        if stabilizer is not None:
            fixed = set(fixed_points)
            remaining = [i for i in range(len(symbols)) if i not in fixed]
            remaining_symbols = _permute_sequence(symbols, remaining)
            restricted = _project_perm_group(stabilizer, remaining)
            terms = [self.func(term, remaining_symbols, restricted, evaluate=False) for term in terms]
        return self.base_func(*terms), True


    @property
    def is_cyclic_group(self):
        return self.perm_group.is_cyclic and self.perm_group.order() == self.perm_group.degree

    @property
    def is_symmetric_group(self):
        return self.perm_group.is_symmetric

    @property
    def is_alternating_group(self):
        return self.perm_group.is_alternating

    @property
    def is_dihedral_group(self):
        # is_dihedral is supported after https://github.com/sympy/sympy/pull/24384, sympy version 1.12
        return hasattr(self.perm_group, 'is_dihedral') \
            and self.perm_group.is_dihedral \
            and self.perm_group.order() == self.perm_group.degree * 2


class CyclicSum(CyclicExpr):
    """
    Represent cyclic sums of scalar expressions, including noncommutative ones.

    Examples
    ========
    >>> from sympy.abc import a, b, c, d, x, y, z
    >>> from sympy.combinatorics import PermutationGroup, Permutation, SymmetricGroup
    >>> CyclicExpr.PRINT_FULL = True

    Every CyclicSum object is defined by an expression, a tuple of symbols, and a permutation group.

    >>> expr = CyclicSum(a*(b-c)**2, (a, b, c), PermutationGroup(Permutation([1,2,0]))); expr
    CyclicSum(a*(b - c)**2, (a, b, c), PermutationGroup([
        (0 1 2)]))

    Sums are simplified by choosing the lexicographically smallest representation of the summand
    and checking nested symmetries.

    >>> CyclicSum(z*y**2, (x, y, z), SymmetricGroup(3)) # doctest:+SKIP
    CyclicSum(x*y**2, (x, y, z), PermutationGroup([
        (0 1 2),
        (2)(0 1)]))
    >>> CyclicSum(a*b*CyclicSum(a, (a, b, c), SymmetricGroup(3)), (a, b, c), SymmetricGroup(3))
    (CyclicSum(a, (a, b, c), PermutationGroup([
        (0 1 2),
        (2)(0 1)])))*(CyclicSum(a*b, (a, b, c), PermutationGroup([
        (0 1 2),
        (2)(0 1)])))
    >>> CyclicSum(1, (a, b, c, d), SymmetricGroup(4))
    24

    SymPy expressions containing cyclic sums can be expanded by calling doit().

    >>> expr.doit()
    a*(b - c)**2 + b*(-a + c)**2 + c*(a - b)**2

    When the permutation group is not specified, it is assumed to be the cyclic group.

    >>> CyclicSum(a*(b-c+d)**2, (a, b, c, d)).doit()
    a*(b - c + d)**2 + b*(a + c - d)**2 + c*(-a + b + d)**2 + d*(a - b + c)**2

    When neither the symbols nor the permutation group is specified, it assumes
    the cyclic sum is with respect to (a, b, c) and the cyclic group.

    >>> CyclicSum(a**3*b**2*c).doit()
    a**3*b**2*c + a**2*b*c**3 + a*b**3*c**2

    >>> CyclicExpr.PRINT_FULL = False
    """

    precedence = PRECEDENCE['Mul']
    base_func = Add

    def __new__(cls, expr, *args, **kwargs):
        obj = CyclicExpr.__new__(cls, expr, *args, **kwargs)
        return obj

    @classmethod
    def _str_latex(cls, printer, expr):
        s = printer._print(expr.args[0])
        if precedence_traditional(expr.args[0]) < cls.precedence:
            s = printer._add_parens(s)
        cyc = r'\sum '
        if expr.is_cyclic_group:
            cyc = r'\sum_{\mathrm{cyc}} '
        elif expr.is_symmetric_group:
            cyc = r'\sum_{\mathrm{sym}} '
        elif expr.is_alternating_group:
            cyc = r'\sum_{\mathrm{alt}} '
        elif expr.is_dihedral_group:
            cyc = r'\sum_{\mathrm{dih}} '

        return cyc + s

    @classmethod
    def _str_str(cls, printer, expr):
        if cls.PRINT_FULL:
            return f"{cls.__name__}({', '.join(printer._print(arg) for arg in expr.args)})"
        s = printer._print(expr.args[0])
        if cls.PRINT_WITH_PARENS or precedence_traditional(expr.args[0]) < cls.precedence:
            s = '(%s)'%s
        return 'Σ' + s

    @classmethod
    def _eval_degenerate(cls, expr, perm_group: PermutationGroup):
        return expr * perm_group.order()

    @staticmethod
    @cacheit
    def _preserves_symbol_commutativity(symbols, perm_group):
        commutative = [s.is_commutative for s in symbols]
        if all(commutative) or not any(commutative):
            return True
        return all(_permute_sequence(commutative, g._array_form) == commutative
                   for g in perm_group.generators)

    def _eval_is_commutative(self):
        expr, symbols, perm_group = self.args
        if self._preserves_symbol_commutativity(symbols, perm_group):
            return expr.is_commutative
        return self.doit(deep=False).is_commutative

    @classmethod
    def _eval_simplify_(cls, expr, symbols, perm_group: PermutationGroup):
        # Changing a factor's commutativity can reorder a product on reconstruction.
        if not cls._preserves_symbol_commutativity(symbols, perm_group):
            return Expr.__new__(cls, expr, symbols, perm_group)
        if isinstance(expr, Number) or not expr.has(*symbols):
            return cls._eval_degenerate(expr, perm_group)

        if isinstance(expr, Mul):
            cyc_args = []
            uncyc_args = []
            # symbol_degrees = {}

            for arg in expr.args:
                if arg.is_commutative is True and _is_cyclic_expr(arg, symbols, perm_group):
                    cyc_args.append(arg)

                # elif isinstance(arg, Symbol) and arg in symbols:
                #     # e.g. CyclicSum(a**2 * b * c) = CyclicSum(a) * CyclicProduct(a)
                #     symbol_degrees[arg] = 1
                # elif isinstance(arg, Pow):
                #     arg2 = arg.args[0]
                #     if isinstance(arg2, Symbol) and arg2 in symbols and arg.args[1].is_constant():
                #         symbol_degrees[arg2] = arg.args[1]
                else:
                    uncyc_args.append(arg)

            # if len(symbol_degrees) == len(symbols):
            #     # all symbols appear at least once
            #     base = min(symbol_degrees.values())
            #     cyc_args.append(CyclicProduct(symbols[0] ** base, *symbols))

            if len(cyc_args) > 0:
                obj0 = cls(expr.func(*uncyc_args), symbols, perm_group)
                obj = Mul(obj0, *cyc_args)
                return obj
        return super()._eval_simplify_(expr, symbols, perm_group)

    def as_content_primitive(self, radical=False, clear=True):
        c, p = self.args[0].as_content_primitive(radical=radical, clear=clear)
        if c is S.One:
            return S.One, self
        return c, CyclicSum(p, *self.args[1:])


class CyclicProduct(CyclicExpr):
    """
    Represent cyclic products of commutative scalar expressions over
    commutative symbols.

    Examples
    ========
    >>> from sympy.abc import a, b, c, d, x, y, z
    >>> from sympy.combinatorics import PermutationGroup, Permutation, SymmetricGroup
    >>> CyclicExpr.PRINT_FULL = True

    Every CyclicProduct object is defined by an expression, a tuple of symbols, and a permutation group.
    >>> expr = CyclicProduct((a + b - c), (a, b, c), PermutationGroup(Permutation([1,2,0]))); expr
    CyclicProduct(a + b - c, (a, b, c), PermutationGroup([
        (0 1 2)]))

    Products are simplified by choosing the lexicographically smallest representation of the expression
    and checking nested symmetries.
    >>> CyclicProduct((y**2 + z), (x, y, z), SymmetricGroup(3)) # doctest:+SKIP
    CyclicProduct(x + y**2, (x, y, z), PermutationGroup([
        (0 1 2),
        (2)(0 1)]))
    >>> CyclicProduct(a*(b - c)**2, (a, b, c), SymmetricGroup(3)) # doctest:+SKIP
    (CyclicProduct(a, (a, b, c), PermutationGroup([
        (0 1 2),
        (2)(0 1)])))*(CyclicProduct((a - b)**2, (a, b, c), PermutationGroup([
        (0 1 2),
        (2)(0 1)])))
    >>> CyclicProduct(2, (a, b, c, d), SymmetricGroup(4))
    16777216

    SymPy expressions containing cyclic products can be expanded by calling doit().
    >>> expr.doit()
    (-a + b + c)*(a - b + c)*(a + b - c)

    When the permutation group is not specified, it is assumed to be the cyclic group.
    >>> CyclicProduct(a*(b-c+d)**2, (a, b, c, d)).doit()
    a*b*c*d*(-a + b + d)**2*(a - b + c)**2*(a + c - d)**2*(b - c + d)**2

    When neither the symbols nor the permutation group is specified, it assumes
    the cyclic product is with respect to (a, b, c) and the cyclic group.
    >>> CyclicProduct(a**3 + b**2 + c).doit()
    (a + b**3 + c**2)*(a**2 + b + c**3)*(a**3 + b**2 + c)

    >>> CyclicExpr.PRINT_FULL = False
    """

    precedence = PRECEDENCE['Mul']
    base_func = Mul
    is_commutative = True
    _requires_commutative = True

    def __new__(cls, expr, *args, **kwargs):
        obj = CyclicExpr.__new__(cls, expr, *args, **kwargs)
        return obj

    @classmethod
    def _str_latex(cls, printer, expr):
        s = printer._print(expr.args[0])
        if precedence_traditional(expr.args[0]) < cls.precedence:
            s = printer._add_parens(s)

        cyc = r'\prod '
        if expr.is_cyclic_group:
            cyc = r'\prod_{\mathrm{cyc}} '
        elif expr.is_symmetric_group:
            cyc = r'\prod_{\mathrm{sym}} '
        elif expr.is_alternating_group:
            cyc = r'\prod_{\mathrm{alt}} '
        elif expr.is_dihedral_group:
            cyc = r'\prod_{\mathrm{dih}} '

        return cyc + s

    @classmethod
    def _str_str(cls, printer, expr):
        if cls.PRINT_FULL:
            return f"{cls.__name__}({', '.join(printer._print(arg) for arg in expr.args)})"

        s = printer._print(expr.args[0])
        if cls.PRINT_WITH_PARENS or precedence_traditional(expr.args[0]) < cls.precedence:
            s = '(%s)'%s
        return '∏' + s

    @classmethod
    def _eval_degenerate(cls, expr, perm_group: PermutationGroup):
        return expr ** perm_group.order()

    @classmethod
    def _eval_simplify_(cls, expr, symbols, perm_group: PermutationGroup):
        if isinstance(expr, Number) or not expr.has(*symbols):
            return cls._eval_degenerate(expr, perm_group)

        if isinstance(expr, Mul):
            factors = []
            for arg in expr.args:
                if _is_cyclic_expr(arg, symbols, perm_group):
                    factors.append(cls._eval_degenerate(arg, perm_group))
                else:
                    factors.append(cls._eval_simplify_(arg, symbols, perm_group))
            return Mul(*factors)
        return super()._eval_simplify_(expr, symbols, perm_group)

    def as_content_primitive(self, radical=False, clear=True):
        c, p = self.args[0].as_content_primitive(radical=radical, clear=clear)
        if c is S.One:
            return S.One, self
        return self._eval_degenerate(c, self.perm_group), self.func(p, *self.args[1:])


def SymmetricSum(expr, symbols, **kwargs):
    """
    Shortcut to represent the symmetric sum of an expression with respect to all given symbols.
    """
    symbols = tuple(symbols)
    group = SymmetricGroup(len(symbols)) if symbols else None
    return CyclicSum(expr, symbols, group, **kwargs)

def SymmetricProduct(expr, symbols, **kwargs):
    """
    Shortcut to represent the symmetric product of an expression with respect to all given symbols.
    """
    symbols = tuple(symbols)
    group = SymmetricGroup(len(symbols)) if symbols else None
    return CyclicProduct(expr, symbols, group, **kwargs)


setattr(LatexPrinter, '_print_CyclicSum', lambda self, expr: CyclicSum._str_latex(self, expr))
setattr(LatexPrinter, '_print_CyclicProduct', lambda self, expr: CyclicProduct._str_latex(self, expr))

setattr(StrPrinter, '_print_CyclicSum', lambda self, expr: CyclicSum._str_str(self, expr))
setattr(StrPrinter, '_print_CyclicProduct', lambda self, expr: CyclicProduct._str_str(self, expr))

# if SYMPY_VERSION < '1.14':
if HIJACK_SYMPY and not tuple(version_tuple(SYMPY_VERSION)) >= (1, 14):
    try:
        from sympy.core.sorting import ordered
    except (ImportError, ModuleNotFoundError): # <= 1.9
        ordered = lambda x: x
    def radsimp(expr, symbolic=True, max_terms=4):
        r"""
        Rationalize the denominator by removing square roots.

        Fix sympy.radsimp on non-Expr sympy objects for sympy < 1.14.
        See details in https://github.com/sympy/sympy/pull/26720
        """
        from collections import defaultdict
        from sympy.core.expr import Expr
        from sympy.core.exprtools import Factors, gcd_terms
        from sympy.core.function import _mexpand, expand_mul
        from sympy.core.symbol import symbols
        from sympy.core.mul import _unevaluated_Mul
        from sympy.functions import sqrt, log
        from sympy.simplify.radsimp import numer, denom, fraction, rad_rationalize
        from sympy.simplify.simplify import signsimp
        from sympy.simplify.sqrtdenest import sqrtdenest

        syms = symbols("a:d A:D")
        def _num(rterms):
            # return the multiplier that will simplify the expression described
            # by rterms [(sqrt arg, coeff), ... ]
            a, b, c, d, A, B, C, D = syms
            if len(rterms) == 2:
                reps = dict(list(zip([A, a, B, b], [j for i in rterms for j in i])))
                return (
                sqrt(A)*a - sqrt(B)*b).xreplace(reps)
            if len(rterms) == 3:
                reps = dict(list(zip([A, a, B, b, C, c], [j for i in rterms for j in i])))
                return (
                (sqrt(A)*a + sqrt(B)*b - sqrt(C)*c)*(2*sqrt(A)*sqrt(B)*a*b - A*a**2 -
                B*b**2 + C*c**2)).xreplace(reps)
            elif len(rterms) == 4:
                reps = dict(list(zip([A, a, B, b, C, c, D, d], [j for i in rterms for j in i])))
                return ((sqrt(A)*a + sqrt(B)*b - sqrt(C)*c - sqrt(D)*d)*(2*sqrt(A)*sqrt(B)*a*b
                    - A*a**2 - B*b**2 - 2*sqrt(C)*sqrt(D)*c*d + C*c**2 +
                    D*d**2)*(-8*sqrt(A)*sqrt(B)*sqrt(C)*sqrt(D)*a*b*c*d + A**2*a**4 -
                    2*A*B*a**2*b**2 - 2*A*C*a**2*c**2 - 2*A*D*a**2*d**2 + B**2*b**4 -
                    2*B*C*b**2*c**2 - 2*B*D*b**2*d**2 + C**2*c**4 - 2*C*D*c**2*d**2 +
                    D**2*d**4)).xreplace(reps)
            elif len(rterms) == 1:
                return sqrt(rterms[0][0])
            else:
                raise NotImplementedError

        def ispow2(d, log2=False):
            if not d.is_Pow:
                return False
            e = d.exp
            if e.is_Rational and e.q == 2 or symbolic and denom(e) == 2:
                return True
            if log2:
                q = 1
                if e.is_Rational:
                    q = e.q
                elif symbolic:
                    d = denom(e)
                    if d.is_Integer:
                        q = d
                if q != 1 and log(q, 2).is_Integer:
                    return True
            return False

        def handle(expr):
            # Handle first reduces to the case
            # expr = 1/d, where d is an add, or d is base**p/2.
            # We do this by recursively calling handle on each piece.
            from sympy.simplify.simplify import nsimplify

            if expr.is_Atom:
                return expr
            elif not isinstance(expr, Expr):
                return expr.func(*[handle(a) for a in expr.args])

            n, d = fraction(expr)

            if d.is_Atom and n.is_Atom:
                return expr
            elif not n.is_Atom:
                n = n.func(*[handle(a) for a in n.args])
                return _unevaluated_Mul(n, handle(1/d))
            elif n is not S.One:
                return _unevaluated_Mul(n, handle(1/d))
            elif d.is_Mul:
                return _unevaluated_Mul(*[handle(1/d) for d in d.args])

            # By this step, expr is 1/d, and d is not a mul.
            if not symbolic and d.free_symbols:
                return expr

            if ispow2(d):
                d2 = sqrtdenest(sqrt(d.base))**numer(d.exp)
                if d2 != d:
                    return handle(1/d2)
            elif d.is_Pow and (d.exp.is_integer or d.base.is_positive):
                # (1/d**i) = (1/d)**i
                return handle(1/d.base)**d.exp

            if not (d.is_Add or ispow2(d)):
                return 1/d.func(*[handle(a) for a in d.args])

            # handle 1/d treating d as an Add (though it may not be)

            keep = True  # keep changes that are made

            # flatten it and collect radicals after checking for special
            # conditions
            d = _mexpand(d)

            # did it change?
            if d.is_Atom:
                return 1/d

            # is it a number that might be handled easily?
            if d.is_number:
                _d = nsimplify(d)
                if _d.is_Number and _d.equals(d):
                    return 1/_d

            while True:
                # collect similar terms
                collected = defaultdict(list)
                for m in Add.make_args(d):  # d might have become non-Add
                    p2 = []
                    other = []
                    for i in Mul.make_args(m):
                        if ispow2(i, log2=True):
                            p2.append(i.base if i.exp is S.Half else i.base**(2*i.exp))
                        elif i is S.ImaginaryUnit:
                            p2.append(S.NegativeOne)
                        else:
                            other.append(i)
                    collected[tuple(ordered(p2))].append(Mul(*other))
                rterms = list(ordered(list(collected.items())))
                rterms = [(Mul(*i), Add(*j)) for i, j in rterms]
                nrad = len(rterms) - (1 if rterms[0][0] is S.One else 0)
                if nrad < 1:
                    break
                elif nrad > max_terms:
                    # there may have been invalid operations leading to this point
                    # so don't keep changes, e.g. this expression is troublesome
                    # in collecting terms so as not to raise the issue of 2834:
                    # r = sqrt(sqrt(5) + 5)
                    # eq = 1/(sqrt(5)*r + 2*sqrt(5)*sqrt(-sqrt(5) + 5) + 5*r)
                    keep = False
                    break
                if len(rterms) > 4:
                    # in general, only 4 terms can be removed with repeated squaring
                    # but other considerations can guide selection of radical terms
                    # so that radicals are removed
                    if all(x.is_Integer and (y**2).is_Rational for x, y in rterms):
                        nd, d = rad_rationalize(S.One, Add._from_args(
                            [sqrt(x)*y for x, y in rterms]))
                        n *= nd
                    else:
                        # is there anything else that might be attempted?
                        keep = False
                    break
                from sympy.simplify.powsimp import powsimp, powdenest

                num = powsimp(_num(rterms))
                n *= num
                d *= num
                d = powdenest(_mexpand(d), force=symbolic)
                if d.has(S.Zero, nan, zoo):
                    return expr
                if d.is_Atom:
                    break

            if not keep:
                return expr
            return _unevaluated_Mul(n, 1/d)

        if not isinstance(expr, Expr):
            return expr.func(*[radsimp(a, symbolic=symbolic, max_terms=max_terms) for a in expr.args])

        coeff, expr = expr.as_coeff_Add()
        expr = expr.normal()
        old = fraction(expr)
        n, d = fraction(handle(expr))
        if old != (n, d):
            if not d.is_Atom:
                was = (n, d)
                n = signsimp(n, evaluate=False)
                d = signsimp(d, evaluate=False)
                u = Factors(_unevaluated_Mul(n, 1/d))
                u = _unevaluated_Mul(*[k**v for k, v in u.factors.items()])
                n, d = fraction(u)
                if old == (n, d):
                    n, d = was
            n = expand_mul(n)
            if d.is_Number or d.is_Add:
                n2, d2 = fraction(gcd_terms(_unevaluated_Mul(n, 1/d)))
                if d2.is_Number or (d2.count_ops() <= d.count_ops()):
                    n, d = [signsimp(i) for i in (n2, d2)]
                    if n.is_Mul and n.args[0].is_Number:
                        n = n.func(*n.args)

        return coeff + _unevaluated_Mul(n, 1/d)


    _radsimp_module = import_module(".simplify.radsimp", "sympy")
    _old_radsimp = _radsimp_module.radsimp
    setattr(_radsimp_module, 'radsimp', radsimp)
    setattr(import_module(".simplify", "sympy"), 'radsimp', radsimp)
    setattr(sp, 'radsimp', radsimp)

try:
    # local hijack, representing cyclic sums and products using new classes
    from ..monomials import MonomialManager
    setattr(MonomialManager, 'cyclic_sum', lambda self, expr, gens=None: CyclicSum(expr, gens, self.perm_group))
except ImportError:
    # not expected to happen
    MonomialManager = None
    pass


def _signed_key(expr: Expr, translation: dict, ids: dict) -> int:
    """Intern an arithmetic tree up to sign, after relabelling its leaves.

    All candidates in a rewrite share the same table of positive IDs.
    Equal absolute IDs certify equality up to sign. For example, a-b and
    b-a receive opposite IDs, so their squares receive the same ID.
    """
    sign = 1
    if expr.is_Atom:
        key = translation.get(expr, expr)
        if expr.is_Rational and expr.p < 0:
            sign, key = -1, -expr
    elif type(expr) is Add:
        args = tuple(sorted(_signed_key(a, translation, ids) for a in expr.args))
        # Negating a sum reverses the order of its sorted signed IDs.
        opposite = tuple(-i for i in reversed(args))
        if opposite < args:
            sign, args = -1, opposite
        key = (Add, args)
    elif type(expr) is Mul:
        factors = []
        for arg in expr.args:
            if arg is S.NegativeOne:
                sign = -sign
                continue
            i = _signed_key(arg, translation, ids)
            if i < 0:
                sign = -sign
            factors.append(abs(i))
        if len(factors) == 1:
            return sign * factors[0]
        if expr.is_commutative:
            factors.sort()
        key = (Mul, tuple(factors))
    elif type(expr) is Pow and expr.exp.is_Integer:
        base = _signed_key(expr.base, translation, ids)
        if base < 0 and expr.exp.p % 2:
            sign = -1
        key = (Pow, abs(base), expr.exp)
    else:
        # In particular, never pull a sign through a fractional power.
        key = _replace_symbols(expr, translation)
    return sign * ids.setdefault(key, len(ids) + 1)


def _signed_orbit(body: Expr, generators, ids: dict):
    """Traverse the orbit modulo signs, following generators once per class."""
    orbit = set()
    # A transporter only needs to record the images of the original support.
    stack = [{s: s for s in body.atoms(Symbol) if s in generators[0]}]
    while stack:
        translation = stack.pop()
        i = _signed_key(body, translation, ids)
        if i in orbit:
            continue
        orbit.add(i)
        if -i in orbit:
            # Both orientations have the same neighbours modulo signs.
            continue
        for g in generators:
            stack.append({s: g[t] for s, t in translation.items()})
    return orbit


def _merge_subgroup_orbits(expr: Expr) -> Expr:
    """
    Merge terms from one subgroup decomposition up to sign and relabelling.

    >>> from sympy.abc import a, b, c
    >>> x = CyclicSum((a-b)**2) + CyclicSum((a-c)**2); x
    Σ((a - b)**2) + Σ((a - c)**2)
    >>> _merge_subgroup_orbits(x)
    2*(Σ((a - b)**2))
    """
    aggregates = expr.atoms(CyclicExpr)
    terms = [t for t in aggregates if t.args[0].has(Add)]
    if not terms:
        return expr
    symbols, subgroup = terms[0].args[1:]
    is_sum = isinstance(terms[0], CyclicSum)
    odd_order = subgroup.order() % 2
    if len(terms) == 1 and (not is_sum or odd_order):
        return expr

    generators = list(CyclicExpr._generate_all_translations(tuple(symbols), subgroup, full=False))
    ids: Dict[object, int] = {}
    representatives = {}
    replacements = {}
    for term in sorted(terms, key=_compare_key):
        i = _signed_key(term.args[0], {}, ids)
        if abs(i) not in representatives:
            orbit = _signed_orbit(term.args[0], generators, ids)
            # If some h sends the body to its negative, its group sum vanishes.
            cancels = is_sum and any(-j in orbit for j in orbit)
            for j in orbit:
                representatives[abs(j)] = (S.Zero if cancels else term, j)
        target, j = representatives[abs(i)]
        if target != term:
            # A sign scales a sum once and a product |H| times.
            replacements[term] = -target if i != j and (is_sum or odd_order) else target
    if not replacements:
        return expr
    # Stop xreplace at every aggregate, including those kept as representatives.
    for term in aggregates:
        replacements.setdefault(term, term)
    return expr.xreplace(replacements)


def _rewrite_subgroup(
    x: CyclicExpr,
    symbols: Sequence[Symbol],
    group: PermutationGroup,
    subgroup: PermutationGroup
) -> Expr:
    """Split a group sum or product into aggregates over a subgroup."""
    body = x.args[0]
    index = group.order() // subgroup.order()
    if index > len(symbols):
        if is_cyclic_expr(body, symbols, group):
            term = x.func(body, symbols, subgroup)
            return index * term if isinstance(x, CyclicSum) else term**index
        # The orbit of k ordered points has at most n*(n-1)*...*(n-k+1)
        # elements. For sparse terms this can be much smaller than the index.
        support = body.atoms(Symbol).intersection(symbols)
        bound = 1
        for i in range(len(support)):
            bound *= len(symbols) - i
            if bound >= index:
                break
        if bound < index:
            images, weight = x._iter_images(body, symbols, group)
            counts = Counter(x.func(image, symbols, subgroup) for image in images)
            terms = []
            for term, count in counts.items():
                # Aggregating each G-image over H counts each group element |H| times.
                times, remainder = divmod(count * weight, subgroup.order())
                if remainder:
                    # Structural equality need not recognize an entire H-orbit.
                    return x.doit(deep=False)
                terms.append(times * term if isinstance(x, CyclicSum) else term**times)
            return x.base_func(*terms)

    terms = []
    for indices in _coset_representatives(group, subgroup):
        translation = dict(zip(symbols, _permute_sequence(symbols, indices)))
        image = _relabel(body, symbols, group, translation)
        terms.append(x.func(image, symbols, subgroup))
    return x.base_func(*terms)


def rewrite_symmetry(expr: Expr, symbols: Sequence[Symbol], perm_group: PermutationGroup) -> Expr:
    """
    Rewrite cyclic sums and products using the requested action.

    Return a new expression. Operations that cannot be represented with the
    requested group are expanded. Only sums can be lifted to a larger group,
    after verifying invariance under its generators.

    Parameters
    ----------
    symbols : Tuple[Symbol, ...]
        The symbols that the permutation group acts on.
    perm_group : PermutationGroup
        Sympy permutation group object.

    Returns
    ----------
    expr : Expr
        The rewritten expression.

    Examples
    ----------
    >>> from sympy.combinatorics import CyclicGroup, DihedralGroup, SymmetricGroup, PermutationGroup
    >>> from sympy.abc import a, b, c, d
    >>> CyclicExpr.PRINT_FULL = True
    >>> expr = CyclicSum((a*c-b*d)**2, (a,b,c,d), DihedralGroup(4)) + CyclicProduct((a-b)**2, (a,b,c,d), SymmetricGroup(4))
    >>> rewritten = rewrite_symmetry(expr, (a,b,c,d), CyclicGroup(4))
    >>> rewritten
    (CyclicProduct((a - b)**2, (a, b, c, d), PermutationGroup([
        (0 1 2 3)])))**4*(CyclicProduct((a - c)**2, (a, b, c, d), PermutationGroup([
        (0 1 2 3)])))**2 + 2*(CyclicSum((a*c - b*d)**2, (a, b, c, d), PermutationGroup([
        (0 1 2 3)])))
    >>> rewritten.find(PermutationGroup)
    {PermutationGroup([
        (0 1 2 3)])}

    >>> CyclicExpr.PRINT_FULL = False
    """
    symbols = tuple(symbols)
    _validate_action(symbols, perm_group)
    symbols = _std_symbols(symbols, perm_group)

    def rewrite(x: CyclicExpr):
        if perm_group.is_trivial:
            return x.doit(deep=False)
        if x.symbols == symbols and x.perm_group.args == perm_group.args:
            return x
        group = _group_on_symbols(x.perm_group, x.symbols, symbols)
        body = x.args[0]
        if group is not None and group.is_subgroup(perm_group):
            if group.order() == perm_group.order():
                return x.func(body, symbols, perm_group)
            value = x.doit(deep=False)
            # Taking a root of a group product would lose sign or branch information.
            if isinstance(x, CyclicSum) and _preserves_symbol_assumptions(symbols, perm_group):
                if is_cyclic_expr(value, symbols, perm_group):
                    index = perm_group.order() // group.order()
                    return x.func(body, symbols, perm_group) / index
            return value

        # A permutation outside the target group can move an inner cyclic
        # expression to a different action. Expand such inner operations first.
        if body.has(CyclicExpr):
            body = body.replace(lambda e: isinstance(e, CyclicExpr), lambda e: e.doit(deep=False))
            x = x.func(body, x.symbols, x.perm_group, evaluate=False)
        if group is not None and perm_group.is_subgroup(group) \
                and _preserves_symbol_assumptions(symbols, group):
            result = _rewrite_subgroup(x, symbols, group, perm_group)
            return _merge_subgroup_orbits(result) if body.has(Add) else result
        return x.doit(deep=False)

    return expr.replace(lambda x: isinstance(x, CyclicExpr), rewrite)


# for import purposes
from ..monomials import (
    verify_symmetry, identify_symmetry, identify_symmetry_from_lists,
    arraylize_up_to_symmetry, clear_polys_by_symmetry
)
(
    verify_symmetry, identify_symmetry, identify_symmetry_from_lists,
    arraylize_up_to_symmetry, clear_polys_by_symmetry
)
