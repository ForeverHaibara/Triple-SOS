"""Sums and products over permutation groups of symbols."""

from collections import Counter
from functools import cmp_to_key, lru_cache
from importlib import import_module
from itertools import permutations, product
from math import factorial
from numbers import Number
from typing import Callable, Dict, Optional, Sequence, Set, Tuple

from sympy import sympify, S, Mul, Add, Pow, Symbol, Expr, Basic
from sympy.core.cache import cacheit
from sympy.core.containers import Dict as SympyDict
from sympy.core.parameters import global_parameters
from sympy.combinatorics import Permutation, PermutationGroup, CyclicGroup, SymmetricGroup
from sympy.external.importtools import version_tuple
from sympy.printing.latex import LatexPrinter
from sympy.printing.str import StrPrinter
from sympy.printing.precedence import precedence_traditional, PRECEDENCE
from sympy.simplify import signsimp
from sympy import __version__ as SYMPY_VERSION

HIJACK_SYMPY = True
_compare_key = cmp_to_key(Basic.compare)


# Permutation actions and changes of coordinates


@cacheit
def _default_group(degree: int) -> PermutationGroup:
    if degree < 2:
        return PermutationGroup(Permutation(size=degree))
    return CyclicGroup(degree)


def _validate_action(symbols, perm_group):
    if not all(isinstance(s, Symbol) for s in symbols):
        raise ValueError("Second argument should contain only SymPy symbols.")
    if len(set(symbols)) != len(symbols):
        raise ValueError("Symbols should be distinct.")
    if not isinstance(perm_group, PermutationGroup):
        raise TypeError("Third argument should be a PermutationGroup.")
    if perm_group.degree != len(symbols):
        raise ValueError("Permutation group degree must equal the number of symbols.")


def _permute_sequence(sequence, indices):
    """Select sequence entries in the given index order."""
    return [sequence[i] for i in indices]


def _translation(symbols, indices):
    """Map each symbol to its image under an array-form permutation."""
    return dict(zip(symbols, _permute_sequence(symbols, indices)))


def _project_perm_group(perm_group: PermutationGroup, inds: Sequence[int]) -> PermutationGroup:
    """
    Restrict the permutation group to an invariant subset, in the given order.

    Examples
    ========
    >>> group = _project_perm_group(SymmetricGroup(5).stabilizer(3), [0, 1, 2, 4])
    >>> group.degree, group.order()
    (4, 24)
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


def _coset_translations(symbols, group: PermutationGroup, subgroup: PermutationGroup):
    """Yield translations for t**-1 * subgroup, so the subgroup acts last."""
    # SymPy returns representatives of the right cosets subgroup * t.
    for t in group.coset_transversal(subgroup):
        yield _translation(symbols, (~t)._array_form)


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
        p = sorted(range(len(symbols)), key=lambda i: (names[i], _compare_key(symbols[i])))
    q = _std_seq(tuple(p), perm_group)
    return tuple(symbols[i] for i in q)


# Invariance under an action


@cacheit
def _moved_symbols(symbols, group: PermutationGroup):
    moved = {i for g in group.generators for i in g.support()}
    return tuple(symbols[i] for i in sorted(moved))


def _preserves_labels(labels, group: PermutationGroup) -> bool:
    """Check that each orbit has a constant label."""
    return all(label == labels[0] for label in labels[1:]) or all(
        _permute_sequence(labels, g._array_form) == labels for g in group.generators)


@cacheit
def _preserves_symbol_assumptions(symbols, group):
    return _preserves_labels([s.assumptions0 for s in symbols], group)


@cacheit
def _preserves_symbol_commutativity(symbols, group):
    return _preserves_labels([s.is_commutative for s in symbols], group)


def _replace_symbols(expr: Expr, replace_dict: Dict[Symbol, Symbol]) -> Expr:
    """Rebuild the literal tree after replacing symbols, including bound symbols."""
    def _replace(e: Basic) -> Basic:
        if isinstance(e, Symbol):
            return replace_dict.get(e, e)
        if e.is_Atom:
            return e
        new_args = [_replace(arg) for arg in e.args]
        return e.func(*new_args)
    return _replace(expr)


def is_cyclic_expr(expr: Expr, symbols: Sequence[Symbol], perm_group: PermutationGroup) -> bool:
    """Check whether expr is invariant under the given action.

    False means invariance was not established. After structural checks,
    compare images under generators without expanding cyclic expressions.
    """
    symbols = tuple(symbols)
    _validate_action(symbols, perm_group)
    expr = sympify(expr)
    is_invariant = _structural_invariance_test(symbols, perm_group)
    if is_invariant(expr):
        return True
    if not _preserves_symbol_assumptions(symbols, perm_group):
        return False
    for translation in CyclicExpr._generate_all_translations(symbols, perm_group, full=False):
        image = _replace_symbols(expr, translation)
        if image != expr and signsimp(image - expr) != 0:
            return False
    return True


def _structural_invariance_test(
    symbols: Sequence[Symbol], perm_group: PermutationGroup
) -> Callable[[Expr], bool]:
    """Build a cheap predicate shared by all factors of a product."""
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

    return check


# Orbit representatives for arithmetic expressions


@lru_cache(maxsize=128)
def _translation_to_first(first, symbols, group):
    """Return the unique translation sending first to symbols[0] in a regular action."""
    symbols = tuple(symbols)
    step = group.orbit_rep(symbols.index(first), 0)
    return _translation(symbols, step._array_form)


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


def _arithmetic_translation(
    expr: Expr, symbols: Sequence[Symbol], group: PermutationGroup
) -> Optional[Dict[Symbol, Symbol]]:
    """Compare relabelled arithmetic trees without building SymPy expressions.

    Tags order variables, powers, products, sums, integers and fixed leaves.
    For a fixed tree, starting at any other orbit point just permutes the
    candidate keys. Equal keys represent the same commutative expression.
    """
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
    """Relabel under an assumption-preserving bijection, reusing invariant subtrees."""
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
        if args[0].is_Number or args[0] is S.ComplexInfinity:
            args[1:] = sorted(args[1:], key=_compare_key)
        else:
            args.sort(key=_compare_key)
        return e._new_rawargs(*args)

    image = relabel(expr)
    return image if image is not None else _replace_symbols(expr, translation)


# Replacement rules


def _replace_rule_symbols(rule, translation):
    """Translate rule entries without normalizing their keys with signsimp."""
    def translate(entry):
        if isinstance(entry, Basic):
            return _replace_symbols(entry, translation)
        return entry

    return {translate(key): translate(value) for key, value in rule.items()}


def _is_perm_invariant_dict(symbols: Tuple[Symbol, ...], perm_group: PermutationGroup, d: dict) -> bool:
    """Compare sign inference rules up to signsimp, unlike exact xreplace rules."""
    def normalize(rule):
        return {signsimp(k): signsimp(v) for k, v in rule.items()}

    rule = {sympify(k): sympify(v) for k, v in d.items()}
    expected = normalize(rule)
    for translation in CyclicExpr._generate_all_translations(symbols, perm_group, full=False):
        image = _replace_rule_symbols(rule, translation)
        if len(image) != len(d) or normalize(image) != expected:
            return False
    return True


def _literal_symbols(entry):
    return entry.atoms(Symbol) if isinstance(entry, Basic) else set()


def _is_symbol_renaming(rule, symbols):
    """Renaming must be injective on both acting and external symbols."""
    if not all(isinstance(k, Symbol) and isinstance(v, Symbol) and k.assumptions0 == v.assumptions0
               for k, v in rule.items()):
        return False
    return len({rule.get(s, s) for s in symbols}) == len(symbols)


# Cyclic expressions


class CyclicExpr(Expr):
    """
    Represent cyclic sums and products of scalar expressions.
    The class attributes PRINT_WITH_PARENS and PRINT_FULL control string output.

    This is a base class for CyclicSum and CyclicProduct, and should not be used directly.
    """
    PRINT_WITH_PARENS = True
    PRINT_FULL = False
    DEFAULT_SYMBOLS = tuple(Symbol(_) for _ in ('a', 'b', 'c'))
    precedence = PRECEDENCE['Mul']
    _requires_commutative = False

    def __new__(cls, expr, *args, evaluate=None):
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
            # Try to determine the optimal translation without expanding all terms.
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
    def _eval_simplify_(cls, expr, symbols, perm_group: PermutationGroup):
        # Products already require commutative variables. For sums, a change
        # of commutativity may reorder factors when reconstructing a term.
        if not cls._requires_commutative and not _preserves_symbol_commutativity(symbols, perm_group):
            return Expr.__new__(cls, expr, symbols, perm_group)
        if isinstance(expr, Number) or not expr.has(*symbols):
            return cls._repeat(expr, perm_group.order())
        if isinstance(expr, Mul):
            result = cls._eval_mul_body(expr, symbols, perm_group)
            if result is not None:
                return result
        expr = cls._canonicalize_expr(expr, symbols, perm_group)
        return Expr.__new__(cls, expr, symbols, perm_group)

    def as_content_primitive(self, radical=False, clear=True):
        content, primitive = self.args[0].as_content_primitive(radical=radical, clear=clear)
        if content is S.One:
            return S.One, self
        if self.base_func is Mul:
            content = self._repeat(content, self.perm_group.order())
        return content, self.func(primitive, *self.args[1:])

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

    @staticmethod
    def _generate_all_translations(symbols: Sequence[Symbol], perm_group: PermutationGroup, full=True):
        """Yield symbol maps for all group elements or just the generators."""
        symbols = tuple(symbols)
        arrays = perm_group.generate(af=True) if full else (p._array_form for p in perm_group.generators)
        for indices in arrays:
            yield _translation(symbols, indices)

    def doit(self, **hints):
        """
        Expand the cyclic expression.
        """
        images, multiplicity = self._iter_images(*self.args)
        expr = self.base_func(*images)
        if multiplicity != 1:
            expr = self._repeat(expr, multiplicity)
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

        An injective renaming can also change the symbols of the group action.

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

    def _can_group_replacements(self, rule):
        """Check whether substitution can commute with the symbol action."""
        for key, value in rule.items():
            if not isinstance(key, (Basic, Number)) or not isinstance(value, (Expr, Number)):
                return False
            commutative = value.is_commutative if isinstance(value, Expr) else True
            if self._requires_commutative and commutative is not True:
                return False
            if isinstance(key, Expr) and key.is_commutative != commutative:
                return False

        # Rebuilding under different assumptions can change which nodes match.
        return _preserves_symbol_assumptions(self.symbols, self.perm_group)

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

        # Discard rules that cannot match any translate of the representative.
        term_symbols = expr.atoms(Symbol)
        points = [i for i, s in enumerate(symbols) if s in term_symbols]
        if points:
            term_symbols.update(symbols[i] for i in group.orbit(points, action='union'))
        rule = {key: value for key, value in rule.items()
                if _literal_symbols(key).issubset(term_symbols)}
        if not rule:
            return self, False
        if not self._can_group_replacements(rule):
            return self._xreplace_terms(rule)

        def replace_representative(new_symbols):
            """Apply the rule directly to the stored representative."""
            result, changed = expr._xreplace(rule)
            if not changed and new_symbols == symbols:
                return self, False
            return self.func(result, new_symbols, group), True

        if _is_symbol_renaming(rule, term_symbols.union(symbols)):
            return replace_representative(tuple(rule.get(s, s) for s in symbols))

        support: Set[Symbol] = set()
        for key, value in rule.items():
            support.update(_literal_symbols(key), _literal_symbols(value))
        fixed_points = [i for i, s in enumerate(symbols) if s in support]
        generators = self._generate_all_translations(symbols, group, full=False)
        if not fixed_points or all(_replace_rule_symbols(rule, t) == rule for t in generators):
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
        multiplicity = 1
        if stabilizer is not None and stabilizer.is_trivial:
            # The rule leaves no subgroup to retain, but the body may have
            # repeated images. Apply the rule before restoring their weight.
            stabilizer = None
            images, multiplicity = self._iter_images(expr, symbols, group)
        else:
            if stabilizer is None:
                # Ungroupable rules may depend on the original term order.
                translations = self._generate_all_translations(symbols, group)
            else:
                translations = _coset_translations(symbols, group, stabilizer)
            images = (_replace_symbols(expr, t) for t in translations)

        terms = []
        changed = False
        for image in images:
            term, matched = image._xreplace(rule)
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
        result = self.base_func(*terms)
        if multiplicity != 1:
            result = self._repeat(result, multiplicity)
        return result, True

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

    Sums are simplified by choosing an orbit representative and extracting
    invariant commutative factors.

    >>> SymmetricSum(z*y**2, (x, y, z)) == SymmetricSum(x*y**2, (x, y, z))
    True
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

    base_func = Add
    _str_symbol = 'Σ'
    _latex_operator = r'\sum'

    @staticmethod
    def _repeat(expr, multiplicity):
        return expr * multiplicity

    def _eval_is_commutative(self):
        expr, symbols, perm_group = self.args
        if _preserves_symbol_commutativity(symbols, perm_group):
            return expr.is_commutative
        return self.doit(deep=False).is_commutative

    @classmethod
    def _eval_mul_body(cls, expr, symbols, perm_group):
        """Pull invariant commutative factors outside the sum."""
        is_invariant = _structural_invariance_test(symbols, perm_group)
        invariant, varying = [], []
        for arg in expr.args:
            if arg.is_commutative is True and is_invariant(arg):
                invariant.append(arg)
            else:
                varying.append(arg)
        if not invariant:
            return None
        return Mul(cls(expr.func(*varying), symbols, perm_group), *invariant)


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

    Products distribute over factors. Each factor is represented by an
    orbit representative, or raised to the group order if it is invariant.
    >>> SymmetricProduct(y**2 + z, (x, y, z)) == SymmetricProduct(x + y**2, (x, y, z))
    True
    >>> symbols = (a, b, c)
    >>> SymmetricProduct(a*(b-c)**2, symbols) == (
    ...     SymmetricProduct(a, symbols) * SymmetricProduct((b-c)**2, symbols))
    True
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

    base_func = Mul
    _str_symbol = '∏'
    _latex_operator = r'\prod'
    is_commutative = True
    _requires_commutative = True

    @staticmethod
    def _repeat(expr, multiplicity):
        return expr ** multiplicity

    @classmethod
    def _eval_mul_body(cls, expr, symbols, perm_group):
        """Distribute the group product over the factors."""
        is_invariant = _structural_invariance_test(symbols, perm_group)
        factors = []
        for arg in expr.args:
            if is_invariant(arg):
                factors.append(cls._repeat(arg, perm_group.order()))
            else:
                factors.append(cls._eval_simplify_(arg, symbols, perm_group))
        return Mul(*factors)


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


# Rewriting between permutation groups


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


def _prefer_support_orbit(body: Expr, symbols: Sequence[Symbol], index: int) -> bool:
    """Compare the ordered support orbit bound n*(n-1)*...*(n-k+1) with [G:H]."""
    bound = 1
    for i in range(len(body.atoms(Symbol).intersection(symbols))):
        bound *= len(symbols) - i
        if bound >= index:
            return False
    return bound < index


def _rewrite_subgroup(
    x: CyclicExpr,
    symbols: Sequence[Symbol],
    group: PermutationGroup,
    subgroup: PermutationGroup
) -> Expr:
    """Split a group sum or product into aggregates over a subgroup."""
    body = x.args[0]
    order = subgroup.order()
    index = group.order() // order
    # Small indices favour direct coset decomposition.
    if index > len(symbols) and is_cyclic_expr(body, symbols, group):
        return x._repeat(x.func(body, symbols, subgroup), index)

    if index > len(symbols) and _prefer_support_orbit(body, symbols, index):
        images, weight = x._iter_images(body, symbols, group)
        counts = Counter(x.func(image, symbols, subgroup) for image in images)
        terms = []
        for term, count in counts.items():
            # Aggregating each G-image over H counts each group element |H| times.
            times, remainder = divmod(count * weight, order)
            if remainder:
                # Structural equality need not recognize an entire H-orbit.
                return x.doit(deep=False)
            terms.append(x._repeat(term, times))
        return x.base_func(*terms)

    terms = []
    for translation in _coset_translations(symbols, group, subgroup):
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


# Printer hooks and compatibility with older SymPy versions.
# Solution can override the two printer methods on individual printer instances.


def _print_cyclic_str(printer, expr: CyclicExpr) -> str:
    if expr.PRINT_FULL:
        args = ', '.join(printer._print(arg) for arg in expr.args)
        return f"{expr.func.__name__}({args})"
    body = printer._print(expr.args[0])
    if expr.PRINT_WITH_PARENS or precedence_traditional(expr.args[0]) < expr.precedence:
        body = f"({body})"
    return expr._str_symbol + body


def _print_cyclic_latex(printer, expr: CyclicExpr) -> str:
    body = printer._print(expr.args[0])
    if precedence_traditional(expr.args[0]) < expr.precedence:
        body = printer._add_parens(body)
    if expr.is_cyclic_group:
        label = 'cyc'
    elif expr.is_symmetric_group:
        label = 'sym'
    elif expr.is_alternating_group:
        label = 'alt'
    elif expr.is_dihedral_group:
        label = 'dih'
    else:
        label = ''
    subscript = r'_{\mathrm{%s}}' % label if label else ''
    return expr._latex_operator + subscript + ' ' + body


for _operator in (CyclicSum, CyclicProduct):
    setattr(StrPrinter, '_print_' + _operator.__name__, _print_cyclic_str)
    setattr(LatexPrinter, '_print_' + _operator.__name__, _print_cyclic_latex)


if HIJACK_SYMPY and tuple(version_tuple(SYMPY_VERSION)) < (1, 14):
    import sympy as sp
    from ._radsimp import radsimp

    _radsimp_module = import_module(".simplify.radsimp", "sympy")
    _old_radsimp = _radsimp_module.radsimp
    setattr(_radsimp_module, 'radsimp', radsimp)
    setattr(import_module(".simplify", "sympy"), 'radsimp', radsimp)
    setattr(sp, 'radsimp', radsimp)


# Re-export the monomial utilities historically available from this module.
from ..monomials import (
    MonomialManager,
    verify_symmetry as verify_symmetry,
    identify_symmetry as identify_symmetry,
    identify_symmetry_from_lists as identify_symmetry_from_lists,
    arraylize_up_to_symmetry as arraylize_up_to_symmetry,
    clear_polys_by_symmetry as clear_polys_by_symmetry,
)

setattr(MonomialManager, 'cyclic_sum', lambda self, expr, gens=None: CyclicSum(expr, gens, self.perm_group))
