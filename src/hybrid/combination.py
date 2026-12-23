"""Pluggable evidence-combination rules for hybrid ablations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Protocol

EMPTY_SET = "__empty_set__"
# Match DSMassFunction's canonical focal-element spelling. Using a private
# spelling here made Yager's uncertainty disappear when the engine propagated
# mass into beliefs, silently invalidating that ablation.
UNCERTAINTY = "Uncertainty"
_EPSILON = 1e-12


class DSMassEngine(Protocol):
    """Topology and canonical-combination surface supplied by DSMassFunction."""

    children: Mapping[str, object]

    def highest_common_descendant(self, left: str, right: str) -> str | None: ...

    def lowest_common_ancestor(self, nodes: Iterable[str]) -> str | None: ...

    def combine_mass_functions_with_diagnostics(
        self,
        mass1: Mapping[str, float],
        mass2: Mapping[str, float],
        *,
        strategy: object = None,
    ) -> tuple[dict[str, float], float, bool]: ...


@dataclass(frozen=True)
class CombinationOutcome:
    """Combined mass and diagnostics for one evidence update."""

    mass: dict[str, float]
    conflict: float
    total_conflict: bool = False


class MassCombiner(ABC):
    """Strategy interface for an evidence-combination rule."""

    name: str

    @abstractmethod
    def combine(
        self,
        left: Mapping[str, float],
        right: Mapping[str, float],
        hierarchy: DSMassEngine,
    ) -> CombinationOutcome:
        """Combine two mass functions."""


def _positive_items(mass: Mapping[str, float]) -> tuple[tuple[str, float], ...]:
    """Extract strictly positive focal elements, excluding empty-set artifacts."""
    return tuple(
        (node, float(value))
        for node, value in mass.items()
        if node != EMPTY_SET and float(value) > 0.0
    )


def _normalise(mass: Mapping[str, float]) -> dict[str, float]:
    """Normalise positive non-empty focal masses to sum to 1.0."""
    positive = {
        node: float(value)
        for node, value in mass.items()
        if node != EMPTY_SET and float(value) > 0.0
    }
    total = sum(positive.values())
    if total <= _EPSILON:
        return {UNCERTAINTY: 1.0}
    return {node: value / total for node, value in positive.items()}


def _safe_hcd(
    left: str,
    right: str,
    hierarchy: DSMassEngine,
) -> str | None:
    """Return taxonomy intersection (Highest Common Descendant) of two domain nodes."""
    if left in (UNCERTAINTY, EMPTY_SET) or right in (UNCERTAINTY, EMPTY_SET):
        return None
    if left == right:
        return left
    try:
        target = hierarchy.highest_common_descendant(left, right)
    except (KeyError, ValueError):
        return None
    if target in (None, EMPTY_SET, UNCERTAINTY):
        return None
    return target


def _safe_lca(
    left: str,
    right: str,
    hierarchy: DSMassEngine,
) -> str | None:
    """Return domain Lowest Common Ancestor, or None if in disconnected trees."""
    if left in (UNCERTAINTY, EMPTY_SET) or right in (UNCERTAINTY, EMPTY_SET):
        return None
    if left == right:
        return left
    try:
        target = hierarchy.lowest_common_ancestor((left, right))
    except (KeyError, ValueError):
        return None
    # If the engine attaches domain roots under a synthetic "Uncertainty" root,
    # treat that as having no domain-specific common ancestor (\rho(a,b) = \bot).
    if target in (None, EMPTY_SET, UNCERTAINTY):
        return None
    return target


def _conjunctive_target(
    left: str,
    right: str,
    hierarchy: DSMassEngine,
    *,
    use_hcd: bool,
) -> str | None:
    """Resolve conjunctive intersection with UNCERTAINTY as neutral identity."""
    if left == EMPTY_SET or right == EMPTY_SET:
        return None
    if left == UNCERTAINTY:
        return right
    if right == UNCERTAINTY:
        return left
    if use_hcd:
        return _safe_hcd(left, right, hierarchy)
    return left if left == right else None


def _lca_target(
    left: str,
    right: str,
    hierarchy: DSMassEngine,
) -> str | None:
    """Resolve taxonomy LCA mapping rho(a, b) with UNCERTAINTY as neutral identity."""
    if left == EMPTY_SET or right == EMPTY_SET:
        return None
    if left == UNCERTAINTY:
        return right
    if right == UNCERTAINTY:
        return left
    return _safe_lca(left, right, hierarchy)


def _normalised_combine(
    left: Mapping[str, float],
    right: Mapping[str, float],
    hierarchy: DSMassEngine,
    *,
    mode: str,
) -> CombinationOutcome:
    """Conflict-normalised combination supporting flat, HCD, or LCA mappings."""
    norm_left = _normalise(left)
    norm_right = _normalise(right)

    combined: defaultdict[str, float] = defaultdict(float)
    conflict = 0.0
    for left_node, left_mass in _positive_items(norm_left):
        for right_node, right_mass in _positive_items(norm_right):
            product = left_mass * right_mass
            if mode == "lca":
                target = _lca_target(left_node, right_node, hierarchy)
            elif mode == "hcd":
                target = _conjunctive_target(
                    left_node, right_node, hierarchy, use_hcd=True
                )
            elif mode == "flat":
                target = _conjunctive_target(
                    left_node, right_node, hierarchy, use_hcd=False
                )
            else:
                raise ValueError(f"Unsupported combination mode: {mode!r}")

            if target is None:
                conflict += product
            else:
                combined[target] += product

    conflict = min(max(conflict, 0.0), 1.0)
    if conflict >= 1.0 - _EPSILON or sum(combined.values()) <= _EPSILON:
        # Retain previous state under total conflict (matching Sec. 3 & Alg. 1).
        return CombinationOutcome(
            mass=dict(norm_left),
            conflict=conflict,
            total_conflict=True,
        )
    scale = 1.0 / (1.0 - conflict)
    mass = {node: value * scale for node, value in combined.items()}
    return CombinationOutcome(mass=_normalise(mass), conflict=conflict)


class LCACombiner(MassCombiner):
    """Conflict-normalised LCA pooling (BGC-Agent Eqs. 5-7)."""

    name = "lca"

    def combine(self, left, right, hierarchy):
        return _normalised_combine(left, right, hierarchy, mode="lca")


class HierarchicalDempsterCombiner(MassCombiner):
    """Conflict-normalised hierarchical Dempster rule via subtree intersection (HCD)."""

    name = "hier_dempster"

    def combine(self, left, right, hierarchy):
        return _normalised_combine(left, right, hierarchy, mode="hcd")


class DempsterCombiner(MassCombiner):
    """Conflict-normalised flat Dempster rule over singletons (Bayesian PoE on leaves)."""

    name = "flat_dempster"

    def combine(self, left, right, hierarchy):
        return _normalised_combine(left, right, hierarchy, mode="flat")


class HCDCombiner(MassCombiner):
    """Backward-compatible adapter to DSMassFunction's native combiner."""

    name = "hcd"

    def combine(self, left, right, hierarchy):
        mass, conflict, total_conflict = (
            hierarchy.combine_mass_functions_with_diagnostics(left, right)
        )
        return CombinationOutcome(mass, conflict, total_conflict)


class DiscountedDempsterCombiner(MassCombiner):
    """Shafer (1976) reliability-discounted hierarchical Dempster combination."""

    name = "discounted_dempster"

    def __init__(self, discount: float = 0.20) -> None:
        if not 0.0 <= discount < 1.0:
            raise ValueError(f"discount must lie in [0, 1), got {discount}")
        self.discount = float(discount)

    def combine(self, left, right, hierarchy):
        norm_right = _normalise(right)
        alpha = self.discount
        discounted_right: defaultdict[str, float] = defaultdict(float)
        for node, value in norm_right.items():
            discounted_right[node] += (1.0 - alpha) * value
        discounted_right[UNCERTAINTY] += alpha
        return _normalised_combine(left, discounted_right, hierarchy, mode="hcd")


class YagerCombiner(MassCombiner):
    """Yager (1987) rule transferring conjunctive conflict to global UNCERTAINTY."""

    name = "yager"

    def combine(self, left, right, hierarchy):
        norm_left = _normalise(left)
        norm_right = _normalise(right)
        combined: defaultdict[str, float] = defaultdict(float)
        conflict = 0.0
        for left_node, left_mass in _positive_items(norm_left):
            for right_node, right_mass in _positive_items(norm_right):
                product = left_mass * right_mass
                target = _conjunctive_target(
                    left_node,
                    right_node,
                    hierarchy,
                    use_hcd=True,
                )
                if target is None:
                    conflict += product
                else:
                    combined[target] += product
        combined[UNCERTAINTY] += conflict
        return CombinationOutcome(_normalise(combined), min(conflict, 1.0))


class DuboisPradeCombiner(MassCombiner):
    """Dubois & Prade (1988) adaptive rule transferring local conflict to LCA (or UNCERTAINTY)."""

    name = "dubois_prade"

    def combine(self, left, right, hierarchy):
        norm_left = _normalise(left)
        norm_right = _normalise(right)
        combined: defaultdict[str, float] = defaultdict(float)
        conflict = 0.0
        for left_node, left_mass in _positive_items(norm_left):
            for right_node, right_mass in _positive_items(norm_right):
                product = left_mass * right_mass
                target = _conjunctive_target(
                    left_node,
                    right_node,
                    hierarchy,
                    use_hcd=True,
                )
                if target is None:
                    conflict += product
                    target = _safe_lca(left_node, right_node, hierarchy) or UNCERTAINTY
                combined[target] += product
        return CombinationOutcome(_normalise(combined), min(conflict, 1.0))


class PCR5Combiner(MassCombiner):
    """Smarandache & Dezert (2006) PCR5 proportional conflict redistribution."""

    name = "pcr5"

    def combine(self, left, right, hierarchy):
        norm_left = _normalise(left)
        norm_right = _normalise(right)
        combined: defaultdict[str, float] = defaultdict(float)
        conflict = 0.0
        for left_node, left_mass in _positive_items(norm_left):
            for right_node, right_mass in _positive_items(norm_right):
                product = left_mass * right_mass
                target = _conjunctive_target(
                    left_node,
                    right_node,
                    hierarchy,
                    use_hcd=True,
                )
                if target is not None:
                    combined[target] += product
                else:
                    conflict += product
                    denom = left_mass + right_mass
                    if denom > _EPSILON:
                        combined[left_node] += product * (left_mass / denom)
                        combined[right_node] += product * (right_mass / denom)
                    else:
                        combined[UNCERTAINTY] += product
        return CombinationOutcome(_normalise(combined), min(conflict, 1.0))


class MurphyCombiner(MassCombiner):
    """Murphy (2000) averaging followed by conjunctive hierarchical Dempster sharpening."""

    name = "murphy"

    def combine(self, left, right, hierarchy):
        norm_left = _normalise(left)
        norm_right = _normalise(right)
        nodes = set(norm_left).union(norm_right)
        averaged = {
            node: 0.5 * (norm_left.get(node, 0.0) + norm_right.get(node, 0.0))
            for node in nodes
        }
        averaged = _normalise(averaged)
        return _normalised_combine(averaged, averaged, hierarchy, mode="hcd")


class LinearPoolCombiner(MassCombiner):
    """Equal-weight Linear Opinion Pool (arithmetic probability/mass average)."""

    name = "linear_pool"

    def combine(self, left, right, hierarchy):
        del hierarchy
        norm_left = _normalise(left)
        norm_right = _normalise(right)
        nodes = set(norm_left).union(norm_right)
        averaged = {
            node: 0.5 * (norm_left.get(node, 0.0) + norm_right.get(node, 0.0))
            for node in nodes
        }
        return CombinationOutcome(_normalise(averaged), conflict=0.0)


class ReplaceReplyCombiner(MassCombiner):
    """Memoryless control that discards prior evidence and keeps only reply evidence."""

    name = "replace_reply"

    def combine(self, left, right, hierarchy):
        del left, hierarchy
        return CombinationOutcome(_normalise(right), conflict=0.0)


class SmetsCombiner(MassCombiner):
    """Unnormalised conjunctive rule retaining mass on the empty set."""

    name = "smets"

    def combine(self, left, right, hierarchy):
        combined: defaultdict[str, float] = defaultdict(float)
        conflict = 0.0
        left_items = (
            (node, float(value)) for node, value in left.items() if float(value) > 0.0
        )
        right_items = tuple(
            (node, float(value)) for node, value in right.items() if float(value) > 0.0
        )
        for left_node, left_mass in left_items:
            for right_node, right_mass in right_items:
                product = left_mass * right_mass
                # Preserve the existing Smets control, including empty-set mass.
                if left_node == UNCERTAINTY:
                    target = right_node
                elif right_node == UNCERTAINTY:
                    target = left_node
                elif left_node == EMPTY_SET or right_node == EMPTY_SET:
                    target = None
                else:
                    target = hierarchy.highest_common_descendant(left_node, right_node)
                if target is None:
                    conflict += product
                    combined[EMPTY_SET] += product
                else:
                    combined[target] += product
        return CombinationOutcome(dict(combined), conflict)


class NoUpdateCombiner(MassCombiner):
    """Control that ignores reply evidence and preserves prior evidence."""

    name = "no_update"

    def combine(self, left, right, hierarchy):
        del right, hierarchy
        # The legacy control normalizes all positive entries, including empty set.
        positive = {
            node: float(value) for node, value in left.items() if float(value) > 0.0
        }
        total = sum(positive.values())
        mass = (
            {node: value / total for node, value in positive.items()}
            if total > _EPSILON
            else {UNCERTAINTY: 1.0}
        )
        return CombinationOutcome(mass, conflict=0.0)


COMBINATION_RULES: dict[str, type[MassCombiner]] = {
    rule.name: rule
    for rule in (
        DempsterCombiner,
        DiscountedDempsterCombiner,
        DuboisPradeCombiner,
        HCDCombiner,
        HierarchicalDempsterCombiner,
        LCACombiner,
        LinearPoolCombiner,
        MurphyCombiner,
        NoUpdateCombiner,
        PCR5Combiner,
        ReplaceReplyCombiner,
        SmetsCombiner,
        YagerCombiner,
    )
}


def create_combiner(name: str) -> MassCombiner:
    """Construct a registered combination strategy by stable identifier."""
    try:
        return COMBINATION_RULES[name]()
    except KeyError as exc:
        raise ValueError(
            f"Unknown combination rule {name!r}; choose from "
            f"{sorted(COMBINATION_RULES)}"
        ) from exc
