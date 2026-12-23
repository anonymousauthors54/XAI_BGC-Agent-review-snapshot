"""Dempster-Shafer mass function for hierarchical intent disambiguation."""

import logging
import random
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

if TYPE_CHECKING:
    from .classifier import IntentClassifier

logger = logging.getLogger(__name__)


# Import BeliefTracker at runtime to avoid circular import issues
def _get_belief_tracker():
    """Import BeliefTracker at runtime."""
    try:
        from src.utils.explainability import BeliefTracker

        return BeliefTracker
    except ImportError:
        # Fallback - return a mock class if import fails
        logger.warning("BeliefTracker import failed, using mock")

        class MockBeliefTracker:
            def record_belief(self, *args, **kwargs):
                pass

            def get_history(self):
                return []

            def get_final_belief(self):
                return {}

        return MockBeliefTracker


class DSMassFunction:
    """Dempster-Shafer Theory implementation for hierarchical reasoning."""

    def __init__(
        self,
        intent_embeddings: dict[str, np.ndarray],
        hierarchy: dict[str, list[str]],
        classifier: Optional["IntentClassifier"],
        custom_thresholds: dict[str, float] | None = None,
        customer_agent_callback: Callable | None = None,
        enable_belief_tracking: bool = True,
        embedder: object | None = None,
        combination_strategy: object | None = None,
        topology_semantics: str = "current",
        option_order: str = "deterministic",
        option_seed: int = 42,
    ):
        """Initialize DS Mass Function.

        Args:
            intent_embeddings: Dictionary of intent embeddings
            hierarchy: Hierarchical structure of intents
            classifier: Trained intent classifier, or ``None`` for topology-only use
            custom_thresholds: Optional custom confidence thresholds per intent
            customer_agent_callback: Optional function to simulate user responses
            enable_belief_tracking: Whether to enable belief progression tracking
            embedder: Optional pre-built SentenceEmbedder to reuse (avoids duplicate model load)
            combination_strategy: Optional evidence-combination strategy. When
                omitted, the established HCD implementation remains the default.
        """
        self.intent_embeddings = intent_embeddings
        # Reuse caller-supplied embedder if provided; otherwise create a fresh one.
        # Import lazily so topology/audit tests do not require the transformer stack.
        if embedder is None and classifier is not None:
            from .embeddings import SentenceEmbedder

            embedder = SentenceEmbedder()
        self.embedder = embedder
        self.hierarchy = hierarchy
        self.custom_thresholds = custom_thresholds or {}
        self.conversation_history = []
        self.user_response = None
        self.classifier = classifier
        self.customer_agent_callback = customer_agent_callback
        self.combination_strategy = combination_strategy
        if topology_semantics not in {"current", "bgc_agent"}:
            raise ValueError("topology_semantics must be 'current' or 'bgc_agent'")
        if option_order not in {"deterministic", "seeded_random"}:
            raise ValueError("option_order must be 'deterministic' or 'seeded_random'")
        self.topology_semantics = topology_semantics
        self.option_order = option_order
        self._option_rng = random.Random(option_seed)
        self.last_combination_conflict = 0.0
        self.last_combination_total_conflict = False

        # HCD pooling asks topology questions for every mass pair. Cache the : CASE 2 scenario where |C_ti| > 1
        # immutable hierarchy indexes once instead of rescanning on each turn.
        self._parents = self._build_parent_index()
        self._node_depths = self._build_depth_index()
        self._ancestors = {
            node: self._compute_ancestors(node) for node in self.hierarchy
        }
        self._descendants = {
            node: self._compute_descendants(node) for node in self.hierarchy
        }
        self._hcd_cache: dict[tuple[str, str], str | None] = {}

        # Belief tracking for explainability
        self.enable_belief_tracking = enable_belief_tracking
        if enable_belief_tracking:
            BeliefTrackerClass = _get_belief_tracker()
            self.belief_tracker = BeliefTrackerClass()
        else:
            self.belief_tracker = None

    @classmethod
    def for_hierarchy(cls, hierarchy: dict[str, list[str]]) -> "DSMassFunction":
        """Build the canonical topology engine without loading a classifier."""
        return cls(
            intent_embeddings={node: np.empty(0) for node in hierarchy},
            hierarchy=hierarchy,
            classifier=None,
            enable_belief_tracking=False,
            embedder=None,
        )

    @property
    def children(self) -> dict[str, list[str]]:
        """Expose the established hierarchy mapping to strategy adapters."""
        return self.hierarchy

    @property
    def parents(self) -> dict[str, str]:
        """Return the cached child-to-parent index."""
        return self._parents

    @property
    def depths(self) -> dict[str, int]:
        """Return cached root-based node depths."""
        return self._node_depths

    @property
    def leaves(self) -> tuple[str, ...]:
        """Return leaf nodes in the hierarchy's established insertion order."""
        return tuple(node for node in self.hierarchy if self.is_leaf(node))

    @property
    def roots(self) -> tuple[str, ...]:
        """Return forest roots in the hierarchy's established insertion order."""
        return tuple(node for node in self.hierarchy if node not in self._parents)

    def ancestors(self, node: str) -> frozenset[str]:
        """Return ``node`` and its cached ancestors."""
        if node not in self.hierarchy:
            raise KeyError(f"Unknown hierarchy node: {node!r}")
        return self._ancestors[node]

    def descendants(self, node: str) -> frozenset[str]:
        """Return ``node`` and its cached descendants."""
        if node not in self.hierarchy:
            raise KeyError(f"Unknown hierarchy node: {node!r}")
        return self._descendants[node]

    def leaf_descendants(self, node: str) -> tuple[str, ...]:
        """Return leaf hypotheses below ``node``."""
        return tuple(leaf for leaf in self.leaves if leaf in self.descendants(node))

    def lowest_common_ancestor(self, nodes) -> str | None:
        """Strategy-compatible alias for the established LCA method."""
        return self.find_lowest_common_ancestor(list(nodes))

    def highest_common_descendant(self, node1: str, node2: str) -> str | None:
        """Strategy-compatible alias for the established HCD method."""
        return self.find_highest_common_descendant(node1, node2)

    def _build_parent_index(self) -> dict[str, str]:
        parents: dict[str, str] = {}
        for parent, children in self.hierarchy.items():
            for child in children:
                existing = parents.get(child)
                if existing is not None and existing != parent:
                    raise ValueError(
                        f"Hierarchy node {child!r} has multiple parents: "
                        f"{existing!r} and {parent!r}"
                    )
                parents[child] = parent
        return parents

    def _build_depth_index(self) -> dict[str, int]:
        depths: dict[str, int] = {}

        def depth(node: str, trail: frozenset[str] = frozenset()) -> int:
            if node in depths:
                return depths[node]
            if node in trail:
                raise ValueError(f"Hierarchy contains a cycle through {node!r}")
            parent = self._parents.get(node)
            value = 0 if parent is None else depth(parent, trail | {node}) + 1
            depths[node] = value
            return value

        for node in self.hierarchy:
            depth(node)
        return depths

    def _compute_ancestors(self, node: str) -> frozenset[str]:
        ancestors = {node}
        current = node
        while current in self._parents:
            current = self._parents[current]
            ancestors.add(current)
        return frozenset(ancestors)

    def _compute_descendants(self, node: str) -> frozenset[str]:
        descendants = set()
        stack = [node]
        while stack:
            current = stack.pop()
            if current in descendants:
                continue
            descendants.add(current)
            stack.extend(self.hierarchy.get(current, []))
        return frozenset(descendants)

    def is_leaf(self, intent: str) -> bool:
        """Check if a node is a leaf in the hierarchy.

        Args:
            intent: Intent name

        Returns:
            True if leaf node, False otherwise
        """
        return len(self.hierarchy.get(intent, [])) == 0

    def get_threshold(self, intent: str) -> float:
        """Get threshold based on the level of the intent.

        Args:
            intent: Intent name

        Returns:
            Threshold value
        """
        if self.is_leaf(intent):
            return 0.1
        elif intent in self.hierarchy:
            return 0.2
        else:
            return 0.3

    def get_confidence_threshold(self, intent: str) -> float:
        """Get confidence threshold for an intent.

        Args:
            intent: Intent name

        Returns:
            Confidence threshold
        """
        # If custom thresholds are provided, use them
        if self.custom_thresholds and intent in self.custom_thresholds:
            return self.custom_thresholds[intent]

        # If NO custom thresholds at all (None or empty dict),
        # return 0.0 to skip clarifications (baseline evaluation)
        if not self.custom_thresholds:
            return 0.0

        # Otherwise use defaults
        if self.is_leaf(intent):
            return 0.3
        elif intent in self.hierarchy:
            return 0.5
        else:
            return 0.7

    def get_node_depth(self, node: str) -> int:
        """Compute the depth of a node in the hierarchy.

        Args:
            node: Node name

        Returns:
            Depth of the node
        """
        return self._node_depths.get(node, 0)

    def _compatibility_depth(self, node: str) -> int:
        """Return the predecessor's first-child depth for compatibility mode."""
        depth = 0
        current = node
        while self.hierarchy.get(current):
            depth += 1
            current = self.hierarchy[current][0]
        return depth

    def find_lowest_common_ancestor(self, nodes: list[str]) -> str | None:
        """Find the lowest common ancestor (LCA) of given nodes.

        Args:
            nodes: List of node names

        Returns:
            LCA node name or None
        """
        if not nodes:
            return None

        ancestors = [self._ancestors.get(node, frozenset({node})) for node in nodes]

        common_ancestors = set(ancestors[0]).intersection(*ancestors[1:])
        if not common_ancestors:
            return None
        if self.topology_semantics == "bgc_agent":
            return min(
                common_ancestors,
                key=lambda node: (self._compatibility_depth(node), node),
            )
        return max(common_ancestors, key=lambda node: (self.get_node_depth(node), node))

    def compute_mass_function(self, user_query: str) -> dict[str, float]:
        """Compute normalized Dempster-Shafer mass function.

        Args:
            user_query: User query text

        Returns:
            Dictionary mapping intents to mass values
        """
        if self.classifier is None or self.embedder is None:
            raise RuntimeError(
                "compute_mass_function requires a classifier and embedder"
            )
        self.conversation_history.append(f"User: {user_query}")
        # NOTE: No prefix used here for consistency with training.
        # Old notebook had bug: trained WITHOUT prefix, inferred WITH prefix.
        # This implementation is consistent: no prefix in both training and inference.
        query_embedding = self.embedder.get_embedding(user_query)
        probs = self.classifier.predict_proba(query_embedding.reshape(1, -1))[0]

        return self.mass_from_probabilities(probs)

    def mass_from_probabilities(self, probabilities) -> dict[str, float]:
        """Build the established named-node mass from classifier scores."""
        if self.classifier is None:
            raise RuntimeError("mass_from_probabilities requires a classifier")
        probs = np.asarray(probabilities, dtype=float)

        mass_function = {intent: 0.0 for intent in self.intent_embeddings}

        for intent_name, prob in zip(self.classifier.get_classes(), probs):
            if intent_name in mass_function:
                mass_function[intent_name] = prob

        total_mass = sum(mass_function.values())
        if total_mass > 0:
            mass_function = {
                intent: mass / total_mass for intent, mass in mass_function.items()
            }
        else:
            mass_function = {intent: 0.0 for intent in self.intent_embeddings}
            mass_function["Uncertainty"] = 1.0
        return mass_function

    def compute_belief(self, mass_function: dict[str, float]) -> dict[str, float]:
        """Compute belief values for all intents bottom-up.

        Args:
            mass_function: Mass function dictionary

        Returns:
            Dictionary of belief values
        """
        belief = {}

        def compute_node_belief(intent: str) -> float:
            if intent in belief:
                return belief[intent]

            node_belief = mass_function.get(intent, 0)
            children = self.hierarchy.get(intent, [])

            for child in children:
                node_belief += compute_node_belief(child)

            belief[intent] = node_belief
            return node_belief

        for intent in self.hierarchy:
            compute_node_belief(intent)

        return belief

    def combine_mass_functions(
        self, mass1: dict[str, float], mass2: dict[str, float]
    ) -> dict[str, float]:
        """Combine two mass functions using Dempster's rule.

        Args:
            mass1: First mass function
            mass2: Second mass function

        Returns:
            Combined mass function
        """
        combined_mass, conflict, total_conflict = (
            self.combine_mass_functions_with_diagnostics(mass1, mass2)
        )
        self.last_combination_conflict = conflict
        self.last_combination_total_conflict = total_conflict
        return combined_mass

    def combine_mass_functions_with_diagnostics(
        self,
        mass1: dict[str, float],
        mass2: dict[str, float],
        *,
        strategy: Any | None = None,
    ) -> tuple[dict[str, float], float, bool]:
        """Combine evidence through this canonical engine with diagnostics.

        With no strategy, this executes the established compatibility HCD
        algorithm. Alternative strategies are injected explicitly and may use the
        engine's tested hierarchy operations without reimplementing them.
        """
        selected = strategy if strategy is not None else self.combination_strategy
        if selected is not None:
            outcome = selected.combine(mass1, mass2, self)
            combined = dict(outcome.mass)
            conflict = float(outcome.conflict)
            total_conflict = bool(outcome.total_conflict)
            self.last_combination_conflict = conflict
            self.last_combination_total_conflict = total_conflict
            return combined, conflict, total_conflict

        combined_mass = {}
        conflict = 0

        for a, mass_a in mass1.items():
            if mass_a == 0:
                continue
            for b, mass_b in mass2.items():
                if mass_b == 0:
                    continue
                hcd = self.find_highest_common_descendant(a, b)
                intersection = hcd if hcd else "Uncertainty"
                contribution = mass_a * mass_b

                if intersection == "Uncertainty":
                    conflict += contribution
                else:
                    combined_mass[intersection] = (
                        combined_mass.get(intersection, 0) + contribution
                    )
        if conflict < 1:
            for key in combined_mass:
                combined_mass[key] /= 1 - conflict

        return combined_mass, float(conflict), bool(conflict >= 1.0)

    def find_highest_common_descendant(self, node1: str, node2: str) -> str | None:
        """Find the highest common descendant (HCD) of two nodes.

        Args:
            node1: First node name
            node2: Second node name

        Returns:
            HCD node name or None
        """
        cache_key = (node1, node2) if node1 <= node2 else (node2, node1)
        if cache_key in self._hcd_cache:
            return self._hcd_cache[cache_key]

        descendants1 = self._descendants.get(node1, frozenset({node1}))
        descendants2 = self._descendants.get(node2, frozenset({node2}))
        common_descendants = descendants1.intersection(descendants2)

        if not common_descendants:
            result = None
        else:
            if self.topology_semantics == "bgc_agent":
                result = max(
                    common_descendants,
                    key=lambda node: (self._compatibility_depth(node), node),
                )
            else:
                result = min(
                    common_descendants,
                    key=lambda node: (self.get_node_depth(node), node),
                )
        self._hcd_cache[cache_key] = result
        return result

    def get_all_descendants(self, node: str) -> set:
        """Get all descendants of a node in the hierarchy.

        Args:
            node: Node name

        Returns:
            Set of descendant node names
        """
        return set(self._descendants.get(node, frozenset({node})))

    def evaluate_hierarchy(
        self, nodes: list[str], mass_function: dict[str, float]
    ) -> tuple[list[tuple[str, float]], dict[str, float]]:
        """Return confident nodes and belief values.

        Args:
            nodes: List of nodes to evaluate
            mass_function: Current mass function

        Returns:
            Tuple of (confident_nodes, belief_values)
        """
        belief = self.compute_belief(mass_function)
        confident_nodes = []

        for intent in nodes:
            intent_belief = belief.get(intent, 0)
            threshold = self.get_confidence_threshold(intent)
            if intent_belief >= threshold:
                confident_nodes.append((intent, intent_belief))

        return confident_nodes, belief

    def evaluate_decision_cases(
        self,
        mass_function: dict[str, float],
        *,
        include_internal_thresholds: bool,
    ) -> tuple[
        list[tuple[str, float]],
        list[tuple[str, float]],
        dict[str, float],
    ]:
        """Evaluate the mutually exclusive leaf and parent decision cases.

        Leaves always have priority. Internal-node thresholds are considered
        only when no leaf is confident. A node covering the complete leaf
        universe and one-child nodes cannot scope a useful Case 2 clarification
        and are therefore excluded. Forest-root categories covering proper
        subsets remain eligible.
        """
        leaf_nodes = [node for node in self.hierarchy if self.is_leaf(node)]
        confident_leaves, belief = self.evaluate_hierarchy(
            leaf_nodes,
            mass_function,
        )
        confident_parents: list[tuple[str, float]] = []
        if include_internal_thresholds and not confident_leaves:
            all_leaves = set(self.leaves)
            eligible_parents = [
                node
                for node, children in self.hierarchy.items()
                if not self.is_leaf(node)
                and len(children) >= 2
                and set(self.leaf_descendants(node)) != all_leaves
            ]
            confident_parents = [
                (node, belief.get(node, 0.0))
                for node in eligible_parents
                if belief.get(node, 0.0) >= self.get_confidence_threshold(node)
            ]
        return confident_leaves, confident_parents, belief

    def select_most_specific_parent(
        self,
        confident_parents: list[tuple[str, float]],
    ) -> tuple[str, float] | None:
        """Select the deepest confident parent with deterministic tie-breaking."""
        if not confident_parents:
            return None
        return min(
            confident_parents,
            key=lambda item: (-self.get_node_depth(item[0]), -item[1], item[0]),
        )

    def ask_clarification(
        self,
        parent_nodes: list[tuple[str, float]],
        belief: dict[str, float],
        *,
        max_options: int = 3,
    ) -> list[tuple[str, list[str]]]:
        """Generate clarification queries for ambiguous parent nodes.

        Args:
            parent_nodes: List of (parent, belief) tuples
            belief: Current belief values

        Returns:
            List of (parent, children) tuples for clarification
        """
        if max_options < 1:
            raise ValueError("max_options must be at least 1")
        clarification_queries = []

        for parent, _ in parent_nodes:
            children = self.hierarchy.get(parent, [])
            if len(children) <= max_options:
                options = list(children)
            else:
                children_with_belief = [
                    (child, belief.get(child, 0)) for child in children
                ]
                if self.topology_semantics == "bgc_agent":
                    # The predecessor's stable reverse sort preserves the
                    # hierarchy child order when beliefs tie.
                    children_with_belief.sort(key=lambda x: x[1], reverse=True)
                else:
                    children_with_belief.sort(key=lambda x: (-x[1], x[0]))
                options = [child for child, _ in children_with_belief[:max_options]]
            if self.option_order == "seeded_random":
                self._option_rng.shuffle(options)
            clarification_queries.append((parent, options))

        return clarification_queries

    def evaluate_with_clarifications(
        self,
        initial_mass: dict[str, float],
        depth: int = 0,
        maximum_depth: int = 5,
        include_internal_thresholds: bool = False,
    ) -> tuple[str, float] | None:
        """Evaluate recursively with clarification queries until a confident leaf is found.

        IMPORTANT: Stops immediately when ONE confident leaf node is found.
        Does NOT continue asking clarifications after finding a single confident answer.
        """
        if depth >= maximum_depth:
            return None

        def evaluate_from_leaves(
            current_mass: dict[str, float], depth: int = 0, maximum_depth: int = 5
        ) -> tuple[str, float] | None:
            if depth >= maximum_depth:
                return None

            confident_leaf_nodes, confident_non_leaf_nodes, belief = (
                self.evaluate_decision_cases(
                    current_mass,
                    include_internal_thresholds=include_internal_thresholds,
                )
            )
            confident_nodes = confident_leaf_nodes or confident_non_leaf_nodes

            # Record belief state for this turn (enables visualisation / explainability)
            if self.belief_tracker is not None:
                turn_label = "Initial" if depth == 0 else f"Turn {depth}"
                self.belief_tracker.record_belief(belief, turn_label)

            if confident_nodes:
                # --- CASE 1: Confident leaf nodes ---
                if len(confident_leaf_nodes) == 1:
                    logger.info(
                        f"Single confident leaf node found: {confident_leaf_nodes[0][0]}"
                    )
                    # CRITICAL: Return immediately - do NOT ask clarifications for a single confident answer
                    return confident_leaf_nodes[0]

                if len(confident_leaf_nodes) > 1:
                    lca = self.find_lowest_common_ancestor(
                        [i for i, _ in confident_leaf_nodes]
                    )
                    if lca:
                        logger.info(f"Multiple confident leaf nodes found. LCA: {lca}")
                        clarification_queries = self.ask_clarification(
                            [(lca, belief.get(lca, 0))], belief
                        )
                        for parent, children in clarification_queries:
                            chatbot_question = (
                                f"It seems like you're looking for something related to {parent}. "
                                f"Could you clarify which specific thing you're interested in? "
                                f"Here are a few suggestions: ({children})"
                            )
                            self.conversation_history.append(
                                f"Chatbot: {chatbot_question}"
                            )
                            if self.customer_agent_callback:
                                self.user_response = self.customer_agent_callback(
                                    "\n".join(self.conversation_history),
                                    chatbot_question,
                                )
                            else:
                                self.user_response = input("User: ")
                            user_mass = self.compute_mass_function(self.user_response)
                            current_mass = self.combine_mass_functions(
                                current_mass, user_mass
                            )
                        return evaluate_from_leaves(
                            current_mass, depth + 1, maximum_depth
                        )
                    else:
                        top_nodes = sorted(
                            confident_leaf_nodes, key=lambda x: x[1], reverse=True
                        )[:3]
                        options = [i for i, _ in top_nodes]
                        chatbot_question = (
                            f"There are a few things that might match: ({options}). "
                            f"Could you clarify a bit more?"
                        )
                        self.conversation_history.append(f"Chatbot: {chatbot_question}")
                        if self.customer_agent_callback:
                            self.user_response = self.customer_agent_callback(
                                "\n".join(self.conversation_history), chatbot_question
                            )
                        else:
                            self.user_response = input("User: ")
                        user_mass = self.compute_mass_function(self.user_response)
                        current_mass = self.combine_mass_functions(
                            current_mass, user_mass
                        )

                # --- CASE 2: No confident leaf nodes, handle non-leaf nodes ---
                else:
                    if confident_non_leaf_nodes:
                        logger.info("confident non-leaf")
                        selected_parent = self.select_most_specific_parent(
                            confident_non_leaf_nodes
                        )
                        if selected_parent:
                            parent, parent_belief = selected_parent
                            clarification_queries = self.ask_clarification(
                                [(parent, parent_belief)], belief
                            )
                            for parent, children in clarification_queries:
                                chatbot_question = (
                                    f"It seems like you're looking for something related to {parent}. "
                                    f"Could you clarify which specific thing you're interested in? "
                                    f"Here are a few suggestions: ({children})"
                                )
                                self.conversation_history.append(
                                    f"Chatbot: {chatbot_question}"
                                )
                                if self.customer_agent_callback:
                                    self.user_response = self.customer_agent_callback(
                                        "\n".join(self.conversation_history),
                                        chatbot_question,
                                    )
                                else:
                                    self.user_response = input("User: ")
                                user_mass = self.compute_mass_function(
                                    self.user_response
                                )
                                current_mass = self.combine_mass_functions(
                                    current_mass, user_mass
                                )
                            return evaluate_from_leaves(
                                current_mass, depth + 1, maximum_depth
                            )

            else:
                # --- CASE 3: No confident nodes ---
                if depth >= maximum_depth - 1:
                    # Max depth reached - return None to signal no confident answer found
                    logger.info(
                        f"Max depth ({maximum_depth}) reached without finding confident answer"
                    )
                    return None

                chatbot_question = (
                    "I'm not entirely sure what you're asking. "
                    "Could you rephrase your question a bit?"
                )
                self.conversation_history.append(f"Chatbot: {chatbot_question}")
                if self.customer_agent_callback:
                    self.user_response = self.customer_agent_callback(
                        "\n".join(self.conversation_history), chatbot_question
                    )
                else:
                    self.user_response = input("User: ")
                user_mass = self.compute_mass_function(self.user_response)
                current_mass = self.combine_mass_functions(current_mass, user_mass)

            # Recurse with incremented depth
            return evaluate_from_leaves(current_mass, depth + 1, maximum_depth)

        # Start evaluation
        return evaluate_from_leaves(
            initial_mass, depth=depth, maximum_depth=maximum_depth
        )

    def clear_belief_history(self):
        """Clear the belief tracking history."""
        if self.belief_tracker is not None:
            self.belief_tracker.clear_history()

    def get_belief_tracker(self) -> object | None:
        """
        Get the belief tracker instance.

        Returns:
            BeliefTracker instance if tracking is enabled, None otherwise
        """
        return self.belief_tracker

    def get_current_belief(self) -> dict[str, float] | None:
        """Get the current/final belief state.

        Returns:
            Current belief dictionary, or None if not available
        """
        if self.belief_tracker is not None:
            return self.belief_tracker.get_latest_belief()
        return None

    def save_belief_log(self, filepath: str):
        """
        Save belief progression history to JSON file.

        Args:
            filepath: Path to save the belief log
        """
        if self.belief_tracker is not None:
            self.belief_tracker.save_to_json(filepath)
        else:
            logger.warning("Belief tracking is not enabled")

    def get_clarification_step(
        self, mass_function: dict[str, float]
    ) -> tuple[str | None, list[str], str | None, float]:
        """Single non-blocking step that exactly mirrors the leaf-only regression logic.

        The leaf-only path evaluates ONLY leaf nodes, so:
          Case 1 — confident leaf nodes exist:
            - Single → return prediction immediately
            - Multiple → find LCA → return clarification question
          Case 3 — no confident leaf nodes → return rephrase request

        Returns:
            (None, [], intent, confidence)       — single confident leaf: predict now
            (question, options_list, None, 0.0)  — ask this clarification question
        """
        belief = self.compute_belief(mass_function)
        leaf_nodes = [intent for intent in self.hierarchy if self.is_leaf(intent)]
        confident_nodes, _ = self.evaluate_hierarchy(leaf_nodes, mass_function)

        if confident_nodes:
            # --- CASE 1: Confident leaf nodes ---
            confident_leaf_nodes = [n for n in confident_nodes if self.is_leaf(n[0])]

            if len(confident_leaf_nodes) == 1:
                intent, confidence = confident_leaf_nodes[0]
                logger.info(
                    f"get_clarification_step: single confident leaf {intent} ({confidence:.3f})"
                )
                return None, [], intent, confidence

            if len(confident_leaf_nodes) > 1:
                lca = self.find_lowest_common_ancestor(
                    [i for i, _ in confident_leaf_nodes]
                )
                if lca:
                    logger.info(
                        f"get_clarification_step: {len(confident_leaf_nodes)} confident leaves, LCA={lca}"
                    )
                    clarification_queries = self.ask_clarification(
                        [(lca, belief.get(lca, 0))], belief
                    )
                    for parent, children in clarification_queries:
                        return (
                            (
                                f"It seems like you're looking for something related to {parent}. "
                                f"Could you clarify which specific thing you're interested in?"
                            ),
                            children,
                            None,
                            0.0,
                        )
                else:
                    top_nodes = sorted(
                        confident_leaf_nodes, key=lambda x: x[1], reverse=True
                    )[:3]
                    options = [i for i, _ in top_nodes]
                    return (
                        (
                            "There are a few things that might match. "
                            "Could you clarify a bit more?"
                        ),
                        options,
                        None,
                        0.0,
                    )

        else:
            # --- CASE 3: No confident leaf nodes → ask to rephrase ---
            logger.info(
                "get_clarification_step: no confident nodes, asking to rephrase"
            )
            return (
                (
                    "I'm not entirely sure what you're asking. "
                    "Could you rephrase your question a bit?"
                ),
                [],
                None,
                0.0,
            )

        # Fallback (should not be reached in normal operation)
        return (
            (
                "I'm not entirely sure what you're asking. "
                "Could you rephrase your question a bit?"
            ),
            [],
            None,
            0.0,
        )

    def should_ask_clarification(self, mass_function: dict[str, float]) -> bool:
        """
        Determine if clarification is needed based on current mass function.

        Args:
            mass_function: Current mass function

        Returns:
            True if clarification is needed, False otherwise
        """
        # Compute belief values
        belief = self.compute_belief(mass_function)

        # Check if any intent meets confidence threshold
        leaf_nodes = [intent for intent in self.hierarchy if self.is_leaf(intent)]
        for intent in leaf_nodes:
            intent_belief = belief.get(intent, 0)
            threshold = self.get_confidence_threshold(intent)
            if intent_belief >= threshold:
                return False  # Confident enough, no clarification needed

        return True  # Need clarification

    def generate_clarification_question(
        self, mass_function: dict[str, float], *, max_options: int = 3
    ) -> tuple[str, list[str]]:
        """Generate a clarification question, exactly mirroring the notebook's evaluate_from_leaves() logic.

        evaluate_from_leaves() evaluates ONLY leaf nodes, so:
          Case 1b — multiple confident leaves → LCA-based question with child options
          Case 3  — no confident leaves       → generic rephrase request

        Args:
            mass_function: Current mass function

        Returns:
            (question_str, options_list) where options_list is empty for rephrase requests
        """
        if max_options < 1:
            raise ValueError("max_options must be at least 1")
        belief = self.compute_belief(mass_function)
        leaf_nodes = [intent for intent in self.hierarchy if self.is_leaf(intent)]
        confident_nodes, _ = self.evaluate_hierarchy(leaf_nodes, mass_function)

        if confident_nodes:
            # --- CASE 1b: Multiple confident leaf nodes ---
            confident_leaf_nodes = [n for n in confident_nodes if self.is_leaf(n[0])]
            if len(confident_leaf_nodes) > 1:
                lca = self.find_lowest_common_ancestor(
                    [i for i, _ in confident_leaf_nodes]
                )
                if lca:
                    clarification_queries = self.ask_clarification(
                        [(lca, belief.get(lca, 0))],
                        belief,
                        max_options=max_options,
                    )
                    for parent, children in clarification_queries:
                        return (
                            f"It seems like you're looking for something related to {parent}. "
                            f"Could you clarify which specific thing you're interested in?"
                        ), children
                top_nodes = sorted(
                    confident_leaf_nodes, key=lambda x: x[1], reverse=True
                )[:max_options]
                options = [i for i, _ in top_nodes]
                return (
                    "There are a few things that might match. "
                    "Could you clarify a bit more?"
                ), options

        # --- CASE 3: No confident leaf nodes → ask to rephrase ---
        return (
            "I'm not entirely sure what you're asking. "
            "Could you rephrase your question a bit?"
        ), []

    def update_mass_with_clarification(
        self, current_mass: dict[str, float], user_response: str
    ) -> dict[str, float]:
        """
        Update mass function with user clarification response.

        Args:
            current_mass: Current mass function
            user_response: User's clarification response

        Returns:
            Updated mass function
        """
        # compute_mass_function records the user turn exactly once.
        user_mass = self.compute_mass_function(user_response)

        # Combine using Dempster's rule
        combined_mass = self.combine_mass_functions(current_mass, user_mass)

        # Record updated belief for tracking
        if self.belief_tracker:
            belief = self.compute_belief(combined_mass)
            turn_label = f"Turn {len(self.conversation_history) // 2 + 1}"
            self.belief_tracker.record_belief(belief, turn_label)

        return combined_mass

    def get_prediction_from_mass(
        self, mass_function: dict[str, float]
    ) -> tuple[str, float]:
        """
        Get final prediction and confidence from mass function.

        Args:
            mass_function: Current mass function

        Returns:
            Tuple of (predicted_intent, confidence_score)
        """
        belief = self.compute_belief(mass_function)

        # Find highest belief leaf node
        leaf_beliefs = [
            (leaf, belief.get(leaf, 0)) for leaf in self.hierarchy if self.is_leaf(leaf)
        ]
        leaf_beliefs.sort(key=lambda x: x[1], reverse=True)

        if leaf_beliefs:
            predicted_intent, confidence = leaf_beliefs[0]
            return predicted_intent, confidence
        else:
            return "unknown", 0.0
