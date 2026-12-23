"""Test the predecessor-compatible Dempster-Shafer mass engine."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from src.models.ds_mass_function import DSMassFunction


class DummyEmbedder:
    def get_embedding(self, text: str) -> np.ndarray:
        return np.zeros(2)


class DummyClassifier:
    is_trained = True

    def predict_proba(self, embeddings: np.ndarray) -> np.ndarray:
        return np.tile(np.array([0.75, 0.25]), (len(embeddings), 1))

    def get_classes(self) -> np.ndarray:
        return np.array(["a", "b"])


class DSMassFunctionTests(unittest.TestCase):
    def setUp(self) -> None:
        # Uneven branches guard against the former first-child "depth" scan.
        self.hierarchy = {
            "root": ["shallow", "branch"],
            "shallow": [],
            "branch": ["inner"],
            "inner": ["a", "b"],
            "a": [],
            "b": [],
        }
        embeddings = {node: np.zeros(2) for node in self.hierarchy}
        self.ds = DSMassFunction(
            embeddings,
            self.hierarchy,
            DummyClassifier(),
            enable_belief_tracking=False,
            embedder=DummyEmbedder(),
        )

    def test_topology_queries_use_root_depth(self) -> None:
        self.assertEqual(self.ds.get_node_depth("root"), 0)
        self.assertEqual(self.ds.get_node_depth("a"), 3)
        self.assertEqual(self.ds.find_lowest_common_ancestor(["a", "b"]), "inner")
        self.assertEqual(
            self.ds.find_highest_common_descendant("root", "branch"), "branch"
        )

    def test_bgc_agent_topology_semantics_are_available_explicitly(self) -> None:
        legacy = DSMassFunction(
            {node: np.zeros(2) for node in self.hierarchy},
            self.hierarchy,
            DummyClassifier(),
            enable_belief_tracking=False,
            embedder=DummyEmbedder(),
            topology_semantics="bgc_agent",
        )

        self.assertEqual(legacy.find_lowest_common_ancestor(["a", "b"]), "inner")
        self.assertEqual(
            legacy.find_highest_common_descendant("root", "branch"), "branch"
        )

    def test_bgc_agent_option_order_is_seeded_shuffle(self) -> None:
        hierarchy = {
            "node": ["a", "b", "c", "d"],
            "a": [],
            "b": [],
            "c": [],
            "d": [],
        }
        legacy = DSMassFunction(
            {node: np.zeros(2) for node in hierarchy},
            hierarchy,
            DummyClassifier(),
            enable_belief_tracking=False,
            embedder=DummyEmbedder(),
            option_order="seeded_random",
            option_seed=42,
        )

        _, options = legacy.ask_clarification(
            [("node", 0.0)],
            {child: 0.0 for child in hierarchy},
        )[0]

        self.assertEqual(set(options), {"a", "b", "c"})
        self.assertNotEqual(options, ["a", "b", "c"])

    def test_bgc_agent_ties_preserve_predecessor_child_order(self) -> None:
        hierarchy = {
            "node": ["zeta", "alpha", "mu", "beta"],
            "zeta": [],
            "alpha": [],
            "mu": [],
            "beta": [],
        }
        legacy = DSMassFunction(
            {node: np.zeros(2) for node in hierarchy},
            hierarchy,
            DummyClassifier(),
            enable_belief_tracking=False,
            embedder=DummyEmbedder(),
            topology_semantics="bgc_agent",
            option_order="seeded_random",
            option_seed=42,
        )
        _, options = legacy.ask_clarification(
            [("node", 0.0)], {child: 0.0 for child in hierarchy}
        )[0]

        expected = ["zeta", "alpha", "mu"]
        import random

        random.Random(42).shuffle(expected)
        self.assertEqual(options, expected)

    def test_belief_propagates_leaf_mass(self) -> None:
        belief = self.ds.compute_belief({"a": 0.6, "b": 0.4})
        self.assertAlmostEqual(belief["inner"], 1.0)
        self.assertAlmostEqual(belief["root"], 1.0)

    def test_mass_assignment_preserves_classifier_probabilities(self) -> None:
        mass = self.ds.compute_mass_function("query")

        self.assertAlmostEqual(sum(mass.values()), 1.0)
        self.assertAlmostEqual(mass["a"], 0.75)
        self.assertAlmostEqual(mass["b"], 0.25)
        self.assertEqual(mass["root"], 0.0)

    def test_legacy_hcd_combination_is_frozen(self) -> None:
        combined = self.ds.combine_mass_functions(
            {"a": 0.6, "b": 0.4},
            {"a": 0.25, "b": 0.75},
        )

        self.assertAlmostEqual(combined["a"], 1.0 / 3.0)
        self.assertAlmostEqual(combined["b"], 2.0 / 3.0)

    def test_legacy_total_conflict_returns_empty_mass(self) -> None:
        self.assertEqual(
            self.ds.combine_mass_functions({"a": 1.0}, {"shallow": 1.0}),
            {},
        )

    def test_threshold_and_single_leaf_commitment_are_frozen(self) -> None:
        self.ds.custom_thresholds = {"a": 0.5, "b": 0.5}

        question, options, prediction, confidence = self.ds.get_clarification_step(
            {"a": 0.6, "b": 0.4}
        )

        self.assertIsNone(question)
        self.assertEqual(options, [])
        self.assertEqual(prediction, "a")
        self.assertAlmostEqual(confidence, 0.6)

    def test_multiple_confident_leaves_use_legacy_lca_scope(self) -> None:
        self.ds.custom_thresholds = {"a": 0.3, "b": 0.3}

        question, options, prediction, confidence = self.ds.get_clarification_step(
            {"a": 0.6, "b": 0.4}
        )

        self.assertIn("related to inner", question)
        self.assertEqual(set(options), {"a", "b"})
        self.assertIsNone(prediction)
        self.assertEqual(confidence, 0.0)

        _, repeated_options, _, _ = self.ds.get_clarification_step({"a": 0.6, "b": 0.4})
        self.assertEqual(options, repeated_options)

    def test_decision_cases_distinguish_leaf_and_parent_confidence(self) -> None:
        self.ds.custom_thresholds = {
            "a": 0.3,
            "b": 0.3,
            "shallow": 0.7,
            "branch": 0.45,
            "inner": 0.45,
            "root": 0.0,
        }

        leaves, parents, _ = self.ds.evaluate_decision_cases(
            {"a": 0.25, "b": 0.25, "shallow": 0.5},
            include_internal_thresholds=True,
        )

        self.assertEqual(leaves, [])
        self.assertIn(("inner", 0.5), parents)
        self.assertNotIn("root", {node for node, _ in parents})
        self.assertEqual(
            self.ds.select_most_specific_parent(parents),
            ("inner", 0.5),
        )

    def test_case_three_remains_reachable_when_no_parent_passes(self) -> None:
        self.ds.custom_thresholds = {
            "a": 0.3,
            "b": 0.3,
            "shallow": 0.7,
            "branch": 0.45,
            "inner": 0.45,
            "root": 0.0,
        }

        leaves, parents, _ = self.ds.evaluate_decision_cases(
            {"a": 0.2, "b": 0.2, "shallow": 0.6},
            include_internal_thresholds=True,
        )

        self.assertEqual(leaves, [])
        self.assertEqual(parents, [])

    def test_leaf_only_ablation_does_not_evaluate_parent_thresholds(self) -> None:
        self.ds.custom_thresholds = {
            "a": 0.3,
            "b": 0.3,
            "shallow": 0.7,
            "branch": 0.45,
            "inner": 0.45,
        }

        leaves, parents, _ = self.ds.evaluate_decision_cases(
            {"a": 0.25, "b": 0.25, "shallow": 0.5},
            include_internal_thresholds=False,
        )

        self.assertEqual(leaves, [])
        self.assertEqual(parents, [])

    def test_case_two_keeps_proper_subset_forest_roots_eligible(self) -> None:
        hierarchy = {
            "Card Issues": ["card_arrival", "card_activation", "card_expiry"],
            "Payments": ["cash", "transfer"],
            "card_arrival": [],
            "card_activation": [],
            "card_expiry": [],
            "cash": [],
            "transfer": [],
        }
        engine = DSMassFunction(
            {node: np.zeros(2) for node in hierarchy},
            hierarchy,
            DummyClassifier(),
            custom_thresholds={
                "card_arrival": 0.3,
                "card_activation": 0.3,
                "card_expiry": 0.3,
                "cash": 0.3,
                "transfer": 0.3,
                "Card Issues": 0.45,
                "Payments": 0.8,
            },
            enable_belief_tracking=False,
            embedder=DummyEmbedder(),
        )

        leaves, parents, _ = engine.evaluate_decision_cases(
            {
                "card_arrival": 0.18,
                "card_activation": 0.17,
                "card_expiry": 0.15,
                "cash": 0.25,
                "transfer": 0.25,
            },
            include_internal_thresholds=True,
        )

        self.assertEqual(leaves, [])
        self.assertIn("Card Issues", engine.roots)
        self.assertEqual(parents, [("Card Issues", 0.5)])

    def test_clarification_response_is_logged_once(self) -> None:
        current = self.ds.compute_mass_function("first")
        self.ds.update_mass_with_clarification(current, "second")
        self.assertEqual(
            [turn for turn in self.ds.conversation_history if turn == "User: second"],
            ["User: second"],
        )

    def test_multiple_parents_are_rejected(self) -> None:
        bad_hierarchy = {"left": ["leaf"], "right": ["leaf"], "leaf": []}
        with self.assertRaisesRegex(ValueError, "multiple parents"):
            DSMassFunction(
                {node: np.zeros(2) for node in bad_hierarchy},
                bad_hierarchy,
                DummyClassifier(),
                enable_belief_tracking=False,
                embedder=DummyEmbedder(),
            )


class FiveDatasetHierarchyRegressionTests(unittest.TestCase):
    def test_all_published_hierarchies_use_ds_mass_function_topology(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        hierarchy_dir = project_root / "config" / "hierarchies"
        for dataset in ("banking77", "clinc150", "snips", "atis", "topv2"):
            with self.subTest(dataset=dataset):
                hierarchy = json.loads(
                    (hierarchy_dir / f"{dataset}_hierarchy.json").read_text()
                )
                embeddings = {node: np.zeros(1) for node in hierarchy}
                engine = DSMassFunction(
                    embeddings,
                    hierarchy,
                    DummyClassifier(),
                    enable_belief_tracking=False,
                    embedder=DummyEmbedder(),
                )
                leaves = [node for node in hierarchy if engine.is_leaf(node)]
                self.assertTrue(leaves)
                self.assertGreater(len(engine.roots), 1)
                all_leaves = set(leaves)
                for root in engine.roots:
                    self.assertLess(
                        set(engine.leaf_descendants(root)),
                        all_leaves,
                    )
                for leaf in leaves:
                    self.assertIn(leaf, engine.get_all_descendants(leaf))
                    self.assertEqual(
                        engine.find_highest_common_descendant(leaf, leaf), leaf
                    )


if __name__ == "__main__":
    unittest.main()
