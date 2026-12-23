"""Test classifier-to-mass evidence conversion for hybrid resolution."""

import numpy as np

from src.models.ds_mass_function import DSMassFunction


class FakeClassifier:
    def get_classes(self):
        return np.asarray(["leaf_a", "leaf_b"])

    def predict_proba(self, embeddings):
        del embeddings
        return np.asarray([[0.8, 0.2]])


class FakeEmbedder:
    def get_embedding(self, text):
        assert text == "Leaf A"
        return np.asarray([1.0])


def test_hybrid_reply_mass_uses_canonical_ds_mass_function():
    hierarchy = {"root": ["leaf_a", "leaf_b"], "leaf_a": [], "leaf_b": []}
    engine = DSMassFunction(
        {node: np.zeros(1) for node in hierarchy},
        hierarchy,
        FakeClassifier(),
        enable_belief_tracking=False,
        embedder=FakeEmbedder(),
    )

    mass = engine.compute_mass_function("Leaf A")

    assert mass["leaf_a"] == 0.8
    assert mass["leaf_b"] == 0.2
    assert mass["root"] == 0.0
