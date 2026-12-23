"""Test classifier aliases and predecessor-compatible model factories."""

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.models.classifier import IntentClassifier, LinearSVCWithSoftmax


def test_classifier_factory_builds_requested_model_family():
    logistic = IntentClassifier("logistic")
    linear_svm = IntentClassifier("linear_svm")
    rbf_svm = IntentClassifier("rbf_svm")

    assert isinstance(logistic.model, LogisticRegression)
    assert isinstance(linear_svm.model, LinearSVCWithSoftmax)
    assert rbf_svm.model.kernel == "rbf"


def test_rbf_svm_exposes_probability_predictions():
    classifier = IntentClassifier("rbf_svm", random_state=42)
    classifier.train(
        [[0.0], [1.0], [2.0], [0.1], [1.1], [2.1]],
        ["a", "b", "c", "a", "b", "c"],
    )

    probabilities = classifier.predict_proba([[0.2], [1.2], [2.2]])

    assert probabilities.shape == (3, 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_legacy_svm_name_preserves_predecessor_rbf_kernel():
    classifier = IntentClassifier("svm")

    assert classifier.classifier_type == "rbf_svm"
    assert classifier.model.kernel == "rbf"


def test_from_pretrained_preserves_requested_classifier_family(tmp_path):
    classifier = IntentClassifier("linear_svm")
    classifier.train(
        [[0.0], [1.0], [0.1], [0.9], [0.2], [0.8]],
        ["a", "b"] * 3,
    )
    path = tmp_path / "model.pkl"
    classifier.save(path)

    loaded = IntentClassifier.from_pretrained(
        path,
        classifier_type="linear_svm",
    )

    assert loaded.classifier_type == "linear_svm"
