"""Model components for intent classification.

Objects are imported lazily so lightweight belief/topology audits do not load
sentence-transformers or scikit-learn as a side effect of importing the package.
"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .classifier import IntentClassifier
    from .ds_mass_function import DSMassFunction
    from .embeddings import IntentEmbeddings, SentenceEmbedder

__all__ = ["DSMassFunction", "IntentClassifier", "IntentEmbeddings", "SentenceEmbedder"]


def __getattr__(name: str):
    modules = {
        "SentenceEmbedder": ".embeddings",
        "IntentEmbeddings": ".embeddings",
        "DSMassFunction": ".ds_mass_function",
        "IntentClassifier": ".classifier",
    }
    if name not in modules:
        raise AttributeError(name)
    value = getattr(import_module(modules[name], __name__), name)
    globals()[name] = value
    return value
