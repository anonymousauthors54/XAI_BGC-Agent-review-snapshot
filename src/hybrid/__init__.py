"""Research implementation of the XAI-BGC hybrid resolver."""

from .combination import (
    COMBINATION_RULES,
    CombinationOutcome,
    MassCombiner,
    create_combiner,
)
from .resolver import (
    FlatQuestionPolicy,
    HierarchyQuestionPolicy,
    HybridResolver,
    ResolutionConfig,
    ResolutionResult,
)

__all__ = [
    "COMBINATION_RULES",
    "CombinationOutcome",
    "FlatQuestionPolicy",
    "HierarchyQuestionPolicy",
    "HybridResolver",
    "MassCombiner",
    "ResolutionConfig",
    "ResolutionResult",
    "create_combiner",
]
