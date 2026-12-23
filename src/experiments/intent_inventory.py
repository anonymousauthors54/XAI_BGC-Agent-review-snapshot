"""Load and render the registered leaf-intent descriptions for LLM prompts."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path


def load_leaf_intent_descriptions(
    project_root: str | Path,
    dataset: str,
    labels: Sequence[str],
) -> dict[str, str]:
    """Return descriptions for exactly the model's trained leaf labels.

    The ``*_intents.json`` files also describe hierarchy parents.  B5 must see
    the same leaf inventory as the classifier, so parent descriptions are not
    silently added to its prompt.
    """
    path = Path(project_root) / "config" / "hierarchies" / f"{dataset}_intents.json"
    if not path.is_file():
        raise FileNotFoundError(f"Intent description file does not exist: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Intent description file must contain an object: {path}")
    descriptions = {str(key): str(text).strip() for key, text in value.items()}
    missing = sorted(set(map(str, labels)).difference(descriptions))
    if missing:
        raise ValueError(
            f"Intent descriptions missing trained labels for {dataset}: {missing}"
        )
    return {str(label): descriptions[str(label)] for label in labels}


def render_intent_inventory(
    labels: Sequence[str], descriptions: Mapping[str, str] | None = None
) -> str:
    """Render a deterministic label-plus-description inventory for prompts."""
    if descriptions is None:
        return "\n".join(f"- {label}" for label in labels)
    missing = sorted(set(map(str, labels)).difference(map(str, descriptions)))
    if missing:
        raise ValueError(f"Descriptions missing labels: {missing}")
    return "\n".join(
        f"- {label}: {str(descriptions[str(label)]).strip()}" for label in labels
    )
