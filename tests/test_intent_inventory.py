"""Test the shared leaf-label description inventory used by B5 prompts."""

import pytest

from src.experiments.intent_inventory import (
    load_leaf_intent_descriptions,
    render_intent_inventory,
)


def test_inventory_uses_leaf_descriptions_without_parent_nodes():
    descriptions = load_leaf_intent_descriptions(".", "atis", ("flight", "airfare"))
    assert descriptions == {
        "flight": "Get details of flights between locations.",
        "airfare": "Ask about the price of flights.",
    }
    rendered = render_intent_inventory(("flight", "airfare"), descriptions)
    assert rendered.splitlines() == [
        "- flight: Get details of flights between locations.",
        "- airfare: Ask about the price of flights.",
    ]
    assert "FlightInfo" not in rendered


def test_inventory_rejects_missing_descriptions():
    with pytest.raises(ValueError, match="missing labels"):
        render_intent_inventory(("flight", "airfare"), {"flight": "flight"})
