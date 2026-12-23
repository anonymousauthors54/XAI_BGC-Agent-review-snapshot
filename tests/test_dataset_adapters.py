"""Test dataset schema adapters and split normalization."""

from __future__ import annotations

import unittest

from src.data.data_loader import DataLoader


class FakeSplit:
    def __init__(self, rows: list[dict], features: dict | None = None):
        self.rows = rows
        self.features = features or {}

    def __bool__(self) -> bool:
        return bool(self.rows)

    def __getitem__(self, key: str):
        return [row[key] for row in self.rows]


class DatasetAdapterTests(unittest.TestCase):
    def test_snips_integer_labels_map_to_hierarchy_names(self) -> None:
        loader = DataLoader("snips")
        loader.dataset = {
            "train": FakeSplit(
                [
                    {"utterance": "add this song", "label": 0},
                    {"utterance": "play the song", "label": 3},
                ]
            ),
            "test": FakeSplit(
                [
                    {"utterance": "find a restaurant", "label": 1},
                ]
            ),
        }
        loader._extract_intent_mappings()

        texts, labels, raw_labels = loader.get_split_data("test")

        self.assertEqual(texts, ["find a restaurant"])
        self.assertEqual(labels, ["BookRestaurant"])
        self.assertEqual(raw_labels, [1])
        self.assertEqual(len(loader.intent_names), 7)

    def test_topv2_extracts_outer_intent_and_aliases_eval_split(self) -> None:
        loader = DataLoader("topv2")
        loader.dataset = {
            "train": FakeSplit(
                [
                    {
                        "utterance": "set an alarm",
                        "semantic_parse": "[IN:CREATE_ALARM [SL:DATE_TIME 7 am ] ]",
                    }
                ]
            ),
            "eval": FakeSplit(
                [
                    {
                        "utterance": "show alarms",
                        "semantic_parse": "[IN:GET_ALARM show alarms ]",
                    }
                ]
            ),
        }
        loader._extract_intent_mappings()

        texts, labels, _ = loader.get_split_data("validation")

        self.assertEqual(texts, ["show alarms"])
        self.assertEqual(labels, ["GET_ALARM"])

    def test_topv2_rejects_malformed_semantic_parse(self) -> None:
        loader = DataLoader("topv2")
        with self.assertRaisesRegex(ValueError, "Invalid TOPv2 semantic parse"):
            loader._normalise_label("CREATE_ALARM")

    def test_atis_compound_intent_aliases_are_canonicalized(self) -> None:
        loader = DataLoader("atis")

        self.assertEqual(
            loader._normalise_label("airfare+flight"),
            "flight+airfare",
        )
        self.assertEqual(
            loader._normalise_label("flight_no+airline"),
            "airline+flight_no",
        )

    def test_clinc_oos_is_excluded_by_default_but_can_be_inspected(self) -> None:
        loader = DataLoader("clinc150")
        loader.dataset = {
            "train": FakeSplit(
                [
                    {"text": "known", "intent": "known_intent"},
                    {"text": "out", "intent": "oos"},
                ]
            ),
            "test": FakeSplit(
                [
                    {"text": "known test", "intent": "known_intent"},
                    {"text": "out test", "intent": "oos"},
                ]
            ),
        }
        loader._extract_intent_mappings()

        filtered_texts, filtered_labels, _ = loader.get_split_data("test")
        raw_texts, raw_labels, _ = loader.get_split_data("test", filter_oos=False)

        self.assertEqual(filtered_texts, ["known test"])
        self.assertEqual(filtered_labels, ["known_intent"])
        self.assertEqual(raw_texts, ["known test", "out test"])
        self.assertEqual(raw_labels, ["known_intent", "oos"])


if __name__ == "__main__":
    unittest.main()
