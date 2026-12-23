"""Dataset loading utilities following DRY and FAIR principles."""

import logging
import re
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from datasets import Dataset

from .dataset_config import DatasetConfig, get_dataset_config

logger = logging.getLogger(__name__)


class DataLoader:
    """Data-agnostic loader for intent classification datasets."""

    def __init__(self, dataset_name: str, config: DatasetConfig | None = None):
        """Initialize DataLoader.

        Args:
            dataset_name: Name of the dataset to load
            config: Optional custom dataset configuration
        """
        self.dataset_name = dataset_name
        self.config = config or get_dataset_config(dataset_name)
        self.dataset = None
        self.full_intent_names = []
        self.intent_names = []
        self.index_to_name = {}
        self.name_to_index = {}
        self._source_label_names: list[str] | None = None

    def load(self) -> dict[str, "Dataset"]:
        """Load dataset from HuggingFace or custom source.

        Returns:
            Dictionary with train/test/validation splits
        """
        logger.info(f"Loading dataset: {self.config.name}")

        try:
            # Keep the data/config modules importable for offline health checks.
            from datasets import load_dataset

            # Load from HuggingFace
            if self.config.subset:
                self.dataset = load_dataset(
                    self.config.huggingface_path,
                    self.config.subset,
                    revision=self.config.revision,
                )
            else:
                self.dataset = load_dataset(
                    self.config.huggingface_path,
                    revision=self.config.revision,
                )

            if self.config.custom_loader == "autointent_intents":
                metadata = load_dataset(
                    self.config.huggingface_path,
                    "intents",
                    revision=self.config.revision,
                )["intents"]
                ordered = sorted(
                    zip(metadata["id"], metadata["name"]),
                    key=lambda item: item[0],
                )
                self._source_label_names = [name for _, name in ordered]

            # Extract intent mappings
            self._extract_intent_mappings()

            logger.info(f"Loaded {self.config.name}: {len(self.intent_names)} intents")
            return self.dataset

        except Exception as e:
            logger.error(f"Error loading dataset {self.config.name}: {e}")
            raise

    def _normalise_label(self, label: Any) -> str:
        """Convert a source label into the hierarchy's canonical intent name."""
        if self.config.custom_loader == "topv2_semantic_parse":
            match = re.match(r"\s*\[IN:([A-Z][A-Z0-9_]*)\b", str(label))
            if match is None:
                raise ValueError(f"Invalid TOPv2 semantic parse: {label!r}")
            normalized = match.group(1)
            return self.config.label_aliases.get(normalized, normalized)

        label_names = self.config.label_names or self._source_label_names
        if label_names is not None and isinstance(label, int):
            try:
                normalized = label_names[label]
                return self.config.label_aliases.get(normalized, normalized)
            except IndexError as exc:
                raise ValueError(
                    f"Label index {label} is outside the configured range for "
                    f"{self.config.name}"
                ) from exc

        if isinstance(label, int):
            normalized = self.index_to_name.get(label, "unknown")
        else:
            normalized = str(label)
        return self.config.label_aliases.get(normalized, normalized)

    def _extract_intent_mappings(self):
        """Extract intent name mappings from dataset."""
        if not self.dataset:
            raise ValueError("Dataset not loaded. Call load() first.")

        # Get label feature
        train_data = self.dataset.get("train", self.dataset.get("training"))
        if not train_data:
            raise ValueError("No training split found in dataset")

        label_feature = train_data.features.get(self.config.label_field)

        if self._source_label_names is not None:
            self.full_intent_names = list(self._source_label_names)
        elif self.config.label_names is not None:
            self.full_intent_names = list(self.config.label_names)
        elif self.config.custom_loader:
            self.full_intent_names = sorted(
                {
                    self._normalise_label(label)
                    for label in train_data[self.config.label_field]
                }
            )
        elif hasattr(label_feature, "names"):
            # ClassLabel feature
            self.full_intent_names = list(label_feature.names)
        elif hasattr(label_feature, "_int2str"):
            # Some datasets use _int2str
            self.full_intent_names = list(label_feature._int2str.values())
        else:
            # Fallback: extract unique labels
            labels = train_data[self.config.label_field]
            self.full_intent_names = sorted(set(labels))

        # Filter out OOS if specified
        if self.config.has_oos and self.config.oos_label:
            self.intent_names = [
                name for name in self.full_intent_names if name != self.config.oos_label
            ]
        else:
            self.intent_names = list(self.full_intent_names)

        # Create mappings based on full list to preserve raw label indices
        self.index_to_name = {i: name for i, name in enumerate(self.full_intent_names)}
        self.name_to_index = {name: i for i, name in self.index_to_name.items()}

    def get_split_data(
        self, split: str = "test", filter_oos: bool = True
    ) -> tuple[list[str], list[str], list[int]]:
        """Get data from a specific split.

        Args:
            split: Split name (train/test/validation)
            filter_oos: Whether to filter out-of-scope samples. The default is
                intentionally ``True``: the supported CLINC benchmark is the
                150 in-scope intents, while OOS detection is not part of this
                classifier/hierarchy contract. Callers that evaluate an OOS
                detection task must opt in with ``False`` explicitly.

        Returns:
            Tuple of (texts, intent_names, intent_indices)
        """
        if not self.dataset:
            raise ValueError("Dataset not loaded. Call load() first.")

        source_split = self.config.split_aliases.get(split, split)
        split_data = self.dataset.get(source_split)
        if not split_data:
            raise ValueError(
                f"Split '{split}' (source split '{source_split}') not found in dataset; "
                f"available splits: {list(self.dataset)}"
            )

        texts = split_data[self.config.text_field]
        labels = split_data[self.config.label_field]

        if not labels:
            return list(texts), [], []

        # Convert source-specific labels to the canonical hierarchy names.
        intent_names = [self._normalise_label(label) for label in labels]

        # Keep the in-scope CLINC150 benchmark separate from OOS detection.
        # This default is part of the dataset adapter contract and is mirrored
        # by data_protocol.oos_policy in the active experiment spec.
        if filter_oos and self.config.has_oos:
            filtered_data = [
                (text, intent, idx)
                for text, intent, idx in zip(texts, intent_names, labels)
                if intent != self.config.oos_label
            ]
            if filtered_data:
                texts, intent_names, labels = zip(*filtered_data)
                texts = list(texts)
                intent_names = list(intent_names)
                labels = list(labels)

        return texts, intent_names, labels

    def get_formatted_data(self, split: str = "test") -> list[dict[str, str]]:
        """Get formatted data as list of dictionaries.

        Args:
            split: Split name (train/test/validation)

        Returns:
            List of dictionaries with 'Example' and 'Label' keys
        """
        texts, intent_names, _ = self.get_split_data(split)
        return [
            {"Example": text, "Label": intent}
            for text, intent in zip(texts, intent_names)
        ]

    def get_pandas_dataframe(self, split: str = "test") -> pd.DataFrame:
        """Get data as pandas DataFrame.

        Args:
            split: Split name (train/test/validation)

        Returns:
            DataFrame with text and label columns
        """
        texts, intent_names, labels = self.get_split_data(split)
        return pd.DataFrame(
            {"text": texts, "intent_name": intent_names, "intent_id": labels}
        )

    def get_intent_names(self) -> list[str]:
        """Get list of all intent names.

        Returns:
            List of intent names
        """
        return self.intent_names

    def get_intent_mappings(self) -> tuple[dict[int, str], dict[str, int]]:
        """Get intent mapping dictionaries.

        Returns:
            Tuple of (index_to_name, name_to_index) dictionaries
        """
        return self.index_to_name, self.name_to_index


def load_banking77(split: str = "test") -> tuple[list[str], list[str]]:
    """Convenience function to load Banking77 dataset.

    Args:
        split: Split name (train/test)

    Returns:
        Tuple of (texts, intent_names)
    """
    loader = DataLoader("banking77")
    loader.load()
    texts, intents, _ = loader.get_split_data(split)
    return texts, intents


def load_clinc150(
    split: str = "test", filter_oos: bool = True
) -> tuple[list[str], list[str]]:
    """Convenience function to load CLINC150 dataset.

    Args:
        split: Split name (train/test/validation)
        filter_oos: Whether to filter out-of-scope samples

    Returns:
        Tuple of (texts, intent_names)
    """
    loader = DataLoader("clinc150")
    loader.load()
    texts, intents, _ = loader.get_split_data(split, filter_oos=filter_oos)
    return texts, intents
