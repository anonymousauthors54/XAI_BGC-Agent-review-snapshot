"""Dataset configuration definitions."""

from dataclasses import dataclass
from typing import Any


@dataclass
class DatasetConfig:
    """Configuration for dataset loading and preprocessing."""

    name: str
    huggingface_path: str
    revision: str | None = None
    subset: str | None = None
    text_field: str = "text"
    label_field: str = "label"
    has_oos: bool = False
    oos_label: str | None = None
    custom_loader: str | None = None
    preprocessing_args: dict[str, Any] | None = None
    label_names: tuple[str, ...] | None = None
    split_aliases: dict[str, str] | None = None
    expected_split_sizes: dict[str, int] | None = None
    label_aliases: dict[str, str] | None = None

    def __post_init__(self):
        """Validate configuration."""
        if self.preprocessing_args is None:
            self.preprocessing_args = {}
        if self.split_aliases is None:
            self.split_aliases = {}
        if self.expected_split_sizes is None:
            self.expected_split_sizes = {}
        if self.label_aliases is None:
            self.label_aliases = {}


# Predefined dataset configurations
DATASET_CONFIGS = {
    "banking77": DatasetConfig(
        name="banking77",
        # Parquet-native mirror of PolyAI/BANKING77. The original short name
        # resolves to a legacy dataset script that datasets 4.x cannot load.
        huggingface_path="DeepPavlov/banking77",
        revision="3c6d390c3675a24b84c38d827940e275e11183f7",
        subset="default",
        text_field="utterance",
        label_field="label",
        has_oos=False,
        oos_label=None,
        custom_loader="autointent_intents",
        expected_split_sizes={"train": 10003, "test": 3080},
    ),
    "clinc150": DatasetConfig(
        name="clinc150",
        huggingface_path="clinc/clinc_oos",
        revision="155b9c710419136e17307b80d0a13e68cd46b4ec",
        subset="plus",
        text_field="text",
        label_field="intent",
        has_oos=True,
        oos_label="oos",
        # The final benchmark excludes OOS before inference; this count is the
        # resulting in-scope CLINC150 test size, not the raw ``plus`` split.
        expected_split_sizes={"test": 4500},
    ),
    "snips": DatasetConfig(
        name="snips",
        huggingface_path="AutoIntent/snips",
        revision="45f42ebd9641832fd31137317ca5fc5885c86094",
        subset=None,
        text_field="utterance",
        label_field="label",
        has_oos=False,
        oos_label=None,
        # AutoIntent stores integer labels without a ClassLabel feature.
        label_names=(
            "AddToPlaylist",
            "BookRestaurant",
            "GetWeather",
            "PlayMusic",
            "RateBook",
            "SearchCreativeWork",
            "SearchScreeningEvent",
        ),
        expected_split_sizes={"train": 13084, "test": 1400},
    ),
    "atis": DatasetConfig(
        name="atis",
        huggingface_path="tuetschek/atis",
        revision="d44649dde31b4c9d2104aac42a35ed83956e7dec",
        subset=None,
        text_field="text",
        label_field="intent",
        has_oos=False,
        oos_label=None,
        expected_split_sizes={"train": 4978, "test": 893},
        label_aliases={
            "airfare+flight": "flight+airfare",
            "flight_no+airline": "airline+flight_no",
        },
    ),
    "topv2": DatasetConfig(
        name="topv2",
        huggingface_path="WillHeld/top_v2",
        revision="5e382a8497d4dd28842cc0bfa85387f965ac9d8d",
        subset=None,
        text_field="utterance",
        label_field="semantic_parse",
        has_oos=False,
        oos_label=None,
        custom_loader="topv2_semantic_parse",
        expected_split_sizes={"train": 124597, "test": 38785, "validation": 17160},
        split_aliases={"validation": "eval"},
    ),
}

SUPPORTED_DATASETS = tuple(DATASET_CONFIGS)


def get_dataset_config(dataset_name: str) -> DatasetConfig:
    """Get configuration for a specific dataset.

    Args:
        dataset_name: Name of the dataset

    Returns:
        DatasetConfig object

    Raises:
        ValueError: If dataset name is not recognized
    """
    dataset_name = dataset_name.lower()
    if dataset_name not in DATASET_CONFIGS:
        raise ValueError(
            f"Unknown dataset: {dataset_name}. "
            f"Available: {list(DATASET_CONFIGS.keys())}"
        )
    return DATASET_CONFIGS[dataset_name]
