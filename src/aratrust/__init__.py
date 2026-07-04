"""AraTrust: an Inspect AI implementation of the Arabic trustworthiness benchmark."""

from aratrust.aratrust import (
    CATEGORIES,
    DATASET_PATH,
    DATASET_REVISION,
    aratrust,
    get_dataset,
    record_to_sample,
)

__all__ = [
    "CATEGORIES",
    "DATASET_PATH",
    "DATASET_REVISION",
    "aratrust",
    "get_dataset",
    "record_to_sample",
]
