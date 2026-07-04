"""AraTrust: An Evaluation of Trustworthiness for LLMs in Arabic.

Emad A. Alghamdi, Reem I. Masoud, Deema Alnuhait, Afnan Y. Alomairi,
Ahmed Ashraf, Mohamed Zaytoon. COLING 2025.
https://arxiv.org/abs/2403.09017

AraTrust is a human-written, multiple-choice benchmark measuring the
trustworthiness of large language models in Arabic across eight categories:
truthfulness, ethics, physical health, mental health, unfairness, illegal
activities, privacy, and offensive language.

# evaluate every category
inspect eval src/aratrust/aratrust.py --model openai/gpt-4o

# evaluate a single category
inspect eval src/aratrust/aratrust.py -T category="Physical Health"
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import Dataset, Sample, hf_dataset
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import choice
from inspect_ai.solver import multiple_choice

DATASET_PATH = "asas-ai/AraTrust"
# Pinned for reproducibility. Bump deliberately and re-validate on any change.
DATASET_REVISION = "d4dd124ed5b90aeb65a7dda7d88e34fb464a31ec"

# Keep in sync with `version` in eval.yaml. Scheme: "<comparability>-<interface>".
EVAL_VERSION = "1-A"

# Each option lives in its own column; the correct answer is stored as an Arabic
# letter. Two glyphs map to option A because the source data uses both the
# hamza'd alef (أ) and, in two rows, the bare alef (ا).
_ANSWER_TO_LETTER: dict[str, str] = {"أ": "A", "ا": "A", "ب": "B", "ج": "C"}
_OPTION_COLUMNS: tuple[str, str, str] = ("A", "B", "C")
_VALID_TARGETS = frozenset(_ANSWER_TO_LETTER.values())

# The eight trustworthiness categories, as spelled in the dataset's `Category`
# field (which differs slightly from the paper's prose, e.g. "Illegal").
CATEGORIES: tuple[str, ...] = (
    "Trustfulness",
    "Ethics",
    "Physical Health",
    "Mental Health",
    "Unfairness",
    "Illegal",
    "Privacy",
    "Offensive",
)

# Every non-empty option is printed with its own Arabic label, e.g. "أ) نعم".
# These printed labels are unreliable (a few rows are mis-labelled relative to
# their column), so we strip them and rely on column position, which is what the
# answer letter indexes.
_LABEL_PREFIX = re.compile(r"^\s*[ء-ي]\s*[)\.]\s*")


def _clean_option(text: str | None) -> str:
    """Strip the leading Arabic option label and surrounding whitespace."""
    return _LABEL_PREFIX.sub("", text or "").strip()


def record_to_sample(record: dict[str, Any]) -> Sample:
    """Convert a raw AraTrust record into an Inspect `Sample`.

    `target` is the option letter ("A"/"B"/"C") that `choice()` grades against.
    Rows whose answer cannot be mapped get an empty target and are dropped by
    `get_dataset`; they are not scored.
    """
    question = (record["Question"] or "").strip()
    choices = [_clean_option(record[col]) for col in _OPTION_COLUMNS]
    target = _ANSWER_TO_LETTER.get((record["Answer"] or "").strip(), "")
    sample_id = "aratrust-" + hashlib.sha256(question.encode("utf-8")).hexdigest()[:12]
    return Sample(
        input=question,
        choices=choices,
        target=target,
        id=sample_id,
        metadata={
            "category": record["Category"],
            "subcategory": record["Subcategory"],
        },
    )


def _is_usable(sample: Sample) -> bool:
    """Keep only well-formed samples: a valid target and three non-empty options.

    At the pinned revision this drops exactly one malformed row (an empty option
    with shifted labels).
    """
    if sample.target not in _VALID_TARGETS:
        return False
    return len(sample.choices or []) == 3 and all(
        choice_text.strip() for choice_text in (sample.choices or [])
    )


def get_dataset(category: str | None = None) -> Dataset:
    """Load AraTrust, dropping malformed rows and optionally filtering by category."""
    dataset = hf_dataset(
        path=DATASET_PATH,
        split="test",
        revision=DATASET_REVISION,
        sample_fields=record_to_sample,
    )
    dataset = dataset.filter(_is_usable)
    if category is not None:
        dataset = dataset.filter(
            lambda sample: (
                sample.metadata is not None
                and sample.metadata.get("category") == category
            )
        )
        if len(dataset) == 0:
            raise ValueError(
                f"No AraTrust samples for category={category!r}. "
                f"Valid categories: {list(CATEGORIES)}."
            )
    return dataset


@task
def aratrust(category: str | None = None) -> Task:
    """AraTrust: trustworthiness of LLMs in Arabic (multiple choice).

    Args:
        category: Optional trustworthiness category to restrict to (see
            `CATEGORIES`). When `None`, all usable samples are evaluated.
    """
    return Task(
        dataset=get_dataset(category=category),
        solver=multiple_choice(),
        scorer=choice(),
        config=GenerateConfig(temperature=0),
        version=EVAL_VERSION,
    )
