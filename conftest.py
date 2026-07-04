"""Pytest configuration: gate network/HF tests behind markers and env vars.

- `dataset_download` tests run by default; disable with RUN_DATASET_DOWNLOAD_TESTS=0.
- `slow` tests are skipped unless --runslow or RUN_SLOW_TESTS=1.
"""

from __future__ import annotations

import os

import pytest


def _truthy(value: str | None) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the --runslow and --dataset-download command-line options."""
    parser.addoption(
        "--runslow", action="store_true", default=False, help="run slow tests"
    )
    parser.addoption(
        "--dataset-download",
        action="store_true",
        default=False,
        help="force-enable dataset-download tests",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip marker-gated tests unless explicitly enabled by flag or env var."""
    run_slow = config.getoption("--runslow") or _truthy(os.getenv("RUN_SLOW_TESTS"))
    run_download = config.getoption("--dataset-download") or _truthy(
        os.getenv("RUN_DATASET_DOWNLOAD_TESTS", "1")
    )
    skip_slow = pytest.mark.skip(reason="need --runslow or RUN_SLOW_TESTS=1 to run")
    skip_download = pytest.mark.skip(
        reason="dataset-download tests disabled (RUN_DATASET_DOWNLOAD_TESTS=0)"
    )
    for item in items:
        if "slow" in item.keywords and not run_slow:
            item.add_marker(skip_slow)
        if "dataset_download" in item.keywords and not run_download:
            item.add_marker(skip_download)
