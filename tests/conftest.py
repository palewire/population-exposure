"""Shared test setup."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from population_exposure._validation_cache import ValidationCache

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def isolated_validation_cache(
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep every test's saved validation records away from the real cache folder."""
    folder: Path = tmp_path_factory.mktemp("cache")
    monkeypatch.setenv("POPULATION_EXPOSURE_CACHE_DIR", str(folder))
    ValidationCache.default().forget_memory()


@pytest.fixture(autouse=True)
def instant_download_retries(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Skip the real waits between download retries, and record them instead."""
    from population_exposure.populations import _api

    waits: list[float] = []
    monkeypatch.setattr(_api, "_sleep", waits.append)
    return waits
