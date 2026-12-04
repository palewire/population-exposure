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
