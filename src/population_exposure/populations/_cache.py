"""Where downloaded rasters are stored on disk, and the JSON receipts saved beside them."""

from __future__ import annotations

import json
import math
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from filelock import FileLock, Timeout
from platformdirs import user_cache_path

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping
    from contextlib import AbstractContextManager

    from population_exposure.populations._models import SelectionInfo
    from population_exposure.populations._sources import SourceSpec

CACHE_ENV = "POPULATION_EXPOSURE_CACHE_DIR"
OFFLINE_ENV = "POPULATION_EXPOSURE_OFFLINE"
_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off", ""})
_LOCK_TIMEOUT_SECONDS = 300


@dataclass(frozen=True, slots=True)
class CacheLock:
    """A lock file that stops two processes from changing one cache folder at once.

    Attributes:
        path: The lock file.

    Examples:
        >>> CacheLock(Path("cache/.lock")).path.name
        '.lock'
    """

    path: Path

    @contextmanager
    def hold(self, timeout_message: str) -> Generator[None]:
        """Hold the lock until the block ends.

        Args:
            timeout_message: The error text to use if the lock is not freed in
                time.

        Yields:
            Nothing. The lock is held until the block ends.

        Raises:
            ValueError: If another process holds the lock for too long.

        Examples:
            >>> with CacheLock(Path("cache/.lock")).hold(
            ...     "Timed out."
            ... ):  # doctest: +SKIP
            ...     pass
        """
        try:
            with FileLock(self.path, timeout=_LOCK_TIMEOUT_SECONDS):
                yield
        except Timeout as error:
            raise ValueError(timeout_message) from error


@dataclass(frozen=True, slots=True)
class CacheEntry:
    """All the file paths used to store one downloaded yearly raster.

    Attributes:
        directory: The folder for this year.
        raster: The raster file.
        receipt: The JSON receipt saved beside the raster.
        partial: A temporary file used while a download is in progress.
        lock: A file that stops two downloads from using the folder at once.
    """

    directory: Path
    raster: Path
    receipt: Path
    partial: Path
    lock: Path

    @property
    def stored_receipt(self) -> Receipt:
        """Return the receipt that belongs to this entry's raster.

        Returns:
            The receipt, which may or may not exist on disk yet.

        Examples:
            >>> entry = Cache(Path("cache")).entry(WORLDPOP, 2020)  # doctest: +SKIP
            >>> entry.stored_receipt.raster == entry.raster  # doctest: +SKIP
            True
        """
        return Receipt(self.raster, self.receipt)

    def locked(self, selection: str) -> AbstractContextManager[None]:
        """Hold this entry's lock, so two processes never change it at once.

        Args:
            selection: The ``source:year`` choice, used in the error message.

        Returns:
            A context manager that holds the lock until its block ends.

        Examples:
            >>> with entry.locked("worldpop-global-1km:2020"):  # doctest: +SKIP
            ...     pass
        """
        return CacheLock(self.lock).hold(
            f"Timed out waiting for another process to finish {selection!r}."
        )


@dataclass(frozen=True, slots=True)
class Cache:
    """The folder where downloads are stored, and the paths inside it.

    Attributes:
        root: The cache folder.

    Examples:
        >>> Cache(Path("cache")).root.name
        'cache'
    """

    root: Path

    @classmethod
    def resolve(cls, override: str | os.PathLike[str] | None = None) -> Cache:
        """Pick the cache folder.

        The folder is the one passed in, or else the one named by the
        ``POPULATION_EXPOSURE_CACHE_DIR`` environment variable, or else the
        standard cache folder for your computer.

        Args:
            override: A folder chosen by the caller, or None.

        Returns:
            The cache.

        Examples:
            >>> Cache.resolve("~/example").root.name
            'example'
        """
        if override is not None:
            return cls(Path(override).expanduser())
        configured = os.environ.get(CACHE_ENV)
        if configured:
            return cls(Path(configured).expanduser())
        return cls(user_cache_path("population-exposure", appauthor=False))

    def entry(self, source: SourceSpec, year: int) -> CacheEntry:
        """Return the file paths for one source, release and year.

        Args:
            source: The population source.
            year: The reference year.

        Returns:
            The paths, grouped by source, release and year.

        Examples:
            >>> Cache(Path("cache")).entry  # doctest: +SKIP
        """
        directory = self.source_directory(source) / str(year)
        raster = directory / source.filename_template.format(year=year)
        return CacheEntry(
            directory=directory,
            raster=raster,
            receipt=raster.with_suffix(f"{raster.suffix}.json"),
            partial=directory / f"{raster.name}.partial",
            lock=directory / ".lock",
        )

    def source_directory(self, source: SourceSpec) -> Path:
        """Return the folder shared by every year of one release of a source.

        Args:
            source: The population source.

        Returns:
            The folder path.

        Examples:
            >>> Cache(Path("cache")).source_directory  # doctest: +SKIP
        """
        release = re.sub(r"[^a-z0-9]+", "-", source.release.lower()).strip("-")
        return self.root / source.source_id / release


def offline_enabled(value: bool | None) -> bool:
    """Decide whether offline mode is on.

    Args:
        value: True or False to set it directly, or None to read the
            ``POPULATION_EXPOSURE_OFFLINE`` environment variable.

    Returns:
        True if offline mode is on, otherwise False.

    Raises:
        TypeError: If ``value`` is not True, False or None.
        ValueError: If the environment variable has a value that is not recognized.

    Examples:
        >>> offline_enabled(True)
        True
        >>> offline_enabled(False)
        False
    """
    if value is not None:
        if not isinstance(value, bool):
            raise TypeError("offline must be True, False or None.")
        return value
    configured = os.environ.get(OFFLINE_ENV, "").strip().lower()
    if configured in _TRUTHY:
        return True
    if configured in _FALSY:
        return False
    raise ValueError(
        f"{OFFLINE_ENV} must be one of: 1, 0, true, false, yes, no, on, off."
    )


# Receipt entries that are copied into the ``attrs`` of an assignment result.
_RESULT_KEYS = (
    "selection",
    "source_id",
    "release",
    "year",
    "doi",
    "citation",
    "license",
    "units",
    "population_meaning",
    "local_path",
    "local_sha256",
    "processing_note",
    "observed",
)


@dataclass(frozen=True, slots=True)
class Receipt:
    """The JSON receipt saved beside a downloaded raster.

    Attributes:
        raster: Path to the raster file that the receipt describes.
        path: Path to the JSON receipt.

    Examples:
        >>> Receipt(Path("a.tif"), Path("a.tif.json")).path.name
        'a.tif.json'
    """

    raster: Path
    path: Path

    def verified(self, *, selection: str | None) -> dict[str, object] | None:
        """Return receipt data only if the local file is still the one it describes.

        Args:
            selection: The selection text the receipt must match, or None to
                accept any selection.

        Returns:
            The receipt contents if the raster and the receipt both exist and
            still agree. Otherwise None.

        Examples:
            >>> Receipt(Path("missing.tif"), Path("missing.tif.json")).verified(
            ...     selection=None
            ... ) is None
            True
        """
        data = self._read()
        if data is None:
            return None
        if selection is not None and data.get("selection") != selection:
            return None
        sha256 = data.get("local_sha256")
        if not isinstance(sha256, str) or re.fullmatch(r"[0-9a-f]{64}", sha256) is None:
            return None
        if not self._matches_file(data):
            return None
        return data

    def write(
        self,
        *,
        info: SelectionInfo,
        sha256: str,
        observed: Mapping[str, object],
        processing_note: str,
        source_file_sha256: str | None = None,
    ) -> dict[str, object]:
        """Write the receipt for a raster that has already been checked.

        Args:
            info: Facts about the selection from the catalog.
            sha256: SHA-256 fingerprint of the raster file.
            observed: Facts read straight from the raster.
            processing_note: A plain note on how the file was obtained.
            source_file_sha256: Fingerprint of the larger source file the
                raster was made from, if any.

        Returns:
            The receipt data, exactly as written to disk.

        Raises:
            TypeError: If the receipt data cannot be turned into a dictionary.

        Examples:
            >>> receipt.write(
            ...     info=info,
            ...     sha256="0" * 64,
            ...     observed={},
            ...     processing_note="Example.",
            ... )  # doctest: +SKIP
        """
        stat = self.raster.stat()
        data: dict[str, object] = {
            "selection": info.selection,
            "source_id": info.source_id,
            "release": info.release,
            "year": info.year,
            "publisher": info.publisher,
            "official_url": info.official_url,
            "landing_page": info.landing_page,
            "retrieved_at": datetime.now(UTC).isoformat(),
            "local_path": str(self.raster.resolve()),
            "local_sha256": sha256,
            "local_size_bytes": stat.st_size,
            "_verified_mtime_ns": stat.st_mtime_ns,
            "_verified_ctime_ns": stat.st_ctime_ns,
            "_verified_device": stat.st_dev,
            "_verified_inode": stat.st_ino,
            "observed": dict(observed),
            "units": info.units,
            "population_meaning": info.meaning,
            "license": info.license,
            "citation": info.citation,
            "doi": info.doi,
            "processing_note": processing_note,
        }
        if source_file_sha256 is not None:
            data["source_file_sha256"] = source_file_sha256
        safe_value = self.json_safe(data)
        if not isinstance(safe_value, dict):  # pragma: no cover
            raise TypeError("Receipt data must be a dictionary.")
        safe_data: dict[str, object] = dict(safe_value)
        self._save(safe_data)
        return safe_data

    @staticmethod
    def assignment_metadata(receipt: Mapping[str, object]) -> dict[str, object]:
        """Return the receipt facts that go into the ``attrs`` of an assignment result.

        Args:
            receipt: The full receipt data.

        Returns:
            A new dictionary with only the receipt entries meant for results.

        Examples:
            >>> Receipt.assignment_metadata({"year": 2020, "local_size_bytes": 5})
            {'year': 2020}
        """
        return {key: receipt[key] for key in _RESULT_KEYS if key in receipt}

    @staticmethod
    def json_safe(value: object) -> object:
        """Change nested values so they can be saved as strict JSON.

        Args:
            value: Any value. It may be a dictionary, list or tuple holding
                numbers that JSON cannot store (NaN or infinity).

        Returns:
            The same structure, with NaN and infinity replaced by text,
            dictionary keys changed to text, and tuples changed to lists.

        Examples:
            >>> Receipt.json_safe({"a": float("nan"), "b": (1, float("inf"))})
            {'a': 'NaN', 'b': [1, 'Infinity']}
        """
        if isinstance(value, float) and not math.isfinite(value):
            if math.isnan(value):
                return "NaN"
            return "Infinity" if value > 0 else "-Infinity"
        if isinstance(value, dict):
            return {str(key): Receipt.json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [Receipt.json_safe(item) for item in value]
        return value

    def _read(self) -> dict[str, object] | None:
        """Read the receipt file, if both files exist and it holds a dictionary.

        Returns:
            The receipt contents, or None.

        Examples:
            >>> Receipt(Path("a.tif"), Path("a.tif.json"))._read() is None
            True
        """
        if not self.raster.is_file() or not self.path.is_file():
            return None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict) or not all(isinstance(key, str) for key in data):
            return None
        return dict(data)

    def _matches_file(self, data: Mapping[str, object]) -> bool:
        """Say whether the raster on disk is still the file the receipt recorded.

        Args:
            data: The receipt contents.

        Returns:
            True if size, times, device and inode all match.

        Examples:
            >>> Receipt(Path("a.tif"), Path("a.tif.json"))._matches_file(
            ...     {}
            ... )  # doctest: +SKIP
            False
        """
        try:
            stat = self.raster.stat()
        except OSError:  # pragma: no cover - file removed between checks
            return False
        return (
            data.get("local_size_bytes") == stat.st_size
            and data.get("_verified_mtime_ns") == stat.st_mtime_ns
            and data.get("_verified_ctime_ns") == stat.st_ctime_ns
            and data.get("_verified_device") == stat.st_dev
            and data.get("_verified_inode") == stat.st_ino
        )

    def _save(self, data: Mapping[str, object]) -> None:
        """Save the receipt through a temporary file, so it is never half written.

        Args:
            data: The receipt contents, already safe for strict JSON.

        Examples:
            >>> receipt._save({})  # doctest: +SKIP
        """
        temporary = self.path.with_suffix(f"{self.path.suffix}.partial")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with temporary.open("w", encoding="utf-8") as output:
            json.dump(data, output, allow_nan=False, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(self.path)
