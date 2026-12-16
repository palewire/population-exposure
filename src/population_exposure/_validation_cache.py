"""Remember facts about big population files so they are not worked out again.

Checking every cell of a world-sized population raster takes several seconds,
and fingerprinting the file takes more. Both answers stay the same until the
file changes, so they are kept in memory and in a small JSON file in the
library's cache folder. A saved answer is used only when the file's full path,
size and last-modified time (to the nanosecond) are exactly what they were when
the answer was saved. If anything about the saved record looks wrong, or the
cache folder cannot be used, the caller simply does the work again.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

from filelock import FileLock, Timeout
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError
from rasterio.io import DatasetReader

from population_exposure._raster_checks import RasterChecks

if TYPE_CHECKING:
    from population_exposure.populations._api import ResolvedPopulation

_FOLDER_NAME = "validation"
_LOCK_SECONDS = 2.0
_SHA256_PATTERN = r"^[0-9a-f]{64}$"

PopulationTotal = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]
"""A plain number that is zero or more. Not text, True or False, infinity or NaN."""
_TOTAL_CHECKER: TypeAdapter[float] = TypeAdapter(PopulationTotal)


@dataclass(frozen=True, slots=True)
class FileKey:
    """What identifies one version of one file on disk.

    Attributes:
        path: The full path with links and ``..`` resolved.
        size_bytes: The file size.
        mtime_ns: The last-modified time in nanoseconds.
        ctime_ns: The time the file's details last changed, in nanoseconds.
            Unlike the modified time, a program cannot set it back.
        device: The number of the disk the file is on.
        inode: The file's number on that disk. A replaced file gets a new one.
    """

    path: str
    size_bytes: int
    mtime_ns: int
    ctime_ns: int = 0
    device: int = 0
    inode: int = 0

    @classmethod
    def from_path(cls, path: str | os.PathLike[str]) -> FileKey | None:
        """Describe the current version of a local file.

        Args:
            path: A path that may or may not be a real file on this computer.

        Returns:
            The file's key, or None if the path is not a regular file (for
            example, the name of an in-memory raster).

        Examples:
            >>> FileKey.from_path("/vsimem/not-a-real-file.tif") is None
            True
        """
        try:
            resolved = Path(path).resolve()
            stat = resolved.stat()
        except (OSError, RuntimeError, ValueError):
            return None
        if not resolved.is_file():
            return None
        return cls(
            str(resolved),
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
            stat.st_dev,
            stat.st_ino,
        )

    @property
    def record_name(self) -> str:
        """The file name of this key's saved record.

        Returns:
            A ``.json`` name made from a fingerprint of the full path.

        Examples:
            >>> FileKey("/a.tif", 1, 2).record_name.endswith(".json")
            True
        """
        digest = hashlib.sha256(self.path.encode("utf-8", "surrogateescape"))
        return f"{digest.hexdigest()}.json"


class ValidationRecord(BaseModel):
    """The saved JSON record for one version of one file.

    Anything that does not fit exactly (wrong types, a negative or infinite
    total, a fingerprint that is not 64 hexadecimal characters, a missing
    path, size or time, or extra fields) is rejected, and the caller then
    does the work again.

    Attributes:
        path: The full path the facts were saved for.
        size_bytes: The file size when the facts were saved.
        mtime_ns: The last-modified time in nanoseconds when they were saved.
        ctime_ns: The time the file's details last changed, when saved.
        device: The disk number when saved.
        inode: The file's number on that disk when saved.
        population_total: The total of the population values, if known.
        sha256: The file's SHA-256 fingerprint, if known.

    Examples:
        >>> ValidationRecord.for_key(FileKey("/a.tif", 1, 2), {}).sha256 is None
        True
    """

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    path: str
    size_bytes: int
    mtime_ns: int
    ctime_ns: int
    device: int
    inode: int
    population_total: PopulationTotal | None = None
    sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)] | None = None

    @staticmethod
    def clean_total(value: object) -> float | None:
        """Return a value as a float if it is a usable population total.

        Args:
            value: Any value, such as a number read from a receipt.

        Returns:
            The total as a float, or None if it is text, True or False,
            negative, infinite, NaN, or too big for a float.

        Examples:
            >>> ValidationRecord.clean_total(10)
            10.0
            >>> ValidationRecord.clean_total(float("inf")) is None
            True
            >>> ValidationRecord.clean_total(True) is None
            True
            >>> ValidationRecord.clean_total(10**400) is None
            True
        """
        try:
            return _TOTAL_CHECKER.validate_python(value)
        except (ValidationError, OverflowError):
            return None

    @classmethod
    def for_key(cls, key: FileKey, facts: dict[str, object]) -> ValidationRecord:
        """Build the record for a file version from the facts known about it.

        Args:
            key: The file's key.
            facts: ``population_total`` and/or ``sha256``.

        Returns:
            The checked record.

        Examples:
            >>> ValidationRecord.for_key(FileKey("/a.tif", 1, 2), {}).size_bytes
            1
        """
        return cls.model_validate(
            {
                "path": key.path,
                "size_bytes": key.size_bytes,
                "mtime_ns": key.mtime_ns,
                "ctime_ns": key.ctime_ns,
                "device": key.device,
                "inode": key.inode,
                **facts,
            }
        )

    def facts(self) -> dict[str, object]:
        """Return just the saved facts, leaving out the ones not known.

        Returns:
            A dictionary that may hold ``population_total`` and ``sha256``.

        Examples:
            >>> ValidationRecord.for_key(FileKey("/a", 1, 2), {}).facts()
            {}
        """
        found = {"population_total": self.population_total, "sha256": self.sha256}
        return {name: value for name, value in found.items() if value is not None}


class ValidationCache:
    """Saved facts about population files, kept in memory and in the cache folder.

    Each instance has its own memory. Most code should use ``default()``, so
    that every call in a program shares one memory. Problems with the cache
    folder never raise: the caller just does the work again.

    Args:
        folder: Where the records are saved. If None, a ``validation`` folder
            inside the library's cache folder, looked up each time it is used.

    Examples:
        >>> ValidationCache(Path("records")).lookup(FileKey("/a.tif", 1, 1))
        {}
    """

    _default: ValidationCache | None = None

    def __init__(self, folder: Path | None = None) -> None:
        """Start with an empty memory.

        Args:
            folder: Where the records are saved, or None for the usual place.

        Examples:
            >>> ValidationCache(Path("records")).folder.name
            'records'
        """
        self._folder = folder
        self._memory: dict[FileKey, dict[str, object]] = {}

    @classmethod
    def default(cls) -> ValidationCache:
        """Return the one cache that the library shares, making it if needed.

        Returns:
            The shared cache.

        Examples:
            >>> ValidationCache.default() is ValidationCache.default()
            True
        """
        if cls._default is None:
            cls._default = cls()
        return cls._default

    @property
    def folder(self) -> Path:
        """The folder that holds the records. It may not exist yet.

        Returns:
            The folder path.

        Examples:
            >>> ValidationCache().folder.name
            'validation'
        """
        if self._folder is not None:
            return self._folder
        # Imported here because the populations package imports raster code.
        from population_exposure.populations._cache import Cache

        return Cache.resolve().root / _FOLDER_NAME

    def forget_memory(self) -> None:
        """Empty the memory, leaving the saved records alone.

        Returns:
            None.

        Examples:
            >>> ValidationCache().forget_memory()
        """
        self._memory.clear()

    def lookup(self, key: FileKey) -> dict[str, object]:
        """Return the saved facts for this exact version of a file.

        Args:
            key: The file's key.

        Returns:
            A dictionary that may hold ``population_total`` (a float) and
            ``sha256`` (text). It is empty if nothing usable was saved.

        Examples:
            >>> ValidationCache(Path("records")).lookup(FileKey("/a.tif", 1, 1))
            {}
        """
        if key in self._memory:
            return dict(self._memory[key])
        facts = self._read_record(key)
        if facts:
            self._memory[key] = facts
        return dict(facts)

    def remember(self, key: FileKey, **facts: object) -> None:
        """Save facts about this exact version of a file, in memory and on disk.

        Facts that cannot be saved to disk are still kept in memory.

        Args:
            key: The file's key.
            **facts: The facts to add, ``population_total`` and/or ``sha256``.

        Returns:
            None.

        Examples:
            >>> cache = ValidationCache(Path("records"))
            >>> cache.remember(
            ...     FileKey("/a.tif", 1, 1), population_total=1.0
            ... )  # doctest: +SKIP
        """
        try:
            folder = self.folder
            folder.mkdir(parents=True, exist_ok=True)
            with FileLock(folder / ".lock", timeout=_LOCK_SECONDS):
                merged = self._read_record(key)
                merged.update(facts)
                self._memory[key] = merged
                self._write_record(key, merged)
        except (OSError, Timeout, ValueError):
            self._memory[key] = {**self._memory.get(key, {}), **facts}

    def sha256_for(self, path: Path) -> str:
        """Return a file's SHA-256 fingerprint, reusing one worked out earlier.

        A saved fingerprint is used only if the file's full path, size and
        modification time are unchanged.

        Args:
            path: Path to a local file.

        Returns:
            The fingerprint as 64 lowercase hexadecimal characters.

        Examples:
            >>> ValidationCache.default().sha256_for(Path("a.tif"))  # doctest: +SKIP
            'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'
        """
        from population_exposure.populations._http import sha256_file

        key = FileKey.from_path(path)
        if key is not None:
            saved = self.lookup(key).get("sha256")
            if isinstance(saved, str):
                return saved
        digest = sha256_file(path)
        if key is not None:
            self.remember(key, sha256=digest)
        return digest

    def _read_record(self, key: FileKey) -> dict[str, object]:
        """Read the saved facts for a file, trusting nothing that does not match.

        Args:
            key: The file's key.

        Returns:
            The usable facts, or an empty dictionary if the record is missing,
            unreadable, or describes a different version of the file.

        Examples:
            >>> cache = ValidationCache(Path("records"))
            >>> cache._read_record(FileKey("/a.tif", 1, 1))
            {}
        """
        try:
            text = (self.folder / key.record_name).read_text(encoding="utf-8")
            record = ValidationRecord.model_validate_json(text)
        except (OSError, ValueError):
            return {}
        if (
            record.path,
            record.size_bytes,
            record.mtime_ns,
            record.ctime_ns,
            record.device,
            record.inode,
        ) != (
            key.path,
            key.size_bytes,
            key.mtime_ns,
            key.ctime_ns,
            key.device,
            key.inode,
        ):
            return {}
        return record.facts()

    def _write_record(self, key: FileKey, facts: dict[str, object]) -> None:
        """Save a record by writing a temporary file and then swapping it in.

        Args:
            key: The file's key.
            facts: The facts to save.

        Returns:
            None. Errors from writing the file are left for the caller.

        Examples:
            >>> cache = ValidationCache(Path("records"))
            >>> cache._write_record(FileKey("/a.tif", 1, 2), {})  # doctest: +SKIP
        """
        record = ValidationRecord.for_key(key, facts)
        folder = self.folder
        descriptor, temporary = tempfile.mkstemp(dir=folder, suffix=".partial")
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                output.write(record.model_dump_json(exclude_none=True))
            Path(temporary).replace(folder / key.record_name)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise


class PopulationCheck:
    """Decides where the total of a population raster comes from.

    The quick checks always run. The slow read of every cell is skipped when
    the total is already known for this exact version of the file: either from
    a verified receipt, or from an earlier check of a local GeoTIFF with the
    same full path, size and modification time. Rasters with no stable file on
    disk (such as in-memory rasters) are always read in full, and so are
    GeoTIFFs with other files beside them (such as a ``.msk`` mask or
    ``.aux.xml`` file), because those can change without changing the GeoTIFF.
    A raster that fails the check is never remembered as valid.

    Args:
        cache: Where saved totals are kept. Defaults to the shared cache.

    Examples:
        >>> PopulationCheck().cache is ValidationCache.default()
        True
    """

    def __init__(self, cache: ValidationCache | None = None) -> None:
        """Choose the cache to use.

        Args:
            cache: Where saved totals are kept, or None for the shared cache.

        Examples:
            >>> PopulationCheck(ValidationCache()).cache.folder.name
            'validation'
        """
        self.cache = cache if cache is not None else ValidationCache.default()

    @staticmethod
    def identify(resolved: ResolvedPopulation) -> FileKey | None:
        """Describe the population file just before it is opened.

        Call this before opening the raster and hand the answer to ``total``.
        That way a file replaced between the two steps is noticed.

        Args:
            resolved: The result of ``ResolvedPopulation.from_input``.

        Returns:
            The key of the local file, or None for an open reader or anything
            that is not a regular file.

        Examples:
            >>> from population_exposure.populations._api import ResolvedPopulation
            >>> missing = ResolvedPopulation(Path("/none.tif"), {})
            >>> PopulationCheck.identify(missing) is None
            True
        """
        if isinstance(resolved.source, DatasetReader):
            return None
        return FileKey.from_path(resolved.source)

    def total(
        self,
        reader: DatasetReader,
        resolved: ResolvedPopulation,
        seen: FileKey | None = None,
    ) -> float:
        """Check a population raster for an assignment and return its total.

        Args:
            reader: The open population raster.
            resolved: The result of ``ResolvedPopulation.from_input``. A saved total
                from the cache or a receipt is neither used nor recorded when
                the caller opened the reader, because the file on disk may
                have been replaced while the reader stayed open. The one
                exception is a total the caller already vouches for, held in
                ``known_total``. A ``PopulationGrid`` sets it after checking
                the file once, and that total is used even though the grid
                gives an open reader.
            seen: The file's key from ``identify``, taken before the raster
                was opened. A saved total is neither used nor recorded unless
                the file still has this key.

        Returns:
            The sum of all the population values that are not no-data. A raster
            that is not a valid population raster raises the same
            ``ValueError`` that ``RasterChecks.validate_population`` does.

        Examples:
            >>> PopulationCheck().total(reader, resolved, seen)  # doctest: +SKIP
            10.0
        """
        RasterChecks(reader).check_structure()
        if resolved.known_total is not None:
            return resolved.known_total
        key = None
        if not isinstance(resolved.source, DatasetReader) and len(reader.files) == 1:
            receipt_total = resolved.receipt_total()
            if receipt_total is not None:
                return receipt_total
            if reader.driver == "GTiff" and seen is not None:
                key = FileKey.from_path(reader.name)
                if key != seen:
                    key = None
        if key is not None:
            saved = self.cache.lookup(key).get("population_total")
            if isinstance(saved, float):
                return saved
        total = RasterChecks(reader).scan_values()
        # Remember the answer only if the file did not change while it was read.
        if (
            key is not None
            and ValidationRecord.clean_total(total) is not None
            and FileKey.from_path(key.path) == key
        ):
            self.cache.remember(key, population_total=total)
        return total
