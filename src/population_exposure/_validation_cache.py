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
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

from filelock import FileLock, Timeout

_FOLDER_NAME = "validation"
_LOCK_SECONDS = 2.0
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_memory: dict[FileKey, dict[str, object]] = {}


@dataclass(frozen=True, slots=True)
class FileKey:
    """What identifies one version of one file on disk.

    Attributes:
        path: The full path with links and ``..`` resolved.
        size_bytes: The file size.
        mtime_ns: The last-modified time in nanoseconds.
    """

    path: str
    size_bytes: int
    mtime_ns: int


def key_for_path(path: str | os.PathLike[str]) -> FileKey | None:
    """Describe the current version of a local file.

    Args:
        path: A path that may or may not be a real file on this computer.

    Returns:
        The file's key, or None if the path is not a regular file (for example,
        the name of an in-memory raster).

    Examples:
        >>> key_for_path("/vsimem/not-a-real-file.tif") is None
        True
    """
    try:
        resolved = Path(path).resolve()
        stat = resolved.stat()
    except (OSError, RuntimeError, ValueError):
        return None
    if not resolved.is_file():
        return None
    return FileKey(str(resolved), stat.st_size, stat.st_mtime_ns)


def lookup(key: FileKey) -> dict[str, object]:
    """Return the saved facts for this exact version of a file.

    Args:
        key: The file's key.

    Returns:
        A dictionary that may hold ``population_total`` (a float) and
        ``sha256`` (text). It is empty if nothing usable was saved.

    Examples:
        >>> lookup(FileKey("/nowhere/file.tif", 1, 1))
        {}
    """
    if key in _memory:
        return dict(_memory[key])
    facts = _read_record(key)
    if facts:
        _memory[key] = facts
    return dict(facts)


def remember(key: FileKey, **facts: object) -> None:
    """Save facts about this exact version of a file, in memory and on disk.

    Facts that cannot be saved to disk are still kept in memory. Problems with
    the cache folder never raise.

    Args:
        key: The file's key.
        **facts: The facts to add, ``population_total`` and/or ``sha256``.

    Returns:
        None.

    Examples:
        >>> remember(FileKey("/a.tif", 1, 1), population_total=1.0)  # doctest: +SKIP
    """
    try:
        folder = _folder()
        folder.mkdir(parents=True, exist_ok=True)
        with FileLock(folder / ".lock", timeout=_LOCK_SECONDS):
            merged = _read_record(key)
            merged.update(facts)
            _memory[key] = merged
            _write_record(folder, key, merged)
    except (OSError, Timeout, ValueError):
        _memory[key] = {**_memory.get(key, {}), **facts}


def total_is_usable(value: object) -> bool:
    """Say whether a value is a plain, finite, non-negative number.

    Args:
        value: Any value.

    Returns:
        True for a real number that is zero or more. False for text, True or
        False, infinity and NaN.

    Examples:
        >>> total_is_usable(10.5), total_is_usable(float("inf")), total_is_usable(True)
        (True, False, False)
        >>> total_is_usable(10**400)
        False
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        number = float(value)
    except OverflowError:
        return False
    return math.isfinite(number) and number >= 0


def _folder() -> Path:
    """Return the folder that holds the records, inside the library's cache folder.

    Returns:
        The folder path. It may not exist yet.

    Examples:
        >>> _folder().name
        'validation'
    """
    # Imported here because the populations package itself imports raster code.
    from population_exposure.populations._cache import cache_root

    return cache_root(None) / _FOLDER_NAME


def _record_path(folder: Path, key: FileKey) -> Path:
    """Return where the record for one file is saved.

    Args:
        folder: The folder that holds the records.
        key: The file's key.

    Returns:
        A path named after a fingerprint of the file's full path.

    Examples:
        >>> _record_path(Path("v"), FileKey("/a.tif", 1, 2)).suffix
        '.json'
    """
    name = hashlib.sha256(key.path.encode("utf-8", "surrogateescape")).hexdigest()
    return folder / f"{name}.json"


def _read_record(key: FileKey) -> dict[str, object]:
    """Read the saved facts for a file, trusting nothing that does not match.

    Args:
        key: The file's key.

    Returns:
        The usable facts, or an empty dictionary if the record is missing,
        unreadable, or describes a different version of the file.

    Examples:
        >>> _read_record(FileKey("/nowhere/file.tif", 1, 1))
        {}
    """
    try:
        path = _record_path(_folder(), key)
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    if (
        data.get("path") != key.path
        or data.get("size_bytes") != key.size_bytes
        or data.get("mtime_ns") != key.mtime_ns
    ):
        return {}
    facts: dict[str, object] = {}
    total = data.get("population_total")
    if isinstance(total, (int, float)) and total_is_usable(total):
        facts["population_total"] = float(total)
    sha256 = data.get("sha256")
    if isinstance(sha256, str) and _SHA256_PATTERN.fullmatch(sha256):
        facts["sha256"] = sha256
    return facts


def _write_record(folder: Path, key: FileKey, facts: dict[str, object]) -> None:
    """Save a record by writing a temporary file and then swapping it in.

    Args:
        folder: The folder that holds the records.
        key: The file's key.
        facts: The facts to save.

    Returns:
        None. Errors from writing the file are left for the caller to handle.

    Examples:
        >>> _write_record(Path("v"), FileKey("/a.tif", 1, 2), {})  # doctest: +SKIP
    """
    record = {
        "path": key.path,
        "size_bytes": key.size_bytes,
        "mtime_ns": key.mtime_ns,
        **facts,
    }
    descriptor, temporary = tempfile.mkstemp(dir=folder, suffix=".partial")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(record, output, allow_nan=False, sort_keys=True)
        Path(temporary).replace(_record_path(folder, key))
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
