"""Tools for safely unpacking the ZIP files that population sources come in."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path, PurePosixPath


def _matches_requested_prefix(member: str, prefix: str) -> bool:
    """Return whether a file name inside the ZIP starts with a requested prefix."""
    return member == prefix or member.startswith((f"{prefix}.", f"{prefix}/"))


def extract_members(
    archive: Path, destination: Path, prefixes: tuple[str, ...]
) -> None:
    """Unpack only the chosen files from a ZIP file, and refuse unsafe paths.

    Args:
        archive: The ZIP file that holds the source files.
        destination: The folder to unpack the files into.
        prefixes: The start of the names of the files to keep, without file
            endings such as ``.tif``.

    Raises:
        ValueError: If none of the requested files are in the ZIP file, or if a
            requested file has a full path from the root, climbs up to a parent
            folder, or has a drive letter in its path.

    Examples:
        >>> extract_members(
        ...     Path("source.zip"), Path("extract"), ("layer",)
        ... )  # doctest: +SKIP
    """
    with zipfile.ZipFile(archive) as source:
        members = [
            name
            for name in source.namelist()
            if any(
                _matches_requested_prefix(name.replace("\\", "/"), prefix)
                for prefix in prefixes
            )
        ]
        if not members:
            raise ValueError(
                f"The ZIP file does not contain requested members (files): {archive}."
            )
        for member in members:
            member_path = PurePosixPath(member.replace("\\", "/"))
            if (
                member_path.is_absolute()
                or ".." in member_path.parts
                or any(":" in part for part in member_path.parts)
            ):
                raise ValueError(f"A file in the ZIP has an unsafe path: {member}.")
            target = destination.joinpath(*member_path.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with (
                source.open(member) as input_stream,
                target.open("wb") as output_stream,
            ):
                shutil.copyfileobj(input_stream, output_stream)
