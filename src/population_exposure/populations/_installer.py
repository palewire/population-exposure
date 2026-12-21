"""Move a checked raster and its receipt into the cache, and undo it if that fails."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from population_exposure.populations._cache import Receipt
from population_exposure.populations._deliveries import remove_if_file

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from population_exposure.populations._models import SelectionInfo

_COMPANION_SUFFIXES = (".msk", ".aux.xml", ".ovr", ".ovr.aux.xml")


@dataclass(slots=True)
class Installer:
    """Put a new file and its receipt in place, keeping the old ones until it works.

    Any file already at the destination is set aside first. If something goes
    wrong, the new files are removed and the old ones are put back.

    Attributes:
        final_path: Where the file should end up.
        receipt_path: Where the receipt should end up.

    Examples:
        >>> from pathlib import Path
        >>> Installer(Path("a.tif"), Path("a.tif.json")).final_path.name
        'a.tif'
    """

    final_path: Path
    receipt_path: Path
    _set_aside: list[tuple[Path, Path]] = field(default_factory=list, init=False)

    def install(
        self,
        staged_path: Path,
        *,
        info: SelectionInfo,
        sha256: str,
        observed: Mapping[str, object],
        processing_note: str,
        source_file_sha256: str | None = None,
    ) -> dict[str, object]:
        """Move a new file into place with its receipt, and undo it if that fails.

        Args:
            staged_path: The checked file that is waiting to be moved into
                place.
            info: Facts about the chosen source and year.
            sha256: The SHA-256 fingerprint of the file.
            observed: Facts read directly from the raster.
            processing_note: A note on how the file was obtained.
            source_file_sha256: The SHA-256 fingerprint of the larger source
                file the raster was worked out from, if any.

        Returns:
            The receipt data that was written.

        Raises:
            OSError: If a file cannot be moved or the receipt cannot be
                written. The earlier files are put back first.

        Examples:
            >>> installer.install(
            ...     partial,
            ...     info=selected,
            ...     sha256="0" * 64,
            ...     observed={},
            ...     processing_note="Example.",
            ... )  # doctest: +SKIP
        """
        self._set_aside.clear()
        for path in (self.final_path, self.receipt_path):
            remove_if_file(self._backup_of(path))
        self._remove_stale_companions()
        try:
            for path in (self.final_path, self.receipt_path):
                self._move_to_backup(path)
            staged_path.replace(self.final_path)
            receipt = Receipt(self.final_path, self.receipt_path).write(
                info=info,
                sha256=sha256,
                observed=observed,
                processing_note=processing_note,
                source_file_sha256=source_file_sha256,
            )
        except OSError:
            self._undo()
            raise
        for _, backup in self._set_aside:
            remove_if_file(backup)
        return receipt

    def _remove_stale_companions(self) -> None:
        """Delete mask and metadata files left beside the raster by an earlier file.

        GDAL reads these next to the GeoTIFF, so a leftover one could change the
        population without changing the raster's fingerprint.

        Examples:
            >>> installer._remove_stale_companions()  # doctest: +SKIP
        """
        for suffix in _COMPANION_SUFFIXES:
            remove_if_file(self.final_path.with_name(f"{self.final_path.name}{suffix}"))

    @staticmethod
    def _backup_of(path: Path) -> Path:
        """Return where a file is kept while it is being replaced.

        Args:
            path: The file being replaced.

        Returns:
            The same name with ``.backup`` added.

        Examples:
            >>> from pathlib import Path
            >>> Installer._backup_of(Path("a.tif")).name
            'a.tif.backup'
        """
        return path.with_name(f"{path.name}.backup")

    def _move_to_backup(self, path: Path) -> None:
        """Set an existing file aside, and remember it so it can be put back.

        Args:
            path: The file to set aside, if it exists.

        Examples:
            >>> installer._move_to_backup(path)  # doctest: +SKIP
        """
        if path.is_file():
            backup = self._backup_of(path)
            path.replace(backup)
            self._set_aside.append((path, backup))

    def _undo(self) -> None:
        """Remove the new files and put the old ones back.

        Examples:
            >>> installer._undo()  # doctest: +SKIP
        """
        remove_if_file(self.final_path)
        remove_if_file(self.receipt_path)
        remove_if_file(
            self.receipt_path.with_suffix(f"{self.receipt_path.suffix}.partial")
        )
        for original, backup in self._set_aside:
            backup.replace(original)
