"""A small file downloader that saves as it goes and can pick up an interrupted download."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from typing import TYPE_CHECKING, Protocol, cast
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import (
    HTTPRedirectHandler,
    Request,
    build_opener,
)

if TYPE_CHECKING:
    from email.message import Message
    from http.client import HTTPMessage
    from pathlib import Path
    from typing import IO

_CHUNK_SIZE = 1024 * 1024
_CONTENT_RANGE = re.compile(r"bytes (?P<start>[0-9]+)-[0-9]+/(?P<total>[0-9]+)")
_USER_AGENT = "population-exposure/0.1"
_SIZE_NOT_ALLOWED = "The server reported a file size outside the allowed verified size."


class _Response(Protocol):
    """The parts of a web response that the downloader and its tests use."""

    headers: Message
    status: int

    def read(self, size: int = -1) -> bytes: ...

    def close(self) -> None: ...

    def __enter__(self) -> _Response: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: object,
    ) -> bool | None: ...


class _SafeRedirectHandler(HTTPRedirectHandler):
    """Never send login details to another website, or over plain HTTP, on a redirect."""

    def redirect_request(
        self,
        req: Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> Request | None:
        """Return the redirected request, without login details if the address changed.

        The token stays only when the scheme, host and port are all unchanged,
        so a redirect to plain HTTP on the same host does not send it unencrypted.

        Args:
            req: The request being redirected.
            fp: The redirect response's body.
            code: The redirect's HTTP status.
            msg: The redirect's status message.
            headers: The redirect response's headers.
            newurl: The address the server redirected to.

        Returns:
            The request to send next, or None to stop.

        Examples:
            >>> from http.client import HTTPMessage
            >>> from io import BytesIO
            >>> request = Request("https://a.example/f", headers={"Authorization": "x"})
            >>> handler = _SafeRedirectHandler()
            >>> moved = handler.redirect_request(
            ...     request,
            ...     BytesIO(),
            ...     302,
            ...     "Found",
            ...     HTTPMessage(),
            ...     "http://a.example/f",
            ... )
            >>> moved.get_header("Authorization") is None
            True
        """
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:  # pragma: no cover - downloader uses GET and HEAD
            return None
        before, after = urlsplit(req.full_url), urlsplit(newurl)
        if (before.scheme, before.netloc) != (after.scheme, after.netloc):
            redirected.remove_header("Authorization")
        return redirected


_OPENER = build_opener(_SafeRedirectHandler())


# Server answers that usually clear up if you wait and try again.
RETRYABLE_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})


class DownloadError(ValueError):
    """A download failed because of the network or the server, not the file.

    Attributes:
        url: The web address that failed.
        reason: A short description of what went wrong.
        retryable: Whether trying again later may work.
        retry_after: Seconds the server asked to wait, or None.
        status: The HTTP status the server sent, or None.

    Examples:
        >>> error = DownloadError("https://example.com/a.tif", "connection reset")
        >>> error.retryable
        True
    """

    def __init__(
        self,
        url: str,
        reason: str,
        *,
        retryable: bool = True,
        retry_after: float | None = None,
        status: int | None = None,
    ) -> None:
        super().__init__(f"Could not download {url}: {reason}.")
        self.url = url
        self.reason = reason
        self.retryable = retryable
        self.retry_after = retry_after
        self.status = status


def download_error(url: str, error: BaseException) -> DownloadError:
    """Describe a network failure, and say whether trying again may help.

    Args:
        url: The web address that failed.
        error: The error raised while connecting or reading.

    Returns:
        The matching ``DownloadError``.

    Examples:
        >>> download_error("https://example.com/a.tif", TimeoutError()).reason
        'the connection timed out'
    """
    if isinstance(error, HTTPError):
        retryable = error.code in RETRYABLE_STATUSES
        return DownloadError(
            url,
            f"the server answered HTTP {error.code}",
            retryable=retryable,
            retry_after=_retry_after(error.headers) if retryable else None,
            status=error.code,
        )
    if isinstance(error, TimeoutError):
        return DownloadError(url, "the connection timed out")
    if isinstance(error, ConnectionResetError):
        return DownloadError(url, "the connection was reset")
    if isinstance(error, (HTTPException, ConnectionError)):
        return DownloadError(url, "the connection was cut off")
    if isinstance(error, URLError):
        return DownloadError(url, f"the server could not be reached ({error.reason})")
    return DownloadError(url, f"the connection failed ({type(error).__name__})")


def _retry_after(headers: Message | None) -> float | None:
    """Read how long a server asked to wait, in seconds.

    Args:
        headers: The response headers, or None.

    Returns:
        The wait in seconds, or None if the server gave none that can be read.

    Examples:
        >>> from email.message import Message
        >>> message = Message()
        >>> message["Retry-After"] = "30"
        >>> _retry_after(message)
        30.0
    """
    value = headers.get("Retry-After") if headers is not None else None
    if value is None:
        return None
    if value.strip().isdigit():
        return float(value.strip())
    try:
        moment = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return max(0.0, (moment - datetime.now(UTC)).total_seconds())


@dataclass(frozen=True, slots=True)
class DownloadResult:
    """What was found about a finished download.

    Attributes:
        size: The size of the file, in bytes.
        sha256: The SHA-256 fingerprint of the file.
    """

    size: int
    sha256: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Downloader:
    """Download files with one set of rules, and check each finished file.

    One ``Downloader`` holds the rules that stay the same across a download:
    the login headers, the size limits and the publisher fingerprint. Its
    methods then do the steps in order: ask whether the download can resume,
    fetch the bytes, and check the result.

    Attributes:
        max_bytes: The largest file size, in bytes, that a download may reach.
        exact_bytes: The exact file size, in bytes, that a download must have,
            or None if the size is not known in advance.
        publisher_checksum: A fingerprint from the publisher, written as
            ``algorithm:value``, that the file must match. Or None.
        headers: Extra request headers, such as login details, or None.

    Examples:
        >>> downloader = Downloader(max_bytes=1_000_000)
        >>> downloader.max_bytes
        1000000
    """

    max_bytes: int
    exact_bytes: int | None = None
    publisher_checksum: str | None = None
    headers: dict[str, str] | None = None

    @property
    def request_headers(self) -> dict[str, str]:
        """Return the headers sent with every request, including the User-Agent.

        Returns:
            The headers, with any login headers added.

        Examples:
            >>> "User-Agent" in Downloader(max_bytes=1).request_headers
            True
        """
        return {"User-Agent": _USER_AGENT, **(self.headers or {})}

    def download(self, url: str, partial_path: Path) -> DownloadResult:
        """Download one web address to a temporary file, then check the finished file.

        Args:
            url: The web address of the file to download.
            partial_path: Where to save the file while the download is in
                progress. Resume only with a publisher checksum and server
                support for byte ranges.

        Returns:
            The final size and SHA-256 fingerprint of the downloaded file.

        Raises:
            ValueError: If the network or server fails, or the download stops
                short (as a ``DownloadError``, whose ``retryable`` says whether
                trying again may help). Partial files are kept for a retry.
                Also raised if the file exceeds the size limit, has an unexpected
                size, or does not match the publisher fingerprint.

        Examples:
            >>> Downloader(max_bytes=1_000_000).download(
            ...     "https://example.com/data.tif", Path("data.tif.partial")
            ... )  # doctest: +SKIP
        """
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        offset = partial_path.stat().st_size if partial_path.is_file() else 0
        if offset > self.max_bytes:
            partial_path.unlink()
            raise ValueError(
                f"Partial download exceeds the {self.max_bytes}-byte safety limit, "
                "so the partial file was removed."
            )

        if (
            offset > 0
            and self.publisher_checksum is not None
            and self._server_supports_resume(url)
        ):
            promised = self._resume(url, partial_path, offset)
        else:
            promised = self._start_over(url, partial_path)

        self._check_size(url, partial_path, promised)
        return self._check_fingerprint(partial_path)

    def _server_supports_resume(self, url: str) -> bool:
        """Return whether the server says it can send part of a file.

        This asks the server for the file headers only, with a HEAD request.
        A busy server's answer (such as HTTP 429 or 503) raises the
        ``DownloadError`` kind of ``ValueError``, so the caller waits as asked
        and keeps the partial file.

        Args:
            url: The web address of the file.

        Returns:
            True if the server says it accepts byte ranges, otherwise False.

        Examples:
            >>> Downloader(max_bytes=1)._server_supports_resume(
            ...     "https://example.com/a.tif"
            ... )  # doctest: +SKIP
            True
        """
        request = Request(url, headers=self.request_headers, method="HEAD")  # noqa: S310
        try:
            with _open_url(request) as response:
                return response.headers.get("Accept-Ranges", "").lower() == "bytes"
        except HTTPError as error:
            if error.code in RETRYABLE_STATUSES:
                # A busy server: wait and try again rather than throwing away
                # the partial file with a fresh download.
                failure = download_error(url, error)
                raise failure from error
            return False
        except (URLError, HTTPException, OSError):
            return False

    def _resume(self, url: str, partial_path: Path, offset: int) -> int | None:
        """Pick up a download where it stopped, only if the server handles it correctly.

        Args:
            url: Address of the file to download.
            partial_path: The partly downloaded file. Its bytes are kept and
                added to.
            offset: The number of bytes already saved in ``partial_path``.

        Returns:
            The total file size the server reported. If the server did not
            allow the resume, the size reported by a fresh download instead.

        Raises:
            ValueError: If the server reports a size outside the allowed
                limits. A network or server failure raises the
                ``DownloadError`` kind.

        Examples:
            >>> Downloader(max_bytes=1_000_000)._resume(
            ...     "https://example.com/data.tif", Path("data.tif.partial"), 10
            ... )  # doctest: +SKIP
        """
        headers = {**self.request_headers, "Range": f"bytes={offset}-"}
        response = self._open(url, headers)

        match = _CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
        if (
            response.status != 206
            or match is None
            or int(match.group("start")) != offset
        ):
            response.close()
            return self._start_over(url, partial_path)

        total = int(match.group("total"))
        if not self._size_is_allowed(total):
            response.close()
            partial_path.unlink()
            raise ValueError(_SIZE_NOT_ALLOWED)
        with response:
            self._save(response, partial_path, mode="ab", starting_size=offset)
        return total

    def _start_over(self, url: str, partial_path: Path) -> int | None:
        """Start a new download. Old partial data is replaced only after the server connects.

        Args:
            url: Address of the file to download.
            partial_path: Where to save the downloaded bytes.

        Returns:
            The size the server gave in its Content-Length header, or None if
            it gave none.

        Raises:
            ValueError: If the network or server fails (as a
                ``DownloadError``), the server answers with an unexpected
                status, or the size the server gave is outside the limits. A
                helper also raises it for an invalid Content-Length.

        Examples:
            >>> Downloader(max_bytes=1_000_000)._start_over(
            ...     "https://example.com/data.tif", Path("data.tif.partial")
            ... )  # doctest: +SKIP
        """
        response = self._open(url, self.request_headers)
        if response.status != 200:
            response.close()
            raise ValueError(
                "The official download returned unexpected HTTP status "
                f"{response.status}."
            )

        try:
            promised = _content_length(response.headers)
            if promised is not None and not self._size_is_allowed(promised):
                raise ValueError(_SIZE_NOT_ALLOWED)
        except ValueError:
            response.close()
            partial_path.unlink(missing_ok=True)
            raise
        with response:
            self._save(response, partial_path, mode="wb", starting_size=0)
        return promised

    def _open(self, url: str, headers: dict[str, str]) -> _Response:
        """Send a GET request and turn network failures into ``DownloadError``.

        A network or server failure raises the ``DownloadError`` kind of
        ``ValueError``.

        Args:
            url: Address to request.
            headers: Headers to send with the request.

        Returns:
            The open response.

        Examples:
            >>> Downloader(max_bytes=1)._open(
            ...     "https://example.com", {}
            ... )  # doctest: +SKIP
        """
        request = Request(url, headers=headers, method="GET")  # noqa: S310
        try:
            return _open_url(request)
        except (HTTPError, URLError, HTTPException, OSError) as error:
            failure = download_error(url, error)
            raise failure from error

    def _size_is_allowed(self, size: int) -> bool:
        """Say whether a size the server reported fits the limits.

        Args:
            size: The file size the server reported, in bytes.

        Returns:
            True if the size is within ``max_bytes`` and matches
            ``exact_bytes`` when that is set.

        Examples:
            >>> Downloader(max_bytes=10)._size_is_allowed(5)
            True
            >>> Downloader(max_bytes=10, exact_bytes=7)._size_is_allowed(5)
            False
        """
        if size > self.max_bytes:
            return False
        return self.exact_bytes is None or size == self.exact_bytes

    def _save(
        self,
        response: _Response,
        path: Path,
        *,
        mode: str,
        starting_size: int,
    ) -> None:
        """Save the response to a file in small chunks, and keep the file if interrupted.

        A local file that cannot be written, such as on a full disk, raises its
        own ``OSError``. That is not a network problem, so it is not retried.

        Args:
            response: The open response to read from.
            path: File to write the bytes to.
            mode: How to open the file: ``"wb"`` to start over or ``"ab"`` to
                add to it.
            starting_size: The number of bytes already in the file.

        Raises:
            DownloadError: If reading from the server is interrupted. The file
                is kept for a retry.
            ValueError: If the file grows past the size limit.

        Examples:
            >>> Downloader(max_bytes=1_000_000)._save(
            ...     response, Path("data.tif.partial"), mode="wb", starting_size=0
            ... )  # doctest: +SKIP
        """
        size = starting_size
        with path.open(mode) as output:
            while True:
                try:
                    chunk = response.read(_CHUNK_SIZE)
                except (HTTPException, OSError) as error:
                    # Only failures reading from the server are network
                    # problems. Errors writing the local file, such as a full
                    # disk, are not retried and pass through unchanged.
                    raise DownloadError(
                        response_url(response),
                        "the download was interrupted and the partial file was kept",
                    ) from error
                if not chunk:
                    break
                size += len(chunk)
                if size > self.max_bytes:
                    output.close()
                    path.unlink()
                    raise ValueError(
                        f"Download exceeds the {self.max_bytes}-byte safety limit, "
                        "so the partial file was removed."
                    )
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())

    def _check_size(self, url: str, partial_path: Path, promised: int | None) -> None:
        """Check the finished file against the sizes that were expected.

        Args:
            url: Address the file came from, for error messages.
            partial_path: The downloaded file.
            promised: The size the server said the file would be, or None.

        Raises:
            DownloadError: If the download stopped short. The partial file is
                kept for a retry.
            ValueError: If the file is larger than the exact size expected.
                The file is removed.

        Examples:
            >>> Downloader(max_bytes=1)._check_size(
            ...     "https://example.com/a.tif", Path("a.tif.partial"), None
            ... )  # doctest: +SKIP
        """
        size = partial_path.stat().st_size
        if self.exact_bytes is not None and size != self.exact_bytes:
            if size > self.exact_bytes:
                partial_path.unlink()
                raise ValueError(
                    f"The download is {size} bytes, but expected exactly "
                    f"{self.exact_bytes} bytes."
                )
            raise DownloadError(
                url,
                f"the download is {size} bytes, but expected exactly "
                f"{self.exact_bytes} bytes. The partial file was kept",
            )
        if promised is not None and size != promised:
            raise DownloadError(
                url,
                f"the download stopped at {size} bytes, but the server said the "
                f"file is {promised} bytes. The partial file was kept",
            )

    def _check_fingerprint(self, partial_path: Path) -> DownloadResult:
        """Work out the file's fingerprints and compare them with the publisher's.

        Args:
            partial_path: The downloaded file.

        Returns:
            The size and SHA-256 fingerprint of the file.

        Raises:
            ValueError: If the file does not match the publisher fingerprint.
                The file is removed.

        Examples:
            >>> Downloader(max_bytes=1)._check_fingerprint(
            ...     Path("a.tif.partial")
            ... )  # doctest: +SKIP
        """
        digests = _file_digests(
            partial_path,
            include_md5=self.publisher_checksum is not None,
        )
        if self.publisher_checksum is not None:
            algorithm, expected = self.publisher_checksum.split(":", maxsplit=1)
            if digests.get(algorithm) != expected:
                partial_path.unlink()
                raise ValueError(
                    f"The publisher {algorithm} checksum verification failed, "
                    "so the partial file was removed."
                )
        return DownloadResult(
            size=partial_path.stat().st_size,
            sha256=digests["sha256"],
        )


def download_file(
    url: str,
    partial_path: Path,
    *,
    headers: dict[str, str] | None,
    max_bytes: int,
    exact_bytes: int | None,
    publisher_checksum: str | None,
) -> DownloadResult:
    """Download one web address to a temporary file, then check the finished file.

    This is a short way to build a ``Downloader`` and run it once.

    Args:
        url: The web address of the file to download.
        partial_path: Where to save the file while the download is in
            progress. Resume only with a publisher checksum and server
            support for byte ranges.
        headers: Extra request headers, such as login details, or None.
        max_bytes: The largest file size, in bytes, that the download may
            reach.
        exact_bytes: The exact file size, in bytes, that the download must
            have, or None if the size is not known in advance.
        publisher_checksum: A fingerprint from the publisher, written as
            ``algorithm:value``, that the file must match. Or None.

    Returns:
        The final size and SHA-256 fingerprint of the downloaded file.

    Examples:
        >>> download_file(
        ...     "https://example.com/data.tif",
        ...     Path("data.tif.partial"),
        ...     headers=None,
        ...     max_bytes=1_000_000,
        ...     exact_bytes=None,
        ...     publisher_checksum=None,
        ... )  # doctest: +SKIP
    """
    return Downloader(
        max_bytes=max_bytes,
        exact_bytes=exact_bytes,
        publisher_checksum=publisher_checksum,
        headers=headers,
    ).download(url, partial_path)


def sha256_file(path: Path) -> str:
    """Return the SHA-256 fingerprint of a file on this computer.

    Args:
        path: The file to read.

    Returns:
        The fingerprint, as text.
    """
    return _file_digests(path, include_md5=False)["sha256"]


def _content_length(headers: Message) -> int | None:
    """Read the Content-Length header, which gives the file size and cannot be negative.

    Args:
        headers: The response headers.

    Returns:
        The length in bytes that the server gave, or None if there is no such
        header.

    Raises:
        ValueError: If the header is not a whole number or is negative.

    Examples:
        >>> from email.message import Message
        >>> message = Message()
        >>> _content_length(message) is None
        True
        >>> message["Content-Length"] = "12"
        >>> _content_length(message)
        12
    """
    value = headers.get("Content-Length")
    if value is None:
        return None
    try:
        length = int(value)
    except ValueError as error:
        raise ValueError(
            "The server returned an invalid Content-Length header."
        ) from error
    if length < 0:
        raise ValueError("The server returned an invalid Content-Length header.")
    return length


def _file_digests(path: Path, *, include_md5: bool) -> dict[str, str]:
    """Work out the fingerprints of a file, reading it once in small chunks.

    Args:
        path: The file to read.
        include_md5: Whether to also work out an MD5 fingerprint.

    Returns:
        A dictionary with a ``sha256`` entry and, if asked for, an ``md5``
        entry.

    Examples:
        >>> _file_digests(Path("data.tif"), include_md5=False)  # doctest: +SKIP
        {'sha256': '...'}
    """
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False) if include_md5 else None
    with path.open("rb") as source:
        while chunk := source.read(_CHUNK_SIZE):
            sha256.update(chunk)
            if md5 is not None:
                md5.update(chunk)
    digests = {"sha256": sha256.hexdigest()}
    if md5 is not None:
        digests["md5"] = md5.hexdigest()
    return digests


def _open_url(request: Request) -> _Response:  # pragma: no cover - mocked in tests
    """Send one request, using the redirect handler that protects login details.

    Args:
        request: The request to send.

    Returns:
        The open response.

    Examples:
        >>> _open_url(Request("https://example.com"))  # doctest: +SKIP
    """
    return cast("_Response", _OPENER.open(request, timeout=60))


def response_url(response: _Response) -> str:
    """Return the web address a response came from, if it knows one.

    Args:
        response: The open response.

    Returns:
        The address, or ``"the server"`` when the response does not say.

    Examples:
        >>> class Response:
        ...     pass
        >>> response_url(Response())
        'the server'
    """
    url = getattr(response, "url", None)
    return url if isinstance(url, str) else "the server"
