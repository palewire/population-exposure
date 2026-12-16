"""Tests for known checksums, automatic retries and download error messages."""

from __future__ import annotations

import importlib.util
import json
import re
from email.message import Message
from pathlib import Path
from types import MappingProxyType
from typing import Any
from urllib.error import HTTPError, URLError

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from population_exposure import populations
from population_exposure.populations import (
    _api,
    _checksums,
    _deliveries,
    _http,
    _selection,
    _sources,
)
from population_exposure.populations._http import (
    DownloadError,
    DownloadResult,
    sha256_file,
)

ROOT = Path(__file__).resolve().parents[1]


def write_population(path: Path, *, year: int = 2020) -> Path:
    """Write a tiny invented 2 by 2 count raster."""
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=1,
        dtype="float64",
        crs="EPSG:4326",
        transform=from_origin(0, 2, 1, 1),
        nodata=-9999,
    ) as dataset:
        dataset.write(np.array([[1.0, 2.0], [3.0, 4.0]]), 1)
        dataset.update_tags(
            population_semantics="count",
            units="population count per cell",
            year=str(year),
        )
    return path


def use_tiny_source(
    monkeypatch: pytest.MonkeyPatch,
    source_id: str = "worldpop-global-1km",
    *,
    known: dict[int, str] | None = None,
):
    """Replace one source's grid checks with tiny ones, and set its known checksums."""
    from dataclasses import replace

    tiny = replace(
        _sources.SOURCES[source_id],
        url_template="https://data.example.org/{year}.tif",
        landing_page="https://example.org/population",
        filename_template=f"{source_id}-{{year}}.tif",
        archive_member_template=None,
        delivery="geotiff",
        crs="EPSG:4326",
        expected_width=2,
        expected_height=2,
        expected_resolution=(1.0, 1.0),
        expected_bounds=(0.0, 0.0, 2.0, 2.0),
        expected_nodata=(-9999.0,),
        expected_bounds_by_year=MappingProxyType({}),
        expected_height_by_year=MappingProxyType({}),
        expected_nodata_by_year=MappingProxyType({}),
        known_sha256_by_year=MappingProxyType(known or {}),
        plausible_total=(0.0, 1_000.0),
        max_download_bytes=1_000_000,
        exact_download_bytes=None,
        publisher_checksum=None,
    )
    catalog = MappingProxyType({**_sources.SOURCES, source_id: tiny})
    for module in (_sources, _selection, _api):
        monkeypatch.setattr(module, "SOURCES", catalog)
    return tiny


def downloads_from(fixture: Path, calls: list[str], failures: list[BaseException] = ()):
    """Return a fake download_file that fails with each failure in turn, then succeeds."""
    pending = list(failures)

    def fake(url, partial_path, *, headers, max_bytes, exact_bytes, publisher_checksum):
        del headers, max_bytes, exact_bytes, publisher_checksum
        calls.append(url)
        if pending:
            raise pending.pop(0)
        partial_path.write_bytes(fixture.read_bytes())
        return DownloadResult(
            size=partial_path.stat().st_size, sha256=sha256_file(partial_path)
        )

    return fake


# Known checksums -----------------------------------------------------------


def test_known_checksums_cover_every_checked_year() -> None:
    for source in (_sources.LANDSCAN, _sources.GHSL, _sources.GPW):
        assert set(source.known_sha256_by_year) == set(source.years), source.source_id
    assert not _sources.CHAMBERS.known_sha256_by_year
    assert all(re.fullmatch(r"[0-9a-f]{64}", d) for d in _checksums.SHA256.values())
    assert len(set(_checksums.SHA256.values())) == len(_checksums.SHA256)


def test_checksum_module_matches_what_the_script_writes() -> None:
    spec = importlib.util.spec_from_file_location(
        "update_checksums", ROOT / "scripts" / "update_checksums.py"
    )
    assert spec is not None
    assert spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    assert script.render(script._existing()) == script.OUTPUT.read_text()


def test_script_reads_receipts_and_refuses_a_changed_file(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "update_checksums", ROOT / "scripts" / "update_checksums.py"
    )
    assert spec is not None
    assert spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    folder = tmp_path / "landscan-global" / "release" / "2024"
    folder.mkdir(parents=True)
    receipt = {"selection": "landscan-global:2024", "local_sha256": "a" * 64}
    (folder / "landscan-global-2024.tif.json").write_text(json.dumps(receipt))

    assert script.collect(tmp_path) == {"landscan-global:2024": "a" * 64}
    result = (
        __import__("click.testing")
        .testing.CliRunner()
        .invoke(script.main, [str(tmp_path), "--check"])
    )
    assert result.exit_code != 0
    assert "different fingerprint" in result.output


def test_download_refuses_a_file_that_differs_from_the_known_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_tiny_source(monkeypatch, known={2020: "0" * 64})
    fixture = write_population(tmp_path / "fixture.tif")
    monkeypatch.setattr(_deliveries, "download_file", downloads_from(fixture, []))

    with pytest.raises(ValueError, match="not the one the package knows") as error:
        populations.download("worldpop-global-1km:2020", cache_dir=tmp_path / "cache")

    assert sha256_file(fixture) in str(error.value)
    assert not list((tmp_path / "cache").rglob("*.tif"))
    assert not list((tmp_path / "cache").rglob("*.partial"))


def test_download_accepts_the_known_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = write_population(tmp_path / "fixture.tif")
    use_tiny_source(monkeypatch, known={2020: sha256_file(fixture)})
    monkeypatch.setattr(_deliveries, "download_file", downloads_from(fixture, []))

    result = populations.download(
        "worldpop-global-1km:2020", cache_dir=tmp_path / "cache"
    )

    assert sha256_file(result) == sha256_file(fixture)


def test_register_checks_the_known_fingerprint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = write_population(tmp_path / "landscan-global-2024.tif", year=2024)
    use_tiny_source(monkeypatch, "landscan-global", known={2024: "0" * 64})
    with pytest.raises(ValueError, match="not the one the package knows"):
        populations.register("landscan-global:2024", original, cache_dir=tmp_path / "a")
    assert not list((tmp_path / "a").rglob("*.tif"))

    use_tiny_source(monkeypatch, "landscan-global", known={2024: sha256_file(original)})
    registered = populations.register(
        "landscan-global:2024", original, cache_dir=tmp_path / "b"
    )
    note = json.loads(registered.with_suffix(".tif.json").read_text())[
        "processing_note"
    ]
    assert "matches the known fingerprint" in note


def test_saved_copy_with_another_fingerprint_is_not_used(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A copy saved before the fingerprint was known is caught on the next call."""
    first = write_population(tmp_path / "first.tif")
    use_tiny_source(monkeypatch)
    monkeypatch.setattr(_deliveries, "download_file", downloads_from(first, []))
    populations.download("worldpop-global-1km:2020", cache_dir=tmp_path / "cache")

    publisher = tmp_path / "publisher" / "fixture.tif"
    publisher.parent.mkdir()
    with rasterio.open(first) as source:
        profile = source.profile
        data = source.read(1) * 2
    with rasterio.open(publisher, "w", **profile) as output:
        output.write(data, 1)
        output.update_tags(
            population_semantics="count", units="population count per cell", year="2020"
        )
    use_tiny_source(monkeypatch, known={2020: sha256_file(publisher)})
    calls: list[str] = []
    monkeypatch.setattr(_deliveries, "download_file", downloads_from(publisher, calls))

    for offline in (False, True):
        with pytest.raises(ValueError, match=r"saved copy .* was not used"):
            populations.download(
                "worldpop-global-1km:2020",
                cache_dir=tmp_path / "cache",
                offline=offline,
            )
    assert calls == []

    replaced = populations.download(
        "worldpop-global-1km:2020", cache_dir=tmp_path / "cache", refresh=True
    )
    assert sha256_file(replaced) == sha256_file(publisher)


# Retries -------------------------------------------------------------------


def test_download_retries_after_failures_that_may_clear_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    instant_download_retries: list[float],
) -> None:
    use_tiny_source(monkeypatch)
    fixture = write_population(tmp_path / "fixture.tif")
    calls: list[str] = []
    failures = [
        DownloadError("https://data.example.org/2020.tif", "the connection was reset"),
        DownloadError(
            "https://data.example.org/2020.tif", "the server answered HTTP 503"
        ),
    ]
    monkeypatch.setattr(
        _deliveries, "download_file", downloads_from(fixture, calls, failures)
    )

    result = populations.download(
        "worldpop-global-1km:2020", cache_dir=tmp_path / "cache"
    )

    assert result.is_file()
    assert len(calls) == 3
    assert instant_download_retries == [2.0, 4.0]


def test_download_gives_up_after_the_last_retry_with_next_steps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    instant_download_retries: list[float],
) -> None:
    use_tiny_source(monkeypatch)
    calls: list[str] = []
    failures = [
        DownloadError("https://data.example.org/2020.tif", "the connection was reset")
        for _ in range(5)
    ]
    monkeypatch.setattr(
        _deliveries,
        "download_file",
        downloads_from(tmp_path / "unused", calls, failures),
    )

    with pytest.raises(ValueError, match="after 3 tries") as error:
        populations.download(
            "worldpop-global-1km:2020", cache_dir=tmp_path / "cache", retries=2
        )

    message = str(error.value)
    assert len(calls) == 3
    assert instant_download_retries == [2.0, 4.0]
    assert message.startswith(
        "Could not download 'worldpop-global-1km:2020' from data.example.org "
        "after 3 tries: the connection was reset."
    )
    assert "Run the same command again later" in message
    assert "HTTPS_PROXY" in message
    assert "https://example.org/population" in message
    assert "populations.register('worldpop-global-1km:2020', path)" in message
    assert isinstance(error.value.__cause__, DownloadError)


def test_failures_that_trying_again_will_not_fix_are_not_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    instant_download_retries: list[float],
) -> None:
    use_tiny_source(monkeypatch)
    calls: list[str] = []
    missing = DownloadError(
        "https://data.example.org/2020.tif",
        "the server answered HTTP 404",
        retryable=False,
        status=404,
    )
    monkeypatch.setattr(
        _deliveries,
        "download_file",
        downloads_from(tmp_path / "unused", calls, [missing]),
    )

    with pytest.raises(ValueError, match="after 1 try") as error:
        populations.download("worldpop-global-1km:2020", cache_dir=tmp_path / "cache")

    assert len(calls) == 1
    assert instant_download_retries == []
    assert "Run the same command again later" not in str(error.value)


def test_retries_zero_tries_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    instant_download_retries: list[float],
) -> None:
    use_tiny_source(monkeypatch)
    calls: list[str] = []
    reset = DownloadError(
        "https://data.example.org/2020.tif", "the connection was reset"
    )
    monkeypatch.setattr(
        _deliveries,
        "download_file",
        downloads_from(tmp_path / "unused", calls, [reset]),
    )

    with pytest.raises(ValueError, match="after 1 try"):
        populations.download(
            "worldpop-global-1km:2020", cache_dir=tmp_path / "cache", retries=0
        )
    assert len(calls) == 1


def test_server_wait_requests_are_followed_or_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    instant_download_retries: list[float],
) -> None:
    use_tiny_source(monkeypatch)
    fixture = write_population(tmp_path / "fixture.tif")
    busy = DownloadError(
        "https://data.example.org/2020.tif", "busy", retry_after=7.0, status=429
    )
    monkeypatch.setattr(
        _deliveries, "download_file", downloads_from(fixture, [], [busy])
    )
    populations.download("worldpop-global-1km:2020", cache_dir=tmp_path / "a")
    assert instant_download_retries == [7.0]

    closed = DownloadError(
        "https://data.example.org/2020.tif", "busy", retry_after=600.0, status=503
    )
    calls: list[str] = []
    monkeypatch.setattr(
        _deliveries, "download_file", downloads_from(fixture, calls, [closed])
    )
    with pytest.raises(ValueError, match="asked to wait about 10 minutes"):
        populations.download("worldpop-global-1km:2020", cache_dir=tmp_path / "b")
    assert len(calls) == 1


def test_refused_earthdata_login_suggests_a_new_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_tiny_source(monkeypatch, "gpwv4-r11-count")
    token = "caller-earthdata-token"
    refused = DownloadError(
        "https://data.example.org/2020.tif",
        "the server answered HTTP 401",
        retryable=False,
        status=401,
    )
    monkeypatch.setattr(
        _deliveries, "download_file", downloads_from(tmp_path / "unused", [], [refused])
    )

    with pytest.raises(ValueError, match="Check your Earthdata token"):
        populations.download(
            "gpwv4-r11-count:2020",
            cache_dir=tmp_path / "cache",
            earthdata_token=token,
        )


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (True, TypeError),
        ("3", TypeError),
        (2.0, TypeError),
        (-1, ValueError),
        (11, ValueError),
    ],
)
def test_retries_option_is_checked(
    tmp_path: Path,
    value: object,
    error: type[Exception],
) -> None:
    options: dict[str, Any] = {"retries": value}
    with pytest.raises(error, match="retries must be"):
        populations.download(
            "worldpop-global-1km:2020", cache_dir=tmp_path / "cache", **options
        )


def test_real_downloader_resumes_after_a_reset_connection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dropped connection is retried through the real download code."""
    use_tiny_source(monkeypatch)
    body = write_population(tmp_path / "fixture.tif").read_bytes()
    answers: list[object] = [ConnectionResetError(104, "reset"), body]

    class Response:
        status = 200

        def __init__(self, data: bytes) -> None:
            self.headers = Message()
            self.headers["Content-Length"] = str(len(data))
            self._data = data

        def read(self, size: int = -1) -> bytes:
            chunk, self._data = self._data[:size], self._data[size:]
            return chunk

        def close(self) -> None:
            return None

        def __enter__(self):
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def open_url(request):
        answer = answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return Response(answer)

    monkeypatch.setattr(_http, "_open_url", open_url)

    result = populations.download(
        "worldpop-global-1km:2020", cache_dir=tmp_path / "cache"
    )

    assert result.read_bytes() == body
    assert answers == []


def test_a_cache_that_cannot_be_written_is_not_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A local write failure is not a network problem, so it passes through."""
    requests: list[object] = []

    class Response:
        status = 200
        url = "https://a.test/f"

        def __init__(self) -> None:
            self.headers = Message()

        def read(self, size: int = -1) -> bytes:
            return b""

        def close(self) -> None:
            return None

        def __enter__(self):
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def open_url(request):
        requests.append(request)
        return Response()

    monkeypatch.setattr(_http, "_open_url", open_url)
    folder = tmp_path / "locked"
    folder.mkdir()
    folder.chmod(0o500)
    try:
        with pytest.raises(PermissionError):
            _http.download_file(
                "https://a.test/f",
                folder / "file.partial",
                headers=None,
                max_bytes=10,
                exact_bytes=None,
                publisher_checksum=None,
            )
    finally:
        folder.chmod(0o700)
    assert len(requests) == 1


# Classifying network failures ---------------------------------------------


def _http_error(code: int, retry_after: str | None = None) -> HTTPError:
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return HTTPError("https://a.test/f", code, "status", headers, None)


@pytest.mark.parametrize(
    ("error", "retryable", "reason"),
    [
        (_http_error(503, "12"), True, "HTTP 503"),
        (_http_error(429), True, "HTTP 429"),
        (_http_error(404), False, "HTTP 404"),
        (_http_error(401), False, "HTTP 401"),
        (ConnectionResetError(104, "reset"), True, "reset"),
        (TimeoutError(), True, "timed out"),
        (URLError("Name or service not known"), True, "could not be reached"),
    ],
)
def test_network_failures_are_described_and_sorted(
    error: BaseException,
    retryable: bool,
    reason: str,
) -> None:
    failure = _http.download_error("https://a.test/f", error)

    assert failure.retryable is retryable
    assert reason in failure.reason
    assert isinstance(failure, ValueError)


def test_a_connection_closed_before_the_status_line_is_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from http.client import BadStatusLine

    use_tiny_source(monkeypatch)
    calls: list[object] = []

    def open_url(request):
        calls.append(request)
        raise BadStatusLine("")

    monkeypatch.setattr(_http, "_open_url", open_url)

    with pytest.raises(ValueError, match="after 4 tries: the connection was cut off"):
        populations.download("worldpop-global-1km:2020", cache_dir=tmp_path / "cache")
    assert len(calls) == 4


def test_chambers_failures_do_not_suggest_registering_by_hand() -> None:
    error = DownloadError("https://zenodo.org/f", "the connection was reset")

    delivery = _deliveries.ChambersDelivery(
        source=_sources.SOURCES["chambers-hybrid"],
        selected=populations.info("chambers-hybrid:2020"),
        partial_path=Path("unused.partial"),
        retry=_deliveries.RetryPolicy(),
    )

    message = delivery.explain_failure(error, 4)

    assert "populations.register(" not in message
    assert "shared source file" in message


def test_landscan_failures_say_a_new_run_starts_over() -> None:
    error = DownloadError("https://bucket.example/f.zip", "the connection was reset")

    delivery = _deliveries.LandScanDelivery(
        source=_sources.SOURCES["landscan-global"],
        selected=populations.info("landscan-global:2024"),
        partial_path=Path("unused.partial"),
        retry=_deliveries.RetryPolicy(),
    )

    message = delivery.explain_failure(error, 4)

    assert "links expire, so a new run starts the file over" in message
    assert "picks up where it stopped" not in message


def test_a_busy_answer_to_the_resume_check_keeps_the_partial_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    partial = tmp_path / "file.partial"
    partial.write_bytes(b"abc")
    requests: list[str] = []

    def open_url(request):
        requests.append(request.get_method())
        raise _http_error(503, "9")

    monkeypatch.setattr(_http, "_open_url", open_url)

    with pytest.raises(DownloadError) as error:
        _http.download_file(
            "https://a.test/f",
            partial,
            headers=None,
            max_bytes=10,
            exact_bytes=None,
            publisher_checksum=None,
        )

    assert error.value.retryable
    assert error.value.retry_after == 9.0
    assert requests == ["HEAD"]
    assert partial.read_bytes() == b"abc"


def test_retry_after_dates_and_seconds_are_read() -> None:
    assert (
        _http.download_error("https://a.test/f", _http_error(503, "12")).retry_after
        == 12.0
    )
    dated = _http.download_error(
        "https://a.test/f", _http_error(503, "Wed, 21 Oct 2015 07:28:00 GMT")
    )
    assert dated.retry_after == 0.0
    assert (
        _http.download_error("https://a.test/f", _http_error(503, "soon")).retry_after
        is None
    )
