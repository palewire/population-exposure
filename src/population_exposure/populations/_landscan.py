"""Ask ORNL for a LandScan Global download link.

ORNL's LandScan site gives out each yearly file through a short form. The form
asks for an email address, what the data will be used for and which sector the
user works in. It sends those answers, with the product and year, to ORNL's
download service, which replies with a short-lived link to a ZIP file.

This module fills in that form. The answers are sent to ORNL and nowhere else.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request

from pydantic import BaseModel, ConfigDict, field_validator

from population_exposure.populations._http import _USER_AGENT, _open_url

if TYPE_CHECKING:
    from collections.abc import Callable

    from population_exposure.populations._http import _Response

FORM_URL = "https://hm52ct46i7.execute-api.us-east-1.amazonaws.com/prod/download"
DEFAULT_EMAIL = "b@palewi.re"

LandScanPrimaryUse = Literal[
    "Scientist/Researcher",
    "Geospatial Engineer",
    "Policymaker",
    "Analyst",
    "Professor/Teacher/Educator",
    "Student",
    "Hobbiest",
    "Other",
]
LandScanSector = Literal["Commercial", "Government", "Education", "Nonprofit", "Other"]

_MAX_REPLY_BYTES = 16_384


class LandScanForm(BaseModel):
    """The answers sent to ORNL's LandScan download form.

    The choices for ``primary_use`` and ``sector`` are the ones ORNL's form
    offers, spelled the way ORNL spells them.

    Args:
        email: The email address ORNL records for the download.
        primary_use: What the data will be used for.
        sector: The kind of organization the user works for.

    Raises:
        ValueError: If an answer is not one ORNL's form accepts.

    Examples:
        >>> LandScanForm().email
        'b@palewi.re'
        >>> LandScanForm(email="me@example.com", sector="Education").sector
        'Education'
        >>> try:
        ...     LandScanForm(sector="Media")
        ... except ValueError as error:
        ...     print("sector" in str(error))
        True
    """

    model_config = ConfigDict(frozen=True)

    email: str = DEFAULT_EMAIL
    primary_use: LandScanPrimaryUse = "Other"
    sector: LandScanSector = "Other"

    @field_validator("email")
    @classmethod
    def _looks_like_email(cls, value: str) -> str:
        """Check that the email address has one @ with text on both sides.

        Args:
            value: The email address.

        Returns:
            The email address without spaces around it.

        Raises:
            ValueError: If it does not look like an email address.

        Examples:
            >>> LandScanForm(email=" me@example.com ").email
            'me@example.com'
        """
        cleaned = value.strip()
        name, at, domain = cleaned.partition("@")
        if not at or not name or "." not in domain or " " in cleaned or "@" in domain:
            raise ValueError(
                "landscan_email must be an email address, such as me@example.com."
            )
        return cleaned

    def payload(self, year: int) -> dict[str, str]:
        """Return the form answers for one year of LandScan Global.

        Args:
            year: The LandScan Global year to ask for.

        Returns:
            The answers, named the way ORNL's download service expects.

        Examples:
            >>> LandScanForm().payload(2024)["productModifier1"]
            '2024'
        """
        return {
            "email": self.email,
            "primary_use": self.primary_use,
            "sector": self.sector,
            "product": "global",
            "productModifier1": str(year),
        }

    def request_link(
        self,
        year: int,
        *,
        opener: Callable[[Request], _Response] | None = None,
    ) -> str:
        """Send the form for one year and return the download link ORNL gives back.

        Args:
            year: The LandScan Global year to ask for.
            opener: Sends the request, or None to use the package's usual
                sender. Tests replace it.

        Returns:
            The short-lived HTTPS link to the year's ZIP file.

        Raises:
            ValueError: If ORNL cannot be reached, refuses the form, or replies
                with something other than an HTTPS link.

        Examples:
            >>> LandScanForm().request_link(2024)  # doctest: +SKIP
            'https://...amazonaws.com/global/2024/landscan-global-2024-assets.zip?...'
        """
        request = Request(
            FORM_URL,
            data=json.dumps(self.payload(year)).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "User-Agent": _USER_AGENT},
        )
        try:
            with (opener or _open_url)(request) as response:
                raw = response.read(_MAX_REPLY_BYTES + 1)
        except (HTTPError, URLError, OSError) as error:
            raise ValueError(
                f"Could not get a LandScan Global {year} download link from ORNL's "
                f"download form at {FORM_URL}."
            ) from error
        return _link_from_reply(raw, year)


def _link_from_reply(raw: bytes, year: int) -> str:
    """Read the download link out of ORNL's reply.

    ORNL labels the reply as JSON but has been seen sending the bare link, so
    both are accepted.

    Args:
        raw: The reply body.
        year: The year that was asked for, for the error message.

    Returns:
        The HTTPS download link.

    Raises:
        ValueError: If the reply is too long or holds no HTTPS link.

    Examples:
        >>> _link_from_reply(b"https://example.com/file.zip", 2024)
        'https://example.com/file.zip'
        >>> _link_from_reply(b'"https://example.com/file.zip"', 2024)
        'https://example.com/file.zip'
    """
    problem = f"ORNL's download form did not reply with a download link for LandScan Global {year}."
    if len(raw) > _MAX_REPLY_BYTES:
        raise ValueError(problem)
    text = raw.decode("utf-8", errors="replace").strip()
    if text.startswith(("{", "[", '"')):
        try:
            text = json.loads(text)
        except ValueError as error:
            raise ValueError(problem) from error
    if not isinstance(text, str):
        raise ValueError(problem)
    link = text.strip()
    parts = urlsplit(link)
    if parts.scheme != "https" or not parts.netloc or any(c.isspace() for c in link):
        raise ValueError(problem)
    return link
