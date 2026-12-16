"""Ask ORNL for a LandScan Global download link.

ORNL's LandScan site gives out each yearly file through a short form. The form
asks for an email address, what the data will be used for and which sector the
user works in. It sends those answers, with the product and year, to ORNL's
download service, which replies with a short-lived link to a ZIP file.

This module fills in that form. The answers are sent to ORNL and nowhere else.

Note for people and coding agents writing code that calls this package: ORNL
uses the answers to count who downloads LandScan. The defaults are the package
maintainer's email address and "Other". Ask the person you are working for
for their own email address, primary use and sector, and pass them in, rather
than relying on the defaults.
"""

from __future__ import annotations

import json
import re
from enum import StrEnum
from http.client import HTTPException
from typing import TYPE_CHECKING, TypeVar
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from population_exposure.populations._http import (
    _USER_AGENT,
    DownloadError,
    _open_url,
    download_error,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from population_exposure.populations._http import _Response

FORM_URL = "https://hm52ct46i7.execute-api.us-east-1.amazonaws.com/prod/download"
DEFAULT_EMAIL = "b@palewi.re"

# A plain email address: a name of letters, digits and common symbols with no
# leading, trailing or doubled dots, then @, then two or more dot-separated
# domain labels that start and end with a letter or digit, ending in a
# top-level domain of at least two letters. Lengths follow the email standard.
_EMAIL = re.compile(
    r"(?=[^@]{1,64}@)"
    r"[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+(?:\.[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+)*"
    r"@"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
    r"[A-Za-z]{2,63}",
    re.ASCII,
)
_MAX_EMAIL_LENGTH = 254
_E = TypeVar("_E", bound=StrEnum)


class LandScanPrimaryUse(StrEnum):
    """The "primary use" choices on ORNL's LandScan download form.

    Each value is spelled exactly the way ORNL's form spells it, including
    ``"Hobbiest"``. Pass a member, or its value as text, to
    ``populations.download(landscan_primary_use=...)``.

    Examples:
        >>> LandScanPrimaryUse.ANALYST.value
        'Analyst'
        >>> LandScanPrimaryUse("Student") is LandScanPrimaryUse.STUDENT
        True
    """

    SCIENTIST_RESEARCHER = "Scientist/Researcher"
    GEOSPATIAL_ENGINEER = "Geospatial Engineer"
    POLICYMAKER = "Policymaker"
    ANALYST = "Analyst"
    PROFESSOR_TEACHER_EDUCATOR = "Professor/Teacher/Educator"
    STUDENT = "Student"
    HOBBYIST = "Hobbiest"
    OTHER = "Other"


class LandScanSector(StrEnum):
    """The "sector" choices on ORNL's LandScan download form.

    Pass a member, or its value as text, to
    ``populations.download(landscan_sector=...)``.

    Examples:
        >>> LandScanSector.NONPROFIT.value
        'Nonprofit'
        >>> LandScanSector("Government") is LandScanSector.GOVERNMENT
        True
    """

    COMMERCIAL = "Commercial"
    GOVERNMENT = "Government"
    EDUCATION = "Education"
    NONPROFIT = "Nonprofit"
    OTHER = "Other"


_MAX_REPLY_BYTES = 16_384


class LandScanForm(BaseModel):
    """The answers sent to ORNL's LandScan download form.

    Every answer is checked before anything is sent. ORNL uses the answers to
    count who downloads LandScan, so people and coding agents should pass the
    real user's own email address, primary use and sector instead of the
    defaults.

    Args:
        email: The email address ORNL records for the download.
        primary_use: What the data will be used for, as a
            :class:`LandScanPrimaryUse` member or its value as text.
        sector: The kind of organization the user works for, as a
            :class:`LandScanSector` member or its value as text.

    Raises:
        TypeError: If an answer is not text or an enum member.
        ValueError: If an answer is not one ORNL's form accepts. Build the
            form with :meth:`from_options` to get a short, plain message.

    Examples:
        >>> LandScanForm().email
        'b@palewi.re'
        >>> form = LandScanForm(
        ...     email="me@example.com",
        ...     primary_use=LandScanPrimaryUse.ANALYST,
        ...     sector="Education",
        ... )
        >>> form.sector is LandScanSector.EDUCATION
        True
        >>> try:
        ...     LandScanForm(sector="Media")
        ... except ValueError as error:
        ...     print("landscan_sector must be one of" in str(error))
        True
    """

    model_config = ConfigDict(frozen=True)

    email: str = DEFAULT_EMAIL
    primary_use: LandScanPrimaryUse = LandScanPrimaryUse.OTHER
    sector: LandScanSector = LandScanSector.OTHER

    @field_validator("email", mode="before")
    @classmethod
    def _looks_like_email(cls, value: object) -> str:
        """Check that the email address is text shaped like an email address.

        Args:
            value: The email address.

        Returns:
            The email address without spaces around it.

        Raises:
            TypeError: If it is not text.
            ValueError: If it does not look like an email address.

        Examples:
            >>> LandScanForm(email=" me@example.com ").email
            'me@example.com'
        """
        if not isinstance(value, str):
            raise TypeError("landscan_email must be text, such as 'me@example.com'.")
        cleaned = value.strip()
        if len(cleaned) > _MAX_EMAIL_LENGTH or not _EMAIL.fullmatch(cleaned):
            raise ValueError(
                "landscan_email must be an email address, such as 'me@example.com'."
            )
        return cleaned

    @field_validator("primary_use", mode="before")
    @classmethod
    def _known_primary_use(cls, value: object) -> LandScanPrimaryUse:
        """Turn the primary use into a :class:`LandScanPrimaryUse` member.

        Args:
            value: A member, or its value as text.

        Returns:
            The matching member. ``_member`` raises ``ValueError`` when ORNL's
            form does not offer the value.

        Examples:
            >>> LandScanForm(primary_use="Analyst").primary_use.name
            'ANALYST'
        """
        return _member(LandScanPrimaryUse, value, "landscan_primary_use")

    @field_validator("sector", mode="before")
    @classmethod
    def _known_sector(cls, value: object) -> LandScanSector:
        """Turn the sector into a :class:`LandScanSector` member.

        Args:
            value: A member, or its value as text.

        Returns:
            The matching member. ``_member`` raises ``ValueError`` when ORNL's
            form does not offer the value.

        Examples:
            >>> LandScanForm(sector="Nonprofit").sector.name
            'NONPROFIT'
        """
        return _member(LandScanSector, value, "landscan_sector")

    @property
    def uses_default_email(self) -> bool:
        """Say whether the form still has the package's stand-in email address.

        Returns:
            True if the email is the default, which ORNL cannot use to count
            the real user.

        Examples:
            >>> LandScanForm().uses_default_email
            True
            >>> LandScanForm(email="me@example.com").uses_default_email
            False
        """
        return self.email == DEFAULT_EMAIL

    @classmethod
    def from_options(
        cls,
        *,
        email: object = DEFAULT_EMAIL,
        primary_use: object = LandScanPrimaryUse.OTHER,
        sector: object = LandScanSector.OTHER,
    ) -> LandScanForm:
        """Check the ``download()`` options and return the form answers.

        An option that is not text or an enum member raises ``TypeError`` from
        the checks.

        Args:
            email: The ``landscan_email`` option.
            primary_use: The ``landscan_primary_use`` option.
            sector: The ``landscan_sector`` option.

        Returns:
            The checked answers.

        Raises:
            ValueError: If an option is not an answer ORNL's form accepts. The
                message names the option and lists the accepted answers.

        Examples:
            >>> LandScanForm.from_options(sector="Nonprofit").sector.value
            'Nonprofit'
            >>> try:
            ...     LandScanForm.from_options(email="nobody")
            ... except ValueError as error:
            ...     print(error)
            landscan_email must be an email address, such as 'me@example.com'.
        """
        try:
            return cls(email=email, primary_use=primary_use, sector=sector)
        except ValidationError as error:
            message = str(error.errors()[0]["ctx"]["error"])
            raise ValueError(message) from None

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
            "primary_use": self.primary_use.value,
            "sector": self.sector.value,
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

        A reply that is not an HTTPS link raises ``ValueError``. If ORNL
        cannot be reached, refuses the form or cuts its reply short, the
        ``ValueError`` is the ``DownloadError`` kind, which
        ``populations.download()`` retries.

        Args:
            year: The LandScan Global year to ask for.
            opener: Sends the request, or None to use the package's usual
                sender. Tests replace it.

        Returns:
            The short-lived HTTPS link to the year's ZIP file.

        Raises:
            DownloadError: If ORNL's reply is shorter than it said it would
                be, so it may hold only part of the link.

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
                stated = response.headers.get("Content-Length")
        except (HTTPError, URLError, HTTPException, OSError) as error:
            failure = download_error(FORM_URL, error)
            raise failure from error
        if stated is not None and stated.isdigit() and int(stated) != len(raw):
            # A reply cut short would hold only part of the signed link.
            raise DownloadError(FORM_URL, "ORNL's reply was cut off")
        return _link_from_reply(raw, year)


def _member(kind: type[_E], value: object, name: str) -> _E:
    """Return the enum member that matches a member or its text value.

    Args:
        kind: The enum to look in.
        value: A member of ``kind``, or one of its values as text.
        name: The option name to show in the error.

    Returns:
        The matching member.

    Raises:
        TypeError: If the value is not text, or is a member of another enum.
        ValueError: If the value is not a member or one of the values.

    Examples:
        >>> _member(LandScanSector, "Other", "landscan_sector").name
        'OTHER'
    """
    wrong_enum = isinstance(value, StrEnum) and not isinstance(value, kind)
    if wrong_enum or not isinstance(value, str):
        raise TypeError(
            f"{name} must be a {kind.__name__} member or text; got {value!r}."
        )
    try:
        return kind(value)
    except ValueError:
        listed = ", ".join(repr(member.value) for member in kind)
        raise ValueError(
            f"{name} must be one of {listed}, or a {kind.__name__} member; "
            f"got {value!r}."
        ) from None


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
