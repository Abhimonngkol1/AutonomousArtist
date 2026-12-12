"""Polite, bounded HTTP helpers for public read-only APIs."""

import json
import time
import urllib.error
import urllib.request
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlparse


class SourceRequestError(RuntimeError):
    """Raised when a source cannot be fetched or decoded safely."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class NetworkUnavailableError(SourceRequestError):
    """The site could not be reached at all (no connection, DNS failure, timeout)."""


class PublicAPIClient:
    """Sequential HTTP client with timeouts, small retries, and response bounds."""

    def __init__(
        self,
        user_agent: str,
        timeout_seconds: float = 20,
        retries: int = 2,
        minimum_interval: float = 0.25,
    ):
        self.user_agent = user_agent
        self.timeout_seconds = timeout_seconds
        self.retries = retries
        self.minimum_interval = minimum_interval
        self._last_request_at = 0.0

    def _wait_turn(self) -> None:
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < self.minimum_interval:
            time.sleep(self.minimum_interval - elapsed)

    @staticmethod
    def _retry_delay(error: urllib.error.HTTPError, attempt: int) -> float:
        retry_after = error.headers.get("Retry-After")
        if retry_after:
            try:
                return min(10.0, max(0.0, float(retry_after)))
            except ValueError:
                try:
                    retry_at = parsedate_to_datetime(retry_after).timestamp()
                    return min(10.0, max(0.0, retry_at - time.time()))
                except (TypeError, ValueError, OverflowError):
                    pass
        return min(4.0, 0.5 * (2**attempt))

    def get_bytes(
        self,
        url: str,
        max_bytes: int,
        extra_headers: dict[str, str] | None = None,
    ) -> tuple[bytes, str]:
        """GET a bounded response and return bytes plus its final URL."""
        if not url.startswith("https://"):
            raise SourceRequestError("Public source requests require HTTPS.")
        if max_bytes < 1:
            raise ValueError("max_bytes must be positive")

        headers = {
            "User-Agent": self.user_agent,
            "Accept": "application/json, image/*;q=0.9, */*;q=0.1",
        }
        headers.update(extra_headers or {})
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            self._wait_turn()
            request = urllib.request.Request(url, headers=headers, method="GET")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    self._last_request_at = time.monotonic()
                    content_length = response.headers.get("Content-Length")
                    if content_length and int(content_length) > max_bytes:
                        raise SourceRequestError(
                            f"Source response exceeds the {max_bytes}-byte limit."
                        )
                    body = response.read(max_bytes + 1)
                    if len(body) > max_bytes:
                        raise SourceRequestError(
                            f"Source response exceeds the {max_bytes}-byte limit."
                        )
                    return body, response.geturl()
            except urllib.error.HTTPError as error:
                last_error = error
                if error.code not in {429, 500, 502, 503, 504} or attempt == self.retries:
                    raise SourceRequestError(
                        f"Source returned HTTP {error.code} for {url}.",
                        status_code=error.code,
                    ) from error
                time.sleep(self._retry_delay(error, attempt))
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                last_error = error
                if attempt == self.retries:
                    raise NetworkUnavailableError(
                        f"Could not reach {urlparse(url).netloc} (is the internet down?): {error}"
                    ) from error
                time.sleep(min(4.0, 0.5 * (2**attempt)))

        raise SourceRequestError(f"Source request failed: {last_error}")

    def get_json(
        self,
        url: str,
        extra_headers: dict[str, str] | None = None,
        max_bytes: int = 2 * 1024 * 1024,
    ) -> dict[str, Any]:
        """GET and decode a bounded JSON object."""
        body, _ = self.get_bytes(
            url,
            max_bytes=max_bytes,
            extra_headers={
                "Accept": "application/json",
                **(extra_headers or {}),
            },
        )
        try:
            result = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise SourceRequestError(f"Source returned invalid JSON: {error}") from error
        if not isinstance(result, dict):
            raise SourceRequestError("Source response must be a JSON object.")
        return result
