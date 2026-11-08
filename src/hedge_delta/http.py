"""HTTP helper: retries with backoff, fixed User-Agent, pause between calls."""
from __future__ import annotations

import time

import requests

USER_AGENT = "weekend-mark-research/0.1 (student research project)"
RETRY_STATUS = {429, 500, 502, 503, 504}


class DownloadError(RuntimeError):
    pass


def get_json(url: str, params: dict | None = None, retries: int = 4, pause: float = 0.25,
             session: requests.Session | None = None) -> object:
    http = session or requests.Session()
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = http.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=30)
            if response.status_code in RETRY_STATUS:
                raise DownloadError(f"HTTP {response.status_code} from {url}")
            response.raise_for_status()
            time.sleep(pause)
            return response.json()
        except (requests.RequestException, DownloadError) as error:
            last_error = error
            time.sleep(pause * (2 ** attempt) * 4)
    raise DownloadError(f"Giving up on {url} after {retries} attempts: {last_error}")


def get_bytes(url: str, retries: int = 4, pause: float = 0.25,
              session: requests.Session | None = None) -> bytes | None:
    """Return the body, or None when the file does not exist (HTTP 404)."""
    http = session or requests.Session()
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = http.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
            if response.status_code == 404:
                return None
            if response.status_code in RETRY_STATUS:
                raise DownloadError(f"HTTP {response.status_code} from {url}")
            response.raise_for_status()
            time.sleep(pause)
            return response.content
        except (requests.RequestException, DownloadError) as error:
            last_error = error
            time.sleep(pause * (2 ** attempt) * 4)
    raise DownloadError(f"Giving up on {url} after {retries} attempts: {last_error}")
