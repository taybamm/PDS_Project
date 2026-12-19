"""
api_client.py - HTTP helper for fetching JSON from external APIs.

 Raya Abu Zayyad -202410776
"""

from __future__ import annotations

import os
import time
from typing import Any

import requests

OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
OPTIONAL_API_KEY = os.getenv("WEATHER_API_KEY")


class APIFetchError(RuntimeError):
    pass


def fetch_json(
    url: str,
    params: dict[str, Any],
    *,
    max_retries: int = 4,
    timeout: int = 30,
    backoff_base: float = 1.5,
) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            if 400 <= resp.status_code < 500:
                raise APIFetchError(f"Permanent HTTP {resp.status_code} for {url}")
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.RequestException as exc:
            last_error = exc
            if attempt == max_retries:
                break
            sleep_s = backoff_base ** attempt
            print(f"[retry {attempt}/{max_retries}] {exc} - sleeping {sleep_s:.1f}s")
            time.sleep(sleep_s)
    raise APIFetchError(
        f"Failed to fetch {url} after {max_retries} attempts: {last_error}"
    )
