"""
utils/http_helpers.py
---------------------
Reusable HTTP primitives with retry logic, header rotation, and
polite crawl delays.
"""

import random
import time
from typing import Optional

import requests
from tenacity import (
    retry,
    stop_after_attempt,
    wait_random,
    retry_if_exception_type,
    before_sleep_log,
)

from config import (
    HEADERS_LIST,
    REQUEST_TIMEOUT,
    RETRY_ATTEMPTS,
    RETRY_WAIT_MIN,
    RETRY_WAIT_MAX,
    DELAY_BETWEEN_REQUESTS,
)
from utils.logger import get_logger

log = get_logger("http")


def _random_headers() -> dict:
    """Pick a random header set from the pool."""
    return random.choice(HEADERS_LIST)


def _polite_delay() -> None:
    """Sleep a small randomised amount to avoid hammering servers."""
    jitter = random.uniform(0.5, 1.5)
    time.sleep(DELAY_BETWEEN_REQUESTS * jitter)


@retry(
    stop=stop_after_attempt(RETRY_ATTEMPTS),
    wait=wait_random(min=RETRY_WAIT_MIN, max=RETRY_WAIT_MAX),
    retry=retry_if_exception_type((requests.ConnectionError, requests.Timeout)),
    before_sleep=before_sleep_log(get_logger("tenacity"), 20),  # 20 = logging.INFO
    reraise=True,
)
def fetch_page(url: str, params: Optional[dict] = None) -> Optional[requests.Response]:
    """
    GET a URL with retry logic and polite delays.

    Parameters
    ----------
    url    : Full URL to fetch
    params : Optional query-string parameters

    Returns
    -------
    requests.Response or None on non-retriable failure
    """
    headers = _random_headers()
    log.debug("Fetching: %s | params=%s", url, params)
    _polite_delay()

    resp = requests.get(
        url,
        headers=headers,
        params=params,
        timeout=REQUEST_TIMEOUT,
        allow_redirects=True,
    )

    if resp.status_code == 200:
        log.info("✓ %s [%d bytes]", url, len(resp.content))
        return resp

    if resp.status_code in (403, 429):
        log.warning("Rate-limited / blocked (%d) on %s – backing off", resp.status_code, url)
        time.sleep(random.uniform(10, 20))
        return None

    log.error("HTTP %d for %s", resp.status_code, url)
    return None
