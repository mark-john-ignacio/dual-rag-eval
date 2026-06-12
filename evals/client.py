import time

import requests

from src import config


def _post_with_retries(url: str, payload: dict, timeout: int = 90, retries: int = 4) -> dict:
    """POST with retries — tolerates intermittent slow calls (e.g. an occasional
    slow n8n->HF round-trip). Fails a stuck call fast, then retries."""
    last = None
    for attempt in range(retries):
        try:
            r = requests.post(url, json=payload, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except requests.exceptions.RequestException as e:
            last = e
            time.sleep(2 ** attempt)
    raise last


def query_code(question: str, k: int) -> dict:
    return _post_with_retries(f"{config.CODE_API_URL}/query", {"question": question, "k": k})


def query_n8n(question: str, k: int) -> dict:
    return _post_with_retries(config.N8N_QUERY_WEBHOOK_URL, {"question": question, "k": k})


def get_backend(target: str):
    if target == "code":
        return query_code
    if target == "n8n":
        return query_n8n
    raise ValueError(f"unknown target {target}")
