import requests
from src import config


def query_code(question: str, k: int) -> dict:
    r = requests.post(f"{config.CODE_API_URL}/query",
                      json={"question": question, "k": k}, timeout=120)
    r.raise_for_status()
    return r.json()


def query_n8n(question: str, k: int) -> dict:
    r = requests.post(config.N8N_QUERY_WEBHOOK_URL,
                      json={"question": question, "k": k}, timeout=120)
    r.raise_for_status()
    return r.json()


def get_backend(target: str):
    if target == "code":
        return query_code
    if target == "n8n":
        return query_n8n
    raise ValueError(f"unknown target {target}")
