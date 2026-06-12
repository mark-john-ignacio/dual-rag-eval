"""Verify both backends retrieve the same top chunk for probe queries.

If the two embedders had diverged, the top-1 retrieved doc_ids would disagree.
Run with the FastAPI server up and the n8n query workflow active.
"""
import requests

from src import config

PROBES = [
    "How long do refunds take?",
    "What is the late fee after net-30?",
    "Do you accept cryptocurrency?",
    "How are mid-cycle upgrades billed?",
    "What is the chargeback fee?",
    "How many seats does the Growth plan include?",
    "How long are invoices retained?",
    "When does the fiscal year start?",
]


def top1(backend_url: str, q: str) -> str:
    r = requests.post(backend_url, json={"question": q, "k": 5}, timeout=120)
    r.raise_for_status()
    return r.json()["retrieved"][0]["doc_id"]


def main() -> None:
    agree = 0
    for q in PROBES:
        c = top1(f"{config.CODE_API_URL}/query", q)
        n = top1(config.N8N_QUERY_WEBHOOK_URL, q)
        ok = c == n
        agree += ok
        print(f"{'OK ' if ok else 'XX '} code={c:<26} n8n={n:<26} :: {q}")
    print(f"\ntop-1 agreement: {agree}/{len(PROBES)}")


if __name__ == "__main__":
    main()
