import argparse
import json
import time
from pathlib import Path
from statistics import mean

from anthropic import Anthropic

from src import config
from evals.client import get_backend
from evals import metrics, judge


def load_gold(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def run_target(target: str, gold: list[dict], k: int) -> list[dict]:
    backend = get_backend(target)
    jclient = Anthropic(api_key=config.ANTHROPIC_API_KEY)
    rows = []
    for item in gold:
        t0 = time.time()
        resp = backend(item["question"], k)
        wall = int((time.time() - t0) * 1000)
        adv = item.get("adversarial", False)
        refused = metrics.is_refusal(resp["answer"])
        row = {
            "question": item["question"],
            "adversarial": adv,
            "recall": metrics.recall_at_k(item["gold_doc_ids"], resp["retrieved"]),
            "refusal_ok": metrics.refusal_correct(adv, resp["answer"]),
            "cost": metrics.cost_usd(resp["usage"], config.PRICING),
            "latency_ms": resp.get("latency_ms", wall),
            "in_tok": resp["usage"]["input_tokens"],
            "out_tok": resp["usage"]["output_tokens"],
            "grounded": None,
            "relevant": None,
        }
        if not adv and not refused:
            row["grounded"] = bool(judge.judge_faithfulness(resp["answer"], resp["retrieved"], jclient).get("grounded"))
            row["relevant"] = bool(judge.judge_relevance(item["question"], item["reference_answer"], resp["answer"], jclient).get("relevant"))
        rows.append(row)
    return rows


def _avg(vals):
    vals = [v for v in vals if v is not None]
    return mean(vals) if vals else None


def summarize(rows: list[dict]) -> dict:
    answerable = [r for r in rows if not r["adversarial"]]
    judged = [r for r in answerable if r["grounded"] is not None]
    return {
        "n": len(rows),
        "recall_at_k": _avg([r["recall"] for r in answerable]),
        "refusal_accuracy": _avg([1.0 if r["refusal_ok"] else 0.0 for r in rows]),
        "faithfulness": _avg([1.0 if r["grounded"] else 0.0 for r in judged]),
        "answer_relevance": _avg([1.0 if r["relevant"] else 0.0 for r in judged]),
        "avg_latency_ms": _avg([r["latency_ms"] for r in rows]),
        "avg_cost": _avg([r["cost"] for r in rows]),
        "total_cost": sum(r["cost"] for r in rows if r["cost"]),
    }


def _fmt(v, pct=False):
    if v is None:
        return "—"
    return f"{v*100:.0f}%" if pct else (f"{v:.4f}" if isinstance(v, float) else str(v))


def render_markdown(code: dict, n8n: dict) -> str:
    rows = [
        ("recall@k", "recall_at_k", True),
        ("faithfulness", "faithfulness", True),
        ("answer relevance", "answer_relevance", True),
        ("refusal accuracy", "refusal_accuracy", True),
        ("avg latency (ms)", "avg_latency_ms", False),
        ("avg cost ($)", "avg_cost", False),
        ("total cost ($)", "total_cost", False),
    ]
    out = ["# Eval Results — code vs n8n", "",
           "| Metric | code | n8n |", "|---|---|---|"]
    for label, key, pct in rows:
        out.append(f"| {label} | {_fmt(code.get(key), pct)} | {_fmt(n8n.get(key), pct)} |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["code", "n8n", "both"], default="both")
    ap.add_argument("--gold", default="evals/gold.jsonl")
    ap.add_argument("--k", type=int, default=config.TOP_K)
    a = ap.parse_args()
    gold = load_gold(a.gold)

    summaries = {}
    for tgt in (["code", "n8n"] if a.target == "both" else [a.target]):
        rows = run_target(tgt, gold, a.k)
        summaries[tgt] = summarize(rows)
        print(f"\n== {tgt} ==")
        for kk, vv in summaries[tgt].items():
            print(f"  {kk}: {vv}")

    if "code" in summaries and "n8n" in summaries:
        md = render_markdown(summaries["code"], summaries["n8n"])
        Path("evals/results.md").write_text(md, encoding="utf-8")
        print("\nWrote evals/results.md\n")
        print(md)


if __name__ == "__main__":
    main()
