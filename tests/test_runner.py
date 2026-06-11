from evals.run_evals import summarize, render_markdown

ROWS = [
    {"adversarial": False, "recall": 1.0, "refusal_ok": True, "grounded": True,
     "relevant": True, "cost": 0.002, "latency_ms": 1200, "in_tok": 900, "out_tok": 120},
    {"adversarial": True, "recall": None, "refusal_ok": True, "grounded": None,
     "relevant": None, "cost": 0.001, "latency_ms": 800, "in_tok": 500, "out_tok": 20},
]

def test_summarize_aggregates():
    s = summarize(ROWS)
    assert s["recall_at_k"] == 1.0
    assert s["refusal_accuracy"] == 1.0
    assert s["faithfulness"] == 1.0
    assert s["n"] == 2
    assert round(s["avg_cost"], 4) == 0.0015

def test_render_markdown_has_both_columns():
    md = render_markdown(summarize(ROWS), summarize(ROWS))
    assert "code" in md and "n8n" in md
    assert "recall@k" in md.lower()
