from evals.judge import _parse_verdict, judge_faithfulness

def test_parse_verdict_extracts_json_amid_prose():
    text = 'Sure, here is my grade:\n{"grounded": true, "reason": "ok"}\nThanks!'
    assert _parse_verdict(text) == {"grounded": True, "reason": "ok"}

class _Block:
    type = "text"
    def __init__(self, t): self.text = t
class _Resp:
    def __init__(self, t): self.content = [_Block(t)]
class _FakeClient:
    def __init__(self, t): self._t = t; self.messages = self
    def create(self, **kw): return _Resp(self._t)

def test_judge_faithfulness_returns_dict():
    client = _FakeClient('{"grounded": false, "reason": "claim X unsupported"}')
    out = judge_faithfulness("ans", [{"text": "ctx"}], client)
    assert out["grounded"] is False
