"""rag/v2_online.py: 동시 실행(parallel)과 프롬프트 캐시(cache_prompt)가 생성 입력을 바꾸지 않는지 (네트워크·DB 없이).

    python -m pytest -q rag/test_v2_online.py
"""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "kg")]


def _jitter():
    time.sleep(random.uniform(0, 0.02))  # 완료 순서를 섞는다


@pytest.fixture
def fake(monkeypatch):
    import retrieve as R

    import pipeline.clarify_retrieve as CR
    import pipeline.scope as S
    calls = []

    def analyze(d, text):
        _jitter(); calls.append("analyze")
        std = "냉장고" in text
        return {"categories": ["ecommerce"] + (["dispute_standard"] if std else []), "keywords": ["청약철회"], "issue": "환불"}

    def route_items(d, text):
        _jitter(); calls.append("items")
        return ["item-04-11", "item-03-02"] if "냉장고" in text or "가방" in text else []

    def llm_scope(text, chat_json, model, *a, **k):
        _jitter(); calls.append("scope")
        return {"scope": "in_scope", "reason": ""}

    def retrieve(d, text, cats, rewrite=None, by_article=True, items=None, fill=0):
        _jitter()
        ids = [f"ecom-17-{i}" for i in range(1, 6)] + ([f"stdr-{it}-r01" for it in items] if items else [])
        return R.Pack(text, cats, ids[:2], [R.Item(u, "진입", "검색") for u in ids])

    def item_rows(d, text, info, it, k=400):
        _jitter()
        return [(f"stdr-{it}-r{n:02d}", 1.0 / n) for n in range(1, 9)] + [("ecom-17-1", 0.01)]

    def cap_by_type(d, ranked, k=8, cap=2):
        return ranked[:k]

    def fill_text(d, items):
        for i in items:
            i.text, i.path = f"본문 {i.unit_id}", f"경로 {i.unit_id}"

    monkeypatch.setattr(R, "analyze", analyze)
    monkeypatch.setattr(R, "route_items", route_items)
    monkeypatch.setattr(R, "retrieve", retrieve)
    monkeypatch.setattr(R, "fill_text", fill_text)
    monkeypatch.setattr(S, "llm_scope", llm_scope)
    monkeypatch.setattr(CR, "item_rows", item_rows)
    monkeypatch.setattr(CR, "cap_by_type", cap_by_type)
    return calls


@pytest.mark.parametrize("q", ["온라인에서 산 가방을 반품하고 싶어요", "냉장고가 고장 났어요", "헬스장 환불"])
def test_parallel_same_inputs(fake, q):
    from rag.v2_online import build_inputs
    seq = build_inputs(None, q, "배경", parallel=False)
    for _ in range(5):
        par = build_inputs(None, q, "배경", parallel=True)
        for k in ("scope", "categories", "items", "unit_ids", "item_slot", "system", "user"):
            assert par[k] == seq[k], k
    assert {"scope", "analyze", "items"} <= set(fake)


def test_slot_rules(fake):
    from rag.v2_online import build_inputs
    out = build_inputs(None, "온라인에서 산 가방을 반품하고 싶어요", parallel=True)
    # 품목 2개 → 4 + 4, fill61에 이미 든 단위(ecom-17-1)는 빠진다, 묶음 뒤에 붙는다
    assert len(out["item_slot"]) == 8 and "ecom-17-1" not in out["item_slot"]
    assert out["unit_ids"][-8:] == out["item_slot"]
    std = build_inputs(None, "냉장고가 고장 났어요", parallel=True)  # 품목 기준으로 라우팅된 질문은 업종 자리 없음
    assert std["item_slot"] == []


class _Stream:
    def __init__(self, rec, kw):
        rec.append(kw)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    @property
    def text_stream(self):
        yield "답변"

    def get_final_message(self):
        return SimpleNamespace(usage=SimpleNamespace(input_tokens=10, output_tokens=5, cache_creation_input_tokens=0, cache_read_input_tokens=0))


def test_cache_prompt_same_text(monkeypatch):
    from rag import calllog, v2_online
    monkeypatch.setattr(calllog, "log", lambda **k: None)
    rec = []
    client = SimpleNamespace(messages=SimpleNamespace(stream=lambda **kw: _Stream(rec, kw)))
    v2_online.generate(client, "시스템 글", "사용자 글", cache_prompt=False)
    v2_online.generate(client, "시스템 글", "사용자 글", cache_prompt=True)
    a, b = rec
    assert a["system"] == "시스템 글"
    assert b["system"] == [{"type": "text", "text": "시스템 글", "cache_control": {"type": "ephemeral"}}]
    assert a["messages"] == b["messages"] and a["output_config"] == b["output_config"] == {"effort": "medium"}
    assert a["model"] == b["model"] == "claude-sonnet-5-5"
