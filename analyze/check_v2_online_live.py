#!/usr/bin/env python3
"""1단계 확인(12-05): 실제 그래프·실제 LLM으로 순서대로/동시 실행의 생성 입력이 같은지. 생성(Anthropic)은 부르지 않는다.
라우팅·품목·범위 판별은 캐시(같은 질문은 같은 답), 질문 임베딩은 이 실행 안에서 같은 글이면 같은 벡터를 쓰게 고정한다
(임베딩 API는 호출마다 값이 미세하게 달라 순서와 무관하게 묶음이 흔들리기 때문 — CLAUDE.md 6번).

    ITEM_VERSION=i4 ITEM_MODEL=gpt-4o NEO4J_URI=bolt://localhost:7688 python analyze/check_v2_online_live.py
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "kg")]
import retrieve as R  # noqa: E402
from build_graph import connect  # noqa: E402

_orig = R.embed_query
R.embed_query = lru_cache(maxsize=None)(lambda t: tuple(_orig(t)))
_wrapped = R.embed_query
R.embed_query = lambda t: list(_wrapped(t))
from rag.v2_online import build_inputs  # noqa: E402

qs = [json.loads(l) for l in open(ROOT / "data" / "demo" / "speed_questions.jsonl", encoding="utf-8") if l.strip()]
d = connect()
bad = 0
for q in qs:
    a = build_inputs(d, q["question"], parallel=False)
    for _ in range(3):
        b = build_inputs(d, q["question"], parallel=True)
        same = all(a[k] == b[k] for k in ("scope", "categories", "items", "unit_ids", "item_slot", "system", "user"))
        bad += not same
    print(q["id"], "같음" if same else "다름", len(a["unit_ids"]), len(a["item_slot"]))
d.close()
print("다른 경우", bad, "/", 3 * len(qs))
