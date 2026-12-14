#!/usr/bin/env python3
"""1단계(12-05) 속도 측정: v2-final 온라인 경로를 고치기 전(순서대로·캐시 없음) / 고친 뒤(동시 실행·시스템 프롬프트 캐시)로 비교.

    ITEM_VERSION=i4 ITEM_MODEL=gpt-4o NEO4J_URI=bolt://localhost:7688 python analyze/time_v2_online.py

질문: data/demo/speed_questions.jsonl(가상 질문 5개, AI 작성 — 평가 문항 아님). 질문마다 '전' 1회 → '후' 1회.
라우팅·품목·범위 판별 캐시는 실행마다 빈 임시 파일을 써서 매번 실제로 호출한다(캐시 적중으로 빨라 보이지 않게). 질문 임베딩은 원래 캐시가 없다.
첫 글자 = 질문을 받은 때부터 답변 글의 첫 조각까지, 전체 = 답변 끝까지(초). 결과 results/v2/time_v2_online_<tag>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "kg")]


def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="1205")
    ap.add_argument("--questions", default=str(ROOT / "data" / "demo" / "speed_questions.jsonl"))
    a = ap.parse_args()
    assert os.environ.get("ITEM_VERSION") == "i4" and os.environ.get("ITEM_MODEL") == "gpt-4o", "v2-final 품목 판별(i4·gpt-4o)로 실행"
    assert os.environ.get("NEO4J_URI", "").endswith("7688"), "v2 복원 그래프(bolt 7688)"
    import anthropic
    import retrieve as R
    from build_graph import connect

    import pipeline.scope as S
    from rag.v2_online import answer
    qs = [json.loads(l) for l in open(a.questions, encoding="utf-8") if l.strip()]
    d, client = connect(), anthropic.Anthropic()
    tmp = Path(tempfile.mkdtemp())
    rows = []
    try:
        for q in qs:
            for mode, par, cache in (("전", False, False), ("후", True, True)):
                R.ROUTE_CACHE = tmp / f"route_{q['id']}_{mode}.jsonl"
                S.CACHE = tmp / f"scope_{q['id']}_{mode}.jsonl"
                out = answer(d, client, q["question"], parallel=par, cache_prompt=cache)
                r = {"id": q["id"], "mode": mode, "scope": out["scope"], "categories": out["categories"], "items": out["items"],
                     "n_units": len(out.get("unit_ids") or []), "slot": len(out.get("item_slot") or []),
                     "t_prep": round(out["t_prep"], 2), "t_inputs": round(out["t_inputs"], 2),
                     "t_first_gen": out.get("t_first_gen") and round(out["t_first_gen"], 2),
                     "t_first": out["t_first"] and round(out["t_first"], 2), "t_total": round(out["t_total"], 2),
                     "usage": out.get("usage")}
                rows.append(r)
                print(json.dumps(r, ensure_ascii=False), flush=True)
    finally:
        d.close()
    summ = {}
    for mode in ("전", "후"):
        g = [r for r in rows if r["mode"] == mode and r["t_first"] is not None]
        summ[mode] = {k: {"median": round(statistics.median([r[k] for r in g]), 2), "p95": round(pct([r[k] for r in g], 0.95), 2)}
                      for k in ("t_prep", "t_inputs", "t_first", "t_total")}
        summ[mode]["cache_hit"] = f"{sum(1 for r in g if (r['usage'] or {}).get('cache_read', 0) > 0)}/{len(g)}"
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    (ROOT / "results" / "v2" / f"time_v2_online_{a.tag}.json").write_text(json.dumps({"rows": rows, "summary": summ}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
