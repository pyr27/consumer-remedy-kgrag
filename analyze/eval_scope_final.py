#!/usr/bin/env python3
"""최종 48 범위 판별 오탐률 (12-05 저자 지시: 판별기 48회 호출, OpenAI). 판별기는 scope v2r2 그대로, 라우터 덮어쓰기 끔(최종 설정과 같음).
최종 48은 모두 소비자원 FAQ라 정답은 in_scope — in_scope가 아닌 판정 = 오탐(답변 대신 기관 안내로 빠지는 경우).

    python analyze/eval_scope_final.py      → results/kg/scope_eval_final.csv (문항 문장은 싣지 않는다)
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "kg")]
from pipeline.scope import _load, llm_scope  # noqa: E402
from retrieve import CHAT_MODEL, _chat_json  # noqa: E402

qs = [json.loads(l) for l in (ROOT / "data" / "v2" / "questions_final.jsonl").open(encoding="utf-8") if l.strip()]
cache = _load()
rows = []
for q in qs:
    text = f"{q.get('background', '')}\n{q['question']}".strip()
    got = llm_scope(text, _chat_json, CHAT_MODEL, cache)
    rows.append({"id": q["id"], "dispute_type": q.get("dispute_type", ""), "llm": got["scope"], "reason": got["reason"]})
out = ROOT / "results" / "kg" / "scope_eval_final.csv"
with out.open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
bad = [r for r in rows if r["llm"] != "in_scope"]
print(f"최종 48 범위 판별 오탐 {len(bad)}/{len(rows)} (판별기 {CHAT_MODEL}, scope v2r2)")
for r in bad:
    print(f"  {r['id']} {r['dispute_type']} → {r['llm']} | {r['reason']}")
