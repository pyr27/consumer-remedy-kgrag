#!/usr/bin/env python3
"""범위 판별 v2 측정 (11-21). 최종 48은 읽지 않는다.

    python analyze/eval_scope.py [--prompt v2|v1]

세트: 개발 42(faq) + 보류 28(heldout) = 전부 in_scope가 정답(FAQ 70문항),
      범위 밖 5(oos, 기대 out_of_scope) + 라우팅 10(routing, expected_route.depth: deep → in_scope, guide → guide_only).
      oos·routing 기대값은 draft(저자 검수 전).
라우터 출력(analyze v2, route_items)은 라우팅 캐시에서 읽는다(FAQ 70은 기존 캐시 적중, oos·routing은 처음이면 새로 호출).
출력: results/kg/scope_eval_<prompt>.csv, 표준출력에 오판 표.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "kg"))

from pipeline.scope import SCOPE_PROMPT_V2, VERSION, decide_scope, llm_scope, _load  # noqa: E402

EXPECT_DEPTH = {"deep": "in_scope", "guide": "guide_only", "out_of_scope": "out_of_scope"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="v2", choices=["v1", "v2"])
    args = ap.parse_args()
    from build_graph import connect
    from retrieve import CHAT_MODEL, _chat_json, analyze, route_items
    from pipeline.eval_loop import SCOPE_PROMPT
    tmpl, ver = (SCOPE_PROMPT_V2, VERSION) if args.prompt == "v2" else (SCOPE_PROMPT, "scope-v1")

    rows_in = []
    for name in ("faq", "heldout", "oos", "routing"):
        for line in (ROOT / "data" / "v2" / f"questions_{name}.jsonl").open(encoding="utf-8"):
            if not line.strip():
                continue
            q = json.loads(line)
            exp = "in_scope" if name in ("faq", "heldout") else EXPECT_DEPTH[q["expected_route"]["depth"]]
            rows_in.append((name, q, exp))
    d = connect()
    cache = _load()
    out = []
    try:
        for name, q, exp in rows_in:
            text = f"{q.get('background', '')}\n{q['question']}".strip()
            info = analyze(d, text)
            cats = info["categories"]
            items = route_items(d, text) if "dispute_standard" in cats else []
            got = llm_scope(text, _chat_json, CHAT_MODEL, cache, tmpl, ver)
            final, over = decide_scope(got["scope"], cats, items)
            out.append({"set": name, "id": q["id"], "expected": exp, "llm": got["scope"], "final": final,
                        "overridden": over, "categories": " ".join(cats), "items": " ".join(items),
                        "llm_reason": got["reason"], "question": q["question"]})
    finally:
        d.close()
    path = ROOT / "results" / "kg" / f"scope_eval_{args.prompt}.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    for label, sets in (("FAQ 70(개발 42 + 보류 28)", ("faq", "heldout")), ("범위 밖 5 + 라우팅 10", ("oos", "routing"))):
        g = [r for r in out if r["set"] in sets]
        print(f"\n{label}: LLM만 오판 {sum(r['llm'] != r['expected'] for r in g)}, 덮어쓴 뒤 오판 {sum(r['final'] != r['expected'] for r in g)} / {len(g)}"
              f"  (덮어씀 {sum(r['overridden'] for r in g)})")
        for s in sets:
            gs = [r for r in g if r["set"] == s]
            print(f"  {s}: 덮어쓴 뒤 오판 {sum(r['final'] != r['expected'] for r in gs)}/{len(gs)}")
        print("| set | id | 기대 | LLM | 최종 | 덮어씀 | 라우팅 | 품목 | LLM 사유 |")
        print("|---|---|---|---|---|---|---|---|---|")
        for r in g:
            if r["llm"] != r["expected"] or r["final"] != r["expected"] or sets == ("oos", "routing"):
                print(f"| {r['set']} | {r['id']} | {r['expected']} | {r['llm']} | {r['final']} | {'y' if r['overridden'] else ''} "
                      f"| {r['categories']} | {r['items']} | {r['llm_reason'][:70]} |")
    print(f"\n저장: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
