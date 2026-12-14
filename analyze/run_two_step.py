#!/usr/bin/env python3
"""2단계 후보 (B) 두 단계 생성 — 개발 42 전체 1회 (12-05, docs/final_candidates.md 2절 (B)).

    python analyze/run_two_step.py --base v20_cand_m5o_r1_dev --tag cB_m5o_dev

묶음·사용자 메시지는 기준 실행(저장 묶음 m5o)의 context를 그대로 쓴다(검색 다시 하지 않음). 시스템 = p1b_rec.
출력: results/v2/run_<tag>.json(기준 실행 형식 + two_step 칸), summary_<tag>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT)]
OUT = ROOT / "results" / "v2"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ids", default="")
    a = ap.parse_args()
    import anthropic

    from evaluate_v2 import PROMPTS, USER_TMPL
    from rag.two_step import two_step
    base = json.loads((OUT / f"run_{a.base}.json").read_text(encoding="utf-8"))
    cfg = json.loads((OUT / f"summary_{a.base}.json").read_text(encoding="utf-8"))["config"]
    assert cfg["prompt"] == "p1b_rec" and cfg["effort"] == "medium"
    want = set(filter(None, a.ids.split(",")))
    client = anthropic.Anthropic(max_retries=6)
    out = []
    for r in base:
        if want and r["id"] not in want:
            continue
        user = USER_TMPL.format(background=r.get("background", ""), question=r["question"], context=r["context"])
        g = two_step(client, PROMPTS["p1b_rec"], user, set(r["provided_units"]), qid=r["id"])
        out.append({**{k: v for k, v in r.items() if k not in ("tokens_in_out",)}, "model_answer": g["text"],
                    "two_step": {k: g[k] for k in ("step1", "step2", "t_first", "t_total")}})
        s1 = g["step1"]
        print(f"  {r['id']} 목록 {s1['n_items']}개(뺀 것 {s1['dropped']}, 읽기 {'성공' if s1['parsed'] else '실패'}) "
              f"1차 {s1['seconds']:.1f}초 → 첫 글자 {g['t_first']:.1f}초, 전체 {g['t_total']:.1f}초, {len(g['text'])}자", flush=True)
    (OUT / f"run_{a.tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / f"summary_{a.tag}.json").write_text(json.dumps({"config": {**cfg, "candidate": "B_two_step", "base_run": a.base}}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
