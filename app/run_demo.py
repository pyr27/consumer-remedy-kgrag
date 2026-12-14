#!/usr/bin/env python3
"""데모 질문을 Chainlit 화면과 같은 파이프라인(app.app.run_pipeline)으로 돌린다 — 화면 없이 (11-23).

    python app/run_demo.py [--q data/demo/demo_questions.jsonl] [--out results/demo/demo_run.json]

스트리밍은 가짜 메시지 객체로 받아 조각 수와 꼬리 블록 노출 여부만 센다. 출력: 질문별 시간·scope·결론 유형·처리·인용 ID·화면 텍스트.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chainlit as cl  # noqa: E402

cl.run_sync = lambda coro: asyncio.run(coro)  # 화면 없이: 코루틴을 바로 실행

import app.app as A  # noqa: E402
from app.display import cited_ids, compose  # noqa: E402


class FakeMsg:
    def __init__(self):
        self.content, self.tokens = "", 0

    async def stream_token(self, t):
        self.content += t
        self.tokens += 1

    async def update(self):
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", default=str(ROOT / "data" / "demo" / "demo_questions.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results" / "demo" / "demo_run.json"))
    args = ap.parse_args()
    qs = [json.loads(l) for l in Path(args.q).open(encoding="utf-8") if l.strip()]
    out = []
    for q in qs:
        m, t = FakeMsg(), time.time()
        s = A.run_pipeline(q["question"], m)
        screen = compose(s["final_answer"], s.get("procedure", ""))
        body_ids = cited_ids(s["final_answer"])
        rec = {**q, "seconds": round(time.time() - t, 1), "scope": s.get("scope"), "final_type": s.get("final_type"),
               "final_action": s.get("final_action"), "categories": s.get("categories"), "guide_type": s.get("guide_type"),
               "stream_chunks": m.tokens, "tail_leaked": "결론 유형" in m.content, "answer_ids": body_ids,
               "procedure_ids": cited_ids(s.get("procedure", "")), "pack_size": len(s.get("pack") or []),
               "n_sonnet": sum(c["kind"] != "verify" for c in s.get("calls") or []),
               "regen_reasons": s.get("regen_reasons"), "screen": screen}
        out.append(rec)
        print(f"{q['id']} {rec['seconds']}s scope={rec['scope']} {rec['final_type']} {rec['final_action']} 인용 {len(body_ids)} 조각 {m.tokens}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
