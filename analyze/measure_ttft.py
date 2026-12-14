#!/usr/bin/env python3
"""답변 생성의 첫 글자까지 시간(ttft)과 전체 시간을 잰다 (12-03, 되묻기 설계 6절). 답변은 저장·채점하지 않는다 — 시간만.

    python analyze/measure_ttft.py --run v13_s55_p1b_dev --n 8 --efforts high,medium

입력은 기존 개발 실행의 저장 묶음 글(context)과 그 실행의 프롬프트다(검색·임베딩 호출 없음). 문항은 qid 순서로 고르게 n개.
같은 문항을 추론 강도별로 한 번씩 스트리밍으로 부른다. 기록은 results/call_log.jsonl(stage 'ttft_probe:<effort>')과 표 출력.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluate_v2 import PROMPTS, SYSTEM_GRAPH, USER_TMPL  # noqa: E402
from rag import calllog  # noqa: E402
from rag.stream import stream_sonnet  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v13_s55_p1b_dev")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--efforts", default="high,medium")
    ap.add_argument("--prompt", default="p1b", choices=list(PROMPTS))
    a = ap.parse_args()
    if "final" in a.run:
        sys.exit("[중단] 최종 세트 실행은 쓰지 않는다")
    rows = sorted(json.loads((ROOT / "results" / "v2" / f"run_{a.run}.json").read_text(encoding="utf-8")), key=lambda r: r["id"])
    rows = rows[::max(1, len(rows) // a.n)][:a.n]
    system = PROMPTS[a.prompt] or SYSTEM_GRAPH
    out = {e: [] for e in a.efforts.split(",")}
    print("| qid | " + " | ".join(f"{e}: 첫 글자 / 전체(초) / 출력 토큰" for e in out) + " |\n|---|" + "---|" * len(out))
    for r in rows:
        user = USER_TMPL.format(background=r.get("background", ""), question=r["question"], context=r["context"])
        cells = []
        for e in out:
            calllog.set_qid(r["id"])
            import time
            t0 = time.time()
            _, (tin, tout), ttft = stream_sonnet(system, user, effort=e, stage=f"ttft_probe:{e}")
            out[e].append((ttft, time.time() - t0, tout))
            cells.append(f"{ttft:.1f} / {time.time() - t0:.1f} / {tout}")
        print(f"| {r['id']} | " + " | ".join(cells) + " |", flush=True)
    for e, v in out.items():
        tt, tot = [x[0] for x in v], [x[1] for x in v]
        print(f"{e}: 첫 글자 중앙값 {statistics.median(tt):.1f}초 (최소 {min(tt):.1f} ~ 최대 {max(tt):.1f}), 5초 이내 {sum(t <= 5 for t in tt)}/{len(tt)} | "
              f"전체 중앙값 {statistics.median(tot):.1f}초 | 출력 토큰 중앙값 {int(statistics.median(x[2] for x in v))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
