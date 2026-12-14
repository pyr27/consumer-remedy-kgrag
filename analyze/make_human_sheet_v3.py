#!/usr/bin/env python3
"""사람 채점 시트 (docs/grader_v3.md 6절). AI 판정은 넣지 않는다.

    python analyze/make_human_sheet_v3.py

개발 42에서 근거 1개 문항 10 + 2개 이상 문항 10(시드 20261128), 대상 답변 = graph fill61(11-17 실행 v9_s55_graph_fill61_dev).
출력: data/v2/human_v3_points.csv  요점별 한 행 — 빈 칸 '판정'(일치/부분/누락/모순)·'메모'
      data/v2/human_v3_answers.csv 문항별 한 행 — 질문·답변 전문, 빈 칸 '답변 결론 유형'(확정/조건부/보류)·'메모'
채점 보류 요점(kca_0542-p1, kca_0861-p5)은 넣지 않는다. 정답 결론 유형·AI 점수는 시트에 넣지 않는다.
"""
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
from grade_v3_code import V2, load_points  # noqa: E402

SEED, RUN = 20261128, "v9_s55_graph_fill61_dev"


def main() -> int:
    P, Q = load_points("dev")
    runs = {r["id"]: r for r in json.loads((ROOT / "results" / "v2" / f"run_{RUN}.json").read_text(encoding="utf-8"))}
    rng = random.Random(SEED)
    one = sorted(i for i in Q if len(Q[i]["명시 근거"].split()) == 1)
    many = sorted(i for i in Q if len(Q[i]["명시 근거"].split()) >= 2)
    ids = sorted(rng.sample(one, 10) + rng.sample(many, 10))
    prow, arow = [], []
    for n, i in enumerate(ids, 1):
        r = runs[i]
        question = f"{r.get('background', '')} {r['question']}".strip()
        arow.append({"번호": n, "qid": i, "질문": question, "답변(시스템)": r["model_answer"], "답변 결론 유형(확정/조건부/보류)": "", "메모": ""})
        for p in P[i]:
            if p["상태"] != "채점":
                continue
            prow.append({"번호": n, "qid": i, "point_id": p["point_id"], "중요도": p["중요도"], "유형": p["유형"], "요점": p["요점 문장"],
                         "판정 메모(있으면 따름)": p["판정 메모"], "판정(일치/부분/누락/모순)": "", "근거가 된 답변 문장(선택)": "", "메모": ""})
    for name, rows in (("human_v3_points.csv", prow), ("human_v3_answers.csv", arow)):
        with (V2 / name).open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (V2 / "human_v3_sample.json").write_text(json.dumps({"seed": SEED, "run": RUN, "ids": ids}, ensure_ascii=False), encoding="utf-8")
    print(f"문항 {len(ids)} (근거 1개 10 · 2개+ 10), 요점 {len(prow)} (핵심 {sum(p['중요도'] == '핵심' for p in prow)})")
    print(ids)
    return 0


if __name__ == "__main__":
    sys.exit(main())
