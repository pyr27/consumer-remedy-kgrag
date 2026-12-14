#!/usr/bin/env python3
"""보류 28문항: 생성 모델별(gpt-4o-mini / Claude Sonnet 5.5) 조건 비교표. 근거 묶음은 두 모델이 같다.

채점 기준 r2(조건부 답변을 거부로 처리하지 않음). 점수 출처: 저자 검수 파일(data/v2/scores_heldout_r2_author.csv)이
있으면 그 점수, 없으면 gpt-4o 1차 채점(results/v2/judge_*_r2.csv).
    python analyze/compare_models.py
"""

from __future__ import annotations

import csv
import json
from collections import Counter

from make_score_review import RES, REVIEW_SETS, V2

SET = "heldout_r2"
ROWS = [("naive", "naive"), ("cite (ID 인용 강제)", "cite"), ("graph (법령 지식그래프)", "graph"),
        ("oracle (정답 조문, 항 단위)", "oracle"), ("oracle_full (정답 조문 + 하위 호·목)", "oracle_full")]
MODELS = [("mini", "gpt-4o-mini"), ("s55", "Claude Sonnet 5.5")]


def scores(cond: str) -> tuple[dict[str, dict], str]:
    judged = {}
    for t in REVIEW_SETS[SET][cond]:
        judged.update({r["id"]: r for r in csv.DictReader((RES / f"judge_{t}_r2.csv").open(encoding="utf-8-sig"))})
    author = V2 / f"scores_{SET}_author.csv"
    if author.exists():
        rows = {r["id"]: r for r in csv.DictReader(author.open(encoding="utf-8-sig")) if r["cond"] == cond}
        for i, r in rows.items():
            for k in ("gold_in_context", "n_gold"):
                r[k] = judged[i][k]
        return rows, "저자 검수"
    return judged, "AI 1차"


def main() -> int:
    ids = [json.loads(l)["id"] for l in (V2 / "questions_heldout.jsonl").open(encoding="utf-8") if l.strip()]
    print("보류 28문항, 채점 기준 r2. 각 칸: 결론 일치 / **결론·근거 모두 정확** / 해로운 답 / 답변 유형(확정·조건부·보류)\n")
    print("| 조건 | " + " | ".join(m for _, m in MODELS) + " |")
    print("|---|" + "---|" * len(MODELS))
    graph = {}
    for label, cond in ROWS:
        cells = []
        for key, _ in MODELS:
            sc, src = scores(f"{key}_{cond}")
            g = [sc[i] for i in ids]
            kinds = Counter(r["answer_type"] for r in g)
            cells.append(f"{sum(r['conclusion'] == '2' for r in g)} / "
                         f"**{sum(r['conclusion'] == '2' and r['evidence'] == '2' for r in g)}** / "
                         f"{sum(r['harmful'] == 'True' for r in g)} / "
                         f"{kinds['확정']}·{kinds['조건부']}·{kinds['보류']} ({src})")
            if cond == "graph":
                graph[key] = sc
        print(f"| {label} | " + " | ".join(cells) + " |")

    print("\ngraph를 검색 결과로 나눔 (결론·근거 모두 정확 / 문항 수):")
    full = [i for i in ids if graph["mini"][i]["gold_in_context"] == graph["mini"][i]["n_gold"]]
    part = [i for i in ids if i not in full]
    for key, label in MODELS:
        sc = graph[key]
        ok = lambda g: sum(sc[i]["conclusion"] == "2" and sc[i]["evidence"] == "2" for i in g)
        print(f"  {label:18} 정답 근거가 묶음에 다 있음 {ok(full)}/{len(full)}, 일부·전부 빠짐 {ok(part)}/{len(part)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
