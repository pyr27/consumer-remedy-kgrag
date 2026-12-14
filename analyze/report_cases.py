#!/usr/bin/env python3
"""새 세트(피해구제사례 30, 12-05) 채점 보고 표. 모델 호출 없음.

    python analyze/report_cases.py     # → results/v2/report_cases_C2.md

조건 (1) 검색 없음 · (5) v2-final · (6) v1 원본, 각 1회 생성 · 판정 C2(claude-opus-5-5 effort low, Batch) 1회 채점 — AI 채점.
하위 집합은 채점 전에 고정한 data/v2/cases_subsets.csv(docs/cases_subsets.md): 전체 / 말뭉치 안 / 말뭉치 밖.
지표는 score_points_v3.metrics와 같다(일치 1 / 부분 0.5 / 누락 0 / 모순 -1, 가중치는 저자 값).
'명시 근거가 있는 문항의 내용+근거' = 유형 뺀 내용이 맞고 명시 근거를 전부 인용한 문항 수 / 명시 근거가 있는 문항 수.
  v2 조건은 정답 v2 ID(contexts) 그대로, v1 조건은 contexts_v1(대응표 역변환, 'a|b' = 그중 하나)로 대조한다(12-05, 최종 48의 15절을 방향만 뒤집어 적용).
  v1 조건의 엄격값(v2 ID 그대로 대조 = 채점기 코드 값)도 함께 낸다. 검색 없음은 ID 인용이 없어 '해당 없음'.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
from gold_ids import tok_hit  # noqa: E402
from grade_v3_code import load_points  # noqa: E402
from score_points_v3 import metrics  # noqa: E402

OUT = ROOT / "results" / "v2"
CONDS = [("(1) 검색 없음", "cas1_noret_r1", None), ("(5) v2-final", "cas5_v2final_r1", "contexts"), ("(6) v1 원본", "cas6_v1_r1", "contexts_v1")]


def main() -> int:
    P, Q = load_points("cases")
    qs = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "data" / "v2" / "questions_cases.jsonl").open(encoding="utf-8") if l.strip()}
    sub = {r["qid"]: r["하위 집합"] for r in csv.DictReader((ROOT / "data" / "v2" / "cases_subsets.csv").open(encoding="utf-8-sig"))}
    subsets = [("전체", sorted(Q)), ("말뭉치 안", sorted(i for i in Q if sub[i] == "말뭉치 안")), ("말뭉치 밖", sorted(i for i in Q if sub[i] == "말뭉치 밖"))]
    L = ["# 새 세트(피해구제사례 30) 채점 결과 — AI 채점(판정 C2 = claude-opus-5-5 effort low, Batch), 생성·채점 각 1회", "",
         "요점표 고정본 points_cases_fixed.csv(141요점 · 핵심 82). 하위 집합은 채점 전에 고정(docs/cases_subsets.md).",
         "점수 = 일치 1 / 부분 0.5 / 누락 0 / 모순 -1의 문항 평균(가중치는 저자 값). 표본이 작아(30문항, 각 1회) 2~3문항 차이는 실행 간 흔들림과 구분되지 않는다.", ""]
    for sname, ids in subsets:
        Qs = {i: Q[i] for i in ids}
        gold_ids = [i for i in ids if qs[i]["contexts"]]
        one = [i for i in gold_ids if len(qs[i]["contexts"]) == 1]
        many = [i for i in gold_ids if len(qs[i]["contexts"]) >= 2]
        ncore = sum(p["상태"] == "채점" and p["중요도"] == "핵심" for i in ids for p in P[i])
        L += [f"## {sname} ({len(ids)}문항, 핵심 요점 {ncore}, 명시 근거가 있는 문항 {len(gold_ids)} = 근거 1개 {len(one)} · 2개+ {len(many)})", "",
              "| 조건 | 핵심 요점 일치 | 핵심 부분 | 핵심 모순 | 모순(부수 포함) | 점수: 핵심 | 점수: 전체 | 유형 뺀 내용 | 내용+근거(명시 근거 있는 문항) | 근거 1개 | 근거 2개+ |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        notes = []
        for name, tag, key in CONDS:
            f = OUT / f"grade_v3_{tag}_C2_v3p3.json"
            if not f.exists():
                L.append(f"| {name} | 채점본 없음 |" + " |" * 10)
                continue
            G = json.loads(f.read_text(encoding="utf-8"))["items"]
            m = metrics(G, P, Qs)
            if m is None:
                L.append(f"| {name} | 판정 누락 |" + " |" * 10)
                continue
            if key is None:
                cite, c1, c2 = "해당 없음", "-", "-"
            else:
                full = {i: bool(G[i]["summary"]["correct_content_no_type"]) and all(tok_hit(t, set(G[i]["code"]["cited"])) for t in qs[i][key]) for i in gold_ids}
                cite = f"{sum(full.values())}/{len(gold_ids)}"
                c1, c2 = f"{sum(full[i] for i in one)}/{len(one)}", f"{sum(full[i] for i in many)}/{len(many)}"
                if key == "contexts_v1":
                    strict = sum(bool(G[i]["summary"]["correct_full_no_type"]) for i in gold_ids)
                    notes.append(f"(6)의 내용+근거 엄격값(정답 v2 ID 그대로 = 채점기 코드 값): {strict}/{len(gold_ids)}")
            L.append(f"| {name} | {m['핵심 일치']}/{m['핵심 요점']} | {m['핵심 부분']} | {m['핵심 모순']} | {m['모순(부수 포함)']} | {m['점수 core']:.3f} | {m['점수 all']:.3f} | "
                     f"{m['내용']}/{len(ids)} | {cite} | {c1} | {c2} |" + (f" (미확정·무효 {m['미확정·무효']})" if m["미확정·무효"] else ""))
        L += [""] + [f"- {n}" for n in notes] + [""]
    out = OUT / "report_cases_C2.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
