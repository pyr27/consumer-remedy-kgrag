#!/usr/bin/env python3
"""개발 42 실행을 검색 방식별로 모은 표 (12-04 저자 지시). LLM 호출 없음.

    python analyze/summary_runs_v3.py > results/v2/report_summary_dev_1204.txt

판정 B v3p3로 42문항 전부 채점된 실행만 싣는다. 실행별 값과, 묶음(검색 방식)별 평균·최소~최대.
같은 묶음 안에서도 프롬프트·추론 강도·묶음이 다르므로 그 차이를 열로 밝힌다 — 평균은 '그 방식으로 돌린 실행들의 범위'를 보이는 것이지 한 설정의 반복 평균이 아니다.
같은 설정을 되풀이한 실행끼리는 따로 묶어 평균·범위를 한 번 더 낸다. 검색 없음의 근거 인용 지표는 해당 없음. 결론 유형·회피율은 싣지 않는다.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
from grade_v3_code import load_points  # noqa: E402

OUT = ROOT / "results" / "v2"
# (묶음, tag, 프롬프트, 추론 강도, 근거 묶음, 날짜)
RUNS = [
    ("기존 fill61", "v9_s55_graph_fill61_dev", "v1(최종 설정 v1)", "high", "v1 그래프 fill61", "11-17"),
    ("기존 fill61", "v13_s55_p1b_dev", "P1b", "high", "v1 그래프 fill61", "12-02"),
    ("기존 fill61", "v13_s55_p1c_dev", "P1c", "high", "v1 그래프 fill61", "12-02"),
    ("기존 fill61", "v15_s55_p1b_s3_dev", "P1b", "high", "v2 복원 fill61", "12-03"),
    ("기존 fill61", "v17_p1b_medium_s3_dev", "P1b", "medium", "v2 복원 fill61", "12-03"),
    ("기존 fill61", "v18_p1b_medium2_s3_dev", "P1b", "medium", "v2 복원 fill61", "12-04"),
    ("병행 검색", "v14_s55_p1b_m2_dev", "P1b", "high", "v2 복원 + 업종 자리 8(61 안)", "12-02"),
    ("병행 검색", "v18_p1b_m3_dev", "P1b", "high", "v2 복원 + 업종 자리 8(61 밖, 유형별 2행)", "12-04"),
    ("병행 검색", "v18_p1b_rec_m3_dev", "P1b + 권고 문장", "high", "v2 복원 + 업종 자리 8(61 밖, 유형별 2행)", "12-04"),
    ("병행 검색", "v19_cand_r1_dev", "P1b + 권고 문장", "medium", "v2 복원 + 업종 자리 8(61 밖, 유형별 2행)", "12-04"),
    ("병행 검색", "v19_cand_r2_dev", "P1b + 권고 문장", "medium", "v2 복원 + 업종 자리 8(61 밖, 유형별 2행)", "12-04"),
    ("검색 없음", "v18_noretrieval_dev", "P1b 변형(자료·ID 지시 없음)", "high", "없음", "12-04"),
    ("검색 없음", "v19_noretrieval_r2_dev", "P1b 변형(자료·ID 지시 없음)", "high", "없음", "12-04"),
    ("검색 없음", "v19_noretrieval_r3_dev", "P1b 변형(자료·ID 지시 없음)", "high", "없음", "12-04"),
]
SAME = [("기존 fill61 · P1b · medium · v2 복원", ["v17_p1b_medium_s3_dev", "v18_p1b_medium2_s3_dev"]),
        ("v2 후보: 병행 검색 · P1b + 권고 문장 · medium", ["v19_cand_r1_dev", "v19_cand_r2_dev"]),
        ("검색 없음 · high", ["v18_noretrieval_dev", "v19_noretrieval_r2_dev", "v19_noretrieval_r3_dev"])]


def main() -> int:
    P, Q = load_points("dev")
    ids = sorted(Q)
    one = [i for i in ids if int(Q[i]["근거 수"]) == 1]
    many = [i for i in ids if int(Q[i]["근거 수"]) >= 2]
    M = {}
    for grp, tag, *_ in RUNS:
        p = OUT / f"grade_v3_{tag}_B_v3p3.json"
        if not p.exists():
            continue
        G = json.loads(p.read_text(encoding="utf-8"))["items"]
        if any(i not in G or "final" not in G[i] for i in ids):
            continue
        v = lambda i, imp="핵심": [G[i]["final"]["points"][x["point_id"]]["verdict"] for x in P[i] if x["상태"] == "채점" and x["중요도"] == imp]
        nr = grp == "검색 없음"
        M[tag] = {"일치": sum(x == "일치" for i in ids for x in v(i)), "일치1": sum(x == "일치" for i in one for x in v(i)), "일치2": sum(x == "일치" for i in many for x in v(i)),
                  "모순": sum(x == "모순" for i in ids for x in v(i)), "부수모순": sum(x == "모순" for i in ids for x in v(i, "부수")),
                  "내용": sum(bool(G[i]["summary"]["correct_content_no_type"]) for i in ids),
                  "내용근거": None if nr else sum(bool(G[i]["summary"]["correct_full_no_type"]) for i in ids),
                  "내용근거1": None if nr else sum(bool(G[i]["summary"]["correct_full_no_type"]) for i in one),
                  "내용근거2": None if nr else sum(bool(G[i]["summary"]["correct_full_no_type"]) for i in many),
                  "인용": None if nr else sum(bool(G[i]["code"]["explicit"]["all_cited"]) for i in ids)}
    keys = ["일치", "일치1", "일치2", "모순", "부수모순", "내용", "내용근거", "내용근거1", "내용근거2", "인용"]
    f = lambda x: "해당 없음" if x is None else str(x)

    def agg(tags):
        out = []
        for k in keys:
            L = [M[t][k] for t in tags if t in M]
            out.append("해당 없음" if not L or L[0] is None else f"{sum(L) / len(L):.1f} ({min(L)}~{max(L)})")
        return out
    print("개발 42, 판정 B v3p3 — **AI 채점. 실행은 각각 1회 생성·1회 채점**(같은 설정을 되풀이한 실행은 아래 둘째 표). 핵심 요점 96개(근거 1개 문항 38 · 2개+ 문항 58), 문항 42(근거 1개 19 · 2개+ 23).")
    head = "| 검색 방식 | 실행(날짜) | 프롬프트 | 추론 강도 | 근거 묶음 | 핵심 요점 일치(/96) | 근거 1개(/38) | 2개+(/58) | 핵심 모순 | 부수 모순 | 유형 뺀 내용(/42) | 유형 뺀 내용+근거 | 근거 1개(/19) | 2개+(/23) | 명시 근거 전부 인용 |"
    print("\n" + head + "\n|" + "---|" * 15)
    for grp in dict.fromkeys(r[0] for r in RUNS):
        tags = [r for r in RUNS if r[0] == grp and r[1] in M]
        for _, tag, pr, ef, pack, day in tags:
            print(f"| {grp} | {tag} ({day}) | {pr} | {ef} | {pack} | " + " | ".join(f(M[tag][k]) for k in keys) + " |")
        print(f"| **{grp} — {len(tags)}개 실행의 평균 (최소~최대)** | | (설정이 섞임) | | | " + " | ".join(agg([t[1] for t in tags])) + " |")
    print("\n같은 설정을 되풀이한 실행 — 평균 (최소~최대)\n\n| 설정 | 실행 수 | 핵심 요점 일치(/96) | 근거 1개 | 2개+ | 핵심 모순 | 부수 모순 | 유형 뺀 내용 | 유형 뺀 내용+근거 | 근거 1개 | 2개+ | 명시 근거 전부 인용 |\n|" + "---|" * 12)
    for name, tags in SAME:
        tags = [t for t in tags if t in M]
        if tags:
            print(f"| {name} | {len(tags)} | " + " | ".join(agg(tags)) + " |")
    miss = [r[1] for r in RUNS if r[1] not in M]
    if miss:
        print(f"\n(채점본이 없어 빠진 실행: {miss})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
