#!/usr/bin/env python3
"""주 판정 B와 보조 판정 C2 비교 — 논문 표에 쓰는 실행(최종 48·새 세트, 개발 세트의 표 1·그림 5 실행). 12-12 저자 지시. 모델 호출 없음.

    python analyze/judge_compare_b_c2.py                            # 저장된 판정본·요점표
    python analyze/judge_compare_b_c2.py --verdicts results/paper   # 공개 판정 CSV만으로

보고: 실행별 핵심 점수·핵심 요점 일치·핵심 모순(판정별), 요점 판정 일치율과 κ(4범주 / 일치 대 그 외 2범주),
      세트별 조건 순위(조건 평균 핵심 점수)의 스피어만 상관과 순위가 같은지. 두 판정 모두 AI 채점, 생성은 각 1회.
'미확정'(재확인 호출을 못 보낸 요점)은 일치도 계산에서 뺀다 — 점수에서는 판정본 그대로(하한).
출력: results/paper/judge_compare_B_C2.md · .csv
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
import verdicts_io as vio  # noqa: E402
from judge_compare import kappa  # noqa: E402
from score_points_v3 import metrics  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

OUT = ROOT / "results" / "v2"
PAPER = ROOT / "results" / "paper"
VERD = {"일치", "부분", "누락", "모순"}
SETNAME = {"dev": "개발 42", "final": "최종 48", "cases": "새 세트 30"}
RUNS = {"dev": [("LLM only (1)", "v18_noretrieval_dev"), ("v2-final (5)", "v20_cand_m5o_r1_dev"), ("v2-final (5)", "v20_cand_m5o_r2_dev"),
                ("RAG w/ Oracle O1", "v21_o1_r1_dev"), ("RAG w/ Oracle O1", "v21_o1_r2_dev"), ("RAG w/ Oracle O2", "v21_o2_r1_dev"), ("RAG w/ Oracle O2", "v21_o2_r2_dev")],
        "final": [("LLM only (1)", "fin1_noret_r1"), ("LLM only (1)", "fin1_noret_r2"), ("RAG w/o Graph (3)", "fin3_b1_61_r1"), ("RAG w/o Graph (3)", "fin3_b1_61_r2"),
                  ("RAG w/ Graph (4)", "fin4_fill61_r1"), ("RAG w/ Graph (4)", "fin4_fill61_r2"), ("v2-final (5)", "fin5_v2final_r1"), ("v2-final (5)", "fin5_v2final_r2"),
                  ("RAG w/ Oracle O1", "fin_o1_r1"), ("RAG w/ Oracle O2", "fin_o2_r1")],
        "cases": [("LLM only (1)", "cas1_noret_r1"), ("v2-final (5)", "cas5_v2final_r1")]}


def grade(tag, j):
    return vio.grade(tag, j)


def verdicts(G, P):
    return {(i, p["point_id"]): G[i]["final"]["points"][p["point_id"]]["verdict"] for i in P for p in P[i] if p["상태"] == "채점" and i in G}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts", help="공개 판정 CSV 디렉터리. 주면 판정본·요점표 대신 이것만 읽는다")
    ap.add_argument("--out", default=str(PAPER / "judge_compare_B_C2"), help="출력 경로(확장자 없이; .md·.csv를 쓴다)")
    a = ap.parse_args()
    if a.verdicts:
        vio.use_csv(a.verdicts)
    out = Path(a.out)
    L = ["# 주 판정 B 대 보조 판정 C2 (analyze/judge_compare_b_c2.py)", "",
         "> 같은 저장 답변을 두 판정이 채점했다(B = gemini-4-hydrogen thinking low Batch, C2 = claude-opus-5-5 effort low Batch, 프롬프트 v3p3). 모두 AI 채점, 생성 각 1회. 모델 호출 없음.",
         "> 일치율·κ는 두 판정 모두 확정 판정을 낸 '채점' 요점만(미확정 제외). 점수는 판정본 그대로(미확정은 0점 = 하한).", "",
         "## 실행별", "", "| 세트 | 조건 | 실행 | 핵심 점수 B / C2 | 핵심 일치 B / C2 | 핵심 모순 B / C2 | 요점 수 | 판정 일치율 | κ 4범주 | κ 2범주 | 핵심만 κ 4범주 | 미확정 B / C2 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows, setpairs, ranks = [], {}, []
    for s, lst in RUNS.items():
        P, Q = vio.points(s)
        core = {(i, p["point_id"]) for i in P for p in P[i] if p["상태"] == "채점" and p["중요도"] == "핵심"}
        setpairs[s] = []
        cond_scores = {}
        for cname, tag in lst:
            GB, GC = grade(tag, "B"), grade(tag, "C2")
            if GB is None or GC is None:
                L.append(f"| {SETNAME[s]} | {cname} | `{tag}` | 판정본 없음 (B {'있음' if GB else '없음'} · C2 {'있음' if GC else '없음'}) |||||||||")
                continue
            mB, mC = metrics(GB, P, Q), metrics(GC, P, Q)
            vB, vC = verdicts(GB, P), verdicts(GC, P)
            pairs = [(vB[k], vC[k]) for k in vB if k in vC and vB[k] in VERD and vC[k] in VERD]
            cpairs = [(vB[k], vC[k]) for k in vB if k in core and k in vC and vB[k] in VERD and vC[k] in VERD]
            setpairs[s] += pairs
            agree = sum(x == y for x, y in pairs) / len(pairs)
            k4, k2 = kappa(pairs), kappa([(x == "일치", y == "일치") for x, y in pairs])
            kc = kappa(cpairs)
            uB, uC = sum(v not in VERD for v in vB.values()), sum(v not in VERD for v in vC.values())
            L.append(f"| {SETNAME[s]} | {cname} | `{tag}` | {mB['점수 core']:.3f} / {mC['점수 core']:.3f} | {mB['핵심 일치']} / {mC['핵심 일치']} (/{mB['핵심 요점']}) | {mB['핵심 모순']} / {mC['핵심 모순']} | {len(pairs)} | {agree:.3f} | {k4:.2f} | {k2:.2f} | {kc:.2f} | {uB} / {uC} |")
            rows.append({"set": s, "condition": cname, "tag": tag, "core_score_B": round(mB["점수 core"], 4), "core_score_C2": round(mC["점수 core"], 4),
                         "core_match_B": mB["핵심 일치"], "core_match_C2": mC["핵심 일치"], "core_points": mB["핵심 요점"], "core_contra_B": mB["핵심 모순"], "core_contra_C2": mC["핵심 모순"],
                         "n_points": len(pairs), "agree": round(agree, 4), "kappa4": round(k4, 4), "kappa2": round(k2, 4), "kappa4_core": round(kc, 4), "pending_B": uB, "pending_C2": uC})
            cond_scores.setdefault(cname, ([], []))
            cond_scores[cname][0].append(mB["점수 core"])
            cond_scores[cname][1].append(mC["점수 core"])
        if len(cond_scores) >= 2:
            names = list(cond_scores)
            b = [statistics.mean(cond_scores[n][0]) for n in names]
            c = [statistics.mean(cond_scores[n][1]) for n in names]
            ob = sorted(names, key=lambda n: -statistics.mean(cond_scores[n][0]))
            oc = sorted(names, key=lambda n: -statistics.mean(cond_scores[n][1]))
            rho = spearmanr(b, c).statistic if len(names) >= 3 else float("nan")
            ranks.append((s, names, b, c, ob, oc, rho))
    L += ["", "## 세트별 요점 판정 일치(실행 합산)", "", "| 세트 | 요점 수 | 일치율 | κ 4범주 | κ 2범주 |", "|---|---|---|---|---|"]
    for s, pairs in setpairs.items():
        if pairs:
            L.append(f"| {SETNAME[s]} | {len(pairs)} | {sum(x == y for x, y in pairs) / len(pairs):.3f} | {kappa(pairs):.2f} | {kappa([(x == '일치', y == '일치') for x, y in pairs]):.2f} |")
    L += ["", "## 조건 순위(조건별 평균 핵심 점수, 회차 평균)", ""]
    for s, names, b, c, ob, oc, rho in ranks:
        L += [f"**{SETNAME[s]}** — 순위 {'같음' if ob == oc else '다름'}" + ("" if rho != rho else f", 스피어만 ρ = {rho:.3f} (조건 {len(names)}개)"), "",
              "| 조건 | B | C2 | B 순위 | C2 순위 |", "|---|---|---|---|---|"]
        for n, x, y in zip(names, b, c):
            L.append(f"| {n} | {x:.3f} | {y:.3f} | {ob.index(n) + 1} | {oc.index(n) + 1} |")
        L.append("")
    L += ["- 개발 42: 표 1·그림 5에 쓰는 실행(v18 검색 없음, v20 m5o r1·r2)은 기존 B 판정본, Oracle(v21)은 12-12 B 채점.",
          "- 순위가 둘뿐인 세트(새 세트)는 스피어만을 내지 않고 순위가 같은지만 쓴다.", ""]
    out.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    with out.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
