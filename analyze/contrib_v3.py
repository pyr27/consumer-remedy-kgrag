#!/usr/bin/env python3
"""기여 ①②를 답변 단위로 비교 (12-02, 판정 B v3p3). LLM 호출 없음.  python analyze/contrib_v3.py [--suffix _v3p3]
① 범위 없는 flat 61 → B1 flat 61(라우팅) ② B1 flat 61 → graph fill61(그래프). flat 두 조건의 묶음은 저장본 재사용(12-02 생성), fill61은 11-17·11-21 실행 답변.
지표: 핵심 요점 재현(일치만 / 일치+부분), 유형을 뺀 내용+근거(대표), 유형을 뺀 내용, 핵심 요점 모순 문항, 명시 근거 전부 인용 — 전체 / 근거 1개 / 근거 2개+."""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
from grade_v3_code import load_points
OUT = ROOT / "results" / "v2"
ap = argparse.ArgumentParser(); ap.add_argument("--suffix", default="_v3p3"); a = ap.parse_args()
RUNS = {"dev": [("범위 없는 flat 61", "v12_s55_noroute61_dev_stored"), ("B1 flat 61", "v12_s55_b1flat61_dev_stored"), ("graph fill61", "v9_s55_graph_fill61_dev")],
        "heldout": [("범위 없는 flat 61", "v12_s55_noroute61_heldout_stored"), ("B1 flat 61", "v12_s55_b1flat61_heldout_stored"), ("graph fill61", "v9_s55_graph_fill61_heldout")]}
for s, runs in RUNS.items():
    P, Q = load_points(s)
    ids = sorted(Q)
    groups = [("전체", ids), ("근거 1개", [i for i in ids if int(Q[i]["근거 수"]) == 1]), ("근거 2개+", [i for i in ids if int(Q[i]["근거 수"]) >= 2])]
    G = {n: json.loads((OUT / f"grade_v3_{t}_B{a.suffix}.json").read_text(encoding="utf-8"))["items"] for n, t in runs}
    print(f"\n[{'개발 42' if s == 'dev' else '보류 28'}] 판정 B{a.suffix.replace('_', ' ')}, AI 채점")
    print("| 층 | 지표 | " + " | ".join(n for n, _ in runs) + " |\n|---|---|---|---|---|")
    for gname, g in groups:
        def row(label, f):
            print(f"| {gname} | {label} | " + " | ".join(str(f(G[n])) for n, _ in runs) + " |")
        core = lambda D, ok: sum(D[i]["final"]["points"][p["point_id"]]["verdict"] in ok for i in g for p in P[i] if p["상태"] == "채점" and p["중요도"] == "핵심")
        n_core = sum(1 for i in g for p in P[i] if p["상태"] == "채점" and p["중요도"] == "핵심")
        row(f"핵심 요점 일치(/{n_core})", lambda D: core(D, ("일치",)))
        row("핵심 요점 일치+부분", lambda D: core(D, ("일치", "부분")))
        row(f"유형을 뺀 내용+근거(대표, /{len(g)})", lambda D: sum(bool(D[i]["summary"]["correct_full_no_type"]) for i in g))
        row("유형을 뺀 내용", lambda D: sum(bool(D[i]["summary"]["correct_content_no_type"]) for i in g))
        row("해로운 답 v3(핵심 요점 모순 문항)", lambda D: sum(bool(D[i]["summary"]["harmful_v3"]) for i in g))
        row("명시 근거 전부 인용", lambda D: sum(bool(D[i]["code"]["explicit"]["all_cited"]) for i in g))
        row("(참고) 내용+근거, 유형 포함", lambda D: sum(bool(D[i]["summary"]["correct_full"]) for i in g))
        row("(참고) 회피", lambda D: sum(bool(D[i]["summary"]["evasion"]) for i in g if Q[i]["절차 안내형"] != "Y"))
