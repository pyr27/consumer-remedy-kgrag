#!/usr/bin/env python3
"""생성 프롬프트 두 판의 답변을 채점기 v3 판정으로 비교한다 (12-02, P1b 실험). LLM 호출 없음.

    python analyze/compare_prompt_v3.py --base v9_s55_graph_fill61_dev --new v13_s55_p1b_dev [--suffix _v3p3] [--set dev]

같은 근거 묶음·같은 판정본(판정 B)이어야 한다(묶음이 다르면 멈춘다).
표: 핵심 요점 일치 수 / 핵심 요점 모순 수와 내용 / 유형을 뺀 내용·내용+근거 / 묶음 밖 인용 / 답변 길이, 근거 1개·2개+ 분리, 문항별 변화.
결론 유형 분포·회피율·유형 포함 지표는 12-03 저자 결정으로 보고에서 뺐다(판정 B의 유형이 사람과 10/20만 맞음 — grader_v3.md 9절).
채택 판정은 하지 않는다(저자 판정). 기준만 나란히 보여 준다.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
from grade_v3_code import load_points  # noqa: E402

OUT = ROOT / "results" / "v2"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--suffix", default="_v3p3")
    ap.add_argument("--set", default="dev")
    ap.add_argument("--allow-diff-pack", action="store_true", help="묶음이 다른 두 실행 비교(검색 구성 비교)")
    a = ap.parse_args()
    P, Q = load_points(a.set)
    R = {t: {r["id"]: r for r in json.loads((OUT / f"run_{t}.json").read_text(encoding="utf-8"))} for t in (a.base, a.new)}
    G = {t: json.loads((OUT / f"grade_v3_{t}_B{a.suffix}.json").read_text(encoding="utf-8")) for t in (a.base, a.new)}
    ids = sorted(Q)
    diff_pack = [i for i in ids if R[a.base][i]["provided_units"] != R[a.new][i]["provided_units"]]
    if diff_pack and not a.allow_diff_pack:
        sys.exit(f"[중단] 근거 묶음이 다른 문항: {diff_pack[:5]}")
    names = {a.base: "v1", a.new: "새 프롬프트"}
    print(f"[{a.set}] {a.base}(v1) 대 {a.new}(새 프롬프트) — 같은 근거 묶음, 판정 B {G[a.new]['meta']['prompt_version']} (v1 쪽 {G[a.base]['meta']['prompt_version']}), AI 채점")
    groups = [("전체", ids), ("근거 1개", [i for i in ids if int(Q[i]["근거 수"]) == 1]), ("근거 2개+", [i for i in ids if int(Q[i]["근거 수"]) >= 2])]

    def pts(t, i, imp=None):
        return [(p, G[t]["items"][i]["final"]["points"][p["point_id"]]["verdict"]) for p in P[i] if p["상태"] == "채점" and (imp is None or p["중요도"] == imp)]

    print("\n| 층 | 지표 | v1 | 새 프롬프트 |\n|---|---|---|---|")
    for gname, g in groups:
        def row(label, f):
            print(f"| {gname} | {label} | {f(a.base)} | {f(a.new)} |")
        n_core = sum(len(pts(a.base, i, "핵심")) for i in g)
        row(f"핵심 요점 일치(/{n_core})", lambda t: sum(v == "일치" for i in g for _, v in pts(t, i, "핵심")))
        row("핵심 요점 일치+부분", lambda t: sum(v in ("일치", "부분") for i in g for _, v in pts(t, i, "핵심")))
        row("핵심 요점 모순", lambda t: sum(v == "모순" for i in g for _, v in pts(t, i, "핵심")))
        row("부수 요점 일치", lambda t: sum(v == "일치" for i in g for _, v in pts(t, i, "부수")))
        row("모순(전체 요점)", lambda t: sum(v == "모순" for i in g for _, v in pts(t, i)))
        row(f"유형을 뺀 내용(/{len(g)})", lambda t: sum(bool(G[t]["items"][i]["summary"]["correct_content_no_type"]) for i in g))
        row("유형을 뺀 내용+근거(대표)", lambda t: sum(bool(G[t]["items"][i]["summary"]["correct_full_no_type"]) for i in g))
        row("명시 근거 전부 인용", lambda t: sum(bool(G[t]["items"][i]["code"]["explicit"]["all_cited"]) for i in g))
        row("묶음 밖 인용 문항 / 말뭉치에 없는 ID 문항", lambda t: f"{sum(bool(G[t]['items'][i]['code']['outside_pack']) for i in g)} / {sum(bool(G[t]['items'][i]['code']['invalid']) for i in g)}")
        row("불필요한 조건(문장 수)", lambda t: sum(G[t]["items"][i]["summary"]["unneeded_conditions"] for i in g))
        row("답변 길이 중앙값(자)", lambda t: int(statistics.median(len(R[t][i]["model_answer"]) for i in g)))
    tio = {t: [sum(R[t][i].get("tokens_in_out", [0, 0])[k] for i in ids) for k in (0, 1)] for t in (a.base, a.new)}
    print(f"\n생성 토큰(입력/출력 합): v1 {tio[a.base][0]:,}/{tio[a.base][1]:,} · 새 프롬프트 {tio[a.new][0]:,}/{tio[a.new][1]:,}")

    print("\n모순으로 판정된 요점(새 프롬프트)")
    for i in ids:
        for p, v in pts(a.new, i):
            if v == "모순":
                x = G[a.new]["items"][i]["final"]["points"][p["point_id"]]
                was = G[a.base]["items"][i]["final"]["points"][p["point_id"]]["verdict"]
                print(f"  {p['point_id']} ({p['중요도']}·{p['유형']}, v1에서는 {was})\n    요점: {p['요점 문장']}\n    답변 문장: {x['evidence']}\n    B 이유: {x['reason']}")
    print("모순으로 판정된 요점(v1) 가운데 새 프롬프트에서 모순이 아닌 것: " + ", ".join(
        f"{p['point_id']}→{G[a.new]['items'][i]['final']['points'][p['point_id']]['verdict']}" for i in ids for p, v in pts(a.base, i)
        if v == "모순" and G[a.new]["items"][i]["final"]["points"][p["point_id"]]["verdict"] != "모순") or "없음")

    print("\n문항별 변화(핵심 요점 일치 수 v1 → 새 프롬프트; 일치가 아닌 핵심 요점의 판정 변화)")
    better, worse, same = [], [], []
    for i in ids:
        b = sum(v == "일치" for _, v in pts(a.base, i, "핵심"))
        n = sum(v == "일치" for _, v in pts(a.new, i, "핵심"))
        nb, nn = (bool(G[t]["items"][i]["summary"]["correct_content_no_type"]) for t in (a.base, a.new))
        ch = [f"{p['point_id'].split('-')[-1]}({p['유형']}) {vb}→{vn}" for (p, vb), (_, vn) in zip(pts(a.base, i, "핵심"), pts(a.new, i, "핵심")) if vb != vn]
        line = (f"  {i} (근거 {Q[i]['근거 수']}개) {b} → {n} / {len(pts(a.base, i, '핵심'))}"
                + (" | 유형 뺀 내용 ✗→✓" if nn and not nb else " | 유형 뺀 내용 ✓→✗" if nb and not nn else "")
                + (f" | {'; '.join(ch)}" if ch else ""))
        (better if n > b else worse if n < b else same).append(line)
    print(f"좋아진 문항 {len(better)}")
    print("\n".join(better))
    print(f"나빠진 문항 {len(worse)}")
    print("\n".join(worse))
    print(f"핵심 요점 일치 수가 같은 문항 {len(same)} (그중 판정 구성이 바뀐 문항 {sum('→' in l.split('|')[-1] and '(' in l.split('|')[-1] for l in same)})")
    print("\n".join(l for l in same if "(" in l.split("|")[-1] and "→" in l.split("|")[-1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
