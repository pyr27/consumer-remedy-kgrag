#!/usr/bin/env python3
"""채점기 v3 재채점 보강 보고 (12-02 저자 지시). 기존 판정만 읽는다 — LLM 호출 없음.

    python analyze/report_v3_detail.py --set dev --runs v9_s55_graph_fill61_dev=fill61,... [--detail v9_s55_graph_fill61_dev] [--judge B]

① 조건별 핵심·부수 요점 재현율(일치만 / 일치+부분), 전체·근거 1개·근거 2개+.
② --detail 실행의 문항별 탈락 사유표: 결론 유형 불일치 / 핵심 요점 누락·부분(요점 유형) / 모순 / 명시 근거 인용 부족.
③ 일치가 아닌 핵심 요점마다 그 근거 조문이 묶음(provided_units)에 있었는가.
   요점표에 '근거 unit_id'가 적힌 요점은 그 조문으로, 비어 있는 요점(핵심 요점 대부분)은 문항의 명시 근거·필요 근거 전체로 본다(요점 단위가 아니라 문항 단위라는 한계).
   있음 = 전부 묶음 안(있었는데 안 씀/덜 씀), 일부 = 일부만, 없음 = 하나도 없음(없어서 못 씀).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
from grade_v3_code import load_points  # noqa: E402

OUT = ROOT / "results" / "v2"


def load(tag: str, which: str) -> dict:
    return {i: x for i, x in json.loads((OUT / f"grade_v3_{tag}_{which}.json").read_text(encoding="utf-8"))["items"].items() if "summary" in x}


def where(ids: list[str], pack: set[str]) -> str:
    if not ids:
        return "근거 없음(표에 없음)"
    n = sum(u in pack for u in ids)
    return "있음" if n == len(ids) else ("일부" if n else "없음")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["dev", "heldout"])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--detail", default="")
    ap.add_argument("--judge", default="B")
    ap.add_argument("--csv", default="", help="--detail 문항별 표를 이 이름으로 results/v2/에 저장")
    a = ap.parse_args()
    P, Q = load_points(a.set)
    ids = sorted(Q)
    groups = [("전체", ids), ("근거 1개", [i for i in ids if int(Q[i]["근거 수"]) == 1]), ("근거 2개+", [i for i in ids if int(Q[i]["근거 수"]) >= 2])]
    print(f"[{a.set}] 판정 {a.judge} — 요점 재현율(일치만 / 일치+부분). 분모 = 채점 대상 요점 수\n")
    print("| 조건 | 층 | 핵심 요점: 일치만 | 핵심: 일치+부분 | 부수 요점: 일치만 | 부수: 일치+부분 | 모순 요점 |")
    print("|---|---|---|---|---|---|---|")
    for x in a.runs.split(","):
        tag, name = x.split("=")[0], x.split("=")[-1]
        D = load(tag, a.judge)
        for gname, g in groups:
            c = Counter()
            for i in g:
                if i not in D:
                    continue
                for p in P[i]:
                    if p["상태"] != "채점":
                        continue
                    v = D[i]["final"]["points"][p["point_id"]]["verdict"]
                    k = p["중요도"]
                    c[k, "n"] += 1
                    c[k, "m"] += v == "일치"
                    c[k, "mp"] += v in ("일치", "부분")
                    c["모순"] += v == "모순"
            f = lambda k, w: f"{c[k, w]}/{c[k, 'n']} ({c[k, w] / max(1, c[k, 'n']):.0%})"
            print(f"| {name} | {gname} | {f('핵심', 'm')} | {f('핵심', 'mp')} | {f('부수', 'm')} | {f('부수', 'mp')} | {c['모순']} |")
    if not a.detail:
        return 0
    D = load(a.detail, a.judge)
    runs = {r["id"]: r for r in json.loads((OUT / f"run_{a.detail}.json").read_text(encoding="utf-8"))}
    rows, agg, pt_rows = [], Counter(), []
    for i in ids:
        x = D[i]
        s, pts, pack = x["summary"], x["final"]["points"], set(runs[i].get("provided_units") or [])
        live = [p for p in P[i] if p["상태"] == "채점"]
        core = [p for p in live if p["중요도"] == "핵심"]
        miss = [p for p in core if pts[p["point_id"]]["verdict"] == "누락"]
        part = [p for p in core if pts[p["point_id"]]["verdict"] == "부분"]
        con = [p for p in live if pts[p["point_id"]]["verdict"] == "모순"]
        cite_short = not x["code"]["explicit"]["all_cited"]
        exp, need = Q[i]["명시 근거"].split(), Q[i]["필요 근거"].split()
        reasons = []
        if not s["type_match"]:
            reasons.append("결론 유형")
        if miss or part:
            reasons.append("핵심 누락·부분")
        if con:
            reasons.append("모순")
        if cite_short:
            reasons.append("인용 부족")
        for r in reasons:
            agg[r] += 1
        agg["정확(내용+근거)"] += bool(s["correct_full"])
        if len(reasons) == 1:
            agg["사유 1개뿐: " + reasons[0]] += 1
        fmt = lambda L: ", ".join(f"{p['point_id'].split('-')[-1]}({p['유형']})" for p in L)
        rows.append({"qid": i, "근거 수": Q[i]["근거 수"], "정확(내용+근거)": "✓" if s["correct_full"] else "", "정답 유형": Q[i]["정답 결론 유형"], "답변 유형": s["answer_type"],
                     "결론 유형 불일치": "" if s["type_match"] else ("회피" if s["evasion"] else "불일치"), "핵심 누락": fmt(miss), "핵심 부분": fmt(part), "모순": fmt(con),
                     "명시 근거 인용": x["code"]["explicit"]["recall"], "명시 근거 묶음 안": f"{sum(u in pack for u in exp)}/{len(exp)}", "필요 근거 묶음 안": f"{sum(u in pack for u in need)}/{len(need)}"})
        for p in miss + part:
            own = p["근거 unit_id"].split()
            pt_rows.append({"qid": i, "point": p["point_id"].split("-")[-1], "유형": p["유형"], "판정": pts[p["point_id"]]["verdict"], "요점": p["요점 문장"],
                            "기준": "요점의 근거 조문" if own else "문항의 명시 근거", "묶음(명시·요점 근거)": where(own or exp, pack), "묶음(필요 근거)": where(need, pack),
                            "묶음에 없는 근거": " ".join(u for u in dict.fromkeys((own or exp) + need) if u not in pack)})
    print(f"\n문항별 탈락 사유 [{a.detail}, 판정 {a.judge}] — 정확(내용+근거) {agg['정확(내용+근거)']}/{len(ids)}")
    print("  사유별 문항 수(겹침 있음): " + " · ".join(f"{k} {agg[k]}" for k in ("결론 유형", "핵심 누락·부분", "모순", "인용 부족")))
    print("  사유가 하나뿐인 문항: " + " · ".join(f"{k.split(': ')[1]} {v}" for k, v in agg.items() if k.startswith("사유 1개뿐")))
    print("| " + " | ".join(rows[0]) + " |")
    print("|" + "---|" * len(rows[0]))
    for r in rows:
        print("| " + " | ".join(str(v) for v in r.values()) + " |")
    tc = Counter((r["판정"], r["유형"]) for r in pt_rows)
    print(f"\n일치가 아닌 핵심 요점 {len(pt_rows)}개 — 요점 유형별: " + ", ".join(f"{v}·{t} {n}" for (v, t), n in sorted(tc.items())))
    for v in ("누락", "부분"):
        sub = [r for r in pt_rows if r["판정"] == v]
        c1, c2 = Counter(r["묶음(명시·요점 근거)"] for r in sub), Counter(r["묶음(필요 근거)"] for r in sub)
        print(f"  {v} {len(sub)}개 — 명시(또는 요점) 근거가 묶음에: {dict(c1)} | 필요 근거(저자 승인분)가 묶음에: {dict(c2)}")
    print("| qid | 요점 | 유형 | 판정 | 요점 문장 | 기준 | 명시·요점 근거 | 필요 근거 | 묶음에 없는 근거 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in pt_rows:
        print(f"| {r['qid']} | {r['point']} | {r['유형']} | {r['판정']} | {r['요점'][:70]} | {r['기준']} | {r['묶음(명시·요점 근거)']} | {r['묶음(필요 근거)']} | {r['묶음에 없는 근거']} |")
    if a.csv:
        for name, data in ((a.csv, rows), (a.csv.replace(".csv", "_points.csv"), pt_rows)):
            with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
