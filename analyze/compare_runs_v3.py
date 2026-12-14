#!/usr/bin/env python3
"""여러 실행을 채점기 v3 판정으로 나란히 놓는다 (12-04). LLM 호출 없음.

    python analyze/compare_runs_v3.py --runs v15_s55_p1b_s3_dev:high,v17_p1b_medium_s3_dev:medium1,v18_p1b_medium2_s3_dev:medium2 [--content-only] [--packs m3]

첫 실행이 기준이다. 표: 핵심 요점 일치·모순, 유형을 뺀 내용·내용+근거, 인용 지표 — 전체 / 근거 1개 / 근거 2개+.
모순으로 판정된 요점(핵심·부수 모두)을 실행별로 문항·요점·답변 문장과 함께 싣고, 기준 실행에서 모순이 아니던 것은 '새 모순'으로 표시한다.
--content-only: 근거 인용 지표를 '해당 없음'으로 표기(검색 없는 기준선).
--packs: 필요 근거(needed_gold_dev.csv, 'a|b'는 둘 중 하나) 재현을 각 실행의 묶음(provided_units)으로 센다.
결론 유형·회피율은 싣지 않는다(12-03 저자 결정). 판정 B v3p3의 AI 채점.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
from grade_v3_code import load_points  # noqa: E402

OUT = ROOT / "results" / "v2"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="tag:이름 쉼표 목록. 첫째가 기준")
    ap.add_argument("--suffix", default="_v3p3")
    ap.add_argument("--content-only", default="", help="이 이름의 실행은 근거 인용 지표를 해당 없음으로")
    ap.add_argument("--needed", action="store_true")
    a = ap.parse_args()
    P, Q = load_points("dev")
    runs = [x.split(":") for x in a.runs.split(",")]
    tags = [t for t, _ in runs]
    name = dict(runs)
    na = set(filter(None, a.content_only.split(",")))
    R = {t: {r["id"]: r for r in json.loads((OUT / f"run_{t}.json").read_text(encoding="utf-8"))} for t in tags}
    G = {t: json.loads((OUT / f"grade_v3_{t}_B{a.suffix}.json").read_text(encoding="utf-8"))["items"] for t in tags}
    ids = sorted(Q)
    for t in tags:
        bad = [i for i in ids if i not in G[t] or "final" not in G[t][i]]
        if bad:
            sys.exit(f"[중단] {t}: 채점 없는 문항 {bad[:5]}")

    def v(t, i, imp="핵심"):
        return [G[t][i]["final"]["points"][p["point_id"]]["verdict"] for p in P[i] if p["상태"] == "채점" and p["중요도"] == imp]

    print(f"[dev 42] {' / '.join(name[t] + ' = ' + t for t in tags)} — 판정 B v3p3, **AI 채점, 각 1회 실행**")
    print("\n| 층 | 지표 | " + " | ".join(name[t] for t in tags) + " |\n|---|---|" + "---|" * len(tags))
    for gname, g in (("전체", ids), ("근거 1개", [i for i in ids if int(Q[i]["근거 수"]) == 1]), ("근거 2개+", [i for i in ids if int(Q[i]["근거 수"]) >= 2])):
        n = sum(len(v(tags[0], i)) for i in g)
        cite = lambda f: (lambda t: "해당 없음" if name[t] in na else f(t))
        rows = [(f"핵심 요점 일치(/{n})", lambda t: sum(x == "일치" for i in g for x in v(t, i))),
                ("핵심 요점 일치+부분", lambda t: sum(x in ("일치", "부분") for i in g for x in v(t, i))),
                ("핵심 요점 모순", lambda t: sum(x == "모순" for i in g for x in v(t, i))),
                ("부수 요점 모순", lambda t: sum(x == "모순" for i in g for x in v(t, i, "부수"))),
                (f"유형을 뺀 내용(/{len(g)})", lambda t: sum(bool(G[t][i]["summary"]["correct_content_no_type"]) for i in g)),
                ("유형을 뺀 내용+근거(대표)", cite(lambda t: sum(bool(G[t][i]["summary"]["correct_full_no_type"]) for i in g))),
                ("명시 근거 전부 인용", cite(lambda t: sum(bool(G[t][i]["code"]["explicit"]["all_cited"]) for i in g)))]
        if gname == "전체":
            rows += [("묶음 밖 인용 문항", cite(lambda t: sum(bool(G[t][i]["code"]["outside_pack"]) for i in g))),
                     ("답변 길이 중앙값(자)", lambda t: int(statistics.median(len(R[t][i]["model_answer"]) for i in g))),
                     ("묶음 크기 중앙값", lambda t: int(statistics.median(len(R[t][i]["provided_units"]) for i in g)))]
        for label, f in rows:
            print(f"| {gname} | {label} | " + " | ".join(str(f(t)) for t in tags) + " |")

    if a.needed:
        need, expl = {}, {}
        with (ROOT / "data" / "v2" / "needed_gold_dev.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                need[r["qid"]] = [t.split("|") for t in r["필요 근거"].split()]
                expl[r["qid"]] = r["명시 근거"].split()
        tot = sum(len(x) for x in need.values())
        print(f"\n| 묶음 | " + " | ".join(name[t] for t in tags) + " |\n|---|" + "---|" * len(tags))
        hit = lambda t, i: [g[0] for g in need[i] if any(u in R[t][i]["provided_units"] for u in g)]
        print(f"| 필요 근거 재현(/{tot}) | " + " | ".join(str(sum(len(hit(t, i)) for i in ids)) for t in tags) + " |")
        print("| 필요 근거 전부 포함(/42) | " + " | ".join(str(sum(len(hit(t, i)) == len(need[i]) for i in ids)) for t in tags) + " |")
        print(f"| 명시 근거 재현(/{sum(len(x) for x in expl.values())}) | " + " | ".join(str(sum(u in R[t][i]["provided_units"] for i in ids for u in expl[i])) for t in tags) + " |")
        b = tags[0]
        for t in tags[1:]:
            lost = [(i, u) for i in ids for u in expl[i] if u in R[b][i]["provided_units"] and u not in R[t][i]["provided_units"]]
            won = [(i, g[0]) for i in ids for g in need[i] if not any(u in R[b][i]["provided_units"] for u in g) and any(u in R[t][i]["provided_units"] for u in g)]
            print(f"{name[t]}: 기준 대비 밀려난 명시 근거 {len(lost)} {lost} · 새로 든 필요 근거 {len(won)} {won}")

    b = tags[0]
    for t in tags:
        L = [(i, p, G[t][i]["final"]["points"][p["point_id"]]) for i in ids for p in P[i] if p["상태"] == "채점" and G[t][i]["final"]["points"][p["point_id"]]["verdict"] == "모순"]
        print(f"\n모순으로 판정된 요점 — {name[t]} ({len(L)}개: 핵심 {sum(p['중요도'] == '핵심' for _, p, _ in L)}, 부수 {sum(p['중요도'] == '부수' for _, p, _ in L)})")
        for i, p, x in L:
            was = G[b][i]["final"]["points"][p["point_id"]]["verdict"]
            new = "" if t == b else (" · **새 모순**(기준에서는 " + was + ")" if was != "모순" else " · 기준에서도 모순")
            print(f"  - {p['point_id']} ({p['중요도']}·{p['유형']}){new}\n    요점: {p['요점 문장']}\n    답변 문장: {x['evidence']}")

    for t in tags[1:]:
        better, worse = [], []
        for i in ids:
            cb, cn = sum(x == "일치" for x in v(b, i)), sum(x == "일치" for x in v(t, i))
            if cn != cb:
                (better if cn > cb else worse).append(f"{i}({cb}→{cn}/{len(v(b, i))})")
        print(f"\n{name[t]} 대 {name[b]} — 핵심 요점 일치가 늘어난 문항 {len(better)}: {', '.join(better)} / 줄어든 문항 {len(worse)}: {', '.join(worse)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
