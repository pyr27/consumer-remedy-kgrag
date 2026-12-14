#!/usr/bin/env python3
"""판정 후보(C1·C2)와 주 판정 B의 일치도 — 같은 저장 답변을 두 판정이 채점한 결과를 요점 단위로 비교한다. 새 호출 없음. 개발 세트만.

    python analyze/judge_compare.py --runs v15_s55_p1b_s3_dev,v19_cand_r1_dev --models C1,C2 [--suffix _v3p3]

보고: 요점 판정 일치율·κ(4범주 / 일치 대 그 외 2범주), 실행별 핵심 요점 일치 수·핵심 모순 수·부수 포함 모순 수·유형을 뺀 내용·내용+근거(판정별),
      실행 순위(뒤 실행 > 앞 실행인가)가 B와 같은가. 판정은 모두 AI, 실행은 각 1회.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
from grade_v3_code import load_points  # noqa: E402

OUT = ROOT / "results" / "v2"
VERD = ["일치", "부분", "누락", "모순"]


def kappa(pairs: list[tuple]) -> float:
    n = len(pairs)
    if not n:
        return float("nan")
    po = sum(x == y for x, y in pairs) / n
    cx, cy = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    pe = sum(cx[k] * cy[k] for k in cx) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--models", default="C1,C2")
    ap.add_argument("--suffix", default="_v3p3")
    a = ap.parse_args()
    P, _ = load_points("dev")
    core = {p["point_id"] for ps in P.values() for p in ps if p["상태"] == "채점" and p["중요도"] == "핵심"}
    tags = a.runs.split(",")
    load = lambda t, w: json.loads((OUT / f"grade_v3_{t}_{w}{a.suffix}.json").read_text(encoding="utf-8"))

    def stats(d: dict) -> dict:
        it = [x for x in d["items"].values() if "final" in x]
        pts = {p: v["verdict"] for x in it for p, v in x["final"]["points"].items()}
        return {"핵심 요점 일치": sum(pts[p] == "일치" for p in pts if p in core), "핵심 요점": sum(p in core for p in pts),
                "핵심 모순": sum(pts[p] == "모순" for p in pts if p in core), "모순(부수 포함)": sum(v == "모순" for v in pts.values()),
                "유형 뺀 내용": sum(bool(x["summary"]["correct_content_no_type"]) for x in it), "유형 뺀 내용+근거": sum(bool(x["summary"]["correct_full_no_type"]) for x in it),
                "무효 요점": sum(v not in VERD for v in pts.values()), "문항": len(it)}
    S = {}
    for w in ["B"] + a.models.split(","):
        try:
            S[w] = {t: load(t, w) for t in tags}
        except FileNotFoundError as e:
            print(f"[{w}] 판정본 없음: {e.filename}")
    print(f"판정 비교 — 개발 42, 프롬프트 {a.suffix.strip('_')}, 모두 AI 채점, 각 1회. 실행: {tags}\n")
    print("| 판정 | 실행 | 핵심 요점 일치 | 핵심 모순 | 모순(부수 포함) | 유형 뺀 내용 | 유형 뺀 내용+근거 | 무효 요점 | 비용($) | 시간(초) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for w, d in S.items():
        for t in tags:
            s, m = stats(d[t]), d[t]["meta"]
            print(f"| {w} {m['model']} | {t} | {s['핵심 요점 일치']}/{s['핵심 요점']} | {s['핵심 모순']} | {s['모순(부수 포함)']} | {s['유형 뺀 내용']}/{s['문항']} | {s['유형 뺀 내용+근거']}/{s['문항']} | {s['무효 요점']} | {m.get('cost_usd')} | {m.get('seconds')} |")
    print()
    for w in S:
        if w == "B":
            continue
        pairs, cp = [], []
        for t in tags:
            b, c = S["B"][t]["items"], S[w][t]["items"]
            for i in b:
                if i in c and "final" in b[i] and "final" in c[i]:
                    for p, v in b[i]["final"]["points"].items():
                        pr = (v["verdict"], c[i]["final"]["points"][p]["verdict"])
                        pairs.append(pr)
                        if p in core:
                            cp.append(pr)
        two = lambda ps: [(x == "일치", y == "일치") for x, y in ps]
        for nm, ps in (("요점 전체", pairs), ("핵심 요점", cp)):
            print(f"[B 대 {w}] {nm} {len(ps)}개: 4범주 일치율 {sum(x == y for x, y in ps) / len(ps):.0%} κ {kappa(ps):.2f} | 2범주(일치/그 외) 일치율 {sum(x == y for x, y in two(ps)) / len(ps):.0%} κ {kappa(two(ps)):.2f}")
        print(f"  어긋난 조합(B, {w}): {dict(Counter(p for p in pairs if p[0] != p[1]).most_common(8))}")
        rk = {x: stats(S[x][tags[-1]])["핵심 요점 일치"] - stats(S[x][tags[0]])["핵심 요점 일치"] for x in ("B", w)}
        print(f"  순위({tags[-1]} − {tags[0]}, 핵심 요점 일치 차): B {rk['B']:+d} / {w} {rk[w]:+d} → {'같음' if (rk['B'] > 0) == (rk[w] > 0) and (rk['B'] < 0) == (rk[w] < 0) else '다름'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
