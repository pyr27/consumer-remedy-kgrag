#!/usr/bin/env python3
"""놓친 핵심 요점의 원인 분류 (12-04 저자 지시). 모델 호출 없음(그래프에서 라우팅 범위만 읽는다).

    python analyze/miss_causes_v3.py [--run v15_s55_p1b_s3_dev] [--packs s3] [--out docs/miss_causes_1204.md]

대상: 그 실행에서 판정 B(v3p3)가 '일치'로 보지 않은 핵심 요점 전부.
요점의 필요 근거 = 요점표의 '근거 unit_id' 칸(요점에 연결된 조항). 옛 별표 조각 ID(stdg-b2-…)는 복원 대응표로 새 단위에 잇는다(하나라도 묶음에 있으면 있는 것으로).
  (a) 필요 근거가 묶음에 없음(연결된 근거 중 하나라도 없음)   (b) 다 있는데 답변이 쓰지 않음(누락·부분)   (c) 다 있는데 답변이 다르게 씀(모순)   (d) 연결된 근거가 없어 분류 불가
(a)의 세부(없는 근거 단위마다, 요점은 가장 앞 단계의 사유로 센다):
  라우팅 범위 밖 = 그 문항의 라우팅 범위(scope_ids)에 그 단위가 없음
  진입 순위 밖   = 범위 안인데 범위 안 flat 순위 61위 안에도 없음(저장된 b1_61 기준)
  예산           = flat 순위 61위 안인데 fill61에 못 듦(조 단위 묶음·확장이 자리를 씀)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "analyze"), str(ROOT / "kg")]
from grade_v3_code import load_points  # noqa: E402

OUT = ROOT / "results" / "v2"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v15_s55_p1b_s3_dev")
    ap.add_argument("--packs", default="s3")
    ap.add_argument("--out", default="")
    ap.add_argument("--draft", action="store_true", help="요점별 근거 칸이 빈 요점에 AI 초안(points_evidence_draft_dev.csv, 저자 확인 전)을 얹어 분류한다 — 참고값")
    a = ap.parse_args()
    P, Q = load_points("dev")
    G = json.loads((OUT / f"grade_v3_{a.run}_B_v3p3.json").read_text(encoding="utf-8"))["items"]
    R = {r["id"]: r for r in json.loads((OUT / f"run_{a.run}.json").read_text(encoding="utf-8"))}
    S = json.loads((ROOT / "results" / "kg" / f"packs_v2eval_{a.packs}.json").read_text(encoding="utf-8"))["packs"]
    new_of = defaultdict(set)
    with (ROOT / "data" / "stdg_restore_map.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            for o in r["old_ids"].split():
                new_of[o].add(r["new_id"])
    draft = {}
    if a.draft:
        with (ROOT / "data" / "v2" / "points_evidence_draft_dev.csv").open(encoding="utf-8-sig") as f:
            draft = {r["point_id"]: r["근거 unit_id(AI 초안)"] for r in csv.DictReader(f)}
    os.environ["NEO4J_URI"] = "bolt://localhost:7688"
    import retrieve as RT
    from build_graph import connect
    d = connect()
    scope = {i: RT.scope_ids(d, S[i]["route"], S[i].get("items") or None) for i in S}
    d.close()

    rows, n_core = [], 0
    for i in sorted(Q):
        pack = set(R[i]["provided_units"])
        for p in P[i]:
            if p["상태"] != "채점" or p["중요도"] != "핵심":
                continue
            n_core += 1
            x = G[i]["final"]["points"][p["point_id"]]
            if x["verdict"] == "일치":
                continue
            ev = p["근거 unit_id"].split()
            from_draft = not ev and bool(draft.get(p["point_id"], "").strip())
            if from_draft:
                ev = draft[p["point_id"]].split()
            alts = [({u} | new_of.get(u, set())) for u in ev]  # 근거마다 인정되는 ID 집합
            missing = [u for u, al in zip(ev, alts) if not al & pack]
            sub, detail = "", []
            if not ev:
                cat = "d"
            elif missing:
                cat = "a"
                for u, al in zip(ev, alts):
                    if al & pack:
                        continue
                    why = "라우팅 범위 밖" if not al & scope[i] else "예산" if al & set(S[i]["b1_61"]) else "진입 순위 밖"
                    detail.append(f"{u}: {why}")
                sub = next(w for w in ("라우팅 범위 밖", "진입 순위 밖", "예산") if any(x_.endswith(w) for x_ in detail))
            else:
                cat = "c" if x["verdict"] == "모순" else "b"
            rows.append({"qid": i, "pid": p["point_id"], "type": p["유형"], "verdict": x["verdict"], "cat": cat, "sub": sub, "ev": ev, "detail": detail,
                         "text": ("[초안] " if from_draft else "") + p["요점 문장"], "n_gold": Q[i]["근거 수"], "route": ",".join(S[i]["route"])})
    c = Counter(r["cat"] for r in rows)
    out = [f"대상 실행 {a.run}, 묶음 {a.packs}, 판정 B v3p3(AI 채점), 1회 실행. 원인 분류는 코드가 한 것이다(요점표의 '근거 unit_id' 칸과 저장 묶음 대조)."
           + (" **요점별 근거 칸이 빈 요점에는 AI 초안(저자 확인 전)을 얹었다 — 참고값.** '[초안]' 표시가 그 요점이다." if a.draft else ""),
           f"\n핵심 요점 {n_core}개 중 일치가 아닌 것 **{len(rows)}개**(부분 {sum(r['verdict'] == '부분' for r in rows)} · 누락 {sum(r['verdict'] == '누락' for r in rows)} · 모순 {sum(r['verdict'] == '모순' for r in rows)}), {len({r['qid'] for r in rows})}문항.",
           "\n| 분류 | 요점 수 | 근거 1개 문항 | 근거 2개+ 문항 | 부분 / 누락 / 모순 |\n|---|---|---|---|---|"]
    name = {"a": "(a) 필요 근거가 묶음에 없음", "b": "(b) 묶음에 있는데 답변이 쓰지 않음", "c": "(c) 묶음에 있고 답변이 다르게 씀", "d": "(d) 요점에 연결된 근거가 없어 분류 불가"}
    for k in "abcd":
        L = [r for r in rows if r["cat"] == k]
        out.append(f"| {name[k]} | {len(L)} | {sum(int(r['n_gold']) == 1 for r in L)} | {sum(int(r['n_gold']) >= 2 for r in L)} | "
                   f"{sum(r['verdict'] == '부분' for r in L)} / {sum(r['verdict'] == '누락' for r in L)} / {sum(r['verdict'] == '모순' for r in L)} |")
    sc = Counter(r["sub"] for r in rows if r["cat"] == "a")
    uc = Counter(x.split(": ")[1] for r in rows if r["cat"] == "a" for x in r["detail"])
    out.append(f"\n(a)의 세부 — 요점 기준: 라우팅 범위 밖 {sc['라우팅 범위 밖']} · 진입 순위 밖 {sc['진입 순위 밖']} · 예산 {sc['예산']} / 없는 근거 단위 기준(중복 포함): "
               f"라우팅 범위 밖 {uc['라우팅 범위 밖']} · 진입 순위 밖 {uc['진입 순위 밖']} · 예산 {uc['예산']}")
    tv = Counter((r["cat"], r["type"]) for r in rows)
    out.append("요점 유형별: " + " · ".join(f"{name[k][:3]} " + "/".join(f"{t} {tv[(k, t)]}" for t in ("결론", "조건", "수치·기한", "조치") if tv[(k, t)]) for k in "abcd" if c[k]))
    for k in "abcd":
        L = [r for r in rows if r["cat"] == k]
        if not L:
            continue
        out.append(f"\n### {name[k]} — {len(L)}개\n\n| 요점 | 유형 | 판정 | 라우팅 | 연결된 근거" + (" → 없는 이유" if k == "a" else "") + " | 요점 문장 |\n|---|---|---|---|---|---|")
        for r in L:
            ev = "; ".join(r["detail"]) + ((" (묶음에 있음: " + " ".join(u for u in r["ev"] if not any(x.startswith(u + ":") for x in r["detail"])) + ")") if len(r["detail"]) < len(r["ev"]) else "") if k == "a" else " ".join(r["ev"]) or "-"
            out.append(f"| {r['pid']} | {r['type']} | {r['verdict']} | {r['route']} | {ev} | {r['text'][:90]} |")
    text = "\n".join(out)
    print(text)
    if a.out:
        (ROOT / a.out).write_text("# 놓친 핵심 요점의 원인 분류\n\n" + text + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
