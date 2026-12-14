#!/usr/bin/env python3
"""요점 판정의 점수화 지표와 판정별 모음 표 (12-04 저자 지시). 모델 호출 없음. 개발 42 전용.

    python analyze/score_points_v3.py                 # 채점본이 있는 모든 실행 × 판정(B, C2)을 판정별 표로
    python analyze/score_points_v3.py --oracle        # Oracle 보고(C2 기준 표 + B 값 별도 표 + O1의 일치 아닌 핵심 요점 분류)

점수화: 요점 판정을 **일치 1 / 부분 0.5 / 누락 0 / 모순 -1**로 바꿔 문항별 (점수 합 ÷ 요점 수)를 내고 세트 평균을 낸다.
  **가중치는 저자가 정한 값이다.** 핵심 요점만 / 전체 요점(핵심 + 부수) 두 가지, 그리고 모순을 0으로 둔 변형. '미확정'·'무효'는 0으로 센다.
  핵심 요점이 없는 문항은 핵심 요점 평균의 분모에서 뺀다(문항 수를 표에 적는다).
판정 B(gemini-4-hydrogen, 주 판정)와 C2(claude-opus-5-5 effort low, 보조 판정)의 수치는 한 표에 섞지 않는다 — 판정별로 표를 나눈다. 모두 AI 채점, 실행은 각 1회 생성·1회 채점.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
from grade_v3_code import load_points  # noqa: E402

OUT = ROOT / "results" / "v2"
W = {"일치": 1.0, "부분": 0.5, "누락": 0.0, "모순": -1.0}
LABEL = {"v18_noretrieval_dev": "검색 없음 1회차(high)", "v19_noretrieval_r2_dev": "검색 없음 2회차", "v19_noretrieval_r3_dev": "검색 없음 3회차", "v15_s55_p1b_s3_dev": "비교 조건(P1b × v2 복원 fill61, high)",
         "v19_cand_r1_dev": "기존 후보(묶음 m3) 1회차", "v19_cand_r2_dev": "기존 후보(묶음 m3) 2회차",
         "v20_cand_m5o_r1_dev": "v2 후보(묶음 m5o) 1회차", "v20_cand_m5o_r2_dev": "v2 후보(묶음 m5o) 2회차",
         "v20_app_m5o_r1_dev": "+ 사안 적용 문장 1회차(불채택)", "v20_app_m5o_r2_dev": "+ 사안 적용 문장 2회차(불채택)",
         "v21_o2_r1_dev": "O2(후보 묶음 + 빠진 근거) 1회차", "v21_o2_r2_dev": "O2 2회차", "v21_o1_r1_dev": "O1(필요·명시 근거만) 1회차", "v21_o1_r2_dev": "O1 2회차"}


def metrics(G: dict, P: dict, Q: dict) -> dict | None:
    ids = sorted(Q)
    if any(i not in G or "final" not in G[i] for i in ids):
        return None
    m = Counter()
    sc = {k: [] for k in ("core", "all", "core0", "all0")}
    for i in ids:
        live = [p for p in P[i] if p["상태"] == "채점"]
        v = {p["point_id"]: G[i]["final"]["points"][p["point_id"]]["verdict"] for p in live}
        core = [p["point_id"] for p in live if p["중요도"] == "핵심"]
        m["핵심 일치"] += sum(v[p] == "일치" for p in core)
        m["핵심 부분"] += sum(v[p] == "부분" for p in core)
        m["핵심 모순"] += sum(v[p] == "모순" for p in core)
        m["모순(부수 포함)"] += sum(x == "모순" for x in v.values())
        m["핵심 요점"] += len(core)
        m["내용"] += bool(G[i]["summary"]["correct_content_no_type"])
        m["내용+근거"] += bool(G[i]["summary"]["correct_full_no_type"])
        m["미확정·무효"] += sum(x not in W for x in v.values())
        for key, pts, neg in (("core", core, True), ("all", list(v), True), ("core0", core, False), ("all0", list(v), False)):
            if pts:
                sc[key].append(sum(W.get(v[p], 0.0) if neg else max(0.0, W.get(v[p], 0.0)) for p in pts) / len(pts))
    out = dict(m)
    out.update({f"점수 {k}": statistics.mean(x) for k, x in sc.items()})
    out["핵심 요점이 있는 문항"] = len(sc["core"])
    out["문항"] = len(ids)
    return out


def load(tag: str, judge: str) -> dict | None:
    p = OUT / f"grade_v3_{tag}_{judge}_v3p3.json"
    return json.loads(p.read_text(encoding="utf-8"))["items"] if p.exists() else None


HEAD = ("| 실행 | 핵심 요점 일치 | 핵심 부분 | 핵심 모순 | 모순(부수 포함) | 점수: 핵심 | 점수: 전체 | 점수: 핵심(모순 0) | 점수: 전체(모순 0) | 유형 뺀 내용(/42) | 유형 뺀 내용+근거(/42) |\n|" + "---|" * 11)


def row(name: str, m: dict, no_cite: bool = False) -> str:
    return (f"| {name} | {m['핵심 일치']}/{m['핵심 요점']} | {m['핵심 부분']} | {m['핵심 모순']} | {m['모순(부수 포함)']} | {m['점수 core']:.3f} | {m['점수 all']:.3f} | {m['점수 core0']:.3f} | {m['점수 all0']:.3f} | "
            f"{m['내용']} | {'해당 없음' if no_cite else m['내용+근거']} |" + (f" (미확정·무효 {m['미확정·무효']})" if m["미확정·무효"] else ""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--heldout", default="", help="보류 28: 쉼표로 실행 태그(판정 C2 판정본). 예: v13_s55_p1b_heldout,v22_cand_m5o_heldout")
    a = ap.parse_args()
    if a.heldout:
        P, Q = load_points("heldout")
        ids = sorted(Q)
        one = [i for i in ids if int(Q[i]["근거 수"]) == 1]
        print("보류 28 — 보조 판정 C2(claude-opus-5-5 effort low, Batch) 기준, **AI 채점, 각 1회 생성·1회 채점.** B 채점은 대기 목록. 점수화 가중치는 저자가 정한 값.\n\n"
              + HEAD.replace("/42", "/28") + "\n")
        for t in a.heldout.split(","):
            G = load(t, "C2")
            m = metrics(G, P, Q)
            print(row(t, m))
            core = lambda L: sum(G[i]["final"]["points"][p["point_id"]]["verdict"] == "일치" for i in L for p in P[i] if p["상태"] == "채점" and p["중요도"] == "핵심")
            ncore = lambda L: sum(p["상태"] == "채점" and p["중요도"] == "핵심" for i in L for p in P[i])
            many = [i for i in ids if i not in one]
            print(f"  └ 근거 1개 문항({len(one)}): 핵심 요점 일치 {core(one)}/{ncore(one)}, 유형 뺀 내용+근거 {sum(bool(G[i]['summary']['correct_full_no_type']) for i in one)} / "
                  f"근거 2개+ 문항({len(many)}): {core(many)}/{ncore(many)}, {sum(bool(G[i]['summary']['correct_full_no_type']) for i in many)} | 명시 근거 전부 인용 {sum(bool(G[i]['code']['explicit']['all_cited']) for i in ids)}/{len(ids)}")
        return 0
    P, Q = load_points("dev")
    note = ("점수화 = 일치 1 / 부분 0.5 / 누락 0 / 모순 -1(**가중치는 저자가 정한 값**), 문항별 (점수 합 ÷ 요점 수)의 세트 평균. '모순 0' = 모순을 0으로 둔 변형. "
            "핵심 요점 점수는 핵심 요점이 있는 문항만 평균한다.")
    if not a.oracle:
        tags = sorted({re.match(r"grade_v3_(.+)_(B|C2)_v3p3\.json$", f.name).group(1) for f in OUT.glob("grade_v3_*_v3p3.json") if re.match(r"grade_v3_(.+)_(B|C2)_v3p3\.json$", f.name)})
        print("개발 42 — 채점본(v3p3)이 42문항 전부 있는 모든 실행의 점수화 지표. **AI 채점, 실행은 각 1회 생성·1회 채점.** 판정별로 표를 나눈다(수치를 섞어 비교하지 않는다).\n" + note)
        for judge, nm in (("B", "주 판정 B = gemini-4-hydrogen(thinking low)"), ("C2", "보조 판정 C2 = claude-opus-5-5(effort low, Batch) — 사람과의 4범주 κ 0.41로 통과 기준 미달")):
            print(f"\n### {nm}\n\n{HEAD}")
            for t in tags:
                G = load(t, judge)
                m = metrics(G, P, Q) if G else None
                if m:
                    print(row(t, m, "noretrieval" in t))
            if judge == "B":
                print("\n(v20_cand_m5o_r2_dev의 kca_1330-p4(부수)는 근거 문장 재시도를 못 해 '미확정' — 0점으로 셈. 일치로 세면 그 실행의 전체 요점 점수가 조금 오른다.)")
        return 0

    order = ["v18_noretrieval_dev", "v15_s55_p1b_s3_dev", "v19_cand_r1_dev", "v20_cand_m5o_r1_dev", "v20_cand_m5o_r2_dev", "v21_o2_r1_dev", "v21_o2_r2_dev", "v21_o1_r1_dev", "v21_o1_r2_dev"]
    print("Oracle 실험 — 개발 42, 프롬프트 P1b + 권고 문장 · effort medium(Oracle·v2 후보), **모두 AI 채점, 각 1회 생성·1회 채점.**")
    print("**한계: 필요 근거는 저자 검수분(확신 높음만)이고 근거가 연결되지 않은 핵심 요점이 있어 완전한 정답 근거가 아니다. 아래 첫 표는 보조 판정(C2) 기준이다 — C2는 사람과의 4범주 κ가 0.41로 통과 기준(0.45)에 못 미쳤다.**")
    print(note)
    for judge, nm in (("C2", "표 1. 보조 판정 C2 = claude-opus-5-5(effort low, Batch)"), ("B", "표 2. 주 판정 B = gemini-4-hydrogen — B 판정본이 있는 실행만(Oracle은 B로 채점하지 않았다)")):
        print(f"\n### {nm}\n\n{HEAD}")
        for t in order + (["v19_cand_r2_dev", "v19_noretrieval_r2_dev", "v19_noretrieval_r3_dev"] if judge == "B" else []):
            G = load(t, judge)
            m = metrics(G, P, Q) if G else None
            if m:
                print(row(LABEL.get(t, t), m, "noretrieval" in t))
    # O1에서 일치가 아닌 핵심 요점
    for t in ("v21_o1_r1_dev", "v21_o1_r2_dev"):
        G = load(t, "C2")
        rp = OUT / f"run_{t}.json"
        if not G or not rp.exists():
            continue
        R = {r["id"]: r for r in json.loads(rp.read_text(encoding="utf-8"))}
        rows = []
        for i in sorted(Q):
            pack = set(R[i]["provided_units"])
            for p in P[i]:
                if p["상태"] != "채점" or p["중요도"] != "핵심":
                    continue
                x = G[i]["final"]["points"][p["point_id"]]
                if x["verdict"] == "일치":
                    continue
                ev = p["근거 unit_id"].split()
                cat = "요점에 연결된 근거 없음" if not ev else "근거가 묶음에 있는데 쓰지 않음" if all(u in pack for u in ev) else "연결된 근거가 O1 묶음에 없음(필요 근거 밖)"
                rows.append((cat, p["point_id"], p["유형"], x["verdict"], " ".join(ev) or "-", p["요점 문장"][:80]))
        c = Counter(r[0] for r in rows)
        print(f"\n### {LABEL[t]} — 일치가 아닌 핵심 요점 {len(rows)}개(판정 C2; 분류는 코드가 요점표의 '근거 unit_id' 칸과 묶음을 대조): " + " · ".join(f"{k} {v}" for k, v in c.items()))
        print("\n| 분류 | 요점 | 유형 | 판정 | 연결된 근거 | 요점 문장 |\n|---|---|---|---|---|---|")
        for r in sorted(rows):
            print("| " + " | ".join(r) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
