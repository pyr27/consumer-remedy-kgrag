#!/usr/bin/env python3
"""강건성 분석 2가지 (12-12 저자 지시). 저장된 판정본만 읽는다 — 모델 호출 없음.

    python analyze/robustness.py                              # 저장된 판정본·요점표(작업 저장소)
    python analyze/robustness.py --verdicts results/paper     # 공개 판정 CSV만으로(공개 저장소에서도 돈다)

1) 문항별 짝지은 부트스트랩: 문항을 복원 추출(10,000회, 시드 20261212)해 핵심 점수 차의 평균과 95% 백분위 구간.
   - 문항별 차 d_i = (회차끼리 짝지은 차의 회차 평균). 한쪽이 1회분뿐이면(O1·O2) 다른 쪽은 회차 평균과 짝짓는다.
   - 핵심 요점이 없는 문항은 뺀다(점수 정의와 같음). 새 세트는 각 1회분.
2) 가중치 민감도: 모순 {0, -0.5, -1, -2} × 부분 {0.5, 0} 8조합으로 조건별 핵심 점수(회차 평균)와 순위.
   결론 4개가 각 조합에서 유지되는지 표시한다(판정 기준은 docs/analysis_robustness.md 1절).
판정 B(주)·C2(보조) 둘 다. 모두 AI 채점. 출력: results/paper/robustness_bootstrap.csv, robustness_weights.csv, docs/analysis_robustness.md.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "analyze"), str(ROOT / "kg"), str(ROOT)]
import verdicts_io as vio  # noqa: E402

OUT = ROOT / "results" / "v2"
PAPER = ROOT / "results" / "paper"
SEED, NBOOT = 20261212, 10_000
JUDGES = ["B", "C2"]
COND = {"final": {"LLM only": ["fin1_noret_r1", "fin1_noret_r2"], "(3) RAG w/o Graph": ["fin3_b1_61_r1", "fin3_b1_61_r2"],
                  "(4) RAG w/ Graph": ["fin4_fill61_r1", "fin4_fill61_r2"], "(5) v2-final": ["fin5_v2final_r1", "fin5_v2final_r2"],
                  "O1": ["fin_o1_r1"], "O2": ["fin_o2_r1"]},
        "cases": {"LLM only": ["cas1_noret_r1"], "(5) v2-final": ["cas5_v2final_r1"]}}
PAIRS = [("final", "(5) v2-final", "LLM only", "전체"), ("final", "(3) RAG w/o Graph", "LLM only", "전체"),
         ("final", "(4) RAG w/ Graph", "LLM only", "전체"), ("final", "O2", "(5) v2-final", "전체"), ("final", "O1", "O2", "전체"),
         ("cases", "(5) v2-final", "LLM only", "전체"), ("cases", "(5) v2-final", "LLM only", "검색 안 된 8문항")]
SETNAME = {"dev": "개발 42", "final": "최종 48", "cases": "새 세트 30"}
SUBSETS = PAPER / "robustness_subsets.csv"  # '검색 안 된 8문항' 목록(문항 id만) — 공개 CSV 모드는 이 파일을 읽는다
CONTRA = [0.0, -0.5, -1.0, -2.0]
PARTIAL = [0.5, 0.0]


def grade(tag, j):
    G = vio.grade(tag, j)
    if G is None:
        sys.exit(f"[중단] 판정본 없음: {tag} ({j})")
    return G


def qscores(G, P, ids, w):
    """문항별 핵심 점수. 핵심 요점이 없는 문항은 None. '미확정'·'무효'는 0(score_points_v3와 같음)."""
    out = {}
    for i in ids:
        cp = [p["point_id"] for p in P[i] if p["상태"] == "채점" and p["중요도"] == "핵심"]
        if not cp:
            continue
        v = [G[i]["final"]["points"][p]["verdict"] for p in cp]
        out[i] = sum(w.get(x, 0.0) for x in v) / len(v)
    return out


def weights(contra, partial):
    return {"일치": 1.0, "부분": partial, "누락": 0.0, "모순": contra}


def missing8():
    """새 세트에서 명시 근거가 있고(모두 v2 ID라 말뭉치에 있음) cas5 묶음에 하나도 없는 문항 = 분석 1 '없음' 그룹."""
    if vio.csv_mode():  # 묶음(provided_units)은 공개하지 않으므로 저장된 목록을 쓴다
        with SUBSETS.open(encoding="utf-8-sig") as f:
            return sorted(r["qid"] for r in csv.DictReader(f) if r["subset"] == "검색 안 된 8문항")
    import paper_analysis as pa  # OPENAI 키를 지우고 시작한다 — 호출 0
    qs = pa.load_qs("cases")
    R = pa.load_run("cas5_v2final_r1")
    out = []
    for i, q in qs.items():
        gold = q["contexts"]
        if gold and not any(pa.hit(t, set(R[i]["provided_units"])) for t in gold):
            out.append(i)
    with SUBSETS.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "qid", "subset"])
        w.writerows([("cases", i, "검색 안 된 8문항") for i in sorted(out)])
    return sorted(out)


def per_q(S, a_tags, b_tags, ids):
    """문항별 차. 회차 수가 같으면 회차끼리 짝지은 차의 평균, 다르면 각 쪽 회차 평균의 차."""
    if len(a_tags) == len(b_tags):
        return np.array([np.mean([S[a][i] - S[b][i] for a, b in zip(a_tags, b_tags)]) for i in ids])
    return np.array([np.mean([S[a][i] for a in a_tags]) - np.mean([S[b][i] for b in b_tags]) for i in ids])


def boot(d, rng):
    idx = rng.integers(0, len(d), size=(NBOOT, len(d)))
    m = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts", help="공개 판정 CSV 디렉터리(verdicts_B.csv·verdicts_C2.csv). 주면 판정본·요점표 대신 이것만 읽는다")
    ap.add_argument("--out-doc", default="docs/analysis_robustness.md")
    a = ap.parse_args()
    if a.verdicts:
        vio.use_csv(a.verdicts)
    global DOC
    DOC = ROOT / a.out_doc
    data = {s: vio.points(s) for s in COND}
    m8 = missing8()
    brows, wrows = [], []
    concl = {}  # (judge, contra, partial) -> dict
    for j in JUDGES:
        G = {t: grade(t, j) for s in COND for tags in COND[s].values() for t in tags}
        for c in CONTRA:
            for pt in PARTIAL:
                w = weights(c, pt)
                S = {t: qscores(G[t], data[s][0], sorted(data[s][1]), w) for s in COND for tags in COND[s].values() for t in tags}
                rng = np.random.default_rng(SEED)
                cur = (c == -1.0 and pt == 0.5)
                diffs = {}
                for s, a, b, sub in PAIRS:
                    ids = sorted(set.intersection(*(set(S[t]) for t in COND[s][a] + COND[s][b])))
                    if sub != "전체":
                        ids = [i for i in ids if i in m8]
                    d = per_q(S, COND[s][a], COND[s][b], ids)
                    mu, lo, hi = boot(d, rng)
                    diffs[(s, a, b, sub)] = (mu, lo, hi)
                    if cur:
                        brows.append({"judge": j, "set": s, "comparison": f"{a} − {b}", "subset": sub, "n_questions": len(ids),
                                      "rounds": f"{len(COND[s][a])} vs {len(COND[s][b])}", "mean_diff": round(mu, 4),
                                      "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4), "ci_excludes_0": lo > 0 or hi < 0,
                                      "a_wins": int((d > 0).sum()), "ties": int((d == 0).sum()), "b_wins": int((d < 0).sum())})
                # 조건별 점수·순위
                sc = {}
                for s in COND:
                    sc[s] = {k: float(np.mean([np.mean(list(S[t].values())) for t in tags])) for k, tags in COND[s].items()}
                    order = sorted(sc[s], key=lambda k: -sc[s][k])
                    for k in COND[s]:
                        wrows.append({"judge": j, "contra_w": c, "partial_w": pt, "current": cur, "set": s, "condition": k,
                                      "core_score": round(sc[s][k], 4), "rank": order.index(k) + 1})
                f = sc["final"]
                d3, d4 = diffs[("final", "(3) RAG w/o Graph", "LLM only", "전체")], diffs[("final", "(4) RAG w/ Graph", "LLM only", "전체")]
                d5 = diffs[("final", "(5) v2-final", "LLM only", "전체")]
                concl[(j, c, pt)] = {
                    "c1": f["(5) v2-final"] > f["LLM only"], "c1ci": d5[1] > 0,
                    "c2": max(f, key=f.get) == "O2",
                    "c3": d3[1] <= 0 <= d3[2] and d4[1] <= 0 <= d4[2], "c3pt": (d3[0], d4[0]), "c3ci": (d3, d4),
                    "c4": sc["cases"]["(5) v2-final"] < sc["cases"]["LLM only"],
                    "c4ci": diffs[("cases", "(5) v2-final", "LLM only", "전체")][2] < 0,
                    "sc": sc}
    write(PAPER / "robustness_bootstrap.csv", brows)
    write(PAPER / "robustness_weights.csv", wrows)
    doc(brows, concl, m8)
    return 0


def write(p, rows):
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fmt(x):
    return f"{x:+.3f}"


def doc(brows, concl, m8):
    L = ["# 강건성 분석 — 부트스트랩 구간과 점수 가중치 민감도 (2026-12-12)", "",
         "> - 저장된 판정본만 다시 계산했다. 모델 호출은 없고 시스템·요점표·채점 프롬프트·판정본은 바꾸지 않았다. 계산은 `analyze/robustness.py`.",
         "> - 판정은 모두 **AI 채점**이다. 주 판정 B(gemini-4-hydrogen thinking low)와 보조 판정 C2(claude-opus-5-5 effort low)를 따로 냈고, 한 표에 섞지 않았다.",
         "> - 분석 방법(부트스트랩 단위·결론 판정 기준)은 결과를 본 뒤에 정한 **사후 분석**이다. 수치 자체는 기존 판정본에서 그대로 나온다.",
         "> - CSV: `results/paper/robustness_bootstrap.csv`, `results/paper/robustness_weights.csv`.", ""]
    L += head(brows, concl)
    L += ["## 1. 방법", "",
         "- **핵심 점수**: 문항별 (핵심 요점 점수 합 ÷ 핵심 요점 수). 현재 가중치는 일치 1 / 부분 0.5 / 누락 0 / 모순 −1(저자 값)이고, '미확정'·'무효'는 0이다. 핵심 요점이 없는 문항은 뺐다.",
         f"- **부트스트랩**: 문항을 복원 추출했다({NBOOT:,}회, 시드 {SEED}, numpy `default_rng`). 95% 구간은 백분위 구간이다. 문항별 차는 다음과 같이 정했다.",
         "  - 최종 48의 회차가 둘인 조건끼리는 1회차끼리·2회차끼리 짝지은 차를 구한 뒤 회차 평균을 냈다.",
         "  - O1·O2는 1회분뿐이다. 그래서 O2 − v2는 'O2 − v2 두 회차 평균'으로 계산했다. O1 − O2는 1회분끼리 비교했다.",
         "  - 새 세트는 각 1회분이다.",
         f"- **새 세트 '검색 안 된 8문항'**: 명시 근거가 있고 `cas5_v2final_r1` 묶음에 그 근거가 하나도 없는 문항이다(분석 1의 '없음' 그룹). 새 세트의 명시 근거는 처음부터 v2 말뭉치 ID라 모두 말뭉치에 있다. 문항: {', '.join(m8)}.",
         "- **가중치 민감도**: 모순 가중치 {0, −0.5, −1, −2} × 부분 가중치 {0.5, 0}, 모두 8조합이다. 일치 1·누락 0은 고정했다. 조건별 핵심 점수는 회차 평균이다.",
         "- **결론 판정 기준**(뒤집힘 표시):",
         "  - ① v2 > LLM only: 최종 48에서 (5)의 회차 평균 점수가 LLM only보다 높은가. 부트스트랩 구간이 0보다 큰지도 함께 적었다.",
         "  - ② O2 최고: 최종 48의 6조건 가운데 O2가 1위인가.",
         "  - ③ (3)·(4) ≈ LLM only: (3) − LLM only와 (4) − LLM only의 95% 구간이 둘 다 0을 포함하는가.",
         "  - ④ 새 세트 v2 < LLM only: (5)의 점수가 LLM only보다 낮은가. 구간이 0보다 작은지도 적었다.", ""]
    L += ["## 2. 부트스트랩: 핵심 점수 차 (현재 가중치)", "",
          "| 판정 | 세트 | 비교 | 문항 | 회차 | 평균 차 | 95% 구간 | 구간이 0 제외 | 문항별 이김·같음·짐 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in brows:
        sub = "" if r["subset"] == "전체" else f" ({r['subset']})"
        L.append(f"| {r['judge']} | {SETNAME[r['set']]} | {r['comparison']}{sub} | {r['n_questions']} | {r['rounds']} | {fmt(r['mean_diff'])} | "
                 f"[{fmt(r['ci95_lo'])}, {fmt(r['ci95_hi'])}] | {'예' if r['ci_excludes_0'] else '아니오'} | {r['a_wins']}·{r['ties']}·{r['b_wins']} |")
    L += ["", "- '문항별 이김·같음·짐'은 문항별 차(회차 평균)가 양수·0·음수인 문항 수다(앞 조건 기준).", ""]
    L += ["## 3. 가중치 민감도: 조건별 핵심 점수(회차 평균)와 결론 유지 여부", ""]
    names_f = list(COND["final"])
    for j in JUDGES:
        L += [f"### 판정 {j}", "",
              "| 모순 | 부분 | " + " | ".join(f"최종 {k}" for k in names_f) + " | 새 세트 LLM only | 새 세트 (5) | ① | ② | ③ | ④ |",
              "|" + "---|" * (2 + len(names_f) + 2 + 4)]
        for c in CONTRA:
            for pt in PARTIAL:
                k = concl[(j, c, pt)]
                f, cs = k["sc"]["final"], k["sc"]["cases"]
                rank = {n: sorted(f, key=lambda x: -f[x]).index(n) + 1 for n in f}
                cell = lambda n: f"{f[n]:.3f} ({rank[n]})"
                mk = lambda ok, extra="": ("유지" if ok else "**뒤집힘**") + extra
                c1 = mk(k["c1"], "" if k["c1ci"] else " (구간 0 포함)")
                c3 = mk(k["c3"], "" if k["c3"] else f" ((3) {fmt(k['c3pt'][0])}, (4) {fmt(k['c3pt'][1])})")
                c4 = mk(k["c4"], "" if k["c4ci"] else " (구간 0 포함)")
                cur = " ← 현재" if (c == -1.0 and pt == 0.5) else ""
                L.append(f"| {c:g} | {pt:g}{cur} | " + " | ".join(cell(n) for n in names_f) + f" | {cs['LLM only']:.3f} | {cs['(5) v2-final']:.3f} | {c1} | {mk(k['c2'])} | {c3} | {c4} |")
        L.append("")
    L += ["- 괄호 안 숫자는 최종 48 6조건 중 순위다. ③이 뒤집힌 칸에는 (3)·(4) − LLM only의 평균 차를 적었다. 구간이 0을 제외해 '≈'가 아니게 된 경우다.", ""]
    L += summary(brows, concl)
    DOC.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def head(brows, concl):
    """맨 앞 요약(결론 먼저). 수치는 모두 이 실행의 계산값에서 만든다."""
    L = ["## 요약", ""]
    for j in JUDGES:
        rs = [r for r in brows if r["judge"] == j]
        parts = []
        for r in rs:
            sub = "" if r["subset"] == "전체" else f"({r['subset']})"
            parts.append(f"{SETNAME[r['set']]} {r['comparison']}{sub} {fmt(r['mean_diff'])} [{fmt(r['ci95_lo'])}, {fmt(r['ci95_hi'])}]"
                         + ("" if r["ci_excludes_0"] else " — 0 포함"))
        L.append(f"- **부트스트랩, 판정 {j}**(현재 가중치, 평균 차 [95% 구간]): " + "; ".join(parts) + ".")
    def ex(j, s, comp, sub="전체"):
        return next(r["ci_excludes_0"] for r in brows if r["judge"] == j and r["set"] == s and r["comparison"] == comp and r["subset"] == sub)

    def who(pred):  # 조건을 만족하는 판정 → 문구
        js = [j for j in JUDGES if pred(j)]
        return "두 판정 모두" if len(js) == len(JUDGES) else ("어느 판정에서도 아님" if not js else " · ".join(js) + "에서만")
    v2c, llm = "(5) v2-final − LLM only", "LLM only"
    if not any(ex(j, "final", v2c) for j in JUDGES):
        L.append("- **주의: 최종 48의 'v2 > LLM only'는 현재 가중치의 95% 구간이 "
                 "두 판정 모두 0을 포함한다.** 48문항·2회 규모에서는 통계적으로 확인됐다고 쓸 수 없다.")
    L.append(f"- 구간이 0을 제외하는 비교(현재 가중치): O2 − v2 {who(lambda j: ex(j, 'final', 'O2 − (5) v2-final'))}, "
             f"O1 − O2 {who(lambda j: ex(j, 'final', 'O1 − O2'))}, 새 세트 v2 − LLM only 전체 {who(lambda j: ex(j, 'cases', v2c))}·"
             f"검색 안 된 8문항 {who(lambda j: ex(j, 'cases', v2c, '검색 안 된 8문항'))}.")
    tot = {j: sum(1 for c in CONTRA for pt in PARTIAL for n in ("c1", "c2", "c3", "c4") if not concl[(j, c, pt)][n]) for j in JUDGES}
    combo = lambda c, pt: f"모순 {c:g}·부분 {pt:g}"
    ci_ok = {j: [combo(c, pt) for c in CONTRA for pt in PARTIAL if concl[(j, c, pt)]["c1ci"]] for j in JUDGES}
    o1 = {j: [combo(c, pt) for c in CONTRA for pt in PARTIAL if concl[(j, c, pt)]["sc"]["final"]["O1"] > concl[(j, c, pt)]["sc"]["final"]["(5) v2-final"]] for j in JUDGES}
    L.append(f"- **가중치 민감도**: 8조합 × 결론 4개에서 뒤집힌 칸은 " + ", ".join(f"{j} {tot[j]}개" for j in JUDGES) + "다(점수 평균의 방향과 순위 기준, 3절). "
             "① v2 > LLM only의 95% 구간이 0을 제외하는 조합: " + "; ".join(f"{j} {len(ci_ok[j])}개" + (f"({', '.join(ci_ok[j])})" if ci_ok[j] else "") for j in JUDGES) + ". "
             "O1이 (5)보다 높은 조합: " + "; ".join(f"{j} {len(o1[j])}개" + (f"({', '.join(o1[j])})" if o1[j] else "") for j in JUDGES) + ".")
    L.append("")
    return L


def summary(brows, concl):
    L = ["## 4. 요약", ""]
    for j in JUDGES:
        flips = {n: [(c, pt) for c in CONTRA for pt in PARTIAL if not concl[(j, c, pt)][n]] for n in ("c1", "c2", "c3", "c4")}
        name = {"c1": "① v2 > LLM only", "c2": "② O2 최고", "c3": "③ (3)·(4) ≈ LLM only", "c4": "④ 새 세트 v2 < LLM only"}
        parts = []
        for n, fl in flips.items():
            parts.append(f"{name[n]}: " + ("8조합 모두 유지" if not fl else "뒤집힌 조합 " + ", ".join(f"모순 {c:g}·부분 {pt:g}" for c, pt in fl)))
        L.append(f"- **판정 {j}**: " + "; ".join(parts) + ".")
    L.append("")
    return L


if __name__ == "__main__":
    sys.exit(main())
