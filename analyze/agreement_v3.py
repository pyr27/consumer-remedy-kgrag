#!/usr/bin/env python3
"""사람 채점과 채점기 v3(판정 A·B)의 일치도 (docs/grader_v3.md 6절). LLM 호출 없음.

    python analyze/agreement_v3.py                 # 사람 시트가 채워져 있어야 한다
    python analyze/agreement_v3.py --selftest      # 계산식 점검(가짜 값, 파일을 쓰지 않음)

입력: data/v2/human_v3_points.csv('판정' 열), data/v2/human_v3_answers.csv('답변 결론 유형' 열) — 저자가 채운 것
      results/v2/grade_v3_<표본 run>_{A,B}.json — analyze/rescore_v3.py의 재채점 결과(같은 20개 답변)
계산(모델별):
  ① 요점 단위 일치율·Cohen κ — 4범주(일치/부분/누락/모순), 2범주(일치 / 그 외). 전체 요점과 핵심 요점만 따로.
  ② 문항 단위 '정확한 답 v3(내용)' 일치율·κ — 사람 쪽 값 = 핵심 요점 전부 일치 + 모순 0 + (사람이 고른 결론 유형 == 정답 결론 유형).
  ③ 답변 결론 유형 일치율·κ(3범주).
  어긋난 요점 목록은 results/v2/agreement_v3_diff.csv에 쓴다(사람 판정·A·B·근거 문장).
κ는 표본이 작아(문항 20) 구간이 넓다 → 요점 단위 κ에는 문항을 묶음으로 한 부트스트랩 95% 구간(2,000회, 시드 20261128)을 함께 낸다.
AI 판정 '무효'는 '그 외'로 넣고 4범주 계산에서는 별도 범주로 둔다. 빈 칸·허용값이 아닌 칸이 있으면 목록을 보이고 멈춘다.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
V2 = ROOT / "data" / "v2"
OUT = ROOT / "results" / "v2"
VERD = ("일치", "부분", "누락", "모순")
TYPES = ("확정", "조건부", "보류")
PCOL, TCOL = "판정(일치/부분/누락/모순)", "답변 결론 유형(확정/조건부/보류)"


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return None if pe == 1 else (po - pe) / (1 - pe)


def two(v: str) -> str:
    return "일치" if v == "일치" else "그 외"


def line(name: str, pairs: list[tuple[str, str]]) -> str:
    k = kappa(pairs)
    return f"  {name}: 일치율 {sum(a == b for a, b in pairs)}/{len(pairs)} ({sum(a == b for a, b in pairs) / max(1, len(pairs)):.1%}), κ {'-' if k is None else f'{k:.2f}'}"


def boot(by_q: dict[str, list[tuple[str, str]]], f=lambda p: p, n: int = 2000) -> tuple[float, float] | None:
    rng = random.Random(20261128)
    ids = sorted(by_q)
    ks = []
    for _ in range(n):
        k = kappa([f(p) for i in rng.choices(ids, k=len(ids)) for p in by_q[i]])
        if k is not None:
            ks.append(k)
    ks.sort()
    return (ks[int(0.025 * len(ks))], ks[int(0.975 * len(ks)) - 1]) if ks else None


def selftest() -> int:
    assert abs(kappa([("a", "a")] * 45 + [("a", "b")] * 15 + [("b", "a")] * 25 + [("b", "b")] * 15) - 0.1304) < 1e-3  # 교과서 예(po .60, pe .54)
    assert kappa([("a", "a"), ("b", "b")]) == 1.0 and kappa([("a", "a")]) is None
    assert abs(kappa([("a", "b"), ("b", "a")]) + 1.0) < 1e-9
    print("selftest 통과")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--models", default="B,A")
    ap.add_argument("--suffix", default="", help="재채점 결과 파일 이름 뒤(예: _v3p3). 불일치 목록 파일에도 붙는다")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    from grade_v3_code import load_points
    P, Q = load_points("dev")
    sample = json.loads((V2 / "human_v3_sample.json").read_text(encoding="utf-8"))
    with (V2 / "human_v3_points.csv").open(encoding="utf-8-sig") as f:
        hp = list(csv.DictReader(f))
    with (V2 / "human_v3_answers.csv").open(encoding="utf-8-sig") as f:
        ha = list(csv.DictReader(f))
    bad = [r["point_id"] for r in hp if r[PCOL].strip() not in VERD] + [r["qid"] for r in ha if r[TCOL].strip() not in TYPES]
    if bad:
        print(f"[중단] 사람 시트에 빈 칸이거나 허용값이 아닌 칸 {len(bad)}개: {bad[:12]}{' …' if len(bad) > 12 else ''}")
        print(f"  요점 시트 '{PCOL}' = {'/'.join(VERD)}, 문항 시트 '{TCOL}' = {'/'.join(TYPES)}")
        return 1
    hv = {r["point_id"]: r[PCOL].strip() for r in hp}
    ht = {r["qid"]: r[TCOL].strip() for r in ha}
    core = {p["point_id"] for ps in P.values() for p in ps if p["중요도"] == "핵심"}
    by_q_pts: dict[str, list[str]] = {}
    for r in hp:
        by_q_pts.setdefault(r["qid"], []).append(r["point_id"])

    def human_correct(i: str) -> bool:
        c = [p for p in by_q_pts[i] if p in core]
        return bool(c) and all(hv[p] == "일치" for p in c) and not any(hv[p] == "모순" for p in by_q_pts[i]) and ht[i] == Q[i]["정답 결론 유형"]

    print(f"사람 채점: 문항 {len(ha)}, 요점 {len(hp)} (핵심 {sum(p in core for p in hv)}) | 사람 판정 분포 {dict(Counter(hv.values()))} | 결론 유형 {dict(Counter(ht.values()))}"
          f" | 정확한 답 v3(내용) {sum(human_correct(i) for i in ht)}/{len(ht)}")
    ai, diff = {}, []
    for which in a.models.split(","):
        path = OUT / f"grade_v3_{sample['run']}_{which}{a.suffix}.json"
        if not path.exists():
            print(f"[{which}] 재채점 결과 없음: {path.name} — python analyze/rescore_v3.py --set dev --runs {sample['run']} --models {which}")
            continue
        g = json.loads(path.read_text(encoding="utf-8"))["items"]
        ai[which] = g
        by_q = {i: [(hv[p], g[i]["final"]["points"][p]["verdict"]) for p in by_q_pts[i]] for i in by_q_pts}
        by_q_core = {i: [(hv[p], g[i]["final"]["points"][p]["verdict"]) for p in by_q_pts[i] if p in core] for i in by_q_pts}
        allp = [x for v in by_q.values() for x in v]
        corep = [x for v in by_q_core.values() for x in v]
        t2 = lambda p: (two(p[0]), two(p[1]))
        print(f"\n[{which} = {json.loads(path.read_text(encoding='utf-8'))['meta']['model']}]")
        for name, pairs, src in (("요점 전체", allp, by_q), ("핵심 요점", corep, by_q_core)):
            ci4, ci2 = boot(src), boot(src, t2)
            print(line(f"{name} 4범주", pairs) + (f" (95% 구간 {ci4[0]:.2f}~{ci4[1]:.2f})" if ci4 else ""))
            print(line(f"{name} 2범주(일치/그 외)", [t2(p) for p in pairs]) + (f" (95% 구간 {ci2[0]:.2f}~{ci2[1]:.2f})" if ci2 else ""))
        print("  어긋난 조합(사람, AI):", dict(Counter(p for p in allp if p[0] != p[1]).most_common(8)))
        cats = list(VERD) + (["무효"] if any(y == "무효" for _, y in allp) else [])
        cm = Counter(allp)
        print("  혼동표(행 = 사람, 열 = AI) | " + " | ".join(cats) + " | 합")
        for h in VERD:
            print(f"    {h} | " + " | ".join(str(cm[(h, c)]) for c in cats) + f" | {sum(cm[(h, c)] for c in cats)}")
        print("    합 | " + " | ".join(str(sum(cm[(h, c)] for h in VERD)) for c in cats))
        rank = {"일치": 0, "부분": 1, "누락": 2, "모순": 3, "무효": 2}
        for nm, pp in (("요점 전체", allp), ("핵심 요점", corep)):
            print(f"  방향({nm}): AI가 더 엄격 {sum(rank[y] > rank[x] for x, y in pp)} · AI가 더 후함 {sum(rank[y] < rank[x] for x, y in pp)} · 같음 {sum(x == y for x, y in pp)}"
                  f" (엄격함 순서: 일치 < 부분 < 누락 < 모순)")
        tc = Counter((ht[i], g[i]["summary"]["answer_type"]) for i in ht)
        print("  결론 유형 혼동표(행 = 사람, 열 = AI) | " + " | ".join(TYPES))
        for h in TYPES:
            print(f"    {h} | " + " | ".join(str(tc[(h, c)]) for c in TYPES))
        print(f"  정답 결론 유형과의 일치: 사람 {sum(ht[i] == Q[i]['정답 결론 유형'] for i in ht)}/{len(ht)}, AI {sum(g[i]['summary']['answer_type'] == Q[i]['정답 결론 유형'] for i in ht)}/{len(ht)}")
        hc = [i for i in ht if human_correct(i)]
        ac = [i for i in ht if g[i]["summary"]["correct_content"]]
        nt = lambda i: bool([p for p in by_q_pts[i] if p in core]) and all(hv[p] == "일치" for p in by_q_pts[i] if p in core) and not any(hv[p] == "모순" for p in by_q_pts[i])
        print(f"  정확한 답 v3(내용): 사람 기준 {len(hc)}/{len(ht)} {hc} | AI 기준 {len(ac)}/{len(ht)} {ac}")
        print(f"  유형을 뺀 내용(핵심 전부 일치 + 모순 0): 사람 {sum(nt(i) for i in ht)}/{len(ht)} {[i for i in ht if nt(i)]} | AI {sum(bool(g[i]['summary']['correct_content_no_type']) for i in ht)}/{len(ht)} {[i for i in ht if g[i]['summary']['correct_content_no_type']]}")
        print(f"  내용+근거: AI 기준 {sum(bool(g[i]['summary']['correct_full']) for i in ht)}/{len(ht)}, 사람 판정 + 코드 인용 검사 {sum(human_correct(i) and g[i]['code']['explicit']['all_cited'] for i in ht)}/{len(ht)}")
        print(line("문항 정확한 답 v3(내용)", [(str(human_correct(i)), str(bool(g[i]["summary"]["correct_content"]))) for i in ht]))
        print(line("답변 결론 유형", [(ht[i], g[i]["summary"]["answer_type"]) for i in ht]))
    if ai:
        for r in hp:
            vs = {w: ai[w][r["qid"]]["final"]["points"][r["point_id"]] for w in ai}
            if any(v["verdict"] != hv[r["point_id"]] for v in vs.values()):
                diff.append({"qid": r["qid"], "point_id": r["point_id"], "중요도": r["중요도"], "유형": r["유형"], "요점": r["요점"], "사람": hv[r["point_id"]],
                             **{f"판정 {w}": v["verdict"] for w, v in vs.items()}, **{f"{w} 근거 문장": v.get("evidence", "") for w, v in vs.items()},
                             **{f"{w} 방향": ("엄격" if {"일치": 0, "부분": 1, "누락": 2, "모순": 3, "무효": 2}[v["verdict"]] > {"일치": 0, "부분": 1, "누락": 2, "모순": 3}[hv[r["point_id"]]] else "후함" if v["verdict"] != hv[r["point_id"]] else "") for w, v in vs.items()},
                             **{f"{w} 이유": v.get("reason", "") for w, v in vs.items()}, "사람이 든 문장": r.get("근거가 된 답변 문장(선택)", ""), "사람 메모": r.get("메모", "")})
        if diff:
            with (OUT / f"agreement_v3_diff{a.suffix}.csv").open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(diff[0]))
                w.writeheader()
                w.writerows(diff)
        print(f"\n어긋난 요점 {len(diff)}개 → results/v2/agreement_v3_diff{a.suffix}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
