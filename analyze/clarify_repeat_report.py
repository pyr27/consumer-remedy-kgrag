#!/usr/bin/env python3
"""되묻기 반복 측정 보고 (12-03 저자 결정 4). 질문이 나간 문항만, 되묻기 없음(P1b)과 되묻기(P1b-q)를 각각 여러 번 생성·채점한 결과를 모은다. LLM 호출 없음.

    python analyze/clarify_repeat_report.py --base v17_p1b_r1_dev,v17_p1b_r2_dev,v17_p1b_r3_dev --new v17_clq_r1_dev,v17_clq_r2_dev,v17_clq_r3_dev [--sheet]

표: 조건별 핵심 요점 일치·모순의 평균과 최소~최대(근거 1개 / 2개+ 분리), 문항별 3회 값, 질문 id별 표, 모순으로 판정된 핵심 요점.
--sheet: 응답기 검수 시트(고정 질문 전수) data/v2/clarify_responder_review_v17.csv 를 만든다(있으면 덮어쓰지 않는다).
고르기·응답기 결과는 캐시로 고정돼 있어 반복 간 질문과 응답은 같다(달라지는 것은 생성뿐). 판정 B v3p3의 AI 채점.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
from grade_v3_code import load_points  # noqa: E402

OUT = ROOT / "results" / "v2"
UNKNOWN = "모르겠어요"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--suffix", default="_v3p3")
    ap.add_argument("--sheet", action="store_true")
    a = ap.parse_args()
    P, Q = load_points("dev")
    B, N = a.base.split(","), a.new.split(",")
    G = {t: json.loads((OUT / f"grade_v3_{t}_B{a.suffix}.json").read_text(encoding="utf-8"))["items"] for t in B + N}
    R = {t: {r["id"]: r for r in json.loads((OUT / f"run_{t}.json").read_text(encoding="utf-8"))} for t in B + N}
    log = {r["qid"]: r for r in map(json.loads, (OUT / f"clarify_log_{N[0]}.jsonl").open(encoding="utf-8")) if r["questions"]}
    ids = sorted(log)
    for t in B + N:
        miss = [i for i in ids if i not in G[t] or "final" not in G[t][i]]
        if miss:
            sys.exit(f"[중단] {t}: 채점이 없는 문항 {miss}")
    for t in N[1:]:  # 반복 간 질문·응답이 같은지 확인(캐시)
        lg = {r["qid"]: r for r in map(json.loads, (OUT / f"clarify_log_{t}.jsonl").open(encoding="utf-8")) if r["questions"]}
        if any(lg[i]["answers"] != log[i]["answers"] for i in ids):
            sys.exit(f"[중단] {t}: 반복 간 응답이 다름")

    def v(t, i, imp="핵심"):
        return [G[t][i]["final"]["points"][p["point_id"]]["verdict"] for p in P[i] if p["상태"] == "채점" and p["중요도"] == imp]

    cnt = lambda t, g, w: sum(x in w for i in g for x in v(t, i))
    fmt = lambda L: f"{sum(L) / len(L):.1f} ({min(L)}~{max(L)}) [{' / '.join(map(str, L))}]"
    print(f"[dev] 질문이 나간 {len(ids)}문항 — 되묻기 없음(P1b) {len(B)}회 대 되묻기(P1b-q) {len(N)}회, 판정 B v3p3(AI 채점), 응답기 gpt-4o(기준 답을 봄)")
    print("\n| 층 | 지표 | 되묻기 없음: 평균 (최소~최대) [회차별] | 되묻기: 평균 (최소~최대) [회차별] |\n|---|---|---|---|")
    for name, g in (("전체", ids), ("근거 1개", [i for i in ids if int(Q[i]["근거 수"]) == 1]), ("근거 2개+", [i for i in ids if int(Q[i]["근거 수"]) >= 2])):
        n = sum(len(v(B[0], i)) for i in g)
        rows = [(f"핵심 요점 일치(/{n})", lambda t: cnt(t, g, ("일치",))), ("핵심 요점 일치+부분", lambda t: cnt(t, g, ("일치", "부분"))), ("핵심 요점 모순", lambda t: cnt(t, g, ("모순",))),
                (f"유형을 뺀 내용(/{len(g)})", lambda t: sum(bool(G[t][i]["summary"]["correct_content_no_type"]) for i in g)),
                ("유형을 뺀 내용+근거", lambda t: sum(bool(G[t][i]["summary"]["correct_full_no_type"]) for i in g))]
        if name == "전체":
            rows += [("명시 근거 전부 인용", lambda t: sum(bool(G[t][i]["code"]["explicit"]["all_cited"]) for i in g)),
                     ("묶음 밖 인용 문항", lambda t: sum(bool(G[t][i]["code"]["outside_pack"]) for i in g)),
                     ("모순(전체 요점)", lambda t: sum(x == "모순" for i in g for imp in ("핵심", "부수") for x in v(t, i, imp)))]
        for label, f in rows:
            print(f"| {name} ({len(g)}) | {label} | {fmt([f(t) for t in B])} | {fmt([f(t) for t in N])} |")

    print("\n| 문항 | 근거 수·정답 유형 | 질문 = 응답 | 핵심 요점 일치: 되묻기 없음 [3회] | 되묻기 [3회] | 모순(핵심): 없음 / 되묻기 | 재라우팅 |\n|---|---|---|---|---|---|---|")
    for i in ids:
        n = len(v(B[0], i))
        qa = "; ".join(f"{q['id']}={log[i]['answers'][q['id']]}" for q in log[i]["questions"])
        rr = log[i].get("rerouted")
        print(f"| {i} | {Q[i]['근거 수']}개·{Q[i]['정답 결론 유형']} | {qa} | {' / '.join(str(cnt(t, [i], ('일치',))) for t in B)} (/{n}) | {' / '.join(str(cnt(t, [i], ('일치',))) for t in N)} | "
              f"{sum(cnt(t, [i], ('모순',)) for t in B)} / {sum(cnt(t, [i], ('모순',)) for t in N)} | {(','.join(rr['before']) + ' → ' + ','.join(rr['after'])) if rr else '-'} |")

    by = defaultdict(list)
    for i in ids:
        for q, r in zip(log[i]["questions"], log[i]["responder"]):
            by[q["id"]].append((i, q, r))
    print("\n| 질문 id | 사실 | 나간 횟수 | 모르겠어요 | 응답기 '이미 있던 사실' 표시 | 그 문항들의 핵심 요점 일치: 없음 평균 → 되묻기 평균 (/합) | 모순 합(3회): 없음 → 되묻기 |\n|---|---|---|---|---|---|---|")
    for k in sorted(by):
        L = by[k]
        qi = sorted({i for i, _, _ in L})
        m = lambda T, w: sum(cnt(t, qi, w) for t in T)
        print(f"| {k} | {L[0][1]['fact']} | {len(L)} | {sum(r['label'] == UNKNOWN for _, _, r in L)} | {sum(r['already_stated'] for _, _, r in L)} | "
              f"{m(B, ('일치',)) / len(B):.1f} → {m(N, ('일치',)) / len(N):.1f} (/{sum(len(v(B[0], i)) for i in qi)}) | {m(B, ('모순',))} → {m(N, ('모순',))} |")
    inst = [x for L in by.values() for x in L]
    print(f"질문 합계 {len(inst)}, 모르겠어요 {sum(r['label'] == UNKNOWN for _, _, r in inst)}, 형식 오류 {sum(r['format_error'] for _, _, r in inst)}, 응답기 '이미 있던 사실' 표시 {sum(r['already_stated'] for _, _, r in inst)}")

    print("\n모순으로 판정된 핵심 요점")
    for label, T in (("되묻기 없음", B), ("되묻기", N)):
        for t in T:
            for i in ids:
                for p in P[i]:
                    if p["상태"] == "채점" and p["중요도"] == "핵심" and G[t][i]["final"]["points"][p["point_id"]]["verdict"] == "모순":
                        x = G[t][i]["final"]["points"][p["point_id"]]
                        print(f"  [{label} · {t}] {p['point_id']} 요점: {p['요점 문장'][:90]}\n    답변 문장: {x['evidence'][:160]}")

    tt = [r.get("ttft_after_answer", 0) for t in N for r in map(json.loads, (OUT / f"clarify_log_{t}.jsonl").open(encoding="utf-8")) if r["questions"]]
    if tt:
        tt.sort()
        print(f"\n응답 후 첫 글자까지(되묻기 {len(tt)}회 생성): 중앙값 {tt[len(tt) // 2]:.1f}초, 5초 이내 {sum(x <= 5 for x in tt)}/{len(tt)}")

    if a.sheet:
        p1 = ROOT / "data" / "v2" / "clarify_responder_review_v17.csv"
        if p1.exists():
            print("\n[시트] 이미 있어 덮어쓰지 않음")
            return 0
        with p1.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["번호", "qid", "원 질문", "기준 답", "질문 id", "확인 질문", "선택지", "응답기가 고른 라벨", "응답기 근거 구절", "응답기 표시: 원 질문에 이미 있던 사실",
                        "저자 판정: 라벨이 맞는가(맞음/틀림/모르겠어요가 맞음)", "저자 판정: 원 질문에 이미 있던 사실인가(y/n)", "메모"])
            k = 0
            for i in ids:
                r0 = R[N[0]][i]
                for q, r in zip(log[i]["questions"], log[i]["responder"]):
                    k += 1
                    w.writerow([k, i, f"{r0.get('background', '')}\n{r0['question']}".strip(), r0.get("answer", ""), q["id"], q["question"], " / ".join(q["choices"]),
                                r["label"], r["basis"], "y" if r["already_stated"] else "", "", "", ""])
        print(f"\n[시트] {p1.relative_to(ROOT)} ({k}행)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
