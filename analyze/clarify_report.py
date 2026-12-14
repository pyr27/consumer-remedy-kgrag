#!/usr/bin/env python3
"""되묻기 측정 보고 (12-03). LLM 호출 없음.

    python analyze/clarify_report.py --base v15_s55_p1b_s3_dev --new v16_clarify_haiku_dev [--sheets]

표: 전체 / 질문이 나간 문항만(전후, 좋아진·나빠진 문항) / 질문 id별(나간 횟수, "모르겠어요" 비율, 그 문항들의 핵심 요점 일치 전후) /
    업종 질문(고른 업종, 재검색으로 필요 근거가 새로 든 문항) / 질문 수·시간.
--sheets: 저자 검수 시트 두 개를 만든다(이미 있으면 덮어쓰지 않는다).
    data/v2/clarify_responder_review.csv   응답기가 고른 라벨 전수(질문 단위) — 맞는지, 원 질문에 이미 있던 사실인지
    data/v2/clarify_c12_review.csv         업종 질문이 나간 문항 — 후보 가운데 질문의 표현과 맞는 품목이 하나뿐인지
판정은 판정 B(v3p3)의 AI 채점, 응답은 평가용 응답기(gpt-4o)가 기준 답을 보고 고른 것이다.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
from grade_v3_code import load_points  # noqa: E402

OUT = ROOT / "results" / "v2"
V2 = ROOT / "data" / "v2"
UNKNOWN = "모르겠어요"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--suffix", default="_v3p3")
    ap.add_argument("--sheets", action="store_true")
    a = ap.parse_args()
    P, Q = load_points("dev")
    R = {t: {r["id"]: r for r in json.loads((OUT / f"run_{t}.json").read_text(encoding="utf-8"))} for t in (a.base, a.new)}
    G = {t: json.loads((OUT / f"grade_v3_{t}_B{a.suffix}.json").read_text(encoding="utf-8"))["items"] for t in (a.base, a.new)}
    log = {r["qid"]: r for r in map(json.loads, (OUT / f"clarify_log_{a.new}.jsonl").open(encoding="utf-8"))}
    ids = sorted(Q)
    asked = [i for i in ids if log[i]["questions"]]

    def v(t, i, imp="핵심"):
        return [G[t][i]["final"]["points"][p["point_id"]]["verdict"] for p in P[i] if p["상태"] == "채점" and p["중요도"] == imp]

    def table(name, g):
        print(f"\n| {name} ({len(g)}문항) | 되묻기 없음 | 되묻기 |\n|---|---|---|")
        for sub, gg in (("", g), (" · 근거 1개", [i for i in g if int(Q[i]["근거 수"]) == 1]), (" · 근거 2개+", [i for i in g if int(Q[i]["근거 수"]) >= 2])):
            n = sum(len(v(a.base, i)) for i in gg)
            row = lambda label, f: print(f"| {label}{sub} | {f(a.base)} | {f(a.new)} |")
            row(f"핵심 요점 일치(/{n})", lambda t: sum(x == "일치" for i in gg for x in v(t, i)))
            row("핵심 요점 일치+부분", lambda t: sum(x in ("일치", "부분") for i in gg for x in v(t, i)))
            row("핵심 요점 모순", lambda t: sum(x == "모순" for i in gg for x in v(t, i)))
            row(f"유형을 뺀 내용(/{len(gg)})", lambda t: sum(bool(G[t][i]["summary"]["correct_content_no_type"]) for i in gg))
            row("유형을 뺀 내용+근거", lambda t: sum(bool(G[t][i]["summary"]["correct_full_no_type"]) for i in gg))
            if not sub:
                row("명시 근거 전부 인용", lambda t: sum(bool(G[t][i]["code"]["explicit"]["all_cited"]) for i in gg))
                row("묶음 밖 인용 문항", lambda t: sum(bool(G[t][i]["code"]["outside_pack"]) for i in gg))
                row("모순(전체 요점)", lambda t: sum(x == "모순" for i in gg for imp in ("핵심", "부수") for x in v(t, i, imp)))
                row("답변 길이 중앙값(자)", lambda t: int(statistics.median(len(R[t][i]["model_answer"]) for i in gg)) if gg else 0)

    print(f"[dev] 되묻기 없음 {a.base} 대 되묻기 {a.new} — 판정 B v3p3(AI 채점), 응답기 gpt-4o(기준 답을 봄), 각 1회")
    copied = [i for i in ids if R[a.new][i].get("copied_from")]
    print(f"질문이 나간 문항 {len(asked)} / 42, 답변을 복사한 문항 {len(copied)}(질문 0개 — 입력이 같아 다시 생성하지 않음)")
    table("전체", ids)
    table("질문이 나간 문항만", asked)

    print("\n모순으로 판정된 핵심 요점(되묻기)")
    for i in ids:
        for p in P[i]:
            if p["상태"] == "채점" and p["중요도"] == "핵심" and G[a.new][i]["final"]["points"][p["point_id"]]["verdict"] == "모순":
                x = G[a.new][i]["final"]["points"][p["point_id"]]
                print(f"  {p['point_id']} (되묻기 없음: {G[a.base][i]['final']['points'][p['point_id']]['verdict']}) 요점: {p['요점 문장']}\n    답변 문장: {x['evidence']}\n    B 이유: {x['reason']}")

    print("\n문항별 변화(질문이 나간 문항, 핵심 요점 일치 수 전 → 후)")
    better, worse, same = [], [], []
    for i in asked:
        b, n = sum(x == "일치" for x in v(a.base, i)), sum(x == "일치" for x in v(a.new, i))
        ch = [f"{p['point_id'].split('-')[-1]}({p['유형']}) {vb}→{vn}" for p, vb, vn in zip([p for p in P[i] if p["상태"] == "채점" and p["중요도"] == "핵심"], v(a.base, i), v(a.new, i)) if vb != vn]
        qa = "; ".join(f"{q['id']}={log[i]['answers'][q['id']]}" for q in log[i]["questions"])
        line = f"  {i} (근거 {Q[i]['근거 수']}개, 정답 {Q[i]['정답 결론 유형']}) {b} → {n} / {len(v(a.base, i))} | {qa}" + (f" | {'; '.join(ch)}" if ch else "") \
            + (" | 재라우팅 " + "→".join(",".join(x) for x in (log[i]["rerouted"]["before"], log[i]["rerouted"]["after"])) + (f" 업종 {log[i]['rerouted']['item']}" if log[i]["rerouted"].get("item") else "") if log[i].get("rerouted") else "")
        (better if n > b else worse if n < b else same).append(line)
    for name, L in (("좋아진", better), ("나빠진", worse), ("같은", same)):
        print(f"{name} 문항 {len(L)}")
        print("\n".join(L))

    print("\n| 질문 id | 사실 | 나간 횟수 | 모르겠어요 | 응답기 '이미 있던 사실' 표시 | 그 문항들의 핵심 요점 일치 전 → 후 | 모순 전 → 후 |\n|---|---|---|---|---|---|---|")
    by = defaultdict(list)
    for i in asked:
        for q, r in zip(log[i]["questions"], log[i]["responder"]):
            by[q["id"]].append((i, q, r))
    for k in sorted(by):
        L = by[k]
        qi = sorted({i for i, _, _ in L})
        f = lambda t, w: sum(x == w for i in qi for x in v(t, i))
        print(f"| {k} | {L[0][1]['fact']} | {len(L)} | {sum(r['label'] == UNKNOWN for _, _, r in L)} | {sum(r['already_stated'] for _, _, r in L)} | "
              f"{f(a.base, '일치')} → {f(a.new, '일치')} / {sum(len(v(a.base, i)) for i in qi)} | {f(a.base, '모순')} → {f(a.new, '모순')} |")
    n_inst = sum(len(L) for L in by.values())
    print(f"질문 합계 {n_inst}, 모르겠어요 {sum(r['label'] == UNKNOWN for L in by.values() for _, _, r in L)} ({sum(r['label'] == UNKNOWN for L in by.values() for _, _, r in L) / max(1, n_inst):.0%}), "
          f"형식 오류 {sum(r['format_error'] for L in by.values() for _, _, r in L)}, 응답기 '이미 있던 사실' 표시 {sum(r['already_stated'] for L in by.values() for _, _, r in L)}(업종 질문 제외 "
          f"{sum(r['already_stated'] for k, L in by.items() for _, q, r in L if q['kind'] != 'items')})")

    nq = [len(log[i]["questions"]) for i in ids]
    conf = [i for i in ids if Q[i]["정답 결론 유형"] == "확정"]
    print(f"\n질문 수 분포 {dict(sorted(Counter(nq).items()))} · 평균 {sum(nq) / len(nq):.2f} | 정답 확정 {len(conf)}문항 평균 {sum(len(log[i]['questions']) for i in conf) / len(conf):.2f} "
          f"(업종 질문 빼면 {sum(len([q for q in log[i]['questions'] if q['kind'] != 'items']) for i in conf) / len(conf):.2f})")
    dw = Counter(d["why"].split("(")[0] for i in ids for d in log[i]["dropped"])
    print(f"고르기에서 버린 것: {dict(dw)}")

    # 업종 질문과 재검색
    need = {}
    with (V2 / "needed_gold_dev.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            need[r["qid"]] = [t.split("|") for t in r["필요 근거"].split()]
    hit = lambda i, t: [g[0] for g in need[i] if any(u in R[t][i]["provided_units"] for u in g)]
    print("\n| 문항 | 업종 후보 | 응답기가 고른 업종 | 묶음 크기 전 → 후 | 필요 근거 재현 전 → 후 | 새로 든 필요 근거 |\n|---|---|---|---|---|---|")
    for i in asked:
        q = next((q for q in log[i]["questions"] if q["kind"] == "items"), None)
        if not q:
            continue
        hb, hn = hit(i, a.base), hit(i, a.new)
        print(f"| {i} | {' / '.join(q['choices'][:-2])} | {log[i]['answers'][q['id']]} | {len(R[a.base][i]['provided_units'])} → {len(R[a.new][i]['provided_units'])} | "
              f"{len(hb)} → {len(hn)} / {len(need[i])} | {' '.join(u for u in hn if u not in hb) or '-'} |")
    rr = [i for i in asked if log[i].get("rerouted")]
    print(f"재라우팅·재검색 문항 {len(rr)}: 거래 유형이 바뀐 문항 {[i for i in rr if set(log[i]['rerouted']['before']) != set(log[i]['rerouted']['after'])]}, 업종을 고른 문항 {[i for i in rr if log[i]['rerouted'].get('item')]}")
    tb, tn = (sum(len(hit(i, t)) for i in ids) for t in (a.base, a.new))
    print(f"필요 근거 재현(전체 {sum(len(x) for x in need.values())}): {tb} → {tn}. 거래 유형이 바뀐 문항의 변화: "
          + (", ".join(f"{i} {len(hit(i, a.base))}→{len(hit(i, a.new))}/{len(need[i])}" for i in rr if set(log[i]['rerouted']['before']) != set(log[i]['rerouted']['after'])) or "없음"))

    med = lambda L: f"{statistics.median(L):.1f}" if L else "-"
    print(f"\n시간(초, 중앙값): 확인 질문 표시까지(저장 묶음·저장 라우팅이라 고르기 호출 시간과 같다) {med([log[i]['seconds_to_questions'] for i in ids])} · "
          f"응답 후 재검색 {med([log[i]['timings'].get('apply_retrieve', 0) for i in rr])} · 응답 후 첫 글자까지 {med([log[i]['ttft_after_answer'] for i in asked])} "
          f"(5초 이내 {sum(log[i]['ttft_after_answer'] <= 5 for i in asked)}/{len(asked)}) · 생성 전체 {med([log[i]['timings'].get('generate', 0) for i in asked])}")

    if a.sheets:
        p1, p2 = V2 / "clarify_responder_review.csv", V2 / "clarify_c12_review.csv"
        if p1.exists() or p2.exists():
            print("\n[시트] 이미 있어 덮어쓰지 않음")
            return 0
        with p1.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["번호", "qid", "원 질문", "기준 답", "질문 id", "확인 질문", "선택지", "응답기가 고른 라벨", "응답기 근거 구절", "응답기 표시: 원 질문에 이미 있던 사실",
                        "저자 판정: 라벨이 맞는가(맞음/틀림/모르겠어요가 맞음)", "저자 판정: 원 질문에 이미 있던 사실인가(y/n)", "메모"])
            k = 0
            for i in asked:
                for q, r in zip(log[i]["questions"], log[i]["responder"]):
                    k += 1
                    w.writerow([k, i, f"{R[a.new][i].get('background', '')}\n{R[a.new][i]['question']}".strip(), R[a.new][i].get("answer", ""), q["id"], q["question"],
                                " / ".join(q["choices"]), r["label"], r["basis"], "y" if r["already_stated"] else "", "", "", ""])
        with p2.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["qid", "원 질문", "업종 후보(시스템)", "응답기가 고른 업종", "저자 판정: 후보 가운데 질문의 표현과 맞는 품목이 하나뿐인가(y = 군더더기 / n)", "저자 판정: 맞는 품목(후보에 없으면 '없음')", "메모"])
            for i in asked:
                q = next((q for q in log[i]["questions"] if q["kind"] == "items"), None)
                if q:
                    w.writerow([i, f"{R[a.new][i].get('background', '')}\n{R[a.new][i]['question']}".strip(), " / ".join(q["choices"][:-2]), log[i]["answers"][q["id"]], "", "", ""])
        print(f"\n[시트] {p1.relative_to(ROOT)} ({k}행), {p2.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
