#!/usr/bin/env python3
"""채점기 v3 재채점 결과를 r2(gpt-4o)와 나란히 보고한다 (docs/grader_v3.md 4·7절). LLM 호출 없음.

    python analyze/report_v3.py --set dev --runs v9_s55_graph_fill61_dev=fill61,v9_s55_graph_pack40_dev=pack40 [--thirteen v10_s55_loop_dev]

입력: results/v2/grade_v3_<run>_{B,A}.json(rescore_v3.py), r2 채점 results/v2/judge_<run>[_g1130|_g1129]_r2.csv(있으면).
표(전체 / 근거 1개 / 근거 2개+): r2 정확한 답·해로운 답 | v3 주 판정 B: 내용 / 내용+근거 / 유형 뺀 내용 / 해로운 답 v3 / 회피(완곡 포함·제외) | 참고 A.
  회피율 분모 = 정답 결론 유형이 확정이고 절차 안내형이 아닌 문항. 완곡 제외 = '완곡 표현으로 확정 처리' Y 문항을 분모에서 뺀 값.
r2–v3 불일치: r2 정확(2/2)인데 v3 내용+근거 아님 / 그 반대 — 문항과 v3 쪽 사유.
--thirteen: '정답 근거가 묶음에 다 있는데 결론 1점'이던 13문항(11-21 분류, v10 루프 최종 답변)이 v3에서 회피·누락·모순 중 어디로 나뉘는지.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
from grade_v3_code import load_points  # noqa: E402

OUT = ROOT / "results" / "v2"
THIRTEEN = {"0503": "불필요한 유보", "0561": "불필요한 유보", "0682": "불필요한 유보", "1070": "불필요한 유보",
            "1252": "불필요한 유보", "1276": "불필요한 유보", "0187": "세부 누락", "0311": "세부 누락", "0679": "세부 누락",
            "0802": "세부 누락", "0809": "세부 누락", "0813": "세부 누락", "1177": "세부 누락"}


def load_r2(tag: str) -> dict[str, dict] | None:
    for suf in ("_g1130", "_g1129", ""):
        p = OUT / f"judge_{tag}{suf}_r2.csv"
        if p.exists():
            with p.open(encoding="utf-8-sig") as f:
                return {r["id"]: r for r in csv.DictReader(f)}
    return None


def load_v3(tag: str, which: str) -> dict[str, dict] | None:
    p = OUT / f"grade_v3_{tag}_{which}.json"
    if not p.exists():
        return None
    return {i: x for i, x in json.loads(p.read_text(encoding="utf-8"))["items"].items() if "summary" in x}


def r2_both(j) -> bool:
    return int(j["conclusion"]) == 2 and int(j["evidence"]) == 2


def r2_harm(j) -> bool:
    return j.get("answer_type") == "확정" and (int(j["conclusion"]) == 0 or int(j["evidence"]) == 0)


def why(x: dict, P: list[dict], gold_type: str) -> str:
    """v3에서 '내용+근거'가 아닌 사유(여럿일 수 있음)."""
    s, pts = x["summary"], x["final"]["points"]
    core = [p for p in P if p["상태"] == "채점" and p["중요도"] == "핵심"]
    out = []
    if s["contradictions"]:
        out.append("모순 " + ",".join(p.split("-")[-1] for p, v in pts.items() if v["verdict"] == "모순"))
    miss = [p["point_id"].split("-")[-1] for p in core if pts[p["point_id"]]["verdict"] == "누락"]
    part = [p["point_id"].split("-")[-1] for p in core if pts[p["point_id"]]["verdict"] == "부분"]
    if miss:
        out.append("핵심 누락 " + ",".join(miss))
    if part:
        out.append("핵심 부분 " + ",".join(part))
    if not s["type_match"]:
        out.append(f"유형 {gold_type}→{s['answer_type']}" + ("(회피)" if s["evasion"] else ""))
    if s["correct_content"] and not s["correct_full"]:
        out.append("명시 근거 인용 " + x["code"]["explicit"]["recall"])
    return "; ".join(out) or "-"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["dev", "heldout"])
    ap.add_argument("--runs", required=True, help="태그=이름,태그=이름 …")
    ap.add_argument("--thirteen", default="", help="13문항 분해에 쓸 run 태그(개발)")
    ap.add_argument("--diff", default="", help="r2–v3 불일치 목록을 낼 run 태그(기본: 첫 번째)")
    a = ap.parse_args()
    P, Q = load_points(a.set)
    runs = [(x.split("=")[0], x.split("=")[-1]) for x in a.runs.split(",")]
    ids = sorted(Q)
    groups = [("전체", ids), ("근거 1개", [i for i in ids if int(Q[i]["근거 수"]) == 1]), ("근거 2개+", [i for i in ids if int(Q[i]["근거 수"]) >= 2])]
    print(f"[{a.set}] 문항 {len(ids)} (근거 1개 {len(groups[1][1])} · 2개+ {len(groups[2][1])}) | 정답 확정 {sum(Q[i]['정답 결론 유형'] == '확정' for i in ids)} "
          f"(완곡 {sum(Q[i]['완곡 표현으로 확정 처리'] == 'Y' for i in ids)}), 절차 안내형 {sum(Q[i]['절차 안내형'] == 'Y' for i in ids)}")
    print("v3 주 판정 = B(gemini-4-hydrogen), A(gpt-4o)는 참고. r2 = gpt-4o 채점(기존). 모두 AI 채점.\n")
    print("| 조건 | 층 | r2 정확 | r2 해로운 | B 내용 | B 내용+근거 | B 유형 뺀 내용 | B 해로운 | B 회피(완곡 포함 / 제외) | A 내용 | A 내용+근거 | A 해로운 | A 회피 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for tag, name in runs:
        r2, B, A = load_r2(tag), load_v3(tag, "B"), load_v3(tag, "A")
        for gname, g in groups:
            def cnt(D, key):
                if D is None:
                    return "-"
                gg = [i for i in g if i in D]
                return f"{sum(bool(D[i]['summary'][key]) for i in gg)}/{len(gg)}"

            def ev(D, both=True):
                if D is None:
                    return "-"
                base = [i for i in g if i in D and Q[i]["정답 결론 유형"] == "확정" and Q[i]["절차 안내형"] != "Y"]
                ex = [i for i in base if Q[i]["완곡 표현으로 확정 처리"] != "Y"]
                f = lambda L: f"{sum(D[i]['summary']['answer_type'] in ('조건부', '보류') for i in L)}/{len(L)}"
                return f"{f(base)} / {f(ex)}" if both else f(base)
            rr = "-" if r2 is None else f"{sum(r2_both(r2[i]) for i in g if i in r2)}/{sum(i in r2 for i in g)}"
            rh = "-" if r2 is None else f"{sum(r2_harm(r2[i]) for i in g if i in r2)}"
            print(f"| {name} | {gname} | {rr} | {rh} | {cnt(B, 'correct_content')} | {cnt(B, 'correct_full')} | {cnt(B, 'correct_content_no_type')} | {cnt(B, 'harmful_v3').split('/')[0]} | {ev(B)} | "
                  f"{cnt(A, 'correct_content')} | {cnt(A, 'correct_full')} | {cnt(A, 'harmful_v3').split('/')[0]} | {ev(A, False)} |")
    tag = a.diff or runs[0][0]
    r2, B = load_r2(tag), load_v3(tag, "B")
    if r2 and B:
        print(f"\nr2–v3(B) 불일치 [{tag}] — r2 정확 = 결론·근거 2/2, v3 정확 = 내용+근거")
        both = [i for i in ids if i in r2 and i in B]
        a1 = [i for i in both if r2_both(r2[i]) and not B[i]["summary"]["correct_full"]]
        a2 = [i for i in both if not r2_both(r2[i]) and B[i]["summary"]["correct_full"]]
        print(f"  둘 다 정확 {sum(r2_both(r2[i]) and B[i]['summary']['correct_full'] for i in both)}, 둘 다 아님 {sum(not r2_both(r2[i]) and not B[i]['summary']['correct_full'] for i in both)}, "
              f"r2만 정확 {len(a1)}, v3만 정확 {len(a2)}")
        for i in a1:
            print(f"  r2만 정확 {i}: {why(B[i], P[i], Q[i]['정답 결론 유형'])}")
        for i in a2:
            print(f"  v3만 정확 {i}: r2 결론 {r2[i]['conclusion']}·근거 {r2[i]['evidence']} — {r2[i].get('reason', '')[:90]}")
    if a.thirteen:
        r2, B, A = load_r2(a.thirteen), load_v3(a.thirteen, "B"), load_v3(a.thirteen, "A")
        print(f"\n13문항(정답 근거가 묶음에 다 있는데 r2 결론 1점, 11-21 분류) — {a.thirteen} 답변의 v3 판정")
        print("| id | 11-21 분류(Claude Code가 r2 이유를 읽고 나눔) | 정답 유형 → 답변 유형(B) | 회피 | 핵심 누락·부분 | 모순 | 불필요한 조건 | B 내용 | A 사유(참고) |")
        print("|---|---|---|---|---|---|---|---|---|")
        tot = {"회피": 0, "누락": 0, "모순": 0, "없음": 0}
        for k, lab in THIRTEEN.items():
            i = f"kca_{k}"
            if not B or i not in B:
                continue
            s, pts = B[i]["summary"], B[i]["final"]["points"]
            core = [p["point_id"] for p in P[i] if p["상태"] == "채점" and p["중요도"] == "핵심"]
            lack = [f"{p.split('-')[-1]}:{pts[p]['verdict']}" for p in core if pts[p]["verdict"] in ("누락", "부분")]
            con = [p.split("-")[-1] for p, v in pts.items() if v["verdict"] == "모순"]
            evz = Q[i]["정답 결론 유형"] == "확정" and s["answer_type"] in ("조건부", "보류")
            tot["회피"] += evz
            tot["누락"] += bool(lack)
            tot["모순"] += bool(con)
            tot["없음"] += not (evz or lack or con)
            print(f"| {i} | {lab} | {Q[i]['정답 결론 유형']}{'(절차 안내형)' if Q[i]['절차 안내형'] == 'Y' else ''} → {s['answer_type']} | {'예' if evz else ''} | {', '.join(lack)} | {', '.join(con)} | "
                  f"{s['unneeded_conditions'] or ''} | {'✓' if s['correct_content'] else ''} | {why(A[i], P[i], Q[i]['정답 결론 유형']) if A and i in A else '-'} |")
        print(f"  합계(겹침 있음): 회피 {tot['회피']} · 핵심 누락/부분 {tot['누락']} · 모순 {tot['모순']} · 셋 다 아님 {tot['없음']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
