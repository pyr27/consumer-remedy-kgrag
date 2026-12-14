#!/usr/bin/env python3
"""요점표 초안 갱신 (저자 결정 11-29). 요점 문장·원문은 바꾸지 않고 분류만 다시 한다.

    python analyze/reclass_points.py --set dev
    python analyze/reclass_points.py --set heldout

코드로 하는 것: 근거 유형 요점은 전부 '부수'. kca_0172의 '14일이나' 요점은 수치 '14일 이내' + 오기 추정 메모.
모델(Claude Opus 5.5, 문항당 1회)로 하는 것 — 규칙 고정:
  확정   = 질문에 나온 사실만으로 결론이 나는 경우. "볼 여지가 있습니다", "~할 수 있습니다" 같은 완곡 표현도 확정(완곡=Y).
  조건부 = 기준 답이 질문에 없는 사실에 따라 결론이 달라진다고 밝힌 경우.
  단정 + 단서: 단서가 일반 예외 안내면 확정(그 단서는 부수 조건 요점), 단서에 따라 이 질문의 결론이 바뀌면 조건부.
  절차 안내형 = 기준 답이 판단 없이 절차만 안내(결론 유형은 보류, 회피율 분모에서 제외).
  의심 재평가: 위 규칙과 '근거=부수'로 풀린 의심은 N.
출력: points_<set>.csv, points_q_<set>.csv를 갱신(문항 파일에 '완곡 표현으로 확정 처리', '절차 안내형', '분류 사유', '초안 유형(11-28)' 열).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V2 = ROOT / "data" / "v2"
RAW = ROOT / "results" / "v2"
MODEL = "claude-opus-5-5"
VERSION = "reclass-v1"
ATYPES = ("확정", "조건부", "보류")

PROMPT = """소비자 상담 기준 답(한국소비자원 답변)을 채점용 요점으로 나눈 초안이 있습니다. 아래 규칙으로 문항의 '정답 결론 유형'을 다시 분류하고, 요점의 의심 표시를 다시 평가하십시오. 요점 문장은 바꾸지 않습니다.

[결론 유형 규칙]
- 확정: 질문에 나온 사실만으로 결론이 나는 경우. 기준 답이 "~로 볼 여지가 있습니다", "~할 수 있습니다", "~로 추정할 수 있습니다"처럼 완곡하게 썼어도, 조건에 따라 결론이 갈리지 않으면 확정입니다. 이때 euphemism을 "Y"로 합니다(단정형이면 "N").
- 조건부: 기준 답이 **질문에 없는 사실**에 따라 결론이 달라진다고 밝힌 경우. 그 사실들을 conditions에 적습니다. 조건이 질문의 전제와 같으면(질문에 이미 나온 사실) 조건부가 아니라 확정입니다.
- 단정 + 단서: 단서가 일반적인 예외 안내(예: "다만 별도 약정이 있으면 그에 따릅니다")이면 확정이고 그 단서 요점은 부수 조건입니다. 단서에 따라 이 질문의 결론 자체가 바뀌면 조건부입니다.
- 절차 안내형: 기준 답이 질문에 대한 판단 없이 절차·대응 방법만 안내하면 answer_type은 "보류", procedural은 "Y"입니다(그 밖에는 "N").

[요점 규칙]
- '근거' 유형 요점은 중요도가 모두 부수로 고정됩니다(이미 반영됨). 근거 요점의 중요도에 관한 의심은 풀린 것입니다.
- '조건' 유형 요점만 중요도를 다시 정합니다: 일반 예외 안내인 단서는 부수, 이 질문의 결론을 좌우하는 조건은 핵심.
- 의심 재평가: 지금 의심=Y인 요점마다, 위 규칙으로 풀렸으면 "N", 여전히 저자가 봐야 하면 "Y"와 이유(내용이 겹침, 기준 답 표현이 모호함, 근거 조항이 내용과 안 맞음, 수치가 불분명함 등).
- 문항 의심(q_suspect): 위 규칙을 적용해도 분류가 갈릴 수 있으면 "Y"와 이유, 규칙으로 정해지면 "N".

[질문]
{question}

[기준 답]
{answer}

[요점 초안] (id | 유형 | 중요도 | 의심 | 요점 문장 | 의심 사유)
{points}

[초안의 결론 유형] {old_type}  (초안의 문항 의심: {old_sus} {old_reason})

JSON 하나만 출력하십시오:
{{"answer_type": "확정|조건부|보류", "euphemism": "Y|N", "procedural": "Y|N", "conditions": ["..."], "reason": "분류 사유 한두 문장(어느 규칙을 적용했는지)",
  "q_suspect": "Y|N", "q_suspect_reason": "",
  "points": [{{"id": "…-p1", "importance": "핵심|부수", "suspect": "Y|N", "reason": ""}}]}}
points에는 '조건' 유형 요점 전부와, 지금 의심=Y인 요점 전부를 넣으십시오."""


def yn(v) -> str:
    return "Y" if str(v).strip().upper().startswith("Y") else "N"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["dev", "heldout", "final", "cases"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    import anthropic
    client = anthropic.Anthropic()
    ppath, qpath = V2 / f"points_{a.set}.csv", V2 / f"points_q_{a.set}.csv"
    P = list(csv.DictReader(ppath.open(encoding="utf-8-sig")))
    Q = list(csv.DictReader(qpath.open(encoding="utf-8-sig")))
    if "초안 유형(11-28)" in Q[0]:
        sys.exit("이미 갱신된 파일입니다. make_points.py로 초안을 다시 만든 뒤 실행하십시오.")
    n_basis_core = sum(p["유형"] == "근거" and p["중요도"] == "핵심" for p in P)
    for p in P:
        if p["유형"] == "근거":
            p["중요도"] = "부수"
    raw_path = RAW / f"points_reclass_raw_{a.set}.jsonl"
    done = {}
    if raw_path.exists():
        for l in raw_path.open(encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r.get("version") == VERSION:
                    done[r["id"]] = r

    def one(q: dict) -> dict:
        pts = [p for p in P if p["qid"] == q["qid"]]
        table = "\n".join(f"{p['point_id']} | {p['유형']} | {p['중요도']} | {p['ai_의심']} | {p['요점 문장']} | {p['ai_의심 사유']}" for p in pts)
        prompt = PROMPT.format(question=q["질문"], answer=q["기준 답"], points=table, old_type=q["정답 결론 유형"],
                               old_sus=q["ai_의심"], old_reason=q["ai_의심 사유"])
        for _ in range(3):
            r = client.messages.create(model=MODEL, max_tokens=6000, output_config={"effort": "high"},
                                       messages=[{"role": "user", "content": prompt}])
            text = "".join(b.text for b in r.content if b.type == "text")
            m = re.search(r"\{.*\}", text, re.S)
            try:
                d = json.loads(m.group(0))
                if d.get("answer_type") in ATYPES:
                    return {"id": q["qid"], "data": d, "usage": [r.usage.input_tokens, r.usage.output_tokens], "version": VERSION}
            except Exception:
                pass
        return {"id": q["qid"], "data": {}, "usage": [0, 0], "version": VERSION}

    todo = [q for q in Q if q["qid"] not in done or q["qid"] == "kca_1177" and len(done[q["qid"]]["data"].get("points", [])) < 1]
    with ThreadPoolExecutor(a.workers) as ex:
        for r in ex.map(one, todo):
            done[r["id"]] = r
            with raw_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    byid = {p["point_id"]: p for p in P}
    stats = {"type_changed": [], "imp_changed": 0, "sus_cleared": 0, "failed": []}
    outQ = []
    for q in Q:
        d = done[q["qid"]]["data"]
        if not d:
            stats["failed"].append(q["qid"])
            d = {"answer_type": q["정답 결론 유형"], "q_suspect": "Y", "q_suspect_reason": "재분류 실패(자동)"}
        for u in d.get("points") or []:
            p = byid.get(u.get("id"))
            if not p or p["qid"] != q["qid"]:
                continue
            if p["유형"] == "조건" and u.get("importance") in ("핵심", "부수") and u["importance"] != p["중요도"]:
                p["중요도"] = u["importance"]
                stats["imp_changed"] += 1
            if p["ai_의심"] == "Y":
                if yn(u.get("suspect")) == "N":
                    p["ai_의심"], p["ai_의심 사유"] = "N", ""
                    stats["sus_cleared"] += 1
                elif u.get("reason"):
                    p["ai_의심 사유"] = u["reason"]
        for p in P:  # 근거 요점의 의심 가운데 모델이 다루지 않은 것은 그대로 둔다(저자 확인)
            pass
        proc = yn(d.get("procedural"))
        t = "보류" if proc == "Y" else d["answer_type"]
        if t != q["정답 결론 유형"]:
            stats["type_changed"].append((q["qid"], q["정답 결론 유형"], t, q["ai_의심"]))
        pts = [p for p in P if p["qid"] == q["qid"]]
        sus = yn(d.get("q_suspect"))
        reason = d.get("q_suspect_reason", "") if sus == "Y" else ""
        if t != q["정답 결론 유형"] and q["ai_의심"] == "N":  # 초안에서 의심이 아니던 문항의 유형이 바뀌면 저자 확인
            sus, reason = "Y", (reason + " " if reason else "") + f"초안 {q['정답 결론 유형']} → 규칙 적용 {t}(초안에서는 의심 아님)"
        if not any(p["중요도"] == "핵심" for p in pts):
            sus, reason = "Y", (reason + "; " if reason else "") + "핵심 요점 없음"
        outQ.append({"qid": q["qid"], "근거 수": q["근거 수"], "정답 결론 유형": t,
                     "완곡 표현으로 확정 처리": yn(d.get("euphemism")) if t == "확정" else "N", "절차 안내형": proc,
                     "조건 목록": "; ".join(d.get("conditions") or []) if t == "조건부" else "", "분류 사유": d.get("reason", ""),
                     "초안 유형(11-28)": q["정답 결론 유형"], "요점 수": len(pts), "핵심 수": sum(p["중요도"] == "핵심" for p in pts),
                     "ai_의심": sus, "ai_의심 사유": reason, "질문": q["질문"], "기준 답": q["기준 답"],
                     "저자 판정": "", "저자 수정(결론 유형)": "", "저자 수정(조건 목록)": ""})
    for p in P:  # 저자 결정: kca_0172 '14일이나'는 원문 그대로 두고 수치만 '14일 이내'
        if p["qid"] == "kca_0172" and "14일이나" in p["기준 답의 해당 원문"]:
            p["수치"], p["ai_의심"] = "14일 이내", "N"
            p["ai_의심 사유"] = "메모: 기준 답 원문 '14일이나'는 '14일 이내'의 오기로 추정 — 원문은 그대로 두고 수치만 14일 이내로 함(저자 결정 11-29)"
    for path, rows in ((ppath, P), (qpath, outQ)):
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    from collections import Counter
    print(f"[{a.set}] 근거 핵심 → 부수 {n_basis_core}, 조건 요점 중요도 변경 {stats['imp_changed']}, 풀린 요점 의심 {stats['sus_cleared']}, 재분류 실패 {stats['failed']}")
    print("  결론 유형:", dict(Counter(q["정답 결론 유형"] for q in outQ)), "| 완곡 확정", sum(q["완곡 표현으로 확정 처리"] == "Y" for q in outQ),
          "| 절차 안내형", [q["qid"] for q in outQ if q["절차 안내형"] == "Y"])
    print("  유형이 바뀐 문항:", [(i, f"{o}→{n}", "초안의심" if s == "Y" else "초안의심아님") for i, o, n, s in stats["type_changed"]])
    print(f"  의심 요점 {sum(p['ai_의심'] == 'Y' for p in P)}/{len(P)}, 의심 문항 {sum(q['ai_의심'] == 'Y' for q in outQ)}/{len(outQ)}"
          f" | 핵심/부수 {sum(p['중요도'] == '핵심' for p in P)}/{sum(p['중요도'] == '부수' for p in P)}"
          f" | 핵심 수 분포 {dict(sorted(Counter(q['핵심 수'] for q in outQ).items()))}")
    tin = sum(done[q["qid"]]["usage"][0] for q in Q)
    tout = sum(done[q["qid"]]["usage"][1] for q in Q)
    print(f"  토큰 입력 {tin:,} 출력 {tout:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
