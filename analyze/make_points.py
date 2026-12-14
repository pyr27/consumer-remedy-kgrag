#!/usr/bin/env python3
"""채점기 v3 요점표 초안 (docs/grader_v3.md 1절). 소비자원 기준 답을 요점 4~6개로 분해한다.

    python analyze/make_points.py --set dev        # data/v2/questions_faq.jsonl → points_dev.csv, points_q_dev.csv
    python analyze/make_points.py --set heldout

- 초안 모델: Claude Opus 5.5(생성 모델 Sonnet 5.5·gpt-4o-mini, 판정 A gpt-4o와 다름). AI 초안이며 저자 검수 뒤 고정한다.
- '기준 답의 해당 원문'은 기준 답의 부분 문자열(공백 무시)이어야 한다. 아니면 그 문항을 다시 받고(최대 2회), 그래도 어긋난 행은 버린다.
- 최종 세트는 만들지 않는다(봉인). 요점표는 평가 전용 — 말뭉치·사전·프롬프트 예시에 넣지 않는다.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V2 = ROOT / "data" / "v2"
RAW = ROOT / "results" / "v2"
SETS = {"dev": "questions_faq.jsonl", "heldout": "questions_heldout.jsonl", "final": "questions_final.jsonl", "cases": "questions_cases.jsonl"}  # final: 12-04 봉인 해제(저자 승인) 뒤에만
MODEL = os.getenv("POINTS_MODEL", "claude-opus-5-5")
MAXP = {"kca_1177": 9}  # 요점 상한 예외(저자 결정 11-29: 6개 상한 때문에 빠진 내용을 넣음). 기본 6
TYPES = ("결론", "조건", "수치·기한", "근거", "조치")
IMPORTANCE = ("핵심", "부수")
ANSWER_TYPES = ("확정", "조건부", "보류")
VERSION = "points-v1"

PROMPT = """소비자 상담 기준 답(한국소비자원 공식 답변)을 채점용 '요점'으로 분해합니다.

규칙
- 요점은 4~6개. 한 요점은 한 가지 사실만 담은 한 문장입니다. 기준 답이 짧아 4개가 안 되면 억지로 늘리지 말고 있는 만큼만 쓰고 문항의 suspect를 Y로 하십시오.
- **기준 답에 없는 내용을 요점으로 만들지 마십시오.** 요점마다 quote에 기준 답에서 그 요점이 나온 부분을 글자 그대로(한 글자도 바꾸지 말고, 중간 생략 없이) 옮기십시오.
- type: 결론(질문에 대한 최종 판단) / 조건(결론이 성립하거나 달라지는 조건·예외) / 수치·기한(금액·비율·기간·횟수) / 근거(어느 법·기준에 따른 것인지) / 조치(소비자가 할 일·절차)
- importance: 핵심 = 빠지면 답이 틀리거나 소비자가 잘못 행동하게 되는 것(결론, 결론을 좌우하는 조건·수치). 부수 = 있으면 좋은 보충.
- value: type이 수치·기한일 때만 그 값을 짧게(예: "7일", "3영업일", "10%", "30만원"). 한 요점에 값이 둘이면 ";"로 구분. 그 밖에는 "".
- unit_ids: [정답 근거 조항] 가운데 이 요점을 직접 받치는 조항 ID. 없으면 [].
- suspect: 애매하면 "Y"와 reason(중요도 판단이 갈릴 수 있음, 원문이 두 요점에 걸침, 기준 답 표현이 모호함 등). 아니면 "N".
- 문항 단위 answer_type: 기준 답의 결론이 확정(단정) / 조건부(조건에 따라 결론이 갈림) / 보류(판단을 내리지 않음) 중 무엇인지. 조건부면 conditions에 그 조건들을 짧게 나열.

출력 예시(가상의 문항·가상의 답이며 형식만 참고):
{{"answer_type": "조건부", "conditions": ["개봉하지 않은 경우"], "suspect": "N", "reason": "",
  "points": [
    {{"type": "결론", "importance": "핵심", "sentence": "구독을 중도에 해지할 수 있다.", "value": "", "unit_ids": [], "quote": "이용 기간 중에는 언제든지 해지가 가능합니다", "suspect": "N", "reason": ""}},
    {{"type": "수치·기한", "importance": "핵심", "sentence": "사업자는 해지일부터 5영업일 안에 남은 이용료를 돌려줘야 한다.", "value": "5영업일", "unit_ids": [], "quote": "해지일부터 5영업일 이내에 잔여 이용료를 환급하여야 합니다", "suspect": "N", "reason": ""}}
  ]}}

[질문]
{question}

[기준 답]
{answer}

[정답 근거 조항]
{contexts}

JSON 하나만 출력하십시오."""


def norm(t: str) -> str:
    return re.sub(r"\s+", "", t)


def load_units(set_name: str = "") -> dict[str, str]:
    # cases(12-05 새 세트)의 정답 근거는 v2 말뭉치 ID(stdr-…)라 v2 말뭉치에서 글을 읽는다. 그 밖의 세트는 그대로(v1)
    corpus = json.loads((ROOT / "data" / ("legal_corpus_v2.json" if set_name == "cases" else "legal_corpus.json")).read_text(encoding="utf-8"))
    return {u["unit_id"]: u.get("text", "") for d in corpus["documents"] for u in d.get("units", [])}


def call(client, prompt: str) -> dict:
    r = client.messages.create(model=MODEL, max_tokens=8000, output_config={"effort": "high"},
                               messages=[{"role": "user", "content": prompt}])
    text = "".join(b.text for b in r.content if b.type == "text")
    m = re.search(r"\{.*\}", text, re.S)
    return {"data": json.loads(m.group(0)) if m else {}, "usage": [r.usage.input_tokens, r.usage.output_tokens]}


def validate(data: dict, q: dict) -> list[str]:
    """문제 목록(비면 통과). 점검: 형식·열거값·원문 부분 문자열·근거 ID가 정답 근거 안."""
    errs = []
    ans = norm(q["answer"])
    if data.get("answer_type") not in ANSWER_TYPES:
        errs.append(f"answer_type은 {ANSWER_TYPES} 중 하나")
    pts = data.get("points") or []
    mx = MAXP.get(q["id"], 6)
    if not 1 <= len(pts) <= mx:
        errs.append(f"요점은 4~{mx}개(짧으면 그보다 적게), {mx}개 초과 금지")
    for i, p in enumerate(pts, 1):
        if p.get("type") not in TYPES:
            errs.append(f"요점 {i}: type은 {TYPES} 중 하나")
        if p.get("importance") not in IMPORTANCE:
            errs.append(f"요점 {i}: importance는 핵심/부수")
        if not norm(p.get("quote", "")) or norm(p.get("quote", "")) not in ans:
            errs.append(f"요점 {i}: quote가 기준 답에 글자 그대로 있지 않음 → 기준 답에서 그대로 복사: {p.get('quote', '')[:60]}")
        bad = [u for u in p.get("unit_ids") or [] if u not in q["contexts"]]
        if bad:
            errs.append(f"요점 {i}: unit_ids는 정답 근거 조항 안에서만 {bad}")
    return errs


def draft(client, q: dict, units: dict[str, str]) -> dict:
    ctx = "\n".join(f"[{u}] {units.get(u, '')[:500]}" for u in q["contexts"]) or "(없음)"
    question = f"{q.get('background', '')}\n{q['question']}".strip()
    base = PROMPT.format(question=question, answer=q["answer"], contexts=ctx)
    if q["id"] in MAXP:
        base = base.replace("요점은 4~6개.", f"요점은 4~{MAXP[q['id']]}개(이 문항은 기준 답에 독립된 내용이 많아 상한을 늘림. 기준 답의 독립된 내용을 빠뜨리지 마십시오).")
    prompt, tries, usage = base, 0, [0, 0]
    while True:
        got = call(client, prompt)
        usage = [usage[0] + got["usage"][0], usage[1] + got["usage"][1]]
        errs = validate(got["data"], q)
        if not errs or tries >= 2:
            return {"id": q["id"], "data": got["data"], "errors": errs, "retries": tries, "usage": usage}
        tries += 1
        prompt = base + "\n\n[직전 출력의 문제 — 고쳐서 전체 JSON을 다시 출력]\n" + "\n".join(f"- {e}" for e in errs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=list(SETS))
    ap.add_argument("--ids", default="")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--redo", default="", help="쉼표로 문항 id: 저장된 초안을 무시하고 다시 받음")
    args = ap.parse_args()
    import anthropic
    qs = [json.loads(l) for l in (V2 / SETS[args.set]).open(encoding="utf-8") if l.strip()]
    if args.ids:
        qs = [q for q in qs if q["id"] in set(args.ids.split(","))]
    units = load_units(args.set)
    raw_path = RAW / f"points_raw_{args.set}.jsonl"
    done = {}
    if raw_path.exists():
        for l in raw_path.open(encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r.get("version") == VERSION and r.get("model") == MODEL:
                    done[r["id"]] = r
    for i in filter(None, args.redo.split(",")):
        done.pop(i, None)
    todo = [q for q in qs if q["id"] not in done]
    client = anthropic.Anthropic()
    if todo:
        with ThreadPoolExecutor(args.workers) as ex:
            for r in ex.map(lambda q: draft(client, q, units), todo):
                r.update(version=VERSION, model=MODEL)
                done[r["id"]] = r
                with raw_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                print(f"  {r['id']} 요점 {len(r['data'].get('points') or [])} 재시도 {r['retries']} 남은 문제 {len(r['errors'])}")

    prow, qrow, dropped = [], [], 0
    for q in qs:
        r = done[q["id"]]
        d, ans = r["data"], norm(q["answer"])
        kept = []
        for p in d.get("points") or []:
            if norm(p.get("quote", "")) and norm(p.get("quote", "")) in ans and p.get("type") in TYPES and p.get("importance") in IMPORTANCE:
                kept.append(p)
            else:
                dropped += 1
        auto = []
        if len(kept) < 4:
            auto.append(f"요점 {len(kept)}개(4개 미만)")
        if not any(p["type"] == "결론" and p["importance"] == "핵심" for p in kept):
            auto.append("핵심 결론 요점 없음")
        for n, p in enumerate(kept, 1):
            prow.append({"qid": q["id"], "point_id": f"{q['id']}-p{n}", "유형": p["type"], "중요도": p["importance"],
                         "요점 문장": p.get("sentence", ""), "수치": p.get("value", "") if p["type"] == "수치·기한" else "",
                         "근거 unit_id": " ".join(u for u in p.get("unit_ids") or [] if u in q["contexts"]),
                         "기준 답의 해당 원문": p["quote"], "ai_의심": "Y" if str(p.get("suspect", "N")).upper().startswith("Y") else "N",
                         "ai_의심 사유": p.get("reason", ""), "저자 판정": "", "저자 수정": ""})
        sus = str(d.get("suspect", "N")).upper().startswith("Y") or bool(auto)
        qrow.append({"qid": q["id"], "근거 수": len(q["contexts"]), "정답 결론 유형": d.get("answer_type", ""),
                     "조건 목록": "; ".join(d.get("conditions") or []) if d.get("answer_type") == "조건부" else "",
                     "요점 수": len(kept), "핵심 수": sum(p["importance"] == "핵심" for p in kept),
                     "ai_의심": "Y" if sus else "N", "ai_의심 사유": "; ".join(x for x in [d.get("reason", "")] + auto if x),
                     "질문": f"{q.get('background', '')} {q['question']}".strip(), "기준 답": q["answer"],
                     "저자 판정": "", "저자 수정(결론 유형)": "", "저자 수정(조건 목록)": ""})
    for name, rows in ((f"points_{args.set}.csv", prow), (f"points_q_{args.set}.csv", qrow)):
        with (V2 / name).open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    from collections import Counter
    tin = sum(done[q["id"]]["usage"][0] for q in qs)
    tout = sum(done[q["id"]]["usage"][1] for q in qs)
    print(f"\n[{args.set}] 문항 {len(qs)}, 요점 {len(prow)} (문항당 {len(prow) / len(qs):.1f}), 버린 행 {dropped}, "
          f"재시도한 문항 {sum(done[q['id']]['retries'] > 0 for q in qs)}")
    print("  유형:", dict(Counter(r["유형"] for r in prow)), " 중요도:", dict(Counter(r["중요도"] for r in prow)))
    print("  정답 결론 유형:", dict(Counter(r["정답 결론 유형"] for r in qrow)),
          f" 요점 수 분포: {dict(sorted(Counter(r['요점 수'] for r in qrow).items()))}")
    print(f"  ai_의심 요점 {sum(r['ai_의심'] == 'Y' for r in prow)}, ai_의심 문항 {sum(r['ai_의심'] == 'Y' for r in qrow)}")
    print(f"  토큰 입력 {tin:,} 출력 {tout:,} ({MODEL})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
