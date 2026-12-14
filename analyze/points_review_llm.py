#!/usr/bin/env python3
"""요점표 보조 분류 2종 (저자 결정 11-29, Claude Opus 5.5, 문항당 1회, AI 판정 — 저자 검수 전).

    python analyze/points_review_llm.py euphemism --set dev|heldout   # '완곡 표현으로 확정 처리' 열을 좁은 정의로 다시 채움
    python analyze/points_review_llm.py goldcheck --set dev            # 기준 답이 적용한 기준과 정답 근거 unit의 조건이 어긋나는 문항 목록(고치지 않음)

완곡(좁은 정의) = 결론의 **판단 자체**를 누그러뜨린 표현("볼 여지가 있습니다", "볼 수 있습니다", "추정", "판단됩니다", "보입니다" 등).
"요구할 수 있습니다"·"청약철회를 할 수 있습니다" 같은 권리·방법 안내는 단정(N). 근거 문구는 기준 답의 부분 문자열이어야 한다(코드 검사).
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
SETS = {"dev": "questions_faq.jsonl", "heldout": "questions_heldout.jsonl", "final": "questions_final.jsonl", "cases": "questions_cases.jsonl"}  # final: 12-04 봉인 해제(저자 승인) 뒤에만

EUPH = """소비자 상담 기준 답의 **결론**이 완곡 표현으로 쓰였는지 판정하십시오.

- 완곡(Y): 결론의 판단 자체를 누그러뜨린 표현. 예: "~로 볼 여지가 있습니다", "~로 볼 수 있습니다", "~로 추정할 수 있습니다", "~라고 판단됩니다", "~로 보입니다", "~하기는 어려울 것으로 보입니다".
- 단정(N): 판단을 그대로 말한 것. "~을 요구할 수 있습니다", "청약철회를 할 수 있습니다", "환급받을 수 있습니다"처럼 소비자의 권리·할 수 있는 일을 안내하는 "~할 수 있습니다"는 완곡이 아니라 단정입니다. "~해야 합니다", "~입니다"도 단정입니다.
- 결론 요점(아래)에 해당하는 기준 답의 문장을 보고 판정합니다. 결론이 아닌 부연 문장의 표현은 보지 않습니다.
- phrase에는 판정의 근거가 된 기준 답의 문구를 글자 그대로(10~60자) 옮기십시오.

[질문]
{question}

[기준 답]
{answer}

[결론 요점]
{points}

JSON 하나만: {{"euphemism": "Y|N", "phrase": "기준 답에서 그대로 옮긴 문구", "reason": "한 문장"}}"""

GOLD = """소비자 상담 평가 문항의 '정답 근거 조항'이 기준 답(한국소비자원 답변)이 실제로 적용한 기준과 맞는지 점검합니다. 고치지 말고 어긋남만 찾으십시오.

찾을 것
- 조건 불일치: 기준 답이 적용한 기준의 조건(예: 품질보증기간 이후, 주문제작형 이외, 소비자 귀책)과 정답 근거 조항 원문의 조건이 다름.
- 근거 누락: 기준 답의 결론(특히 질문 사례에 실제로 적용되는 부분)을 받치는 기준·조항이 정답 근거 조항에 없음. 단, 기준 답이 법 이름만 말하고 내용을 인용하지 않은 일반 원칙은 누락으로 보지 않습니다.
- 표기 문제: 조항 원문의 분류 표기(머리말)가 기준 답과 반대이거나 다른데 내용은 같음.
어긋남이 없으면 issues를 []로 하십시오. 확실하지 않으면 넣되 confidence를 "낮음"으로 하십시오.

[질문]
{question}

[기준 답]
{answer}

[정답 근거 조항 원문]
{units}

[요점표의 근거·수치 요점]
{points}

JSON 하나만: {{"issues": [{{"kind": "조건 불일치|근거 누락|표기 문제", "unit_id": "관련 조항 ID 또는 빈칸", "answer_quote": "기준 답의 해당 부분(그대로)", "explain": "무엇이 어긋나는지 한두 문장", "confidence": "높음|보통|낮음"}}]}}"""


def norm(t):
    return re.sub(r"\s+", "", t or "")


def ask(client, prompt):
    for _ in range(3):
        r = client.messages.create(model=MODEL, max_tokens=4000, output_config={"effort": "high"},
                                   messages=[{"role": "user", "content": prompt}])
        m = re.search(r"\{.*\}", "".join(b.text for b in r.content if b.type == "text"), re.S)
        try:
            return json.loads(m.group(0)), [r.usage.input_tokens, r.usage.output_tokens]
        except Exception:
            continue
    return {}, [0, 0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["euphemism", "goldcheck"])
    ap.add_argument("--set", required=True, choices=list(SETS))
    a = ap.parse_args()
    import anthropic
    client = anthropic.Anthropic()
    qs = {json.loads(l)["id"]: json.loads(l) for l in (V2 / SETS[a.set]).open(encoding="utf-8") if l.strip()}
    P = list(csv.DictReader((V2 / f"points_{a.set}.csv").open(encoding="utf-8-sig")))
    qpath = V2 / f"points_q_{a.set}.csv"
    Q = list(csv.DictReader(qpath.open(encoding="utf-8-sig")))
    raw = RAW / f"points_{a.cmd}_raw_{a.set}.jsonl"
    usage = [0, 0]

    if a.cmd == "euphemism":
        def one(q):
            pts = "\n".join(f"- {p['요점 문장']} (원문: {p['기준 답의 해당 원문']})" for p in P if p["qid"] == q["qid"] and p["유형"] == "결론") or "(결론 요점 없음)"
            d, u = ask(client, EUPH.format(question=q["질문"], answer=q["기준 답"], points=pts))
            return q["qid"], d, u
        with ThreadPoolExecutor(6) as ex:
            res = {i: (d, u) for i, d, u in ex.map(one, Q)}
        bad = []
        for q in Q:
            d, u = res[q["qid"]]
            usage = [usage[0] + u[0], usage[1] + u[1]]
            with raw.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"id": q["qid"], "data": d}, ensure_ascii=False) + "\n")
            y = str(d.get("euphemism", "")).upper().startswith("Y")
            phrase = d.get("phrase", "")
            ok = bool(norm(phrase)) and norm(phrase) in norm(q["기준 답"])
            if not ok:
                bad.append(q["qid"])
            q["완곡 판정(결론 문장 기준)"] = "Y" if y else "N"
            q["완곡 표현으로 확정 처리"] = "Y" if y and q["정답 결론 유형"] == "확정" else "N"
            q["완곡 근거 문구"] = phrase + ("" if ok else " [주의: 기준 답에서 그대로 찾지 못함]")
            q["완곡 사유"] = d.get("reason", "")
        cols = list(Q[0])
        for c in ("완곡 판정(결론 문장 기준)", "완곡 근거 문구", "완곡 사유"):  # 완곡 열 바로 뒤로
            cols.remove(c)
        i = cols.index("완곡 표현으로 확정 처리") + 1
        cols[i:i] = ["완곡 판정(결론 문장 기준)", "완곡 근거 문구", "완곡 사유"]
        with qpath.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(Q)
        conf = [q for q in Q if q["정답 결론 유형"] == "확정"]
        print(f"[{a.set}] 확정 {len(conf)}문항 중 완곡 Y {sum(q['완곡 표현으로 확정 처리'] == 'Y' for q in conf)}: "
              f"{[q['qid'] for q in conf if q['완곡 표현으로 확정 처리'] == 'Y']}")
        print(f"  확정이 아닌 문항 중 결론 문장이 완곡 {[q['qid'] for q in Q if q['정답 결론 유형'] != '확정' and q['완곡 판정(결론 문장 기준)'] == 'Y']}")
        print(f"  근거 문구가 기준 답에 없음 {bad} | 토큰 {usage}")
        return 0

    corpus = json.loads((ROOT / "data" / "legal_corpus.json").read_text(encoding="utf-8"))
    U = {u["unit_id"]: (d.get("law", ""), d.get("title", ""), u.get("label", ""), u["text"]) for d in corpus["documents"] for u in d.get("units", [])}

    def one(q):
        g = qs[q["qid"]]
        units = "\n".join(f"[{u}] ({U[u][0]} {U[u][1]} {U[u][2]}) {U[u][3][:700]}" for u in g["contexts"])
        pts = "\n".join(f"- [{p['유형']}] {p['요점 문장']} (근거 {p['근거 unit_id'] or '-'}, 수치 {p['수치'] or '-'})" for p in P if p["qid"] == q["qid"] and p["유형"] in ("근거", "수치·기한", "결론"))
        d, u = ask(client, GOLD.format(question=q["질문"], answer=q["기준 답"], units=units, points=pts))
        return q["qid"], d, u
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(one, Q))
    rows = []
    for qid, d, u in res:
        usage = [usage[0] + u[0], usage[1] + u[1]]
        for it in d.get("issues") or []:
            aq = it.get("answer_quote", "")
            rows.append({"qid": qid, "근거 수": len(qs[qid]["contexts"]), "정답 근거": " ".join(qs[qid]["contexts"]), "종류": it.get("kind", ""),
                         "관련 unit": it.get("unit_id", ""), "확신": it.get("confidence", ""), "설명": it.get("explain", ""),
                         "기준 답 해당 부분": aq, "원문 일치": "Y" if norm(aq) and norm(aq) in norm(qs[qid]["answer"]) else "N",
                         "unit 원문": U.get(it.get("unit_id", ""), ("", "", "", ""))[3][:300]})
    out = V2 / f"gold_mismatch_{a.set}.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["qid"])
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(f"[{a.set}] 어긋남 {len(rows)}건, 문항 {len({r['qid'] for r in rows})}/{len(Q)} | 종류 {dict(Counter(r['종류'] for r in rows))} | 확신 {dict(Counter(r['확신'] for r in rows))} | 토큰 {usage}")
    for r in rows:
        print(f"  {r['qid']} [{r['종류']}/{r['확신']}] {r['관련 unit']} | {r['설명'][:150]}")
    print(f"저장: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
