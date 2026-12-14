#!/usr/bin/env python3
"""회피 분석 (12-02 저자 지시). 정답 결론 유형이 확정인데 판정 B가 답변을 조건부·보류로 본 문항에서, 답변이 결론에 붙인 조건을 나눈다.

    python analyze/evasion_v3.py --run v9_s55_graph_fill61_dev [--set dev]

분류(AI 분류 — Claude Sonnet 5.5, 판정 모델 아님. 사람 검수 전):
  (가) 질문에 이미 나온 사실을 조건으로 다시 걺("~라면", "~가 확인된다면"인데 그 사실이 질문에 있음)
  (나) 질문에 없는 사실에 따라 결론이 달라진다고 함
  (다) 일반적인 면책·확인 권고(계약서·약관 확인, 기관 상담, 증빙 보관 등 — 그 문장 때문에 결론이 바뀌지는 않음)
뽑은 문장은 답변의 부분 문자열이어야 인정한다(아니면 버림). 문항마다 '주된 유형' 하나: 결론을 조건부·보류로 만든 가장 큰 원인.
  주된 유형이 '없음'이면 분류 모델이 보기에 답변의 결론이 사실상 확정이라는 뜻(판정 B의 유형 판정과 어긋남).
평가 전용. 생성 프롬프트·검색은 건드리지 않는다. 결과: results/v2/evasion_<run>.json / .csv
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
from grade_v3_code import load_points  # noqa: E402

OUT = ROOT / "results" / "v2"
MODEL = "claude-sonnet-5-5"
PROMPT = """소비자 상담 답변이 결론에 붙인 조건·유보를 찾아 분류합니다.

[질문]
{question}

[기준 답의 결론 요점(기준 답은 이 결론을 조건 없이 단정함)]
{points}

[답변]
{answer}

할 일
1. 답변에서 **질문의 핵심 결론에 조건이나 유보를 붙인 문장**을 모두 찾아 글자 그대로 복사하십시오(최대 6개, 결론과 무관한 일반 설명은 제외).
2. 각 문장을 분류하십시오.
   - 가: 질문에 이미 나온 사실을 조건으로 다시 건 것(그 사실이 질문에 적혀 있는데 "~라면", "~인지 확인되면"이라고 함)
   - 나: 질문에 없는 사실에 따라 결론이 달라진다고 한 것
   - 다: 일반적인 면책·확인 권고(계약서·약관 확인, 기관 상담, 증빙 보관, "자료로 확인되지 않음" 같은 안내로 결론 자체를 바꾸지는 않는 것)
3. primary: 이 답변의 결론이 단정이 아니게 된 가장 큰 원인 하나 — 가 / 나 / 다 / 판단 없음(결론 자체를 내리지 않음) / 없음(결론은 사실상 단정이고 조건은 덧붙임일 뿐)
4. one_line: 이 답변이 결론을 어떻게 유보했는지 한 문장(60자 안팎).

JSON 하나만: {{"conditions": [{{"sentence": "…", "class": "가|나|다", "fact": "조건으로 건 사실(짧게)"}}], "primary": "가|나|다|판단 없음|없음", "one_line": "…"}}"""


def norm(t: str) -> str:
    return re.sub(r"[\s*_`#>]+", "", t or "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--set", default="dev")
    a = ap.parse_args()
    import anthropic
    client = anthropic.Anthropic()
    P, Q = load_points(a.set)
    G = json.loads((OUT / f"grade_v3_{a.run}_B.json").read_text(encoding="utf-8"))["items"]
    runs = {r["id"]: r for r in json.loads((OUT / f"run_{a.run}.json").read_text(encoding="utf-8"))}
    ids = sorted(i for i, x in G.items() if x.get("summary", {}).get("evasion") and Q[i]["절차 안내형"] != "Y")
    human = {}
    hp = ROOT / "data" / "v2" / "human_v3_answers.csv"
    if a.run == "v9_s55_graph_fill61_dev" and hp.exists():
        with hp.open(encoding="utf-8-sig") as f:
            human = {r["qid"]: r["답변 결론 유형(확정/조건부/보류)"].strip() for r in csv.DictReader(f)}

    def one(i):
        r = runs[i]
        pts = "\n".join(f"- {p['요점 문장']}" for p in P[i] if p["상태"] == "채점" and p["중요도"] == "핵심" and p["유형"] == "결론") or "(없음)"
        prompt = PROMPT.format(question=f"{r.get('background', '')} {r['question']}".strip(), points=pts, answer=r["model_answer"])
        usage = [0, 0]
        for _ in range(2):
            m = client.messages.create(model=MODEL, max_tokens=6000, output_config={"effort": "medium"}, messages=[{"role": "user", "content": prompt}])
            usage = [usage[0] + m.usage.input_tokens, usage[1] + m.usage.output_tokens]
            g = re.search(r"\{.*\}", "".join(b.text for b in m.content if b.type == "text"), re.S)
            try:
                d = json.loads(g.group(0))
                break
            except Exception:
                d = {"conditions": [], "primary": "", "one_line": "(분류 실패)"}
        na = norm(r["model_answer"])
        ok = [c for c in d.get("conditions") or [] if isinstance(c, dict) and c.get("class") in ("가", "나", "다") and norm(c.get("sentence", "")) and norm(c["sentence"]) in na]
        return i, {"conditions": ok, "dropped": len(d.get("conditions") or []) - len(ok), "primary": d.get("primary", ""), "one_line": d.get("one_line", ""), "usage": usage}

    with ThreadPoolExecutor(5) as ex:
        res = dict(ex.map(one, ids))
    rows = []
    for i in ids:
        x, s = res[i], G[i]["summary"]
        c = Counter(k["class"] for k in x["conditions"])
        rows.append({"qid": i, "근거 수": Q[i]["근거 수"], "완곡": Q[i]["완곡 표현으로 확정 처리"], "B 답변 유형": s["answer_type"], "사람 답변 유형(20문항만)": human.get(i, ""),
                     "주된 유형": x["primary"], "가": c["가"], "나": c["나"], "다": c["다"], "B 불필요한 조건 수": s["unneeded_conditions"], "한 줄": x["one_line"],
                     "조건 문장": " / ".join(f"({k['class']}) {k['sentence'][:80]}" for k in x["conditions"])})
    (OUT / f"evasion_{a.run}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    with (OUT / f"evasion_{a.run}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tin, tout = sum(x["usage"][0] for x in res.values()), sum(x["usage"][1] for x in res.values())
    print(f"[{a.run}] 회피 문항 {len(ids)} (AI 분류: {MODEL}) | 토큰 {tin:,}/{tout:,} ≈ ${(tin * 2 + tout * 10) / 1e6:.2f} | 버린 문장 {sum(x['dropped'] for x in res.values())}")
    print("  주된 유형:", dict(Counter(r["주된 유형"] for r in rows)))
    print("  조건 문장 수: 가 {} · 나 {} · 다 {} | 문항 수(그 유형이 1개 이상): 가 {} · 나 {} · 다 {}".format(
        *(sum(r[k] for r in rows) for k in "가나다"), *(sum(r[k] > 0 for r in rows) for k in "가나다")))
    if human:
        hh = [r for r in rows if r["사람 답변 유형(20문항만)"]]
        print(f"  사람 채점 20문항과 겹치는 회피 문항 {len(hh)}: 사람 유형 {dict(Counter(r['사람 답변 유형(20문항만)'] for r in hh))}")
    print("| qid | 근거 | B 유형 | 사람 유형 | 주된 유형 | 가/나/다 | 한 줄 |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['qid']} | {r['근거 수']} | {r['B 답변 유형']} | {r['사람 답변 유형(20문항만)']} | {r['주된 유형']} | {r['가']}/{r['나']}/{r['다']} | {r['한 줄']} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
