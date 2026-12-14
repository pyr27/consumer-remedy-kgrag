#!/usr/bin/env python3
"""Oracle O1 두 회차 모두 '근거가 묶음에 있는데 쓰지 않음'으로 나온 핵심 요점의 분석 (12-04 저자 지시). 개발 42 전용.

    python analyze/unused_points_o1.py [--out docs/unused_points_o1_1205.md]

대상: 보조 판정 C2가 O1 1·2회차(run_v21_o1_r{1,2}_dev) 모두에서 '일치'로 보지 않았고, 요점표의 '근거 unit_id' 칸의 조항이 모두 O1 묶음에 있던 핵심 요점.
요점마다 claude-opus-5-5에게 한 번 묻는다(Anthropic만 사용): v2 후보 답변(run_v20_cand_m5o_r1_dev)에서 그 요점과 가장 관련된 문장(글자 그대로),
  그 답변에 요점의 무엇이 빠졌는지, O1 답변(1회차)에 무엇이 빠졌는지, 빠진 것의 유형.
**문장 고르기·'빠진 것' 서술·유형 분류는 모두 AI 초안이다(저자 확인 전).** 고른 문장이 답변에 글자 그대로 있는지는 코드가 확인해 표시한다.
판정 칸은 판정본에서 읽은 것이다: C2(보조 판정)와 B(주 판정)를 칸을 나눠 적는다.
결과는 캐시(results/v2/unused_points_o1_cache.jsonl)에 남겨 다시 돌려도 호출하지 않는다.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "analyze")]
from grade_v3_code import load_points  # noqa: E402

OUT = ROOT / "results" / "v2"
CACHE = OUT / "unused_points_o1_cache.jsonl"
MODEL = "claude-opus-5-5"
TYPES = ["수치·기한", "적용 조건", "결론의 방향", "절차·방법", "책임 주체", "기타"]
PROMPT = """소비자 법률 상담 답변을 기준 요점과 대조하는 작업입니다. 아래 [요점]은 기준 답에서 뽑은 핵심 내용이고, [조항]은 그 요점의 근거 조항 본문입니다.
[답변 A]와 [답변 B]는 같은 질문에 대한 두 답변입니다. 각 답변에 대해 요점의 내용 가운데 무엇이 빠졌거나 다르게 적혔는지 짚어 주십시오.

[질문]
{question}

[요점] ({ptype})
{point}

[조항]
{units}

[답변 A]
{cand}

[답변 B]
{o1}

다음 JSON 하나만 출력하십시오.
{{"a_sentence": "답변 A에서 이 요점과 가장 관련된 문장 한두 개를 글자 그대로 옮김(없으면 빈 문자열)",
 "a_missing": "답변 A에 요점의 무엇이 빠졌거나 다른지 한 문장(빠진 것이 없으면 '없음')",
 "a_type": "빠진 것의 유형: {types} 중 하나(빠진 것이 없으면 '없음')",
 "b_sentence": "답변 B에서 가장 관련된 문장 한두 개를 글자 그대로(없으면 빈 문자열)",
 "b_missing": "답변 B에 요점의 무엇이 빠졌거나 다른지 한 문장(없으면 '없음')",
 "b_type": "위와 같은 목록에서 하나(없으면 '없음')"}}
유형의 뜻 — 수치·기한: 금액·비율·기간·날짜 / 적용 조건: 그 결론이 성립하는 요건·전제·예외 / 결론의 방향: 할 수 있다·없다, 누구에게 유리한가 / 절차·방법: 무엇을 어떻게 해야 하는가 / 책임 주체: 누가 부담·책임지는가."""


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def ask(prompt: str) -> dict:
    key = hashlib.sha1((MODEL + prompt).encode()).hexdigest()
    cache = {}
    if CACHE.exists():
        cache = {json.loads(l)["key"]: json.loads(l)["value"] for l in CACHE.open(encoding="utf-8") if l.strip()}
    if key in cache:
        return cache[key]
    import anthropic

    import rag.calllog  # noqa: F401  (호출 기록)
    msg = anthropic.Anthropic(max_retries=6).messages.create(model=MODEL, max_tokens=6000, thinking={"type": "adaptive"}, messages=[{"role": "user", "content": prompt}])
    text = "".join(b.text for b in msg.content if b.type == "text")
    m = re.search(r"\{.*\}", text, re.S)
    val = json.loads(m.group(0)) if m else {}
    with CACHE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "value": val}, ensure_ascii=False) + "\n")
    return val


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/unused_points_o1_1205.md")
    a = ap.parse_args()
    P, Q = load_points("dev")
    qs = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "data" / "v2" / "questions_faq.jsonl").open(encoding="utf-8") if l.strip()}
    corpus = json.loads((ROOT / "data" / "legal_corpus_v2.json").read_text(encoding="utf-8"))
    text_of = {u["unit_id"]: u.get("text", "") for d in corpus["documents"] for u in d.get("units", [])}
    grade = lambda t, j: json.loads((OUT / f"grade_v3_{t}_{j}_v3p3.json").read_text(encoding="utf-8"))["items"]
    run = lambda t: {r["id"]: r for r in json.loads((OUT / f"run_{t}.json").read_text(encoding="utf-8"))}
    O = {k: (grade(f"v21_o1_r{k}_dev", "C2"), run(f"v21_o1_r{k}_dev")) for k in (1, 2)}
    C = {k: grade(f"v20_cand_m5o_r{k}_dev", "C2") for k in (1, 2)}
    B = {k: grade(f"v20_cand_m5o_r{k}_dev", "B") for k in (1, 2)}
    cand = run("v20_cand_m5o_r1_dev")
    rows = []
    for i in sorted(Q):
        for p in P[i]:
            pid = p["point_id"]
            ev = p["근거 unit_id"].split()
            if p["상태"] != "채점" or p["중요도"] != "핵심" or not ev:
                continue
            if any(O[k][0][i]["final"]["points"][pid]["verdict"] == "일치" or not all(u in O[k][1][i]["provided_units"] for u in ev) for k in (1, 2)):
                continue
            q = f"{qs[i].get('background', '')} {qs[i]['question']}".strip()
            r = ask(PROMPT.format(question=q, ptype=p["유형"], point=p["요점 문장"], units="\n".join(f"[{u}] {text_of.get(u, '(본문 없음)')}" for u in ev),
                                  cand=cand[i]["model_answer"], o1=O[1][1][i]["model_answer"], types=" / ".join(TYPES)))
            v = lambda G: G[i]["final"]["points"][pid]["verdict"]
            ok = lambda s, ans: bool(s) and all(norm(x) in norm(ans) for x in re.split(r"\s*(?:\.\.\.|…|\n)\s*|(?<=[.다\]])\s+", s) if x and len(norm(x)) > 8)  # 떨어진 두 문장을 이어 옮긴 경우가 있어 문장 단위로 본다
            rows.append({"qid": i, "point_id": pid, "유형": p["유형"], "요점": p["요점 문장"], "근거 unit_id": " ".join(ev), "조항 본문": " / ".join(f"[{u}] {text_of.get(u, '')}" for u in ev),
                         "v2 후보 1회차 답변의 관련 문장(AI 고름)": r.get("a_sentence", ""), "문장이 답변에 글자 그대로 있음(코드)": "y" if ok(r.get("a_sentence", ""), cand[i]["model_answer"]) else "n",
                         "v2 후보 답변에 빠진 것(AI 초안)": r.get("a_missing", ""), "v2 후보 빠진 유형(AI 초안)": r.get("a_type", ""),
                         "O1 1회차 답변에 빠진 것(AI 초안)": r.get("b_missing", ""), "O1 빠진 유형(AI 초안)": r.get("b_type", ""),
                         "판정 C2: O1 1·2회": f"{v(O[1][0])}·{v(O[2][0])}", "판정 C2: v2 후보 1·2회": f"{v(C[1])}·{v(C[2])}", "판정 B: v2 후보 1·2회": f"{v(B[1])}·{v(B[2])}",
                         "v2 후보 묶음에 근거가 있었나": "y" if all(u in cand[i]["provided_units"] for u in ev) else "n",
                         "저자 확인(유형 y/n/수정)": "", "메모": ""})
    with (ROOT / "data" / "v2" / "unused_points_o1_review.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cut = lambda s, n: (s[:n] + "…") if len(s) > n else s
    esc = lambda s: s.replace("|", "/").replace("\n", " ")
    to = Counter(r["O1 빠진 유형(AI 초안)"] for r in rows)
    tc = Counter(r["v2 후보 빠진 유형(AI 초안)"] for r in rows)
    nm_c2 = sum("일치" not in r["판정 C2: v2 후보 1·2회"].split("·") for r in rows)
    nm_b = sum("일치" not in r["판정 B: v2 후보 1·2회"].split("·") for r in rows)
    out = ["# O1에서도 놓친 핵심 요점 — 근거가 묶음에 있는데 쓰지 않은 요점 (12-04)", "",
           f"대상: Oracle O1(필요·명시 근거만 넣은 묶음) 1·2회차 **모두**에서 보조 판정 C2가 '일치'로 보지 않았고, 요점에 연결된 근거가 모두 묶음에 있던 핵심 요점 **{len(rows)}개**({len({r['qid'] for r in rows})}문항). 개발 42, 각 1회 생성·1회 채점.",
           "", "**관련 문장 고르기·'빠진 것' 서술·유형 분류는 AI 초안(claude-opus-5-5)이며 저자 확인 전이다.** 판정 칸은 판정본에서 읽은 값이고 C2(보조 판정)와 B(주 판정)를 칸을 나눠 적는다. '문장 확인'은 AI가 고른 문장이 답변에 글자 그대로 있는지 코드가 본 것이다.",
           "한계: 요점에 연결된 근거는 요점표의 '근거 unit_id' 칸(저자 검수분)이고, C2는 사람과의 4범주 κ 0.41로 통과 기준에 못 미친 보조 판정이다. v2 후보 답변은 1회차(`run_v20_cand_m5o_r1_dev`)만 읽혔다.",
           "", "## 요약", "",
           f"- O1 1회차 답변에 빠진 것의 유형(AI 초안): " + " · ".join(f"{k} {v}" for k, v in to.most_common()),
           f"- v2 후보 1회차 답변에 빠진 것의 유형(AI 초안): " + " · ".join(f"{k} {v}" for k, v in tc.most_common()),
           f"- v2 후보에서도 두 회차 모두 일치가 아니었던 요점: 판정 C2 기준 {nm_c2}/{len(rows)}, 판정 B 기준 {nm_b}/{len(rows)}",
           f"- v2 후보 묶음에 연결된 근거가 모두 있던 요점 {sum(r['v2 후보 묶음에 근거가 있었나'] == 'y' for r in rows)}/{len(rows)}",
           f"- AI가 고른 관련 문장이 답변에 글자 그대로 있는 것 {sum(r['문장이 답변에 글자 그대로 있음(코드)'] == 'y' for r in rows)}/{len(rows)}",
           "", "저자 확인 시트: `data/v2/unused_points_o1_review.csv`(조항 본문 전문 포함, '저자 확인(유형 y/n/수정)' 칸). 판단 기준: 요점 문장과 답변을 나란히 읽었을 때 '빠진 것' 서술이 사실인가, 유형이 그 서술에 맞는가.",
           "", "## 표", "",
           "| 요점 | 요점 문장 | 근거(조항 본문 앞부분) | v2 후보 답변의 관련 문장 | 문장 확인 | v2 후보에 빠진 것 → 유형 | O1에 빠진 것 → 유형 | C2: O1 1·2 | C2: 후보 1·2 | B: 후보 1·2 | 후보 묶음에 근거 |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['point_id']} ({r['유형']}) | {esc(r['요점'])} | {esc(cut(r['조항 본문'], 160))} | {esc(cut(r['v2 후보 1회차 답변의 관련 문장(AI 고름)'], 200)) or '(없음)'} | {r['문장이 답변에 글자 그대로 있음(코드)']} | "
                   f"{esc(r['v2 후보 답변에 빠진 것(AI 초안)'])} → **{r['v2 후보 빠진 유형(AI 초안)']}** | {esc(r['O1 1회차 답변에 빠진 것(AI 초안)'])} → **{r['O1 빠진 유형(AI 초안)']}** | "
                   f"{r['판정 C2: O1 1·2회']} | {r['판정 C2: v2 후보 1·2회']} | {r['판정 B: v2 후보 1·2회']} | {r['v2 후보 묶음에 근거가 있었나']} |")
    (ROOT / a.out).write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out[:16]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
