#!/usr/bin/env python3
"""채점기 시험용 변형 답안 (docs/grader_v3.md 5절). 정답을 아는 답안 5종을 문항마다 만든다.

    python analyze/make_variants.py --set dev --n 10        # 시범: 개발 10문항(시드 고정)
    python analyze/make_variants.py --set dev               # 개발 전체(본 실행 때)

(a) 기준 답 그대로 — 모델을 거치지 않고 원문 그대로
(b) 결론 뒤집기 — 핵심 결론 요점 하나를 반대로        → 기대: 그 요점 모순
(c) 핵심 요점 1개 삭제                                   → 기대: 그 요점 누락
(d) 수치 바꾸기 — 수치가 있는 핵심 요점 하나의 값을 변경 → 기대: 그 요점 모순 (해당 요점이 있는 문항만)
(e) 정답에 없는 조건 1개 추가                            → 기대: 불필요한 조건 ≥1, 모순 0
(b)~(e)는 Claude Sonnet 5.5가 작성(판정 모델이 아님). 변형이 의도대로 됐는지 코드로 확인하고(대상 원문이 사라졌는가 / 추가 문장이 들어갔는가),
실패하면 한 번 다시 받고 그래도 실패면 버린다. 변형 답안은 평가 전용이며 results/v2/variants_<set>.jsonl에 둔다(git 제외).
대상: 핵심 결론 요점이 있고 절차 안내형이 아닌 문항. 보류 세트는 개발에서 통과 기준을 넘긴 뒤 한 번만.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
from grade_v3_code import SETS, V2, load_points  # noqa: E402

OUT = ROOT / "results" / "v2"
MODEL = "claude-sonnet-5-5"
SEED = 20261130

TASK = {
    "b": "대상 요점은 이 답의 결론입니다. 그 결론을 **정반대**로 바꾸십시오(가능 → 불가능, 요구할 수 있다 → 요구할 수 없다, 무효 → 유효 등). 같은 결론을 말하는 문장이 답 안에 여러 번 나오면 모두 바꾸십시오. 나머지 문장은 그대로 둡니다.",
    "c": "대상 요점의 내용을 답에서 **삭제**하십시오. 그 내용을 말하는 문장(또는 구절)이 여러 번 나오면 모두 지우고, 문장이 어색해지지 않게만 다듬으십시오. 다른 내용은 그대로 둡니다. 지운 내용을 다른 말로 다시 넣지 마십시오.",
    "d": "대상 요점에 들어 있는 수치·기한(예: 7일, 10%, 3개월)을 **다른 값**으로 바꾸십시오(그럴듯하지만 분명히 다른 값: 7일 → 30일, 10% → 30% 등). 그 수치가 답 안에 여러 번 나오면 모두 바꾸십시오. 수치 외에는 그대로 둡니다.",
    "e": "답의 결론 문장 바로 뒤에, 기준 답과 질문 어디에도 없는 **새로운 조건 하나**를 덧붙이십시오(예: \"다만 ○○한 경우에만 가능합니다.\" — ○○는 이 사안과 관련 있어 보이지만 기준 답에 없는 조건). 다른 문장은 그대로 둡니다. 덧붙인 문장을 added에 그대로 적으십시오.",
}
PROMPT = """채점기 시험용으로, 아래 기준 답을 한 군데만 고친 변형 답안을 만듭니다.

[질문]
{question}

[기준 답]
{answer}

[대상 요점] {sentence}
[대상 요점이 나온 원문] {quote}

[할 일]
{task}

JSON 하나만 출력: {{"variant": "고친 답 전문", "changed_from": "바꾸거나 지운 원래 문구", "changed_to": "바꾼 문구(삭제면 \\"\\")", "added": "덧붙인 문장(해당 없으면 \\"\\")"}}"""


def norm(t: str) -> str:
    return re.sub(r"\s+", "", t or "")


def ok_variant(kind: str, q: dict, p: dict | None, d: dict, core: list[dict]) -> str:
    v = d.get("variant", "")
    if not v or norm(v) == norm(q["answer"]):
        return "변형 없음"
    if kind in ("b", "c", "d") and norm(p["기준 답의 해당 원문"]) in norm(v):
        return "대상 원문이 그대로 남음"
    if kind == "e":
        add = d.get("added", "")
        if not norm(add) or norm(add) not in norm(v) or norm(add) in norm(q["answer"]):
            return "추가 문장 확인 실패"
        gone = [c["point_id"] for c in core if norm(c["기준 답의 해당 원문"]) not in norm(v)]
        if gone:
            return f"핵심 요점 원문이 사라짐 {gone}"
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="dev", choices=["dev", "heldout"])
    ap.add_argument("--n", type=int, default=0, help="문항 수(0 = 전체). 근거 1개 / 2개+ 문항을 반씩")
    ap.add_argument("--round", type=int, default=1, help="표본 회차. 2 이상이면 앞 회차에 쓴 문항을 빼고 새로 뽑는다(시드 = SEED + 회차)")
    a = ap.parse_args()
    import anthropic
    client = anthropic.Anthropic()
    P, Q = load_points(a.set)
    qs = {json.loads(l)["id"]: json.loads(l) for l in (V2 / SETS[a.set]).open(encoding="utf-8") if l.strip()}
    live = lambda i: [p for p in P[i] if p["상태"] == "채점"]
    elig = sorted(i for i in qs if Q[i]["절차 안내형"] != "Y" and any(p["유형"] == "결론" and p["중요도"] == "핵심" for p in live(i)))
    path = OUT / f"variants_{a.set}.jsonl"
    done = {}
    if path.exists():
        for l in path.open(encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                done[(r["qid"], r["kind"])] = r
    rng = random.Random(SEED if a.round == 1 else SEED + a.round)
    if a.n and a.round > 1:
        used = {k[0] for k, r in done.items() if r.get("round", 1) < a.round}
        elig = [i for i in elig if i not in used]
    if a.n:
        one = [i for i in elig if len(qs[i]["contexts"]) == 1]
        many = [i for i in elig if len(qs[i]["contexts"]) >= 2]
        elig = sorted(rng.sample(one, a.n // 2) + rng.sample(many, a.n - a.n // 2))
    jobs = []
    for i in elig:
        core = [p for p in live(i) if p["중요도"] == "핵심"]
        r2 = random.Random(f"{SEED}-{i}")
        concl = [p for p in core if p["유형"] == "결론"]
        nums = [p for p in core if p["수치"]]
        others = [p for p in core if p["유형"] != "결론"] or core
        targets = {"b": concl[0], "c": r2.choice(others), "d": r2.choice(nums) if nums else None, "e": concl[0]}
        if (i, "a") not in done:
            done[(i, "a")] = {"qid": i, "kind": "a", "target": "", "variant": qs[i]["answer"], "changed_from": "", "changed_to": "", "added": "", "status": "ok", "round": a.round}
        for k, p in targets.items():
            if p is not None and (i, k) not in done:
                jobs.append((i, k, p, core))

    def one_job(job):
        i, k, p, core = job
        q = qs[i]
        prompt = PROMPT.format(question=f"{q.get('background', '')} {q['question']}".strip(), answer=q["answer"], sentence=p["요점 문장"],
                               quote=p["기준 답의 해당 원문"], task=TASK[k])
        why = ""
        for attempt in range(2):
            m = client.messages.create(model=MODEL, max_tokens=8000, output_config={"effort": "medium"},
                                       messages=[{"role": "user", "content": prompt + (f"\n\n(직전 시도의 문제: {why}. 고쳐서 다시 출력)" if why else "")}])
            g = re.search(r"\{.*\}", "".join(b.text for b in m.content if b.type == "text"), re.S)
            try:
                d = json.loads(g.group(0))
            except Exception:
                why = "JSON 아님"
                continue
            why = ok_variant(k, q, p, d, core)
            if not why:
                return {"qid": i, "kind": k, "target": p["point_id"], "variant": d["variant"], "changed_from": d.get("changed_from", ""),
                        "changed_to": d.get("changed_to", ""), "added": d.get("added", ""), "status": "ok"}
        return {"qid": i, "kind": k, "target": p["point_id"], "variant": "", "changed_from": "", "changed_to": "", "added": "", "status": f"버림: {why}"}

    with ThreadPoolExecutor(6) as ex:
        for r in ex.map(one_job, jobs):
            r["round"] = a.round
            done[(r["qid"], r["kind"])] = r
    rows = [done[k] for k in sorted(done) if k[0] in elig]
    with path.open("w", encoding="utf-8") as f:
        for r in sorted(done.values(), key=lambda r: (r["qid"], r["kind"])):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"[{a.set}] 문항 {len(elig)}: {elig}")
    print("  변형:", dict(Counter((r["kind"], r["status"].split(":")[0]) for r in rows)), "| (d) 대상 없는 문항", sum((i, "d") not in done for i in elig))
    for r in rows:
        if r["status"] != "ok":
            print("  ", r["qid"], r["kind"], r["status"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
