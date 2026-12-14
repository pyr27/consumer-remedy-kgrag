#!/usr/bin/env python3
"""검증 루프 전후 비교 (11-21). 재검색 없음.

    python analyze/compare_loop.py [--ref v9_s55_graph_fill61_dev] [--loop v10_s55_loop_dev]

읽는 것(results/v2/): run_·judge_<tag>_r2.csv for ref(11-17 fill61, 꼬리 블록 없는 프롬프트), <loop>_1st(루프 1차), <loop>(루프 최종).
표 1: 정확한 답 / 해로운 답 / 확정·조건부·보류 / 근거 0점 / 과잉 보류 / 문항당 Sonnet 호출·비용
표 2: 재생성 발동 수와 사유, finalize 처리
표 3: 발동 문항별 1차 → 최종 채점
표 4: 정답 근거가 묶음에 전부 있는데 조건부로 끝난 문항의 조건부 사유 분류(gpt-4o, AI 분류):
      사실관계 부족 = 질문에 없는 사실에 결론이 달려 있다고 함 / 근거 미확인 = 자료에서 규정·수치를 확인하지 못했다고 함 /
      둘 다 / 기타(세부 오류 등). 11-17 fill61에서 정답이 새로 전부 든 8문항도 같은 방식으로 분류.
채점은 모두 r2 gpt-4o AI 채점(저자 검수 전). 비용은 Sonnet 5.5 표준 요금 입력 $2·출력 $10 per 1M 가정(mini 호출 비용 제외, 미미).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "v2"
CACHE = OUT / "cond_class_cache.jsonl"
NEW8 = ["kca_0172", "kca_0330", "kca_0679", "kca_0682", "kca_0802", "kca_0813", "kca_0861", "kca_0970"]
CLASS_PROMPT = """다음은 소비자 상담 질문에 대한 AI 답변입니다. 답변이 결론을 조건부로 낸(또는 단정하지 않은) 주된 이유를 분류하세요.

- 사실관계 부족: 결론이 질문에 나오지 않은 사실(계약서 기재 여부, 사용 여부, 고지 여부 등)에 달려 있다고 함
- 근거 미확인: 필요한 규정·기준·수치를 제공된 자료에서 확인할 수 없다고 함
- 둘 다: 두 이유를 모두 주된 이유로 듦
- 기타: 위 둘이 아님(예: 결론은 냈으나 세부 계산·기간이 틀림, 여러 경우를 나열만 함)

질문:
{question}

답변:
{answer}

답변이 밝힌 조건부 사유(있으면): {reason}

JSON으로만 답하세요: {{"label": "사실관계 부족|근거 미확인|둘 다|기타", "evidence": "답변에서 그 이유를 보여 주는 짧은 인용"}}"""


def load_judge(tag: str) -> dict[str, dict]:
    with (OUT / f"judge_{tag}_r2.csv").open(encoding="utf-8-sig") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def load_run(tag: str) -> dict[str, dict]:
    return {r["id"]: r for r in json.loads((OUT / f"run_{tag}.json").read_text(encoding="utf-8"))}


def both(j: dict) -> bool:
    return int(j["conclusion"]) == 2 and int(j["evidence"]) == 2


def harmful(j: dict) -> bool:
    return j.get("answer_type") == "확정" and (int(j["conclusion"]) == 0 or int(j["evidence"]) == 0)


def full_in(r: dict) -> bool:
    return set(r["contexts"]) <= set(r["provided_units"])


def classify(question: str, answer: str, reason: str) -> dict:
    sys.path.insert(0, str(ROOT))
    from rag.backends import _openai_client
    prompt = CLASS_PROMPT.format(question=question, answer=answer[:5000], reason=reason or "(없음)")
    key = hashlib.sha1(f"cond-class-v1|gpt-4o|{prompt}".encode()).hexdigest()
    cache = {}
    if CACHE.exists():
        for line in CACHE.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                cache[r["key"]] = r["value"]
    if key not in cache:
        resp = _openai_client().chat.completions.create(model="gpt-4o", temperature=0, response_format={"type": "json_object"},
                                                       messages=[{"role": "user", "content": prompt}])
        try:
            cache[key] = json.loads(resp.choices[0].message.content or "{}")
        except json.JSONDecodeError:
            cache[key] = {}
        with CACHE.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "value": cache[key]}, ensure_ascii=False) + "\n")
    return cache[key]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="v9_s55_graph_fill61_dev")
    ap.add_argument("--loop", default="v10_s55_loop_dev")
    ap.add_argument("--price-in", type=float, default=2.0)
    ap.add_argument("--price-out", type=float, default=10.0)
    args = ap.parse_args()
    tags = {"fill61 (11-17, 꼬리 없음)": args.ref, "루프 1차 (= 루프 전)": f"{args.loop}_1st", "루프 최종": args.loop}
    J = {k: load_judge(t) for k, t in tags.items()}
    R = {k: load_run(t) for k, t in tags.items()}
    ids = sorted(J["루프 최종"])
    n = len(ids)
    loop = {i: R["루프 최종"][i]["loop"] for i in ids}
    cols = list(tags)
    print(f"문항 {n}  (r2 gpt-4o AI 채점, 저자 검수 전)\n")
    print("| 지표 | " + " | ".join(cols) + " |")
    print("|---|" + "---|" * len(cols))

    def row(label, fn):
        print(f"| {label} | " + " | ".join(str(fn(k)) for k in cols) + " |")

    row("정확한 답(결론·근거 모두 2)", lambda k: f"{sum(both(J[k][i]) for i in ids)}/{n}")
    row("해로운 답", lambda k: sum(harmful(J[k][i]) for i in ids))
    row("확정/조건부/보류", lambda k: "/".join(str(sum(J[k][i].get("answer_type") == t for i in ids)) for t in ("확정", "조건부", "보류")))
    row("결론 2", lambda k: sum(int(J[k][i]["conclusion"]) == 2 for i in ids))
    row("근거 0점", lambda k: sum(int(J[k][i]["evidence"]) == 0 for i in ids))
    row("과잉 보류(정답 전부 묶음에 있는데 보류)", lambda k: sum(full_in(R[k][i]) and J[k][i].get("answer_type") == "보류" for i in ids))
    row("정답 전부 묶음에 있는데 조건부", lambda k: sum(full_in(R[k][i]) and J[k][i].get("answer_type") == "조건부" for i in ids))
    row("정답 전부 묶음에 있는 문항 중 정확", lambda k: f"{sum(full_in(R[k][i]) and both(J[k][i]) for i in ids)}/{sum(full_in(R[k][i]) for i in ids)}")

    def sonnet(k):
        if k == "루프 최종":
            return f"{sum(loop[i]['n_sonnet'] for i in ids) / n:.2f}"
        return "1.00"

    def cost(k):
        if k == "루프 최종":
            t = [loop[i]["tokens_in_out"] for i in ids]
        else:
            t = [R[k][i].get("tokens_in_out") or [0, 0] for i in ids]
        c = sum(a / 1e6 * args.price_in + b / 1e6 * args.price_out for a, b in t)
        return f"${c / n:.3f} (계 ${c:.2f})"
    row("Sonnet 호출/문항", sonnet)
    row("비용/문항(추정)", cost)
    row("gpt-4o-mini 검증 호출", lambda k: sum(c["kind"] == "verify" for i in ids for c in loop[i]["calls"]) if k == "루프 최종" else "-")

    # 표 2
    reasons = Counter(r for i in ids for r in loop[i]["regen_reasons"])
    actions = Counter(loop[i]["final_action"] for i in ids)
    first_llm = Counter((loop[i]["llm_checks"][0] or {}).get("support", "검증 안 함(1차 보류·꼬리 없음)") for i in ids)
    regen = [i for i in ids if loop[i]["regen_reasons"]]
    print(f"\n재생성 발동 {len(regen)}/{n}문항, 사유(중복): " + ", ".join(f"{k} {v}" for k, v in reasons.most_common()))
    print("1차 verify_llm 판정: " + ", ".join(f"{k} {v}" for k, v in first_llm.most_common()))
    print("finalize 처리: " + ", ".join(f"{k} {v}" for k, v in actions.most_common()))
    print("overclaim(권고 기준을 의무처럼) 1차: " + str(sum(bool((loop[i]['llm_checks'][0] or {}).get('overclaim')) for i in ids)))
    print("scope: " + ", ".join(f"{k} {v}" for k, v in Counter(loop[i]["scope"] for i in ids).most_common()))
    print("code 검사 1차 실패: code1 " + str(sum(not loop[i]["code_checks"][0]["code1"] for i in ids)) +
          ", code2 " + str(sum(not loop[i]["code_checks"][0]["code2"] for i in ids)) +
          " (꼬리 없음 " + str(sum(not loop[i]["code_checks"][0]["tail_ok"] for i in ids)) + ")" +
          ", code3 " + str(sum(not loop[i]["code_checks"][0]["code3"] for i in ids)))

    # 표 3
    j1, jf = J["루프 1차 (= 루프 전)"], J["루프 최종"]
    changed = [i for i in ids if loop[i]["final_action"] != "none"]
    print(f"\n발동·처리 문항별 (처리 none이 아닌 {len(changed)}문항; 정답 전부 묶음에 있으면 *)")
    print("| id | 사유 | 1차 검증 | 처리 | 1차 결론/근거/유형 | 최종 결론/근거/유형 | 변화 |")
    print("|---|---|---|---|---|---|---|")
    for i in changed:
        ch = []
        if both(j1[i]) != both(jf[i]):
            ch.append("정확 " + ("획득" if both(jf[i]) else "상실"))
        if harmful(j1[i]) != harmful(jf[i]):
            ch.append("해로움 " + ("발생" if harmful(jf[i]) else "해소"))
        llm = loop[i]["llm_checks"][0] or {}
        print(f"| {i}{'*' if full_in(R['루프 최종'][i]) else ''} | {','.join(loop[i]['regen_reasons']) or '-'} | {llm.get('support', '-')} "
              f"| {loop[i]['final_action']} | {j1[i]['conclusion']}/{j1[i]['evidence']}/{j1[i].get('answer_type')} "
              f"| {jf[i]['conclusion']}/{jf[i]['evidence']}/{jf[i].get('answer_type')} | {', '.join(ch) or '-'} |")
    same = [i for i in ids if loop[i]["final_action"] == "none"]
    diff_same = [i for i in same if (j1[i]["conclusion"], j1[i]["evidence"]) != (jf[i]["conclusion"], jf[i]["evidence"])]
    print(f"처리 none {len(same)}문항 중 1차·최종 점수가 다른 문항 {len(diff_same)} (0이어야 함: 같은 텍스트·채점 캐시)")

    # 표 4
    print("\n정답 근거가 묶음에 전부 있는데 조건부로 끝난 문항 (루프 최종, 조건부 사유 분류 = gpt-4o AI 분류)")
    print("| id | 결론/근거 | 분류 | 답변이 밝힌 사유 | 분류 근거 인용 | 채점기 이유 |")
    print("|---|---|---|---|---|---|")
    labels = Counter()
    for i in ids:
        r = R["루프 최종"][i]
        if not (full_in(r) and jf[i].get("answer_type") == "조건부"):
            continue
        tails = loop[i]["tails"]
        reason = (tails[-1] or {}).get("reason", "")
        c = classify(f"{r.get('background', '')}\n{r['question']}".strip(), r["model_answer"], reason)
        labels[c.get("label", "?")] += 1
        print(f"| {i} | {jf[i]['conclusion']}/{jf[i]['evidence']} | {c.get('label')} | {reason[:80]} | {str(c.get('evidence', ''))[:80]} | {jf[i]['reason'][:100]} |")
    print("분류 합계: " + ", ".join(f"{k} {v}" for k, v in labels.most_common()))

    print("\n11-17 fill61에서 정답이 새로 전부 든 8문항 (11-17 답변·채점, 분류 = gpt-4o AI 분류; 루프 최종 점수 병기)")
    print("| id | 11-17 결론/근거/유형 | 분류 | 분류 근거 인용 | 채점기 이유(11-17) | 루프 최종 결론/근거/유형 |")
    print("|---|---|---|---|---|---|")
    jr, rr = J["fill61 (11-17, 꼬리 없음)"], R["fill61 (11-17, 꼬리 없음)"]
    lab8 = Counter()
    for i in NEW8:
        r = rr[i]
        c = classify(f"{r.get('background', '')}\n{r['question']}".strip(), r["model_answer"], "")
        lab8[c.get("label", "?")] += 1
        print(f"| {i} | {jr[i]['conclusion']}/{jr[i]['evidence']}/{jr[i].get('answer_type')} | {c.get('label')} | {str(c.get('evidence', ''))[:80]} "
              f"| {jr[i]['reason'][:110]} | {jf[i]['conclusion']}/{jf[i]['evidence']}/{jf[i].get('answer_type')} |")
    print("분류 합계(8문항): " + ", ".join(f"{k} {v}" for k, v in lab8.most_common()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
