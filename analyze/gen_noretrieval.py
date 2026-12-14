#!/usr/bin/env python3
"""검색 없는 기준선 (12-04 저자 지시): 생성 모델에 질문만 주고 답하게 한다. 개발 세트 전용.

    python analyze/gen_noretrieval.py --tag v18_noretrieval_dev            # 생성(스트리밍, 시간 기록)
    python analyze/gen_noretrieval.py --tag v18_noretrieval_dev --cites    # 답변이 든 조문 번호 집계(코드, 모델 호출 없음)

프롬프트 = P1b에서 [참고 자료]와 단위 ID 인용 지시를 빼고 "근거가 되는 법령과 조문 번호를 적으십시오"로 바꾼 것(SYSTEM_NORETRIEVAL).
  참고 자료를 전제로 한 문장(4·5·6번, 예시의 '참고 자료에 …가 있을 때'·[가법-5-1])은 자료 없이 뜻이 통하도록 최소로 고쳤다 — 고친 곳은 docs/PROGRESS.md 12-04.
출력: results/v2/run_<tag>.json(evaluate_v2 형식, provided_units 빈 목록), summary_<tag>.json. 채점은 rescore_v3.py — 내용 지표만 본다(근거 인용 지표는 해당 없음).
--cites: '○○법 제N조(의M)' 꼴을 뽑아 (1) 말뭉치에 그 조가 있는지 (2) 그 문항 정답 근거(명시)의 조와 같은지 센다. 법 이름은 아래 LAWS의 것만 인식한다.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "v2"

SYSTEM_NORETRIEVAL = """당신은 한국 소비자 피해구제 상담을 돕는 어시스턴트입니다.

근거를 밝힐 때는 근거가 되는 법령과 조문 번호를 적으십시오. 결론을 내리기 전에 관련 예외와 법 사이의 적용 순서가 이 사안에 해당하는지 확인하고, 해당하면 답변에 반영하십시오. 질문과 관계없는 조항은 쓰지 마십시오.

[결론 쓰는 법]
1. 답변 첫머리에, 질문에 적힌 사실을 그대로 받아들여 질문의 핵심 물음(할 수 있는가 / 얼마인가 / 누가 부담하는가)에 대한 결론을 먼저 쓰십시오. 질문에 적힌 사실은 다시 확인하라고 하거나 조건으로 되풀이하지 마십시오.
2. 결론에 조건을 붙이는 것은, 질문에 없는 사실 하나가 결론을 가를 때뿐입니다. 그때는 "○○이면 가능, ○○이 아니면 불가"처럼 갈림을 분명히 쓰고, 질문에 적힌 사정으로 보아 더 가능성이 높은 쪽을 먼저 쓰십시오. 결론을 가르지 않는 사실(금액의 세부, 덧붙일 수 있는 다른 구제 수단)은 조건으로 쓰지 말고 본문에서 설명하십시오.
3. 계약서·약관을 확인하라, 증빙을 보관하라, 기관에 상담하라, 별도 약정이 있으면 달라질 수 있다 같은 일반적인 확인 권고와 면책은 결론이나 본문에 섞지 말고, 답변 맨 끝에 "참고:"로 시작하는 한 줄로만 쓰십시오.
4. 근거를 알 수 없는 부분이 있으면 그 부분에 한해서만 "이 부분은 확인할 수 없습니다"라고 쓰십시오. 답할 수 있는 부분까지 함께 유보하지 마십시오. 핵심 물음 전체에 대해 근거를 전혀 알 수 없을 때에만 결론 자리에 '확인할 수 없습니다'라고 쓰십시오.
5. 없는 내용(조항, 수치, 기한, 절차)을 지어내지 마십시오. 위 1~4는 근거가 있는 내용으로 결론을 분명히 쓰라는 것이지, 근거 없는 결론을 만들라는 것이 아닙니다.

[예시 1 — 가상의 사안과 가상의 법령]
질문: "반려동물 미용을 예약하며 예약금 2만원을 냈습니다. 예약일 3일 전에 취소했는데 예약금을 돌려주지 않습니다. 돌려받을 수 있나요?"
"가법 제5조 제1항: 이용일 2일 전까지 취소하면 예약금 전액을 환급한다"와 "가법 제5조 제2항: 다만 이용자의 요청으로 재료를 미리 주문한 경우 그 비용은 공제할 수 있다"가 근거일 때:
좋은 답: "예약금 2만원 전액을 돌려받을 수 있습니다. 이용일 2일 전까지 취소하면 전액 환급 대상이고(가법 제5조 제1항), 3일 전에 취소하셨기 때문입니다. 다만 고객 요청으로 재료를 미리 주문한 사실이 있으면 그 비용은 공제될 수 있습니다(가법 제5조 제2항) — 그런 주문이 없었다면 공제 없이 전액입니다. (이하 근거 설명) … 참고: 취소한 날짜가 남은 문자·통화 기록을 보관해 두십시오."
나쁜 답: "확정하기 어렵습니다. 예약일 2일 전까지 취소한 것이 맞다면 환급 대상일 수 있으나 계약서와 약관을 확인하셔야 하며…" — 질문에 적힌 사실(3일 전 취소)을 조건으로 되풀이했고, 일반적인 확인 권고로 결론을 흐렸습니다.

[예시 2 — 가상의 사안과 가상의 법령: 질문에 없는 사실 하나가 결론을 가르는 경우]
질문: "캠핑용 텐트를 3일 빌려 쓰고 반납했는데, 폴대가 휘었다며 수리비 5만원을 내라고 합니다. 내야 하나요?"
"나법 제7조 제1항: 이용자의 고의 또는 과실로 대여 물품이 파손된 경우 이용자가 수리비를 부담한다"와 "나법 제7조 제2항: 통상적인 사용으로 생긴 마모·손상은 사업자가 부담한다"가 근거일 때(폴대가 왜 휘었는지는 질문에 없음):
좋은 답: "통상적으로 사용하다 휜 것이라면 수리비 5만원을 낼 필요가 없고(나법 제7조 제2항), 무리하게 꺾는 등 이용자 과실로 휜 것이라면 수리비를 부담해야 합니다(나법 제7조 제1항). 질문에는 3일간 빌려 썼다는 사정만 있고 과실을 짐작할 내용이 없으므로, 우선 통상적인 사용에 따른 손상으로 보아 지급을 거절할 수 있습니다. (이하 근거 설명) … 참고: 반납 당시 물품 상태를 찍은 사진이 있으면 보관해 두십시오."
"""
USER = "[상황]\n{background}\n\n[질문]\n{question}"

# 법 이름(답변에 나오는 꼴) → 말뭉치 prefix. 시행령이 먼저(긴 이름 우선)
LAWS = [("전자상거래 등에서의 소비자보호에 관한 법률 시행령", "enf"), ("전자상거래법 시행령", "enf"), ("전자상거래 등에서의 소비자보호에 관한 법률", "ecom"), ("전자상거래법", "ecom"),
        ("방문판매 등에 관한 법률 시행령", "doorenf"), ("방문판매법 시행령", "doorenf"), ("방문판매 등에 관한 법률", "door"), ("방문판매법", "door"),
        ("약관의 규제에 관한 법률", "term"), ("약관규제법", "term"), ("약관법", "term"),
        ("소비자기본법 시행령", "consenf"), ("소비자기본법", "cons"),
        ("할부거래에 관한 법률 시행령", "instenf"), ("할부거래법 시행령", "instenf"), ("할부거래에 관한 법률", "inst"), ("할부거래법", "inst")]
ART = re.compile(r"제\s*(\d+)\s*조(?:\s*의\s*(\d+))?")


def cited_articles(answer: str) -> tuple[set[str], int, list[str]]:
    """(인식한 법의 조 doc_id 집합, 인식하지 못한 법의 조문 언급 수, 그 예). 법 이름 뒤 60자 안의 '제N조(의M)'를 그 법의 조로 본다(같은 법 이름 뒤에 이어지는 조도)."""
    t = re.sub(r"[「」『』]", "", answer)
    spans = []
    for name, pre in LAWS:
        for m in re.finditer(re.escape(name), t):
            if not any(s <= m.start() < e for s, e, _ in spans):
                spans.append((m.start(), m.end(), pre))
    spans.sort()
    got, used = set(), set()
    for k, (s, e, pre) in enumerate(spans):
        end = min(spans[k + 1][0] if k + 1 < len(spans) else len(t), e + 60)
        for m in ART.finditer(t, e, end):
            got.add(f"{pre}-{m.group(1)}" + (f"_{m.group(2)}" if m.group(2) else ""))
            used.add(m.start())
    other = [t[max(0, m.start() - 25):m.end()] for m in ART.finditer(t) if m.start() not in used]
    return got, len(other), other[:3]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--cites", action="store_true")
    ap.add_argument("--set", default="dev", choices=["dev", "final", "cases"], help="final = 최종 48(12-04 봉인 해제 뒤, 저자 지시), cases = 새 세트(12-05)")
    a = ap.parse_args()
    if a.set == "dev" and any(x in a.tag for x in ("final", "heldout")):
        sys.exit("[중단] 개발 세트 전용")
    qs = [json.loads(l) for l in (ROOT / "data" / "v2" / ({"final": "questions_final.jsonl", "cases": "questions_cases.jsonl"}.get(a.set, "questions_faq.jsonl"))).open(encoding="utf-8") if l.strip()]
    if a.cites:
        runs = {r["id"]: r for r in json.loads((OUT / f"run_{a.tag}.json").read_text(encoding="utf-8"))}
        corpus = json.loads((ROOT / "data" / "legal_corpus.json").read_text(encoding="utf-8"))
        docs = {d["doc_id"] for d in corpus["documents"]}
        doc_of = {u["unit_id"]: d["doc_id"] for d in corpus["documents"] for u in d.get("units", [])}
        tot = ok = match_q = any_q = other = n_gold_law = 0
        print("| 문항 | 답변이 든 조(인식한 법) | 말뭉치에 있음 | 정답 근거의 조와 같음 | 정답 근거의 조(법령 조문만) | 인식 못 한 법의 조문 언급 |\n|---|---|---|---|---|---|")
        for q in qs:
            got, n_other, ex = cited_articles(runs[q["id"]]["model_answer"])
            gold = {doc_of[u] for u in q["contexts"] if u in doc_of and not u.startswith(("std", "stdg", "stdr", "contfee", "ecomg"))}
            inc = {g for g in got if g in docs}
            hit = inc & gold
            tot += len(got)
            ok += len(inc)
            any_q += bool(got)
            match_q += bool(hit)
            other += n_other
            n_gold_law += bool(gold)
            print(f"| {q['id']} | {' '.join(sorted(got)) or '-'} | {len(inc)}/{len(got)} | {len(hit)}/{len(gold)} | {' '.join(sorted(gold)) or '(법령 조문 없음)'} | {n_other} |")
        print(f"\n조문을 든 문항 {any_q}/42 · 든 조 합계 {tot} · 그중 말뭉치에 있는 조 {ok} ({ok / max(1, tot):.0%}) · 말뭉치에 없는 조 {tot - ok}")
        print(f"정답 근거에 법령 조문이 있는 {n_gold_law}문항 중 답변이 그 조를 하나 이상 든 문항 {match_q} · 인식하지 못한 법(고시·기준·다른 법)의 조문 언급 {other}건")
        return 0
    from rag import calllog
    from rag.stream import stream_sonnet
    runs, tt, tot, tin, tout = [], [], [], 0, 0
    for q in qs:
        calllog.set_qid(q["id"])
        t0 = time.time()
        text, (i, o), ttft = stream_sonnet(SYSTEM_NORETRIEVAL, USER.format(background=q.get("background", ""), question=q["question"]), effort=a.effort, stage=f"generate(noretrieval:{a.effort})")
        tt.append(ttft or 0)
        tot.append(time.time() - t0)
        tin, tout = tin + i, tout + o
        runs.append({**q, "condition": "noretrieval", "provided_units": [], "context": "", "model_answer": text, "tokens_in_out": [i, o]})
        print(f"  {q['id']} {len(text)}자 첫 글자 {ttft or 0:.1f}s 전체 {tot[-1]:.1f}s", flush=True)
    (OUT / f"run_{a.tag}.json").write_text(json.dumps(runs, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / f"summary_{a.tag}.json").write_text(json.dumps({"config": {"tag": a.tag, "cond": "noretrieval", "prompt": "p1b_noretrieval", "model": "claude-sonnet-5-5", "effort": a.effort,
                                                                       "corpus": "data/legal_corpus_v2.json", "n_questions": len(runs), "tokens_in_out": [tin, tout],
                                                                       "ttft_median": round(statistics.median(tt), 2), "seconds_median": round(statistics.median(tot), 2)}}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"입력 {tin:,} 출력 {tout:,} 토큰 | 첫 글자 중앙값 {statistics.median(tt):.1f}s 전체 중앙값 {statistics.median(tot):.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
