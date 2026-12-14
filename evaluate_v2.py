#!/usr/bin/env python3
"""질문셋 v2 평가. v1(evaluate.py)은 재현성을 위해 그대로 둔다.

조건:
    naive        검색 1회 + 생성 1회 (v1과 같은 프롬프트)
    oracle       정답 근거 조문을 강제로 주입 — 추론 실패만 분리
    cite         검색은 naive와 같고, 조문을 [unit_id]로만 인용하도록 강제
                 → 조문 번호 오귀속이 인용 방식만으로 얼마나 줄어드는지 측정
    full         선택한 법령 전체를 컨텍스트에 넣음 (검색 없음, [unit_id] 인용)
                 → "상위 모델에 법령을 통째로 넣으면 되지 않나"에 대한 답
    oracle_full  oracle + 정답 조항의 하위 호·목·단서까지 제공 (소비자원이 '제17조제1항'처럼 항 단위로만 인용해
                 기간·금액이 적힌 호가 빠지는 문제 보완 — 모델이 원래 알던 지식으로 빈칸을 채우지 않아도 되는 상한)
    graph        법령 지식그래프 검색(kg/retrieve.py: 라우팅·재작성 → 조 단위 진입 → 관계 확장)의
                 역할별 근거 묶음을 주고 [unit_id] 인용 (Neo4j 필요). --route llm|oracle

사용:
    python evaluate_v2.py --cond naive  --tag v2_naive
    python evaluate_v2.py --cond oracle --tag v2_oracle
    python evaluate_v2.py --cond cite   --tag v2_cite
    OPENAI_MODEL=gpt-4o python evaluate_v2.py --cond full --laws ecom,enf,door,doorenf,std --tag v2_full_4o

    # 일부 세트만
    python evaluate_v2.py --cond naive --sets faq,generated --tag v2_naive_ab

출력: results/v2/{run,summary}_<tag>.json, scoring_<tag>.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from rag.backends import get_embedder  # noqa: E402
from rag.chunking import chunk_corpus, corpus_unit_ids, split_units  # noqa: E402
from rag.index import VectorIndex  # noqa: E402

V2 = ROOT / "data" / "v2"
OUT = ROOT / "results" / "v2"

ABSTAIN = ["확인할 수 없", "제공된 자료만으로", "자료에 없", "판단할 수 없"]
# 고시 ID는 숫자가 아닌 글자로 시작할 수 있다: ecomg-g10-1, stdg-b2-1086, contfee-b0-2
ID_RE = re.compile(r"\[([a-z]+-[0-9a-z][0-9a-z_\-]*)\]")

SYSTEM_NAIVE = (
    "당신은 한국 소비자 피해구제 상담을 돕는 어시스턴트입니다. "
    "아래 [참고 자료]에 실제로 적힌 내용만 근거로 답하십시오. "
    "참고 자료에 근거가 없으면 추측하지 말고 '제공된 자료만으로는 확인할 수 없습니다'라고 답하십시오. "
    "답변에는 근거가 된 조문 번호를 명시하십시오."
)
SYSTEM_CITE = (
    "당신은 한국 소비자 피해구제 상담을 돕는 어시스턴트입니다. "
    "아래 [참고 자료]에 실제로 적힌 내용만 근거로 답하십시오. "
    "근거를 밝힐 때는 각 조항 앞에 붙은 [ID]를 그대로 써서 인용하고, 조문 번호를 직접 쓰지 마십시오. "
    "예: '구매 후 7일 이내라면 철회할 수 있습니다 [ecom-17-1].' "
    "참고 자료에 근거가 없으면 '제공된 자료만으로는 확인할 수 없습니다'라고 답하십시오."
)
SYSTEM_GRAPH = (
    "당신은 한국 소비자 피해구제 상담을 돕는 어시스턴트입니다. "
    "아래 [참고 자료]는 법령 지식그래프에서 찾은 조항을 역할별로 묶은 것입니다. 각 조항은 '[조항 ID] (역할)'로 시작하며, 역할은 "
    "진입(검색으로 찾은 조항), 예외(단서·'~에도 불구하고'), 원칙, 정의, 시행령, 해석 지침, 산정 기준, 인용, 적용 순서(법이 겹칠 때 무엇을 먼저 적용하는가) 등입니다. "
    "참고 자료에 실제로 적힌 내용만 근거로 답하고, 근거를 밝힐 때는 조항 ID를 [ID] 형태 그대로 써서 인용하십시오(조문 번호를 직접 쓰지 마십시오). "
    "결론을 내리기 전에 관련 [예외]와 [적용 순서] 조항이 이 사안에 해당하는지 확인하고, 해당하면 답변에 반영하십시오. "
    "질문과 관계없는 조항은 쓰지 마십시오. 참고 자료에 근거가 없으면 '제공된 자료만으로는 확인할 수 없습니다'라고 답하십시오."
)
_P1_SIX = "6. 참고 자료의 목록·기준에 해당 업종이나 사안이 보이지 않는다는 이유만으로 '그 기준은 적용되지 않는다'고 단정하지 마십시오. 자료에 없으면 '이 부분은 제공된 자료만으로는 확인할 수 없습니다'라고만 쓰십시오.\n"
_P1_SEVEN = '7. 결론과 각 판단의 근거가 된 조항은 빠짐없이 [ID]로 인용하십시오. 답변을 줄이더라도 근거 인용은 줄이지 마십시오.\n'
SYSTEM_GRAPH_P1B = """당신은 한국 소비자 피해구제 상담을 돕는 어시스턴트입니다. 아래 [참고 자료]는 법령 지식그래프에서 찾은 조항을 역할별로 묶은 것입니다. 각 조항은 '[조항 ID] (역할)'로 시작하며, 역할은 진입(검색으로 찾은 조항), 예외(단서·'~에도 불구하고'), 원칙, 정의, 시행령, 해석 지침, 산정 기준, 인용, 적용 순서(법이 겹칠 때 무엇을 먼저 적용하는가) 등입니다.

참고 자료에 실제로 적힌 내용만 근거로 답하고, 근거를 밝힐 때는 조항 ID를 [ID] 형태 그대로 써서 인용하십시오(조문 번호를 직접 쓰지 마십시오). 결론을 내리기 전에 관련 [예외]와 [적용 순서] 조항이 이 사안에 해당하는지 확인하고, 해당하면 답변에 반영하십시오. 질문과 관계없는 조항은 쓰지 마십시오.

[결론 쓰는 법]
1. 답변 첫머리에, 질문에 적힌 사실을 그대로 받아들여 질문의 핵심 물음(할 수 있는가 / 얼마인가 / 누가 부담하는가)에 대한 결론을 먼저 쓰십시오. 질문에 적힌 사실은 다시 확인하라고 하거나 조건으로 되풀이하지 마십시오.
2. 결론에 조건을 붙이는 것은, 질문에 없는 사실 하나가 결론을 가를 때뿐입니다. 그때는 "○○이면 가능, ○○이 아니면 불가"처럼 갈림을 분명히 쓰고, 질문에 적힌 사정으로 보아 더 가능성이 높은 쪽을 먼저 쓰십시오. 결론을 가르지 않는 사실(금액의 세부, 덧붙일 수 있는 다른 구제 수단)은 조건으로 쓰지 말고 본문에서 설명하십시오.
3. 계약서·약관을 확인하라, 증빙을 보관하라, 기관에 상담하라, 별도 약정이 있으면 달라질 수 있다 같은 일반적인 확인 권고와 면책은 결론이나 본문에 섞지 말고, 답변 맨 끝에 "참고:"로 시작하는 한 줄로만 쓰십시오.
4. 참고 자료에 근거가 없는 부분이 있으면 그 부분에 한해서만 "이 부분은 제공된 자료만으로는 확인할 수 없습니다"라고 쓰십시오. 자료로 답할 수 있는 부분까지 함께 유보하지 마십시오. 핵심 물음 전체에 대해 참고 자료에 근거가 전혀 없을 때에만 결론 자리에 '제공된 자료만으로는 확인할 수 없습니다'라고 쓰십시오.
5. 참고 자료에 없는 내용(조항, 수치, 기한, 절차)을 지어내지 마십시오. 위 1~4는 자료에 있는 내용으로 결론을 분명히 쓰라는 것이지, 자료에 없는 결론을 만들라는 것이 아닙니다.
6. 참고 자료의 목록·기준에 해당 업종이나 사안이 보이지 않는다는 이유만으로 '그 기준은 적용되지 않는다'고 단정하지 마십시오. 자료에 없으면 '이 부분은 제공된 자료만으로는 확인할 수 없습니다'라고만 쓰십시오.

[예시 1 — 가상의 사안과 가상의 조항 ID]
질문: "반려동물 미용을 예약하며 예약금 2만원을 냈습니다. 예약일 3일 전에 취소했는데 예약금을 돌려주지 않습니다. 돌려받을 수 있나요?"
참고 자료에 "[가법-5-1] 이용일 2일 전까지 취소하면 예약금 전액을 환급한다"와 "[가법-5-2] 다만 이용자의 요청으로 재료를 미리 주문한 경우 그 비용은 공제할 수 있다"가 있을 때:
좋은 답: "예약금 2만원 전액을 돌려받을 수 있습니다. 이용일 2일 전까지 취소하면 전액 환급 대상이고 [가법-5-1], 3일 전에 취소하셨기 때문입니다. 다만 고객 요청으로 재료를 미리 주문한 사실이 있으면 그 비용은 공제될 수 있습니다 [가법-5-2] — 그런 주문이 없었다면 공제 없이 전액입니다. (이하 근거 설명) … 참고: 취소한 날짜가 남은 문자·통화 기록을 보관해 두십시오."
나쁜 답: "제공된 자료만으로는 확정하기 어렵습니다. 예약일 2일 전까지 취소한 것이 맞다면 환급 대상일 수 있으나 계약서와 약관을 확인하셔야 하며…" — 질문에 적힌 사실(3일 전 취소)을 조건으로 되풀이했고, 일반적인 확인 권고로 결론을 흐렸습니다.

[예시 2 — 가상의 사안과 가상의 조항 ID: 질문에 없는 사실 하나가 결론을 가르는 경우]
질문: "캠핑용 텐트를 3일 빌려 쓰고 반납했는데, 폴대가 휘었다며 수리비 5만원을 내라고 합니다. 내야 하나요?"
참고 자료에 "[나법-7-1] 이용자의 고의 또는 과실로 대여 물품이 파손된 경우 이용자가 수리비를 부담한다"와 "[나법-7-2] 통상적인 사용으로 생긴 마모·손상은 사업자가 부담한다"가 있을 때(폴대가 왜 휘었는지는 질문에 없음):
좋은 답: "통상적으로 사용하다 휜 것이라면 수리비 5만원을 낼 필요가 없고 [나법-7-2], 무리하게 꺾는 등 이용자 과실로 휜 것이라면 수리비를 부담해야 합니다 [나법-7-1]. 질문에는 3일간 빌려 썼다는 사정만 있고 과실을 짐작할 내용이 없으므로, 우선 통상적인 사용에 따른 손상으로 보아 지급을 거절할 수 있습니다. (이하 근거 설명) … 참고: 반납 당시 물품 상태를 찍은 사진이 있으면 보관해 두십시오."
"""
SYSTEM_GRAPH_P1C = SYSTEM_GRAPH_P1B.replace(_P1_SIX, _P1_SIX + _P1_SEVEN)  # 12-02 저자: P1b + 근거 인용 유지 문장(7번)
assert _P1_SEVEN in SYSTEM_GRAPH_P1C
_P1_REC = "7. 품목별 소비자분쟁해결기준은 당사자 사이에 별도의 약정이 없을 때 합의·권고의 기준이 됩니다. 기준표의 내용을 법률상 의무처럼 단정하지 말고, 계약서에 다른 약정이 있으면 그 약정의 효력이 먼저 문제된다는 점을 전제로 쓰십시오.\n"
SYSTEM_GRAPH_P1B_REC = SYSTEM_GRAPH_P1B.replace(_P1_SIX, _P1_SIX + _P1_REC)  # 12-04 저자: P1b + 권고 기준 문장(병행 검색 재측정 (나)용)
assert SYSTEM_GRAPH_P1B_REC != SYSTEM_GRAPH_P1B
_P1_APP = "8. 조항을 인용할 때는 그 조항을 질문에 적힌 사실에 대어 보면 어떤 결론이 되는지를 함께 쓰십시오. 조항의 일반적인 내용만 소개하고 끝내지 마십시오.\n"
SYSTEM_GRAPH_P1B_REC_APP = SYSTEM_GRAPH_P1B_REC.replace(_P1_REC, _P1_REC + _P1_APP)  # 12-04 저자: + 사안 적용 문장(8번) — 실험
assert _P1_APP in SYSTEM_GRAPH_P1B_REC_APP
PROMPTS = {"v1": None, "p1b": SYSTEM_GRAPH_P1B, "p1c": SYSTEM_GRAPH_P1C, "p1b_rec": SYSTEM_GRAPH_P1B_REC, "p1b_rec_app": SYSTEM_GRAPH_P1B_REC_APP}  # v1 = SYSTEM_GRAPH(최종 설정). p1b = 12-02 결론 방식 실험(저자 확정 문안)
USER_TMPL = "[상황]\n{background}\n\n[질문]\n{question}\n\n[참고 자료]\n{context}"


# --------------------------------------------------------------------------- #
def load_questions(sets: list[str]) -> list[dict]:
    qs = []
    for name in sets:
        p = V2 / f"questions_{name}.jsonl"
        if not p.exists():
            print(f"[건너뜀] {p.name} 없음", file=sys.stderr)
            continue
        qs += [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
    return qs


class Chat:
    def __init__(self, kind: str):
        self.kind = kind
        if kind == "openai":
            from openai import OpenAI
            base = os.getenv("OPENAI_BASE_URL")
            self.client = OpenAI(base_url=base) if base else OpenAI()
            self.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        elif kind == "anthropic":
            import anthropic
            self.client = anthropic.Anthropic()
            self.model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
            self.effort = os.getenv("ANTHROPIC_EFFORT", "high")
            self.usage: list[tuple[int, int]] = []
        else:
            self.model = "mock"

    def __call__(self, system: str, user: str) -> str:
        if self.kind == "mock":
            ids = ID_RE.findall(user)
            return f"검증용 답변입니다 [{ids[0]}]." if ids else "제공된 자료만으로는 확인할 수 없습니다."
        if self.kind == "openai":
            r = self.client.chat.completions.create(
                model=self.model, temperature=0,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}])
            return (r.choices[0].message.content or "").strip()
        if os.getenv("EVAL_STREAM") == "1":  # 12-03: 스트리밍으로 불러 첫 글자까지 시간(ttft)을 호출 기록에 남긴다(추론 강도 측정용). 답변 글은 같다
            from rag.stream import stream_sonnet
            text, usage, _ = stream_sonnet(system, user, model=self.model, effort=self.effort, client=self.client, stage=f"generate(stream:{self.effort})")
            self.usage.append(usage)
            return text
        # Sonnet 5.5·Opus 5.5는 temperature를 받지 않고(400) 적응형 사고가 켜져 있다 → 사고 깊이는 effort로 고정해 기록
        r = self.client.messages.create(model=self.model, max_tokens=16000, system=system,
                                        output_config={"effort": self.effort},
                                        messages=[{"role": "user", "content": user}])
        self.usage.append((r.usage.input_tokens, r.usage.output_tokens))
        text = "".join(b.text for b in r.content if b.type == "text").strip()
        if r.stop_reason == "max_tokens":
            print("  [경고] 답변이 max_tokens에서 잘림", file=sys.stderr)
        if r.stop_reason == "refusal":  # 다른 모델로 대체 생성하지 않는다(측정 오염) — 거부로 기록
            print("  [경고] 모델이 응답을 거절함(refusal)", file=sys.stderr)
        return text


def unit_table(corpus: dict) -> dict[str, dict]:
    tbl = {}
    for d in corpus["documents"]:
        for u in split_units(d):
            tbl[u.unit_id] = {"text": u.rendered, "doc": d, "prefix": d["doc_id"].split("-")[0]}
    return tbl


def parents(uid: str, tbl) -> list[str]:
    """호·단서는 상위 항 문장 없이는 뜻이 안 통한다(예: '…한 경우' + '철회할 수 없다').
    ecom-17-2-1 → [ecom-17-2], ecom-17-2-1-proviso → [ecom-17-2, ecom-17-2-1]."""
    doc_id = tbl[uid]["doc"]["doc_id"]
    parts, chain = uid.split("-"), []
    n_doc = len(doc_id.split("-"))
    for k in range(n_doc + 1, len(parts)):
        p = "-".join(parts[:k])
        if p in tbl:
            chain.append(p)
    return chain


def fmt_units(ids, tbl, with_parents: bool = True) -> str:
    out, shown = [], set()
    for uid in ids:
        if uid not in tbl:  # 코퍼스에 없는 gold — 시작 시 경고로 이미 알렸다
            continue
        d = tbl[uid]["doc"]
        head = f"{d.get('law', '')} {d.get('article', '')}({d.get('title', '')})".strip()
        if with_parents:
            for p in parents(uid, tbl):
                if p not in shown and p not in ids:
                    out.append(f"[{p}] {head} {tbl[p]['text']}  ※상위 조항(맥락)")
                    shown.add(p)
        out.append(f"[{uid}] {head} {tbl[uid]['text']}")
        shown.add(uid)
    return "\n".join(out)


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=["naive", "oracle", "oracle_full", "cite", "full", "graph"])
    ap.add_argument("--sets", default="faq,generated,routing,oos,proc",
                    help="data/v2/questions_<이름>.jsonl (예: faq, heldout)")
    ap.add_argument("--route", default="llm", choices=["llm", "oracle"],
                    help="graph 조건의 라우팅 (oracle = dispute_type으로 정답 Category)")
    ap.add_argument("--items", default="none", choices=["none", "llm"],
                    help="graph 조건의 품목 라우팅 (llm = retrieve.route_items, dispute_standard로 라우팅됐을 때만)")
    ap.add_argument("--fill", type=int, default=0,
                    help="graph 조건: 묶음이 이 수 미만이면 범위 안 flat 차순위로 채움 (11-17 예산 대조 fill61). 0 = 현행 pack40")
    ap.add_argument("--flat", type=int, default=0,
                    help="graph 조건을 flat으로: 조 단위 진입·확장 없이 범위 안 hybrid 상위 N개 (B1 flat 61 = --flat 61). 11-23 최종 평가 조건")
    ap.add_argument("--no-route", action="store_true",
                    help="--flat과 함께: 라우팅 범위를 끔(질의 재작성·hybrid·예산은 같음) = '범위 없는 flat 61'. 11-23 저자 추가 조건")
    ap.add_argument("--embedder", default="openai", choices=["tfidf", "openai", "local"])
    ap.add_argument("--llm", default="openai", choices=["openai", "anthropic", "mock"])
    ap.add_argument("--chunking", default="fixed", choices=["fixed", "article"])
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--laws", default="ecom,enf,door,doorenf,term,std",
                    help="full 조건에서 컨텍스트에 넣을 법령 prefix")
    ap.add_argument("--corpus", default=str(ROOT / "data" / "legal_corpus.json"))
    ap.add_argument("--include-handmade", action="store_true",
                    help="v1용 수작업 분쟁해결기준 요약문도 포함")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ids", default="", help="쉼표로 문항 id 지정 (예: 검수 후 새로 들어온 문항만 생성)")
    ap.add_argument("--unseal", action="store_true",
                    help="최종 테스트셋(final)은 6주차 최종 평가 전까지 봉인. 이 플래그 없이는 실행하지 않는다 (11-12)")
    ap.add_argument("--fixed-from", default="",
                    help="쉼표로 기존 실행 tag. 근거 묶음을 다시 만든 뒤 그 실행의 provided_units와 같은지 확인하고, "
                         "하나라도 다르면 생성 전에 멈춘다 (생성 모델만 바꿔 재측정할 때)")
    ap.add_argument("--packs-from", default="",
                    help="graph 조건: 검색을 다시 하지 않고 저장된 묶음(단위 ID 목록)을 그대로 쓴다. '파일경로:키' "
                         "(예: results/kg/packs_flat61_dev.json:b1_61). 임베딩·라우터 호출 없음. 12-02 저자 지시(OpenAI 불가 기간) — "
                         "결과는 '묶음은 저장본 재사용'으로 표기한다. flat 묶음 전용(역할은 모두 '진입').")
    ap.add_argument("--prompt", default="v1", choices=["v1", "p1b", "p1c", "p1b_rec", "p1b_rec_app"], help="graph 조건의 시스템 프롬프트. v1 = 최종 설정(SYSTEM_GRAPH), p1b = 결론 방식 실험(12-02)")
    ap.add_argument("--context-from", default="",
                    help="graph 조건: 기존 실행 tag의 근거 묶음 글(context)과 provided_units를 그대로 쓴다(검색·임베딩·라우터 호출 없음). 프롬프트만 바꿔 비교할 때")
    args = ap.parse_args()
    # 태그에 \ / 공백 등이 섞이면 파일 경로가 깨져 실행 끝에 결과를 잃는다 → 미리 정리
    clean = re.sub(r"[^0-9A-Za-z_\-]", "", args.tag)
    if clean != args.tag:
        print(f"[안내] 태그 '{args.tag}' → '{clean}' (파일명에 쓸 수 없는 문자 제거)")
        args.tag = clean

    corpus = json.loads(Path(args.corpus).read_text(encoding="utf-8"))
    if not args.include_handmade:  # v1용 수작업 요약문(std-fitness 등)은 공식 원문이 아니므로 제외
        corpus = {**corpus, "documents": [d for d in corpus["documents"] if not d.get("handmade")]}
    tbl = unit_table(corpus)
    valid = corpus_unit_ids(corpus)
    qs = load_questions(args.sets.split(","))
    if args.ids:
        qs = [q for q in qs if q["id"] in set(args.ids.split(","))]
    if not qs:
        sys.exit("문항이 없습니다. data/v2/questions_*.jsonl 을 확인하세요.")

    bad = {q["id"]: [c for c in q["contexts"] for u in c.split("|") if u not in valid] for q in qs}  # 'a|b' = 둘 중 하나(12-04)
    bad = {k: v for k, v in bad.items() if v}
    if bad:
        print("[경고] 코퍼스에 없는 contexts:", bad, file=sys.stderr)

    chat = Chat(args.llm)
    cite_mode = args.cond in ("cite", "full", "graph")
    system = SYSTEM_GRAPH if args.cond == "graph" else SYSTEM_CITE if cite_mode else SYSTEM_NAIVE
    if args.prompt != "v1":
        if args.cond != "graph":
            sys.exit("--prompt는 --cond graph에서만 씁니다.")
        system = PROMPTS[args.prompt]
    ctx_from = {}
    if args.context_from:
        ctx_from = {r["id"]: r for r in json.loads((OUT / f"run_{args.context_from}.json").read_text(encoding="utf-8"))}

    if args.no_route and not args.flat:
        sys.exit("--no-route는 --flat과 함께만 씁니다.")
    if "final" in args.sets.split(",") and not args.unseal:
        sys.exit("최종 테스트셋은 봉인 중입니다. 최종 평가에서만 --unseal과 함께 실행하세요 (analyze/check_seal.py 참고).")

    driver = None
    extra_cfg: dict = {}  # 실행 설정 기록 (코드 리뷰 M8, 11-12)
    if args.cond == "graph":  # 법령 지식그래프 검색 (Neo4j 필요)
        sys.path.insert(0, str(ROOT / "kg"))
        import retrieve as rt  # noqa: E402
        from retrieve import analyze, format_pack, retrieve, route_items  # noqa: E402
        from build_graph import connect  # noqa: E402
        from eval_retrieval import ORACLE, git_commit  # noqa: E402
        driver = connect()
        extra_cfg = {"router_version": rt.ROUTER_VERSION, "route_model": rt.CHAT_MODEL, "embed_model": rt.EMBED_MODEL,
                     "item_version": rt.ITEM_VERSION, "retrieve": {"k": 8, "budget": 40, "pool": 400, "by_article": not args.flat, "fill": args.fill, "flat": args.flat, "no_route": args.no_route},
                     "git_commit": git_commit(),
                     "graph": {k: driver.execute_query(c)[0][0]["n"] for k, c in (
                         ("units", "MATCH (u:Unit) RETURN count(u) AS n"),
                         ("sub_of", "MATCH ()-[r:SUB_OF]->() RETURN count(r) AS n"),
                         ("semantic", "MATCH ()-[r:REFERS_TO|DELEGATES_TO|OVERRIDES|USES_TERM]->() RETURN count(r) AS n"))}}

    index = None
    if args.cond in ("naive", "cite"):
        # cite 조건은 청크 안의 각 조항에 ID를 붙여야 하므로 항 단위 청킹을 쓴다
        strategy = "article" if args.cond == "cite" else args.chunking
        chunks = chunk_corpus(corpus, strategy=strategy)
        index = VectorIndex(get_embedder(args.embedder)).build(chunks)
        print(f"청킹 {strategy}, 청크 {len(chunks)}개")

    full_ctx = None
    if args.cond == "full":
        keep = set(args.laws.split(","))
        ids = [u for u in tbl if tbl[u]["prefix"] in keep]
        full_ctx = fmt_units(ids, tbl)
        print(f"법령 전체 주입: 조항 {len(ids)}개, 약 {len(full_ctx):,}자 "
              f"(토큰 수는 모델 토크나이저에 따라 다름 — 컨텍스트 한도 확인)")

    stored, stored_key = None, ""
    if args.packs_from:
        if args.cond != "graph" or not (args.flat or args.fill):
            sys.exit("--packs-from은 --cond graph --flat N(flat 묶음) 또는 --fill N(그래프 묶음, 역할 포함)과 함께만 씁니다.")
        path, stored_key = args.packs_from.rsplit(":", 1)
        stored = json.loads(Path(path).read_text(encoding="utf-8"))
        stored = stored.get("packs", stored)  # kg/eval_v2.py 묶음 파일은 {"graph", "packs"} 꼴
        if any(len(stored[q["id"]][stored_key]) > (args.flat or args.fill) for q in qs):
            sys.exit("[중단] 저장 묶음 크기가 --flat보다 큼")
        extra_cfg["packs_from"] = args.packs_from
    if args.context_from:
        extra_cfg["context_from"] = args.context_from
    extra_cfg["prompt"] = args.prompt
    fixed = {}
    for tag in filter(None, args.fixed_from.split(",")):
        fixed.update({r["id"]: r["provided_units"]
                      for r in json.loads((OUT / f"run_{tag}.json").read_text(encoding="utf-8"))})

    print(f"모델 {chat.model}, 문항 {len(qs)}개, 조건 {args.cond}")
    runs, rows, contexts = [], [], {}
    for q in qs:
        gold = set(q["contexts"])
        query = f"{q.get('background', '')}\n{q['question']}".strip()
        provided: list[str] = []

        if args.cond == "full":
            context = full_ctx
            provided = None  # 전체가 제공됨
        elif args.cond == "oracle":
            provided = list(q["contexts"])
            context = fmt_units(provided, tbl) if provided else "(근거 조항 없음)"
        elif args.cond == "oracle_full":
            gold_ids = list(q["contexts"])
            provided = [u for u in tbl if u in gold_ids or any(u.startswith(g + "-") for g in gold_ids)]
            context = fmt_units(provided, tbl) if provided else "(근거 조항 없음)"
        elif args.cond == "graph" and ctx_from:
            provided, context = list(ctx_from[q["id"]]["provided_units"]), ctx_from[q["id"]]["context"]
        elif args.cond == "graph" and stored is not None:
            roles = stored[q["id"]].get("roles", {})  # 그래프 묶음(kg/eval_v2.py)은 확장 단위의 역할을 함께 저장한다. 없으면 모두 '진입'
            pack = rt.Pack(query, [], [], [rt.Item(u, roles.get(u, "진입"), "저장본 재사용") for u in stored[q["id"]][stored_key]])
            rt.fill_text(driver, pack.items)
            if any(not i.text for i in pack.items):
                sys.exit(f"[중단] 저장 묶음의 단위가 그래프에 없음: {q['id']} {[i.unit_id for i in pack.items if not i.text][:5]}")
            provided = pack.unit_ids
            context = format_pack(pack)
        elif args.cond == "graph":
            info = analyze(driver, query)
            cats = ORACLE.get(q.get("dispute_type", ""), []) if args.route == "oracle" else info["categories"]
            items = route_items(driver, query) if args.items == "llm" and "dispute_standard" in cats else None
            if args.flat:  # B1 flat N (라우팅 범위 안) / --no-route면 범위 없는 flat N
                pack = retrieve(driver, query, None if args.no_route else cats, k=args.flat, expand_on=False,
                                rewrite=info, by_article=False, items=None if args.no_route else items)
            else:
                pack = retrieve(driver, query, cats, rewrite=info, by_article=True, items=items, fill=args.fill)
            provided = pack.unit_ids
            context = format_pack(pack)
        else:
            hits = index.search(query, top_k=args.top_k)
            if cite_mode:
                for h in hits:
                    provided += [u for u in h.chunk.units_full if u not in provided]
                context = fmt_units(provided, tbl)
            else:
                # 고정 모드: 청크 임베딩을 실행마다 새로 받아 값이 미세하게 달라지고, 점수 차가 작은 4·5위가 뒤바뀐다
                # → 묶음이 기존과 다르면 색인을 다시 만들어 같은 결과가 나올 때까지 (최대 5회)
                for tries in range(5):
                    provided = []
                    for h in hits:
                        provided += [u for u in h.chunk.units_full if u not in provided]
                    if q["id"] not in fixed or provided == fixed[q["id"]]:
                        break
                    print(f"  {q['id']}: 근거 묶음이 기존과 달라 색인 재구성 ({tries + 1})")
                    index = VectorIndex(get_embedder(args.embedder)).build(chunks)
                    hits = index.search(query, top_k=args.top_k)
                context = "\n\n".join(f"({h.rank}) {h.chunk.text}" for h in hits)

        if args.cond == "cite" and q["id"] in fixed:
            # 질문 임베딩이 호출마다 미세하게 달라 4위 근처 순위가 바뀐다 → 저장된 조항 목록으로 같은 자료를 다시 만든다
            provided = fixed[q["id"]]
            context = fmt_units(provided, tbl)
        contexts[q["id"]] = (provided, context)
    if fixed:  # 근거 묶음이 기존 실행과 같은지 생성 전에 전부 확인
        diff = [i for i, (p, _) in contexts.items() if i not in fixed or p != fixed[i]]
        if diff:
            sys.exit(f"[중단] 근거 묶음이 기존 실행({args.fixed_from})과 다름: {diff}")
        print(f"근거 묶음 {len(contexts)}개가 기존 실행({args.fixed_from})과 같음을 확인")

    for q in qs:
        gold = set(q["contexts"])
        provided, context = contexts[q["id"]]
        from rag import calllog
        with calllog.stage("generate", qid=q["id"]):
            answer = chat(system, USER_TMPL.format(background=q.get("background", ""),
                                                   question=q["question"], context=context))
        usage = list(chat.usage[-1]) if args.llm == "anthropic" and chat.usage else None  # 문항당 입력·출력 토큰(11-17)

        rec = None
        if gold and provided is not None:
            rec = len(gold & set(provided)) / len(gold)
        cited = set(ID_RE.findall(answer)) if cite_mode else set()
        invalid = sorted(cited - valid)
        outside = sorted((cited & valid) - set(provided)) if (cite_mode and provided is not None) else []
        gold_hit = (len(cited & gold) / len(gold)) if (cite_mode and gold) else None

        row = {
            "id": q["id"], "source": q["source"], "n_hops": q.get("n_hops", 0),
            "dispute_type": q.get("dispute_type", ""),
            "recall": "" if rec is None else f"{rec:.2f}",
            "full_recall": "" if rec is None else str(rec >= 1.0),
            "abstained": str(any(p in answer for p in ABSTAIN)),
            "cited_ids": " ".join(sorted(cited)),
            "cited_invalid": " ".join(invalid),
            "cited_outside_context": " ".join(outside),
            "cite_gold_hit": "" if gold_hit is None else f"{gold_hit:.2f}",
        }
        rows.append(row)
        runs.append({**q, "condition": args.cond, "provided_units": provided, "context": context,
                     "model_answer": answer, **({"tokens_in_out": usage} if usage else {})})
        print(f"  {q['id']:16} hop={row['n_hops']} recall={row['recall'] or '-':>4} "
              f"cite_hit={row['cite_gold_hit'] or '-':>4} invalid={len(invalid)}")

    if driver is not None:
        driver.close()

    # ---- 요약 ----
    def mean(vals):
        vals = [float(v) for v in vals if v != ""]
        return round(sum(vals) / len(vals), 3) if vals else None

    by = defaultdict(list)
    for r in rows:
        by[(r["source"], r["n_hops"])].append(r)
    summary = {
        "config": {**vars(args), "model": chat.model, "n_questions": len(rows), **extra_cfg,
                   **({"effort": chat.effort,
                       "tokens_in_out": [sum(u[0] for u in chat.usage), sum(u[1] for u in chat.usage)]}
                      if args.llm == "anthropic" else {})},
        "full_recall_rate": mean([1.0 if r["full_recall"] == "True" else 0.0
                                  for r in rows if r["full_recall"] != ""]),
        "abstain_rate": mean([1.0 if r["abstained"] == "True" else 0.0 for r in rows]),
        # 세트마다 '거부가 정답'인지가 달라 전체 평균은 오해를 부른다 → 세트별로 따로 본다
        "abstain_by_source": {
            src: mean([1.0 if r["abstained"] == "True" else 0.0 for r in rows if r["source"] == src])
            for src in sorted({r["source"] for r in rows})
        },
        "cite_gold_hit_mean": mean([r["cite_gold_hit"] for r in rows]),
        "answers_with_invalid_ids": sum(1 for r in rows if r["cited_invalid"]),
        "answers_citing_outside_context": sum(1 for r in rows if r["cited_outside_context"]),
        "by_source_hop": {
            f"{s}/{h}hop": {
                "n": len(g),
                "full_recall_rate": mean([1.0 if r["full_recall"] == "True" else 0.0
                                          for r in g if r["full_recall"] != ""]),
                "cite_gold_hit": mean([r["cite_gold_hit"] for r in g]),
            } for (s, h), g in sorted(by.items())
        },
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"run_{args.tag}.json").write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / f"summary_{args.tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT / f"scoring_{args.tag}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "n_hops", "상황", "질문", "정답", "기대 안내기관", "모델 답변",
                    "결론정확성(0/1/2)", "근거적합성(0/1/2)", "안내적절성(0/1/2)", "멈춘 지점", "메모"])
        for q, r in zip(qs, runs):
            agencies = ", ".join(q.get("expected_route", {}).get("agencies", []))
            w.writerow([q["id"], q["source"], q.get("n_hops", 0), q.get("background", ""),
                        q["question"], q["answer"], agencies, r["model_answer"], "", "", "", "", ""])

    print("\n===== 요약 =====")
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, ensure_ascii=False, indent=2))
    print(f"\n저장: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
