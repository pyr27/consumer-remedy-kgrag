"""LangGraph 상태. 노드는 이 dict의 일부 키를 돌려주고 LangGraph가 덮어쓴다."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict


def _merge(a: dict | None, b: dict | None) -> dict:
    return {**(a or {}), **(b or {})}


class PackItem(TypedDict):
    unit_id: str
    role: str
    text: str


class LoopState(TypedDict, total=False):
    qid: str
    question: str
    background: str
    scope: str                    # in_scope | guide_only | out_of_scope (기록용, 평가 모드에서는 분기하지 않음)
    pack: list[PackItem]          # 1차 묶음(fill61)
    context: str                  # Sonnet 입력용 '[ID] (역할) 경로\n본문' 묶음
    answers: list[str]            # Sonnet 원문(꼬리 블록 포함). [1차] 또는 [1차, 재생성]
    tails: list[dict]             # parse_tail 결과(답변별)
    code_checks: list[dict]       # verify_code 결과(답변별)
    llm_checks: list[dict]        # verify_llm 결과(답변별)
    regen_reasons: list[str]      # 재생성 사유: code1 / code2 / unsupported / exception
    calls: list[dict]             # 모델 호출 기록 {model, kind, tokens_in, tokens_out}
    final_type: str               # 확정 | 조건부 | 보류 (finalize가 정한 것)
    final_action: str             # none / partial_to_conditional / regen_ok / regen_to_hold / ...
    final_answer: str             # 사용자·채점용 텍스트(꼬리 블록 제거 + 층위 표기)
    first_answer: str             # 1차 답변을 같은 형식으로 finalize한 것(루프 전 비교용)
    categories: list[str]         # 라우팅된 Category(절차 규칙표 1단 선택용)
    guide_type: str               # 범위 밖 유형(agency_guide.csv)
    procedure: str                # 절차 안내 텍스트(채점 대상 아님, 화면 표시용)
    meta: dict[str, Any]
    q: dict[str, Any]             # 평가 문항 원본(묶음 고정·라우팅용)
    # --- 되묻기(clarify=True일 때만 쓰인다, docs/clarify_v1.md) ---
    clarify_questions: list[dict]   # 낸 확인 질문 [{id, fact, question, kind, choices, (item_ids)}] — 0~3개
    clarify_dropped: list[dict]     # 모델이 골랐지만 코드가 버린 항목과 사유
    clarify_answers: dict[str, str] # {질문 id: 고른 라벨}
    confirmed_facts: list[dict]     # [{id, fact, label, legal}]
    unknown_facts: list[dict]       # [{id, fact}] — "모르겠어요"
    fact_block: str                 # 생성·채점 입력에 붙이는 확인 문답 블록
    route_override: list[str]       # 응답 반영 뒤의 거래 유형(바뀐 경우)
    clarify_item: str               # 사용자가 고른 업종(품목 id)
    rerouted: dict[str, Any]        # {"before": [...], "after": [...], "item": ...} — 바뀐 경우만
    timings: Annotated[dict, _merge]  # 단계별 시간(초): route, retrieve, select, apply_retrieve, generate
