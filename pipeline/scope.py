"""범위 판별 v2 (11-21 저자 지시).

- 별도 gpt-4o-mini 호출. 기본은 in_scope이고, 명시한 유형에 해당할 때만 guide_only/out_of_scope.
- (선택, 11-23부터 기본 끔) 라우터(analyze v2)가 거래 유형(6종)이나 품목을 냈으면 in_scope로 덮어쓴다.
  라우터 v2는 모든 질문에 거래 유형을 내서 범위 밖 6문항을 in_scope로 바꿨기 때문에 저자 결정으로 끔.
  dispute_standard·standard_terms만 나온 경우는 거래 유형이 아니므로 덮어쓰지 않는다(품목이 나오면 덮어씀).
v1(eval_loop.SCOPE_PROMPT)은 개발 42 중 8문항을 범위 밖으로 오판했다(11-21).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "results" / "kg" / "scope_cache.jsonl"
TRANSACTION = {"ecommerce", "door_sales", "multilevel", "continuous", "installment", "prepaid"}
VERSION = "scope-v2r2"  # v2 → r1(수정 1회째): 약관 효력 규칙·'법률 판단 필요'는 범위 밖 사유 아님
#                        → r2(수정 2회째, 마지막): 철회·환불 '방법' 질문, 사업자에게 청구받은 금액(면책금 등)은 사고가 끼어도 in_scope

SCOPE_PROMPT_V2 = """다음 질문이 소비자 상담 시스템의 판단 범위 안인지 정하세요. **기본은 in_scope입니다.**
상품·서비스를 사고 쓰는 과정에서 사업자와 생긴 문제(환불·청약철회·해지·위약금·하자·수리·교환·배송·반품비·약관·계약 조건 등)는
업종과 관계없이 in_scope입니다.
- 이 시스템은 바로 그 법률 판단을 하는 시스템입니다. "법률 판단이 필요하다", "해석이 필요하다"는 범위 밖 사유가 아닙니다.
- 사업자의 약관·자체 규정·계약서 조항이 유효한지(면책·책임 전가·일방 결정 등)를 묻는 질문은
  보험·운송·금융 등 업종과 관계없이 in_scope입니다.
- 청약철회·환불·해지를 어떻게 하면 되는지(방법·절차·상대방 연락)를 묻는 질문도 in_scope입니다.
- 사업자(렌터카·대여·수리업체 등)가 계약·약관을 근거로 소비자에게 청구한 금액(면책금·수리비·위약금)을 내야 하는지는
  사고가 원인이어도 in_scope입니다. 사고 당사자 사이의 과실비율을 묻는 경우만 guide_only입니다.

아래에 해당할 때만 범위 밖으로 판정합니다.
- guide_only(판단 대신 담당 기관만 안내): 의료·성형 시술의 과실 여부, 보험금을 지급받을 수 있는지(보험사고·보상 범위 판단),
  교통사고 과실비율, 전세·임대차(보증금·집주인 분쟁)
- out_of_scope(소비자 분쟁이 아님): 개인 간 다툼(층간소음·이웃·가족·이혼), 임금·노동, 형사 고소, 세금·관세 등
  사업자와 소비자 사이의 거래가 아닌 분쟁

JSON으로만 답하세요: {{"scope": "in_scope|guide_only|out_of_scope", "reason": "한 문장"}}

질문:
{question}"""


def _load() -> dict:
    cache = {}
    if CACHE.exists():
        for line in CACHE.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                cache[r["key"]] = r["value"]
    return cache


def llm_scope(question: str, chat_json, model: str, cache: dict | None = None,
              prompt_tmpl: str = SCOPE_PROMPT_V2, version: str = VERSION) -> dict:
    cache = _load() if cache is None else cache
    prompt = prompt_tmpl.format(question=question)
    key = hashlib.sha1(f"{version}|{model}|{prompt}".encode()).hexdigest()
    if key not in cache:
        cache[key] = chat_json(prompt)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with CACHE.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"key": key, "value": cache[key]}, ensure_ascii=False) + "\n")
    got = cache[key]
    s = str(got.get("scope", "")).strip()
    return {"scope": s if s in ("in_scope", "guide_only", "out_of_scope") else "in_scope", "reason": str(got.get("reason", ""))}


def decide_scope(llm: str, categories: list[str], items: list[str] | None) -> tuple[str, bool]:
    """(최종 scope, 덮어썼는가). 거래 유형 또는 품목이 있으면 in_scope."""
    if llm != "in_scope" and (TRANSACTION & set(categories) or items):
        return "in_scope", True
    return llm, False
