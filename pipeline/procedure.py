"""절차 판단 3단 규칙표 + 범위 밖 기관 안내 (11-21). 절차 판단은 LLM 없이 표만 쓴다.

- data/procedure_rules.csv: 거래 유형별 1단(사업자에게 직접 요구) + 공통 2단(1372·소비자원 피해구제) + 공통 3단(소비자분쟁조정위원회).
  법령 근거 칸은 코퍼스 unit_id만(테스트가 존재를 검사). 결론이 확정·조건부면 1단부터, 보류면 2단부터.
- data/agency_guide.csv: 범위 밖 유형 9종 문구·기관. 유형은 범위 밖일 때만 mini 1회로 고른다(scope 프롬프트는 수정 한도를 다 써서 그대로 둠).
두 표 모두 AI 초안이며 저자 검토 대기. 소비자원 절차 FAQ(평가 전용)는 작성에 쓰지 않았다.
"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RULES = ROOT / "data" / "procedure_rules.csv"
AGENCIES = ROOT / "data" / "agency_guide.csv"
CATEGORY_ORDER = ("ecommerce", "door_sales", "continuous", "dispute_standard", "standard_terms")


@lru_cache(maxsize=1)
def load_rules() -> list[dict]:
    with RULES.open(encoding="utf-8") as f:
        return [{**r, "step": int(r["step"]), "law_ids": r["law_ids"].split()} for r in csv.DictReader(f)]


@lru_cache(maxsize=1)
def load_agencies() -> dict[str, dict]:
    with AGENCIES.open(encoding="utf-8") as f:
        return {r["guide_type"]: r for r in csv.DictReader(f)}


def procedure_steps(categories: list[str], final_type: str) -> list[dict]:
    """적용할 단계 행들. 1단은 **라우터가 낸 순서대로**(첫째가 주 거래 유형, 최대 2개), 없으면 default.
    11-23 데모 점검: 고정 순서(CATEGORY_ORDER)로 고르면 세탁기 하자(dispute_standard, ecommerce)에 전자상거래 청약철회가,
    필라테스 해지(continuous, door_sales)에 방문판매 청약철회가 첫 단계로 나와 라우터 순서로 바꿈."""
    rules = load_rules()
    steps = []
    if final_type != "보류":
        ordered = [c for c in categories if c in CATEGORY_ORDER]
        first = [r for c in ordered for r in rules if r["step"] == 1 and r["category"] == c][:2]
        steps += first or [r for r in rules if r["step"] == 1 and r["category"] == "default"]
    steps += [r for r in rules if r["category"] == "all"]
    return steps


CATEGORY_WHEN = {"ecommerce": "인터넷·모바일 등 통신판매로 산 경우", "door_sales": "방문·전화권유로 계약한 경우",
                 "continuous": "헬스·학습지 등 계속거래 계약인 경우", "dispute_standard": "제품 하자·품목별 보상 기준이 쟁점인 경우",
                 "standard_terms": "약관 조항이 쟁점인 경우"}


def procedure_text(categories: list[str], final_type: str) -> str:
    """단계는 번호 목록 대신 굵은 제목으로 쓴다(1단계 행이 둘이면 마크다운이 1·2·3·4로 다시 매겨 단계와 어긋남, 11-23 화면 점검)."""
    lines = ["**다음 절차**"]
    for r in procedure_steps(categories, final_type):
        when = CATEGORY_WHEN.get(r["category"]) if r["step"] == 1 else ""
        lines.append(f"\n**{r['step']}단계 · {r['title']}**" + (f" ({when})" if when else ""))
        lines.append(f"- {r['action']}")
        if r["deadline"] and r["deadline"] != "-":
            lines.append(f"- 기한: {r['deadline']}")
        lines.append(f"- 준비: {r['documents'].replace(';', ',')}")
        ids = " ".join(f"[{u}]" for u in r["law_ids"])
        if ids:
            lines.append(f"- 근거: {ids}")
    return "\n".join(lines)


GUIDE_TYPE_PROMPT = """다음 질문이 어떤 분야인지 하나만 고르세요.
medical(의료·성형 시술) / insurance(보험금·보험) / traffic(교통사고 과실) / lease(전세·임대차) / labor(임금·노동) /
criminal(사기·형사 고소) / customs(세금·관세) / neighbor(이웃·가족 등 개인 간 다툼) / other(그 밖)
JSON으로만 답하세요: {{"guide_type": "..."}}

질문:
{question}"""


def guide_type(question: str, chat_json) -> str:
    got = chat_json(GUIDE_TYPE_PROMPT.format(question=question))
    t = str(got.get("guide_type", "")).strip()
    return t if t in load_agencies() else "other"


def guide_text(gtype: str) -> str:
    a = load_agencies().get(gtype) or load_agencies()["other"]
    return (f"{a['message']}\n\n- 문의처: {a['agencies']} (연락처·신청 방법은 기관 공식 누리집에서 확인하십시오)\n"
            "- 소비자 문제인지 확실하지 않으면 1372 소비자상담센터에 먼저 문의하십시오.")
