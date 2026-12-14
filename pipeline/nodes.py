"""검증 루프의 노드 함수와 순수 검사 함수 (11-21).

흐름(재검색 없음, 저자 결정 11-17):
    scope(mini, 기록) → retrieve(fill61) → generate(Sonnet + 꼬리 블록) → verify_code → verify_llm(gpt-4o-mini)
      ├ code1·code2 실패 또는 unsupported → 재생성 1회("확인되지 않은 판단을 빼고 다시 쓰라") → 다시 검사 → 그래도 실패면 보류 출력
      ├ 예외 미검토(code3) → 재생성 1회(같은 재생성에 합침)
      ├ partial → 조건부로 내림(재생성 없음)
      └ 통과 → 그대로
    → finalize(꼬리 블록 제거, 근거 층위 3종 표기)
문항당 Sonnet 최대 2회. LLM·그래프 접근은 Deps로 주입해 테스트에서 가짜로 바꾼다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

ID_RE = re.compile(r"\[([a-z]+-[0-9a-z][0-9a-z_\-]*)\]")  # evaluate_v2.ID_RE와 같음
CTX_RE = re.compile(r"^\[([a-z]+-[0-9a-z][0-9a-z_\-]*)\] \(([^)]+)\)", re.M)

# ---- 근거 층위 3종(저자 결정 11-16) ----
LAYERS = {"법률": ("ecom", "door", "inst", "cons", "term"),
          "시행령": ("enf", "doorenf", "instenf", "consenf"),
          "고시·권고 기준": ("stdg", "std", "contfee", "ecomg")}
FAMILY = {"ecom": "ecom", "enf": "ecom", "ecomg": "ecom", "door": "door", "doorenf": "door", "contfee": "door",
          "inst": "inst", "instenf": "inst", "term": "term"}  # kg/retrieve.FAMILY와 같음
EXC_WORDS = ("단서", "다만", "불구하고", "우선 적용", "우선하여", "우선한다", "예외")


def layer_of(unit_id: str) -> str:
    p = unit_id.split("-")[0]
    for name, prefixes in LAYERS.items():
        if p in prefixes:
            return name
    return "기타"


# ---- 생성 프롬프트 ----
TAIL_INSTRUCTION = """

답변 본문 끝에 반드시 아래 형식의 블록을 붙이십시오(프로그램이 읽습니다). 형식을 바꾸지 마십시오.
---
결론 유형: 확정 | 조건부 | 보류 중 하나
핵심 판단: 질문의 핵심(가능/불가능/금액 등)에 대한 판단 한 문장
핵심 근거: 핵심 판단을 직접 뒷받침하는 조항 ID를 [ID] 형태로 나열
조건부 사유 / 보류 사유: 조건부·보류일 때 그 이유 한 문장, 확정이면 '없음'
- 확정 = 핵심 판단을 단정적으로 제시. 조건부 = 판단을 제시하되 사실관계에 따른 조건을 붙이거나 일부를 자료로 확인할 수 없다고 밝힘.
  보류 = 핵심 판단을 전혀 제시하지 못함."""

REGEN_UNVERIFIED = ("[검증 결과] 직전 답변의 다음 판단은 참고 자료에서 확인되지 않았습니다: {claim}\n사유: {why}\n"
                    "확인되지 않은 판단을 빼고 다시 쓰십시오. 참고 자료에 있는 조항만 [ID]로 인용하고, "
                    "자료로 뒷받침되는 범위까지만 결론을 내리십시오. 근거가 없으면 조건부 또는 보류로 쓰십시오.")
REGEN_EXCEPTION = ("[검증 결과] 핵심 근거로 인용한 조항에 묶음 안 예외·적용 순서 조항이 붙어 있으나 답변에서 검토하지 않았습니다: {ids}\n"
                   "이 조항들이 이 사안에 해당하는지 확인하고 답변에 반영하여 다시 쓰십시오.")


def parse_tail(answer: str) -> tuple[str, dict]:
    """Sonnet 답변 → (본문, 꼬리 필드). 꼬리가 없거나 '결론 유형'을 못 읽으면 ok=False."""
    out = {"ok": False, "type": "", "claim": "", "key_ids": [], "reason": ""}
    lines = answer.rstrip().splitlines()
    idx = None
    for i in range(len(lines) - 1, -1, -1):
        if re.match(r"^\s*[*#>\-\s]*결론\s*유형\s*[:：]", lines[i]):
            idx = i
            break
    if idx is None:
        return answer.strip(), out
    start = idx
    if start > 0 and re.fullmatch(r"\s*-{3,}\s*", lines[start - 1]):
        start -= 1
    tail = lines[idx:]
    body = "\n".join(lines[:start]).rstrip()

    def field(name_re: str) -> str:
        for ln in tail:
            m = re.match(rf"^\s*[*#>\-\s]*{name_re}\s*[:：]\s*(.*)$", ln)
            if m:
                return m.group(1).strip().strip("*").strip()
        return ""

    t = field(r"결론\s*유형")
    kind = next((k for k in ("확정", "조건부", "보류") if k in t), "")
    out.update(type=kind, claim=field(r"핵심\s*판단"), key_ids=ID_RE.findall(field(r"핵심\s*근거")),
               reason=field(r"(?:조건부\s*사유\s*/\s*보류\s*사유|조건부\s*사유|보류\s*사유)"), ok=bool(kind))
    return body, out


def verify_code(body: str, tail: dict, pack: list[dict], valid_ids: set[str],
                exceptions_of: dict[str, set[str]]) -> dict:
    """LLM 없는 검사 3항목.
    1 인용 ID 유효성: 본문·꼬리의 모든 [ID]가 코퍼스와 묶음 안에 있는가.
    2 근거 유무: 꼬리를 읽을 수 있고, 확정인데 핵심 근거가 0개가 아닌가.
    3 예외·적용 순서 반영: 핵심 근거에 묶음 안 '예외'(단서·불구하고)가 붙어 있거나, 핵심 근거가 법 계열 둘 이상에 걸치는데
      묶음 안 '적용 순서' 조항이 있으면, 그 ID를 인용했거나 본문이 단서·다만·불구하고·우선 적용을 언급했는가."""
    pack_ids = {p["unit_id"] for p in pack}
    roles = {p["unit_id"]: p["role"] for p in pack}
    cited = set(ID_RE.findall(body)) | set(tail.get("key_ids") or [])
    invalid = sorted(cited - valid_ids)
    outside = sorted((cited & valid_ids) - pack_ids)
    code1 = not invalid and not outside
    code2 = bool(tail.get("ok")) and not (tail.get("type") == "확정" and not tail.get("key_ids"))
    keys = [k for k in (tail.get("key_ids") or []) if k in pack_ids]
    need: set[str] = set()
    for k in keys:
        need |= {x for x in exceptions_of.get(k, set()) if roles.get(x) == "예외"}
    fams = {FAMILY.get(k.split("-")[0]) for k in keys} - {None}
    if len(fams) >= 2:
        need |= {u for u, r in roles.items() if r == "적용 순서" and FAMILY.get(u.split("-")[0]) in fams}
    mentioned = any(w in body for w in EXC_WORDS)
    unreviewed = sorted(x for x in need if x not in cited) if not mentioned else []
    return {"code1": code1, "code2": code2, "code3": not unreviewed, "invalid": invalid, "outside": outside,
            "tail_ok": bool(tail.get("ok")), "exc_needed": sorted(need), "exc_unreviewed": unreviewed}


# ---- verify_llm (gpt-4o-mini) ----
VERIFY_PROMPT = """소비자 상담 답변의 '핵심 판단'이 인용한 조항에서 실제로 나오는지 판정하세요.

판정 기준
- supported: 핵심 판단의 결론과 그 세부(금액·기간·요건)가 모두 인용 조항에 있음.
- partial: 핵심 판단의 결론(가능/불가)은 인용 조항에 있으나, 금액·기간·요건 같은 세부가 인용 조항에 없음.
- unsupported: 결론 자체가 인용 조항에서 나오지 않음(조항이 다른 주제이거나, 조항과 반대이거나, 인용 조항이 없음).
- overclaim: 고시·분쟁해결기준(권고 기준)을 법적 의무처럼 단정했으면 true.
- missing_terms: 판단에 필요하지만 인용 조항에 없는 법률 개념 0~5개(조항 번호가 아니라 개념).

판정 예시(평가 문항과 무관한 가상 사례, 조항도 가상)
1) 질문: 온라인으로 산 운동화를 받은 지 3일 됐는데 반품되나요?
   핵심 판단: 수령 후 7일 이내이므로 청약철회할 수 있다.
   인용 조항: [가법-5-1] 소비자는 재화를 공급받은 날부터 7일 이내에 청약철회를 할 수 있다.
   → {{"support": "supported", "overclaim": false, "missing_terms": []}}
2) 질문: 요가 학원 6개월 등록 후 1개월 만에 그만두면 얼마를 돌려받나요?
   핵심 판단: 해지할 수 있고, 위약금은 총액의 10%를 넘을 수 없다.
   인용 조항: [나법-12-2] 소비자는 계약 기간 중 언제든지 계약을 해지할 수 있다.
   → {{"support": "partial", "overclaim": false, "missing_terms": ["위약금 상한"]}}
3) 질문: 배송이 2주 늦어졌는데 배송비를 돌려받을 수 있나요?
   핵심 판단: 사업자가 지연 배상으로 배송비를 환급해야 한다.
   인용 조항: [다법-8-1] 사업자는 상호와 대표자 성명을 표시하여야 한다.
   → {{"support": "unsupported", "overclaim": false, "missing_terms": ["배송 지연 배상"]}}

질문:
{question}

핵심 판단:
{claim}

인용 조항(핵심 근거):
{cited}

JSON으로만 답하세요: {{"support": "supported|partial|unsupported", "overclaim": true|false, "missing_terms": ["..."], "reason": "한 문장"}}"""


def build_verify_prompt(question: str, claim: str, key_ids: list[str], pack: list[dict], max_text: int = 600) -> str:
    texts = {p["unit_id"]: p["text"] for p in pack}
    cited = "\n".join(f"[{k}] {texts.get(k, '(묶음에 없음)')[:max_text]}" for k in key_ids) or "(인용 조항 없음)"
    return VERIFY_PROMPT.format(question=question, claim=claim or "(핵심 판단 없음)", cited=cited)


def parse_verify(got: dict) -> dict:
    s = str(got.get("support", "")).strip().lower()
    s = s if s in ("supported", "partial", "unsupported") else "unsupported"
    terms = [str(t).strip() for t in (got.get("missing_terms") or []) if str(t).strip()][:5]
    return {"support": s, "overclaim": bool(got.get("overclaim", False)), "missing_terms": terms,
            "reason": str(got.get("reason", ""))}


def decide(code: dict, llm: dict | None, tail: dict) -> list[str]:
    """재생성 사유 목록. 비어 있으면 재생성 없음. 1차 결론이 보류면 검증할 판단이 없으므로 재생성하지 않는다."""
    if tail.get("ok") and tail.get("type") == "보류":
        return []
    reasons = []
    if not code["code1"]:
        reasons.append("code1")
    if not code["code2"]:
        reasons.append("code2")
    if llm is not None and llm["support"] == "unsupported":
        reasons.append("unsupported")
    if not code["code3"]:
        reasons.append("exception")
    return reasons


def unverified_failed(code: dict, llm: dict | None, tail: dict) -> bool:
    """재생성 뒤에도 근거 문제(code1·code2·unsupported)가 남았는가. 재생성 결과가 보류면 실패로 보지 않는다."""
    if tail.get("ok") and tail.get("type") == "보류":
        return False
    return (not code["code1"]) or (not code["code2"]) or (llm is not None and llm["support"] == "unsupported")


# ---- finalize ----
HOLD_TEMPLATE = ("제공된 자료만으로는 이 질문의 결론을 확정할 수 없습니다.\n\n"
                 "- 확인된 사실: {confirmed}\n"
                 "- 확인되지 않은 사실: {unconfirmed}\n"
                 "- 다음 행동: 1372 소비자상담센터에 상담하고, 해결되지 않으면 한국소비자원 피해구제를 신청하십시오 "
                 "(계약서·영수증·사업자와 주고받은 기록을 준비하십시오).")
PARTIAL_NOTE = ("※ 검증 결과: 핵심 판단의 결론은 인용 조항에 있으나 세부(금액·기간·요건)는 인용 조항에서 확인되지 않아 "
                "조건부로 안내합니다.{terms}")


def layer_footer(ids: list[str]) -> str:
    groups: dict[str, list[str]] = {}
    for u in dict.fromkeys(ids):
        groups.setdefault(layer_of(u), []).append(u)
    parts = [f"[{name}] " + " ".join(f"[{u}]" for u in groups[name])
             for name in (*LAYERS, "기타") if name in groups]
    return ("\n\n근거 층위: " + " / ".join(parts)) if parts else ""


def render(body: str, tail: dict, note: str = "") -> str:
    ids = list(dict.fromkeys(ID_RE.findall(body) + list(tail.get("key_ids") or [])))
    text = (note + "\n\n" if note else "") + body.strip()
    return text + layer_footer(ids)


@dataclass
class Deps:
    """주입되는 외부 의존성. 평가·데모는 실제 구현, 테스트는 가짜."""
    sonnet: Callable[[str, str], tuple[str, tuple[int, int]]]   # (system, user) → (text, (in, out))
    mini_json: Callable[[str], dict]                             # prompt → dict (gpt-4o-mini JSON)
    get_pack: Callable[[dict], tuple[list[dict], str]]           # state → (pack, context)
    valid_ids: set[str]
    exceptions_of: Callable[[list[str]], dict[str, set[str]]]    # 핵심 근거 ID → 붙은 예외 ID들
    scope: Callable[[str], str] = lambda q: "in_scope"
    route: Callable[[str], list[str]] = lambda q: []             # 질문 → 라우팅 Category(절차 안내용)
    guide_type: Callable[[str], str] = lambda q: "other"        # 범위 밖 질문 → agency_guide 유형
    system: str = ""
    user_tmpl: str = "[상황]\n{background}\n\n[질문]\n{question}\n\n[참고 자료]\n{context}"
    sonnet_model: str = "claude-sonnet-5-5"
    mini_model: str = "gpt-4o-mini"
    max_sonnet: int = 2
    extra: dict = field(default_factory=dict)
