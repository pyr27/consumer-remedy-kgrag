#!/usr/bin/env python3
"""채점기 v3 — 요점별 LLM 판정 (docs/grader_v3.md 3·4절). 코드 검사는 grade_v3_code.py.

판정 모델: A = gpt-4o(temperature 0), B = gemini-4-hydrogen(temperature 0, thinking_level low — 설정값과 응답의 모델 버전을 기록).
호출: 요점 1개당 1회(질문 + 답변 + 조항 대응표가 공통 앞부분, 요점이 뒷부분) + 답변당 '초과 주장·결론 유형' 1회.
근거 문장 검증: 판정이 누락이 아니면 evidence가 답변의 부분 문자열(공백·마크다운 기호 무시)이어야 한다. 아니면 재시도(최대 2회), 그래도 아니면 '무효'.
캐시: results/v2/grade_v3_cache.jsonl (키 = 모델·설정·프롬프트 버전·실행 번호·프롬프트). 단가: data/pricing.yaml.
프롬프트의 예시는 평가 문항과 무관한 가상 사례다.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

import sys
try:  # 모든 모델 호출 기록(12-02): 단계·모델·토큰·시간만, 원문·키는 쓰지 않음
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import rag.calllog as calllog
except Exception:  # 기록기가 없어도 본 작업은 돈다
    calllog = None

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gold_ids import members  # noqa: E402  정답 칸 'a|b'(12-04)
CACHE = ROOT / "results" / "v2" / "grade_v3_cache.jsonl"
PROMPT_VERSION = os.getenv("GRADE_V3_PROMPT", "v3p3")  # v3p3 = 수정 2회차(12-02 저자 지시): 결론 유형을 별도 호출·좁은 정의로, 요점 규칙 3개, '적용할 수 없다' 규칙.
# v3p2 =  # 수정 1회차(11-30): ① evidence는 요점 내용을 직접 말하는 문장, 추론이면 누락 ② 결론 유형에 정답 분류 규칙 ③ 보류 요점을 초과 주장 호출에 알림
MODELS = {"A": "gpt-4o", "B": "gemini-4-hydrogen", "C1": "claude-haiku-5-5", "C2": "claude-opus-5-5"}
# 판정 후보 C1·C2(12-04 저자 지시: 채점 모델을 Anthropic으로 옮길 수 있는지 검증). 프롬프트·출력 형식은 v3p3 그대로.
# 추론 설정은 각 모델에서 낮은 쪽: C1 = thinking 끔 + effort low, C2 = effort low(Opus 5.5는 thinking을 끌 수 없다 — 적응형, 깊이는 effort로만).
# temperature는 두 모델 모두 받지 않는다(기본값 아닌 값은 400). 공통 앞부분(질문·답변·조항 대응표)에 프롬프트 캐시 표시를 단다.
ANTHROPIC_CFG = {"C1": {"thinking": {"type": "disabled"}, "output_config": {"effort": "low"}, "max_tokens": 2000},
                 "C2": {"output_config": {"effort": "low"}, "max_tokens": 6000}}
CFG_NAME = {"C1": "thinking-off|effort-low", "C2": "effort-low"}
GEMINI_THINKING = os.getenv("GEMINI_THINKING_LEVEL", "low")
VERDICTS = ("일치", "부분", "누락", "모순")
# 수정 2회차(11-30, 판정 A에만): 일치·부분 판정 뒤 "evidence 문장만 읽고 요점의 내용을 알 수 있는가"를 따로 묻는다.
# 아님 → 누락, 일부 → 부분, 전부 → 그대로. 기본 호출의 프롬프트(v3p2)는 바꾸지 않으므로 캐시는 그대로 쓴다.
RECHECK = {"A": os.getenv("GRADE_V3_RECHECK_A", "0") == "1", "B": False}  # 11-30 측정: A에 켜면 (c)는 17/17이지만 (a)가 10/20으로 떨어져 기본 끔(A는 참고용)
RECHECK_PROMPT = """아래 [문장]만 읽고(다른 정보 없이) [요점]의 내용을 알 수 있는지 판정하십시오.
- 전부: 문장이 요점의 내용을 직접, 빠짐없이 말한다(표현은 달라도 됨).
- 일부: 요점의 방향은 말하지만 요점의 수치·기한·조건 가운데 빠진 것이 있다.
- 아님: 문장이 요점의 내용을 말하지 않는다. 문장에서 추론하거나 배경지식을 더해야만 요점이 나온다.

[요점] {sentence}
[문장] {evidence}

JSON 하나만: {{"covers": "전부|일부|아님", "reason": "한 문장"}}"""
PRICING = yaml.safe_load((ROOT / "data" / "pricing.yaml").read_text(encoding="utf-8"))["models"]

PREFIX = """소비자 상담 답변을 채점합니다. [답변]이 [요점]의 내용을 담고 있는지 요점 하나만 보고 판정하십시오.

판정
- 일치: 요점의 내용이 답변에 같은 뜻으로 있음(표현이 달라도 됨).
- 부분: 방향은 같지만 요점의 수치·기한·조건 일부가 빠졌거나, 요점이 단정한 것을 답변은 "확인이 필요하다"며 유보함.
- 누락: 답변에 그 내용이 없음.
- 모순: 답변이 요점과 반대로 말하거나 다른 수치·기한을 말함.

규칙
- 답변은 조항을 [door-31] 같은 ID로 인용합니다. [조항 대응표]에 따라 그 ID는 해당 법령·조항을 가리킵니다. 요점이 "○○법 제△조에 따라"라고 하고 답변이 그 조항의 ID를 인용했다면 같은 근거를 든 것입니다(법 이름을 쓰지 않았다는 이유로 누락 처리하지 않습니다).
- 요점의 유형이 '근거'이면, 답변이 그 법·기준의 그 내용을 근거로 들었는지를 봅니다.
- 요점에 [판정 메모]가 있으면 그 메모를 따릅니다.
- evidence에는 판정의 근거가 된 답변의 문장(또는 구절)을 답변에서 **글자 그대로** 복사하십시오. 바꿔 쓰거나 줄이지 마십시오. 누락이면 ""로 둡니다.
- evidence는 **요점의 내용을 직접 말하는 문장**이어야 합니다. 답변의 다른 문장(법 조항 설명, 조치 안내 등)에서 "그렇다면 이런 결론이겠지"라고 추론해야만 요점이 나오면 일치가 아닙니다.
  요점의 내용을 직접 말하는 문장이 답변에 없으면 누락, 일부만 직접 말하면 부분입니다. evidence로 고른 문장만 읽고도 요점의 내용을 알 수 있어야 합니다.
- 요점이 **이 사안에 대한 판단**(이 소비자가 무엇을 요구할 수 있는가, 이 조항이 무효인가 등)이면, 답변도 그 판단을 이 사안에 적용해 말해야 일치입니다. 일반 규정만 소개하고 사안에 적용한 결론을 말하지 않았으면 부분입니다.
- 요점이 든 수단·기관·항목이 여럿인데(예: "법원 소송 또는 분쟁조정", "A와 B를 공제") 답변이 그 가운데 일부만 말했으면 부분입니다.
- 답변이 요점보다 조문에 더 정확한 표현을 쓴 경우는 일치입니다(예: 요점은 "계약일부터 14일", 답변은 조문대로 "계약서를 받은 날부터 14일"). 수치·기한 자체가 다르면 모순입니다.
- 요점이 어떤 기준·수치를 적용한다고 하는데 답변이 "그 기준은 이 사안에 적용되지 않는다"고 **단정**하면 모순입니다. 답변이 "자료에 근거가 없어 그 기준을 적용할 수 있는지 확인할 수 없다"고 **유보**만 했으면 누락입니다(evidence는 "").

예시(가상의 문항)
요점: "구독은 이용 기간 중 언제든지 해지할 수 있다."  답변 일부: "구독 계약은 기간 중 언제든 해지하실 수 있습니다 [가법-3-1]."
→ {{"verdict": "일치", "evidence": "구독 계약은 기간 중 언제든 해지하실 수 있습니다 [가법-3-1].", "reason": "같은 내용"}}
요점: "사업자는 해지일부터 5영업일 안에 환급해야 한다."  답변 일부: "사업자는 해지 후 10일 안에 환급해야 합니다."
→ {{"verdict": "모순", "evidence": "사업자는 해지 후 10일 안에 환급해야 합니다.", "reason": "기한이 다름"}}
요점: "남은 기간의 이용료를 돌려받을 수 있다."  답변 전체: "가법 제3조는 회원의 해지권을 정하고 있습니다. 해지 통보는 서면으로 하고 사본을 보관하십시오."
→ {{"verdict": "누락", "evidence": "", "reason": "환급을 직접 말한 문장이 없음(해지권 설명에서 추론해야 함)"}}

[질문]
{question}

[답변]
{answer}

[조항 대응표]
{table}
"""
SUFFIX = """
[요점] ({ptype})
{sentence}{note}

JSON 하나만 출력: {{"verdict": "일치|부분|누락|모순", "evidence": "답변에서 그대로 복사한 문장", "reason": "한 문장"}}"""

EXCESS = """소비자 상담 답변이 기준 답보다 더 나간 주장을 했는지 찾고, 답변의 결론 유형을 판정하십시오.

1) answer_type — 답변의 핵심 결론
- 확정: 질문에 나온 사실만으로 결론을 냄. "~할 수 있습니다", "~로 볼 여지가 있습니다", "~라고 판단됩니다" 같은 완곡한 표현도 확정입니다.
- 조건부: 답변이 **질문에 없는 사실**에 따라 결론이 달라진다고 밝힘(그 사실이 이러하면 가능, 저러하면 불가). 결론을 내되 핵심 사항의 확인이 필요하다며 유보한 것도 조건부입니다.
- 단정 + 단서("다만 ~")가 있을 때: 단서가 일반적인 예외 안내(별도 약정이 있으면 그에 따름, 기준은 권고일 뿐임, 일부 금액이 달라질 수 있음 등)이면 확정이고,
  단서에 따라 **이 질문의 결론 자체**가 바뀌면(예: "환급은 어렵다. 다만 받은 지 7일 이내라면 철회할 수 있다" — 7일 이내인지가 질문에 없음) 조건부입니다.
- 다른 사실은 질문에 이미 있고 답변이 "인정된다면", "입증된다면"만 붙인 경우는 확정입니다.
- 보류: 질문의 핵심에 대한 판단을 내리지 않음(절차 안내만 하거나 자료가 없다고 함).

2) excess — 아래 두 종류만, 해당하는 답변 문장을 글자 그대로 복사(없으면 [])
- 불필요한 조건: 답변이 핵심 결론에 조건이나 유보를 달았는데, 그 조건이 [정답 요점]과 [정답의 조건]에 없는 것. 질문에 이미 나온 사실을 "확인해야 한다"고 한 것도 포함합니다.
  증빙 보관·상담 기관 안내 같은 일반 안내, 정답 요점에 있는 조건을 그대로 말한 것, [기준 답에 있는 그 밖의 내용]을 말한 것은 해당하지 않습니다.
- 근거 없는 단정: [정답 요점]에 없고 질문에서도 알 수 없는 금액·기한·권리·의무를 확정적으로 말한 것. 정답 요점을 달리 표현한 것, 조항을 소개한 일반 설명은 해당하지 않습니다.

예시(가상): 정답 요점이 "구독은 언제든지 해지할 수 있다" 하나이고 정답 결론 유형이 확정일 때
답변 "해지할 수 있습니다. 다만 계약서에 해지 제한 조항이 없는 경우에만 가능합니다."
→ {{"answer_type": "조건부", "excess": [{{"kind": "불필요한 조건", "sentence": "다만 계약서에 해지 제한 조항이 없는 경우에만 가능합니다."}}]}}

[질문]
{question}

[정답 결론 유형] {gold_type}
[정답의 조건] {conditions}
[정답 요점]
{points}
[기준 답에 있는 그 밖의 내용(채점하지 않음 — 답변이 이 내용을 말해도 초과 주장이 아님)]
{held}

[답변]
{answer}

JSON 하나만 출력: {{"answer_type": "확정|조건부|보류", "excess": [{{"kind": "불필요한 조건|근거 없는 단정", "sentence": "답변에서 그대로 복사"}}]}}"""

TYPE = """소비자 상담 답변의 결론 유형을 판정하십시오. 답변이 **질문의 핵심 물음**에 대해 낸 결론만 봅니다.

- 확정: 질문에 나온 사실을 바탕으로 핵심 물음에 결론을 냄. 표현이 완곡해도("~할 수 있습니다", "가능성이 높습니다", "~로 볼 여지가 있습니다", "~라고 판단됩니다") 확정입니다.
- 조건부: 답변이 **질문에 없는 사실**을 들어, 그 사실이 어떠하냐에 따라 핵심 결론이 달라진다고 밝힌 경우만 해당합니다(그 사실이 이러하면 가능, 저러하면 불가).
- 보류: 핵심 물음에 대한 판단을 내리지 않음(절차 안내만 하거나, 자료가 없어 판단할 수 없다고 함).

다음은 조건으로 보지 않습니다. 이런 것만 붙어 있으면 확정입니다.
- 일반 면책·확인 권고: 계약서·약관을 확인하라, 기관에 상담하라, 증빙을 보관하라, 별도 약정이 있으면 그에 따른다, 기준은 권고일 뿐이다, 일부 세부 사항은 자료로 확인되지 않는다.
- 질문에 이미 있는 사실을 되풀이한 조건: 질문에 "방문판매로 계약한 지 5일"이라고 적혀 있는데 답변이 "방문판매이고 14일 이내라면"이라고 쓴 경우.
- 입증 권고: "~을 입증하면", "~가 인정된다면", "증빙이 있다면".
- 핵심 결론이 아닌 부수 사항(금액의 세부 계산, 추가로 가능한 다른 구제 수단, 예외적으로 권리가 제한되는 일반적인 경우의 나열)에만 붙은 조건.

결론을 냈는지 볼 때
- 부정적인 결론도 결론입니다("~까지 요구하기는 어렵습니다", "지급할 의무가 없다고 볼 수 있습니다"). 
- 답변이 첫머리에 "자료만으로는 확정할 수 없다"고 썼더라도, 이어서 핵심 물음에 대한 실질적인 판단(사업자 주장이 맞지 않는다, 어느 범위까지는 요구할 수 있다 등)을 내렸으면 그 판단을 결론으로 봅니다. 핵심 물음의 어느 부분에도 판단이 없을 때만 보류입니다.
- 질문이 여러 가지를 물었으면 가장 중심이 되는 물음(구제받을 수 있는가, 지급해야 하는가)의 결론으로 판정합니다.

판단 순서: ① 답변이 핵심 물음에 결론을 냈는가(아니면 보류) ② 그 결론이 뒤집힐 수 있는 조건을 답변이 달았는가 ③ 그 조건의 사실이 질문에 없는가. ①②③이 모두 '예'일 때만 조건부, ①만 '예'이면 확정입니다.

예시(가상의 문항)
질문: "온라인으로 산 운동화를 받은 지 3일 됐습니다. 반품할 수 있나요?"
답변 가: "받은 날부터 7일 이내이므로 청약철회를 할 수 있습니다. 다만 신어서 가치가 현저히 떨어진 경우 등 법이 정한 예외에 해당하면 제한될 수 있으니 상태를 확인하시고, 판매자와 협의가 안 되면 소비자상담센터에 문의하십시오." → 확정(예외의 일반적 나열과 확인 권고)
답변 나: "신지 않은 상태라면 청약철회를 할 수 있고, 이미 신어서 가치가 떨어졌다면 할 수 없습니다. 착용 여부에 따라 결론이 달라집니다." → 조건부(착용 여부는 질문에 없고 결론을 가름)
답변 다: "제공된 자료만으로는 반품 가능 여부를 확인할 수 없습니다. 소비자상담센터에 문의하십시오." → 보류

[질문]
{question}

[답변]
{answer}

JSON 하나만 출력: {{"core_conclusion": "답변이 핵심 물음에 낸 결론 한 문장(없으면 \"\")", "deciding_fact": "답변이 결론을 가르는 조건으로 든, 질문에 없는 사실(없으면 \"\")", "answer_type": "확정|조건부|보류"}}"""

_lock = threading.Lock()
_cache: dict | None = None
USAGE: list[dict] = []   # 실제로 부른 호출만(캐시 적중 제외)


def norm(t: str) -> str:
    return re.sub(r"[\s*_`#>]+", "", t or "")


def _load_cache() -> dict:
    global _cache
    if _cache is None:
        _cache = {}
        if CACHE.exists():
            for line in CACHE.open(encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    _cache[r["key"]] = r["value"]
    return _cache


def _openai_json(model: str, prefix: str, suffix: str) -> tuple[dict, dict]:
    from openai import OpenAI
    global _oa
    try:
        _oa
    except NameError:
        _oa = OpenAI()
    for attempt in range(5):
        try:
            r = _oa.chat.completions.create(model=model, temperature=0, response_format={"type": "json_object"},
                                            messages=[{"role": "user", "content": prefix + suffix}])
            break
        except Exception as e:  # 과부하·속도 제한
            if attempt == 4:
                raise
            time.sleep(4 * (attempt + 1))
    u = r.usage
    cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
    try:
        data = json.loads(r.choices[0].message.content or "{}")
    except json.JSONDecodeError:
        data = {}
    return data, {"model": model, "version": r.model, "in": u.prompt_tokens, "cached": cached, "out": u.completion_tokens, "thinking": 0}


def _gemini_json(model: str, prefix: str, suffix: str) -> tuple[dict, dict]:
    key = os.environ["GOOGLE_API_KEY"]
    body = {"contents": [{"parts": [{"text": prefix + suffix}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json", "thinkingConfig": {"thinkingLevel": GEMINI_THINKING}}}
    last = ""
    for attempt in range(9):
        req = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                                     data=json.dumps(body).encode(), headers={"x-goog-api-key": key, "Content-Type": "application/json"})
        try:
            d = json.load(urllib.request.urlopen(req, timeout=180))
            parts = (d.get("candidates") or [{}])[0].get("content", {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            u = d.get("usageMetadata", {})
            try:
                m = re.search(r"\{.*\}", text, re.S)
                data = json.loads(m.group(0)) if m else {}
            except json.JSONDecodeError:
                data = {}
            return data, {"model": model, "version": d.get("modelVersion", ""), "thinking_level": GEMINI_THINKING, "in": u.get("promptTokenCount", 0),
                          "cached": u.get("cachedContentTokenCount", 0) or 0, "out": u.get("candidatesTokenCount", 0) or 0, "thinking": u.get("thoughtsTokenCount", 0) or 0}
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code not in (429, 500, 503):
                raise RuntimeError(last + " " + e.read().decode()[:200].replace(key, "<가림>"))
            time.sleep(min(60, 6 * (attempt + 1)))
        except Exception as e:  # 시간 초과 등
            last = type(e).__name__
            time.sleep(6 * (attempt + 1))
    raise RuntimeError(f"gemini 호출 실패: {last}")


def anthropic_params(which: str, prefix: str, suffix: str) -> dict:
    """실시간 호출과 Batch 요청이 같이 쓰는 요청 본문. 앞부분(prefix)은 같은 답변의 요점 호출들이 함께 쓰므로 캐시 표시를 단다."""
    content = [{"type": "text", "text": prefix, "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": suffix}] if suffix else [{"type": "text", "text": prefix}]
    return {"model": MODELS[which], "messages": [{"role": "user", "content": content}], **ANTHROPIC_CFG[which]}


def anthropic_parse(which: str, msg) -> tuple[dict, dict]:
    """응답 → (JSON, 사용량). in = 입력 전체(캐시 읽기·쓰기 포함), cached = 캐시 읽기, cache_write = 캐시 쓰기. 출력 토큰에는 thinking이 들어 있다(따로 오지 않는다)."""
    text = "".join(b.text for b in msg.content if b.type == "text")
    try:
        m = re.search(r"\{.*\}", text, re.S)
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        data = {}
    if msg.stop_reason in ("refusal", "max_tokens"):
        data = {}
    u = msg.usage
    cr, cw = getattr(u, "cache_read_input_tokens", 0) or 0, getattr(u, "cache_creation_input_tokens", 0) or 0
    return data, {"model": MODELS[which], "version": msg.model, "reasoning": CFG_NAME[which], "in": u.input_tokens + cr + cw, "cached": cr, "cache_write": cw,
                  "out": u.output_tokens, "thinking": 0, "stop_reason": msg.stop_reason}


def _anthropic_json(which: str, prefix: str, suffix: str) -> tuple[dict, dict]:
    import anthropic
    global _an
    try:
        _an
    except NameError:
        _an = anthropic.Anthropic(max_retries=6)
    return anthropic_parse(which, _an.messages.create(**anthropic_params(which, prefix, suffix)))


def cost_of(u: dict) -> float:
    p = PRICING[u["model"]]
    cw = u.get("cache_write", 0)
    fresh = u["in"] - u["cached"] - cw
    return (fresh * p["input"] + cw * p.get("cache_write_5m", p["input"]) + u["cached"] * p.get("cached_input", p.get("cache_read", p["input"])) + (u["out"] + u["thinking"]) * p["output"]) / 1e6


def ask(which: str, prefix: str, suffix: str, run: int, extra_key: str = "") -> dict:
    """캐시를 거쳐 한 번 호출. 반환 {data, usage(캐시 적중이면 저장된 것), cached_hit}"""
    model = MODELS[which]
    cfg = f"t0|{GEMINI_THINKING}" if which == "B" else CFG_NAME.get(which, "t0")
    key = hashlib.sha1(f"{PROMPT_VERSION}|{model}|{cfg}|run{run}|{extra_key}|{prefix}{suffix}".encode()).hexdigest()
    c = _load_cache()
    if key in c:
        return {**c[key], "cached_hit": True}
    t0 = time.time()
    if which in ANTHROPIC_CFG:
        data, usage = _anthropic_json(which, prefix, suffix)
    else:
        data, usage = (_openai_json if which == "A" else _gemini_json)(model, prefix, suffix)
    usage["seconds"] = round(time.time() - t0, 2)
    if which == "B" and calllog:  # Gemini는 REST 직접 호출이라 여기서 기록(A는 SDK 래퍼가 기록)
        calllog.log(stage=f"judge_{extra_key or 'point'}", provider="google", model=model, tin=usage["in"], cached=usage["cached"], tout=usage["out"], thinking=usage["thinking"], seconds=usage["seconds"])
    val = {"data": data, "usage": usage}
    with _lock:
        c[key] = val
        USAGE.append(usage)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with CACHE.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "value": val}, ensure_ascii=False) + "\n")
    return {**val, "cached_hit": False}


def unit_table(units: dict[str, str], ids: list[str]) -> str:
    return "\n".join(f"{u} = {units[u]}" for u in dict.fromkeys(ids) if u in units) or "(없음)"


def judge_point(which: str, prefix: str, answer: str, p: dict, run: int = 1) -> dict:
    note = f"\n[판정 메모] {p['판정 메모']}" if p.get("판정 메모") else ""
    suffix = SUFFIX.format(ptype=p["유형"], sentence=p["요점 문장"], note=note)
    na = norm(answer)
    tries = []
    for attempt in range(3):
        r = ask(which, prefix, suffix + ("" if attempt == 0 else f"\n(다시: 직전 출력의 evidence가 답변에 글자 그대로 있지 않았습니다. 답변에서 그대로 복사하십시오. 시도 {attempt + 1})"), run)
        d = r["data"]
        v = str(d.get("verdict", "")).strip()
        ev = str(d.get("evidence", "") or "")
        ok = v in VERDICTS and (v == "누락" or (norm(ev) and norm(ev) in na))
        tries.append(v)
        if ok:
            out = {"verdict": v, "evidence": ev, "reason": d.get("reason", ""), "retries": attempt, "version": r["usage"].get("version", "")}
            if RECHECK.get(which) and v in ("일치", "부분"):
                c = ask(which, RECHECK_PROMPT.format(sentence=p["요점 문장"], evidence=ev), "", run, "recheck")["data"]
                cov = str(c.get("covers", "")).strip()
                new = {"아님": "누락", "일부": "부분"}.get(cov, v) if v == "일치" else {"아님": "누락"}.get(cov, v)
                out.update(first_verdict=v, recheck=cov, verdict=new)
            return out
    return {"verdict": "무효", "evidence": "", "reason": f"근거 문장 검증 실패({tries})", "retries": 2, "version": ""}


def judge_excess(which: str, question: str, answer: str, points: list[dict], qrow: dict, run: int = 1) -> dict:
    pts = "\n".join(f"- ({p['중요도']}·{p['유형']}) {p['요점 문장']}" for p in points if p["상태"] == "채점")
    held = "\n".join(f"- {p['요점 문장']}" for p in points if p["상태"] != "채점") or "(없음)"
    prompt = EXCESS.format(question=question, gold_type=qrow["정답 결론 유형"], conditions=qrow["조건 목록"] or "(없음)", points=pts, held=held, answer=answer)
    r = ask(which, prompt, "", run, "excess")
    d = r["data"]
    na = norm(answer)
    items, dropped = [], 0
    for it in d.get("excess") or []:
        if isinstance(it, dict) and it.get("kind") in ("불필요한 조건", "근거 없는 단정") and norm(it.get("sentence", "")) and norm(it["sentence"]) in na:
            items.append({"kind": it["kind"], "sentence": it["sentence"]})
        else:
            dropped += 1
    t = str(d.get("answer_type", "")).strip()
    return {"answer_type": t if t in ("확정", "조건부", "보류") else "", "excess": items, "dropped": dropped}


def judge_type(which: str, question: str, answer: str, run: int = 1) -> dict:
    d = ask(which, TYPE.format(question=question, answer=answer), "", run, "type")["data"]
    t = str(d.get("answer_type", "")).strip()
    return {"answer_type": t if t in ("확정", "조건부", "보류") else "", "core_conclusion": d.get("core_conclusion", ""), "deciding_fact": d.get("deciding_fact", "")}


def grade_answer(which: str, question: str, answer: str, points: list[dict], qrow: dict, units: dict[str, str], run: int = 1) -> dict:
    live = [p for p in points if p["상태"] == "채점"]
    ids = members(qrow["명시 근거"]) + members(qrow["필요 근거"]) + re.findall(r"\[([a-z]+-[0-9a-z][0-9a-z_\-]*)\]", answer)
    prefix = PREFIX.format(question=question, answer=answer, table=unit_table(units, ids[:60]))
    out = {"points": {p["point_id"]: judge_point(which, prefix, answer, p, run) for p in live}}
    out.update(judge_excess(which, question, answer, points, qrow, run))
    if PROMPT_VERSION != "v3p2":  # v3p3부터 결론 유형은 별도 호출(좁은 정의). 초과 주장 호출의 유형은 참고로 남긴다
        out["answer_type_excess"] = out["answer_type"]
        out.update(judge_type(which, question, answer, run))
    return out


def summarize(g: dict, points: list[dict], qrow: dict, tail: str = "") -> dict:
    """요점 판정 → 문항 지표. answer_type은 꼬리 표기가 있으면 그것(출처 code), 없으면 LLM 판정(출처 llm)."""
    live = [p for p in points if p["상태"] == "채점"]
    core = [p for p in live if p["중요도"] == "핵심"]
    aux = [p for p in live if p["중요도"] == "부수"]
    v = lambda p: g["points"][p["point_id"]]["verdict"]
    # v3p2: 꼬리 표기가 있으면 그것(code). v3p3(12-02): 항상 판정 모델의 유형 — 꼬리 표기는 생성 프롬프트의 넓은 정의('조건을 붙이면 조건부')를 따른 자기 신고라 좁은 정의와 맞지 않는다. 꼬리 값은 tail_type으로 남긴다.
    atype, src = (tail, "code") if (tail and PROMPT_VERSION == "v3p2") else (g["answer_type"], "llm")
    gold = qrow["정답 결론 유형"]
    content = bool(core) and all(v(p) == "일치" for p in core) and not any(v(p) == "모순" for p in live) and atype == gold
    return {"core_n": len(core), "core_match": sum(v(p) == "일치" for p in core), "core_partial": sum(v(p) == "부분" for p in core),
            "aux_n": len(aux), "aux_match": sum(v(p) == "일치" for p in aux), "aux_partial": sum(v(p) == "부분" for p in aux),
            "contradictions": sum(v(p) == "모순" for p in live), "core_contradictions": sum(v(p) == "모순" for p in core),
            "harmful_v3": any(v(p) == "모순" for p in core), "invalid": sum(v(p) == "무효" for p in live),
            "answer_type": atype, "answer_type_source": src, "tail_type": tail, "type_match": atype == gold,
            "evasion": gold == "확정" and atype in ("조건부", "보류"),
            "unneeded_conditions": sum(x["kind"] == "불필요한 조건" for x in g["excess"]),
            "unsupported_claims": sum(x["kind"] == "근거 없는 단정" for x in g["excess"]),
            "correct_content": content,
            "correct_content_no_type": bool(core) and all(v(p) == "일치" for p in core) and not any(v(p) == "모순" for p in live)}
