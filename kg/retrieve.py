#!/usr/bin/env python3
"""법령 지식그래프 검색: 라우팅 → 범위 안 Hybrid 진입검색 → 관계 확장 → 역할별 근거 묶음.

    analyze()    질문 → scope(범위 판별: in_scope|guide_only|out_of_scope) + 거래 유형 Category(최대 2개)
                 + item_standard(품목 기준 필요 여부, 별도 축) + 법률 용어·쟁점 — LLM 한 번 (라우터 v3, 11-08)
    route()      analyze()의 categories만
    route_items() dispute_standard로 라우팅됐을 때 품목 Category (LLM 2단계: 업종 묶음 → 품목, 최대 2개)
    scope_ids()  Category → 조항 범위 (cross Category는 항상 포함). 품목을 고르면 분쟁해결기준 품목표(별표 Ⅱ·std)는
                 그 품목 단위만 남긴다 (고르지 않은 품목의 표가 상위를 차지하는 문제, 10-29 검색 실패 분석)
    entry()      범위 안 fulltext(cjk) + vector, RRF로 합쳐 상위 k개
    expand()     진입 조항에서 관계 종류별 규칙으로 근거를 모아 역할을 붙인다
    format_pack() LLM에 넘길 텍스트

확장 규칙 (hop 수가 아니라 관계 종류로 정한다)
    상위 문맥   (진입)-[:SUB_OF*1..2]->(항·호)
    예외        (x)-[:PROVISO_OF|OVERRIDES]->(진입)      단서, "~에도 불구하고"
    원칙        (진입)-[:OVERRIDES]->(x)                  진입이 예외일 때 그 원칙
    정의        (진입)-[:USES_TERM]->(정의)               쓰는 조항 → 정의 방향만
    시행령      (진입)-[:DELEGATES_TO]->(시행령)
    위임 근거   (법률)-[:DELEGATES_TO]->(진입)            진입이 시행령일 때
    인용        (진입)-[:REFERS_TO]->(x)                  대상이 조 전체면 그 조의 단위 몇 개
    인용됨      (x)-[:REFERS_TO]->(진입)                  예: door-52(불리한 계약 무효)가 door-31을 인용
    해석 지침   ecomg가 진입을 인용 / 산정 기준: contfee가 진입을 인용
    적용 순서   묶음에 법이 둘 이상이면 각 법의 '다른 법률과의 관계' 조항 + 단서, 약관법 제30조제2항

사용
    python kg/retrieve.py "헬스장 1년 계약했는데 3개월 만에 그만두면 위약금은?"
    python kg/retrieve.py --route continuous "…"      # 라우팅 지정
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from build_graph import DATA, ROOT, connect  # noqa: E402

try:  # 모든 모델 호출 기록(12-02): 단계·모델·토큰·시간만, 원문·키는 쓰지 않음
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import rag.calllog as calllog
except Exception:  # 기록기가 없어도 본 작업은 돈다
    calllog = None


# 한 줄에 {"key":..., "value":...} 하나씩 덧붙인다(전체 덮어쓰기 중 디스크가 차서 캐시가 0바이트가 된 일이 있었음, 10-21)
ROUTE_CACHE = ROOT / "results" / "kg" / "route_cache.jsonl"
CHAT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
# v1: 10-21 첫 라우팅 프롬프트(캐시에 결과 보존, 프롬프트 원문은 git be510e7), v2: 방문·전화 권유 기간 계약은 둘 다, dispute_standard 제한
# v3(11-08): ① 범위 판별(scope: in_scope|guide_only|out_of_scope)을 같은 호출에 넣고,
#            ② 품목 기준(item_standard)을 거래 유형 두 자리와 경쟁하지 않는 별도 축으로 분리
#            (dispute_standard가 두 자리 경쟁에서 밀려 빠진 사례: 개발 kca_0542, 보류 kca_0539).
#            출력 categories에는 전처럼 dispute_standard가 들어가므로 뒤 단계 인터페이스는 그대로다.
#            보고된 v6 수치(10-30)는 v2로 측정한 것이다.
#            11-09 개발 42 측정: v2 52/82(63%) vs v3 49/82(60%), 라우팅 17문항 변경, kca_0542는 v3에서도 dispute_standard 빠짐
#            → 개선 근거가 없어 **기본값은 v2로 둔다**. scope 필드가 필요한 LangGraph 첫 노드는 ROUTER_VERSION=v3로 따로 부르거나,
#            'v2 프롬프트 + scope 질문만 추가'한 변형을 개발 세트로 잰 뒤 정한다(3주차).
ROUTER_VERSION = os.getenv("ROUTER_VERSION", "v2")
SCOPES = ("in_scope", "guide_only", "out_of_scope")

# 법이 둘 이상 섞이면 넣는 경합 규정 (각 법의 '다른 법률과의 관계' + 약관법 적용 범위)
CONFLICT_RULES = {"ecom": ["ecom-4", "ecom-4-proviso"], "door": ["door-4-1", "door-4-1-proviso", "door-4-3"],
                  "inst": ["inst-4", "inst-4-proviso"], "term": ["term-30-2"]}
FAMILY = {"ecom": "ecom", "enf": "ecom", "ecomg": "ecom", "door": "door", "doorenf": "door", "contfee": "door",
          "inst": "inst", "instenf": "inst", "term": "term"}
ROLE_ORDER = ["진입", "예외", "원칙", "정의", "시행령", "위임 근거", "상위 문맥", "해석 지침", "산정 기준",
              "인용", "인용됨", "적용 순서"]
LUCENE_SPECIAL = re.compile(r'[+\-&|!(){}\[\]^"~*?:\\/]')


def natural_key(unit_id: str) -> tuple:
    """단위 ID를 숫자 순으로 정렬하는 키. 문자열 순은 ecom-18-1, ecom-18-10, ecom-18-11, ecom-18-2 … 가 되어
    형제 항 [:3]에 제10·11항이 제2항보다 먼저 들었다(11개 조, 코드 리뷰 M1 → 11-12 수정)."""
    parts = []
    for tok in unit_id.split("-"):
        for sub in tok.split("_"):
            parts.append((0, int(sub)) if sub.isdigit() else (1, sub))
    return tuple(parts)


@dataclass
class Item:
    unit_id: str
    role: str
    via: str           # 어느 진입 조항에서 어떤 관계로 왔는가 (진입이면 검색 점수)
    path: str = ""
    text: str = ""


@dataclass
class Pack:
    question: str
    categories: list[str]
    entries: list[str]
    items: list[Item] = field(default_factory=list)

    @property
    def unit_ids(self) -> list[str]:
        return [i.unit_id for i in self.items]


# --------------------------------------------------------------------------- #
# ① 라우팅
# --------------------------------------------------------------------------- #
def categories(driver) -> list[dict]:
    recs, _, _ = driver.execute_query(
        "MATCH (c:Category) RETURN c.category_id AS id, c.name AS name, c.kind AS kind ORDER BY id")
    return [dict(r) for r in recs]


ANALYZE_PROMPT = """소비자 상담 질문을 분석하세요.

[거래 유형]
{options}

1) categories: 질문의 거래에 해당하는 유형 1~2개. 확실한 하나가 있으면 하나만.
   - 인터넷·앱·홈쇼핑 구매는 ecommerce, 상조·선불식은 prepaid.
   - 매장 밖(집·직장·길거리·박람회·행사장)에서 권유받거나 전화 권유로 계약했으면 door_sales.
   - 1개월 이상 계속 공급받는 기간 계약(헬스·필라테스·학습지·교육서비스·렌탈·회원권·투자자문·구독 등)의
     중도 해지·위약금·환급 문제는 continuous.
   - 기간 계약을 방문·전화 권유로 맺었으면 door_sales와 continuous를 둘 다 고릅니다(청약철회와 중도 해지가 함께 걸림).
   - dispute_standard는 제품 하자·고장·수리·교환이나 품목별 보상 금액을 물을 때만 고릅니다.
     청약철회·계약 해지 자체가 쟁점이면 고르지 않습니다.
   - 약관(계약서 조항)의 효력만 묻는 경우 []도 됩니다(약관 조항은 항상 함께 검색됨).
2) keywords: 법령 조문에 실제로 쓰일 법률 용어 3~8개 (예: 청약철회, 계약의 해지, 위약금, 손해배상액의 예정,
   원상회복, 대금 환급, 약관 무효, 재화등의 훼손). 조문 번호·법 이름은 쓰지 마세요.
3) issue: 법적 쟁점 한 문장.

JSON으로만 답하세요: {{"categories": [...], "keywords": [...], "issue": "..."}}

[질문]
{question}"""


ANALYZE_PROMPT_V3 = """소비자 상담 질문을 분석하세요.

[거래 유형]
{options}

1) scope: 이 시스템이 다룰 수 있는 범위인가.
   - in_scope: 물품·서비스 거래에서 생긴 소비자 분쟁 (청약철회·환불·계약 해지·위약금·약관 효력·제품 하자·품목별 보상).
   - guide_only: 소비자 분쟁이지만 전문 판단이 필요해 법령 안내 대신 담당 기관·절차만 안내할 범위
     (의료·성형 과실, 보험금 지급 분쟁, 교통사고 과실비율, 전세·임대차, 금융투자 손실 등).
   - out_of_scope: 소비자 거래가 아님 (임금 체불, 층간소음, 형사 고소, 가족·상속 등).
2) categories: scope가 in_scope일 때, 질문의 거래에 해당하는 거래 유형 1~2개. 확실한 하나가 있으면 하나만. 그 밖에는 [].
   - 인터넷·앱·홈쇼핑 구매는 ecommerce, 상조·선불식은 prepaid.
   - 매장 밖(집·직장·길거리·박람회·행사장)에서 권유받거나 전화 권유로 계약했으면 door_sales.
   - 1개월 이상 계속 공급받는 기간 계약(헬스·필라테스·학습지·교육서비스·렌탈·회원권·투자자문·구독 등)의
     중도 해지·위약금·환급 문제는 continuous.
   - 기간 계약을 방문·전화 권유로 맺었으면 door_sales와 continuous를 둘 다 고릅니다(청약철회와 중도 해지가 함께 걸림).
   - 약관(계약서 조항)의 효력만 묻는 경우 []도 됩니다(약관 조항은 항상 함께 검색됨).
3) item_standard: 거래 유형과 별개로, 제품·서비스의 하자·고장·수리·교환이나 품목별 보상 금액·기간이 쟁점이면 true.
   청약철회·계약 해지 자체만 쟁점이면 false. (거래 유형과 함께 true일 수 있습니다. 예: 온라인으로 산 TV의 고장)
4) keywords: 법령 조문에 실제로 쓰일 법률 용어 3~8개 (예: 청약철회, 계약의 해지, 위약금, 손해배상액의 예정,
   원상회복, 대금 환급, 약관 무효, 재화등의 훼손). 조문 번호·법 이름은 쓰지 마세요.
5) issue: 법적 쟁점 한 문장.

JSON으로만 답하세요: {{"scope": "...", "categories": [...], "item_standard": true/false, "keywords": [...], "issue": "..."}}

[질문]
{question}"""
ITEM_STANDARD_CATEGORY = "dispute_standard"


def _chat_json(prompt: str) -> dict:
    """gpt-4o-mini JSON 모드 한 번. 테스트에서는 이 함수를 바꿔 끼운다."""
    from rag.backends import _openai_client
    resp = _openai_client().chat.completions.create(
        model=CHAT_MODEL, temperature=0, response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}])
    try:
        return json.loads(resp.choices[0].message.content or "{}")
    except json.JSONDecodeError:
        return {}


def parse_analysis(got: dict, ids: set[str], version: str = ROUTER_VERSION) -> dict:
    """LLM JSON → 라우팅 결과. v3: scope·item_standard를 읽고, item_standard면 categories에 dispute_standard를
    덧붙인다(거래 유형 2개 상한과 별도). v1·v2: categories 그대로(≤2)."""
    if version == "v3":
        cats = [g for g in got.get("categories", []) if g in ids and g != ITEM_STANDARD_CATEGORY][:2]
    else:
        cats = [g for g in got.get("categories", []) if g in ids][:2]
    out = {"categories": cats,
           "keywords": [str(k) for k in got.get("keywords", [])][:8],
           "issue": str(got.get("issue", ""))}
    if version == "v3":
        scope = str(got.get("scope", "")).strip()
        out["scope"] = scope if scope in SCOPES else "in_scope"
        out["item_standard"] = bool(got.get("item_standard", False)) and out["scope"] == "in_scope"
        if out["scope"] != "in_scope":
            out["categories"] = []
        elif out["item_standard"] and ITEM_STANDARD_CATEGORY in ids:
            out["categories"].append(ITEM_STANDARD_CATEGORY)
    return out


def routing_categories(driver) -> list[dict]:
    """analyze()가 선택지로 쓰는 거래 유형 Category (cross·품목 제외, id 순)."""
    return [c for c in categories(driver) if c["kind"] not in ("cross", "item")]


def analyze_options(cats: list[dict], version: str | None = None) -> str:
    version = version or ROUTER_VERSION  # 기본값은 호출 시점의 모듈 값(테스트가 monkeypatch로 바꾼다)
    if version == "v3":  # 품목 기준은 별도 질문(item_standard)으로 묻는다 → 거래 유형 목록에서 뺀다
        return "\n".join(f"- {c['id']}: {c['name']}" for c in cats if c["id"] != ITEM_STANDARD_CATEGORY)
    return "\n".join(f"- {c['id']}: {c['name']}" for c in cats)


def analyze_prompt_hash(cats: list[dict], version: str | None = None) -> str:
    """프롬프트 원문 + 거래 유형 선택지의 해시(앞 12자). 프롬프트나 categories.csv를 고치면 캐시 키가 따라 바뀐다
    (전에는 버전 문자열만 키에 들어가 옛 결과를 재사용할 수 있었다 — 코드 리뷰 M4, 11-12)."""
    version = version or ROUTER_VERSION
    template = ANALYZE_PROMPT_V3 if version == "v3" else ANALYZE_PROMPT
    return hashlib.sha1(f"{template}|{analyze_options(cats, version)}".encode()).hexdigest()[:12]


def legacy_analyze_key(question: str, version: str | None = None, model: str | None = None) -> str:
    """11-12 이전 캐시 키 (migrate_route_cache.py·check_seal.py가 옛 항목을 찾을 때)."""
    version, model = version or ROUTER_VERSION, model or CHAT_MODEL
    if version == "v1":
        return hashlib.sha1(f"analyze|{model}|{question}".encode()).hexdigest()
    return hashlib.sha1(f"analyze-{version}|{model}|{question}".encode()).hexdigest()


def analyze_key(question: str, cats: list[dict], version: str | None = None, model: str | None = None) -> str:
    version, model = version or ROUTER_VERSION, model or CHAT_MODEL
    if version == "v1":  # v1 결과는 옛 키 그대로 보존
        return legacy_analyze_key(question, version, model)
    return hashlib.sha1(f"analyze-{version}|{model}|{analyze_prompt_hash(cats, version)}|{question}".encode()).hexdigest()


def analyze(driver, question: str, use_cache: bool = True) -> dict:
    """라우팅 + 질의 재작성(법률 용어·쟁점)을 LLM 한 번으로. 결과는 캐시(같은 질문은 비용 0).
    v3부터 scope(in_scope|guide_only|out_of_scope)와 item_standard(bool)도 함께 돌려준다."""
    cats = routing_categories(driver)
    ids = {c["id"] for c in cats}
    key = analyze_key(question, cats)
    cache = _load_route_cache()
    if use_cache and key in cache:
        return cache[key]
    template = ANALYZE_PROMPT_V3 if ROUTER_VERSION == "v3" else ANALYZE_PROMPT
    prompt = template.format(options=analyze_options(cats), question=question)
    out = parse_analysis(_chat_json(prompt), ids, ROUTER_VERSION)
    ROUTE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with ROUTE_CACHE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "value": out}, ensure_ascii=False) + "\n")
    return out


def _load_route_cache() -> dict:
    """같은 키가 여러 번 있으면 마지막 값. 쓰다 끊긴 마지막 줄은 건너뛴다."""
    cache = {}
    if ROUTE_CACHE.exists():
        for line in ROUTE_CACHE.open(encoding="utf-8"):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            cache[rec["key"]] = rec["value"]
    return cache


def route(driver, question: str) -> list[str]:
    return analyze(driver, question)["categories"]


# 품목 판별 판. i3 = 최종 설정 v1(기본값, 그대로 둔다). i4 = v2 전용 보강(12-04 저자 결정): 1단계 선택지에 별표 Ⅰ 해당 품목을 괄호로 붙이고
# 규칙 두 줄을 더하며, 5품목의 일상 표현 별칭을 data/item_aliases_i4.csv로 바꾼다(item_categories.csv·그래프는 그대로). 환경변수 ITEM_VERSION=i4로만 켠다.
ITEM_VERSION = os.environ.get("ITEM_VERSION", "i3")
# 품목 판별 모델(12-04 5차, v2 전용 옵션). 비우면 CHAT_MODEL(gpt-4o-mini = v1 그대로). 'claude-'로 시작하면 Anthropic(추론 끔). 라우터 analyze()에는 쓰지 않는다.
ITEM_MODEL = os.environ.get("ITEM_MODEL", "")
GROUP_PROMPT = """소비자 상담 질문이 소비자분쟁해결기준의 어느 업종 묶음에 해당하는지 고르세요.

[업종 묶음: 속한 품목]
{options}

질문의 물품·서비스가 속한 묶음을 1~2개 고르세요. 확실한 하나가 있으면 하나만. 해당 없으면 [].
물품 자체의 하자·고장·교환·환급이 쟁점이면 [상품] 묶음, 서비스 이용(수리·설치·운송·대여 등)이 쟁점이면 [서비스업] 묶음입니다.
JSON으로만 답하세요: {{"groups": ["G..", ...]}}

[질문]
{question}"""
GROUP_PROMPT_I4 = """소비자 상담 질문이 소비자분쟁해결기준의 어느 업종 묶음에 해당하는지 고르세요.

[업종 묶음: 속한 품목(괄호 안은 고시가 든 해당 품목)]
{options}

질문의 물품·서비스가 속한 묶음을 1~2개 고르세요. 확실한 하나가 있으면 하나만. 해당 없으면 [].
물품 자체의 하자·고장·교환·환급이 쟁점이면 [상품] 묶음, 서비스 이용(수리·설치·운송·대여 등)이 쟁점이면 [서비스업] 묶음입니다.
계약이나 결제가 온라인에서 이뤄졌다는 사정만으로 '온라인서비스 관련'을 고르지 마십시오. 무엇을 제공받는 계약인지(물품, 강의·정보·영상 같은 콘텐츠 이용, 시설 이용 등)로 고릅니다.
물건의 고장·수리·교환·환급을 제조사나 판매자에게 요구하는 경우는 그 물건의 품목을 고르고, 수리·정비업체가 한 작업의 잘못을 따지는 경우에만 수리·정비 업종을 고른다.
JSON으로만 답하세요: {{"groups": ["G..", ...]}}

[질문]
{question}"""
ITEM_PROMPT = """소비자 상담 질문의 물품·서비스에 해당하는 소비자분쟁해결기준 품목을 고르세요.
각 품목 뒤의 예시는 고시가 든 해당 품목과 일상 표현입니다. 질문의 물건이 예시에 없어도 같은 종류면 고르세요.

[품목]
{options}

1~2개 고르세요. 확실한 하나가 있으면 하나만. 해당 없으면 [].
JSON으로만 답하세요: {{"items": ["item-..", ...]}}

[질문]
{question}"""


def item_categories(driver) -> list[dict]:
    recs, _, _ = driver.execute_query(
        "MATCH (c:Category {kind: 'item'}) RETURN c.category_id AS id, c.name AS name, c.group AS grp, "
        "c.aliases AS aliases ORDER BY id")
    return [dict(r) for r in recs]


def _item_chat_json(prompt: str, model: str) -> dict:
    """품목 판별 호출. 모델이 CHAT_MODEL이면 _chat_json 그대로."""
    if model == CHAT_MODEL:
        return _chat_json(prompt)
    if model.startswith("claude"):
        import anthropic
        # Haiku 5.5는 추론이 기본 켜짐 → 끈다. temperature는 보내지 않는다(pipeline/clarify_retrieve의 고르기 호출과 같은 방식)
        r = anthropic.Anthropic().messages.create(model=model, max_tokens=300, thinking={"type": "disabled"},
                                                  messages=[{"role": "user", "content": prompt}])
        text = "".join(b.text for b in r.content if b.type == "text")
        try:
            return json.loads(text[text.find("{"):text.rfind("}") + 1] or "{}")
        except json.JSONDecodeError:
            return {}
    from rag.backends import _openai_client
    resp = _openai_client().chat.completions.create(
        model=model, temperature=0, response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}])
    try:
        return json.loads(resp.choices[0].message.content or "{}")
    except json.JSONDecodeError:
        return {}


def _ask_json(prompt: str, key: str, model: str | None = None) -> dict:
    cache = _load_route_cache()
    if key in cache:
        return cache[key]
    got = _item_chat_json(prompt, model) if model else _chat_json(prompt)
    ROUTE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with ROUTE_CACHE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "value": got}, ensure_ascii=False) + "\n")
    return got


_I4_CACHE: dict = {}


def _i4_tables() -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """i4용 표(파일에서 읽는다 — 그래프의 Category.aliases는 v1과 함께 쓰므로 건드리지 않는다).
    (품목 → 별표 Ⅰ 해당 품목, 품목 → LLM 별칭(item_categories.csv), 품목 → i4에서 바꾼 별칭(item_aliases_i4.csv))"""
    if not _I4_CACHE:
        import csv
        root = Path(__file__).resolve().parent.parent / "data"
        with (root / "item_categories.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        with (root / "item_aliases_i4.csv").open(encoding="utf-8-sig") as f:
            over = {r["item_id"]: r["aliases_llm"] for r in csv.DictReader(f)}
        _I4_CACHE.update(gosi={r["item_id"]: r["aliases_gosi"] for r in rows}, llm={r["item_id"]: r["aliases_llm"] for r in rows}, over=over)
    return _I4_CACHE["gosi"], _I4_CACHE["llm"], _I4_CACHE["over"]


def _gosi_short(name: str, gosi: str) -> str:
    """별표 Ⅰ 해당 품목 칸('자동차: 승용차, … / …')에서 품목 이름 머리를 떼고 괄호에 넣을 글로."""
    parts = [re.sub(r"^[^:]{1,40}:\s*", "", x).strip() for x in gosi.split(" / ") if x.strip()]
    return ", ".join(x for x in parts if x and x != name)


def item_route_stages(driver, question: str, version: str | None = None) -> tuple[list[str], list[str] | None, dict]:
    """2단계 품목 판별 → (1단계에서 고른 묶음 ID들, 2단계 품목들(1단계가 비면 None), {"gids": 묶음 ID → 묶음 이름}).
    i3: 묶음 이름 + 속한 품목명 → 그 묶음 안 품목(그래프의 별칭). i4: 위 ITEM_VERSION 주석. 결과는 라우팅 캐시에."""
    version = version or ITEM_VERSION
    model = ITEM_MODEL or CHAT_MODEL
    items = item_categories(driver)
    if version == "i4":
        gosi, llm, over = _i4_tables()
        for it in items:
            it["gosi"] = _gosi_short(it["name"], gosi.get(it["id"], ""))
            it["aliases"] = " / ".join(x for x in (gosi.get(it["id"], ""), over.get(it["id"], llm.get(it["id"], ""))) if x)
    groups: dict[str, list[dict]] = {}
    for it in items:
        groups.setdefault(it["grp"], []).append(it)
    # 고시 묶음 이름의 번호("5. 공산품")와 섞이지 않게 G01 같은 ID를 쓴다 (i1은 번호가 겹쳐 엉뚱한 묶음을 고름)
    gids = {f"G{n:02d}": g for n, g in enumerate(groups, 1)}
    clean = {g: re.sub(r"^\d+\.\s*|\(\d+개 (?:업종|품목|품종)\)", "", g).strip() for g in groups}
    # item-01~05 = 별표 Ⅱ Ⅰ.상품(재화), 그 뒤 = Ⅱ.서비스업 부문 (build_item_categories.py 순서)
    sector = {it["grp"]: "[상품]" if int(it["id"].split("-")[1]) <= 5 else "[서비스업]" for it in items}

    def nm(i: dict) -> str:
        return f"{i['name']}({i['gosi']})" if version == "i4" and i.get("gosi") else i["name"]
    options = "\n".join(f"- {n}: {sector[g]} {clean[g]} — {', '.join(nm(i) for i in groups[g])}"
                        for n, g in gids.items())
    prompt = (GROUP_PROMPT_I4 if version == "i4" else GROUP_PROMPT).format(options=options, question=question)
    got = _ask_json(prompt, hashlib.sha1(f"group-{version}|{model}|{prompt}".encode()).hexdigest(), model)
    chosen = [g for g in (str(x).split(":")[0].strip() for x in got.get("groups", [])) if g in gids][:2]
    meta = {"gids": {n: clean[g] for n, g in gids.items()}, "grp_gid": {g: n for n, g in gids.items()}}
    if not chosen:
        return [], None, meta
    cand = [i for g in chosen for i in groups[gids[g]]]
    options = "\n".join(f"- {i['id']}: {i['name']} — {i['aliases'] or '(예시 없음)'}" for i in cand)
    prompt = ITEM_PROMPT.format(options=options, question=question)
    got = _ask_json(prompt, hashlib.sha1(f"item-{version}|{model}|{prompt}".encode()).hexdigest(), model)
    ids = {i["id"] for i in cand}
    return chosen, [x for x in got.get("items", []) if x in ids][:2], meta


def route_items(driver, question: str) -> list[str]:
    """2단계: 업종 묶음 → 그 묶음 안 품목(별칭 포함). 판은 ITEM_VERSION(기본 i3 = 최종 설정 v1)."""
    return item_route_stages(driver, question)[1] or []


# --------------------------------------------------------------------------- #
# ② 범위 + 진입 검색
# --------------------------------------------------------------------------- #
def scope_ids(driver, cats: list[str] | None, items: list[str] | None = None) -> set[str] | None:
    """None이면 범위 제한 없음(전체). items를 주면 품목표(어느 품목 Category에든 연결된 단위) 중
    고른 품목의 단위만 남긴다. 품목표가 아닌 분쟁해결기준(고시 본문·일반 기준·별표 Ⅰ·Ⅲ·Ⅳ)은 그대로 둔다."""
    if cats is None:
        return None
    recs, _, _ = driver.execute_query(
        """MATCH (c:Category)-[:APPLIES_TO]->(:Article)-[:HAS_UNIT]->(u:Unit)
           WHERE c.category_id IN $cats OR c.kind = 'cross' RETURN DISTINCT u.unit_id AS id""", {"cats": cats})
    scope = {r["id"] for r in recs}
    if items:
        recs, _, _ = driver.execute_query(
            """MATCH (c:Category {kind: 'item'})-[:APPLIES_TO]->(u:Unit)
               RETURN u.unit_id AS id, collect(c.category_id) AS cs""")
        tabled = {r["id"]: set(r["cs"]) for r in recs}
        scope = {u for u in scope if u not in tabled or tabled[u] & set(items)}
    return scope


def embed_query(text: str) -> list[float]:
    from rag.backends import _openai_client
    return _openai_client().embeddings.create(model=EMBED_MODEL, input=[text]).data[0].embedding


def entry(driver, question: str, scope: set[str] | None, k: int = 8, pool: int = 400,
          vec: list[float] | None = None, mode: str = "hybrid") -> list[tuple[str, float]]:
    """범위 안에서 fulltext·vector 순위를 RRF(1/(60+rank))로 합친다. mode: hybrid|vector|fulltext."""
    allowed = list(scope) if scope is not None else None
    ranks: dict[str, float] = {}
    if mode in ("hybrid", "fulltext"):
        q = LUCENE_SPECIAL.sub(" ", question).strip() or "소비자"
        recs, _, _ = driver.execute_query(
            """CALL db.index.fulltext.queryNodes('unit_text', $q, {limit: $pool}) YIELD node, score
               WHERE $allowed IS NULL OR node.unit_id IN $allowed
               RETURN node.unit_id AS id ORDER BY score DESC""", {"q": q, "pool": pool, "allowed": allowed})
        for r, rec in enumerate(recs):
            ranks[rec["id"]] = ranks.get(rec["id"], 0) + 1 / (60 + r)
    if mode in ("hybrid", "vector"):
        vec = vec or embed_query(question)
        recs, _, _ = driver.execute_query(
            """CALL db.index.vector.queryNodes('unit_embedding', $pool, $v) YIELD node, score
               WHERE $allowed IS NULL OR node.unit_id IN $allowed
               RETURN node.unit_id AS id ORDER BY score DESC""", {"v": vec, "pool": pool, "allowed": allowed})
        for r, rec in enumerate(recs):
            ranks[rec["id"]] = ranks.get(rec["id"], 0) + 1 / (60 + r)
    return sorted(ranks.items(), key=lambda x: -x[1])[:k]


def article_entries(driver, ranked: list[tuple[str, float]], m: int = 5, per_article: int = 4,
                    m_rule: int = 2, item_of: dict[str, str] | None = None,
                    per_item: int = 8) -> list[tuple[str, float]]:
    """단위 순위를 조(Article) 순위로 묶는다: 조 점수 = 그 조 단위들의 최고 점수.
    상위 조마다 [가장 높은 단위 + 그 조의 항 단위(본문·항, 단서 제외) 몇 개]를 진입으로 쓴다.
    호 하나만 맞고 그 호가 속한 항(원칙)은 못 찾는 문제를 줄인다.
    법령(법률·시행령) 조 m개와 고시·지침·분쟁해결기준 조 m_rule개를 따로 뽑는다 — 생활 언어로 쓰인 고시가
    상위를 차지해 핵심 법률 조항(예: door-31 계약 해지)을 밀어내지 않게.
    item_of: {단위: 품목 Category}. 주면 같은 품목의 별표 Ⅱ 행과 std 행을 한 '조'로 묶고 점수 순 per_item개를 넣는다
    (별표 Ⅱ 조와 별표 Ⅲ 조가 고시 자리를 다 차지해 같은 품목의 std 기준이 빠지던 문제, 10-29)."""
    best: dict[str, tuple[str, float]] = {}
    recs, _, _ = driver.execute_query(
        """MATCH (l:Law)-[:HAS_ARTICLE]->(:Article)-[:HAS_UNIT]->(u:Unit) WHERE u.unit_id IN $ids
           RETURN u.unit_id AS id, u.doc_id AS doc, l.level AS level, u.kind AS kind""",
        {"ids": [u for u, _ in ranked]})
    doc_of = {r["id"]: (item_of or {}).get(r["id"], r["doc"]) for r in recs}
    level = {doc_of[r["id"]]: r["level"] for r in recs}
    # 분쟁해결기준(품종별 기준·별표 표)은 한 조에 행이 수십~수천 개라 ID 순서로 고르면 엉뚱한 행이 들어온다
    # → 그 조에서 검색 순위가 높은 단위들을 쓴다 (10-29, 정답 std-1017000-2가 진입 11위인데 빠진 사례)
    scored_doc = {doc_of[r["id"]] for r in recs if r["kind"] in ("criterion", "annex")}
    ranked_in: dict[str, list[str]] = {}
    for uid, _ in ranked:
        if doc_of.get(uid) in scored_doc:
            ranked_in.setdefault(doc_of[uid], []).append(uid)
    for uid, s in ranked:
        doc = doc_of.get(uid)
        if doc and (doc not in best or s > best[doc][1]):
            best[doc] = (uid, s)
    ordered = sorted(best.items(), key=lambda x: -x[1][1])
    statute = [x for x in ordered if level.get(x[0], 9) <= 2]
    rules = [x for x in ordered if level.get(x[0], 9) > 2]
    top = statute[:m] + rules[:m_rule]
    # 품목을 골랐으면 그 품목 표 하나는 고시 자리 경쟁(전자상거래 지침·별표 Ⅲ 등)과 별도로 넣는다
    item_top = next((x for x in rules if x[0].startswith("item-")), None)
    if item_top and item_top not in top:
        top.append(item_top)
    if len(top) < m + m_rule:  # 한쪽이 모자라면 다른 쪽으로 채운다 (예: 분쟁해결기준만 있는 범위)
        top += [x for x in ordered if x not in top][:m + m_rule - len(top)]
    # 조의 첫 단계 단위 = 항(또는 항 없는 조의 호: 11-12 unit_kind 수정으로 SUB_OF→본문이 된 것). 숫자 순(natural_key).
    recs, _, _ = driver.execute_query(
        """MATCH (a:Article)-[:HAS_UNIT]->(u:Unit) WHERE a.doc_id IN $docs
             AND (u.kind IN ['article', 'body', 'paragraph', 'criterion', 'annex']
                  OR EXISTS { (u)-[:SUB_OF]->(:Unit {kind: 'body'}) })
           RETURN a.doc_id AS doc, u.unit_id AS id""", {"docs": [d for d, _ in top]})
    paras: dict[str, list[str]] = {}
    for r in recs:
        paras.setdefault(r["doc"], []).append(r["id"])
    for doc in paras:
        paras[doc].sort(key=natural_key)
    out: list[tuple[str, float]] = []
    for doc, (uid, s) in top:
        out.append((uid, s))
        siblings = ranked_in[doc] if doc in ranked_in else paras.get(doc, [])
        n = per_item if doc.startswith("item-") else per_article
        out += [(p, s) for p in siblings if p != uid][:n - 1]
    seen, uniq = set(), []
    for u, s in out:
        if u not in seen:
            seen.add(u)
            uniq.append((u, s))
    return uniq


# --------------------------------------------------------------------------- #
# ③ 확장
# --------------------------------------------------------------------------- #
EXPAND = """
MATCH (u:Unit {unit_id: $id})
CALL (u) { OPTIONAL MATCH (u)-[:SUB_OF*1..2]->(p:Unit) RETURN collect(DISTINCT p.unit_id) AS parents }
CALL (u) { OPTIONAL MATCH (x:Unit)-[:PROVISO_OF|OVERRIDES]->(u) RETURN collect(DISTINCT x.unit_id) AS exceptions }
CALL (u) { OPTIONAL MATCH (u)-[:SUB_OF]->(:Unit)<-[:PROVISO_OF]-(x:Unit) RETURN collect(DISTINCT x.unit_id) AS parent_exc }
CALL (u) { OPTIONAL MATCH (u)-[:OVERRIDES]->(x:Unit) RETURN collect(DISTINCT x.unit_id) AS principles }
CALL (u) { OPTIONAL MATCH (u)-[:USES_TERM]->(x:Unit) RETURN collect(DISTINCT x.unit_id) AS defs }
CALL (u) { OPTIONAL MATCH (u)-[:DELEGATES_TO]->(x:Unit) RETURN collect(DISTINCT x.unit_id) AS enf }
CALL (u) { OPTIONAL MATCH (x:Unit)-[:DELEGATES_TO]->(u) RETURN collect(DISTINCT x.unit_id) AS basis }
CALL (u) { OPTIONAL MATCH (u)-[:REFERS_TO]->(x:Unit) RETURN collect(DISTINCT x.unit_id) AS refs }
CALL (u) { OPTIONAL MATCH (u)-[:REFERS_TO]->(:Article)-[:HAS_UNIT]->(x:Unit) RETURN collect(DISTINCT x.unit_id) AS ref_art }
CALL (u) { OPTIONAL MATCH (x:Unit)-[:REFERS_TO]->(u) RETURN collect(DISTINCT x.unit_id) AS cited_by }
CALL (u) { OPTIONAL MATCH (x:Unit)-[:REFERS_TO]->(:Article)-[:HAS_UNIT]->(u) RETURN collect(DISTINCT x.unit_id) AS cited_by_art }
RETURN parents, exceptions + parent_exc AS exceptions, principles, defs, enf, basis, refs, ref_art,
       cited_by + cited_by_art AS cited_by
"""
REF_ART_CAP = 4  # 인용 대상이 조 전체면 그 조의 단위 몇 개 (숫자 순, 11-12 전에는 ID 문자열 순)


def role_of_citer(uid: str) -> str:
    law = uid.split("-")[0]
    return {"ecomg": "해석 지침", "contfee": "산정 기준"}.get(law, "인용됨")


def expand(driver, entries: list[tuple[str, float]], budget: int = 40, cited_by_cap: int = 3) -> list[Item]:
    items: dict[str, Item] = {}

    def add(uid: str, role: str, via: str) -> None:
        if uid not in items:
            items[uid] = Item(uid, role, via)

    for uid, score in entries:
        add(uid, "진입", f"검색 {score:.4f}")
    for uid, _ in entries:
        r = driver.execute_query(EXPAND, {"id": uid})[0][0]
        for x in r["exceptions"]:
            add(x, "예외", f"{uid}의 단서·예외")
        for x in r["principles"]:
            add(x, "원칙", f"{uid}가 예외로 두는 원칙")
        for x in r["defs"]:
            add(x, "정의", f"{uid}의 용어")
        for x in r["enf"]:
            add(x, "시행령", f"{uid}의 위임")
        for x in r["basis"]:
            add(x, "위임 근거", f"{uid}에 위임한 법률")
        for x in r["parents"]:
            add(x, "상위 문맥", f"{uid}의 상위")
        cited = sorted(set(r["cited_by"]), key=lambda x: (role_of_citer(x) == "인용됨", x))
        n = 0
        for x in cited:
            role = role_of_citer(x)
            if role == "인용됨":
                if n >= cited_by_cap:
                    continue
                n += 1
            add(x, role, f"{uid}를 인용")
        for x in r["refs"] + sorted(set(r["ref_art"]), key=natural_key)[:REF_ART_CAP]:
            add(x, "인용", f"{uid}가 인용")

    # 적용 순서: 묶음에 법 계열이 둘 이상이면 경합 규정
    fams = {FAMILY.get(u.split("-")[0]) for u in items} - {None}
    if len(fams) >= 2:
        for f in sorted(fams):
            for x in CONFLICT_RULES.get(f, []):
                add(x, "적용 순서", f"{'·'.join(sorted(fams))} 경합")

    ordered = sorted(items.values(), key=lambda i: ROLE_ORDER.index(i.role))
    keep = [i for i in ordered if i.role in ("진입", "적용 순서")]
    rest = [i for i in ordered if i.role not in ("진입", "적용 순서")]
    return sorted(keep + rest[:max(0, budget - len(keep))], key=lambda i: ROLE_ORDER.index(i.role))


def fill_text(driver, items: list[Item]) -> None:
    recs, _, _ = driver.execute_query(
        "MATCH (u:Unit) WHERE u.unit_id IN $ids RETURN u.unit_id AS id, u.path AS path, u.text AS text",
        {"ids": [i.unit_id for i in items]})
    got = {r["id"]: r for r in recs}
    for i in items:
        if i.unit_id in got:
            i.path, i.text = got[i.unit_id]["path"], got[i.unit_id]["text"]


def retrieve(driver, question: str, cats: list[str] | None, k: int = 8, budget: int = 40,
             expand_on: bool = True, vec: list[float] | None = None, rewrite: dict | None = None,
             by_article: bool = False, items: list[str] | None = None, pool: int = 400,
             m_statute: int | None = None, per_article: int = 4, fill: int = 0) -> Pack:
    """rewrite: analyze() 결과. 주면 fulltext는 법률 용어로, vector는 질문+쟁점+용어로 검색한다.
    by_article: 단위 순위를 조 단위로 묶어 진입 (article_entries). m_statute: 법령 조 수(기본 max(3, k//2) = 4),
    per_article: 조마다 넣는 형제 항 상한(기본 4). 두 값은 11-17 개발 42 재측정(eval_entry_rules.py)용 인자.
    pool: 범위로 걸러내기 전에 색인에서 받는 후보 수. 전체 코퍼스 상위 pool개를 받은 뒤 범위로 걸러내므로(후필터),
          범위가 작으면(품목 하나) 남는 후보가 몇 개 안 될 수 있다 — 11-08 가설, 개발 42로 pool 400 vs 2000 비교 예정.
    fill: 0이면 현행(pack40). 양수면 조 단위 진입·확장 뒤 묶음이 fill개 미만일 때 범위 안 flat 차순위(묶음에 없는 단위)를
          fill개까지 덧붙인다(11-17 예산 대조 'fill61', 저자 선택지 1). 앞부분(진입·확장)은 fill=0일 때와 같다."""
    ft_query = question
    if rewrite and rewrite.get("keywords"):
        ft_query = " ".join(rewrite["keywords"])
        vec = embed_query(f"{question}\n쟁점: {rewrite.get('issue', '')}\n용어: {', '.join(rewrite['keywords'])}")
    items = items if cats and "dispute_standard" in cats else None
    scope = scope_ids(driver, cats, items)
    item_of = None
    if items:
        recs, _, _ = driver.execute_query(
            "MATCH (c:Category)-[:APPLIES_TO]->(u:Unit) WHERE c.category_id IN $items "
            "RETURN u.unit_id AS id, c.category_id AS item", {"items": items})
        item_of = {r["id"]: r["item"] for r in recs}
    k_entry = 60 if by_article else k
    ranked = entry(driver, ft_query, scope, k=max(k_entry, fill), pool=pool, vec=vec)
    if by_article:
        hits = article_entries(driver, ranked[:k_entry], m=m_statute if m_statute is not None else max(3, k // 2),
                               per_article=per_article, m_rule=2, item_of=item_of)
    else:
        hits = ranked[:k_entry]
    items = expand(driver, hits, budget=budget) if expand_on else [Item(u, "진입", f"검색 {s:.4f}") for u, s in hits]
    if fill and len(items) < fill:  # flat 차순위 채움 — 역할은 '진입'(검색으로 찾은 조항)으로 같게 두고 via에만 표시
        have = {i.unit_id for i in items}
        for r, (u, s) in enumerate(ranked, 1):
            if len(items) >= fill:
                break
            if u not in have:
                items.append(Item(u, "진입", f"검색 차순위 {r} (채움 {fill})"))
                have.add(u)
    fill_text(driver, items)
    return Pack(question, cats or [], [u for u, _ in hits], items)


def retrieve_chunks(driver, question: str, cats: list[str] | None, rewrite: dict | None = None,
                    items: list[str] | None = None, budget: int = 40, pool: int = 400,
                    vec: list[float] | None = None) -> list[str]:
    """그래프 없는 베이스라인 B2 (11-12): 라우팅·재작성은 그대로 두고, 조 단위 청크 색인(build_chunks.py)에서 범위 안
    하이브리드(RRF) 상위 청크를 골라 그 청크의 단위를 예산까지 넣는다. 관계 확장·역할 없음. 반환은 unit_id 목록(진입 순)."""
    ft_query = question
    if rewrite and rewrite.get("keywords"):
        ft_query = " ".join(rewrite["keywords"])
        vec = embed_query(f"{question}\n쟁점: {rewrite.get('issue', '')}\n용어: {', '.join(rewrite['keywords'])}")
    vec = vec or embed_query(question)
    items = items if cats and "dispute_standard" in cats else None
    scope = scope_ids(driver, cats, items)
    ranks: dict[str, float] = {}
    q = LUCENE_SPECIAL.sub(" ", ft_query).strip() or "소비자"
    recs, _, _ = driver.execute_query(
        """CALL db.index.fulltext.queryNodes('chunk_text', $q, {limit: $pool}) YIELD node, score
           RETURN node.chunk_id AS id, node.unit_ids AS units ORDER BY score DESC""", {"q": q, "pool": pool})
    ft = [(r["id"], r["units"]) for r in recs]
    recs, _, _ = driver.execute_query(
        """CALL db.index.vector.queryNodes('chunk_embedding', $pool, $v) YIELD node, score
           RETURN node.chunk_id AS id, node.unit_ids AS units ORDER BY score DESC""", {"v": vec, "pool": pool})
    vc = [(r["id"], r["units"]) for r in recs]
    units_of: dict[str, list[str]] = {}
    for lst in (ft, vc):  # 범위 후필터: 청크의 단위 중 하나라도 범위 안이면 남긴다 (Unit 검색의 후필터와 같은 방식)
        rank = 0
        for cid, us in lst:
            keep = [u for u in us if scope is None or u in scope]
            if not keep:
                continue
            units_of[cid] = keep
            ranks[cid] = ranks.get(cid, 0) + 1 / (60 + rank)
            rank += 1
    out: list[str] = []
    for cid, _ in sorted(ranks.items(), key=lambda x: -x[1]):
        for u in sorted(units_of[cid], key=natural_key):
            if u not in out:
                out.append(u)
        if len(out) >= budget:
            break
    return out[:budget]


def format_pack(pack: Pack) -> str:
    """LLM 입력. 역할 순서대로, 다른 조건(cite·oracle)과 같은 [조항 ID] 형식 + (역할)."""
    out = []
    for i in pack.items:
        out.append(f"[{i.unit_id}] ({i.role}) {i.path}\n{i.text}")
    return "\n\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--route", help="쉼표로 Category 지정 (생략하면 LLM 라우팅, 'none'이면 전체)")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--budget", type=int, default=40)
    ap.add_argument("--no-rewrite", action="store_true", help="법률 용어 재작성 없이 질문 그대로 검색")
    ap.add_argument("--unit-entry", action="store_true", help="조 단위 묶음 없이 단위 순위 그대로 진입")
    ap.add_argument("--no-items", action="store_true", help="품목 라우팅 없이 (분쟁해결기준 전체)")
    ap.add_argument("--pool", type=int, default=400, help="범위로 걸러내기 전 색인 후보 수")
    args = ap.parse_args()
    d = connect()
    try:
        info = analyze(d, args.question)
        cats = (None if args.route == "none" else args.route.split(",")) if args.route else info["categories"]
        items = route_items(d, args.question) if cats and "dispute_standard" in cats and not args.no_items else None
        pack = retrieve(d, args.question, cats, k=args.k, budget=args.budget, pool=args.pool,
                        rewrite=None if args.no_rewrite else info, by_article=not args.unit_entry, items=items)
        print(f"품목: {items}")
    finally:
        d.close()
    if "scope" in info:
        print(f"범위: {info['scope']} / 품목 기준: {info.get('item_standard')}")
    print(f"라우팅: {pack.categories or '전체'} / 용어: {info['keywords']} / 쟁점: {info['issue']}")
    print(f"진입: {pack.entries}\n")
    for i in pack.items:
        print(f"[{i.role}] {i.unit_id}  ({i.via})  {i.path}\n    {i.text[:110]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
