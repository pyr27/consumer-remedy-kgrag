#!/usr/bin/env python3
"""부족 법률 개념 사전 추정 (11-17, 저자 결정 4번): gpt-4o-mini에 '질문 + 1차 묶음'을 주고 묶음에 빠진 법률 개념 3개를 받는다.

검증 루프에서는 검증기(verify_llm)가 1차 답변을 보고 missing_terms를 내지만, 생성 없이 E 유형(범위 안인데 후보 400위 밖,
질의 신호 부재)의 회수 상한을 재려면 답변 없이 묶음만 보고 추정해야 한다. 그 용어를 재검색 신호 A(질의)에 더한다.
결과는 results/kg/missing_terms_cache.jsonl에 캐시(키 = 프롬프트 해시, 묶음이 바뀌면 다시 호출).
프롬프트의 예시 용어는 평가 문항의 정답 주제와 겹치지 않게 일반적인 것만 썼다.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_graph import ROOT  # noqa: E402
from retrieve import CHAT_MODEL, Item, _chat_json  # noqa: E402

CACHE = ROOT / "results" / "kg" / "missing_terms_cache.jsonl"
VERSION = "mterms-v1"
PROMPT = """소비자 상담 질문에 법적으로 답하려면 어떤 법률 개념(조항의 주제)이 필요한지 생각하고,
아래 '현재 찾은 자료'에 빠져 있는 개념을 최대 3개 고르세요.

질문:
{question}

현재 찾은 자료 (조항 ID와 요지):
{pack}

규칙:
- 빠진 개념은 법령·고시에서 쓰는 용어로 짧게 적습니다 (예: 청약철회 기간, 위약금 산정, 사업자의 고지 의무).
- 이미 자료에 들어 있는 개념은 적지 않습니다. 자료만으로 충분하면 빈 목록을 냅니다.
- 조항 번호가 아니라 개념(주제)을 적습니다.

JSON으로만 답하세요: {{"missing_terms": ["...", "...", "..."]}}"""


def _load() -> dict:
    out = {}
    if CACHE.exists():
        for line in CACHE.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                out[r["key"]] = r["value"]
    return out


def missing_terms(question: str, items: list[Item], max_text: int = 120) -> list[str]:
    pack = "\n".join(f"- [{i.unit_id}] {i.path} — {(i.text or '')[:max_text].replace(chr(10), ' ')}" for i in items)
    prompt = PROMPT.format(question=question, pack=pack)
    key = hashlib.sha1(f"{VERSION}|{CHAT_MODEL}|{prompt}".encode()).hexdigest()
    cache = _load()
    if key in cache:
        got = cache[key]
    else:
        got = _chat_json(prompt)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with CACHE.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "value": got}, ensure_ascii=False) + "\n")
    terms = [str(t).strip() for t in (got.get("missing_terms") or []) if str(t).strip()]
    return terms[:3]
