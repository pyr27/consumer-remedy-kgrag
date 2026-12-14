#!/usr/bin/env python3
"""평가용 사용자 응답기 (12-03, docs/clarify_v1.md 3절). **평가 전용 — pipeline/·app/에서 들여오지 않는다**(pipeline/test_clarify.py가 확인).

시스템이 낸 확인 질문에, 그 문항의 기준 답이 전제한 사실대로 선택지 라벨 하나를 고른다. 기준 답으로 알 수 없으면 "모르겠어요".
모델: gpt-4o(temperature 0) — 생성(Sonnet)·주 판정(Gemini)과 다른 모델(12-03 저자 결정 4). 출력은 선택지 라벨만(enum으로 강제).
한계: 기준 답을 보고 답하므로 "기준 답이 전제한 사실을 정확히 아는 사용자"의 경우다(실제 사용자보다 낙관적).

    answers, log = respond(question_text, questions, reference_answer, conditions)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline.clarify import UNKNOWN  # noqa: E402  (상수만 — 서비스 경로가 이 파일을 들여오는 것이 아니라 그 반대다)

MODEL = os.getenv("CLARIFY_RESPONDER_MODEL", "gpt-4o")
CACHE = ROOT / "results" / "kg" / "clarify_responder_cache.jsonl"
VERSION = "r1"
PROMPT = """당신은 소비자 상담 평가를 돕는 응답기입니다. 상담 시스템이 사용자에게 확인 질문을 했습니다. 사용자를 대신해 선택지 하나를 고릅니다.

고르는 규칙
1. [원 질문]에 그 사실이 이미 적혀 있으면 적힌 대로 고르고 already_stated를 true로 합니다.
2. [원 질문]에는 없지만 [기준 답]이 그 사실을 전제로 답했으면(기준 답의 결론이 그 사실일 때만 성립하면) 그 선택지를 고릅니다.
3. [원 질문]과 [기준 답] 어느 쪽으로도 알 수 없으면 "{unknown}"를 고릅니다. 짐작으로 고르지 않습니다.
4. [기준 답의 조건 목록]에 그 사실이 "~인지 여부"로 남아 있으면(기준 답도 모르는 사실이면) "{unknown}"입니다.
5. label에는 선택지에 있는 글자 그대로만 씁니다. 설명을 덧붙이지 않습니다.

[원 질문]
{question}

[기준 답]
{reference}

[기준 답의 조건 목록]
{conditions}

[확인 질문]
{asked}

질문마다 JSON으로만 답하십시오:
{{"answers": [{{"id": "...", "label": "선택지 중 하나", "already_stated": true 또는 false, "basis": "근거가 된 원 질문 또는 기준 답의 구절(없으면 빈 문자열)"}}]}}"""


def build_prompt(question: str, questions: list[dict], reference: str, conditions: str) -> str:
    asked = "\n".join(f"- {q['id']}: {q['question']} 선택지: " + " / ".join(f'"{c}"' for c in q["choices"]) for q in questions)
    return PROMPT.format(unknown=UNKNOWN, question=question, reference=reference, conditions=conditions or "(없음)", asked=asked)


def respond(question: str, questions: list[dict], reference: str, conditions: str = "", qid: str | None = None, chat=None) -> tuple[dict[str, str], list[dict]]:
    """돌려줌: ({질문 id: 라벨}, 기록 [{id, label, raw_label, already_stated, basis, format_error}]). chat = 프롬프트 → dict(테스트용 주입)."""
    if not questions:
        return {}, []
    prompt = build_prompt(question, questions, reference, conditions)
    key = hashlib.sha1(f"responder-{VERSION}|{MODEL}|{prompt}".encode()).hexdigest()
    cached = None
    if chat is None and CACHE.exists():  # 응답기 결과도 캐시해 고정(12-03 저자 결정)
        for line in CACHE.open(encoding="utf-8"):
            if line.strip() and json.loads(line)["key"] == key:
                cached = json.loads(line)["value"]
    if cached is not None:
        got = cached
    elif chat is None:
        from rag import calllog
        from rag.backends import _openai_client
        with calllog.stage("clarify_responder", qid=qid):
            r = _openai_client().chat.completions.create(model=MODEL, temperature=0, response_format={"type": "json_object"},
                                                         messages=[{"role": "user", "content": prompt}])
        try:
            got = json.loads(r.choices[0].message.content or "{}")
        except json.JSONDecodeError:
            got = {}
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with CACHE.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "value": got}, ensure_ascii=False) + "\n")
    else:
        got = chat(prompt)
    by = {str(x.get("id")): x for x in got.get("answers") or [] if isinstance(x, dict)}
    answers, log = {}, []
    for q in questions:
        x = by.get(q["id"], {})
        raw = str(x.get("label", "")).strip()
        bad = raw not in q["choices"]  # 자유 서술·없는 라벨 → 모르겠어요로 처리하고 형식 오류로 센다
        answers[q["id"]] = UNKNOWN if bad else raw
        log.append({"id": q["id"], "label": answers[q["id"]], "raw_label": raw, "already_stated": x.get("already_stated") is True,
                    "basis": str(x.get("basis") or "")[:300], "format_error": bad})
    return answers, log
